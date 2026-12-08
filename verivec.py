#!/usr/bin/env python3
"""VeriVec: verifiable admission for shared multimodal vector stores."""
from collections import defaultdict

from dataclasses import dataclass, field
import argparse
import collections
import contextlib
import csv
import hashlib
import heapq
import io
import itertools
import json
import math
import os
import pickle
import shutil
import tempfile
import uuid
import queue
import re
import threading
import time
import types

import numpy as np
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)


# Timing


class Timer:
    def __init__(self):
        self.sec = defaultdict(float)
        self.calls = defaultdict(int)
        self.kind = {}

    @contextlib.contextmanager
    def __call__(self, key):
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.add(key, time.perf_counter() - t0)

    def add(self, key, seconds, calls=1, kind="measured"):
        self.sec[key] += seconds
        self.calls[key] += calls
        self.kind.setdefault(key, kind)

    def merge(self, other):
        for k, v in other.sec.items():
            self.add(k, v, other.calls[k], other.kind.get(k, "measured"))

    def total(self, prefix=""):
        return sum(v for k, v in self.sec.items() if k.startswith(prefix))


class NullTimer(Timer):

    @contextlib.contextmanager
    def __call__(self, key):
        yield

    def add(self, *a, **k):
        pass


# Hashing, signatures, Merkle trees


def _as_bytes(p):
    if isinstance(p, bytes):
        return p
    if isinstance(p, str):
        return p.encode()
    if isinstance(p, (int, np.integer)):
        return int(p).to_bytes(8, "big", signed=True)
    if isinstance(p, np.ndarray):
        return np.ascontiguousarray(p).tobytes()
    raise TypeError(type(p))


def H(*parts):
    h = hashlib.sha256()
    for p in parts:
        b = _as_bytes(p)
        h.update(len(b).to_bytes(8, "big"))
        h.update(b)
    return h.digest()


def sha(b):
    return hashlib.sha256(b).digest()


class KeyPair:
    def __init__(self, seed):
        self.sk = Ed25519PrivateKey.from_private_bytes(sha(_as_bytes(seed)))
        self.pk = self.sk.public_key().public_bytes(
            serialization.Encoding.Raw, serialization.PublicFormat.Raw
        )

    def sign(self, msg):
        return self.sk.sign(msg)


_PK_CACHE = {}


def verify(pk, sig, msg):
    key = _PK_CACHE.get(pk)
    if key is None:
        key = Ed25519PublicKey.from_public_bytes(pk)
        _PK_CACHE[pk] = key
    try:
        key.verify(sig, msg)
        return True
    except InvalidSignature:
        return False


def benchmark_signatures(iters=300):
    kp = KeyPair(b"bench")
    msg = H(b"bench-message")
    t0 = time.perf_counter()
    for _ in range(iters):
        sig = kp.sign(msg)
    t_sign = (time.perf_counter() - t0) / iters
    t0 = time.perf_counter()
    for _ in range(iters):
        verify(kp.pk, sig, msg)
    t_verify = (time.perf_counter() - t0) / iters
    return t_sign, t_verify


# Threshold seed
_CURVE = ec.SECP256R1()
_P = 2**256 - 2**224 + 2**192 + 2**96 - 1
_N = 0xffffffff00000000ffffffffffffffffbce6faada7179e84f3b9cac2fc632551
_B = 0x5ac635d8aa3a93e7b3ebbd55769886bc651d06b0cc53b0f63bce3c3e27d2604b

def _sha(*parts):
    h = hashlib.sha256()
    for p in parts:
        if isinstance(p, int): p = p.to_bytes(32, "big")
        h.update(len(p).to_bytes(4, "big")); h.update(p)
    return h.digest()

def _add(P1, P2):
    if P1 is None: return P2
    if P2 is None: return P1
    (x1, y1), (x2, y2) = P1, P2
    if x1 == x2:
        if (y1 + y2) % _P == 0: return None
        lam = (3 * x1 * x1 - 3) * pow(2 * y1, _P - 2, _P) % _P
    else:
        lam = (y2 - y1) * pow(x2 - x1, _P - 2, _P) % _P
    x3 = (lam * lam - x1 - x2) % _P
    return (x3, (lam * (x1 - x3) - y1) % _P)

def mul_G(k):
    k %= _N
    if k == 0: return None
    pn = ec.derive_private_key(k, _CURVE).public_key().public_numbers()
    return (pn.x, pn.y)

def _xmul(k, P):
    priv = ec.derive_private_key(k, _CURVE)
    pub = ec.EllipticCurvePublicNumbers(P[0], P[1], _CURVE).public_key()
    return int.from_bytes(priv.exchange(ec.ECDH(), pub), "big")

def mul(k, P):
    k %= _N
    if k == 0 or P is None: return None
    x = _xmul(k, P)
    y = pow((x * x * x - 3 * x + _B) % _P, (_P + 1) // 4, _P)
    cand = (x, y)
    if k + 1 == _N: return cand if _add(cand, P) is None else (x, _P - y)
    x2 = _xmul(k + 1, P)
    s = _add(cand, P)
    return cand if s is not None and s[0] == x2 else (x, (_P - y) % _P)

def ts_hash_to_point(*parts):
    ctr = 0
    while True:
        x = int.from_bytes(_sha(b"h2c", *parts, ctr), "big") % _P
        rhs = (x * x * x - 3 * x + _B) % _P
        y = pow(rhs, (_P + 1) // 4, _P)
        if y * y % _P == rhs:
            return (x, y if y % 2 == 0 else _P - y)
        ctr += 1

def ts_deal(n, t, seed):
    coeffs = [int.from_bytes(_sha(b"dealer", seed, i), "big") % _N for i in range(t)]
    shares = [sum(c * pow(j + 1, i, _N) for i, c in enumerate(coeffs)) % _N for j in range(n)]
    return shares, [mul_G(s) for s in shares]

def ts_share(xj, Hm, j, pub_j):
    sig = mul(xj, Hm)
    r = int.from_bytes(_sha(b"nonce", xj, Hm[0], Hm[1]), "big") % _N
    a1, a2 = mul_G(r), mul(r, Hm)
    c = int.from_bytes(_sha(b"dleq", pub_j[0], pub_j[1], Hm[0], Hm[1], sig[0], sig[1], a1[0], a1[1], a2[0], a2[1]), "big") % _N
    z = (r - c * xj) % _N
    return b"".join(v.to_bytes(32, "big") for v in (sig[0], sig[1], c, z))

def ts_verify(blob, Hm, pub_j):
    sx, sy, c, z = (int.from_bytes(blob[i:i + 32], "big") for i in range(0, 128, 32))
    sig = (sx, sy)
    a1 = _add(mul_G(z), mul(c, pub_j))
    a2 = _add(mul(z, Hm), mul(c, sig))
    if a1 is None or a2 is None: return False
    c2 = int.from_bytes(_sha(b"dleq", pub_j[0], pub_j[1], Hm[0], Hm[1], sx, sy, a1[0], a1[1], a2[0], a2[1]), "big") % _N
    return c2 == c

def ts_combine(items):
    ids = [j + 1 for j, _ in items]
    out = None
    for (j, blob), xi in zip(items, ids):
        num = den = 1
        for xm in ids:
            if xm != xi:
                num = num * xm % _N
                den = den * (xm - xi) % _N
        lam = num * pow(den, _N - 2, _N) % _N
        sig = (int.from_bytes(blob[:32], "big"), int.from_bytes(blob[32:64], "big"))
        out = _add(out, mul(lam, sig))
    return out


def seed_point(e, hC):
    return ts_hash_to_point(b"seed", int(e), hC)


def seed_from_shares(items):
    pt = ts_combine(sorted(items))
    return H(b"seed", pt[0].to_bytes(32, "big"), pt[1].to_bytes(32, "big"))


def benchmark_seed_verify(iters=20):
    shares, pubs = ts_deal(1, 1, b"bench")
    Hm = seed_point(0, b"bench")
    blob = ts_share(shares[0], Hm, 0, pubs[0])
    t0 = time.perf_counter()
    for _ in range(iters):
        ts_verify(blob, Hm, pubs[0])
    return (time.perf_counter() - t0) / iters


# Merkle tree
_NODE = b"\x01"


def merkle_levels(leaves):
    levels = [list(leaves)]
    while len(levels[-1]) > 1:
        cur = levels[-1]
        nxt = [sha(_NODE + cur[i] + cur[i + 1]) for i in range(0, len(cur) - 1, 2)]
        if len(cur) % 2:
            nxt.append(cur[-1])
        levels.append(nxt)
    return levels


def merkle_root(leaves):
    if not leaves:
        return sha(b"empty")
    return merkle_levels(leaves)[-1][0]


def merkle_proof(levels, idx):
    proof = []
    for lvl in levels[:-1]:
        sib = idx ^ 1
        if sib < len(lvl):
            proof.append((lvl[sib], sib < idx))
        idx //= 2
    return proof


def merkle_verify(leaf, proof, root):
    h = leaf
    for sib, is_left in proof:
        h = sha(_NODE + sib + h) if is_left else sha(_NODE + h + sib)
    return h == root


# Verifiable data model


REJECTED, PARTIAL, MATCHED = 0, 1, 2
CLASS_NAMES = ["Rejected", "Partial", "Matched"]
PASS, FAIL = 1, 0


def quantize(x):
    return np.clip(np.rint(127.0 * x), -127, 127).astype(np.int8)


def dequantize(q):
    x = q.astype(np.float32)
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(n, 1e-12)


def leaf_hashes(meta, ids, hI, hT, qI, qT):
    c, b, v = meta
    return [H(b"leaf", c, b, v, ids[i], hI[i], hT[i], qI[i], qT[i]) for i in range(len(ids))]


@dataclass(frozen=True)
class Commitment:
    c: str
    b: str
    v: int
    e: int
    m: int
    root: bytes
    hE: bytes
    prev: bytes = b""
    phi: bytes = b""

    def digest(self):
        return H(b"commit", self.c, self.b, self.v, self.e, self.m, self.root, self.hE, self.prev, self.phi)

    @property
    def key(self):
        return (self.c, self.b, self.v)


@dataclass
class Decision:
    hC: bytes
    outcome: int
    labels: np.ndarray = None
    scores: np.ndarray = None
    evidence: int = -1

    def encode(self):
        if self.outcome == FAIL:
            return b"D" + self.hC + bytes([FAIL])
        return (b"D" + self.hC + bytes([PASS]) + self.labels.astype(np.uint8).tobytes()
                + self.scores.astype("<i4").tobytes())

    def digest(self):
        return sha(self.encode())


# BLS signatures

BLS_R = 0x73EDA753299D7D483339D80809A1D80553BDA402FFFE5BFEFFFFFFFF00000001
_BLS = None


class _BlspyBLS:
    name = "blspy"

    def __init__(self):
        from blspy import G1Element, G2Element, PopSchemeMPL
        self.G1, self.G2, self.S = G1Element, G2Element, PopSchemeMPL

    def keygen(self, seed):
        return self.S.key_gen(H(b"bls-ikm", seed))

    def pk(self, sk):
        return bytes(sk.get_g1())

    def sign(self, sk, msg):
        return bytes(self.S.sign(sk, msg))

    def aggregate(self, sigs):
        return bytes(self.S.aggregate([self.G2.from_bytes(x) for x in sigs]))

    def fast_verify(self, pks, msg, sig):
        try:
            return bool(self.S.fast_aggregate_verify([self.G1.from_bytes(p) for p in pks], msg,
                                                     self.G2.from_bytes(sig)))
        except Exception:
            return False


class _MilagroBLS:
    name = "milagro_bls_binding"

    def __init__(self):
        import milagro_bls_binding as m
        self.m = m

    def keygen(self, seed):
        return (int.from_bytes(H(b"bls-sk", seed), "big") % (BLS_R - 1) + 1).to_bytes(32, "big")

    def pk(self, sk):
        return bytes(self.m.SkToPk(sk))

    def sign(self, sk, msg):
        return bytes(self.m.Sign(sk, msg))

    def aggregate(self, sigs):
        return bytes(self.m.Aggregate(list(sigs)))

    def fast_verify(self, pks, msg, sig):
        try:
            return bool(self.m.FastAggregateVerify(list(pks), msg, sig))
        except Exception:
            return False


class _PyEccBLS:
    name = "py_ecc (pure Python, very slow)"

    def __init__(self):
        from py_ecc.bls import G2ProofOfPossession
        self.b = G2ProofOfPossession

    def keygen(self, seed):
        return int.from_bytes(H(b"bls-sk", seed), "big") % (BLS_R - 1) + 1

    def pk(self, sk):
        return bytes(self.b.SkToPk(sk))

    def sign(self, sk, msg):
        return bytes(self.b.Sign(sk, msg))

    def aggregate(self, sigs):
        return bytes(self.b.Aggregate(list(sigs)))

    def fast_verify(self, pks, msg, sig):
        try:
            return bool(self.b.FastAggregateVerify(list(pks), msg, sig))
        except Exception:
            return False


class _MockBLS:
    name = "mock (insecure, testing only)"

    def keygen(self, seed):
        return H(b"mock-sk", seed)

    def pk(self, sk):
        return sk

    def sign(self, sk, msg):
        return int.from_bytes(H(sk, msg), "big").to_bytes(33, "big")

    def aggregate(self, sigs):
        return (sum(int.from_bytes(x, "big") for x in sigs) % (1 << 264)).to_bytes(33, "big")

    def fast_verify(self, pks, msg, sig):
        return sum(int.from_bytes(H(p, msg), "big") for p in pks) % (1 << 264) == int.from_bytes(sig, "big")


def load_bls():
    global _BLS
    if _BLS is not None:
        return _BLS
    makers = [_MockBLS] if os.environ.get("VERIVEC_BLS_MOCK") == "1" else [_BlspyBLS, _MilagroBLS, _PyEccBLS]
    errors = []
    for mk in makers:
        try:
            b = mk()
        except Exception as ex:
            errors.append(f"{mk.name}: {ex}")
            continue
        sks = [b.keygen(bytes([i]) * 8) for i in range(3)]
        pks = [b.pk(k) for k in sks]
        msg = H(b"bls-self-test")
        agg = b.aggregate([b.sign(k, msg) for k in sks])
        if not (b.fast_verify(pks, msg, agg) and not b.fast_verify(pks[:2], msg, agg)
                and b.fast_verify(pks[:1], msg, b.sign(sks[0], msg))):
            errors.append(f"{mk.name}: self-test failed")
            continue
        _BLS = b
        return b
    raise SystemExit("--sig bls needs a BLS library. Install one:  pip install blspy   "
                     "(or: pip install milagro-bls-binding).  Details: " + "; ".join(errors))


def config_digest(epoch):
    th = json.dumps({k: (v.item() if hasattr(v, "item") else v) for k, v in epoch.thresholds.items()},
                    sort_keys=True)
    comm = json.dumps(epoch.committees) if epoch.committees else ""
    parts = [b"config", int(epoch.e), epoch.hE, b"Q=clip(round(127x),-127,127),int8", epoch.gallery_root,
             epoch.anchor_root, th, int(epoch.K), repr(float(epoch.eta)), int(epoch.k_sample), int(epoch.quorum),
             comm, int(epoch.m_max), epoch.admit, epoch.quorum_mode]
    parts += list(epoch.validator_pks) + list(epoch.validator_bls_pks or [])
    return H(*parts)


def vote_message(e, hC, hD):
    return H(b"vote", e, hC, hD)


def hs_vote_message(phase, e, hC, hD):
    return H(b"hsvote", phase, e, hC, hD)


def pbft_message(kind, e, hC, hD):
    return H(b"pbft", kind, e, hC, hD)


def seed_message(e, hC):
    return H(b"seed", e, hC)


@dataclass
class Epoch:
    e: int
    hE: bytes
    K: int
    eta: float
    k_sample: int
    n: int
    f: int
    gallery_ids: np.ndarray
    gI: np.ndarray
    gT: np.ndarray
    gallery_root: bytes = b""
    anchor_root: bytes = b""
    thresholds: dict = field(default_factory=dict)
    validator_pks: list = field(default_factory=list)
    quorum: int = 0
    seed_pub: list = field(default_factory=list)
    f_bft: int = 0
    committees: list = None
    validator_bls_pks: list = field(default_factory=list)
    m_max: int = 0
    phi: bytes = b""
    admit: str = "partial"
    quorum_mode: str = "majority"

    def __post_init__(self):
        self.gIf = self.gI.astype(np.float32)
        self.gTf = self.gT.astype(np.float32)


# Shared storage


_SYN_WORLDS = {}


class SynImage(tuple):
    __slots__ = ()


# Parallel I/O
_IO = {"threads": min(8, os.cpu_count() or 1), "pool": None, "lock": threading.Lock()}


def set_io_threads(n):
    _IO["threads"] = max(1, int(n))


def io_pool():
    with _IO["lock"]:
        if _IO["pool"] is None:
            from concurrent.futures import ThreadPoolExecutor
            _IO["pool"] = ThreadPoolExecutor(max_workers=_IO["threads"], thread_name_prefix="verivec-io")
        return _IO["pool"]


def pmap(fn, items):
    items = list(items)
    if _IO["threads"] <= 1 or len(items) < 8:
        return [fn(x) for x in items]
    first = items[0]
    if isinstance(first, (bytes, bytearray)):
        if sum(len(x) for x in items) < 65536 * len(items):
            return [fn(x) for x in items]
    elif not isinstance(first, str):
        return [fn(x) for x in items]
    return list(io_pool().map(fn, items))


def load_raw_image(img):
    if isinstance(img, (bytes, bytearray)):
        return bytes(img)
    if isinstance(img, SynImage):
        wseed, concepts, nseed, nbytes = img
        return _SYN_WORLDS[wseed].make_image(concepts, nseed, nbytes)
    with open(img, "rb") as fh:
        return fh.read()


@dataclass
class StagedBatch:
    commitment: object
    signature: bytes
    contributor_pk: bytes
    ids: list
    hI: list
    hT: list
    qI: np.ndarray
    qT: np.ndarray
    images: list
    texts: list


@dataclass
class SharedStorage:
    staging: dict = field(default_factory=dict)
    verified: dict = field(default_factory=dict)
    certificates: dict = field(default_factory=dict)
    history: dict = field(default_factory=dict)
    unverified: dict = field(default_factory=dict)
    evidence: list = field(default_factory=list)
    published: dict = field(default_factory=dict)
    banned: set = field(default_factory=set)
    ban_on_fail: bool = False
    commitments: dict = field(default_factory=dict)

    def release(self, key):
        sb = self.staging.get(key)
        if sb is not None:
            sb.ids = sb.hI = sb.hT = sb.qI = sb.qT = sb.images = sb.texts = None

    def stage(self, sb):
        key = sb.commitment.key
        if sb.commitment.c in self.banned:
            return False
        old = self.staging.get(key)
        if old is not None and old.commitment.digest() != sb.commitment.digest():
            self.evidence.append(("two commitments for one batch version", key,
                                  (old.commitment, old.signature), (sb.commitment, sb.signature)))
            return False
        self.staging[key] = sb
        return True

    def fetch_commitment(self, key):
        sb = self.staging[key]
        return sb.commitment, sb.signature, sb.contributor_pk

    def fetch_embeddings(self, key):
        sb = self.staging[key]
        return list(sb.ids), list(sb.hI), list(sb.hT), sb.qI.copy(), sb.qT.copy()

    def fetch_raw(self, key, idx):
        sb = self.staging[key]
        return pmap(load_raw_image, [sb.images[i] for i in idx]), [sb.texts[i] for i in idx]

    def head_info(self, key):
        C = self.staging[key].commitment
        hist = self.history.get((C.c, C.b), [])
        if not hist:
            return None, None
        last = hist[-1]
        return self.commitments.get(last["hC"]), self.certificates.get(last["hC"])


# Encoders


_NULL = NullTimer()


def _normalize(x):
    return (x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)).astype(np.float32)


# Synthetic encoder
class SyntheticWorld:

    MAGIC = b"SYNIMG01"

    def __init__(self, d=512, latent=64, n_concepts=300, gap=0.3, img_noise=0.35,
                 txt_noise=0.35, seed=0):
        rng = np.random.default_rng(seed)
        self.seed = seed
        _SYN_WORLDS[seed] = self
        self.d, self.latent, self.n_concepts = d, latent, n_concepts
        self.concepts = (rng.standard_normal((n_concepts, latent)) / np.sqrt(latent)).astype(np.float32)
        P = rng.standard_normal((latent, d)) / np.sqrt(latent)
        PI = rng.standard_normal((latent, d)) / np.sqrt(latent)
        PT = rng.standard_normal((latent, d)) / np.sqrt(latent)
        self.WI = (P + gap * PI).astype(np.float32)
        self.WT = (P + gap * PT).astype(np.float32)
        self.img_noise, self.txt_noise = img_noise, txt_noise

    def concept_latent(self, concept_ids, noise, noise_seed):
        z = self.concepts[list(concept_ids)].sum(0) / np.sqrt(len(concept_ids))
        r = np.random.default_rng(noise_seed)
        return (z + noise * r.standard_normal(self.latent) / np.sqrt(self.latent)).astype(np.float32)

    def make_image(self, concept_ids, noise_seed, image_bytes):
        z = self.concept_latent(concept_ids, self.img_noise, noise_seed)
        body = self.MAGIC + z.tobytes()
        pad = max(0, image_bytes - len(body))
        filler = np.random.default_rng(noise_seed + 7).integers(0, 256, pad, dtype=np.uint8).tobytes()
        return body + filler

    def make_caption(self, concept_ids, noise_seed):
        names = [f"concept-{c}" for c in concept_ids]
        listed = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
        return f"a scene with {listed} [n={noise_seed}]"

    def weights_hash(self):
        return H(b"synthetic-encoder", self.WI, self.WT, self.concepts)


class SyntheticEncoder:

    _CAP = re.compile(r"concept-(\d+)")
    _SEED = re.compile(r"\[n=(\d+)\]")

    def __init__(self, world, deviation=0.0, seed=0):
        self.w, self.deviation = world, deviation
        self.rng = np.random.default_rng(seed)
        self.d = world.d

    def _jitter(self, x):
        if self.deviation > 0:
            x = x + self.deviation * self.rng.standard_normal(x.shape).astype(np.float32) / np.sqrt(self.d)
        return x

    def encode_images(self, raws, timer=_NULL, key="encode_image"):
        with timer(key + ".decode"):
            L = self.w.latent
            Z = np.stack([np.frombuffer(r[8:8 + 4 * L], dtype=np.float32) for r in raws]) if raws else np.zeros((0, L), np.float32)
        with timer(key + ".forward"):
            X = self._jitter(Z @ self.w.WI)
        with timer(key + ".normalize"):
            return _normalize(X)

    def encode_texts(self, texts, timer=_NULL, key="encode_text"):
        with timer(key + ".decode"):
            Z = []
            for t in texts:
                ids = [int(c) for c in self._CAP.findall(t)] or [0]
                m = self._SEED.search(t)
                Z.append(self.w.concept_latent(ids, self.w.txt_noise, int(m.group(1)) if m else 0))
            Z = np.stack(Z) if Z else np.zeros((0, self.w.latent), np.float32)
        with timer(key + ".forward"):
            X = self._jitter(Z @ self.w.WT)
        with timer(key + ".normalize"):
            return _normalize(X)

    def weights_hash(self):
        return self.w.weights_hash()


# CLIP encoder
class ClipEncoder:

    def __init__(self, model_name="ViT-B-32", pretrained="openai", device=None,
                 precision="fp32", batch_size=256):
        import torch

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if precision == "fp16" else torch.float32
        if self.device == "cpu" and self.dtype == torch.float16:
            self.dtype = torch.float32
        self.batch_size = batch_size
        try:
            import open_clip

            model, _, preprocess = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
            self.tokenizer = open_clip.get_tokenizer(model_name)
            self.backend = "open_clip"
            self.preprocess = preprocess
        except ImportError:
            from transformers import CLIPModel, CLIPProcessor

            hf_name = "openai/clip-vit-base-patch32"
            model = CLIPModel.from_pretrained(hf_name)
            self.processor = CLIPProcessor.from_pretrained(hf_name)
            self.backend = "transformers"
        self.model = model.to(self.device, dtype=self.dtype).eval()
        self.d = 512

    def _sync(self):
        if self.device.startswith("cuda"):
            self.torch.cuda.synchronize()

    def _decode_one(self, b):
        from PIL import Image

        im = Image.open(io.BytesIO(b)).convert("RGB")
        return self.preprocess(im) if self.backend == "open_clip" else im

    def encode_images(self, raws, timer=_NULL, key="encode_image"):
        torch = self.torch
        out = []
        parallel = _IO["threads"] > 1 and len(raws) > 1
        if parallel:
            futs = [io_pool().submit(self._decode_one, b) for b in raws]
        for s in range(0, len(raws), self.batch_size):
            chunk = raws[s:s + self.batch_size]
            with timer(key + ".decode"):
                if parallel:
                    items = [f.result() for f in futs[s:s + self.batch_size]]
                    futs[s:s + self.batch_size] = [None] * len(items)
                else:
                    items = [self._decode_one(b) for b in chunk]
                if self.backend == "open_clip":
                    pix = torch.stack(items)
                else:
                    pix = self.processor(images=items, return_tensors="pt")["pixel_values"]
            with timer(key + ".forward"):
                with torch.no_grad():
                    pix = pix.to(self.device, dtype=self.dtype)
                    if self.backend == "open_clip":
                        f = self.model.encode_image(pix)
                    else:
                        f = self.model.get_image_features(pixel_values=pix)
                    f = f.float().cpu().numpy()
                self._sync()
            with timer(key + ".normalize"):
                out.append(_normalize(f))
        return np.concatenate(out) if out else np.zeros((0, self.d), np.float32)

    def encode_texts(self, texts, timer=_NULL, key="encode_text"):
        torch = self.torch
        out = []
        for s in range(0, len(texts), self.batch_size):
            chunk = texts[s:s + self.batch_size]
            with timer(key + ".decode"):
                if self.backend == "open_clip":
                    tok = self.tokenizer(chunk)
                else:
                    tok = self.processor(text=chunk, padding=True, truncation=True, return_tensors="pt")
            with timer(key + ".forward"):
                with torch.no_grad():
                    if self.backend == "open_clip":
                        f = self.model.encode_text(tok.to(self.device))
                    else:
                        tok = {k: v.to(self.device) for k, v in tok.items()}
                        f = self.model.get_text_features(**tok)
                    f = f.float().cpu().numpy()
                self._sync()
            with timer(key + ".normalize"):
                out.append(_normalize(f))
        return np.concatenate(out) if out else np.zeros((0, self.d), np.float32)

    def weights_hash(self):
        import hashlib

        h = hashlib.sha256()
        for name, t in sorted(self.model.state_dict().items()):
            h.update(name.encode())
            h.update(t.detach().float().cpu().numpy().tobytes())
        h.update(self.backend.encode())
        return h.digest()


class CachedEncoder:

    def __init__(self, enc):
        self.enc, self.d = enc, enc.d
        self.cache = {}

    def _run(self, kind, items, keys, timer, key):
        missing = [i for i, k in enumerate(keys) if (kind, k) not in self.cache]
        if missing:

            t = Timer()
            fn = self.enc.encode_images if kind == "I" else self.enc.encode_texts
            X = fn([items[i] for i in missing], t, key)
            per = {k: v / len(missing) for k, v in t.sec.items()}
            for row, i in enumerate(missing):
                self.cache[(kind, keys[i])] = (X[row], per)
        for k in keys:
            for tk, sec in self.cache[(kind, k)][1].items():
                timer.add(tk, sec, calls=0)
        return np.stack([self.cache[(kind, k)][0] for k in keys]) if keys else np.zeros((0, self.d), np.float32)

    def encode_images(self, raws, timer=_NULL, key="encode_image", keys=None):
        keys = keys or [H(r) for r in raws]
        return self._run("I", raws, keys, timer, key)

    def encode_texts(self, texts, timer=_NULL, key="encode_text", keys=None):
        keys = keys or texts
        return self._run("T", texts, keys, timer, key)

    def weights_hash(self):
        return self.enc.weights_hash()


_DISK_CACHES = []


class DiskEmbeddingCache:

    def __init__(self, enc, cache_dir, tag):
        self.enc, self.d = enc, enc.d
        self.dir = os.path.join(cache_dir, tag)
        os.makedirs(self.dir, exist_ok=True)
        self.cache = {}
        self.new = {}
        self.hits = self.misses = 0
        self.lock = threading.Lock()
        for fn in sorted(os.listdir(self.dir)):
            if fn.endswith(".pkl"):
                try:
                    with open(os.path.join(self.dir, fn), "rb") as fh:
                        self.cache.update(pickle.load(fh))
                except Exception as ex:
                    print(f"[cache] skipping {fn}: {ex}")
        _DISK_CACHES.append(self)
        print(f"[cache] {len(self.cache)} embeddings loaded from {self.dir}", flush=True)

    def __getattr__(self, name):
        return getattr(self.enc, name)

    def _run(self, kind, items, keys, timer, key):
        with self.lock:
            missing = [i for i, k in enumerate(keys) if (kind, k) not in self.cache]
            self.misses += len(missing)
            self.hits += len(keys) - len(missing)
            if missing:
                t = Timer()
                fn = self.enc.encode_images if kind == "I" else self.enc.encode_texts
                X = fn([items[i] for i in missing], t, "x")
                per = {k.split(".", 1)[1]: v / len(missing) for k, v in t.sec.items()}
                for row, i in enumerate(missing):
                    entry = (X[row].astype(np.float32), per)
                    self.cache[(kind, keys[i])] = entry
                    self.new[(kind, keys[i])] = entry
                if len(self.new) >= 20000:
                    self._save()
            out = []
            for k in keys:
                vec, per = self.cache[(kind, k)]
                for suffix, sec in per.items():
                    timer.add(f"{key}.{suffix}", sec)
                out.append(vec)
        return np.stack(out) if out else np.zeros((0, self.d), np.float32)

    def encode_images(self, raws, timer=_NULL, key="encode_image", keys=None):
        return self._run("I", raws, keys or [H(r) for r in raws], timer, key)

    def encode_texts(self, texts, timer=_NULL, key="encode_text", keys=None):
        return self._run("T", texts, keys or [H(t) for t in texts], timer, key)

    def weights_hash(self):
        return self.enc.weights_hash()

    def _save(self):
        if not self.new:
            return
        import uuid

        path = os.path.join(self.dir, f"part-{uuid.uuid4().hex}.pkl")
        with open(path + ".tmp", "wb") as fh:
            pickle.dump(self.new, fh, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(path + ".tmp", path)
        self.new = {}

    def save(self):
        with self.lock:
            self._save()


def save_embedding_caches(report=True):
    for c in _DISK_CACHES:
        c.save()
        if report and (c.hits or c.misses):
            print(f"[cache] {c.hits} encodings reused, {c.misses} computed and saved ({c.dir}). "
                  f"Reused encodings are charged the time measured when they were first computed.", flush=True)


def with_disk_cache(a, enc, device, precision):
    if not getattr(a, "emb_cache", None):
        return enc
    devtype = "cuda" if str(device).startswith("cuda") else "cpu"
    tag = re.sub(r"[^A-Za-z0-9_.-]", "_", f"{a.clip_model}_{a.clip_pretrained}_{precision}_{devtype}")
    return DiskEmbeddingCache(enc, a.emb_cache, tag)


class HostSharedEncoder:

    def __init__(self, enc, folder, mode="any"):
        self._enc = enc if not callable(enc) or hasattr(enc, "encode_images") else None
        self._factory = None if self._enc is not None else enc
        self.mode = mode
        self.dir = folder
        os.makedirs(self.dir, exist_ok=True)
        self.cache = {}
        self.computed = self.reused = 0
        self.waiter = None

    @property
    def enc(self):
        if self._enc is None:
            self._enc = self._factory()
        return self._enc

    @property
    def d(self):
        return self.enc.d

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self.enc, name)

    def _run(self, kind, items, keys, timer, key):
        if not keys:
            return np.zeros((0, self.d), np.float32)
        call_id = hashlib.sha256(kind.encode() + b"".join(
            k if isinstance(k, bytes) else str(k).encode() for k in keys)).hexdigest()[:40]
        path = os.path.join(self.dir, f"{kind}-{call_id}.pkl")
        if self.mode == "reader":
            t_end = time.time() + 1800
            while not os.path.exists(path):
                if time.time() > t_end:
                    raise RuntimeError("waited 30 min for this machine's encoder validator; is it running?")
                if self.waiter is not None:
                    self.waiter()
                else:
                    time.sleep(0.002)
        if not os.path.exists(path):
            import fcntl

            with open(path + ".lock", "w") as lk:
                fcntl.flock(lk, fcntl.LOCK_EX)
                try:
                    if not os.path.exists(path):
                        t = Timer()
                        fn = self.enc.encode_images if kind == "I" else self.enc.encode_texts
                        X = fn(list(items), t, "x")
                        per = {k.split(".", 1)[1]: v for k, v in t.sec.items()}
                        with open(path + ".tmp", "wb") as fh:
                            pickle.dump((X.astype(np.float32), per), fh, protocol=pickle.HIGHEST_PROTOCOL)
                        os.replace(path + ".tmp", path)
                        self.computed += len(keys)
                        for suffix, sec in per.items():
                            timer.add(f"{key}.{suffix}", sec)
                        return X.astype(np.float32)
                finally:
                    fcntl.flock(lk, fcntl.LOCK_UN)
        with open(path, "rb") as fh:
            X, per = pickle.load(fh)
        self.reused += len(keys)
        for suffix, sec in per.items():
            timer.add(f"{key}.{suffix}", sec)
        return X

    def encode_images(self, raws, timer=_NULL, key="encode_image", keys=None):
        return self._run("I", raws, keys or [H(r) for r in raws], timer, key)

    def encode_texts(self, texts, timer=_NULL, key="encode_text", keys=None):
        return self._run("T", texts, keys or [H(t) for t in texts], timer, key)

    def weights_hash(self):
        return self.enc.weights_hash()


class HostSharedGrader:

    def __init__(self, folder, mode="any"):
        self.dir, self.mode = folder, mode
        os.makedirs(self.dir, exist_ok=True)
        self.waiter = None
        self.computed = self.reused = 0

    def features(self, hC, qI, qT, gI, gT, K, timer=_NULL, prefix="grade"):
        path = os.path.join(self.dir, f"grade-{hC.hex()[:40]}.pkl")
        if self.mode == "reader":
            t_end = time.time() + 1800
            while not os.path.exists(path):
                if time.time() > t_end:
                    raise RuntimeError("waited 30 min for this machine's grading validator; is it running?")
                if self.waiter is not None:
                    self.waiter()
                else:
                    time.sleep(0.002)
        if not os.path.exists(path):
            import fcntl

            with open(path + ".lock", "w") as lk:
                fcntl.flock(lk, fcntl.LOCK_EX)
                try:
                    if not os.path.exists(path):
                        t = Timer()
                        out = grade_features(qI, qT, gI, gT, K, t, prefix)
                        with open(path + ".tmp", "wb") as fh:
                            pickle.dump((out, dict(t.sec)), fh, protocol=pickle.HIGHEST_PROTOCOL)
                        os.replace(path + ".tmp", path)
                        self.computed += 1
                        for k, v in t.sec.items():
                            timer.add(k, v)
                        return out
                finally:
                    fcntl.flock(lk, fcntl.LOCK_UN)
        with open(path, "rb") as fh:
            out, sec = pickle.load(fh)
        self.reused += 1
        for k, v in sec.items():
            timer.add(k, v)
        return out


def staging_file(a, key):
    name = re.sub(r"[^A-Za-z0-9_.-]", "_", f"{key[0]}_{key[1]}_v{key[2]}") + ".pkl"
    return os.path.join(a.staging_dir, a._run_token, name)


def host_share_folder(a):
    base = a.share_dir or os.path.join(tempfile.gettempdir(), "verivec_share")
    return os.path.join(base, a._run_token)


# Datasets


@dataclass
class Pair:
    rid: str
    image: object
    text: str
    label: int


@dataclass
class Split:
    name: str
    gallery: list
    anchors: list
    records: list

    def describe(self):
        def count(ps):
            c = np.bincount([p.label for p in ps], minlength=3)
            return f"{len(ps)} (matched {c[MATCHED]}, partial {c[PARTIAL]}, mismatched {c[REJECTED]})"
        return (f"dataset={self.name}\n  gallery: {len(self.gallery)}\n"
                f"  anchors: {count(self.anchors)}\n  records: {count(self.records)}")


def _draw_labels(n, noise_rate, partial_share, rng):
    u = rng.random(n)
    p_part = noise_rate * partial_share
    return np.where(u < 1 - noise_rate, MATCHED, np.where(u < 1 - noise_rate + p_part, PARTIAL, REJECTED))


# Synthetic dataset
def make_synthetic(world, n_records=5000, gallery_size=1000, anchors_per_class=300,
                   noise_rate=0.4, partial_share=0.5, concepts_per_item=3,
                   image_bytes=20000, seed=0):
    rng = np.random.default_rng(seed)
    nc, k = world.n_concepts, concepts_per_item
    counter = [0]

    def new_seed():
        counter[0] += 1
        return seed * 10_000_000 + counter[0]

    def others(exclude, count):
        out = []
        while len(out) < count:
            c = int(rng.integers(nc))
            if c not in exclude and c not in out:
                out.append(c)
        return out

    def make_pair(rid, label):
        img_c = [int(c) for c in rng.choice(nc, k, replace=False)]
        if label == MATCHED:
            txt_c = img_c
        elif label == PARTIAL:
            shared = int(rng.integers(1, k))
            txt_c = [int(c) for c in rng.choice(img_c, shared, replace=False)] + others(img_c, k - shared)
        else:
            txt_c = others(img_c, k)
        image = SynImage((world.seed, tuple(img_c), new_seed(), image_bytes))
        return Pair(rid, image, world.make_caption(txt_c, new_seed()), int(label))

    gallery = [make_pair(f"g{i}", MATCHED) for i in range(gallery_size)]
    anchors = [make_pair(f"a{c}_{i}", c) for c in (MATCHED, PARTIAL, REJECTED)
               for i in range(anchors_per_class)]
    labels = _draw_labels(n_records, noise_rate, partial_share, rng)
    records = [make_pair(f"r{i}", labels[i]) for i in range(n_records)]
    return Split("synthetic", gallery, anchors, records)


# MS-COCO dataset
def _image_index(images_dir):
    idx = {}
    for fn in os.listdir(images_dir):
        if fn.lower().endswith((".jpg", ".jpeg", ".png")):
            nums = re.findall(r"(\d+)", fn)
            if nums:
                idx[int(nums[-1])] = os.path.join(images_dir, fn)
    return idx


def _read_cxc_sits(path, captions_by_ann, captions_by_image, karpathy):
    rows = []
    with open(path, newline="") as fh:
        for row in csv.reader(fh):
            if not row or not re.search(r"\d", row[0]):
                continue
            try:
                score = float(row[2])
            except ValueError:
                continue
            img_id = int(re.findall(r"(\d+)", row[0])[-1])
            ck = row[1].strip()
            caption = None
            if "#" in ck:
                fname, k = ck.rsplit("#", 1)
                cap_img = int(re.findall(r"(\d+)", fname)[-1])
                k = int(k)
                if karpathy is not None and cap_img in karpathy and k < len(karpathy[cap_img]):
                    caption = karpathy[cap_img][k]
                elif k < len(captions_by_image.get(cap_img, [])):
                    caption = captions_by_image[cap_img][k]
            elif ck.isdigit():
                caption = captions_by_ann.get(int(ck))
            if caption is not None:
                rows.append((img_id, caption, score, row[-1]))
    return rows


def _as_list(x):
    return [] if x is None else list(x) if isinstance(x, (list, tuple)) else [x]


def make_coco(images_dir, captions_json, instances_json=None, cxc_sits=None, karpathy_json=None,
              max_images=None, gallery_size=1000, anchors_per_class=300, noise_rate=0.4,
              partial_share=0.5, partial_source="auto", partial_range=(2.0, 4.0), seed=0,
              captions_per_image=1, max_records=None, donors_records_only=False):
    rng = np.random.default_rng(seed)
    captions_by_image = defaultdict(list)
    captions_by_ann = {}
    for cj in _as_list(captions_json):
        with open(cj) as fh:
            caps = json.load(fh)
        for a in sorted(caps["annotations"], key=lambda a: a["id"]):
            captions_by_image[a["image_id"]].append(a["caption"].strip())
            captions_by_ann[a["id"]] = a["caption"].strip()
        del caps

    paths = {}
    for d in _as_list(images_dir):
        paths.update(_image_index(d))
    ids = sorted(i for i in captions_by_image if i in paths)
    if not ids:
        raise SystemExit("No images from the captions file were found in --coco-images.")
    rng.shuffle(ids)

    cats = None
    if instances_json:
        cats = defaultdict(set)
        for ij in _as_list(instances_json):
            with open(ij) as fh:
                inst = json.load(fh)
            for a in inst["annotations"]:
                cats[a["image_id"]].add(a["category_id"])
            del inst

    karpathy = None
    if karpathy_json:
        with open(karpathy_json) as fh:
            kj = json.load(fh)
        karpathy = {int(im.get("cocoid", -1)): [s["raw"].strip() for s in im["sentences"]] for im in kj["images"]}

    if partial_source == "auto":
        partial_source = "cxc" if cxc_sits else ("category" if cats else "truncate")
    print(f"[coco] partial pairs from: {partial_source}")

    cxc_partial = defaultdict(list)
    if partial_source == "cxc":
        lo, hi = partial_range
        for img_id, cap, score, method in _read_cxc_sits(cxc_sits, captions_by_ann, captions_by_image, karpathy):
            if lo <= score < hi and img_id in paths and cap not in captions_by_image[img_id]:
                cxc_partial[img_id].append(cap)
        print(f"[coco] CxC partial pairs available for {len(cxc_partial)} images")
        if not cxc_partial:
            raise SystemExit("No usable CxC rows. Check the file format (see README) or use --partial-source category.")

    if max_images:
        if partial_source == "cxc":
            first = [i for i in ids if i in cxc_partial]
            ids = (first + [i for i in ids if i not in cxc_partial])[:max(max_images, 0)]
            rng.shuffle(ids)
        else:
            ids = ids[:max_images]

    def capable(i):
        if partial_source == "cxc":
            return i in cxc_partial
        if partial_source == "category":
            return cats is not None and len(cats[i]) > 0
        return True

    plain = [i for i in ids if not capable(i)]
    able = [i for i in ids if capable(i)]

    def take(n, prefer_able):
        src_a, src_b = (able, plain) if prefer_able else (plain, able)
        out = []
        while len(out) < n and (src_a or src_b):
            out.append((src_a or src_b).pop())
        return out

    a = anchors_per_class
    gal_ids = take(gallery_size, False)
    anc_part = take(a, True)
    anc_other = take(2 * a, False)
    rec_ids = plain + able
    rng.shuffle(rec_ids)
    if len(gal_ids) < gallery_size or len(anc_other) < 2 * a or len(rec_ids) < 10:
        raise SystemExit("Not enough images for gallery, anchors and records; lower the sizes.")

    def own_caption(i):
        cs = captions_by_image[i]
        return cs[int(rng.integers(len(cs)))]

    all_ids = ids
    if donors_records_only:
        ref = set(gal_ids) | set(anc_part) | set(anc_other)
        all_ids = [i for i in ids if i not in ref]

    def mismatched_caption(i):
        for _ in range(100):
            j = all_ids[int(rng.integers(len(all_ids)))]
            if j != i and (cats is None or not (cats[i] & cats[j])):
                return own_caption(j)
        return None

    def partial_caption(i):
        if partial_source == "cxc":
            c = cxc_partial.get(i)
            return c[int(rng.integers(len(c)))] if c else None
        if partial_source == "category":
            if cats is None or not cats[i]:
                return None
            for _ in range(300):
                j = all_ids[int(rng.integers(len(all_ids)))]
                if j != i and (cats[i] & cats[j]) and cats[i] != cats[j]:
                    return own_caption(j)
            return None
        words = own_caption(i).split()
        return " ".join(words[:max(2, len(words) // 2)])

    def make(i, lab, prefix, k=None):
        if lab == MATCHED:
            t = own_caption(i) if k is None else captions_by_image[i][k]
        else:
            t = partial_caption(i) if lab == PARTIAL else mismatched_caption(i)
        rid = f"{prefix}{i}" if k is None else f"{prefix}{i}_{k}"
        return None if t is None else Pair(rid, paths[i], t, int(lab))

    gallery = [make(i, MATCHED, "g") for i in gal_ids]
    anchors = [make(i, PARTIAL, "a") for i in anc_part]
    anchors += [make(i, MATCHED, "a") for i in anc_other[:a]]
    anchors += [make(i, REJECTED, "a") for i in anc_other[a:]]

    cpi = max(1, min(int(captions_per_image), 5))
    items = [(i, k) for i in rec_ids for k in range(min(cpi, len(captions_by_image[i])))]
    order = rng.permutation(len(items))
    items = [items[o] for o in order]
    if max_records:
        if len(items) < max_records:
            print(f"[coco] only {len(items)} pairs available ({max_records} requested); "
                  f"add images or use --captions-per-image 5")
        items = items[:max_records]
    rec_labels = _draw_labels(len(items), noise_rate, partial_share, rng)
    want = int((rec_labels == PARTIAL).sum())
    rec_labels[rec_labels == PARTIAL] = MATCHED
    cand = [q for q, (i, _) in enumerate(items) if capable(i) and rec_labels[q] == MATCHED]
    cand = cand[:want]
    rec_labels[cand] = PARTIAL
    if len(cand) < want:
        print(f"[coco] only {len(cand)} partial records available ({want} requested)")
    records = [make(i, lab, "r", k if cpi > 1 else None) for (i, k), lab in zip(items, rec_labels)]

    dropped = sum(p is None for p in anchors + records)
    if dropped:
        print(f"[coco] dropped {dropped} pairs for which no caption of the requested kind was found")
    anchors = [p for p in anchors if p is not None]
    records = [p for p in records if p is not None]
    return Split("mscoco", gallery, anchors, records)


# Graded admission


_NULL = NullTimer()


def _topk_ids(S, K, exact):
    g = S.shape[1]
    if exact:
        key = S.astype(np.int64) * g + (g - 1 - np.arange(g, dtype=np.int64))
    else:
        key = S
    part = np.argpartition(-key, K - 1, axis=1)[:, :K]
    return np.sort(part, axis=1)


def _topk_mask(S, K):
    g = S.shape[1]
    kth = np.partition(S, g - K, axis=1)[:, g - K][:, None]
    gt = S > kth
    eq = S == kth
    n_gt = gt.sum(1)
    mask = gt | eq
    tie = np.flatnonzero(n_gt + eq.sum(1) > K)
    if len(tie):
        e = eq[tie]
        mask[tie] = gt[tie] | (e & (np.cumsum(e, axis=1) <= (K - n_gt[tie])[:, None]))
    return mask


class TorchGrader:

    def __init__(self, device):
        import torch

        self.torch, self.device = torch, torch.device(device)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.gal = None
        self.checked = False
        self.ok = True

    def _sync(self):
        if self.device.type == "cuda":
            self.torch.cuda.synchronize(self.device)

    def _mask(self, S, K):
        torch = self.torch
        kth = torch.topk(S, K, dim=1).values[:, -1:]
        gt = S > kth
        eq = S == kth
        n_gt = gt.sum(1)
        mask = gt | eq
        tie = torch.nonzero(n_gt + eq.sum(1) > K).flatten()
        if tie.numel():
            e = eq[tie]
            mask[tie] = gt[tie] | (e & (torch.cumsum(e.to(torch.int32), 1) <= (K - n_gt[tie])[:, None]))
        return mask

    def features(self, qI, qT, gI, gT, K, timer=_NULL, prefix="grade"):
        torch = self.torch
        if self.gal is None or self.gal[0] is not gI:
            self.gal = (gI, torch.from_numpy(gI).to(self.device), torch.from_numpy(gT).to(self.device))
        _, GI, GT = self.gal
        with timer(f"{prefix}/to_device"):
            I = torch.from_numpy(qI).to(self.device)
            T = torch.from_numpy(qT).to(self.device)
            self._sync()
        with timer(f"{prefix}/direct_similarity"):
            s = (I * T).sum(1)
            self._sync()
        with timer(f"{prefix}/partner_rank"):
            SIT = I @ GT.T
            STI = T @ GI.T
            r = torch.maximum(1 + (SIT > s[:, None]).sum(1), 1 + (STI > s[:, None]).sum(1))
            self._sync()
        if SETTINGS.get("feature") == "none":
            return (torch.round(s).to(torch.int64).cpu().numpy(), r.to(torch.int64).cpu().numpy(),
                    np.zeros(len(qI), dtype=np.int64))
        with timer(f"{prefix}/neighbor_search"):
            SI = I @ GI.T
            ST = T @ GT.T
            mI = self._mask(SI, K)
            mT = self._mask(ST, K)
            self._sync()
        with timer(f"{prefix}/neighbor_overlap"):
            if SETTINGS.get("feature") == "wovl":
                b = self._weighted_overlap(SI, mI, ST, mT, K)
            elif SETTINGS.get("feature") == "ndcg":
                b = (self._ndcg_side(SIT, ST, K) + self._ndcg_side(STI, SI, K)) // 2
            else:
                b = (mI & mT).sum(1)
            out = (torch.round(s).to(torch.int64).cpu().numpy(), r.to(torch.int64).cpu().numpy(),
                   b.to(torch.int64).cpu().numpy())
        return out

    def _ordered(self, S, mask, K):
        torch = self.torch
        ids = torch.nonzero(mask)[:, 1].view(S.shape[0], K)
        sc = S.gather(1, ids)
        order = torch.argsort(-sc, dim=1, stable=True)
        return ids.gather(1, order)

    def _ndcg_side(self, S_cross, S_intra, K):
        torch = self.torch
        disc = torch.from_numpy(_NDCG_DISC[:K]).to(self.device)
        rel = torch.clamp(torch.round(S_intra), min=0).to(torch.int64)
        ids = self._ordered(S_cross, self._mask(S_cross, K), K)
        dcg = (rel.gather(1, ids) * disc).sum(1)
        best = torch.topk(rel, K, dim=1).values
        idcg = (best * disc).sum(1)
        return torch.div(dcg * NDCG_SCALE, torch.clamp(idcg, min=1), rounding_mode="floor")

    def _weighted_overlap(self, SI, mI, ST, mT, K):
        torch = self.torch
        w, wmax = _wovl_weights(K)
        W = torch.from_numpy(w[:, None] * w[None, :]).to(self.device)
        a, b = self._ordered(SI, mI, K), self._ordered(ST, mT, K)
        num = ((a[:, :, None] == b[:, None, :]).to(torch.int64) * W).sum((1, 2))
        return torch.div(num * NDCG_SCALE, wmax, rounding_mode="floor")


_GRADER = {"gpu": None}


def configure_grading(a, device):
    want = getattr(a, "grade_device", "auto")
    dev = None
    if want == "cuda":
        dev = device if str(device).startswith("cuda") else "cuda"
    elif want == "auto" and a.dataset == "coco" and str(device).startswith("cuda"):
        dev = device
    if dev is None:
        _GRADER["gpu"] = None
        return "cpu"
    try:
        _GRADER["gpu"] = TorchGrader(dev)
        return str(dev)
    except Exception as ex:
        print(f"[grade] GPU grading not available ({ex}); grading on the CPU", flush=True)
        _GRADER["gpu"] = None
        return "cpu"


GRADE_CHUNK = 4096


def grade_features(qI, qT, gI, gT, K, timer=_NULL, prefix="grade"):
    if len(qI) > GRADE_CHUNK:
        parts = [_grade_features(qI[i:i + GRADE_CHUNK], qT[i:i + GRADE_CHUNK], gI, gT, K, timer, prefix)
                 for i in range(0, len(qI), GRADE_CHUNK)]
        return tuple(np.concatenate([p[c] for p in parts]) for c in range(3))
    return _grade_features(qI, qT, gI, gT, K, timer, prefix)


def _grade_features(qI, qT, gI, gT, K, timer=_NULL, prefix="grade"):
    g = _GRADER["gpu"]
    if g is None or not g.ok or SETTINGS.get("feature") == "csls":
        return features(qI, qT, gI, gT, K, timer, prefix)
    try:
        out = g.features(qI, qT, gI, gT, K, timer, prefix)
    except Exception as ex:
        print(f"[grade] WARNING: GPU grading failed ({ex}); grading on the CPU from now on", flush=True)
        g.ok = False
        return features(qI, qT, gI, gT, K, timer, prefix)
    if not g.checked:
        g.checked = True
        n = min(64, len(qI))
        ref = features(qI[:n], qT[:n], gI, gT, K)
        if not all(np.array_equal(x[:n], y) for x, y in zip(out, ref)):
            print("[grade] WARNING: GPU grading differs from the CPU; grading on the CPU from now on", flush=True)
            g.ok = False
            return features(qI, qT, gI, gT, K, timer, prefix)
    return out


_NDCG_DISC = np.array([int(round(65536 / math.log2(p + 2))) for p in range(64)], dtype=np.int64)
NDCG_SCALE = 1000


def _ordered_topk(S, K):
    m = _topk_mask(S, K)
    ids = np.nonzero(m)[1].reshape(S.shape[0], K)
    sc = np.take_along_axis(S, ids, 1)
    order = np.argsort(-sc, axis=1, kind="stable")
    return np.take_along_axis(ids, order, 1)


def _ndcg_side(S_cross, S_intra, K, exact):
    disc = _NDCG_DISC[:K]
    ids = _ordered_topk(S_cross, K)
    got = np.take_along_axis(S_intra, ids, 1)
    best = -np.sort(np.partition(-S_intra, K - 1, axis=1)[:, :K], axis=1)
    if exact:
        got = np.maximum(np.rint(got), 0).astype(np.int64)
        best = np.maximum(np.rint(best), 0).astype(np.int64)
        return ((got * disc).sum(1) * NDCG_SCALE) // np.maximum((best * disc).sum(1), 1)
    disc = disc.astype(np.float64)
    dcg = (np.maximum(got, 0) * disc).sum(1)
    idcg = (np.maximum(best, 0) * disc).sum(1)
    return np.floor(dcg * NDCG_SCALE / np.maximum(idcg, 1e-12)).astype(np.int64)


def ndcg_from(S_IT, S_TT, S_TI, S_II, K, exact=True):
    n_t = _ndcg_side(S_IT, S_TT, K, exact)
    n_i = _ndcg_side(S_TI, S_II, K, exact)
    return ((n_t + n_i) // 2).astype(np.int64)


def ndcg_score(qI, qT, gI, gT, K, exact=True):
    return ndcg_from(qI @ gT.T, qT @ gT.T, qT @ gI.T, qI @ gI.T, K, exact)


def _wovl_weights(K):
    w = _NDCG_DISC[:K]
    return w, int((w * w).sum())


def weighted_overlap(idsI, idsT, K):
    w, wmax = _wovl_weights(K)
    eq = idsI[:, :, None] == idsT[:, None, :]
    num = (eq * (w[:, None] * w[None, :])).sum((1, 2))
    return (num * NDCG_SCALE) // wmax


def csls_from(s, S_IT, S_TI, K, exact=True):
    topI = -np.partition(-S_IT, K - 1, axis=1)[:, :K]
    topT = -np.partition(-S_TI, K - 1, axis=1)[:, :K]
    if exact:
        si = np.rint(s).astype(np.int64)
        return 2 * K * si - np.rint(topI).astype(np.int64).sum(1) - np.rint(topT).astype(np.int64).sum(1)
    return 2 * K * s - topI.sum(1) - topT.sum(1)


_LOG2_FRAC = np.array([int(round(1000 * math.log2(1 + i / 1024))) for i in range(1024)], dtype=np.int64)


def log2_rank(r):
    r = np.asarray(r, dtype=np.int64)
    e = np.floor(np.log2(np.maximum(r, 1))).astype(np.int64)
    e = np.where((np.int64(1) << (e + 1)) <= r, e + 1, e)
    e = np.where((np.int64(1) << e) > r, e - 1, e)
    frac = ((r << 10) >> e) - 1024
    return 1000 * e + _LOG2_FRAC[np.clip(frac, 0, 1023)]


COMBINED_A = (0, 1, 2, 4, 8, 16, 32)
COMBINED_C = (0, 500, 1000, 2000, 4000, 8000, 16000)


def combined_score(s, r, b, a, c):
    return 16 * np.asarray(s, dtype=np.int64) - a * log2_rank(r) + c * np.asarray(b, dtype=np.int64)


def features(qI, qT, gI, gT, K, timer=_NULL, prefix="grade", exact=True):
    d = qI.shape[1]
    if exact:
        assert d * 127 * 127 < 2 ** 24, "dimension too large for exact float32 products"
        with timer(f"{prefix}/direct_similarity"):
            s = np.einsum("ij,ij->i", qI, qT)
        with timer(f"{prefix}/partner_rank"):
            S_IT = qI @ gT.T
            S_TI = qT @ gI.T
            r = np.maximum(1 + (S_IT > s[:, None]).sum(1), 1 + (S_TI > s[:, None]).sum(1))
        if SETTINGS.get("feature") == "none":
            return np.rint(s).astype(np.int64), r.astype(np.int64), np.zeros(len(s), dtype=np.int64)
        if SETTINGS.get("feature") == "csls":
            with timer(f"{prefix}/neighbor_overlap"):
                s_c = csls_from(s, S_IT, S_TI, K, exact=True)
            return s_c, r.astype(np.int64), np.zeros(len(s), dtype=np.int64)
        if SETTINGS.get("feature") == "ndcg":
            with timer(f"{prefix}/neighbor_search"):
                S_II = qI @ gI.T
                S_TT = qT @ gT.T
            with timer(f"{prefix}/neighbor_overlap"):
                b = ndcg_from(S_IT, S_TT, S_TI, S_II, K, exact=True)
            return np.rint(s).astype(np.int64), r.astype(np.int64), b
        if SETTINGS.get("feature") == "wovl":
            with timer(f"{prefix}/neighbor_search"):
                idsI = _ordered_topk(qI @ gI.T, K)
                idsT = _ordered_topk(qT @ gT.T, K)
            with timer(f"{prefix}/neighbor_overlap"):
                b = weighted_overlap(idsI, idsT, K)
            return np.rint(s).astype(np.int64), r.astype(np.int64), b.astype(np.int64)
        with timer(f"{prefix}/neighbor_search"):
            mI = _topk_mask(qI @ gI.T, K)
            mT = _topk_mask(qT @ gT.T, K)
        with timer(f"{prefix}/neighbor_overlap"):
            b = (mI & mT).sum(1)
        return np.rint(s).astype(np.int64), r.astype(np.int64), b.astype(np.int64)
    with timer(f"{prefix}/direct_similarity"):
        s = np.einsum("ij,ij->i", qI, qT)
    with timer(f"{prefix}/partner_rank"):
        S_IT = qI @ gT.T
        r_t = 1 + (S_IT > s[:, None]).sum(1)
        S_TI = qT @ gI.T
        r_i = 1 + (S_TI > s[:, None]).sum(1)
        r = np.maximum(r_t, r_i)
    if SETTINGS.get("feature") == "none":
        return s, r.astype(np.int64), np.zeros(len(s), dtype=np.int64)
    if SETTINGS.get("feature") == "csls":
        return csls_from(s, S_IT, S_TI, K, exact=False), r.astype(np.int64), np.zeros(len(s), dtype=np.int64)
    if SETTINGS.get("feature") == "ndcg":
        return s, r.astype(np.int64), ndcg_score(qI, qT, gI, gT, K, exact=False)
    if SETTINGS.get("feature") == "wovl":
        return s, r.astype(np.int64), weighted_overlap(_ordered_topk(qI @ gI.T, K),
                                                        _ordered_topk(qT @ gT.T, K), K).astype(np.int64)
    with timer(f"{prefix}/neighbor_search"):
        S_II = qI @ gI.T
        S_TT = qT @ gT.T
        nI = _topk_ids(np.rint(S_II) if exact else S_II, K, exact)
        nT = _topk_ids(np.rint(S_TT) if exact else S_TT, K, exact)
    with timer(f"{prefix}/neighbor_overlap"):
        b = (nI[:, :, None] == nT[:, None, :]).any(2).sum(1)
    if exact:
        s = np.rint(s).astype(np.int64)
    return s, r.astype(np.int64), b.astype(np.int64)


CLIP_FIXED = 0.28
INT8_UNIT = 127 * 127


def classify(s, r, b, th):
    rule = th.get("rule", "verivec")
    if rule == "combined":
        z = combined_score(s, r, b, th["a"], th["c"])
        rej = z < th["theta_rej"]
        match = z >= th["theta_match"]
        labels = np.where(rej, REJECTED, np.where(match, MATCHED, PARTIAL)).astype(np.uint8)
        return labels, np.where(rej, 0, b).astype(np.int32)
    if rule in ("clipscore", "clipscore-fixed", "csls"):
        rej = s < th["theta_rej"]
        match = s >= th["theta_match"]
        labels = np.where(rej, REJECTED, np.where(match, MATCHED, PARTIAL)).astype(np.uint8)
        return labels, np.where(rej, 0, b).astype(np.int32)
    rej = (s < th["theta_sim"]) | (r > th["R_rej"])
    match = (r <= th["R_good"]) & (b >= th.get("O_good", 0))
    labels = np.where(rej, REJECTED, np.where(match, MATCHED, PARTIAL)).astype(np.uint8)
    if rule in ("verivec", "no-overlap"):
        scores = np.where(rej, 0, np.rint(s)).astype(np.int32)
    else:
        scores = np.where(rej, 0, b).astype(np.int32)
    return labels, scores


def _macro_f1(y, pred):
    f = 0.0
    for c in (REJECTED, PARTIAL, MATCHED):
        tp = np.sum((pred == c) & (y == c))
        f += 2 * tp / max(np.sum(pred == c) + np.sum(y == c), 1)
    return f / 3


def calibrate_clipscore(s, y, min_reject=0.0):
    y = np.asarray(y)
    n_mis = max(int(np.sum(y == REJECTED)), 1)
    cand = np.unique(np.ceil(np.percentile(s, np.linspace(0, 100, 101))).astype(np.int64))
    best, best_f = (int(cand[0]), int(cand[0])), -1.0
    for i, t1 in enumerate(cand):
        if np.sum((s < t1) & (y == REJECTED)) / n_mis < min_reject:
            continue
        for t2 in cand[i:]:
            pred = np.where(s < t1, REJECTED, np.where(s >= t2, MATCHED, PARTIAL))
            f = _macro_f1(y, pred)
            if f > best_f:
                best, best_f = (int(t1), int(t2)), f
    return {"rule": "clipscore", "theta_rej": best[0], "theta_match": best[1]}, float(best_f)


def calibrate(s, r, b, y, K, gallery_size, rule="verivec", min_reject=0.0):
    if rule == "clipscore":
        return calibrate_clipscore(s, y, min_reject)
    if rule == "csls":
        th, f = calibrate_clipscore(s, y, min_reject)
        th["rule"] = "csls"
        return th, f
    if rule in ("combined", "combined-no-overlap", "combined-no-rank"):
        best_th, best_f = None, -1.0
        for a_w in ((0,) if rule == "combined-no-rank" else COMBINED_A):
            for c_w in ((0,) if rule == "combined-no-overlap" else COMBINED_C):
                th, f = calibrate_clipscore(combined_score(s, r, b, a_w, c_w), y, min_reject)
                if f > best_f:
                    best_f = f
                    best_th = {"rule": "combined", "variant": rule, "a": a_w, "c": c_w,
                               "theta_rej": th["theta_rej"], "theta_match": th["theta_match"]}
        return best_th, float(best_f)
    if rule == "clipscore-fixed":
        t = int(math.ceil(CLIP_FIXED * INT8_UNIT))
        th = {"rule": "clipscore-fixed", "theta_rej": t, "theta_match": t}
        pred = np.where(s < t, REJECTED, MATCHED)
        return th, float(_macro_f1(np.asarray(y), pred))
    y = np.asarray(y)
    qs = np.linspace(0, 100, 51)
    th_sim = np.unique(np.concatenate([np.percentile(s, qs), [s.min() - 1]]))
    if np.issubdtype(s.dtype, np.integer):
        th_sim = np.unique(np.ceil(th_sim).astype(np.int64))
    r_rej = np.unique(np.concatenate([np.ceil(np.percentile(r, np.linspace(0, 100, 21))), [gallery_size + 1]])).astype(np.int64)
    r_good = np.unique(np.concatenate([[1, 2, 3, 5, 10, 20, 50],
                                       np.ceil(np.percentile(r[y == MATCHED], [50, 75, 90, 95]))])).astype(np.int64)
    if rule == "no-rank":
        r_rej = np.array([gallery_size + 1], dtype=np.int64)
        r_good = np.array([gallery_size + 1], dtype=np.int64)
    if rule in ("ndcg", "weighted-overlap"):
        o_good = np.unique(np.concatenate([[0], np.floor(np.percentile(b, np.linspace(0, 100, 51)))])).astype(np.int64)
    else:
        o_good = np.array([0]) if rule in ("verivec", "no-overlap") else np.arange(0, K + 1)

    rej = ((s[None, None, :] < th_sim[:, None, None]) | (r[None, None, :] > r_rej[None, :, None]))
    rej = rej.reshape(-1, len(s)).astype(np.float32)
    mat = ((r[None, None, :] <= r_good[:, None, None]) & (b[None, None, :] >= o_good[None, :, None]))
    mat = mat.reshape(-1, len(s)).astype(np.float32)

    counts = {}
    for t in (REJECTED, PARTIAL, MATCHED):
        ind = (y == t).astype(np.float32)
        n_rej = rej @ ind
        n_match = ((1 - rej) * ind) @ mat.T
        n_tot = ind.sum()
        counts[(REJECTED, t)] = np.repeat(n_rej[:, None], mat.shape[0], axis=1)
        counts[(MATCHED, t)] = n_match
        counts[(PARTIAL, t)] = n_tot - counts[(REJECTED, t)] - n_match
    f1 = 0
    for c in (REJECTED, PARTIAL, MATCHED):
        tp = counts[(c, c)]
        pred = sum(counts[(c, t)] for t in (REJECTED, PARTIAL, MATCHED))
        true = sum(counts[(p, c)] for p in (REJECTED, PARTIAL, MATCHED))
        f1 = f1 + 2 * tp / np.maximum(pred + true, 1)
    f1 = f1 / 3
    if min_reject > 0:
        n_mis = max(float(np.sum(y == REJECTED)), 1.0)
        ok = counts[(REJECTED, REJECTED)] / n_mis >= min_reject
        if ok.any():
            f1 = np.where(ok, f1, -1.0)
        else:
            print(f"[calibrate] no thresholds reject {min_reject:.0%} of mismatched anchors; "
                  f"using the best macro-F1 instead", flush=True)
    best = int(np.argmax(f1))
    a, bb = divmod(best, mat.shape[0])
    ia, ib = divmod(a, len(r_rej))
    ic, idd = divmod(bb, len(o_good))
    th = {"theta_sim": th_sim[ia].item(), "R_rej": int(r_rej[ib]), "R_good": int(r_good[ic])}
    if rule not in ("verivec", "no-overlap"):
        th["O_good"] = int(o_good[idd])
    if rule in ("no-overlap", "no-rank", "ndcg", "weighted-overlap", "verivec-overlap"):
        th["rule"] = rule
    return th, float(f1.flat[best])


# Validator: embedding verification and grading


def sample_size(p, delta):
    return int(math.ceil(math.log(delta) / math.log(1 - p)))


def sample_indices(seed, m, k):
    rng = np.random.default_rng(int.from_bytes(seed[:8], "big"))
    k = min(k, m)
    return np.sort(rng.choice(m, k, replace=False))


def detection_probability(m, bad, k):
    k = min(k, m)
    if bad == 0:
        return 0.0
    if m - bad < k:
        return 1.0
    return 1.0 - math.exp(math.lgamma(m - bad + 1) - math.lgamma(m - bad - k + 1)
                          - math.lgamma(m + 1) + math.lgamma(m - k + 1))


class Validator:
    def __init__(self, j, encoder, epoch_seed=0, behavior="honest"):
        self.j = j
        self.key = KeyPair(f"validator-{epoch_seed}-{j}")
        self.pk = self.key.pk
        self.encoder = encoder
        self.behavior = behavior
        self.signed = set()
        self.seed_key = None
        self.bls_sk = None
        self.grader = None
        self.sign_log = None

    def open_sign_log(self, path):
        self.sign_log = path
        if os.path.exists(path):
            with open(path) as fh:
                for line in fh:
                    c, b, v = line.rstrip("\n").split("\t")
                    self.signed.add((c, b, int(v)))

    def seed_share(self, epoch, hC, timer):
        with timer("seed/sign_share"):
            return ts_share(self.seed_key, seed_point(epoch.e, hC), self.j, epoch.seed_pub[self.j])

    def verify_embeddings(self, storage, key, epoch, seed, timer):
        stats = {}
        with timer("verify/check_commitment"):
            C, sig_c, pk_c = storage.fetch_commitment(key)
            hC = C.digest()
            ok = (verify(pk_c, sig_c, hC) and C.e == epoch.e and C.hE == epoch.hE and C.phi == epoch.phi
                  and C.m > 0 and (not epoch.m_max or C.m <= epoch.m_max))
        if not ok:
            return None, -1, stats, None
        with timer("verify/fetch_embeddings"):
            ids, hI, hT, qI, qT = storage.fetch_embeddings(key)
        if len(set(ids)) != len(ids):
            return FAIL, -1, stats, None
        with timer("verify/merkle_check"):
            root = merkle_root(leaf_hashes((C.c, C.b, C.v), ids, hI, hT, qI, qT))
        if root != C.root or len(ids) != C.m:
            return FAIL, -1, stats, None
        with timer("verify/sample_select"):
            idx = sample_indices(seed, C.m, epoch.k_sample)
        with timer("verify/fetch_raw_sample"):
            imgs, txts = storage.fetch_raw(key, idx)
        with timer("verify/hash_raw_sample"):
            hImg = pmap(H, imgs)
            bad_hash = [k for k, i in enumerate(idx) if hImg[k] != hI[i] or H(txts[k]) != hT[i]]
        if bad_hash:
            return FAIL, int(idx[bad_hash[0]]), stats, (ids, qI, qT)
        enc = self.encoder
        kw_i = {"keys": [hI[i] for i in idx]} if hasattr(enc, "cache") else {}
        kw_t = {"keys": [hT[i] for i in idx]} if hasattr(enc, "cache") else {}
        xI = enc.encode_images(imgs, timer, "verify/reencode_image", **kw_i)
        xT = enc.encode_texts(txts, timer, "verify/reencode_text", **kw_t)
        with timer("verify/compare"):
            cI = np.einsum("ij,ij->i", dequantize(qI[idx]), xI)
            cT = np.einsum("ij,ij->i", dequantize(qT[idx]), xT)
            c = np.minimum(cI, cT)
            fails = np.flatnonzero(c < 1 - epoch.eta)
        stats["min_cos"] = float(c.min()) if len(c) else 1.0
        stats["cos"] = c
        stats["idx"] = idx
        if len(fails):
            return FAIL, int(idx[fails[0]]), stats, (ids, qI, qT)
        return PASS, -1, stats, (ids, qI, qT)

    def grade(self, hC, outcome, evidence, data, epoch, timer):
        if outcome == FAIL:
            return Decision(hC, FAIL, evidence=evidence)
        ids, qI, qT = data
        with timer("grade/to_float32"):
            fI = qI.astype(np.float32)
            fT = qT.astype(np.float32)
        if self.grader is not None:
            s, r, b = self.grader.features(hC, fI, fT, epoch.gIf, epoch.gTf, epoch.K, timer, "grade")
        else:
            s, r, b = grade_features(fI, fT, epoch.gIf, epoch.gTf, epoch.K, timer, "grade")
        with timer("grade/classify"):
            labels, scores = classify(s, r, b, epoch.thresholds)
        return Decision(hC, PASS, labels, scores)

    def process(self, storage, key, epoch, seed, timer):
        C = storage.staging[key].commitment
        if C.key in self.signed:
            return None
        with timer("verify/check_parent"):
            if not extends_head(C, *storage.head_info(key), epoch):
                return None
        hC = C.digest()
        outcome, evidence, stats, data = self.verify_embeddings(storage, key, epoch, seed, timer)
        if outcome is None:
            return None
        D = self.grade(hC, outcome, evidence, data, epoch, timer)
        if self.behavior == "wrong" and D.outcome == PASS:
            D = Decision(D.hC, D.outcome, D.labels.copy(), D.scores.copy())
            D.labels[0] = (D.labels[0] + 1) % 3
        with timer("agree/hash_decision"):
            hD = D.digest()
        if self.sign_log:
            with open(self.sign_log, "a") as fh:
                fh.write(f"{C.key[0]}\t{C.key[1]}\t{C.key[2]}\n")
                fh.flush()
                os.fsync(fh.fileno())
        with timer("agree/sign_decision"):
            if self.bls_sk is not None:
                sig = _BLS.sign(self.bls_sk, vote_message(epoch.e, hC, hD))
            else:
                sig = self.key.sign(vote_message(epoch.e, hC, hD))
        self.signed.add(C.key)
        return D, hD, sig, stats


# Agreement and baselines


SIG = 64 + 2
HASH = 32


@dataclass
class Net:
    latency: float = 0.0005
    bandwidth: float = 1.25e9
    fanout: int = 4
    degree: int = 4
    t_tree: float = 0.01
    t_gossip: float = 0.5
    t_commit: float = 2.0


def make_overlay(n, degree, seed):
    rng = np.random.default_rng(seed)
    nbrs = [set() for _ in range(n)]
    for _ in range(max(1, degree // 2)):
        for attempt in range(200):
            perm = rng.permutation(n)
            edges = [(int(a), int(b)) for a, b in zip(perm, np.roll(perm, 1)) if a != b]
            if all(b not in nbrs[a] for a, b in edges) or attempt == 199:
                break
        for a, b in edges:
            nbrs[a].add(b)
            nbrs[b].add(a)
    return [sorted(s) for s in nbrs]


def tree_order(hC, n):
    rng = np.random.default_rng(int.from_bytes(H(b"tree", hC)[:8], "big"))
    return [int(x) for x in rng.permutation(n)]


class _Sim:
    def __init__(self, n, net):
        self.n, self.net = n, net
        self.ev, self.seq = [], itertools.count()
        self.link = [0.0] * n
        self.cpu = [0.0] * n
        self.msgs = 0
        self.bytes = 0
        self.verifies = [0] * n

    def push(self, t, kind, dst, src=None, payload=None):
        heapq.heappush(self.ev, (t, next(self.seq), kind, dst, src, payload))

    def send(self, src, dst, kind, payload, size, t):
        start = max(t, self.link[src])
        self.link[src] = start + size / self.net.bandwidth
        self.push(self.link[src] + self.net.latency, kind, dst, src, payload)
        self.msgs += 1
        self.bytes += size


def leaderless(n, f, ready, vote_hd, behavior, hC, overlay, net, t_verify, is_valid, q=None):
    q = q or 2 * f + 1
    sim = _Sim(n, net)
    order = tree_order(hC, n)
    root = order[0]
    parent, children = {}, {v: [] for v in range(n)}
    for i in range(1, n):
        p = order[(i - 1) // net.fanout]
        parent[order[i]] = p
        children[p].append(order[i])
    depth, span = 0, 1
    while span < n:
        depth += 1
        span = span * net.fanout + 1

    have = [dict() for _ in range(n)]
    seen = [set() for _ in range(n)]
    ready_done = [False] * n
    pending = [set(children[v]) for v in range(n)]
    tree_to = [False] * n
    sent_up = [None] * n
    gossip = [False] * n
    gossip_sent = [dict() for _ in range(n)]
    push_pending = [False] * n
    committed = [None] * n
    cert_of = [None] * n
    cert_sent = [set() for _ in range(n)]
    asked = [set() for _ in range(n)]
    first_cert = [None]

    def items(j):
        return {(s, h) for h, ss in have[j].items() for s in ss}

    def agg_size(its):
        return 8 + HASH * len({h for _, h in its}) + SIG * len(its)

    cert_size = 8 + HASH + SIG * q

    def absorb(j, its, t):
        new = [x for x in its if x not in seen[j]]
        start = max(t, sim.cpu[j])
        sim.cpu[j] = start + t_verify * len(new)
        sim.verifies[j] += len(new)
        for s, h in new:
            seen[j].add((s, h))
            if is_valid(s, h):
                have[j].setdefault(h, set()).add(s)
        return sim.cpu[j]

    def send_cert(j, dst, t):
        if dst not in cert_sent[j]:
            cert_sent[j].add(dst)
            sim.send(j, dst, "cert", cert_of[j], cert_size, t)

    def commit(j, h, signers, t, quorum):
        committed[j] = t
        cert_of[j] = (h, tuple(signers))
        if quorum and (first_cert[0] is None or t < first_cert[0]):
            first_cert[0] = t
        for c in children[j]:
            send_cert(j, c, t)
        if gossip[j] or j != root and quorum:
            for nb in overlay[j]:
                send_cert(j, nb, t)
        for src in asked[j]:
            send_cert(j, src, t)

    def progress(j, t):
        if committed[j] is not None:
            return
        for h, ss in have[j].items():
            if len(ss) >= q:
                commit(j, h, sorted(ss)[:q], t, True)
                return
        if not ready_done[j]:
            return
        mine = items(j)
        if j != root:
            if sent_up[j] is None:
                if not pending[j] or tree_to[j]:
                    sim.send(j, parent[j], "agg", frozenset(mine), agg_size(mine), t)
                    sent_up[j] = set(mine)
            else:
                new = mine - sent_up[j]
                if new:
                    sim.send(j, parent[j], "agg", frozenset(new), agg_size(new), t)
                    sent_up[j] |= new
        if gossip[j] and not push_pending[j]:
            push_pending[j] = True
            sim.push(t + net.latency, "push", j)

    for j in range(n):
        if behavior[j] == "crash":
            continue
        sim.push(ready[j], "ready", j)
        if behavior[j] == "honest":
            sim.push(ready[j] + net.t_tree, "tree_to", j)
            sim.push(ready[j] + net.t_gossip, "gossip_to", j)
            sim.push(ready[j] + 2 * net.t_gossip, "flood_to", j)

    horizon = max(ready) + net.t_commit
    while sim.ev:
        t, _, kind, j, src, payload = heapq.heappop(sim.ev)
        if t > horizon:
            break
        if behavior[j] == "crash":
            continue
        if behavior[j] == "wrong":
            if kind == "ready" and j != root:
                own = frozenset({(j, vote_hd[j])})
                sim.send(j, parent[j], "agg", own, agg_size(own), t)
            continue
        if kind == "ready":
            seen[j].add((j, vote_hd[j]))
            have[j].setdefault(vote_hd[j], set()).add(j)
            ready_done[j] = True
            progress(j, t)
        elif kind == "tree_to":
            tree_to[j] = True
            progress(j, t)
        elif kind == "push":
            push_pending[j] = False
            if committed[j] is None:
                mine = items(j)
                for nb in overlay[j]:
                    new = mine - gossip_sent[j].setdefault(nb, set())
                    if new:
                        sim.send(j, nb, "agg", frozenset(new), agg_size(new), t)
                        gossip_sent[j][nb] |= new
        elif kind == "gossip_to":
            if committed[j] is None:
                gossip[j] = True
                progress(j, t)
        elif kind == "flood_to":
            if committed[j] is None:
                mine = items(j)
                for k in range(n):
                    if k != j:
                        sim.send(j, k, "agg", frozenset(mine), agg_size(mine), t)
        elif kind == "agg":
            if committed[j] is not None:
                send_cert(j, src, t)
                continue
            asked[j].add(src)
            t2 = absorb(j, payload, t)
            pending[j].discard(src)
            if src not in children[j] and src != parent.get(j):
                gossip[j] = True
            progress(j, t2)
        elif kind == "cert":
            if committed[j] is not None:
                continue
            h, signers = payload
            t2 = absorb(j, [(s, h) for s in signers], t)
            if sum(1 for s in set(signers) if is_valid(s, h)) >= q:
                if src not in children[j] and src != parent.get(j):
                    gossip[j] = True
                commit(j, h, signers, t2, False)

    honest = [j for j in range(n) if behavior[j] == "honest"]
    times = {j: committed[j] for j in honest}
    late = [j for j in honest if committed[j] is None or committed[j] > ready[j] + net.t_commit]
    decided = {cert_of[j][0] for j in honest if cert_of[j] is not None}
    return {
        "protocol": "leaderless",
        "commit_time": times,
        "all_committed": None if late else max(times.values()),
        "first_certificate": first_cert[0],
        "provisional": len(late),
        "decided": decided,
        "certificate": next((cert_of[j] for j in honest if cert_of[j] is not None), None),
        "messages": sim.msgs,
        "bytes": sim.bytes,
        "verifies_total": sum(sim.verifies),
        "verifies_max_node": max(sim.verifies),
        "tree_depth": depth,
        "root": root,
    }


def hotstuff(n, f, ready, vote_hd, behavior, hC, net, t_verify, t_sign, proposal_bytes, is_valid):
    q = 2 * f + 1
    sim = _Sim(n, net)
    order = tree_order(hC, n)
    skipped = 0
    for L in order:
        if behavior[L] == "honest":
            break
        skipped += 1
    leader_hd = vote_hd[L]
    phases = 4
    count = [0] * phases
    formed = [False] * phases
    committed = [None] * n
    qc_size = 8 + HASH + SIG * q
    vote_size = HASH + SIG

    def broadcast(phase, t):
        size = (proposal_bytes + SIG) if phase == 0 else qc_size
        for j in range(n):
            if j != L:
                sim.send(L, j, ("phase", phase), None, size, t)

    start = ready[L] + skipped * net.t_gossip
    sim.cpu[L] = start + t_sign
    count[0] = 1
    broadcast(0, sim.cpu[L])
    horizon = max(ready) + skipped * net.t_gossip + net.t_commit
    while sim.ev:
        t, _, kind, j, src, payload = heapq.heappop(sim.ev)
        if t > horizon or behavior[j] == "crash":
            continue
        if kind[0] == "phase":
            phase = kind[1]
            nver = 1 if phase == 0 else q
            st = max(t, sim.cpu[j], ready[j])
            sim.cpu[j] = st + nver * t_verify
            sim.verifies[j] += nver
            if phase == phases - 1:
                if behavior[j] == "honest":
                    committed[j] = sim.cpu[j]
                continue
            sim.cpu[j] += t_sign
            sim.send(j, L, ("vote", phase), vote_hd[j], vote_size, sim.cpu[j])
        elif kind[0] == "vote":
            phase = kind[1]
            if formed[phase]:
                continue
            sim.cpu[L] = max(t, sim.cpu[L]) + t_verify
            sim.verifies[L] += 1
            if payload == leader_hd and is_valid(src, payload):
                count[phase] += 1
            if count[phase] >= q:
                formed[phase] = True
                nxt = phase + 1
                if nxt < phases - 1:
                    sim.cpu[L] += t_sign
                    count[nxt] = 1
                broadcast(nxt, sim.cpu[L])
                if nxt == phases - 1:
                    committed[L] = sim.cpu[L]
    honest = [j for j in range(n) if behavior[j] == "honest"]
    times = {j: committed[j] for j in honest}
    late = [j for j in honest if committed[j] is None]
    return {
        "protocol": "hotstuff",
        "commit_time": times,
        "all_committed": None if late else max(times.values()),
        "provisional": len(late),
        "messages": sim.msgs,
        "bytes": sim.bytes,
        "verifies_total": sum(sim.verifies),
        "verifies_max_node": max(sim.verifies),
        "leader": L,
        "leader_busy": sim.cpu[L] - start,
    }


def pbft(n, f, ready, vote_hd, behavior, hC, net, t_verify, t_sign, proposal_bytes, is_valid):
    q = 2 * f + 1
    sim = _Sim(n, net)
    order = tree_order(hC, n)
    skipped = 0
    for L in order:
        if behavior[L] == "honest":
            break
        skipped += 1
    lead_hd = vote_hd[L]
    msg_size = 8 + HASH + SIG
    pp = [False] * n
    is_ready = [False] * n
    prep = [dict() for _ in range(n)]
    comm = [dict() for _ in range(n)]
    sent_prep = [False] * n
    sent_commit = [False] * n
    committed = [None] * n

    def bcast(j, kind, hd, size, t):
        for k in range(n):
            if k != j:
                sim.send(j, k, kind, hd, size, t)

    def advance(j, t):
        if committed[j] is not None or not is_ready[j]:
            return
        if behavior[j] == "wrong":
            if pp[j] and not sent_prep[j]:
                sent_prep[j] = True
                sim.cpu[j] = max(t, sim.cpu[j]) + t_sign
                bcast(j, "PREP", vote_hd[j], msg_size, sim.cpu[j])
            return
        if j != L and pp[j] and not sent_prep[j] and vote_hd[j] == lead_hd:
            sent_prep[j] = True
            prep[j].setdefault(lead_hd, set()).add(j)
            sim.cpu[j] = max(t, sim.cpu[j]) + t_sign
            bcast(j, "PREP", lead_hd, msg_size, sim.cpu[j])
        if pp[j] and not sent_commit[j] and len(prep[j].get(lead_hd, ())) >= 2 * f:
            sent_commit[j] = True
            comm[j].setdefault(lead_hd, set()).add(j)
            sim.cpu[j] = max(t, sim.cpu[j]) + t_sign
            bcast(j, "COMMIT", lead_hd, msg_size, sim.cpu[j])
        if sent_commit[j] and len(comm[j].get(lead_hd, ())) >= q:
            committed[j] = max(t, sim.cpu[j])

    for j in range(n):
        if behavior[j] != "crash":
            sim.push(ready[j], "READY", j)
    start = ready[L] + skipped * net.t_gossip
    sim.cpu[L] = start + t_sign
    pp[L] = True
    bcast(L, "PP", lead_hd, proposal_bytes + SIG, sim.cpu[L])
    horizon = max(ready) + skipped * net.t_gossip + net.t_commit
    while sim.ev:
        t, _, kind, j, src, hd = heapq.heappop(sim.ev)
        if t > horizon or behavior[j] == "crash":
            continue
        if kind == "READY":
            is_ready[j] = True
            advance(j, max(t, sim.cpu[j]))
            continue
        sim.cpu[j] = max(t, sim.cpu[j]) + t_verify
        sim.verifies[j] += 1
        if kind == "PP":
            pp[j] = True
        elif kind in ("PREP", "COMMIT") and is_valid(src, hd):
            (prep if kind == "PREP" else comm)[j].setdefault(hd, set()).add(src)
        advance(j, sim.cpu[j])
    honest = [j for j in range(n) if behavior[j] == "honest"]
    times = {j: committed[j] for j in honest}
    late = [j for j in honest if committed[j] is None]
    return {
        "protocol": "pbft",
        "commit_time": times,
        "all_committed": None if late else max(times.values()),
        "provisional": len(late),
        "messages": sim.msgs,
        "bytes": sim.bytes,
        "verifies_total": sum(sim.verifies),
        "verifies_max_node": max(sim.verifies),
        "leader": L,
    }


def broadcast_agreement(n, q, ready, vote_hd, behavior, net, t_verify, is_valid):
    sim = _Sim(n, net)
    have = [dict() for _ in range(n)]
    committed = [None] * n
    cert_of = [None] * n
    vote_size = 8 + HASH + SIG
    for j in range(n):
        if behavior[j] != "crash":
            sim.push(ready[j], "ready", j)
    horizon = max(ready) + net.t_commit
    is_ready = [False] * n
    while sim.ev:
        t, _, kind, j, src, payload = heapq.heappop(sim.ev)
        if t > horizon:
            break
        if behavior[j] == "crash":
            continue
        if kind == "ready":
            is_ready[j] = True
            have[j].setdefault(vote_hd[j], set()).add(j)
            sim.cpu[j] = max(t, sim.cpu[j])
            for k in range(n):
                if k != j:
                    sim.send(j, k, "sig", (j, vote_hd[j]), vote_size, sim.cpu[j])
        else:
            if behavior[j] != "honest" or committed[j] is not None:
                continue
            sim.cpu[j] = max(t, sim.cpu[j]) + t_verify
            sim.verifies[j] += 1
            s, h = payload
            if is_valid(s, h):
                have[j].setdefault(h, set()).add(s)
        if behavior[j] != "honest" or committed[j] is not None or not is_ready[j]:
            continue
        for hh, ss in have[j].items():
            if len(ss) >= q:
                committed[j] = sim.cpu[j]
                cert_of[j] = (hh, tuple(sorted(ss)[:q]))
                break
    honest = [j for j in range(n) if behavior[j] == "honest"]
    times = {j: committed[j] for j in honest}
    late = [j for j in honest if committed[j] is None]
    return {
        "protocol": "broadcast",
        "commit_time": times,
        "all_committed": None if late else max(times.values()),
        "provisional": len(late),
        "decided": {cert_of[j][0] for j in honest if cert_of[j] is not None},
        "messages": sim.msgs,
        "bytes": sim.bytes,
        "verifies_total": sum(sim.verifies),
        "verifies_max_node": max(sim.verifies),
    }


# Promotion and version history


def certificate_digest(cert):
    if cert.get("bls") is not None:
        return H(b"cert", cert["hC"], cert["hD"], cert["bls"][1])
    return H(b"cert", cert["hC"], cert["hD"], *[s for _, s in cert["sigs"]])


def check_bls_certificate(cert, epoch):
    signers, agg = cert["bls"]
    S = set(signers)
    if len(S) != len(signers):
        return False
    need = epoch.quorum
    if epoch.committees is not None and cert.get("committee") is not None:
        members = set(epoch.committees[cert["committee"]])
        if not S <= members:
            return False
        need = committee_quorums(len(members))[0]
    if len(S) < need:
        return False
    pks = [epoch.validator_bls_pks[j] for j in sorted(S)]
    return _BLS.fast_verify(pks, vote_message(epoch.e, cert["hC"], cert["hD"]), agg)


def make_committees(n, G, seed):
    if G <= 1:
        return [list(range(n))]
    rng = np.random.default_rng(int.from_bytes(H(b"committees", seed)[:8], "big"))
    perm = [int(x) for x in rng.permutation(n)]
    return [sorted(perm[c::G]) for c in range(G)]


SETTINGS = {"mode": "majority", "admit": "partial"}


def feature_for(rule):
    if rule in ("verivec", "no-overlap", "clipscore", "clipscore-fixed"):
        return "none"
    return {"ndcg": "ndcg", "weighted-overlap": "wovl", "csls": "csls"}.get(rule, "overlap")


def vv_tolerance(n):
    return (n - 1) // 3 if SETTINGS["mode"] == "bft" else (n - 1) // 2


def vv_quorum(n, f=None):
    if SETTINGS["mode"] == "bft":
        f = vv_tolerance(n) if f is None else f
        return (n + f) // 2 + 1
    return n // 2 + 1


def make_spread_committees(groups, G, seed):
    rng = np.random.default_rng(int.from_bytes(H(b"spread", seed)[:8], "big"))
    comms = [[] for _ in range(G)]
    offset = 0
    for g in groups:
        order = [g[i] for i in rng.permutation(len(g))]
        for pos, j in enumerate(order):
            comms[(pos + offset) % G].append(j)
        offset += len(g) % G
    return [sorted(c) for c in comms]


def interleave_by_machine(members, host_of):
    by = collections.defaultdict(list)
    for j in members:
        by[host_of[j]].append(j)
    lists = [by[h] for h in sorted(by)]
    out = []
    for i in range(max(len(x) for x in lists)):
        out += [x[i] for x in lists if i < len(x)]
    return out


def committee_quorums(size):
    return vv_quorum(size), 2 * ((size - 1) // 3) + 1


def conflict_possible(honest_hds, n_faulty, q):
    counts = collections.Counter(h for h in honest_hds if h is not None)
    if not counts:
        return False
    certifiable = [h for h, c in counts.items() if c + n_faulty >= q]
    if n_faulty >= q:
        return True
    return len(certifiable) >= 2


def committee_failure_prob(n, G, faulty):
    c = n // G
    q = vv_tolerance(c) + 1
    tot = math.comb(n, c)
    p = sum(math.comb(faulty, x) * math.comb(n - faulty, c - x) for x in range(q, min(c, faulty) + 1)) / tot
    return min(1.0, G * p)


def committee_size_table(n, sizes=(5, 7, 10, 15, 20, 25, 30), fracs=(0.1, 0.2, 0.25, 1 / 3)):
    out = {}
    for c in sizes:
        if n // c >= 1:
            out[c] = {f"{fr:.0%}": committee_failure_prob(n, n // c, int(fr * n)) for fr in fracs}
    return out


def check_certificate(cert, epoch):
    if cert.get("bls") is not None:
        return check_bls_certificate(cert, epoch)
    signers = {j for j, _ in cert["sigs"]}
    members = None
    if epoch.committees is not None and cert.get("committee") is not None:
        members = set(epoch.committees[cert["committee"]])
        q_vv, q_bft = committee_quorums(len(members))
    else:
        q_vv, q_bft = epoch.quorum, 2 * epoch.f_bft + 1
    need = q_bft if cert.get("kind") in ("hotstuff", "leader", "pbft") else q_vv
    if len(signers) < need or len(signers) != len(cert["sigs"]):
        return False
    if members is not None and not signers <= members:
        return False
    if cert.get("kind") in ("hotstuff", "leader"):
        msg = hs_vote_message(2, epoch.e, cert["hC"], cert["hD"])
    elif cert.get("kind") == "pbft":
        msg = pbft_message("commit", epoch.e, cert["hC"], cert["hD"])
    else:
        msg = vote_message(epoch.e, cert["hC"], cert["hD"])
    return all(verify(epoch.validator_pks[j], sig, msg) for j, sig in cert["sigs"])


def publish(storage, key, decision, cert, epoch, timer, retract=()):
    sb = storage.staging.get(key)
    if sb is None or sb.ids is None or sb.qI is None:
        return {"published": 0, "error": "content unavailable"}
    C = sb.commitment
    with timer("publish/check_certificate"):
        ok = (cert["hC"] == C.digest() and cert["hD"] == decision.digest()
              and C.e == epoch.e and C.phi == epoch.phi and check_certificate(cert, epoch))
    if not ok:
        return {"published": 0, "error": "invalid certificate"}
    with timer("publish/check_root"):
        leaves = leaf_hashes((C.c, C.b, C.v), sb.ids, sb.hI, sb.hT, sb.qI, sb.qT)
        levels = merkle_levels(leaves)
    if levels[-1][0] != C.root:
        return {"published": 0, "error": "staged data does not match the certified root"}
    hist = storage.history.get((C.c, C.b), [])
    head, head_v = (hist[-1]["cert"], hist[-1]["v"]) if hist else (b"", 0)
    if C.prev != head or C.v != head_v + 1:
        return {"published": 0, "error": "version does not extend the certified head"}
    cref = certificate_digest(cert)
    storage.certificates[C.digest()] = cert
    storage.commitments[C.digest()] = C
    storage.history.setdefault((C.c, C.b), []).append({"v": C.v, "hC": C.digest(), "cert": cref, "prev": C.prev})
    n_pub = 0
    if decision.outcome == FAIL and storage.ban_on_fail:
        storage.banned.add(C.c)
        storage.evidence.append(("FAIL certificate", key, cref))
    if decision.outcome != FAIL:
        with timer("publish/write_verified"):
            if getattr(epoch, "admit", "partial") == "matched":
                keep = [i for i in range(C.m) if decision.labels[i] == MATCHED]
            else:
                keep = [i for i in range(C.m) if decision.labels[i] != REJECTED]
            storage.published[key] = {"qI": sb.qI, "qT": sb.qT, "levels": levels, "root": C.root, "cert": cref}
            for i in keep:
                storage.verified[sb.ids[i]] = {"batch": key, "idx": i, "class": int(decision.labels[i]),
                                               "score": int(decision.scores[i]), "current": True}
            n_pub = len(keep)
    with timer("publish/apply_retractions"):
        for rid in retract:
            if rid in storage.verified:
                storage.verified[rid]["current"] = False
    return {"published": n_pub, "cert_ref": cref}


def extends_head(C, prevC, cert, epoch):
    if prevC is None:
        return C.prev == b"" and C.v == 1
    return (cert is not None and certificate_digest(cert) == C.prev and cert["hC"] == prevC.digest()
            and prevC.c == C.c and prevC.b == C.b and C.v == prevC.v + 1 and check_certificate(cert, epoch))


def check_history(storage, c, b, epoch):
    versions = storage.history.get((c, b), [])
    if len({ver["prev"] for ver in versions}) != len(versions):
        return False
    prev, v = b"", 0
    for ver in versions:
        cert = storage.certificates[ver["hC"]]
        if ver["prev"] != prev or ver["v"] != v + 1 or not check_certificate(cert, epoch):
            return False
        prev, v = ver["cert"], ver["v"]
    return True


# Contributor


def edge_vector(x, cos_target, rng):
    x = x / np.linalg.norm(x)
    u = rng.standard_normal(x.shape[0]).astype(np.float32)
    u -= (u @ x) * x
    u /= np.linalg.norm(u)
    c = cos_target
    for _ in range(3):
        v = c * x + math.sqrt(max(0.0, 1 - c * c)) * u
        got = float(dequantize(quantize(v)) @ x)
        c = min(1.0, max(-1.0, c + (cos_target - got)))
    return v


def falsify(qI, qT, xI, xT, idx, mode, alpha, rng, eta=0.01, edge_offset=0.0):
    qT = qT.copy()
    for i in idx:
        if mode == "edge":
            qT[i] = quantize(edge_vector(xT[i], 1 - eta + edge_offset, rng))
            continue
        if mode == "swap":
            qT[i] = qI[i]
        elif mode == "random":
            v = rng.standard_normal(qT.shape[1]).astype(np.float32)
            qT[i] = quantize(v / np.linalg.norm(v))
        elif mode == "blend":
            v = (1 - alpha) * xT[i] + alpha * xI[i]
            qT[i] = quantize(v / np.linalg.norm(v))
    return qI, qT


class Contributor:
    def __init__(self, name, encoder):
        self.name = name
        self.key = KeyPair(f"contributor-{name}")
        self.encoder = encoder

    def submit(self, storage, pairs, b, v, epoch_e, hE, timer, prev=b"",
               falsify_idx=(), falsify_mode="swap", falsify_alpha=0.3, rng=None, enc_stage="prep", phi=b"",
               eta=0.01, edge_offset=0.0):
        ids = [p.rid for p in pairs]
        texts = [p.text for p in pairs]
        with timer("commit/load_raw"):
            images = pmap(load_raw_image, [p.image for p in pairs])
        with timer("commit/hash_raw"):
            hI = pmap(H, images)
            hT = [H(t) for t in texts]
        keyed = hasattr(self.encoder, "cache")
        t_enc0 = time.perf_counter()
        xI = self.encoder.encode_images(images, timer, f"{enc_stage}/encode_image", **({"keys": hI} if keyed else {}))
        xT = self.encoder.encode_texts(texts, timer, f"{enc_stage}/encode_text", **({"keys": hT} if keyed else {}))
        self.encode_wall = time.perf_counter() - t_enc0
        with timer("commit/quantize"):
            qI, qT = quantize(xI), quantize(xT)
        if len(falsify_idx):
            qI, qT = falsify(qI, qT, xI, xT, falsify_idx, falsify_mode, falsify_alpha, rng, eta, edge_offset)
        with timer("commit/leaf_hashes"):
            leaves = leaf_hashes((self.name, b, v), ids, hI, hT, qI, qT)
        with timer("commit/merkle_root"):
            root = merkle_root(leaves)
        with timer("commit/sign"):
            C = Commitment(self.name, b, v, epoch_e, len(pairs), root, hE, prev, phi)
            sig = self.key.sign(C.digest())
        with timer("commit/write_staging"):
            storage.stage(StagedBatch(C, sig, self.key.pk, ids, hI, hT, qI, qT,
                                      [p.image for p in pairs], texts))
        return C, xI, xT, images


# Reporting


STAGES = [
    ("setup", "Epoch setup (once per epoch)", False),
    ("prep", "Preparation before submission: encoding by the contributor (NOT counted)", False),
    ("commit", "Contributor: encode and commit batches", False),
    ("seed", "Validator: sampling seed (per validator)", True),
    ("verify", "Validator: embedding verification (per validator)", True),
    ("grade", "Validator: graded admission (per validator)", True),
    ("agree", "Validator: agreement CPU (per validator)", True),
    ("wait", "Validator: waiting for other validators and the network (per validator)", True),
    ("net", "Network rounds (simulated latency)", False),
    ("storage", "Shared storage service", False),
    ("publish", "Publication", False),
    ("baseline", "Unverified store (baseline, no checks)", False),
]


def timing_rows(timer, n_batches, n_records, n_validators):
    rows = []
    for stage, title, per_val in STAGES:
        keys = sorted(k for k in timer.sec if k.split("/")[0] == stage)
        if not keys:
            continue
        div = n_validators if per_val else 1
        stage_total = sum(timer.sec[k] for k in keys) / div
        for k in keys:
            sec = timer.sec[k] / div
            rows.append({
                "stage": stage, "stage_title": title, "element": k.split("/", 1)[1],
                "kind": timer.kind.get(k, "measured"),
                "total_s": sec,
                "per_batch_ms": 1e3 * sec / max(n_batches, 1),
                "per_record_us": 1e6 * sec / max(n_records, 1),
                "share_of_stage_pct": 100 * sec / stage_total if stage_total else 0.0,
            })
        rows.append({"stage": stage, "stage_title": title, "element": "TOTAL", "kind": "",
                     "total_s": stage_total, "per_batch_ms": 1e3 * stage_total / max(n_batches, 1),
                     "per_record_us": 1e6 * stage_total / max(n_records, 1), "share_of_stage_pct": 100.0})
    return rows


def print_timing(rows):
    cur = None
    print(f"\n{'element':44s} {'total s':>10s} {'ms/batch':>10s} {'us/record':>10s} {'% stage':>8s}")
    for r in rows:
        if r["stage"] != cur:
            cur = r["stage"]
            print(f"\n== {r['stage_title']}")
        name = r["element"] + {"simulated": " [sim]", "modeled": " [count x cost]"}.get(r["kind"], "")
        if r["element"] == "TOTAL":
            print("   " + "-" * 82)
        if r["stage"] == "setup":
            print(f"   {name:41s} {r['total_s']:10.4f} {'-':>10s} {'-':>10s} {r['share_of_stage_pct']:7.1f}%")
        else:
            print(f"   {name:41s} {r['total_s']:10.4f} {r['per_batch_ms']:10.2f} {r['per_record_us']:10.1f} {r['share_of_stage_pct']:7.1f}%")


def confusion(y_true, y_pred):
    M = np.zeros((3, 3), dtype=int)
    for t, p in zip(y_true, y_pred):
        M[t, p] += 1
    return M


def class_metrics(M):
    out = {}
    for c in range(3):
        tp = M[c, c]
        prec = tp / max(M[:, c].sum(), 1)
        rec = tp / max(M[c, :].sum(), 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-12)
        out[CLASS_NAMES[c]] = {"precision": prec, "recall": rec, "f1": f1, "support": int(M[c, :].sum())}
    acc = np.trace(M) / max(M.sum(), 1)
    macro = np.mean([v["f1"] for v in out.values()])
    return out, float(acc), float(macro)


def print_confusion(M, title):
    print(f"\n{title}  (rows = true class, columns = assigned class)")
    print(f"   {'':12s}" + "".join(f"{c:>10s}" for c in CLASS_NAMES))
    for i, c in enumerate(CLASS_NAMES):
        print(f"   {c:12s}" + "".join(f"{M[i, j]:10d}" for j in range(3)))


def save_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def save_json(path, obj):
    def conv(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, bytes):
            return o.hex()
        if isinstance(o, set):
            return list(o)
        return str(o)

    with open(path, "w") as fh:
        json.dump(obj, fh, indent=2, default=conv)


# Encoder tolerance measurement


def measure_eta_main(argv):
    ap = argparse.ArgumentParser(prog="verivec.py measure-eta")
    ap.add_argument("--coco-images", required=True)
    ap.add_argument("--coco-captions", required=True)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--clip-model", default="ViT-B-32")
    ap.add_argument("--clip-pretrained", default="openai")
    ap.add_argument("--a-device", default=None)
    ap.add_argument("--a-precision", default="fp32", choices=["fp32", "fp16"])
    ap.add_argument("--b-device", default=None)
    ap.add_argument("--b-precision", default="fp16", choices=["fp32", "fp16"])
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--out", default="results")
    a = ap.parse_args(argv)


    caps = json.load(open(a.coco_captions))
    paths = _image_index(a.coco_images)
    first = {}
    for ann in sorted(caps["annotations"], key=lambda x: x["id"]):
        if ann["image_id"] in paths and ann["image_id"] not in first:
            first[ann["image_id"]] = ann["caption"].strip()
    ids = sorted(first)[: a.n]
    imgs = [load_raw_image(paths[i]) for i in ids]
    txts = [first[i] for i in ids]

    res = {}
    for name, dev, prec in (("A", a.a_device, a.a_precision), ("B", a.b_device, a.b_precision)):
        enc = ClipEncoder(a.clip_model, a.clip_pretrained, dev, prec, a.batch)
        t0 = time.perf_counter()
        xI = enc.encode_images(imgs)
        xT = enc.encode_texts(txts)
        res[name] = (xI, xT, time.perf_counter() - t0, enc.device, prec)
        print(f"setup {name}: device={enc.device} precision={prec} backend={enc.backend} "
              f"time {res[name][2]:.1f}s for {len(ids)} pairs")
        del enc

    (aI, aT, *_), (bI, bT, *_) = res["A"], res["B"]
    report = {}
    for label, x, y in (("image", aI, bI), ("text", aT, bT)):
        float_cos = np.einsum("ij,ij->i", x, y)
        check_cos = np.einsum("ij,ij->i", dequantize(quantize(x)), y)
        report[label] = {
            "float_vs_float_min": float(float_cos.min()),
            "int8_vs_float_min": float(check_cos.min()),
            "int8_vs_float_p0.1": float(np.percentile(check_cos, 0.1)),
            "int8_vs_float_median": float(np.median(check_cos)),
        }
        print(f"{label:5s}: float A vs float B  min cos {float_cos.min():.6f}")
        print(f"       int8 A vs float B   min cos {check_cos.min():.6f}, "
              f"0.1th pct {np.percentile(check_cos, 0.1):.6f}, median {np.median(check_cos):.6f}")
    worst = min(report["image"]["int8_vs_float_min"], report["text"]["int8_vs_float_min"])
    eta = float(np.ceil(2 * (1 - worst) * 1e4) / 1e4)
    print(f"\nlargest honest deviation 1-cos = {1 - worst:.6f}; a safe choice is --eta {eta} (twice that)")
    report["suggested_eta"] = eta
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"eta_{res['A'][3]}-{a.a_precision}_vs_{res['B'][3]}-{a.b_precision}.json")
    json.dump(report, open(path, "w"), indent=2)
    print(f"saved {path}")


# Distributed run


class _ThreadWorld:
    def __init__(self, size, nodes):
        self.size = size
        self.queues = [queue.Queue() for _ in range(size)]
        self.barrier = threading.Barrier(size)
        self.slots = [None] * size
        self.hosts = [f"node{min(r * nodes // size, nodes - 1)}" for r in range(size)]


class ThreadComm:

    def __init__(self, world, rank):
        self.w, self.rank, self.size = world, rank, world.size
        self.host = world.hosts[rank]
        self.sent_msgs = self.sent_bytes = 0

    def send(self, dest, msg):
        return self.send_bytes(dest, pickle.dumps(msg, protocol=pickle.HIGHEST_PROTOCOL))

    def send_bytes(self, dest, data):
        self.sent_msgs += 1
        self.sent_bytes += len(data)
        self.w.queues[dest].put((self.rank, data))
        return len(data)

    def poll(self):
        try:
            src, data = self.w.queues[self.rank].get_nowait()
        except queue.Empty:
            return None
        return src, pickle.loads(data)

    def _collective(self, value, how, root=0):
        self.w.barrier.wait()
        self.w.slots[self.rank] = value
        self.w.barrier.wait()
        vals = list(self.w.slots)
        self.w.barrier.wait()
        if how == "bcast":
            return pickle.loads(pickle.dumps(vals[root]))
        if how == "gather":
            return vals if self.rank == root else None
        return vals

    def bcast(self, obj, root=0):
        return self._collective(obj, "bcast", root)

    def gather(self, obj, root=0):
        return self._collective(obj, "gather", root)

    def allgather(self, obj):
        return self._collective(obj, "allgather")

    def finish(self):
        self.w.barrier.wait()
        while self.poll() is not None:
            pass


class MPIComm:

    def __init__(self):
        from mpi4py import MPI

        self.MPI = MPI
        self.c = MPI.COMM_WORLD
        self.rank, self.size = self.c.Get_rank(), self.c.Get_size()
        self.host = MPI.Get_processor_name()
        self.st = MPI.Status()
        self.reqs = []
        self.sent_msgs = self.sent_bytes = 0

    def send(self, dest, msg):
        return self.send_bytes(dest, pickle.dumps(msg, protocol=pickle.HIGHEST_PROTOCOL))

    def send_bytes(self, dest, data):
        self.sent_msgs += 1
        self.sent_bytes += len(data)
        self.reqs.append((self.c.Isend([data, self.MPI.BYTE], dest=dest, tag=11), data))
        return len(data)

    def _clean(self):
        if self.reqs:
            self.reqs = [(r, d) for r, d in self.reqs if not r.Test()]

    def poll(self):
        self._clean()
        if self.c.Iprobe(source=self.MPI.ANY_SOURCE, tag=11, status=self.st):
            src, cnt = self.st.Get_source(), self.st.Get_count(self.MPI.BYTE)
            buf = bytearray(cnt)
            self.c.Recv([buf, self.MPI.BYTE], source=src, tag=11)
            return src, pickle.loads(bytes(buf))
        return None

    def bcast(self, obj, root=0):
        return self.c.bcast(obj, root=root)

    def gather(self, obj, root=0):
        return self.c.gather(obj, root=root)

    def allgather(self, obj):
        return self.c.allgather(obj)

    def finish(self):
        while self.reqs:
            self.poll()
        bar = self.c.Ibarrier()
        while not bar.Test():
            self.poll()
            self._clean()


# Shared setup
_PROCESS_CACHE = {}
_CACHE_LOCK = threading.Lock()


def local_split(a):
    with _CACHE_LOCK:
        return _local_split(a)


def _local_split(a):
    key = ("split", a.dataset, a.seed)
    if key not in _PROCESS_CACHE:
        if a.dataset == "synthetic":
            world = SyntheticWorld(seed=a.seed)
            split = make_synthetic(world, a.records or 5000, a.gallery, a.anchors, a.noise, a.partial_share,
                                   image_bytes=a.image_bytes, seed=a.seed)
            _PROCESS_CACHE[key] = (split, world)
        else:
            if not (a.coco_images and a.coco_captions):
                raise SystemExit("--coco-images and --coco-captions are required for --dataset coco")
            split = make_coco(a.coco_images, a.coco_captions, a.coco_instances, a.cxc_sits, a.karpathy_json,
                              a.max_images, a.gallery, a.anchors, a.noise, a.partial_share,
                              a.partial_source, tuple(a.partial_range), seed=a.seed,
                              captions_per_image=a.captions_per_image, max_records=a.records,
                              donors_records_only=getattr(a, "donors_records_only", False))
            _PROCESS_CACHE[key] = (split, None)
    return _PROCESS_CACHE[key]


def make_encoder(a, role, idx, local_idx):
    split, world = local_split(a)
    if a.dataset == "synthetic":
        dev = a.encoder_deviation if role == "validator" else 0.0
        if role == "validator" and a.share_reencode_per_host:
            return HostSharedEncoder(lambda: SyntheticEncoder(world, deviation=dev, seed=1000 + idx),
                                     host_share_folder(a), share_mode(a, idx))
        return SyntheticEncoder(world, deviation=dev, seed=1000 + idx if role == "validator" else a.seed)
    device = a.device
    precision = a.precision
    if role == "validator":
        device = a.validator_device or a.device
        precision = a.validator_precision or a.precision
    if device is None:
        try:
            import torch

            ng = torch.cuda.device_count()
            device = f"cuda:{local_idx % ng}" if ng else "cpu"
        except ImportError:
            device = "cpu"
    share = role == "validator" and a.share_reencode_per_host
    use_cache = bool(a.emb_cache) and not (role == "validator" and (a.no_cache_validators or share))
    key = ("clip", device, precision, use_cache)

    def get():
        with _CACHE_LOCK:
            if key not in _PROCESS_CACHE:
                enc = ClipEncoder(a.clip_model, a.clip_pretrained, device, precision, a.clip_batch)
                _PROCESS_CACHE[key] = with_disk_cache(a, enc, device, precision) if use_cache else enc
            return _PROCESS_CACHE[key]

    if share:
        return HostSharedEncoder(get, host_share_folder(a), share_mode(a, idx))
    return get()


def validator_device(a, local_idx=0):
    dev = a.validator_device or a.device
    if dev is None and (a.dataset == "coco" or getattr(a, "grade_device", "auto") == "cuda"):
        try:
            import torch

            ng = torch.cuda.device_count()
            dev = f"cuda:{local_idx % ng}" if ng else "cpu"
        except ImportError:
            dev = "cpu"
    return dev or "cpu"


def share_mode(a, j):
    des = getattr(a, "_designated", None)
    if des is None:
        return "any"
    return "encoder" if j in des else "reader"


def assign_roles(comm, n_contrib):
    hosts = comm.allgather(comm.host)
    nodes = list(dict.fromkeys(hosts))
    by_node = {h: [r for r, hh in enumerate(hosts) if hh == h and r != 0] for h in nodes}
    contributors = []
    while len(contributors) < n_contrib and any(by_node.values()):
        for h in nodes:
            if by_node[h] and len(contributors) < n_contrib:
                contributors.append(by_node[h].pop(0))
    validators = [r for h in nodes for r in by_node[h]]
    local_idx = {r: [rr for rr, hh in enumerate(hosts) if hh == hosts[r]].index(r) for r in range(len(hosts))}
    return {"hosts": hosts, "nodes": nodes, "contributors": contributors, "validators": validators,
            "local_idx": local_idx}


# Signature round
class AggRound:

    def __init__(self, node, purpose, key, hC):
        self.node, self.purpose, self.key, self.hC = node, purpose, key, hC
        n, F, j = node.n, node.net.fanout, node.j
        order = tree_order(hC, n)
        pos = order.index(j)
        self.parent = order[(pos - 1) // F] if pos > 0 else None
        self.children = [order[c] for c in range(F * pos + 1, min(F * pos + F + 1, n))]
        self.pending = set(self.children)
        self.have, self.sigs, self.seen = {}, {}, set()
        self.sent_up = None
        self.gossip = False
        self.gsent = {}
        self.cert_sent = set()
        self.asked = set()
        self.committed = None
        self.ready = False
        self.t_ready = None
        self.tree_to = False
        self.flooded = False
        self.wrong = False
        self.verifies = 0
        self.msgs = 0
        self.bytes = 0
        self.vkey = "seed/verify_shares" if purpose == "seed" else "agree/verify_signatures"

    def _msg(self, h):
        e = self.node.epoch.e
        if self.purpose == "seed":
            return seed_message(e, self.hC) if h == b"seed" else None
        return vote_message(e, self.hC, h)

    def _send(self, dst, msg):
        self.msgs += 1
        self.bytes += self.node.send_v(dst, msg)

    def _items(self):
        return {(s, h) for h, ss in self.have.items() for s in ss}

    def _pack(self, its):
        return [(s, h, self.sigs[(s, h)]) for s, h in its]

    def _valid(self, s, h, sig):
        ep = self.node.epoch
        if not 0 <= s < len(ep.validator_pks):
            return False
        if self.purpose == "seed":
            if h != b"seed":
                return False
            if getattr(self, "Hm", None) is None:
                self.Hm = seed_point(ep.e, self.hC)
            return ts_verify(sig, self.Hm, ep.seed_pub[s])
        return verify(ep.validator_pks[s], sig, vote_message(ep.e, self.hC, h))

    def _absorb(self, items):
        with self.node.T(self.vkey):
            for s, h, sig in items:
                if (s, h) in self.seen:
                    continue
                self.seen.add((s, h))
                self.verifies += 1
                if self._valid(s, h, sig):
                    self.have.setdefault(h, set()).add(s)
                    self.sigs[(s, h)] = sig

    def start(self, h, sig, now, wrong=False):
        self.wrong = wrong
        self.seen.add((self.node.j, h))
        self.have.setdefault(h, set()).add(self.node.j)
        self.sigs[(self.node.j, h)] = sig
        self.ready, self.t_ready = True, now
        if wrong:
            if self.parent is not None:
                self._send(self.parent, ("AGG", self.purpose, self.key, self.hC, self.node.j, self._pack({(self.node.j, h)})))
            return
        self.progress(now)

    def progress(self, now):
        if self.committed is not None or self.wrong:
            return
        q = self.node.q
        for h, ss in self.have.items():
            if len(ss) >= q:
                self._commit(h, sorted(ss)[:q], now, True)
                return
        if not self.ready:
            return
        mine = self._items()
        if self.parent is not None:
            if self.sent_up is None:
                if not self.pending or self.tree_to:
                    self._send(self.parent, ("AGG", self.purpose, self.key, self.hC, self.node.j, self._pack(mine)))
                    self.sent_up = set(mine)
            else:
                new = mine - self.sent_up
                if new:
                    self._send(self.parent, ("AGG", self.purpose, self.key, self.hC, self.node.j, self._pack(new)))
                    self.sent_up |= new
        if self.gossip:
            for nb in self.node.overlay[self.node.j]:
                new = mine - self.gsent.setdefault(nb, set())
                if new:
                    self._send(nb, ("AGG", self.purpose, self.key, self.hC, self.node.j, self._pack(new)))
                    self.gsent[nb] |= new

    def _send_cert(self, dst):
        if dst not in self.cert_sent:
            self.cert_sent.add(dst)
            h, sigs = self.committed
            self._send(dst, ("CERT", self.purpose, self.key, self.hC, self.node.j, h, sigs))

    def _commit(self, h, signers, now, quorum):
        self.committed = (h, [(s, self.sigs[(s, h)]) for s in signers])
        self.t_commit = now
        for c in self.children:
            self._send_cert(c)
        if self.gossip or (quorum and self.parent is not None):
            for nb in self.node.overlay[self.node.j]:
                self._send_cert(nb)
        for src in self.asked:
            self._send_cert(src)
        self.node.on_round_commit(self, now)

    def _overlay_src(self, src):
        return src not in self.children and src != self.parent

    def on_agg(self, src, items, now):
        if self.wrong:
            return
        if self.committed is not None:
            self._send_cert(src)
            return
        self.asked.add(src)
        self._absorb(items)
        self.pending.discard(src)
        if self._overlay_src(src):
            self.gossip = True
        self.progress(now)

    def on_cert(self, src, h, sigs, now):
        if self.committed is not None or self.wrong:
            return
        self._absorb([(s, h, sig) for s, sig in sigs])
        if len(self.have.get(h, ())) >= self.node.q:
            if self._overlay_src(src):
                self.gossip = True
            self._commit(h, sorted(self.have[h])[:self.node.q], now, False)

    def tick(self, now):
        if self.committed is not None or not self.ready or self.wrong:
            return
        if not self.tree_to and now >= self.t_ready + self.node.net.t_tree:
            self.tree_to = True
            self.progress(now)
        if not self.gossip and now >= self.t_ready + self.node.net.t_gossip:
            self.gossip = True
            self.progress(now)
        if not self.flooded and now >= self.t_ready + 2 * self.node.net.t_gossip:
            self.flooded = True
            payload = self._flood_payload()
            for v in range(self.node.n):
                if v != self.node.j:
                    self._send(v, ("AGG", self.purpose, self.key, self.hC, self.node.j, payload))

    def _flood_payload(self):
        return self._pack(self._items())


class BLSAggRound(AggRound):

    def __init__(self, node, purpose, key, hC):
        super().__init__(node, purpose, key, hC)
        self.parts = {}
        self.best = {}
        self.sent_up = None
        self.gsent = {}

    def _msgh(self, h):
        return vote_message(self.node.epoch.e, self.hC, h)

    def _verify(self, S, h, sig):
        pks = self.node.epoch.validator_bls_pks
        if not S or any(not 0 <= x < len(pks) for x in S):
            return False
        with self.node.T(self.vkey):
            self.verifies += 1
            return _BLS.fast_verify([pks[x] for x in sorted(S)], self._msgh(h), sig)

    def _add(self, S, h, sig):
        lst = self.parts.setdefault(h, [])
        if any(S2 == S for S2, _ in lst):
            return
        lst.append((S, sig))
        union, pieces = set(), []
        for S2, sg in sorted(lst, key=lambda x: -len(x[0])):
            if not (S2 & union):
                union |= S2
                pieces.append(sg)
        old = self.best.get(h)
        if old is None or len(union) > len(old[0]):
            with self.node.T("agree/aggregate"):
                agg = pieces[0] if len(pieces) == 1 else _BLS.aggregate(pieces)
            self.best[h] = (frozenset(union), agg)

    def _absorb(self, items):
        for S, h, sig in items:
            S = frozenset(S)
            if (S, h) in self.seen:
                continue
            self.seen.add((S, h))
            if self._verify(S, h, sig):
                self._add(S, h, sig)

    def _out(self, hs):
        return [(tuple(sorted(self.best[h][0])), h, self.best[h][1]) for h in hs]

    def _flood_payload(self):
        own = [(tuple(sorted(S)), h, sg) for h, lst in self.parts.items() for S, sg in lst
               if S == frozenset([self.node.j])]
        return own + self._out(list(self.best))

    def start(self, h, sig, now, wrong=False):
        self.wrong = wrong
        S = frozenset([self.node.j])
        self.seen.add((S, h))
        self._add(S, h, sig)
        self.ready, self.t_ready = True, now
        if wrong:
            if self.parent is not None:
                self._send(self.parent, ("AGG", self.purpose, self.key, self.hC, self.node.j, self._out([h])))
            return
        self.progress(now)

    def progress(self, now):
        if self.committed is not None or self.wrong:
            return
        for h, (S, agg) in self.best.items():
            if len(S) >= self.node.q:
                self._commit_bls(h, S, agg, now, True)
                return
        if not self.ready:
            return
        if self.parent is not None:
            if self.sent_up is None:
                if not self.pending or self.tree_to:
                    self._send(self.parent, ("AGG", self.purpose, self.key, self.hC, self.node.j,
                                             self._out(list(self.best))))
                    self.sent_up = {h: S for h, (S, _) in self.best.items()}
            else:
                new = [h for h, (S, _) in self.best.items() if self.sent_up.get(h) != S]
                if new:
                    self._send(self.parent, ("AGG", self.purpose, self.key, self.hC, self.node.j, self._out(new)))
                    for h in new:
                        self.sent_up[h] = self.best[h][0]
        if self.gossip:
            for nb in self.node.overlay[self.node.j]:
                g = self.gsent.setdefault(nb, {})
                new = [h for h, (S, _) in self.best.items() if g.get(h) != S]
                if new:
                    self._send(nb, ("AGG", self.purpose, self.key, self.hC, self.node.j, self._out(new)))
                    for h in new:
                        g[h] = self.best[h][0]

    def _send_cert(self, dst):
        if dst not in self.cert_sent:
            self.cert_sent.add(dst)
            h, cert = self.committed
            self._send(dst, ("CERT", self.purpose, self.key, self.hC, self.node.j, h, cert))

    def _commit_bls(self, h, S, agg, now, quorum):
        self.committed = (h, ("BLS", tuple(sorted(S)), agg))
        self.t_commit = now
        for c in self.children:
            self._send_cert(c)
        if self.gossip or (quorum and self.parent is not None):
            for nb in self.node.overlay[self.node.j]:
                self._send_cert(nb)
        for src in self.asked:
            self._send_cert(src)
        self.node.on_round_commit(self, now)

    def on_cert(self, src, h, cert, now):
        if self.committed is not None or self.wrong:
            return
        _, signers, agg = cert
        S = frozenset(signers)
        if len(S) >= self.node.q and len(S) == len(signers) and self._verify(S, h, agg):
            if self._overlay_src(src):
                self.gossip = True
            self._commit_bls(h, S, agg, now, False)


class BroadcastRound(AggRound):

    def start(self, h, sig, now, wrong=False):
        self.wrong = wrong
        self.seen.add((self.node.j, h))
        self.have.setdefault(h, set()).add(self.node.j)
        self.sigs[(self.node.j, h)] = sig
        self.ready, self.t_ready = True, now
        item = self._pack({(self.node.j, h)})
        for v in range(self.node.n):
            if v != self.node.j:
                self._send(v, ("AGG", self.purpose, self.key, self.hC, self.node.j, item))
        if not wrong:
            self.progress(now)

    def progress(self, now):
        if self.committed is not None or self.wrong:
            return
        for h, ss in self.have.items():
            if len(ss) >= self.node.q:
                self.committed = (h, [(s, self.sigs[(s, h)]) for s in sorted(ss)[:self.node.q]])
                self.t_commit = now
                self.node.on_round_commit(self, now)
                return

    def on_agg(self, src, items, now):
        if self.wrong or self.committed is not None:
            return
        self._absorb(items)
        self.progress(now)

    def on_cert(self, src, h, sigs, now):
        return

    def tick(self, now):
        return


class LeaderRound:

    PHASES = 3

    def __init__(self, node, key, hC):
        self.node, self.key, self.hC = node, key, hC
        order = tree_order(hC, node.n)
        skipped = 0
        for L in order:
            if node.behavior[L] == "honest":
                break
            skipped += 1
        self.L = L
        self.delay = skipped * node.net.t_gossip
        self.hD = None
        self.prop = None
        self.qc_ok = {}
        self.voted = set()
        self.votes = {p: {} for p in range(self.PHASES)}
        self.formed = set()
        self.committed = None
        self.start_at = None
        self.proposed = False
        self.t_ready = None
        self.verifies = 0
        self.msgs = 0
        self.bytes = 0

    def _vm(self, phase, h):
        return hs_vote_message(phase, self.node.epoch.e, self.hC, h)

    def _send(self, dst, msg):
        self.msgs += 1
        self.bytes += self.node.send_v(dst, msg)

    def _bcast(self, msg):
        for v in range(self.node.n):
            if v != self.node.j:
                self._send(v, msg)

    def _check(self, sigs, phase, h):
        pks = self.node.epoch.validator_pks
        with self.node.T("agree/verify_signatures"):
            self.verifies += len(sigs)
            ok = {s for s, sig in sigs if verify(pks[s], sig, self._vm(phase, h))}
        return len(ok) >= self.node.bft_q and len(ok) == len(sigs)

    def ready(self, hD, now):
        self.hD, self.t_ready = hD, now
        if self.committed is not None:
            return
        if self.node.j == self.L:
            self.start_at = now + self.delay
        self._try_vote(now)

    def tick(self, now):
        if self.node.j == self.L and not self.proposed and self.start_at is not None and now >= self.start_at:
            self.proposed = True
            with self.node.T("agree/sign_decision"):
                psig = self.node.v.key.sign(H(b"hsprop", self.node.epoch.e, self.hC, self.hD))
                self.votes[0][self.node.j] = self.node.v.key.sign(self._vm(0, self.hD))
            self.prop = self.hD
            self._bcast(("HS", self.key, self.hC, "PROP", 0, self.node.j, (self.hD, psig)))

    def _try_vote(self, now):
        if self.hD is None or self.prop is None or self.node.j == self.L:
            return
        for p in range(self.PHASES):
            if p in self.voted or (p > 0 and not self.qc_ok.get(p)):
                continue
            h = self.hD if self.node.behavior[self.node.j] == "wrong" else self.prop
            if self.node.behavior[self.node.j] != "wrong" and self.prop != self.hD:
                return
            with self.node.T("agree/sign_decision"):
                sig = self.node.v.key.sign(self._vm(p, h))
            self.voted.add(p)
            self._send(self.L, ("HS", self.key, self.hC, "VOTE", p, self.node.j, sig))

    def on_msg(self, kind, phase, src, payload, now):
        q = self.node.bft_q
        if kind == "PROP" and src == self.L:
            h, psig = payload
            with self.node.T("agree/verify_signatures"):
                self.verifies += 1
                ok = verify(self.node.epoch.validator_pks[src], psig, H(b"hsprop", self.node.epoch.e, self.hC, h))
            if ok:
                self.prop = h
                self._try_vote(now)
        elif kind == "VOTE" and self.node.j == self.L and phase not in self.formed:
            with self.node.T("agree/verify_signatures"):
                self.verifies += 1
                ok = verify(self.node.epoch.validator_pks[src], payload, self._vm(phase, self.hD))
            if ok:
                self.votes[phase][src] = payload
            if len(self.votes[phase]) >= q:
                self.formed.add(phase)
                qc = sorted(self.votes[phase].items())[:q]
                if phase + 1 < self.PHASES:
                    with self.node.T("agree/sign_decision"):
                        self.votes[phase + 1][self.node.j] = self.node.v.key.sign(self._vm(phase + 1, self.hD))
                    self._bcast(("HS", self.key, self.hC, "QC", phase + 1, self.node.j, qc))
                else:
                    self._bcast(("HS", self.key, self.hC, "DECIDE", phase, self.node.j, qc))
                    self.committed = (self.hD, qc)
                    self.node.on_leader_commit(self, now)
        elif kind == "QC" and self.prop is not None:
            if self._check(payload, phase - 1, self.prop):
                self.qc_ok[phase] = True
                self._try_vote(now)
        elif kind == "DECIDE" and self.committed is None and self.prop is not None:
            if self._check(payload, phase, self.prop):
                self.committed = (self.prop, payload)
                self.node.on_leader_commit(self, now)


class PBFTRound:

    def __init__(self, node, key, hC):
        self.node, self.key, self.hC = node, key, hC
        order = tree_order(hC, node.n)
        skipped = 0
        for L in order:
            if node.behavior[L] == "honest":
                break
            skipped += 1
        self.L = L
        self.delay = skipped * node.net.t_gossip
        self.hD = None
        self.pp_h = None
        self.prep, self.comm = {}, {}
        self.sent_prep = self.sent_commit = False
        self.committed = None
        self.start_at = None
        self.proposed = False
        self.verifies = 0
        self.msgs = 0
        self.bytes = 0

    def _m(self, kind, h):
        return pbft_message(kind, self.node.epoch.e, self.hC, h)

    def _bcast(self, msg):
        for v in range(self.node.n):
            if v != self.node.j:
                self.msgs += 1
                self.bytes += self.node.send_v(v, msg)

    def _sign(self, kind, h):
        with self.node.T("agree/sign_decision"):
            return self.node.v.key.sign(self._m(kind, h))

    def ready(self, hD, now):
        self.hD = hD
        if self.node.j == self.L:
            self.start_at = now + self.delay
        self._advance(now)

    def tick(self, now):
        if self.node.j == self.L and not self.proposed and self.start_at is not None and now >= self.start_at:
            self.proposed = True
            self.pp_h = self.hD
            self._bcast(("PB", self.key, self.hC, "PP", 0, self.node.j, (self.hD, self._sign("pp", self.hD))))
            self._advance(now)

    def _advance(self, now):
        j, f = self.node.j, self.node.f_bft
        if self.committed is not None or self.hD is None or self.pp_h is None:
            return
        wrong = self.node.behavior[j] == "wrong"
        if j != self.L and not self.sent_prep:
            h = self.hD if wrong else self.pp_h
            if not wrong and self.pp_h != self.hD:
                return
            self.sent_prep = True
            sig = self._sign("prepare", h)
            self.prep.setdefault(h, {})[j] = sig
            self._bcast(("PB", self.key, self.hC, "PREPARE", 0, j, (h, sig)))
        if wrong:
            return
        if not self.sent_commit and len(self.prep.get(self.pp_h, {})) >= 2 * f:
            self.sent_commit = True
            sig = self._sign("commit", self.pp_h)
            self.comm.setdefault(self.pp_h, {})[j] = sig
            self._bcast(("PB", self.key, self.hC, "COMMIT", 0, j, (self.pp_h, sig)))
        if self.sent_commit and len(self.comm.get(self.pp_h, {})) >= 2 * f + 1:
            self.committed = (self.pp_h, sorted(self.comm[self.pp_h].items())[:2 * f + 1])
            self.node.on_leader_commit(self, now)

    def on_msg(self, kind, phase, src, payload, now):
        h, sig = payload
        name = {"PP": "pp", "PREPARE": "prepare", "COMMIT": "commit"}[kind]
        if kind == "PP" and src != self.L:
            return
        with self.node.T("agree/verify_signatures"):
            self.verifies += 1
            ok = verify(self.node.epoch.validator_pks[src], sig, self._m(name, h))
        if not ok:
            return
        if kind == "PP":
            self.pp_h = h
        elif kind == "PREPARE":
            self.prep.setdefault(h, {})[src] = sig
        else:
            self.comm.setdefault(h, {})[src] = sig
        self._advance(now)


# Validator rank
class RemoteStorage:

    def __init__(self, node, records_by_id):
        self.node = node
        self.records = records_by_id
        self.staging = {}
        self.emb = {}
        self.requested = set()

    def fetch_commitment(self, key):
        sb = self.staging[key]
        return sb.commitment, sb.signature, sb.contributor_pk

    def head_info(self, key):
        return getattr(self.staging[key], "head", (None, None))

    def request(self, key):
        if key not in self.emb and key not in self.requested and not self.node.a.staging_dir:
            self.requested.add(key)
            self.node.comm.send(0, ("FETCH", key, self.node.j))

    def done(self, key):
        self.emb.pop(key, None)
        self.requested.discard(key)

    def fetch_embeddings(self, key):
        if key not in self.emb and self.node.a.staging_dir:
            with open(staging_file(self.node.a, key), "rb") as fh:
                self.emb[key] = pickle.load(fh)
        if key not in self.emb:
            self.request(key)
            while key not in self.emb:
                self.node.pump(wait=True)
        ids, hI, hT, qI, qT = self.emb[key]
        return list(ids), list(hI), list(hT), qI, qT

    def fetch_raw(self, key, idx):
        ids = self.emb[key][0]
        ps = [self.records[ids[i]] for i in idx]
        return pmap(load_raw_image, [p.image for p in ps]), [p.text for p in ps]


class _CommitteeEpoch:

    def __init__(self, epoch, members):
        self._ep = epoch
        self.validator_pks = [epoch.validator_pks[m] for m in members]
        self.seed_pub = [epoch.seed_pub[m] for m in members]
        if epoch.validator_bls_pks:
            self.validator_bls_pks = [epoch.validator_bls_pks[m] for m in members]

    def __getattr__(self, name):
        return getattr(self._ep, name)


class CommitteeView:

    def __init__(self, node, members, overlay):
        self._node = node
        self.members = members
        self.n = len(members)
        self.j = members.index(node.j)
        self.q, self.bft_q = committee_quorums(self.n)
        self.f_bft = (self.n - 1) // 3
        self.overlay = overlay
        self.behavior = [node.behavior[m] for m in members]
        self.epoch = _CommitteeEpoch(node.epoch, members)

    def send_v(self, loc, msg):
        return self._node.send_v(self.members[loc], msg)

    def to_global(self, sigs):
        if isinstance(sigs, tuple) and sigs and sigs[0] == "BLS":
            return ("BLS", tuple(self.members[s] for s in sigs[1]), sigs[2])
        return [(self.members[s], sig) for s, sig in sigs]

    def __getattr__(self, name):
        return getattr(self._node, name)


class ValidatorNode:
    def __init__(self, comm, a, j, vranks, epoch, encoder, behavior, overlay, net, records_by_id):
        self.comm, self.a, self.j, self.vranks = comm, a, j, vranks
        self.n, self.f = len(vranks), epoch.f
        self.q = epoch.quorum
        self.f_bft = epoch.f_bft
        self.bft_q = 2 * epoch.f_bft + 1
        self.epoch, self.behavior, self.overlay, self.net = epoch, behavior, overlay, net
        self.v = Validator(j, encoder, epoch.e, behavior[j])
        self.storage = RemoteStorage(self, records_by_id)
        self.T = Timer()
        self.rounds = {}
        self.info = {}
        self.work = collections.deque()
        self.stop = False
        self.delayed = []
        self.dseq = itertools.count()
        comms = epoch.committees or [list(range(self.n))]
        self.committee = next(ci for ci, M in enumerate(comms) if j in M)
        members = comms[self.committee]
        if len(comms) > 1:
            overlay = make_overlay(len(members), min(a.degree, max(len(members) - 1, 2)), a.seed + 7919 * self.committee)
        self.view = CommitteeView(self, members, overlay)

    def send_v(self, j, msg):
        if self.a.extra_delay > 0:
            data = pickle.dumps(msg, protocol=pickle.HIGHEST_PROTOCOL)
            heapq.heappush(self.delayed, (time.perf_counter() + self.a.extra_delay, next(self.dseq), j, data))
            return len(data)
        return self.comm.send(self.vranks[j], msg)

    def _flush(self, now):
        while self.delayed and self.delayed[0][0] <= now:
            _, _, j, data = heapq.heappop(self.delayed)
            self.comm.send_bytes(self.vranks[j], data)

    def _round(self, purpose, key, hC):
        rk = (purpose, key)
        if rk not in self.rounds:
            if purpose == "hotstuff":
                self.rounds[rk] = LeaderRound(self.view, key, hC)
            elif purpose == "pbft":
                self.rounds[rk] = PBFTRound(self.view, key, hC)
            elif purpose == "decision" and self.a.protocol == "broadcast":
                self.rounds[rk] = BroadcastRound(self.view, purpose, key, hC)
            elif purpose == "decision" and self.a.sig == "bls":
                self.rounds[rk] = BLSAggRound(self.view, purpose, key, hC)
            else:
                self.rounds[rk] = AggRound(self.view, purpose, key, hC)
        return self.rounds[rk]

    def _inf(self, key):
        return self.info.setdefault(key, {"reported": False})

    def dispatch(self, src_rank, m):
        now = time.perf_counter()
        kind = m[0]
        if kind == "NEW":
            _, key, C, sig_c, pk_c, prevC, prev_cert = m
            self.storage.staging[key] = types.SimpleNamespace(commitment=C, signature=sig_c, contributor_pk=pk_c,
                                                              head=(prevC, prev_cert))
            inf = self._inf(key)
            if self.a.warmup and not key[1].startswith("warmup") and not getattr(self, "_warm_reset", False):
                self._warm_reset = True
                self.T = Timer()
            inf.update(t_new=now, hC=C.digest())
            self.storage.request(key)
            share =self.v.seed_share(self.epoch, inf["hC"], self.T)
            self._round("seed", key, inf["hC"]).start(b"seed", share, now)
            self._seed_ready(key, now)
        elif kind == "EMB":
            _, key, ids, hI, hT, qI, qT = m
            self.storage.emb[key] = (ids, hI, hT, qI, qT)
        elif kind == "AGG":
            _, purpose, key, hC, sj, items = m
            self._round(purpose, key, hC).on_agg(sj, items, now)
        elif kind == "CERT":
            _, purpose, key, hC, sj, h, sigs = m
            self._round(purpose, key, hC).on_cert(sj, h, sigs, now)
        elif kind == "HS":
            _, key, hC, hk, phase, sj, payload = m
            self._round("hotstuff", key, hC).on_msg(hk, phase, sj, payload, now)
        elif kind == "PB":
            _, key, hC, hk, phase, sj, payload = m
            self._round("pbft", key, hC).on_msg(hk, phase, sj, payload, now)
        elif kind == "STOP":
            self.stop = True

    def pump(self, wait=False, idle=0.0002):
        m = self.comm.poll()
        now = time.perf_counter()
        self.npumped = getattr(self, "npumped", 0) + 1
        if m is not None:
            self.dispatch(*m)
        if m is None or self.npumped % 64 == 0:
            for r in list(self.rounds.values()):
                if r.committed is None:
                    r.tick(now)
            self._flush(now)
            self._check_timeouts(now)
            if m is None and not wait:
                time.sleep(idle)
        return m is not None

    def _check_timeouts(self, now):
        for key, inf in self.info.items():
            if "t_ready" in inf and not inf["reported"] and now > inf["t_ready"] + self.net.t_commit:
                inf["reported"] = True
                self.comm.send(0, ("REPORT", key, self.j, "provisional", None, None, None,
                                   {"own_hD": inf.get("hD")}))

    def on_round_commit(self, rnd, now):
        inf = self._inf(rnd.key)
        if rnd.purpose == "seed":
            h, sigs = rnd.committed
            with self.T("seed/combine"):
                inf["seed"] = seed_from_shares(sigs)
            self._seed_ready(rnd.key, now)
        else:
            self._report(rnd, now)

    def _seed_ready(self, key, now):
        inf = self._inf(key)
        if "seed" in inf and "t_new" in inf and not inf.get("queued"):
            inf["queued"] = True
            inf["seed_wait"] = now - inf["t_new"]
            self.T.add("wait/seed_round", inf["seed_wait"])
            self.work.append(key)

    def on_leader_commit(self, rnd, now):
        self._report(rnd, now)

    def _report(self, rnd, now):
        inf = self._inf(rnd.key)
        if inf["reported"]:
            return
        if "D" not in inf:
            inf["deferred"] = rnd
            return
        inf["reported"] = True
        h, sigs = rnd.committed
        wait = now - inf.get("t_ready", now)
        self.T.add("wait/agreement_round", wait)
        D = inf["D"]
        seed_rnd = self.rounds.get(("seed", rnd.key))
        stats = {
            "compute": inf["compute"], "seed_wait": inf["seed_wait"], "agree_wait": wait,
            "verifies": rnd.verifies + (seed_rnd.verifies if seed_rnd else 0),
            "msgs": rnd.msgs + (seed_rnd.msgs if seed_rnd else 0),
            "bytes": rnd.bytes + (seed_rnd.bytes if seed_rnd else 0),
            "min_cos": inf["stats"].get("min_cos"),
            "cos": inf["stats"].get("cos"), "idx": inf["stats"].get("idx"),
            "own_hD": inf["hD"],
        }
        payload = None
        if D.digest() == h:
            payload = (D.outcome, D.labels, D.scores)
        sigs = self.view.to_global(sigs)
        self.comm.send(0, ("REPORT", rnd.key, self.j, "commit", h, sigs, payload, stats))

    def compute(self, key):
        inf = self.info[key]
        t0 = time.perf_counter()
        res = self.v.process(self.storage, key, self.epoch, inf["seed"], self.T)
        if res is None:
            self.storage.done(key)
            return
        D, hD, sig, stats = res
        self._computed(key, D, hD, sig, stats, time.perf_counter() - t0)

    def _computed(self, key, D, hD, sig, stats, compute_s):
        inf = self.info[key]
        self.storage.done(key)
        now = time.perf_counter()
        inf.update(D=D, hD=hD, compute=compute_s, t_ready=now, stats=stats)
        if self.a.protocol in ("hotstuff", "pbft"):
            self._round(self.a.protocol, key, inf["hC"]).ready(hD, now)
        else:
            self._round("decision", key, inf["hC"]).start(hD, sig, now, wrong=self.behavior[self.j] == "wrong")
        if inf.get("deferred") is not None:
            self._report(inf.pop("deferred"), now)

    def run(self):
        if not getattr(self.a, "compute_thread", False):
            while not self.stop:
                if self.work and self.behavior[self.j] != "crash":
                    self.compute(self.work.popleft())
                else:
                    self.pump()
            return
        done_q = queue.Queue()
        busy = None

        def work(key, seed):
            t0 = time.perf_counter()
            Tw = Timer()
            try:
                res = self.v.process(self.storage, key, self.epoch, seed, Tw)
            except BaseException as ex:
                res = ex
            done_q.put((key, res, Tw, time.perf_counter() - t0))

        while not self.stop:
            if busy is not None:
                try:
                    key, res, Tw, dt = done_q.get_nowait()
                except queue.Empty:
                    pass
                else:
                    busy = None
                    if isinstance(res, BaseException):
                        raise res
                    self.T.merge(Tw)
                    if res is None:
                        self.storage.done(key)
                    else:
                        self._computed(key, *res, dt)
            if busy is None and self.work and self.behavior[self.j] != "crash":
                key = self.work[0]
                if key in self.storage.emb or self.a.staging_dir:
                    self.work.popleft()
                    busy = key
                    threading.Thread(target=work, args=(key, self.info[key]["seed"]), daemon=True).start()
                else:
                    self.storage.request(key)
            self.pump(idle=0.001 if busy is not None else 0.0002)


def validator_main(comm, a, j, vranks, epoch, behavior, net, roles, seed_key=None, bls_sk=None):
    split, _ = local_split(a)
    records = {p.rid: p for p in split.records}
    enc = make_encoder(a, "validator", j, roles["local_idx"][comm.rank])
    grade_on = configure_grading(a, validator_device(a, roles["local_idx"][comm.rank]))
    overlay = make_overlay(len(vranks), a.degree, a.seed)
    node = ValidatorNode(comm, a, j, vranks, epoch, enc, behavior, overlay, net, records)
    node.v.seed_key = seed_key
    node.v.bls_sk = bls_sk
    if a.sign_log:
        os.makedirs(a.sign_log, exist_ok=True)
        node.v.open_sign_log(os.path.join(a.sign_log, f"validator-{epoch.e}-{j}.signed"))
    if a.share_grade_per_host:
        node.v.grader = HostSharedGrader(host_share_folder(a), share_mode(a, j))
        node.v.grader.waiter = None if a.compute_thread else node.pump
    if isinstance(enc, HostSharedEncoder):
        enc.waiter = None if a.compute_thread else node.pump
    if behavior[j] == "crash":
        while not node.stop:
            m = comm.poll()
            if m is not None and m[1][0] == "STOP":
                node.stop = True
            elif m is None:
                time.sleep(0.001)
    else:
        node.run()
    g = _GRADER["gpu"]
    if g is not None and not g.ok:
        grade_on = "cpu (GPU self-check failed)"
    out = {"timer": (dict(node.T.sec), dict(node.T.calls), dict(node.T.kind)), "role": "validator",
           "grade_on": grade_on}
    if isinstance(enc, HostSharedEncoder):
        out["reencode_shared"] = (comm.host, os.getpid(), id(enc), enc.computed, enc.reused)
    return out


# Contributor rank
class _LocalStage:
    def __init__(self):
        self.sb = None

    def stage(self, sb):
        self.sb = sb


def contributor_main(comm, a, ci, epoch, roles):
    split, _ = local_split(a)
    enc = make_encoder(a, "contributor", ci, roles["local_idx"][comm.rank])
    c = Contributor(f"c{ci}", enc)
    T = Timer()
    rng = np.random.default_rng(a.seed + 17 + ci)
    while True:
        m = comm.poll()
        if m is None:
            time.sleep(0.0005)
            continue
        msg = m[1]
        if msg[0] == "STOP":
            break
        _, bname, version, prev, rec_idx, fidx = msg
        pairs = [split.records[i] for i in rec_idx]
        Tc = Timer()
        t0 = time.perf_counter()
        st = _LocalStage()
        C, xI, xT, _ = c.submit(st, pairs, bname, version, epoch.e, epoch.hE, Tc, prev,
                                np.asarray(fidx, dtype=int), a.falsify_mode, a.falsify_alpha, rng,
                                "commit" if a.count_contributor_encoding else "prep", phi=epoch.phi,
                                eta=epoch.eta, edge_offset=a.edge_offset)
        t_encode = sum(v for k, v in Tc.sec.items() if "/encode_" in k)
        sb = st.sb
        if a.staging_dir:
            with Tc("commit/write_staging"):
                path = staging_file(a, C.key)
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path + ".tmp", "wb") as fh:
                    pickle.dump((list(sb.ids), list(sb.hI), list(sb.hT), sb.qI, sb.qT), fh,
                                protocol=pickle.HIGHEST_PROTOCOL)
                os.replace(path + ".tmp", path)
        bad_out = 0
        if len(fidx):
            fi = np.asarray(fidx, dtype=int)
            cosf = np.minimum(np.einsum("ij,ij->i", dequantize(sb.qT[fi]), xT[fi]),
                              np.einsum("ij,ij->i", dequantize(sb.qI[fi]), xI[fi]))
            bad_out = int((cosf < 1 - epoch.eta).sum())
        with Tc("commit/send_to_storage"):
            comm.send(0, ("STAGE", bname, version, C, sb.signature, sb.contributor_pk, sb.ids, sb.hI, sb.hT,
                          sb.qI, sb.qT, dict(Tc.sec), bad_out,
                          time.perf_counter() - t0 - c.encode_wall
                          + (t_encode if a.count_contributor_encoding else 0.0),
                          0.0))
        t_b = time.perf_counter()
        comm.send(0, ("BASE", C.key, xI, xT))
        t_plain = time.perf_counter() - t_b
        comm.send(0, ("PLAINT", C.key, t_plain))
        if not bname.startswith("warmup"):
            T.merge(Tc)
    return {"timer": (dict(T.sec), dict(T.calls), dict(T.kind)), "role": "contributor"}


# Storage and driver
def make_cert(hC, hD, sigs, kind, committee):
    if isinstance(sigs, tuple) and sigs and sigs[0] == "BLS":
        return {"hC": hC, "hD": hD, "sigs": [], "bls": (list(sigs[1]), sigs[2]), "kind": kind, "committee": committee}
    return {"hC": hC, "hD": hD, "sigs": list(sigs), "kind": kind, "committee": committee}


def storage_main(comm, a, epoch, info, roles, behavior, T):
    split, _ = local_split(a)
    storage = SharedStorage(ban_on_fail=a.ban_on_fail)
    vranks = roles["validators"]
    crs = roles["contributors"]
    n, f = len(vranks), epoch.f
    honest = [j for j in range(n) if behavior[j] == "honest"]
    comms = epoch.committees or [list(range(n))]
    G = len(comms)
    honest_in = [[j for j in M if behavior[j] == "honest"] for M in comms]
    rng = np.random.default_rng(a.seed)
    nrec = len(split.records)
    if getattr(a, "batches_per_committee", 0):
        a.batch_size = max(1, math.ceil(nrec / (G * a.batches_per_committee)))
        print(f"  batch size {a.batch_size} records: {a.batches_per_committee} batch(es) for each of "
              f"{G} committee(s)", flush=True)
    plan = []
    n_warm = G if getattr(a, "warmup", False) else 0
    for c in range(n_warm):
        plan.append({"bname": f"warmup{c}", "version": 1, "prev": b"", "idx": list(range(min(a.batch_size, 1000, nrec))),
                     "retract": [], "ci": c % len(crs), "committee": c, "fidx": [], "warmup": True})
    for bi, s0 in enumerate(range(0, nrec, a.batch_size)):
        plan.append({"bname": f"b{bi}", "version": 1, "prev": b"", "idx": list(range(s0, min(s0 + a.batch_size, nrec))),
                     "retract": [], "ci": bi % len(crs), "committee": bi % G})
    n_real = len(plan) - n_warm
    n_fals = int(round(a.falsify_batches * n_real))
    for bi in ((n_warm + rng.choice(n_real, n_fals, replace=False)) if n_fals else []):
        m = len(plan[bi]["idx"])
        nf = min(m, a.falsify_count) if a.falsify_count else max(1, int(round(a.falsify_rate * m)))
        plan[bi]["fidx"] = sorted(rng.choice(m, nf, replace=False).tolist())
    for p in plan:
        p.setdefault("fidx", [])

    state, rows = {}, []
    y_true, y_pred, honest_cos = [], [], []
    unsafe = nondet = conflict_risk = refused_banned = 0
    pending = collections.deque(range(len(plan)))
    inflight = set()
    t_phase0 = time.perf_counter()
    demo_done = not a.demo_update
    warm_left = n_warm
    if n_warm:
        print(f"\nWarm-up: one batch per committee ({n_warm}), not counted in any result ...", flush=True)

    def release(pi):
        p = plan[pi]
        cr = crs[p["ci"]]
        key = (f"c{crs.index(cr)}", p["bname"], p["version"])
        state[key] = {"pi": pi, "t_release": time.perf_counter(), "reports": {}, "published": None,
                      "committee": p["committee"]}
        inflight.add(key)
        comm.send(cr, ("SUBMIT", p["bname"], p["version"], p["prev"], p["idx"], p["fidx"]))

    finished_keys = collections.deque()

    def unverified_of(s):
        ct = s.get("contrib_timer", {})
        u = s.get("t_plain_c", 0.0) + s.get("t_plain_store", 0.0)
        if a.count_contributor_encoding:
            u += sum(v for k, v in ct.items() if "/encode_" in k) + ct.get("commit/load_raw", 0.0)
        return u

    def finish(key, now):
        nonlocal unsafe, nondet, warm_left, t_phase0, conflict_risk
        s = state[key]
        p = plan[s["pi"]]
        inflight.discard(key)
        finished_keys.append(key)
        while len(finished_keys) > 4 * a.inflight + 4:
            old = finished_keys.popleft()
            storage.release(old)
            if a.staging_dir:
                with contextlib.suppress(OSError):
                    os.remove(staging_file(a, old))
        reps = s["reports"]
        if p.get("warmup"):
            warm_left -= 1
            print(f"  warm-up batch for committee {s['committee']} done in {now - s['t_release']:.1f} s", flush=True)
            if warm_left == 0:
                for k in [k for k in T.sec if k.split("/")[0] in ("storage", "publish", "baseline")]:
                    del T.sec[k]
                    T.calls.pop(k, None)
                print(f"\nWarm-up finished. Measured run: {len(plan) - n_warm} batches ...", flush=True)
                t_phase0 = time.perf_counter()
            return None
        commits = {j: r for j, r in reps.items() if r[0] == "commit"}
        hs_ = {r[1] for r in commits.values()}
        if len(hs_) > 1:
            unsafe += 1
        hon_c = honest_in[s["committee"]]
        own = {r[4].get("own_hD") for j, r in commits.items() if j in hon_c}
        if len(own) > 1:
            nondet += 1
        members = comms[s["committee"]]
        honest_hds = [r[4].get("own_hD") for j, r in reps.items() if j in hon_c]
        risk = conflict_possible(honest_hds, len(members) - len(hon_c), committee_quorums(len(members))[0])
        conflict_risk += int(risk)
        stats = [r[4] for r in commits.values()]
        bad = len(p["fidx"])
        pay = next((r[3] for r in commits.values() if r[3] is not None), None)
        if pay is not None and pay[0] == PASS:
            fset = set(p["fidx"])
            keep = [i for i in range(len(p["idx"])) if i not in fset]
            y_true.extend(split.records[p["idx"][i]].label for i in keep)
            y_pred.extend(int(pay[1][i]) for i in keep)
        if stats and stats[0].get("cos") is not None:
            fset = set(p["fidx"])
            honest_cos.extend(float(c) for i, c in zip(stats[0]["idx"], stats[0]["cos"]) if int(i) not in fset)
        ct = s.get("contrib_timer", {})
        t_enc = sum(v for k, v in ct.items() if "/encode_" in k)
        unverified = unverified_of(s)
        rows.append({
            "batch": key[1], "version": key[2], "contributor": key[0], "committee": s["committee"],
            "records": len(p["idx"]),
            "falsified_records": bad, "falsified_outside_tolerance": s.get("bad_out", 0),
            "outcome": (("PASS" if pay[0] == PASS else "FAIL") if pay is not None
                        else "REFUSED (banned)" if s.get("banned") else "NONE"),
            "conflict_possible": risk,
            "detect_prob_theory": detection_probability(len(p["idx"]), s.get("bad_out", 0), epoch.k_sample) if bad else None,
            "committed_validators": sum(1 for j in commits if j in hon_c), "provisional_validators": sum(1 for r in reps.values() if r[0] != "commit"),
            "published_records": (s["published"] or {}).get("published", 0),
            "latency_s": now - s["t_release"],
            "contributor_s": s.get("t_contrib", float("nan")),
            "seed_wait_s": float(np.mean([x["seed_wait"] for x in stats])) if stats else float("nan"),
            "validator_compute_mean_s": float(np.mean([x["compute"] for x in stats])) if stats else float("nan"),
            "validator_compute_max_s": float(np.max([x["compute"] for x in stats])) if stats else float("nan"),
            "agreement_wait_s": float(np.mean([x["agree_wait"] for x in stats])) if stats else float("nan"),
            "publication_s": s.get("t_pub", 0.0),
            "unverified_s": unverified,
            "encode_reference_s": t_enc,
            "messages": int(sum(x["msgs"] for x in stats)),
            "bytes": int(sum(x.get("bytes", 0) for x in stats)),
            "signature_checks": int(sum(x["verifies"] for x in stats)),
        })
        r = rows[-1]
        s["row"] = r
        print(f"  batch {key[1]} v{key[2]}: {r['records']} records, falsified={bad}, {r['outcome']}, "
              f"committed by {r['committed_validators']}/{len(hon_c)} honest validators"
              f"{' of committee ' + str(s['committee']) if G > 1 else ''}, "
              f"published={r['published_records']}, latency {r['latency_s'] * 1e3:.0f} ms", flush=True)
        return pay

    first_good = None
    print(f"\nRunning {len(plan)} batches, protocol={a.protocol}, inflight={a.inflight} ...", flush=True)
    while pending or inflight or not demo_done:
        while pending and len(inflight) < a.inflight:
            if warm_left > 0 and pending[0] >= n_warm:
                break
            release(pending.popleft())
        if not pending and not inflight and not demo_done:
            demo_done = True
            if first_good is not None:
                key0, pi0, cref = first_good
                p0 = plan[pi0]
                plan.append({"bname": p0["bname"], "version": 2, "prev": cref, "idx": p0["idx"][10:],
                             "retract": [split.records[i].rid for i in p0["idx"][:10]], "fidx": [], "ci": p0["ci"],
                             "committee": p0["committee"]})
                print(f"\nVersion update: retract 10 records from {p0['bname']}", flush=True)
                pending.append(len(plan) - 1)
            continue
        msg = comm.poll()
        now = time.perf_counter()
        if msg is None:
            for key in list(inflight):
                if now - state[key]["t_release"] > a.t_commit + 60:
                    print(f"  batch {key} timed out", flush=True)
                    finish(key, now)
            time.sleep(0.0002)
            continue
        src, m = msg
        if m[0] == "STAGE":
            _, bname, version, C, sig, pk, ids, hI, hT, qI, qT, ctimer, bad_out, t_contrib, t_plain = m
            with T("storage/stage_batch"):
                accepted = storage.stage(StagedBatch(C, sig, pk, ids, hI, hT, qI, qT, None, None))
            if not accepted:
                if C.c in storage.banned and C.key in state and C.key in inflight:
                    refused_banned += 1
                    state[C.key]["banned"] = True
                    print(f"  refused {C.key}: contributor {C.c} is banned after a FAIL certificate", flush=True)
                    finish(C.key, time.perf_counter())
                    continue
                print(f"  refused a second commitment for {C.key}; kept as evidence", flush=True)
                continue
            s = state[C.key]
            s.update(contrib_timer=ctimer, bad_out=bad_out, t_contrib=t_contrib)
            with T("storage/notify_validators"):
                prevC, prev_cert = storage.head_info(C.key)
                for jj in comms[s["committee"]]:
                    comm.send(vranks[jj], ("NEW", C.key, C, sig, pk, prevC, prev_cert))
        elif m[0] == "PLAINT":
            _, key, t_plain = m
            if key in state:
                state[key]["t_plain_c"] = t_plain
        elif m[0] == "BASE":
            _, key, xI_, xT_ = m
            t_b = time.perf_counter()
            storage.unverified.clear()
            with T("baseline/write_store"):
                for i in range(len(xI_)):
                    storage.unverified[(key, i)] = (xI_[i], xT_[i])
            state[key]["t_plain_store"] = time.perf_counter() - t_b
        elif m[0] == "FETCH":
            _, key, j = m
            with T("storage/serve_embeddings"):
                sb = storage.staging[key]
                comm.send(src, ("EMB", key, sb.ids, sb.hI, sb.hT, sb.qI, sb.qT))
        elif m[0] == "REPORT":
            _, key, j, status, h, sigs, payload, stats = m
            if key not in inflight:
                continue
            s = state[key]
            s["reports"][j] = (status, h, sigs, payload, stats)
            if status == "commit" and s["published"] is None and payload is not None:
                outcome, labels, scores = payload
                C = storage.staging[key].commitment
                D = Decision(C.digest(), outcome, labels, scores)
                cert = make_cert(C.digest(), h, sigs, a.protocol, s["committee"] if G > 1 else None)
                p = plan[s["pi"]]
                t0 = time.perf_counter()
                s["published"] = publish(storage, key, D, cert, epoch, T, p["retract"])
                s["t_pub"] = time.perf_counter() - t0
                s["pub_h"], s["pub_outcome"] = h, outcome
                if first_good is None and outcome == PASS and not p["fidx"] and key[2] == 1 and not p.get("warmup"):
                    first_good = (key, s["pi"], certificate_digest(cert))
            elif status == "commit" and payload is not None and h != s.get("pub_h"):
                C = storage.staging[key].commitment
                cert2 = make_cert(C.digest(), h, sigs, a.protocol, s["committee"] if G > 1 else None)
                if check_certificate(cert2, epoch):
                    storage.evidence.append(("conflicting certificates", key, h, s.get("pub_h")))
                    s["conflict_resolved"] = True
                    if payload[0] == FAIL and s.get("pub_outcome") == PASS:
                        for rid, rec in storage.verified.items():
                            if rec["batch"] == key:
                                rec["current"] = False
                        s["pub_h"], s["pub_outcome"] = h, FAIL
                        print(f"  batch {key}: a Fail certificate also exists, so the batch is withdrawn", flush=True)
            if all(j2 in s["reports"] for j2 in honest_in[s["committee"]]):
                finish(key, time.perf_counter())
    wall = time.perf_counter() - t_phase0
    t_end = time.perf_counter() + 5.0
    while time.perf_counter() < t_end and any("row" in s and "t_plain_c" not in s for s in state.values()):
        msg = comm.poll()
        if msg is None:
            time.sleep(0.001)
            continue
        src, m = msg
        if m[0] == "PLAINT" and m[1] in state:
            state[m[1]]["t_plain_c"] = m[2]
        elif m[0] == "BASE":
            _, key, xI_, xT_ = m
            t_b = time.perf_counter()
            storage.unverified.clear()
            for i in range(len(xI_)):
                storage.unverified[(key, i)] = (xI_[i], xT_[i])
            state[key]["t_plain_store"] = time.perf_counter() - t_b
    for s in state.values():
        if "row" in s:
            s["row"]["unverified_s"] = unverified_of(s)
    history_ok = None
    if a.demo_update and first_good is not None:
        key0 = first_good[0]
        with T("publish/check_history"):
            history_ok = check_history(storage, key0[0], key0[1], epoch)
    return {"rows": rows, "y_true": y_true, "y_pred": y_pred, "honest_cos": honest_cos, "unsafe": unsafe,
            "nondet": nondet, "wall": wall, "history_ok": history_ok, "conflict_risk": conflict_risk,
            "banned": sorted(storage.banned), "refused_banned": refused_banned,
            "verified": sum(1 for v in storage.verified.values() if v["current"])}


def distributed_report(a, res, T, epoch, info, roles, behavior, comm):
    rows = res["rows"]
    n = len(roles["validators"])
    nb = len(rows)
    nrec = sum(r["records"] for r in rows)
    ran = sum(1 for b in behavior if b != "crash")
    G = len(epoch.committees or [0])
    trows = timing_rows(T, nb, nrec, ran / G)
    print("\n================ TIME BREAKDOWN ================")
    print("(validator rows are averages per validator; all times are measured)")
    print_timing(trows)
    if a.dataset == "coco" or a.share_reencode_per_host:
        mode = ("real, shared once per machine (--share-reencode-per-host)" if a.share_reencode_per_host
                else "real, every validator itself" if (a.no_cache_validators or not a.emb_cache)
                else "read from --emb-cache (not real re-encoding)")
        print(f"\n   re-encoding of the sample: {mode}; sample size k = {epoch.k_sample} records per batch")
        for h, v in getattr(a, "_reencode_per_host", {}).items():
            print(f"   {h}: {v['computed']} records encoded, {v['reused']} reused by other validators "
                  f"(charged the same measured time)")
    if a.share_grade_per_host:
        print("   graded admission: shared once per machine (--share-grade-per-host), each validator "
              "charged the measured time")
    print(f"   graded admission ran on: {', '.join(getattr(a, '_grade_on', ['cpu']))}; "
          f"I/O and decoding threads per process: {a.io_threads}")

    def mean(k):
        v = [r[k] for r in rows if r[k] is not None and not (isinstance(r[k], float) and np.isnan(r[k]))]
        return float(np.mean(v)) if v else float("nan")

    print("\n================ END-TO-END LATENCY PER BATCH (mean, measured) ================")
    first = "contributor encode + commit" if a.count_contributor_encoding else "contributor commit"
    for name, k in [(first, "contributor_s"), ("seed round", "seed_wait_s"),
                    ("validator compute (mean)", "validator_compute_mean_s"),
                    ("validator compute (slowest)", "validator_compute_max_s"),
                    ("agreement round", "agreement_wait_s"), ("publication", "publication_s"),
                    ("TOTAL (release to all honest committed)", "latency_s"),
                    ("unverified store (plain insert)", "unverified_s")]:
        print(f"   {name:40s} {mean(k) * 1e3:10.1f} ms")
    ovh = print_overheads(a, mean("latency_s"), mean("unverified_s"), mean("encode_reference_s"))
    print(f"\n   throughput: {nrec / res['wall']:,.0f} records/s over {res['wall']:.1f} s "
          f"(inflight={a.inflight}; raise --inflight to measure peak throughput)")
    print(f"   per batch between validators: {mean('messages'):.0f} messages, {mean('bytes'):,.0f} bytes, "
          f"{mean('signature_checks'):.0f} signature checks")
    n_committed = sum(1 for r in rows if r["committed_validators"] > 0)
    n_all = sum(1 for r in rows if r["committed_validators"] > 0 and r["provisional_validators"] == 0)
    print(f"   batches committed: {n_committed}/{nb} by at least one honest validator, "
          f"{n_all}/{nb} by every honest validator of their committee")
    print(f"   validators read staged embeddings from: "
          f"{'the shared folder ' + a.staging_dir if a.staging_dir else 'the storage rank (one copy sent per validator)'}")

    print("\n================ OUTCOME ================")
    out = {"args": vars(a), "thresholds": info["thresholds"], "k_sample": epoch.k_sample,
           "committees": epoch.committees if G > 1 else None,
           "committee_failure_prob": ({f"{fr:.2f}": committee_failure_prob(n, G, int(fr * n))
                                       for fr in (0.1, 0.2, 0.25, 1 / 3)} if G > 1 else None),
           "committee_size_table": committee_size_table(n) if G > 1 else None,
           "embedding_fetch": "shared_staging_dir" if a.staging_dir else "from_storage_rank",
           "signatures": f"bls ({_BLS.name})" if a.sig == "bls" else "ed25519",
           "reencode_mode": ("shared_per_host" if a.share_reencode_per_host else
                             "every_validator" if (a.no_cache_validators or not a.emb_cache) else "from_cache"),
           "reencode_per_host": getattr(a, "_reencode_per_host", {}),
           "grade_on": getattr(a, "_grade_on", ["cpu"]), "io_threads": a.io_threads,
           "grade_mode": "shared_per_host" if a.share_grade_per_host else "every_validator",
           "placement": {"nodes": roles["nodes"], "contributors": roles["contributors"],
                         "validators": roles["validators"]}}
    print(f"   grading rule: {a.grade_rule}")
    if res["y_true"]:
        M = confusion(res["y_true"], res["y_pred"])
        per, acc, macro = class_metrics(M)
        print_confusion(M, "Graded admission on records of passing batches")
        print(f"   accuracy {acc:.3f}   macro-F1 {macro:.3f}")
        rates = admission_rates(M)
        print_admission_rates(rates)
        out.update({"confusion": M, "accuracy": acc, "macro_f1": macro, "per_class": per, **rates})
    fb = [r for r in rows if r["falsified_records"] > 0]
    if fb:
        det = np.mean([r["outcome"] == "FAIL" for r in fb])
        theo = np.mean([r["detect_prob_theory"] for r in fb])
        print(f"   batches with falsified embeddings: {len(fb)}, detected {det:.3f} (theory {theo:.3f})")
        out.update({"detection_rate": det, "detection_theory": theo})
    hb = [r for r in rows if r["falsified_records"] == 0]
    if hb:
        print(f"   honest batches wrongly failed: {np.mean([r['outcome'] == 'FAIL' for r in hb]):.3f}")
    if res["honest_cos"]:
        print(f"   honest sampled cosine: min {min(res['honest_cos']):.5f} (tolerance 1-eta = {1 - a.eta:.5f})")
    print(f"   honest validators always reached identical decisions: {res['nondet'] == 0} "
          f"({res['nondet']} batch(es) with a split)")
    print(f"   conflicting certificates: {res['unsafe']}")
    print(f"   batches where equivocating faulty validators COULD certify two decisions "
          f"(--quorum {SETTINGS['mode']}): {res['conflict_risk']}")
    if a.ban_on_fail:
        print(f"   banned contributors: {res['banned']}; batches refused after a ban: {res['refused_banned']}")
    print(f"   records in verified zone: {res['verified']}")
    if res["history_ok"] is not None:
        print(f"   version history verifies: {res['history_ok']}")
    out.update({"nondeterministic_batches": res["nondet"], "conflicting_certificates": res["unsafe"],
                "conflict_possible_batches": res["conflict_risk"], "quorum_mode": SETTINGS["mode"],
                "banned_contributors": res["banned"], "batches_refused_after_ban": res["refused_banned"],
                "throughput_records_per_s": nrec / res["wall"], "history_ok": res["history_ok"],
                "workload": {"records": nrec, "batches": nb, "batch_size": a.batch_size, "validators": n,
                             "f": epoch.f, "contributors": len(roles["contributors"]),
                             "machines": len(roles["nodes"]), "crash": a.crash, "wrong": a.wrong,
                             "noise": a.noise, "dataset": a.dataset, "backend": a.backend},
                "overheads": ovh,
                "latency_parts_ms": {k: 1e3 * mean(k) for k in ("contributor_s", "seed_wait_s",
                                     "validator_compute_mean_s", "validator_compute_max_s",
                                     "agreement_wait_s", "publication_s", "latency_s", "unverified_s")},
                "protocols": {a.protocol: {"latency_mean_ms": 1e3 * mean("latency_s"),
                                           "throughput_records_per_s": nrec / res["wall"],
                                           "messages_per_batch": mean("messages"),
                                           "bytes_per_batch": mean("bytes"),
                                           "committed_batches": n_committed, "batches": nb,
                                           "committed_by_all_honest": n_all,
                                           "simulated": False}}})
    stamp = time.strftime("%Y%m%d-%H%M%S")
    outdir = os.path.join(a.out, f"{a.backend}_{a.dataset}_{a.protocol}_n{n}_{stamp}")
    os.makedirs(outdir, exist_ok=True)
    save_csv(os.path.join(outdir, "timing.csv"), trows)
    save_csv(os.path.join(outdir, "batches.csv"), rows)
    save_json(os.path.join(outdir, "summary.json"), out)
    print(f"\nSaved timing.csv, batches.csv and summary.json to {outdir}")


def describe_committees(a, epoch, behavior, roles):
    comms = epoch.committees
    sizes = [len(M) for M in comms]
    print(f"  {len(comms)} committees of {min(sizes)}-{max(sizes)} validators; each batch goes to one committee, "
          f"and the committees work on different batches at the same time")
    for ci, M in enumerate(comms):
        q_vv, q_bft = committee_quorums(len(M))
        bad = sum(1 for j in M if behavior[j] != "honest")
        tol = vv_tolerance(len(M))
        hosts = sorted({roles["hosts"][roles["validators"][j]] for j in M})
        per_host = collections.Counter(roles["hosts"][roles["validators"][j]] for j in M)
        mix = ", ".join(f"{per_host[h]}" for h in roles["nodes"] if per_host[h])
        print(f"    committee {ci}: validators {M}, VeriVec needs {q_vv} of {len(M)}"
              f"{', ' + str(q_bft) + ' for HotStuff/PBFT' if a.protocol in ('hotstuff', 'pbft') else ''}; "
              f"faulty here {bad} (tolerates {tol}); on {len(hosts)} machine(s), validators per machine: {mix}")
        if bad > tol:
            print(f"    WARNING: committee {ci} has more faulty validators than it tolerates")
    n = len(behavior)
    for frac in (0.1, 0.2, 0.25, 1 / 3):
        p = committee_failure_prob(n, len(comms), int(frac * n))
        print(f"    if {frac:.0%} of all validators were faulty, chance some committee has a faulty majority: {p:.2e}")
    print("    committee size vs. chance that some committee gets a faulty majority "
          f"(with {n} validators in total):")
    for c, row in committee_size_table(n).items():
        print(f"      size {c:3d} ({n // c:3d} committees): "
              + ", ".join(f"{fr} faulty {p:.1e}" for fr, p in row.items()))
    if a.inflight < len(comms):
        print(f"  NOTE: --inflight {a.inflight} is below the number of committees; "
              f"use at least --inflight {2 * len(comms)} so every committee has work", flush=True)


def rank_main(comm, a):
    roles = assign_roles(comm, a.contributors)
    a._run_token = comm.bcast(uuid.uuid4().hex[:16] if comm.rank == 0 else None, root=0)
    if a.staging_dir and comm.rank == 0:
        os.makedirs(os.path.join(a.staging_dir, a._run_token), exist_ok=True)
    vranks = roles["validators"]
    n = len(vranks)
    if a.committee_size:
        a.committees = max(1, n // a.committee_size)
        if a._inflight_auto:
            a.inflight = 2 * a.committees if a.committees > 1 else 1
    if a.committees > 1 and n // a.committees < 3:
        if comm.rank == 0:
            print(f"{n} validators cannot form {a.committees} committees of at least 3; use fewer committees "
                  f"or more ranks per machine (each committee needs 3 or more validators).")
        return
    if not roles["contributors"] or n < 4:
        if comm.rank == 0:
            print(f"Need at least 1 storage rank + {a.contributors} contributor(s) + 4 validators; "
                  f"got {comm.size} ranks.")
        return
    f, q_vv, f_bft = quorum_sizes(a, n)
    behavior = ["honest"] * n
    for k in range(a.crash):
        behavior[n - 1 - k] = "crash"
    for k in range(a.wrong):
        behavior[n - 1 - a.crash - k] = "wrong"
    host_of = [roles["hosts"][r] for r in vranks]
    groups = [[j for j in range(n) if host_of[j] == h] for h in roles["nodes"]]
    groups = [g for g in groups if g]
    spread = None
    if a.committee_spread:
        if a.committee_per_host:
            if comm.rank == 0:
                print("--committee-spread and --committee-per-host exclude each other; choose one.")
            return
        if a.committees <= 1:
            if comm.rank == 0:
                print("--committee-spread needs more than one committee: add --committees G or --committee-size C.")
            return
        if min(len(g) for g in groups) < a.committees and comm.rank == 0:
            print(f"NOTE: some machine has fewer validators ({min(len(g) for g in groups)}) than there are "
                  f"committees ({a.committees}), so not every committee gets a validator from every machine.")
        spread = make_spread_committees(groups, a.committees, a.seed)
        if min(len(M) for M in spread) < 3:
            if comm.rank == 0:
                print(f"--committee-spread: committees of {[len(M) for M in spread]} validators; each needs 3 or more.")
            return
    if a.crash_frac or a.wrong_frac:
        behavior = ["honest"] * n
        a._fault_plan = []
        a._fault_unit = "committee" if spread else "machine"
        fault_groups = [interleave_by_machine(M, host_of) for M in spread] if spread else groups
        for g in fault_groups:
            m, tol = len(g), vv_tolerance(len(g))
            nc = int(math.floor(a.crash_frac * m + 1e-9))
            nw = int(math.floor(a.wrong_frac * m + 1e-9))
            if nc + nw > tol:
                nw = max(0, tol - nc)
                nc = min(nc, tol)
            for j in g[m - nc:]:
                behavior[j] = "crash"
            for j in g[m - nc - nw:m - nc]:
                behavior[j] = "wrong"
            a._fault_plan.append((m, nc, nw))
    a._host_groups = spread
    if a.committee_per_host:
        if min(len(g) for g in groups) < 3:
            if comm.rank == 0:
                print(f"--committee-per-host: every machine needs at least 3 validators; got "
                      f"{[len(g) for g in groups]}. Use more ranks per machine.")
            return
        a._host_groups = groups
        a.committees = len(groups)
        if a._inflight_auto:
            a.inflight = 2 * a.committees if a.committees > 1 else 1
    if (a.share_reencode_per_host or a.share_grade_per_host) and (a.committee_per_host or a.committees <= 1):
        a._designated = {min([j for j in g if behavior[j] != "crash"] or g) for g in groups}
    elif (a.share_reencode_per_host or a.share_grade_per_host) and spread:
        a._designated = set()
        for M in spread:
            for g in groups:
                part = [j for j in g if j in set(M)]
                if part:
                    a._designated.add(min([j for j in part if behavior[j] != "crash"] or part))
    else:
        a._designated = None
    net = Net(a.latency, a.bandwidth, a.fanout, a.degree, a.t_tree, a.t_gossip, a.t_commit)
    T = Timer()
    if comm.rank == 0:
        print(f"{comm.size} ranks on {len(roles['nodes'])} machine(s): rank 0 = storage, "
              f"{len(roles['contributors'])} contributors, {n} validators (f={f}, crash={a.crash}, wrong={a.wrong})")
        print(f"{a.protocol} needs {q_vv if a.protocol in ('leaderless', 'broadcast') else 2 * f_bft + 1} "
              f"of {n} signatures (VeriVec quorum: {SETTINGS['mode']})")
        for h in roles["nodes"]:
            rs = [r for r, hh in enumerate(roles["hosts"]) if hh == h]
            desc = ["storage" if r == 0 else f"contrib{roles['contributors'].index(r)}" if r in roles["contributors"]
                    else f"val{vranks.index(r)}" + ("(crash)" if behavior[vranks.index(r)] == "crash" else
                                                     "(wrong)" if behavior[vranks.index(r)] == "wrong" else "")
                    for r in rs]
            print(f"   {h}: {', '.join(desc)}")
        if getattr(a, "_fault_plan", None):
            tot = sum(c + w for _, c, w in a._fault_plan)
            print(f"faulty validators per {getattr(a, '_fault_unit', 'machine')} (size: crashed + wrong): "
                  + ", ".join(f"{m}: {c}+{w}" for m, c, w in a._fault_plan)
                  + f"; in total {tot} of {n} ({100 * tot / n:.1f}%)")
        elif a.crash + a.wrong > f:
            print(f"WARNING: {a.crash + a.wrong} faulty validators is more than f={f}")
        split, _ = local_split(a)
        print(split.describe())
        print("Epoch setup ...", flush=True)
        enc = make_encoder(a, "storage", 0, roles["local_idx"][0])
        epoch, info = setup_epoch(a, split, enc, n, f, T)
        print(f"  thresholds {info['thresholds']}, sample size k={epoch.k_sample}", flush=True)
        if len(epoch.committees) > 1:
            describe_committees(a, epoch, behavior, roles)
        info_small = {"thresholds": info["thresholds"]}
    else:
        local_split(a)
        epoch = info = info_small = None
    epoch = comm.bcast(epoch, root=0)
    j = vranks.index(comm.rank) if comm.rank in vranks else None
    bls_sk = None
    if a.sig == "bls":
        load_bls()
        if j is not None:
            bls_sk = _BLS.keygen(H(b"bls", a.seed, epoch.e, j))
    pk = (Validator(j, None, epoch.e).pk, _BLS.pk(bls_sk) if bls_sk is not None else None) if j is not None else None
    pks = comm.allgather(pk)
    epoch.validator_pks = [pks[r][0] for r in vranks]
    if a.sig == "bls":
        epoch.validator_bls_pks = [pks[r][1] for r in vranks]
        if comm.rank == 0:
            print(f"Decision votes use BLS aggregate signatures ({_BLS.name})"
                  + ("" if a.protocol == "leaderless" else "; note: --sig bls applies to VeriVec only, "
                     "the HotStuff/PBFT baselines keep Ed25519"), flush=True)
    epoch.phi = config_digest(epoch)
    my_share = None
    if comm.rank == 0:
        for jj, r in enumerate(vranks):
            if r == 0:
                continue
            comm.send(r, ("SHARE", jj, info["seed_shares"][jj]))
    elif j is not None:
        while my_share is None:
            m = comm.poll()
            if m is not None and m[1][0] == "SHARE":
                my_share = m[1][2]
    result = None
    if comm.rank == 0:
        result = storage_main(comm, a, epoch, info, roles, behavior, T)
        for r in range(1, comm.size):
            comm.send(r, ("STOP",))
        mine = {"timer": (dict(T.sec), dict(T.calls), dict(T.kind)), "role": "storage"}
    elif comm.rank in roles["contributors"]:
        mine = contributor_main(comm, a, roles["contributors"].index(comm.rank), epoch, roles)
    else:
        mine = validator_main(comm, a, j, vranks, epoch, behavior, net, roles, my_share, bls_sk)
    save_embedding_caches(report=comm.rank == 0 or a.backend == "mpi")
    comm.finish()
    if (a.share_reencode_per_host or a.share_grade_per_host) and j is not None:
        shutil.rmtree(host_share_folder(a), ignore_errors=True)
    if a.staging_dir and comm.rank == 0:
        shutil.rmtree(os.path.join(a.staging_dir, a._run_token), ignore_errors=True)
    gathered = comm.gather(mine, root=0)
    if comm.rank == 0:
        shared = {}
        for g in gathered[1:]:
            if "reencode_shared" in g:
                host, pid, eid, comp, reu = g["reencode_shared"]
                shared[(host, pid, eid)] = (host, comp, reu)
        per_host = {}
        for host, comp, reu in shared.values():
            c0, r0 = per_host.get(host, (0, 0))
            per_host[host] = (c0 + comp, r0 + reu)
        a._reencode_per_host = {h: {"computed": c, "reused": r} for h, (c, r) in per_host.items()}
        a._grade_on = sorted({g["grade_on"] for g in gathered[1:] if g.get("role") == "validator"})
        for g in gathered[1:]:
            sec, calls, kind = g["timer"]
            for k, v in sec.items():
                T.add(k, v, calls.get(k, 1), kind.get(k, "measured"))
        distributed_report(a, result, T, epoch, info, roles, behavior, comm)


def run_threads(a):
    world = _ThreadWorld(a.ranks, max(1, a.fake_nodes))
    errors = []

    def target(r):
        try:
            rank_main(ThreadComm(world, r), a)
        except BaseException as ex:
            import traceback

            errors.append(ex)
            traceback.print_exc()
            os._exit(1)

    ths = [threading.Thread(target=target, args=(r,), daemon=True) for r in range(a.ranks)]
    for t in ths:
        t.start()
    for t in ths:
        t.join()


def run_mpi(a):
    rank_main(MPIComm(), a)


# Main pipeline
RUN_HELP = __doc__


def parse():
    ap = argparse.ArgumentParser(description=RUN_HELP, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_argument_group("data")
    g.add_argument("--dataset", choices=["synthetic", "coco"], default="synthetic")
    g.add_argument("--records", type=int, default=None,
                   help="number of submitted pairs (workload size). synthetic: default 5000; "
                        "coco: default all available pairs, otherwise capped at this number")
    g.add_argument("--gallery", type=int, default=1000, help="anchor gallery size |G|")
    g.add_argument("--anchors", type=int, default=300, help="calibration anchors per class")
    g.add_argument("--noise", type=float, default=0.4, help="fraction of submitted pairs that are not well matched")
    g.add_argument("--partial-share", type=float, default=0.5, help="share of the noisy pairs that are partial (rest mismatched)")
    g.add_argument("--image-bytes", type=int, default=20000, help="synthetic: size of each raw image")
    g.add_argument("--encoder-deviation", type=float, default=0.002,
                   help="synthetic: numeric noise of validator encoders (imitates GPU differences)")
    g.add_argument("--coco-images", nargs="+", help="folder(s) with COCO images, e.g. train2014/ val2014/")
    g.add_argument("--coco-captions", nargs="+", help="captions_*.json file(s), same order as the folders")
    g.add_argument("--coco-instances", nargs="+",
                   help="instances_*.json file(s) (optional; used for partial and mismatched pairs)")
    g.add_argument("--captions-per-image", type=int, default=1,
                   help="coco: use up to this many captions of each record image (1-5); 5 gives about "
                        "600k pairs from train2014 + val2014")
    g.add_argument("--cxc-sits", help="CxC SITS csv with human ratings (optional)")
    g.add_argument("--karpathy-json", help="dataset_coco.json (optional; resolves CxC caption keys)")
    g.add_argument("--partial-source", choices=["auto", "cxc", "category", "truncate"], default="auto")
    g.add_argument("--donors-records-only", action="store_true",
                   help="borrow wrong captions only from record images, never from gallery or anchor images")
    g.add_argument("--partial-range", type=float, nargs=2, default=[2.0, 4.0], help="CxC ratings counted as partial")
    g.add_argument("--max-images", type=int, default=None, help="coco: use only this many images (start small)")

    g = ap.add_argument_group("encoder (coco)")
    g.add_argument("--clip-model", default="ViT-B-32")
    g.add_argument("--clip-pretrained", default="openai")
    g.add_argument("--device", default=None, help="contributor device, e.g. cuda or cpu")
    g.add_argument("--precision", choices=["fp32", "fp16"], default="fp32")
    g.add_argument("--validator-device", default=None, help="validator device (default: same as contributor)")
    g.add_argument("--validator-precision", choices=["fp32", "fp16"], default=None)
    g.add_argument("--clip-batch", type=int, default=256)
    g.add_argument("--count-contributor-encoding", action="store_true",
                   help="count the contributor's encoding as part of submission (default: embeddings are "
                        "prepared before submission and not counted, as in vector-store benchmarks)")
    g.add_argument("--emb-cache", default=None, metavar="DIR",
                   help="save CLIP embeddings in this folder and reuse them in later runs")
    g.add_argument("--no-cache-validators", action="store_true",
                   help="with --emb-cache: validators still re-encode their samples for real")
    g.add_argument("--share-reencode-per-host", action="store_true",
                   help="mpi/threads: validators on the same machine share one real re-encoding of the "
                        "sample; each is charged the measured time (models one validator per GPU)")
    g.add_argument("--share-dir", default=None, metavar="DIR",
                   help="local folder for --share-reencode-per-host (default: the system temp folder); "
                        "use a folder on the machine's own disk, not on EFS")
    g.add_argument("--no-share-reencode", action="store_true",
                   help="every simulated validator re-encodes its sample itself (slower, more faithful)")
    g.add_argument("--share-grade-per-host", action="store_true",
                   help="mpi/threads: validators on the same machine share one graded admission of each batch; "
                        "each is charged the measured time (models one validator per GPU, like "
                        "--share-reencode-per-host). Same results")
    g.add_argument("--io-threads", type=int, default=min(8, os.cpu_count() or 1),
                   help="threads per process for reading, hashing and decoding images (same results, less "
                        "waiting; default min(8, CPUs)). Use 1 for the old one-by-one behaviour")
    g.add_argument("--grade-device", choices=["auto", "cpu", "cuda"], default="auto",
                   help="where validators run graded admission. auto: the GPU for --dataset coco when the "
                        "validator has one, else the CPU. Results are identical on both (checked at start)")

    g = ap.add_argument_group("system")
    g.add_argument("--batch-size", type=int, default=1000)
    g.add_argument("--staging-dir", default=None, metavar="DIR",
                   help="threads/mpi: shared folder seen by every machine (e.g. on EFS). Contributors write staged "
                        "batches there and validators read them directly, instead of the storage rank sending "
                        "one copy to every validator")
    g.add_argument("--sig", choices=["ed25519", "bls"], default="ed25519",
                   help="threads/mpi: signatures for VeriVec's decision votes. bls aggregates them along the tree, "
                        "so a certificate is one signature checked once (needs: pip install blspy)")
    g.add_argument("--committee-per-host", action="store_true",
                   help="threads/mpi: the validators of each machine form one committee (one instance = one "
                        "committee). Messages inside a committee then stay on one machine: add --extra-delay "
                        "to imitate a network. Overrides --committee-size and --committees")
    g.add_argument("--committee-spread", action="store_true",
                   help="threads/mpi: with --committees G or --committee-size C, every committee takes the same "
                        "number of validators from each machine (one institution per machine: every committee "
                        "spans all institutions, its messages cross the real network, and one machine going "
                        "down removes only a share of each committee). With --crash-frac/--wrong-frac the "
                        "share is applied per committee, taking faulty members from different machines")
    g.add_argument("--committee-size", type=int, default=0, metavar="C",
                   help="threads/mpi: split the validators into committees of about C validators "
                        "(number of committees = validators // C, so it grows with the number of machines). "
                        "Overrides --committees")
    g.add_argument("--committees", type=int, default=1,
                   help="threads/mpi: split the validators into this many random committees; each batch goes "
                        "to one committee, so committees work in parallel and throughput grows with machines "
                        "(default 1: every validator checks every batch)")
    g.add_argument("--batches-per-committee", type=int, default=0, metavar="R",
                   help="threads/mpi: choose the batch size so that every committee gets exactly R batches "
                        "(batch size = records / (committees x R)); overrides --batch-size")
    g.add_argument("--compute-thread", action="store_true",
                   help="threads/mpi: validators verify and grade in a background thread and keep answering "
                        "messages meanwhile (shorter seed and agreement rounds when batches overlap). Same results")
    g.add_argument("--warmup", action="store_true",
                   help="threads/mpi: first send one warm-up batch to every committee and leave it out of all "
                        "results (the first batch on a machine also loads the model and starts the GPU)")
    g.add_argument("--contributors", type=int, default=2)
    g.add_argument("--validators", type=int, default=4, help="n")
    g.add_argument("--f", type=int, default=None, help="faults tolerated (default: (n-1)//2 with --quorum majority, (n-1)//3 with --quorum bft)")
    g.add_argument("--crash", type=int, default=0, help="number of crashed validators")
    g.add_argument("--wrong", type=int, default=0, help="number of validators that sign a wrong decision")
    g.add_argument("--quorum", choices=["majority", "bft"], default="majority",
                   help="VeriVec certificate quorum. majority: n//2+1 of n, tolerates f < n/2, safe only while "
                        "honest validators always agree (determinism invariant). bft: (n+f)//2+1 with n >= 3f+1, "
                        "so any two quorums share an honest validator: no conflicting certificates even if "
                        "honest validators disagree (e.g. an embedding placed at the edge of eta)")
    g.add_argument("--admit", choices=["partial", "matched"], default="partial",
                   help="which classes enter the verified store: partial (Partial and Matched, the default) or "
                        "matched (Matched only: stricter, keeps more noise out, admits fewer partial pairs)")
    g.add_argument("--min-reject-mismatched", type=float, default=0.0, metavar="R",
                   help="calibration constraint: choose thresholds with the best macro-F1 among those that "
                        "reject at least this share of the mismatched calibration anchors (e.g. 0.9)")
    g.add_argument("--ban-on-fail", action=argparse.BooleanOptionalAction, default=True,
                   help="suspend a contributor for the rest of the epoch after its first FAIL certificate "
                        "(default, as in the paper; the certificate is the evidence). --no-ban-on-fail turns it off")
    g.add_argument("--max-batch", type=int, default=0,
                   help="largest batch (records) the epoch accepts; larger commitments fail (0: no limit)")
    g.add_argument("--sign-log", default=None, metavar="DIR",
                   help="threads/mpi: validators record every signed batch identifier in this folder (fsync "
                        "before signing) and never sign the same identifier again, even after a restart")
    g.add_argument("--crash-frac", type=float, default=0.0,
                   help="threads/mpi: this share of every machine's validators crashes (e.g. 0.33); rounded "
                        "down and capped at what a committee tolerates (fewer than half)")
    g.add_argument("--wrong-frac", type=float, default=0.0,
                   help="threads/mpi: this share of every machine's validators signs a wrong decision")
    g.add_argument("--K", type=int, default=10,
                   help="neighbors for the ablation rules that use neighbor overlap (not used by verivec)")
    g.add_argument("--grade-rule", choices=["verivec", "verivec-overlap", "weighted-overlap", "ndcg", "csls", "combined", "combined-no-overlap", "combined-no-rank", "no-overlap", "no-rank", "clipscore", "clipscore-fixed"],
                   default="verivec",
                   help="graded admission rule. verivec (default): similarity and partner rank against the "
                        "gallery, as in the paper. Baselines: clipscore (similarity only, two thresholds tuned on "
                        "the same anchors) and clipscore-fixed (keep a pair if its CLIP cosine >= 0.28, as for "
                        "LAION-5B; no Partial class). The other rules are ablations used only by the ablation "
                        "subcommand")
    g.add_argument("--eta", type=float, default=0.01, help="embedding tolerance: accept if cos >= 1 - eta")
    g.add_argument("--p-detect", type=float, default=0.01, help="wrong-embedding fraction to detect")
    g.add_argument("--delta", type=float, default=0.01, help="allowed miss probability")
    g.add_argument("--mode", choices=["full", "fast"], default="full",
                   help="full: every validator computes; fast: one computes, others reuse (for large n)")

    g = ap.add_argument_group("falsified embeddings")
    g.add_argument("--falsify-batches", type=float, default=0.0,
                   help="fraction of batches with wrong embeddings (default 0: no faults; use e.g. 0.2 to test detection)")
    g.add_argument("--falsify-rate", type=float, default=0.01, help="fraction of records falsified in such a batch")
    g.add_argument("--falsify-count", type=int, default=0,
                   help="falsify exactly this many records per falsified batch (overrides --falsify-rate); "
                        "small numbers model targeted poisoning")
    g.add_argument("--falsify-mode", choices=["swap", "random", "blend", "edge"], default="swap",
                   help="edge: place each falsified text embedding at cosine 1-eta+edge_offset from the true one, "
                        "right at the tolerance, to try to split honest validators (determinism attack)")
    g.add_argument("--falsify-alpha", type=float, default=0.3)
    g.add_argument("--edge-offset", type=float, default=0.0,
                   help="edge mode: cosine of the falsified embedding is 1 - eta + this offset")

    g = ap.add_argument_group("network model")
    g.add_argument("--latency", type=float, default=0.0005, help="one-way latency in seconds")
    g.add_argument("--bandwidth", type=float, default=1.25e9, help="bytes per second")
    g.add_argument("--fanout", type=int, default=4)
    g.add_argument("--degree", type=int, default=4)
    g.add_argument("--t-tree", type=float, default=0.01)
    g.add_argument("--t-gossip", type=float, default=0.5)
    g.add_argument("--t-commit", type=float, default=2.0)
    g.add_argument("--no-baseline", action="store_true", help="skip the leader-based baseline")

    g = ap.add_argument_group("extras")
    g.add_argument("--compare-float", action="store_true", help="also grade with float32 cosine (E4)")
    g.add_argument("--demo-update", action="store_true", help="submit a second version that retracts records")
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--out", default="results")
    g.add_argument("--export-dir", default="exports", help="export: folder for the .fbin files")

    g = ap.add_argument_group("where it runs")
    g.add_argument("--backend", choices=["sim", "threads", "mpi"], default="sim",
                   help="sim: one process, simulated network (laptop). threads: real message passing "
                        "between threads in one process (test the distributed code on a laptop). "
                        "mpi: real processes on one or many machines (AWS, HPC), started with mpirun/srun")
    g.add_argument("--ranks", type=int, default=7, help="threads backend: total number of ranks to start")
    g.add_argument("--fake-nodes", type=int, default=1, help="threads backend: pretend the ranks sit on this many machines")
    g.add_argument("--protocol", choices=["leaderless", "hotstuff", "pbft", "broadcast", "leader"],
                   default="leaderless",
                   help="threads/mpi backends: VeriVec agreement (tree + overlay), the HotStuff or PBFT baseline, "
                        "or broadcast: a consensus-free baseline in which every validator sends its signature "
                        "to every other and commits at the same quorum (O(n^2) messages, no tree). "
                        "The sim backend always runs all four")
    g.add_argument("--inflight", type=int, default=None,
                   help="threads/mpi backends: batches in progress at the same time (1 = measure latency, more = "
                        "throughput). Default: 1, or 2 per committee with --committees, so every committee "
                        "always has a batch to check")
    g.add_argument("--extra-delay", type=float, default=0.0,
                   help="threads/mpi backends: add this many seconds to every validator message (imitate a wide-area network)")
    a = ap.parse_args()
    set_io_threads(a.io_threads)
    SETTINGS["mode"] = a.quorum
    SETTINGS["feature"] = feature_for(getattr(a, "grade_rule", "verivec"))
    SETTINGS["admit"] = a.admit
    a._inflight_auto = a.inflight is None
    if a.inflight is None:
        a.inflight = 2 * a.committees if a.committees > 1 else 1
    if a.protocol == "leader":
        a.protocol = "hotstuff"
    if a.protocol == "broadcast" and a.sig == "bls":
        raise SystemExit("--protocol broadcast uses Ed25519 votes; drop --sig bls")
    return a


# Building blocks
def build_data_and_encoders(a):
    if a.dataset == "synthetic":

        world = SyntheticWorld(seed=a.seed)
        split = make_synthetic(world, a.records or 5000, a.gallery, a.anchors, a.noise, a.partial_share,
                               image_bytes=a.image_bytes, seed=a.seed)
        contrib_enc = SyntheticEncoder(world, deviation=0.0, seed=a.seed)
        val_encs = [SyntheticEncoder(world, deviation=a.encoder_deviation, seed=1000 + j)
                    for j in range(a.validators)]
        return split, contrib_enc, val_encs

    if not (a.coco_images and a.coco_captions):
        raise SystemExit("--coco-images and --coco-captions are required for --dataset coco")
    split = make_coco(a.coco_images, a.coco_captions, a.coco_instances, a.cxc_sits, a.karpathy_json,
                      a.max_images, a.gallery, a.anchors, a.noise, a.partial_share,
                      a.partial_source, tuple(a.partial_range), seed=a.seed,
                      captions_per_image=a.captions_per_image, max_records=a.records,
                              donors_records_only=getattr(a, "donors_records_only", False))
    clip = ClipEncoder(a.clip_model, a.clip_pretrained, a.device, a.precision, a.clip_batch)
    contrib_enc = with_disk_cache(a, clip, clip.device, a.precision)
    vdev = a.validator_device or clip.device
    vprec = a.validator_precision or a.precision
    if vdev == clip.device and vprec == a.precision:
        val_model = clip if a.no_cache_validators else contrib_enc
    else:
        vclip = ClipEncoder(a.clip_model, a.clip_pretrained, vdev, vprec, a.clip_batch)
        val_model = vclip if a.no_cache_validators else with_disk_cache(a, vclip, vdev, vprec)
    if a.no_share_reencode:
        val_encs = [val_model] * a.validators
    else:
        shared = CachedEncoder(val_model)
        val_encs = [shared] * a.validators
    return split, contrib_enc, val_encs


def encode_pairs(enc, pairs, timer, key):
    with timer(f"setup/{key}_load_raw"):
        imgs = pmap(load_raw_image, [p.image for p in pairs])
    xI = enc.encode_images(imgs, timer, f"setup/{key}_encode_image")
    xT = enc.encode_texts([p.text for p in pairs], timer, f"setup/{key}_encode_text")
    return imgs, xI, xT


def setup_epoch(a, split, enc, n, f, timer):
    with timer("setup/hash_encoder_weights"):
        hE = enc.weights_hash()
    g_imgs, gxI, gxT = encode_pairs(enc, split.gallery, timer, "gallery")
    a_imgs, axI, axT = encode_pairs(enc, split.anchors, timer, "anchors")
    with timer("setup/quantize"):
        gI, gT, aI, aT = quantize(gxI), quantize(gxT), quantize(axI), quantize(axT)
    with timer("setup/commit_gallery_and_anchors"):
        g_leaves = [H(b"gallery", k, H(im), H(p.text), gI[k], gT[k]) for k, (im, p) in enumerate(zip(g_imgs, split.gallery))]
        a_leaves = [H(b"anchor", k, H(im), H(p.text), aI[k], aT[k], p.label) for k, (im, p) in enumerate(zip(a_imgs, split.anchors))]
        g_root, a_root = merkle_root(g_leaves), merkle_root(a_leaves)
    y = np.array([p.label for p in split.anchors])
    with timer("setup/anchor_features"):
        s, r, b = features(aI.astype(np.float32), aT.astype(np.float32), gI.astype(np.float32),
                           gT.astype(np.float32), a.K, NullTimer(), "x")
    with timer("setup/calibrate_thresholds"):
        th, f1 = calibrate(s, r, b, y, a.K, len(split.gallery), getattr(a, "grade_rule", "verivec"),
                           min_reject=getattr(a, "min_reject_mismatched", 0.0))
    exact = bool(np.array_equal(s, np.einsum("ij,ij->i", aI.astype(np.int64), aT.astype(np.int64))))
    k = sample_size(a.p_detect, a.delta)
    _, q_vv, f_bft = quorum_sizes(a, n)
    epoch = Epoch(e=1, hE=hE, K=a.K, eta=a.eta, k_sample=k, n=n, f=f,
                  gallery_ids=np.arange(len(split.gallery)), gI=gI, gT=gT,
                  gallery_root=g_root, anchor_root=a_root, thresholds=th, quorum=q_vv, f_bft=f_bft,
                  m_max=int(getattr(a, "max_batch", 0) or 0), admit=getattr(a, "admit", "partial"),
                  quorum_mode=SETTINGS["mode"])
    G = getattr(a, "committees", 1) or 1
    if getattr(a, "_host_groups", None):
        epoch.committees = [list(g) for g in a._host_groups]
    else:
        epoch.committees = make_committees(n, G, H(b"epoch", a.seed, epoch.e, hE))
    with timer("setup/deal_seed_shares"):
        if G <= 1:
            seed_shares, epoch.seed_pub = ts_deal(n, q_vv, H(b"dealer", a.seed, epoch.e))
        else:
            seed_shares, epoch.seed_pub = [None] * n, [None] * n
            for ci, M in enumerate(epoch.committees):
                sh, pub = ts_deal(len(M), committee_quorums(len(M))[0], H(b"dealer", a.seed, epoch.e, ci))
                for loc, j in enumerate(M):
                    seed_shares[j], epoch.seed_pub[j] = sh[loc], pub[loc]
    info = {"grade_rule": getattr(a, "grade_rule", "verivec"), "thresholds": th, "anchor_macro_f1": f1, "integer_scoring_exact": exact, "k_sample": k,
            "anchor_floats": (axI, axT), "gallery_floats": (gxI, gxT), "anchor_labels": y,
            "seed_shares": seed_shares}
    return epoch, info


def float_grade(info, xI, xT, K):
    gxI, gxT = info["gallery_floats"]
    axI, axT = info["anchor_floats"]
    s, r, b = features(axI, axT, gxI, gxT, K, NullTimer(), "x", exact=False)
    th, _ = calibrate(s, r, b, info["anchor_labels"], K, len(gxI), info.get("grade_rule", "verivec"))
    s, r, b = features(xI, xT, gxI, gxT, K, NullTimer(), "x", exact=False)
    return classify(s, r, b, th)[0]


# Main
def main():
    a = parse()
    if a.backend == "threads":
        return run_threads(a)
    if a.backend == "mpi":
        return run_mpi(a)
    return run_simulation(a)


def print_overheads(a, t_vv, t_plain, t_enc):
    out = {"latency_mean_ms": 1e3 * t_vv, "plain_insert_ms": 1e3 * t_plain, "encode_reference_ms": 1e3 * t_enc}
    if not t_plain or t_plain != t_plain:
        return out
    if a.count_contributor_encoding:
        out["overhead_pct"] = 100 * (t_vv / t_plain - 1)
        print(f"   overhead over unverified store (both include encoding) {out['overhead_pct']:8.1f} %")
        return out
    out["overhead_plain_pct"] = 100 * (t_vv / t_plain - 1)
    out["overhead_pipeline_pct"] = 100 * ((t_vv + t_enc) / (t_plain + t_enc) - 1)
    print(f"   reference: encoding the batch (before submission, not counted) {t_enc * 1e3:8.1f} ms")
    print(f"   overhead over a plain insert of the vectors     {out['overhead_plain_pct']:10.1f} %")
    print(f"   overhead over the full pipeline (encode + insert) {out['overhead_pipeline_pct']:8.1f} %")
    return out


def admission_rates(M):
    def rate(num, den):
        return float(num / den) if den else float("nan")
    if SETTINGS.get("admit", "partial") == "matched":
        adm = [MATCHED]
    else:
        adm = [PARTIAL, MATCHED]
    admitted = {t: int(sum(M[t, c] for c in adm)) for t in (REJECTED, PARTIAL, MATCHED)}
    total_admitted = sum(admitted.values())
    return {"admit_policy": "matched only" if adm == [MATCHED] else "partial and matched",
            "mismatched_kept_out": rate(M[REJECTED].sum() - admitted[REJECTED], M[REJECTED].sum()),
            "mismatched_admitted": rate(admitted[REJECTED], M[REJECTED].sum()),
            "matched_admitted": rate(admitted[MATCHED], M[MATCHED].sum()),
            "partial_admitted": rate(admitted[PARTIAL], M[PARTIAL].sum()),
            "store_noise_share": rate(admitted[REJECTED], total_admitted),
            "store_mismatched_admitted_as_matched": rate(M[REJECTED, MATCHED], M[REJECTED].sum())}


def print_admission_rates(r):
    print(f"   admission policy: {r['admit_policy']} enter the verified store")
    print(f"   mismatched pairs kept out of the store: {r['mismatched_kept_out']:.3f} "
          f"(admitted: {r['mismatched_admitted']:.3f}; labeled Matched: {r['store_mismatched_admitted_as_matched']:.3f})")
    print(f"   matched pairs admitted: {r['matched_admitted']:.3f}")
    print(f"   partial pairs admitted: {r['partial_admitted']:.3f}")
    print(f"   share of the verified store that is mismatched: {r['store_noise_share']:.3f}")


def quorum_sizes(a, n):
    f = a.f if a.f is not None else vv_tolerance(n)
    if SETTINGS["mode"] == "bft":
        if n < 3 * f + 1:
            raise SystemExit("--quorum bft needs n >= 3f+1")
    elif n < 2 * f + 1:
        raise SystemExit("VeriVec needs n >= 2f+1")
    return f, vv_quorum(n, f), (n - 1) // 3


def run_simulation(a):
    if a.sig == "bls":
        raise SystemExit("--sig bls works with --backend threads or mpi (real messages), not with sim")
    if a.committees > 1:
        raise SystemExit("--committees works with --backend threads or mpi (real messages), not with sim")
    rng = np.random.default_rng(a.seed)
    n = a.validators
    f, q_vv, f_bft = quorum_sizes(a, n)
    print(f"VeriVec needs {q_vv} of {n} signatures (--quorum {SETTINGS['mode']}; tolerates f={f}); "
          f"HotStuff and PBFT need {2 * f_bft + 1} (f={f_bft})")
    if a.crash + a.wrong > f:
        print(f"WARNING: {a.crash + a.wrong} faulty validators exceeds f={f}; safety and progress are not guaranteed")
    behavior = ["honest"] * n
    for j in range(a.crash):
        behavior[n - 1 - j] = "crash"
    for j in range(a.wrong):
        behavior[n - 1 - a.crash - j] = "wrong"

    T = Timer()
    t_start = time.perf_counter()
    print("Preparing data and encoders ...")
    split, contrib_enc, val_encs = build_data_and_encoders(a)
    print(split.describe())

    print("Epoch setup: encoding gallery and anchors, calibrating thresholds ...")
    epoch, info = setup_epoch(a, split, contrib_enc, n, f, T)
    save_embedding_caches(report=False)
    print(f"  graded admission runs on: {configure_grading(a, validator_device(a))}")
    validators = [Validator(j, val_encs[j], epoch.e, behavior[j]) for j in range(n)]
    epoch.validator_pks = [v.pk for v in validators]
    epoch.phi = config_digest(epoch)
    t_sign, t_verify = benchmark_signatures()
    t_vseed = benchmark_seed_verify()
    for j in range(n):
        validators[j].seed_key = info["seed_shares"][j]
    overlay = make_overlay(n, a.degree, a.seed)
    net = Net(a.latency, a.bandwidth, a.fanout, a.degree, a.t_tree, a.t_gossip, a.t_commit)
    print(f"  thresholds: {info['thresholds']}  (anchor macro-F1 {info['anchor_macro_f1']:.3f})")
    print(f"  sample size k = {epoch.k_sample} (detect p={a.p_detect} with miss prob <= {a.delta})")
    print(f"  integer scoring exact: {info['integer_scoring_exact']}")
    print(f"  Ed25519: sign {t_sign * 1e6:.1f} us, verify {t_verify * 1e6:.1f} us")

    storage = SharedStorage(ban_on_fail=a.ban_on_fail)
    contributors = [Contributor(f"c{i}", contrib_enc) for i in range(a.contributors)]
    recs = split.records
    batches = [recs[i:i + a.batch_size] for i in range(0, len(recs), a.batch_size)]
    n_fals = int(round(a.falsify_batches * len(batches)))
    fals_batches = set(rng.choice(len(batches), n_fals, replace=False).tolist()) if n_fals else set()

    batch_rows, y_true, y_pred, y_float, y_int_for_float = [], [], [], [], []
    honest_cos = []
    nondeterministic = 0
    unsafe = 0
    conflict_risk = 0
    banned_skipped = 0
    q = epoch.quorum
    alive = [j for j in range(n) if behavior[j] != "crash"]
    honest = [j for j in range(n) if behavior[j] == "honest"]
    certs = {}

    def run_batch(bi, pairs, c, bname, version=1, prev=b"", falsify_idx=(), retract=()):
        nonlocal nondeterministic, unsafe, conflict_risk
        Tc = Timer()
        t0 = time.perf_counter()
        enc_stage = "commit" if a.count_contributor_encoding else "prep"
        C, xI, xT, raw = c.submit(storage, pairs, bname, version, epoch.e, epoch.hE, Tc, prev,
                                  falsify_idx, a.falsify_mode, a.falsify_alpha, rng, enc_stage, phi=epoch.phi,
                                  eta=epoch.eta, edge_offset=a.edge_offset)
        t_encode = sum(v for k, v in Tc.sec.items() if "/encode_" in k)
        t_contrib = time.perf_counter() - t0 - c.encode_wall
        if a.count_contributor_encoding:
            t_contrib += t_encode
        T.merge(Tc)
        if a.count_contributor_encoding:
            for k, v in Tc.sec.items():
                if k.startswith(("commit/encode", "commit/load_raw")):
                    T.add("baseline/" + k.split("/", 1)[1], v, Tc.calls[k])
        storage.unverified.clear()
        t0 = time.perf_counter()
        with T("baseline/write_store"):
            for i, p in enumerate(pairs):
                storage.unverified[(bname, version, p.rid)] = (xI[i], xT[i])
        t_unverified = time.perf_counter() - t0
        if a.count_contributor_encoding:
            t_unverified += t_encode + Tc.sec.get("commit/load_raw", 0.0)
        key = C.key
        if key not in storage.staging:
            print(f"  batch {bname} v{version}: refused by storage (contributor {c.name} is suspended)")
            return C, None
        hC = C.digest()

        shares = {}
        for j in alive:
            shares[j] = validators[j].seed_share(epoch, hC, T)
        signers = sorted(alive)[:q]
        Hm = seed_point(epoch.e, hC)
        for idx, j in enumerate(alive):
            if a.mode == "fast" and idx > 0:
                T.add("seed/verify_shares", t_seed_ver)
                T.add("seed/combine", t_seed_comb)
                continue
            t0 = time.perf_counter()
            with T("seed/verify_shares"):
                assert all(ts_verify(shares[s], Hm, epoch.seed_pub[s]) for s in signers)
            t_seed_ver = time.perf_counter() - t0
            t0 = time.perf_counter()
            with T("seed/combine"):
                seed = seed_from_shares([(s, shares[s]) for s in signers])
            t_seed_comb = time.perf_counter() - t0
        smsg = H(b"seedmsg", hC)
        seed_hd = ["seed" if behavior[j] != "crash" else None for j in range(n)]
        sim_seed = leaderless(n, f, [0.0] * n, seed_hd, ["crash" if b == "crash" else "honest" for b in behavior],
                              smsg, overlay, net, t_vseed, lambda s, h: h == "seed", q=epoch.quorum)
        seed_time = {j: (sim_seed["commit_time"].get(j) or 0.0) for j in range(n)}
        T.add("net/seed_round", sim_seed["all_committed"] or 0.0, kind="simulated")

        out, compute, ready = {}, {}, [0.0] * n
        ref = None
        for j in alive:
            v = validators[j]
            Tj = Timer()
            t0 = time.perf_counter()
            if a.mode == "fast" and ref is not None and behavior[j] == "honest":
                D, _, _, stats = out[ref]
                with Tj("agree/hash_decision"):
                    hD = D.digest()
                with Tj("agree/sign_decision"):
                    sig = v.key.sign(vote_message(epoch.e, hC, hD))
                v.signed.add(C.key)
                for k2, s2 in ref_timer.sec.items():
                    if not k2.startswith("agree/"):
                        Tj.add(k2, s2, ref_timer.calls[k2])
                out[j] = (D, hD, sig, stats)
                compute[j] = compute[ref]
            else:
                out[j] = v.process(storage, key, epoch, seed, Tj)
                compute[j] = time.perf_counter() - t0
                if ref is None and behavior[j] == "honest":
                    ref, ref_timer = j, Tj
            T.merge(Tj)
            ready[j] = seed_time[j] + compute[j]
        hds = {out[j][1] for j in honest}
        if len(hds) != 1:
            nondeterministic += 1
        risk = conflict_possible([out[j][1] for j in honest], n - len(honest), q)
        conflict_risk += int(risk)
        vote_hd = [out[j][1] if j in out else None for j in range(n)]
        sigs = {j: out[j][2] for j in out}
        memo = {}

        def is_valid(s, h):
            if (s, h) not in memo:
                memo[(s, h)] = s in sigs and verify(validators[s].pk, sigs[s], vote_message(epoch.e, hC, h))
            return memo[(s, h)]

        res = leaderless(n, f, ready, vote_hd, behavior, hC, overlay, net, t_verify, is_valid, q=epoch.quorum)
        if len(res["decided"]) > 1:
            unsafe += 1
        T.add("agree/verify_signatures", res["verifies_total"] * t_verify, res["verifies_total"], kind="modeled")
        q_ready = sorted(ready[j] for j in honest)[min(q, len(honest)) - 1]
        agree_net = (res["all_committed"] - q_ready) if res["all_committed"] is not None else float("nan")
        if res["all_committed"] is not None:
            T.add("net/agreement_round", max(agree_net, 0.0), kind="simulated")
        hs = pb = bc = None
        if not a.no_baseline:
            D0 = out[honest[0]][0]
            hs = hotstuff(n, epoch.f_bft, ready, vote_hd, behavior, hC, net, t_verify, t_sign, len(D0.encode()), is_valid)
            pb = pbft(n, epoch.f_bft, ready, vote_hd, behavior, hC, net, t_verify, t_sign, len(D0.encode()), is_valid)
            bc = broadcast_agreement(n, q, ready, vote_hd, behavior, net, t_verify, is_valid)

        pub = {"published": 0}
        t_pub = 0.0
        D = None
        if res["certificate"] is not None:
            hD, signers_c = res["certificate"]
            D = next(out[j][0] for j in honest if out[j][1] == hD)
            cert = {"hC": hC, "hD": hD, "sigs": [(s, sigs[s]) for s in signers_c]}
            certs[(C.c, C.b, C.v)] = cert
            t0 = time.perf_counter()
            pub = publish(storage, key, D, cert, epoch, T, retract)
            t_pub = time.perf_counter() - t0

        bad = len(falsify_idx)
        sb = storage.staging[key]
        fi = np.asarray(falsify_idx, dtype=int)
        if bad:
            cosf = np.minimum(np.einsum("ij,ij->i", dequantize(sb.qT[fi]), xT[fi]),
                              np.einsum("ij,ij->i", dequantize(sb.qI[fi]), xI[fi]))
            bad_out = int((cosf < 1 - epoch.eta).sum())
        else:
            bad_out = 0
        D_ref = out[honest[0]][0]
        stats = out[honest[0]][3]
        if "cos" in stats:
            fset = set(int(i) for i in falsify_idx)
            honest_cos.extend(float(c_) for i, c_ in zip(stats["idx"], stats["cos"]) if int(i) not in fset)
        if D is not None and D.outcome == PASS:
            fset = set(int(i) for i in falsify_idx)
            keep = [i for i in range(len(pairs)) if i not in fset]
            y_true.extend(pairs[i].label for i in keep)
            y_pred.extend(int(D.labels[i]) for i in keep)
            if a.compare_float:
                yf = float_grade(info, xI[keep], xT[keep], a.K)
                y_float.extend(int(x) for x in yf)
                y_int_for_float.extend(int(D.labels[i]) for i in keep)
        max_compute = max(compute[j] for j in honest)
        lat_vv = t_contrib + (res["all_committed"] if res["all_committed"] is not None else float("nan")) + t_pub
        lat_hs = t_contrib + (hs["all_committed"] if hs and hs["all_committed"] is not None else float("nan")) + t_pub
        lat_pb = t_contrib + (pb["all_committed"] if pb and pb["all_committed"] is not None else float("nan")) + t_pub
        lat_bc = t_contrib + (bc["all_committed"] if bc and bc["all_committed"] is not None else float("nan")) + t_pub
        mean_compute = float(np.mean([compute[j] for j in honest]))
        cpu_node = np.mean([compute[j] for j in honest]) + (res["verifies_max_node"] + 1) * t_verify
        row = {
            "batch": bname, "version": version, "contributor": c.name, "records": len(pairs),
            "falsified_records": bad,
            "outcome": "PASS" if D_ref.outcome == PASS else "FAIL",
            "falsified_outside_tolerance": bad_out,
            "detect_prob_theory": detection_probability(len(pairs), bad_out, epoch.k_sample) if bad else None,
            "committed": res["all_committed"] is not None, "provisional_validators": res["provisional"],
            "published_records": pub["published"],
            "contributor_s": t_contrib, "seed_round_s": sim_seed["all_committed"],
            "validator_compute_mean_s": float(np.mean([compute[j] for j in honest])),
            "validator_compute_max_s": max_compute,
            "agreement_after_quorum_ready_s": agree_net, "publication_s": t_pub,
            "honest_decisions_distinct": len(hds), "conflict_possible": risk,
            "latency_verivec_s": lat_vv, "latency_hotstuff_s": lat_hs, "latency_pbft_s": lat_pb,
            "latency_broadcast_s": lat_bc,
            "latency_unverified_s": t_unverified,
            "encode_reference_s": t_encode,
            "messages_verivec": res["messages"], "bytes_verivec": res["bytes"],
            "messages_hotstuff": hs["messages"] if hs else None, "bytes_hotstuff": hs["bytes"] if hs else None,
            "messages_pbft": pb["messages"] if pb else None, "bytes_pbft": pb["bytes"] if pb else None,
            "messages_broadcast": bc["messages"] if bc else None, "bytes_broadcast": bc["bytes"] if bc else None,
            "node_cpu_verivec_s": cpu_node,
            "node_cpu_hotstuff_leader_s": (mean_compute + hs["verifies_max_node"] * t_verify
                                           + 3 * t_sign) if hs else None,
            "node_cpu_pbft_s": (mean_compute + pb["verifies_max_node"] * t_verify + 2 * t_sign) if pb else None,
            "node_cpu_broadcast_s": (mean_compute + bc["verifies_max_node"] * t_verify + t_sign) if bc else None,
            "min_cos_sample": stats.get("min_cos"),
            "tree_depth": res["tree_depth"],
        }
        batch_rows.append(row)
        flag = "FAIL (wrong embedding found)" if row["outcome"] == "FAIL" else "PASS"
        print(f"  batch {bname} v{version}: {len(pairs)} records, falsified={bad}, {flag}, "
              f"committed={row['committed']}, published={pub['published']}, "
              f"latency {lat_vv * 1e3:.0f} ms")
        storage.release(key)
        return C, cert if res["certificate"] is not None else None

    print(f"\nRunning {len(batches)} batches with n={n} validators (f={f}, crash={a.crash}, wrong={a.wrong}) ...")
    first = None
    for bi, pairs in enumerate(batches):
        c = contributors[bi % len(contributors)]
        if c.name in storage.banned:
            banned_skipped += 1
            continue
        fidx = ()
        if bi in fals_batches:
            nb = min(len(pairs), a.falsify_count) if a.falsify_count else max(1, int(round(a.falsify_rate * len(pairs))))
            fidx = np.sort(rng.choice(len(pairs), nb, replace=False))
        Cb, cert = run_batch(bi, pairs, c, f"b{bi}", falsify_idx=fidx)
        if first is None and cert is not None and bi not in fals_batches:
            first = (bi, pairs, c, Cb, cert)

    history_ok = None
    if a.demo_update and first is not None:

        bi, pairs, c, Cb, cert = first
        drop = [p.rid for p in pairs[:10]]
        if c.name in storage.banned:
            print(f"\nVersion update skipped: contributor {c.name} is suspended after a FAIL certificate")
            first = None
    if a.demo_update and first is not None:
        bi, pairs, c, Cb, cert = first
        drop = [p.rid for p in pairs[:10]]
        print(f"\nVersion update: contributor {c.name} retracts {len(drop)} records from batch b{bi}")
        run_batch(bi, pairs[10:], c, f"b{bi}", version=2, prev=certificate_digest(cert), retract=drop)
        with T("publish/check_history"):
            history_ok = check_history(storage, c.name, f"b{bi}", epoch)
        print(f"  version history verifies: {history_ok}")

    save_embedding_caches()
    n_batches = len(batch_rows)
    n_records = sum(r["records"] for r in batch_rows)
    rows = timing_rows(T, n_batches, n_records, len(alive))
    print("\n================ TIME BREAKDOWN ================")
    print("(validator rows are averages per validator; [sim] = simulated network latency)")
    print_timing(rows)

    def mean(key, rows_=batch_rows):
        vals = [r[key] for r in rows_ if r[key] is not None and not (isinstance(r[key], float) and np.isnan(r[key]))]
        return float(np.mean(vals)) if vals else float("nan")

    print("\n================ END-TO-END LATENCY PER BATCH (mean) ================")
    first = "contributor encode + commit" if a.count_contributor_encoding else "contributor commit"
    parts = [(first, "contributor_s"), ("seed round [sim]", "seed_round_s"),
             ("validator compute (mean)", "validator_compute_mean_s"),
             ("validator compute (slowest)", "validator_compute_max_s"),
             ("agreement after quorum ready [sim]", "agreement_after_quorum_ready_s"),
             ("publication", "publication_s"), ("TOTAL VeriVec", "latency_verivec_s"),
             ("TOTAL HotStuff baseline", "latency_hotstuff_s"),
             ("TOTAL PBFT baseline", "latency_pbft_s"),
             ("TOTAL broadcast baseline (no tree)", "latency_broadcast_s"),
             ("TOTAL unverified store" + ("" if a.count_contributor_encoding else " (plain insert)"), "latency_unverified_s")]
    for name, k in parts:
        print(f"   {name:36s} {mean(k) * 1e3:10.1f} ms")
    def n_ok(k):
        return sum(1 for r in batch_rows if r[k] is not None and not np.isnan(r[k]))

    line = f"   batches committed: VeriVec {n_ok('latency_verivec_s')}/{n_batches}"
    if not a.no_baseline:
        line += (f", HotStuff {n_ok('latency_hotstuff_s')}/{n_batches}, PBFT {n_ok('latency_pbft_s')}/{n_batches}"
                 f", broadcast {n_ok('latency_broadcast_s')}/{n_batches}")
    print(line + "   (latencies above average only the committed batches)")
    ovh = print_overheads(a, mean("latency_verivec_s"), mean("latency_unverified_s"), mean("encode_reference_s"))
    m_avg = n_records / max(n_batches, 1)
    thr_vv = m_avg / mean("node_cpu_verivec_s")
    protocols = {"leaderless": {"latency_mean_ms": 1e3 * mean("latency_verivec_s"),
                                "throughput_bound_records_per_s": thr_vv,
                                "messages_per_batch": mean("messages_verivec"), "bytes_per_batch": mean("bytes_verivec"),
                                "committed_batches": n_ok("latency_verivec_s"), "batches": n_batches,
                                "simulated": True}}
    print(f"\n   throughput bound, VeriVec (busiest validator CPU): {thr_vv:,.0f} records/s")
    if not a.no_baseline:
        thr_hs = m_avg / mean("node_cpu_hotstuff_leader_s")
        thr_pb = m_avg / mean("node_cpu_pbft_s")
        thr_bc = m_avg / mean("node_cpu_broadcast_s")
        for name, k, thr in (("hotstuff", "hotstuff", thr_hs), ("pbft", "pbft", thr_pb),
                             ("broadcast", "broadcast", thr_bc)):
            protocols[name] = {"latency_mean_ms": 1e3 * mean(f"latency_{k}_s"),
                               "throughput_bound_records_per_s": thr,
                               "messages_per_batch": mean(f"messages_{k}"), "bytes_per_batch": mean(f"bytes_{k}"),
                               "committed_batches": n_ok(f"latency_{k}_s"), "batches": n_batches,
                               "simulated": True}
        print(f"   throughput bound, HotStuff (leader CPU):           {thr_hs:,.0f} records/s")
        print(f"   throughput bound, PBFT (busiest validator CPU):    {thr_pb:,.0f} records/s")
        print(f"   throughput bound, broadcast (busiest validator CPU): {thr_bc:,.0f} records/s")
        print(f"   messages per batch: VeriVec {mean('messages_verivec'):.0f}, HotStuff {mean('messages_hotstuff'):.0f}, "
              f"PBFT {mean('messages_pbft'):.0f}, broadcast {mean('messages_broadcast'):.0f}")
        print(f"   bytes per batch:    VeriVec {mean('bytes_verivec'):.0f}, HotStuff {mean('bytes_hotstuff'):.0f}, "
              f"PBFT {mean('bytes_pbft'):.0f}, broadcast {mean('bytes_broadcast'):.0f}")
    else:
        print(f"   messages per batch: VeriVec {mean('messages_verivec'):.0f}")

    print("\n================ OUTCOME ================")
    results = {"args": vars(a), "thresholds": info["thresholds"], "anchor_macro_f1": info["anchor_macro_f1"],
               "integer_scoring_exact": info["integer_scoring_exact"], "k_sample": epoch.k_sample,
               "t_sign_us": t_sign * 1e6, "t_verify_us": t_verify * 1e6}
    if y_true:
        M = confusion(y_true, y_pred)
        per, acc, macro = class_metrics(M)
        print_confusion(M, "Graded admission on records of passing batches")
        print(f"   accuracy {acc:.3f}   macro-F1 {macro:.3f}")
        for cname, v in per.items():
            print(f"   {cname:9s} precision {v['precision']:.3f}  recall {v['recall']:.3f}  (n={v['support']})")
        rates = admission_rates(M)
        print_admission_rates(rates)
        results.update({"confusion": M, "accuracy": acc, "macro_f1": macro, "per_class": per, **rates})
    if a.compare_float and y_float:
        Mf = confusion(y_true, y_float)
        _, accf, macrof = class_metrics(Mf)
        agree_rate = float(np.mean(np.array(y_float) == np.array(y_int_for_float)))
        print(f"\n   float32 grading: accuracy {accf:.3f}, macro-F1 {macrof:.3f}; "
              f"same class as int8 for {100 * agree_rate:.1f}% of records")
        results.update({"float_accuracy": accf, "float_macro_f1": macrof, "int8_float_agreement": agree_rate})

    fb = [r for r in batch_rows if r["falsified_records"] > 0]
    hb = [r for r in batch_rows if r["falsified_records"] == 0]
    if fb:
        det = np.mean([r["outcome"] == "FAIL" for r in fb])
        theo = np.mean([r["detect_prob_theory"] for r in fb])
        print(f"\n   batches with falsified embeddings: {len(fb)}, detected {det:.3f} (theory {theo:.3f})")
        n_in = sum(r["falsified_records"] - r["falsified_outside_tolerance"] for r in fb)
        if n_in:
            print(f"   note: {n_in} falsified embeddings were within the tolerance eta; these cannot be "
                  f"detected by design, and their effect on scores is bounded")
        results.update({"falsified_batches": len(fb), "detection_rate": det, "detection_theory": theo})
    if hb:
        fa = np.mean([r["outcome"] == "FAIL" for r in hb])
        print(f"   honest batches wrongly failed: {fa:.3f}")
        results["false_alarm_rate"] = fa
    if honest_cos:
        hc = np.array(honest_cos)
        print(f"   honest sampled cosine: min {hc.min():.5f}, 0.1th percentile {np.percentile(hc, 0.1):.5f} "
              f"(tolerance 1-eta = {1 - a.eta:.5f})")
        results.update({"honest_cos_min": hc.min(), "honest_cos_p001": np.percentile(hc, 0.1)})
    print(f"   honest validators always reached identical decisions: {nondeterministic == 0} "
          f"({nondeterministic} batch(es) with a split)")
    print(f"   conflicting certificates: {unsafe}")
    print(f"   batches where equivocating faulty validators COULD certify two decisions "
          f"(--quorum {SETTINGS['mode']}, {n - len(honest)} faulty): {conflict_risk}")
    if a.ban_on_fail:
        print(f"   banned contributors: {sorted(storage.banned)}; batches refused after a ban: {banned_skipped}")
    print(f"   batches committed: {sum(r['committed'] for r in batch_rows)}/{n_batches}, "
          f"records in verified zone: {sum(1 for v in storage.verified.values() if v['current'])}")
    if history_ok is not None:
        print(f"   version history verifies: {history_ok}")
    results.update({"nondeterministic_batches": nondeterministic, "conflicting_certificates": unsafe,
                    "conflict_possible_batches": conflict_risk, "quorum_mode": SETTINGS["mode"],
                    "banned_contributors": sorted(storage.banned), "batches_refused_after_ban": banned_skipped,
                    "history_ok": history_ok, "wall_time_s": time.perf_counter() - t_start,
                    "workload": {"records": n_records, "batches": n_batches, "batch_size": a.batch_size,
                                 "validators": n, "f": f, "contributors": a.contributors, "crash": a.crash,
                                 "wrong": a.wrong, "noise": a.noise, "dataset": a.dataset, "backend": "sim"},
                    "overheads": ovh,
                    "latency_parts_ms": {k: 1e3 * mean(k) for k in (
                        "contributor_s", "seed_round_s", "validator_compute_mean_s", "validator_compute_max_s",
                        "agreement_after_quorum_ready_s", "publication_s", "latency_verivec_s",
                        "latency_unverified_s")},
                    "protocols": protocols})

    stamp = time.strftime("%Y%m%d-%H%M%S")
    outdir = os.path.join(a.out, f"{a.dataset}_n{n}_noise{int(100 * a.noise)}_{stamp}")
    os.makedirs(outdir, exist_ok=True)
    save_csv(os.path.join(outdir, "timing.csv"), rows)
    save_csv(os.path.join(outdir, "batches.csv"), batch_rows)
    save_json(os.path.join(outdir, "summary.json"), results)
    print(f"\nSaved timing.csv, batches.csv and summary.json to {outdir}")


class _LazyClip:

    d = 512

    def __init__(self, a):
        self.a, self.enc = a, None

    def _get(self):
        if self.enc is None:
            print("[export] some embeddings are not in the cache: loading CLIP to encode them", flush=True)
            self.enc = ClipEncoder(self.a.clip_model, self.a.clip_pretrained, self.a.device,
                                   self.a.precision, self.a.clip_batch)
        return self.enc

    def encode_images(self, raws, timer=_NULL, key="encode_image"):
        return self._get().encode_images(raws, timer, key)

    def encode_texts(self, texts, timer=_NULL, key="encode_text"):
        return self._get().encode_texts(texts, timer, key)


def write_fbin(path, X):
    X = np.ascontiguousarray(X, dtype=np.float32)
    with open(path + ".tmp", "wb") as fh:
        np.array(X.shape, dtype=np.uint32).tofile(fh)
        X.tofile(fh)
    os.replace(path + ".tmp", path)


def export_main(argv):
    import sys

    sys.argv = ["verivec.py export"] + list(argv)
    a = parse()
    if a.dataset != "coco" or not a.emb_cache:
        raise SystemExit("export needs --dataset coco and --emb-cache DIR (the folder made by prepare)")
    out_dir = a.export_dir
    os.makedirs(out_dir, exist_ok=True)
    split, _ = local_split(a)
    recs = split.records
    n = len(recs)
    devtype = "cuda" if str(a.device or "cuda").startswith("cuda") else "cpu"
    tag = re.sub(r"[^A-Za-z0-9_.-]", "_", f"{a.clip_model}_{a.clip_pretrained}_{a.precision}_{devtype}")
    cache = DiskEmbeddingCache(_LazyClip(a), a.emb_cache, tag)
    print(f"[export] {n} records, seed {a.seed}, noise {a.noise}: reading images and looking up embeddings ...",
          flush=True)
    t0 = time.perf_counter()
    XI = np.zeros((n, cache.d), np.float32)
    XT = np.zeros((n, cache.d), np.float32)
    chunk = 5000
    for s0 in range(0, n, chunk):
        part = recs[s0:s0 + chunk]
        raws = pmap(load_raw_image, [p.image for p in part])
        hI = pmap(H, raws)
        texts = [p.text for p in part]
        XI[s0:s0 + len(part)] = cache.encode_images(raws, keys=hI)
        XT[s0:s0 + len(part)] = cache.encode_texts(texts, keys=[H(t) for t in texts])
        print(f"  {min(s0 + chunk, n)}/{n}", flush=True)
    if cache.misses:
        cache.save()
    write_fbin(os.path.join(out_dir, "image.fbin"), XI)
    write_fbin(os.path.join(out_dir, "text.fbin"), XT)
    both = np.empty((2 * n, cache.d), np.float32)
    both[0::2], both[1::2] = XI, XT
    write_fbin(os.path.join(out_dir, "both.fbin"), both)
    del both
    with open(os.path.join(out_dir, "records.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["row", "record_id", "true_class", "image_file", "caption"])
        for i, p in enumerate(recs):
            w.writerow([i, p.rid, CLASS_NAMES[p.label], os.path.basename(str(p.image)), p.text])
    info = {"records": n, "dim": int(cache.d), "seed": a.seed, "noise": a.noise, "gallery": a.gallery,
            "anchors": a.anchors, "captions_per_image": a.captions_per_image, "model": tag,
            "from_cache": cache.hits, "encoded_now": cache.misses,
            "files": {"image.fbin": [n, int(cache.d)], "text.fbin": [n, int(cache.d)],
                      "both.fbin": [2 * n, int(cache.d)]},
            "both_order": "row 2i = image of record i, row 2i+1 = caption of record i",
            "note": "float32 unit-length CLIP embeddings; use cosine or dot distance. "
                    "For the first n records use the first 2n rows of both.fbin (--rows 2n)"}
    save_json(os.path.join(out_dir, "export_info.json"), info)
    print(f"\nDone in {time.perf_counter() - t0:.1f} s: {cache.hits} embeddings from the cache, "
          f"{cache.misses} encoded now.")
    print(f"Wrote image.fbin, text.fbin ({n} x {cache.d}), both.fbin ({2 * n} x {cache.d}), records.csv "
          f"and export_info.json to {out_dir}")


def detect_curve_main(argv):
    ap = argparse.ArgumentParser(prog="verivec.py detect-curve")
    ap.add_argument("--batch", type=int, default=5000, help="records per batch (m)")
    ap.add_argument("--ks", type=int, nargs="+", default=[100, 230, 459, 1000, 2000], help="sample sizes k")
    ap.add_argument("--bad", type=int, nargs="+", default=[1, 5, 10, 25, 50], help="falsified records per batch (F)")
    ap.add_argument("--out", default="results/detect_curve.csv")
    a = ap.parse_args(argv)
    rows = []
    print(f"batch m={a.batch}")
    print(f"{'k':>6s} {'reencode':>9s} {'F':>5s} {'P(caught)':>10s} {'batches passed':>15s} {'fakes admitted':>15s}")
    print(f"{'':>6s} {'(% batch)':>9s} {'':>5s} {'per batch':>10s} {'before ban':>15s} {'before ban':>15s}")
    for k in a.ks:
        for F in a.bad:
            d = detection_probability(a.batch, F, k)
            passed = (1 - d) / d if d > 0 else float("inf")
            rows.append({"m": a.batch, "k": k, "reencode_share_pct": 100 * min(k, a.batch) / a.batch, "F": F,
                         "p_detect": d, "expected_batches_before_ban": passed,
                         "expected_fakes_admitted_before_ban": F * passed})
            print(f"{k:6d} {100 * min(k, a.batch) / a.batch:8.1f}% {F:5d} {d:10.3f} {passed:15.2f} {F * passed:15.1f}")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    save_csv(a.out, rows)
    print(f"saved {a.out}")


def prepare_main(argv):
    import sys

    sys.argv = ["verivec.py prepare"] + list(argv)
    a = parse()
    if a.dataset != "coco":
        raise SystemExit("prepare is only needed for --dataset coco (synthetic encoding is instant)")
    if not a.emb_cache:
        raise SystemExit("prepare needs --emb-cache DIR (the folder where embeddings are saved)")
    split, _ = local_split(a)
    by_image = defaultdict(list)
    for cj in _as_list(a.coco_captions):
        with open(cj) as fh:
            caps = json.load(fh)
        for ann in caps["annotations"]:
            by_image[ann["image_id"]].append(ann["caption"].strip())
        del caps
    images = list(dict.fromkeys(p.image for p in split.gallery + split.anchors + split.records))
    texts = set(p.text for p in split.gallery + split.anchors + split.records)
    for path in images:
        nums = re.findall(r"(\d+)", os.path.basename(path))
        if nums:
            texts.update(by_image.get(int(nums[-1]), []))
    texts = sorted(texts)
    clip = ClipEncoder(a.clip_model, a.clip_pretrained, a.device, a.precision, a.clip_batch)
    enc = with_disk_cache(a, clip, clip.device, a.precision)
    print(f"Preparing embeddings for {len(images)} images and {len(texts)} captions on {clip.device} ...", flush=True)
    T = Timer()
    chunk = 1000
    for s0 in range(0, len(images), chunk):
        with T("prep/load_raw"):
            raws = pmap(load_raw_image, images[s0:s0 + chunk])
        enc.encode_images(raws, T, "prep/encode_image")
        enc.save()
        print(f"  images {min(s0 + chunk, len(images))}/{len(images)}", flush=True)
    for s0 in range(0, len(texts), 5 * chunk):
        enc.encode_texts(texts[s0:s0 + 5 * chunk], T, "prep/encode_text")
        enc.save()
        print(f"  captions {min(s0 + 5 * chunk, len(texts))}/{len(texts)}", flush=True)
    save_embedding_caches()
    print("\nPreparation time (charged from the cache for embeddings that already existed):")
    for k in sorted(T.sec):
        n_items = len(images) if "image" in k or "load_raw" in k else len(texts)
        print(f"   {k:32s} {T.sec[k]:10.2f} s   {1e3 * T.sec[k] / max(n_items, 1):8.2f} ms per item")
    print(f"\nDone. Use the same --emb-cache {a.emb_cache}, model, precision and device type in your runs.")


# Ablation
ABLATION_RULES = ["clipscore-fixed", "clipscore", "verivec", "verivec-overlap", "no-rank", "no-overlap", "weighted-overlap", "ndcg",
                  "csls", "combined", "combined-no-overlap", "combined-no-rank"]


def ablation_main(argv):
    import sys

    def take(flag, conv, default):
        if flag in argv:
            i = argv.index(flag)
            vals = []
            j = i + 1
            while j < len(argv) and not argv[j].startswith("--"):
                vals.append(conv(argv[j])); j += 1
            del argv[i:j]
            return vals
        return default

    rhos = take("--rhos", float, None)
    rules = take("--rules", str, ABLATION_RULES)
    out_csv = (take("--ablation-out", str, ["ablation.csv"]) or ["ablation.csv"])[0]
    bad = [r for r in rules if r not in ABLATION_RULES]
    if bad:
        raise SystemExit(f"unknown rule(s) {bad}; choose from {ABLATION_RULES}")
    sys.argv = ["verivec.py ablation"] + list(argv)
    a = parse()
    rhos = rhos or [a.noise]
    enc = make_encoder(a, "contributor", 0, 0)
    rows = []
    t0 = time.perf_counter()
    for rho in rhos:
        a.noise = rho
        _PROCESS_CACHE.pop(("split", a.dataset, a.seed), None)
        split, _ = local_split(a)
        print(f"\n[ablation] noise {rho}: {len(split.records)} records, gallery {len(split.gallery)}, "
              f"anchors {len(split.anchors)}; encoding (from the cache when given) ...", flush=True)
        _, gxI, gxT = encode_pairs(enc, split.gallery, NullTimer(), "gallery")
        _, axI, axT = encode_pairs(enc, split.anchors, NullTimer(), "anchors")
        _, rxI, rxT = encode_pairs(enc, split.records, NullTimer(), "records")
        gI, gT, aI, aT, rI, rT = (quantize(x).astype(np.float32) for x in (gxI, gxT, axI, axT, rxI, rxT))
        y_anchor = np.array([p.label for p in split.anchors])
        y_true = np.array([p.label for p in split.records])
        for rule in rules:
            SETTINGS["feature"] = feature_for(rule)
            s, r, b = grade_features(aI, aT, gI, gT, a.K)
            th, f1_anchor = calibrate(s, r, b, y_anchor, a.K, len(split.gallery), rule,
                                      min_reject=getattr(a, "min_reject_mismatched", 0.0))
            s, r, b = grade_features(rI, rT, gI, gT, a.K)
            y_pred = classify(s, r, b, th)[0]
            M = confusion(list(y_true), list(y_pred))
            per, acc, macro = class_metrics(M)
            print(f"  [thresholds] noise {rho} {rule}: {th}", flush=True)
            row = {"noise": rho, "rule": rule, "accuracy": round(acc, 4), "macro_f1": round(macro, 4),
                   "anchor_macro_f1": round(float(f1_anchor), 4)}
            for ti, tn in enumerate(CLASS_NAMES):
                for pi, pn in enumerate(CLASS_NAMES):
                    row[f"n_{tn}_as_{pn}"] = int(M[ti, pi])
            for cname, v in per.items():
                for k in ("precision", "recall", "f1"):
                    row[f"{cname}_{k}"] = round(float(v[k]), 4)
            rows.append(row)
        SETTINGS["feature"] = feature_for(a.grade_rule)
        print(f"\n  noise {rho}: per-class precision / recall / F1")
        print(f"  {'rule':17s} {'Mismatched':>18s} {'Partial':>18s} {'Matched':>18s} {'macro-F1':>9s} {'acc':>6s}")
        for row in rows:
            if row["noise"] != rho:
                continue
            cells = "".join(f"  {row[c + '_precision']:.2f}/{row[c + '_recall']:.2f}/{row[c + '_f1']:.2f}"
                            for c in CLASS_NAMES)
            print(f"  {row['rule']:17s}{cells}  {row['macro_f1']:9.3f} {row['accuracy']:6.3f}")
    save_csv(out_csv, rows)
    print(f"\n[ablation] done in {time.perf_counter() - t0:.0f} s; wrote {out_csv} "
          f"(class order in the table: {', '.join(CLASS_NAMES)})")


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "measure-eta":
        measure_eta_main(sys.argv[2:])
    elif len(sys.argv) > 1 and sys.argv[1] == "export":
        export_main(sys.argv[2:])
    elif len(sys.argv) > 1 and sys.argv[1] == "detect-curve":
        detect_curve_main(sys.argv[2:])
    elif len(sys.argv) > 1 and sys.argv[1] == "prepare":
        prepare_main(sys.argv[2:])
    elif len(sys.argv) > 1 and sys.argv[1] == "ablation":
        ablation_main(sys.argv[2:])
    else:
        main()
