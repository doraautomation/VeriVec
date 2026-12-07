# VeriVec

Research prototype of **VeriVec**, a system for verifiable, multi-party admission of
image–text records into a shared multimodal vector store. Everything is in one file,
`verivec_fixed.py`. It runs on a laptop (CPU), on AWS, and on an HPC cluster (MPI).

Each submitted batch goes through:

1. **Submission**: the contributor encodes and quantizes every pair (CLIP ViT-B/32,
   int8), builds a Merkle tree, and signs a batch commitment.
2. **Embedding verification**: validators draw the same random sample of `k` records
   (threshold-signature seed), re-encode it, and check it against the committed
   embeddings within tolerance `eta`.
3. **Graded admission**: every validator grades every pair as Rejected, Partial, or
   Matched from its similarity and its partner rank against an agreed gallery, using
   exact integer arithmetic.
4. **Agreement**: each validator signs its decision once; a majority of matching
   signatures in the committee forms a certificate.
5. **Promotion**: Partial and Matched records move to the verified store with their
   score, Merkle path, and certificate.

---

## 1. Install

Python 3.10 or newer.

```bash
pip install numpy cryptography pillow          # synthetic data only
pip install torch open_clip_torch              # MS-COCO with CLIP ViT-B/32
pip install mpi4py                             # MPI backend (needs OpenMPI or MPICH)
pip install pandas                             # only for table2_report.py
```

## 2. Quick start

```bash
# Synthetic data, one process, network simulated (seconds)
python verivec_fixed.py --dataset synthetic

# Real message passing between threads, no MPI needed
python verivec_fixed.py --backend threads --ranks 8 --fake-nodes 2
```

## 3. Data: MS-COCO 2014

```bash
wget http://images.cocodataset.org/zips/train2014.zip && unzip -q train2014.zip
wget http://images.cocodataset.org/annotations/annotations_trainval2014.zip && unzip -q annotations_trainval2014.zip
```

Every MS-COCO command below uses these data options (written as `$COCO`):

```bash
COCO="--dataset coco --coco-images train2014 \
      --coco-captions annotations/captions_train2014.json \
      --coco-instances annotations/instances_train2014.json"
```

Encode once and reuse the embeddings in every run (encoding time is not counted,
because embeddings are prepared before submission, as for any vector store):

```bash
python verivec_fixed.py prepare $COCO --emb-cache emb_cache
# then add  --emb-cache emb_cache  to every run
```

The paper uses `--gallery 5000 --anchors 500 --seed 0`: a gallery of 5,000 matched
pairs, 500 calibration anchors per class, and a record stream from the remaining
images. A partial pair takes the caption of an image that shares some but not all COCO
object categories; a mismatched pair takes the caption of an image that shares none.

## 4. Running on AWS or an HPC cluster

```bash
# OpenMPI (e.g., 6 machines x 20 ranks = 120 ranks)
mpirun -np 120 --hostfile hosts --map-by ppr:20:node \
    python verivec_fixed.py --backend mpi --contributors 6 $COCO --emb-cache emb_cache ...

# Slurm
srun python verivec_fixed.py --backend mpi --contributors 6 $COCO --emb-cache emb_cache ...
```

Rank 0 is the shared storage process (and the experiment driver, which takes no part in
any decision). Then one contributor is placed per machine until `--contributors` are
placed, and every other rank is a validator. Use `--committees` or `--committee-size`
to split validators into committees, and `--committee-spread` to take each committee's
validators from every machine.

## 5. Graded admission and baselines (`--grade-rule`)

| Rule | What it uses |
|---|---|
| `verivec` (default) | similarity + partner rank: VeriVec's graded admission |
| `clipscore` | similarity only, two thresholds calibrated on the anchors (the "Similarity" baseline) |
| `clipscore-fixed` | similarity only, one fixed threshold, as used for web-scale datasets |

All rules use exact integer arithmetic on the committed int8 embeddings. Thresholds are
chosen by a deterministic grid search that maximizes macro-F1 on the calibration
anchors, so every validator recomputes the same values.

## 6. Reproducing the paper's experiments

| Paper | Command |
|---|---|
| Table I, detection of falsified embeddings | `python verivec_fixed.py detect-curve --batch 5000 --ks 459 --bad 5 25 50 100` |
| Table II, admission quality | `ablation` subcommand, see Section 7 |
| Figure 2, validator and agreement cost | main run; for the baselines add `--protocol pbft` or `--protocol hotstuff` with the same node count and committees |
| Figure 3, fault tolerance | main run with `--crash-frac 0.33` / `0.49` or `--wrong-frac 0.33` / `0.49` |
| Figures 5 and 6, end-to-end with Qdrant, Weaviate, Milvus | `export` subcommand writes the run's embeddings (`image.fbin`, `text.fbin`, `both.fbin`) for the database baselines |
| Choosing the tolerance `eta` | `python verivec_fixed.py measure-eta --coco-images train2014 --coco-captions annotations/captions_train2014.json --n 2000` |

Useful options of the main run:

| Option | Meaning |
|---|---|
| `--eta 0.01` | embedding tolerance: a sampled record passes if cos >= 1 - eta |
| `--p-detect`, `--delta` | set the sample size `k` (the defaults give `k = 459`) |
| `--admit partial` / `matched` | publish Partial and Matched pairs (default) or Matched only |
| `--min-reject-mismatched R` | calibrate so that at least share `R` of mismatched anchors are rejected |
| `--ban-on-fail` | suspend a contributor after its first Fail certificate |
| `--falsify-batches`, `--falsify-rate`, `--falsify-mode random` | replace embeddings with random vectors to test detection |

Run `python verivec_fixed.py --help` for every option.

## 7. Table II (admission quality) and the borrowed-caption check

The `ablation` subcommand grades the same records with each rule, without the agreement
step, so it runs on one GPU (e.g., a free Colab T4):

```bash
python verivec_fixed.py ablation $COCO --emb-cache emb_cache --device cuda \
    --records 50000 --gallery 5000 --anchors 500 --seed 0 --rhos 0.2 0.4 0.6 \
    --rules clipscore-fixed clipscore verivec --ablation-out table2.csv | tee table2.log
```

- `--rhos` are the noise levels; half of the noisy pairs are partial, half mismatched.
- The log prints the calibrated thresholds of every rule and per-class
  precision / recall / F1. The CSV also holds the confusion counts
  (`n_<true>_as_<predicted>`) for the confusion-matrix figure.

**Borrowed-caption check.** About 8% of borrowed (wrong) captions normally come from
gallery or anchor images. `--donors-records-only` draws them only from record images:

```bash
python verivec_fixed.py ablation $COCO --emb-cache emb_cache --device cuda \
    --records 50000 --gallery 5000 --anchors 500 --seed 0 --rhos 0.2 0.4 0.6 \
    --donors-records-only --rules clipscore verivec --ablation-out table2_noref.csv
```

**Turn the results into LaTeX:**

```bash
python table2_report.py table2.csv table2_noref.csv table2.log > table2_report.txt
```

`table2_report.txt` holds the Table II rows ready to paste and the numbers for the
text. On Colab, `table2_colab_cell.py` runs all three steps in one cell.

## 8. Outputs

- Main runs write a results JSON to `--out` (default `results/`), with the arguments,
  the calibrated thresholds, timings, and per-class metrics.
- `ablation` writes the CSV given by `--ablation-out`.
- `detect-curve` writes `results/detect_curve.csv`.

## 9. Determinism and limits

- Grading is exact on any hardware: similarities are float32 products of int8 vectors
  whose partial sums stay below 2^24, so every validator gets identical scores.
- Re-encoding the sample is not guaranteed to be bit-identical across different GPUs or
  software stacks. In our testbed (identical T4 GPUs, same software stack) the lowest
  honest cosine was 0.996, against the tolerance 0.99.
- The threshold key for the sampling seed is created by a trusted dealer at the start of
  each epoch; a distributed key generation protocol can replace it.
- Admission quality depends on how well the gallery and the calibration anchors
  represent the incoming data.
