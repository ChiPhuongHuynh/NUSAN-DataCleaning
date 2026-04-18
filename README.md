# Split-Latent Autoencoder for Domain Adaptation in Medical Images

A disentangled representation learning approach that separates **signal** (clinically relevant information) from **nuisance** (domain/acquisition artifacts) in medical images.

The encoder produces two spatial latent maps:
- `z_sig` — captures task-relevant information (e.g. disease diagnosis)
- `z_nui` — captures domain-specific nuisance (e.g. imaging view, acquisition site)

Disentanglement is achieved through adversarial training with a Gradient Reversal Layer (GRL): the adversary is trained to predict the task label from `z_nui`, while the encoder is trained to prevent this.

Supported datasets: CheXpert (chest X-ray), EyePACS (retinal fundus), HAM10000 / ISIC2019 (skin lesions).

## Repository Structure

```
train.py          Main training script (spatial split-latent AE)
encode.py         Encode a dataset with a trained model → .npy latents
evaluate.py       Evaluate split latents with linear probes and stress tests

baselines/
  vanilla_ae.py   Vanilla autoencoder baseline
  beta_vae.py     β-VAE baseline
  bottleneck_ae.py Bottleneck AE baseline
  dann.py         DANN baseline (domain-adversarial, no split latent)
  encode.py       Encode latents for single-latent baselines
  evaluate.py     Evaluate single-latent baselines

data_prep/
  ham10000.py     Build train/val/test splits for HAM10000
  isic2019.py     Build splits for ISIC2019
  eyepacs.py      Build splits for EyePACS

metrics/
  class_distance.py  Fisher ratio, Mahalanobis distance, centroid gap, silhouette
  coral.py           CORAL domain distance
  mmd.py             Maximum Mean Discrepancy

utils/
  losses.py       GRL, SSIM loss, covariance/projection penalties
  metrics.py      Evaluation metrics
  seed.py         Random seed utilities
```

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### 1. Prepare data splits

Create CSV files with at minimum a `path` column (absolute image paths) and a label column (default: `effusion`). An optional `view_group` column enables domain-stratified evaluation.

Use `data_prep/` scripts to build standardised splits for each dataset:

```bash
python data_prep/ham10000.py --data-dir /path/to/ham10000 --out splits/ham10000
```

### 2. Train

Training proceeds in two stages.

**Stage 1 — Reconstruction pretraining:**
```bash
python train.py \
  --stage recon \
  --csv-recon splits/train.csv \
  --csv-eff   splits/train.csv \
  --csv-val   splits/val.csv \
  --out       runs/my_run \
  --in-channels 1 \
  --c-sig 32 --c-nui 16 \
  --epochs 20
```

**Stage 2 — Disentanglement (carve):**
```bash
python train.py \
  --stage carve \
  --csv-recon splits/train.csv \
  --csv-eff   splits/train.csv \
  --csv-val   splits/val.csv \
  --out       runs/my_run \
  --in-channels 1 \
  --c-sig 32 --c-nui 16 \
  --epochs 30 \
  --alpha-eff 1.0 --gamma-adv 0.2 --lambda-recon-sig 0.1
```

For RGB datasets (HAM10000, EyePACS) use `--in-channels 3`.

Checkpoints are saved to `runs/my_run/checkpoints/`. Key checkpoints:
- `recon.pt` — end of reconstruction stage (warmstart for carve)
- `best_carve.pt` — best validation AUC during carve
- `best_sep_carve.pt` — best probe gap (signal AUC − nuisance AUC)

### 3. Encode latents

```bash
python encode.py \
  --ckpt  runs/my_run/checkpoints/best_carve.pt \
  --csv   splits/val.csv \
  --out   runs/my_run/latents/val \
  --c-sig 32 --c-nui 16 --in-channels 1
```

Repeat for train and test splits.

### 4. Evaluate

```bash
python evaluate.py \
  --train-dir runs/my_run/latents/train \
  --val-dir   runs/my_run/latents/val \
  --test-dir  runs/my_run/latents/test \
  --out-dir   runs/my_run/eval
```

Outputs `eval_split.json` and `eval_split_table.csv` with:
- Linear probe AUC for task and view in each latent space
- Mean-replacement and permuted-nuisance stress tests

### Baselines

Train a baseline:
```bash
python baselines/vanilla_ae.py \
  --csv-train splits/train.csv --csv-val splits/val.csv \
  --out runs/baselines/vanilla_ae --in-channels 1 --z-dim 48
```

Encode and evaluate:
```bash
python baselines/encode.py \
  --ckpt runs/baselines/vanilla_ae/checkpoints/best_recon.pt \
  --csv  splits/val.csv \
  --out  runs/baselines/vanilla_ae/latents/val \
  --encoder-type vanilla --z-dim 48

python baselines/evaluate.py \
  --train-dir runs/baselines/vanilla_ae/latents/train \
  --val-dir   runs/baselines/vanilla_ae/latents/val \
  --test-dir  runs/baselines/vanilla_ae/latents/test \
  --out-dir   runs/baselines/vanilla_ae/eval
```

## Key Arguments

| Argument | Default | Description |
|---|---|---|
| `--in-channels` | 1 | 1 for grayscale, 3 for RGB |
| `--c-sig` | 32 | Signal feature-map channels |
| `--c-nui` | 16 | Nuisance feature-map channels |
| `--use-norm` | off | Apply GroupNorm to latent maps |
| `--alpha-eff` | 1.0 | Task loss weight |
| `--gamma-adv` | 0.2 | GRL adversary loss weight |
| `--lambda-recon-sig` | 0.1 | Signal-only reconstruction pressure |
| `--adv-arch` | linear | Adversary architecture: `linear`, `mlp`, `conv` |
| `--label-col` | effusion | CSV label column name |
| `--view-col` | view_group | CSV view/domain column name |
