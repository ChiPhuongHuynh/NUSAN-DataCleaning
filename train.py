#!/usr/bin/env python3
"""
Spatial Split-Latent Autoencoder — Training

Trains a split-latent model that disentangles signal (task-relevant) and nuisance
(domain-specific) representations in medical images.

Architecture:
  SpatialSplitEncoder: image -> zsig_map [B, Csig, 14, 14] + znui_map [B, Cnui, 14, 14]
  SpatialDecoder:      zsig_map || znui_map -> reconstructed image
  EffHead:             GAP(zsig_map) -> binary task prediction
  AdvHead + GRL:       GAP(znui_map) -> adversarial task prediction (pushes task info OUT of z_nui)

Training stages:
  recon:  Pure autoencoder pretraining (reconstruction loss only).
  carve:  Warmstarts from recon; adds task head + GRL adversary to disentangle.
  full:   Same as carve, warmstarts from best carve checkpoint.

CSV requirements:
  Required column: path  (absolute or relative image paths)
  Label column:    effusion (default, override with --label-col)  {0, 1}
  View column:     view_group (default, override with --view-col)  optional

Checkpoints saved to <out>/checkpoints/:
  recon.pt            final recon-stage snapshot (warmstart for carve)
  best_{stage}.pt     best by val_auc (or -recon_loss for recon stage)
  best_sig_{stage}.pt best signal-head AUC
  best_sep_{stage}.pt best probe gap (sig AUC - nui AUC)
  latest_{stage}.pt   most recent epoch

Example:
  # Step 1: reconstruction pretraining
  python train.py --stage recon --csv-recon splits/train.csv --csv-eff splits/train.csv \\
      --csv-val splits/val.csv --out runs/my_run --in-channels 1 --epochs 20

  # Step 2: disentanglement
  python train.py --stage carve --csv-recon splits/train.csv --csv-eff splits/train.csv \\
      --csv-val splits/val.csv --out runs/my_run --in-channels 1 --epochs 30
"""

import argparse
import json
import math
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------------------------
# GRL
# ---------------------------------------------------------------------------
class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = float(lambd)
        return x

    @staticmethod
    def backward(ctx, grad_out):
        return -ctx.lambd * grad_out, None


class GRL(nn.Module):
    def __init__(self, lambd: float = 1.0):
        super().__init__()
        self.lambd = float(lambd)

    def forward(self, x):
        return GradReverse.apply(x, self.lambd)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_img(path: str, img_size: int, in_channels: int) -> torch.Tensor:
    with Image.open(path) as im:
        if in_channels == 1:
            im = im.convert("L")
        elif in_channels == 3:
            im = im.convert("RGB")
        else:
            raise ValueError(f"in_channels must be 1 or 3, got {in_channels}")
        im = im.resize((img_size, img_size), resample=Image.BILINEAR)
    x = np.asarray(im, np.float32) / 255.0
    if in_channels == 1:
        x = x[None]           # [1, H, W]
    else:
        x = np.transpose(x, (2, 0, 1))  # [3, H, W]
    return torch.from_numpy(x)


class CSVDataset(Dataset):
    """
    Generic CSV-based image dataset.

    Required column:  path
    Label column:     --label-col  (default: effusion)  binarised to {0, 1}
    View column:      --view-col   (default: view_group) optional; missing -> dummy 0
    """
    def __init__(self, csv_path: str, img_size: int, in_channels: int,
                 label_col: str = "effusion", view_col: str = "view_group"):
        df = pd.read_csv(csv_path)
        if "path" not in df.columns:
            raise ValueError(f"Missing column 'path' in {csv_path}")
        if label_col not in df.columns:
            raise ValueError(f"Missing label column '{label_col}' in {csv_path}")

        if view_col not in df.columns:
            df[view_col] = "frontal"

        df = df.dropna(subset=["path", label_col, view_col]).copy()
        df[view_col] = df[view_col].astype(str).str.lower().str.strip()

        is_lat = df[view_col].isin(["lateral", "lat"])
        is_fro = df[view_col].isin(["frontal", "front", "ap", "pa"])
        df.loc[~(is_lat | is_fro), view_col] = "frontal"

        df[label_col] = pd.to_numeric(df[label_col], errors="coerce")
        df = df.dropna(subset=[label_col]).copy()
        df[label_col] = (df[label_col] == 1).astype(int)

        self.paths = df["path"].astype(str).tolist()
        self.y = df[label_col].astype(int).to_numpy()
        self.v = (df[view_col] == "lateral").astype(int).to_numpy()
        self.img_size = int(img_size)
        self.in_channels = int(in_channels)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        x = load_img(self.paths[i], self.img_size, self.in_channels)
        return x, int(self.y[i]), int(self.v[i])


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------
def assert_bce_targets(y: torch.Tensor):
    if y.dtype not in (torch.float32, torch.float64) or y.ndim != 1:
        raise RuntimeError(f"BCE targets must be float [B], got dtype={y.dtype} shape={tuple(y.shape)}")
    if torch.isnan(y).any() or y.min().item() < 0.0 or y.max().item() > 1.0:
        raise RuntimeError(f"Eff targets invalid: min={y.min().item()} max={y.max().item()}")


def assert_ce_binary_targets(t: torch.Tensor, name: str = "CE"):
    if t.dtype != torch.long or t.ndim != 1:
        raise RuntimeError(f"{name} targets must be Long [B], got dtype={t.dtype} shape={tuple(t.shape)}")
    if t.min().item() < 0 or t.max().item() > 1:
        raise RuntimeError(f"{name} targets out of range: min={t.min().item()} max={t.max().item()}")


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
class SpatialSplitEncoder(nn.Module):
    """
    Convolutional encoder that outputs two spatial feature maps at 14×14:
      zsig_map [B, Csig, 14, 14]  — signal (task-relevant)
      znui_map [B, Cnui, 14, 14]  — nuisance (domain-specific)

    Assumes img_size=224 (4 stride-2 downsamples → 14×14).
    Supports in_channels=1 (grayscale) or in_channels=3 (RGB).
    """
    def __init__(self, in_channels: int = 1, c_sig: int = 32, c_nui: int = 16,
                 use_norm: bool = True):
        super().__init__()
        self.c_sig = int(c_sig)
        self.c_nui = int(c_nui)
        self.use_norm = bool(use_norm)
        self.in_channels = int(in_channels)

        self.conv = nn.Sequential(
            nn.Conv2d(self.in_channels, 32, 4, 2, 1), nn.ReLU(True),   # 112
            nn.Conv2d(32, 64, 4, 2, 1), nn.ReLU(True),                 # 56
            nn.Conv2d(64, 128, 4, 2, 1), nn.ReLU(True),                # 28
            nn.Conv2d(128, 256, 4, 2, 1), nn.ReLU(True),               # 14
        )
        self.split_proj = nn.Conv2d(256, self.c_sig + self.c_nui, kernel_size=1)

        if self.use_norm:
            def gn(c):
                g = 8
                while c % g != 0 and g > 1:
                    g //= 2
                return nn.GroupNorm(num_groups=g, num_channels=c)
            self.gn_sig = gn(self.c_sig)
            self.gn_nui = gn(self.c_nui)

    def forward(self, x):
        h = self.conv(x)
        z = self.split_proj(h)
        zsig = z[:, :self.c_sig]
        znui = z[:, self.c_sig:]
        if self.use_norm:
            zsig = self.gn_sig(zsig)
            znui = self.gn_nui(znui)
        return zsig, znui


class SpatialDecoder(nn.Module):
    """Decodes a 14×14 feature map to a full-resolution image."""
    def __init__(self, c_in: int, out_channels: int = 1):
        super().__init__()
        self.net = nn.Sequential(
            nn.ConvTranspose2d(int(c_in), 128, 4, 2, 1), nn.ReLU(True),   # 28
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.ReLU(True),           # 56
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(True),            # 112
            nn.ConvTranspose2d(32, 16, 4, 2, 1), nn.ReLU(True),            # 224
            nn.Conv2d(16, int(out_channels), 3, 1, 1),
            nn.Sigmoid(),
        )

    def forward(self, zmap):
        return self.net(zmap)


class EffHead(nn.Module):
    """Binary task head: GAP(zsig_map) → scalar logit."""
    def __init__(self, c_sig: int):
        super().__init__()
        self.fc = nn.Linear(int(c_sig), 1)

    def forward(self, zsig_map):
        return self.fc(zsig_map.mean(dim=(2, 3))).view(-1)


class AdvHead(nn.Module):
    """Linear adversary: GAP(znui_map) → 2-class logits."""
    def __init__(self, c_nui: int):
        super().__init__()
        self.fc = nn.Linear(int(c_nui), 2)

    def forward(self, znui_map):
        return self.fc(znui_map.mean(dim=(2, 3)))


class AdvHeadMLP(nn.Module):
    """MLP adversary: GAP(znui_map) → 2-class logits."""
    def __init__(self, c_nui: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(int(c_nui), int(hidden)), nn.ReLU(True),
            nn.Linear(int(hidden), int(hidden)), nn.ReLU(True),
            nn.Linear(int(hidden), 2),
        )

    def forward(self, znui_map):
        return self.net(znui_map.mean(dim=(2, 3)))


class AdvHeadConv(nn.Module):
    """Convolutional adversary: conv → GAP → 2-class logits."""
    def __init__(self, c_nui: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c_nui, hidden, 3, padding=1), nn.ReLU(True),
            nn.Conv2d(hidden, hidden, 3, padding=1), nn.ReLU(True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.fc = nn.Linear(hidden, 2)

    def forward(self, znui_map):
        return self.fc(self.net(znui_map).flatten(1))


# ---------------------------------------------------------------------------
# Checkpointing
# ---------------------------------------------------------------------------
def save_ckpt(path, state, opt_state, epoch, step, metrics):
    torch.save({"state": state, "opt": opt_state, "epoch": epoch,
                "step": step, "metrics": metrics}, str(path))


def load_warmstart(path: Path, enc: nn.Module, dec: nn.Module,
                   eff_head: Optional[nn.Module] = None,
                   adv_head: Optional[nn.Module] = None):
    ckpt = torch.load(str(path), map_location="cpu")
    sd = ckpt.get("model", ckpt.get("state", ckpt))
    if not (isinstance(sd, dict) and "enc" in sd and "dec" in sd):
        raise RuntimeError("Warmstart checkpoint missing expected keys (enc/dec/heads).")
    enc.load_state_dict(sd["enc"], strict=False)
    dec.load_state_dict(sd["dec"], strict=False)
    if eff_head is not None and "eff_head" in sd:
        eff_head.load_state_dict(sd["eff_head"], strict=False)
    if adv_head is not None and "adv_head" in sd:
        try:
            adv_head.load_state_dict(sd["adv_head"], strict=True)
        except Exception as e:
            print(f"[warmstart] adv_head not loaded (arch mismatch): {e}")
    print(f"[warmstart] loaded from {path}")


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------
def safe_auc(y_true, y_score) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


@torch.no_grad()
def val_auc(enc: nn.Module, eff_head: nn.Module, dl_val, device: torch.device) -> float:
    enc.eval(); eff_head.eval()
    ys, ps = [], []
    for x, y, _v in dl_val:
        x = x.to(device)
        zsig_map, _ = enc(x)
        p = torch.sigmoid(eff_head(zsig_map)).cpu().numpy()
        ys.append(y.numpy()); ps.append(p)
    return safe_auc(np.concatenate(ys), np.concatenate(ps))


@torch.no_grad()
def cache_latents(enc: nn.Module, dl, device: torch.device,
                  max_batches: Optional[int] = None) -> dict:
    enc.eval()
    Zs, Zn, Ys = [], [], []
    for bi, (x, y, _v) in enumerate(dl):
        if max_batches is not None and bi >= max_batches:
            break
        x = x.to(device)
        zsig_map, znui_map = enc(x)
        Zs.append(zsig_map.mean(dim=(2, 3)).cpu().numpy())
        Zn.append(znui_map.mean(dim=(2, 3)).cpu().numpy())
        Ys.append(np.asarray(y))
    return {
        "zsig": np.concatenate(Zs),
        "znui": np.concatenate(Zn),
        "y":    np.concatenate(Ys).astype(int),
    }


def probe_auc(z: np.ndarray, y: np.ndarray, folds: int = 5, seed: int = 0) -> float:
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    aucs = []
    for tr, te in skf.split(z, y.astype(int)):
        sc = StandardScaler()
        clf = LogisticRegression(max_iter=2000, solver="lbfgs")
        clf.fit(sc.fit_transform(z[tr]), y[tr])
        aucs.append(roc_auc_score(y[te], clf.predict_proba(sc.transform(z[te]))[:, 1]))
    return float(np.mean(aucs))


# ---------------------------------------------------------------------------
# Scheduler
# ---------------------------------------------------------------------------
def linear_ramp(step: int, ramp_steps: int, max_val: float) -> float:
    if ramp_steps <= 0:
        return max_val
    return max_val * min(1.0, max(0.0, step / float(ramp_steps)))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Train split-latent autoencoder")
    ap.add_argument("--csv-recon", required=True, help="CSV for reconstruction dataloader")
    ap.add_argument("--csv-eff",   required=True, help="CSV for task/adversary dataloader")
    ap.add_argument("--csv-val",   required=True, help="CSV for validation")
    ap.add_argument("--out",       required=True, help="Output directory")

    ap.add_argument("--img-size",    type=int, default=224)
    ap.add_argument("--in-channels", type=int, default=1, choices=[1, 3],
                    help="1=grayscale, 3=RGB")
    ap.add_argument("--label-col",   type=str, default="effusion")
    ap.add_argument("--view-col",    type=str, default="view_group")

    ap.add_argument("--c-sig",    type=int, default=32,  help="Signal feature-map channels")
    ap.add_argument("--c-nui",    type=int, default=16,  help="Nuisance feature-map channels")
    ap.add_argument("--use-norm", action="store_true",   help="Apply GroupNorm to z maps")

    ap.add_argument("--batch-recon",    type=int,   default=16)
    ap.add_argument("--batch-eff",      type=int,   default=32)
    ap.add_argument("--steps-per-epoch",type=int,   default=200)
    ap.add_argument("--stage",   choices=["recon", "carve", "full"], default="carve")
    ap.add_argument("--epochs",  type=int,   default=10)
    ap.add_argument("--lr",      type=float, default=1e-3)

    ap.add_argument("--alpha-eff",        type=float, default=1.0,
                    help="Task loss weight")
    ap.add_argument("--gamma-adv",        type=float, default=0.2,
                    help="GRL adversary loss weight")
    ap.add_argument("--lambda-recon",     type=float, default=1.0,
                    help="Reconstruction loss weight")
    ap.add_argument("--lambda-recon-sig", type=float, default=0.1,
                    help="Signal-only reconstruction pressure (carve/full)")
    ap.add_argument("--adv-steps",  type=int,   default=3,
                    help="Adversary update steps per main step")
    ap.add_argument("--lr-adv",     type=float, default=2e-3)
    ap.add_argument("--adv-arch",   choices=["linear", "mlp", "conv"], default="linear")
    ap.add_argument("--adv-hidden", type=int,   default=64)
    ap.add_argument("--adv-ramp-frac", type=float, default=0.3,
                    help="Fraction of total steps over which to ramp up gamma-adv")
    ap.add_argument("--grl-lambda", type=float, default=1.0)

    ap.add_argument("--znui-noise-adv", type=float, default=0.0,
                    help="Gaussian noise std added to znui before adversary (carve/full)")
    ap.add_argument("--znui-noise-dec", type=float, default=0.0,
                    help="Gaussian noise std added to znui before decoder (carve/full)")

    ap.add_argument("--warmstart", type=str, default="",
                    help="Path to checkpoint to warm-start from (overrides default)")
    ap.add_argument("--min-val-auc-for-sep", type=float, default=0.0,
                    help="Only save best_sep checkpoint when val_auc >= this value")
    ap.add_argument("--save-final", action="store_true",
                    help="Also write final_{stage}.pt at the end of training")
    ap.add_argument("--probe-every", type=int, default=1,
                    help="Run linear probe every N epochs (0 = never)")
    ap.add_argument("--seed",   type=int, default=0)
    ap.add_argument("--device", type=str,
                    default="cuda" if torch.cuda.is_available() else "cpu")

    args = ap.parse_args()
    if args.img_size != 224:
        raise ValueError("This script assumes img_size=224 (4 downsamples → 14×14).")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)

    out  = Path(args.out);  out.mkdir(parents=True, exist_ok=True)
    ckpt = out / "checkpoints"; ckpt.mkdir(exist_ok=True)
    with open(out / "config.json", "w") as f:
        json.dump(vars(args), f, indent=2)

    # Data
    ds_recon = CSVDataset(args.csv_recon, args.img_size, args.in_channels,
                          args.label_col, args.view_col)
    ds_eff   = CSVDataset(args.csv_eff,   args.img_size, args.in_channels,
                          args.label_col, args.view_col)
    ds_val   = CSVDataset(args.csv_val,   args.img_size, args.in_channels,
                          args.label_col, args.view_col)

    dl_recon = DataLoader(ds_recon, batch_size=args.batch_recon, shuffle=True,
                          num_workers=0, drop_last=True)
    dl_eff   = DataLoader(ds_eff,   batch_size=args.batch_eff,   shuffle=True,
                          num_workers=0, drop_last=True)
    dl_val   = DataLoader(ds_val,   batch_size=args.batch_eff,   shuffle=False,
                          num_workers=0)

    # Models
    enc = SpatialSplitEncoder(args.in_channels, args.c_sig, args.c_nui,
                              args.use_norm).to(device)
    dec = SpatialDecoder(args.c_sig + args.c_nui,
                         out_channels=args.in_channels).to(device)
    eff_head = EffHead(args.c_sig).to(device)

    if args.adv_arch == "linear":
        adv_head = AdvHead(args.c_nui).to(device)
    elif args.adv_arch == "mlp":
        adv_head = AdvHeadMLP(args.c_nui, hidden=args.adv_hidden).to(device)
    else:
        adv_head = AdvHeadConv(args.c_nui, hidden=args.adv_hidden).to(device)

    grl = GRL(args.grl_lambda)

    # Warmstart
    warm = None
    if args.warmstart:
        warm = Path(args.warmstart)
    elif args.stage == "carve":
        warm = ckpt / "recon.pt"
    elif args.stage == "full":
        warm = ckpt / "best_carve.pt"

    if warm is not None and warm.exists():
        load_warmstart(warm, enc, dec, eff_head=eff_head, adv_head=adv_head)
    elif warm is not None and str(warm) != "":
        print(f"[warmstart] not found: {warm} (training from scratch)")

    mse = nn.MSELoss()
    bce = nn.BCEWithLogitsLoss()
    ce  = nn.CrossEntropyLoss()

    opt_main = torch.optim.Adam(
        list(enc.parameters()) + list(dec.parameters()) + list(eff_head.parameters()),
        lr=args.lr)
    opt_adv = torch.optim.Adam(list(adv_head.parameters()), lr=args.lr_adv)

    latest_path   = ckpt / f"latest_{args.stage}.pt"
    best_path     = ckpt / f"best_{args.stage}.pt"
    best_sig_path = ckpt / f"best_sig_{args.stage}.pt"
    best_sep_path = ckpt / f"best_sep_{args.stage}.pt"
    final_path    = ckpt / f"final_{args.stage}.pt"
    recon_snapshot = ckpt / "recon.pt"

    best_metric_val = -1e18
    best_val_sig    = -1e18
    best_sep        = -1e18

    total_steps = max(1, args.epochs * args.steps_per_epoch)
    ramp_steps  = int(args.adv_ramp_frac * total_steps)
    eff_iter    = iter(dl_eff)
    global_step = 0

    for ep in range(1, args.epochs + 1):
        enc.train(); dec.train()
        eff_head.train(args.stage != "recon")
        adv_head.train(args.stage != "recon")

        t0   = time.time()
        sums = dict(recon=0., recon_full=0., recon_sig=0.,
                    eff=0., adv_det=0., adv_grl=0., total=0.)
        n = 0

        for step, (x, _y, _v) in enumerate(dl_recon, start=1):
            if args.steps_per_epoch and step > args.steps_per_epoch:
                break
            global_step += 1
            x = x.to(device)

            zsig_map, znui_map = enc(x)

            if args.stage == "recon":
                xhat    = dec(torch.cat([zsig_map, znui_map], dim=1))
                Lr      = mse(xhat, x)
                Lr_full = Lr
                Lr_sig  = x.new_tensor(0.0)
            else:
                znui_dec = znui_map.detach()
                if args.znui_noise_dec > 0:
                    znui_dec = znui_dec + args.znui_noise_dec * torch.randn_like(znui_dec)
                Lr_full = mse(dec(torch.cat([zsig_map, znui_dec], dim=1)), x)
                Lr_sig  = mse(dec(torch.cat([zsig_map, torch.zeros_like(znui_map)], dim=1)), x)
                lam_sig = linear_ramp(global_step, int(0.5 * total_steps), args.lambda_recon_sig)
                Lr = Lr_full + lam_sig * Lr_sig

            Le = Ladv_det = Ladv_grl = x.new_tensor(0.0)
            gamma_now = 0.0

            if args.stage in ("carve", "full"):
                try:
                    x_e, y_e, _ = next(eff_iter)
                except StopIteration:
                    eff_iter = iter(dl_eff)
                    x_e, y_e, _ = next(eff_iter)

                x_e   = x_e.to(device)
                y_e   = y_e.to(device).float().view(-1).clamp(0., 1.)
                assert_bce_targets(y_e)
                y_long = y_e.long()
                assert_ce_binary_targets(y_long, name="adv_y")

                gamma_now = linear_ramp(global_step, ramp_steps, args.gamma_adv)

                # Adversary-only updates (encoder frozen)
                adv_head.train(); enc.eval()
                for _ in range(max(1, args.adv_steps)):
                    with torch.no_grad():
                        _, znui_det = enc(x_e)
                    Ladv_det = ce(adv_head(znui_det), y_long)
                    opt_adv.zero_grad(set_to_none=True)
                    Ladv_det.backward()
                    torch.nn.utils.clip_grad_norm_(adv_head.parameters(), 5.0)
                    opt_adv.step()

                # Main step (encoder + decoder + eff_head)
                enc.train(); dec.train(); eff_head.train(); adv_head.train()
                zsig_e, znui_e = enc(x_e)
                Le = bce(eff_head(zsig_e), y_e)

                znui_adv = znui_e
                if args.znui_noise_adv > 0:
                    znui_adv = znui_adv + args.znui_noise_adv * torch.randn_like(znui_adv)
                Ladv_grl = ce(adv_head(grl(znui_adv)), y_long)

            if args.stage == "recon":
                L = args.lambda_recon * Lr
                opt_main.zero_grad(set_to_none=True)
                L.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(enc.parameters()) + list(dec.parameters()), 5.0)
                opt_main.step()
            else:
                L = args.lambda_recon * Lr + args.alpha_eff * Le + gamma_now * Ladv_grl
                opt_main.zero_grad(set_to_none=True)
                L.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(enc.parameters()) + list(dec.parameters()) + list(eff_head.parameters()),
                    5.0)
                opt_main.step()

            sums["recon"]      += float(Lr.item())
            sums["recon_full"] += float(Lr_full.item())
            sums["recon_sig"]  += float(Lr_sig.item())
            sums["eff"]        += float(Le.item())
            sums["adv_det"]    += float(Ladv_det.item())
            sums["adv_grl"]    += float(Ladv_grl.item())
            sums["total"]      += float(L.item())
            n += 1

        for k in sums:
            sums[k] /= max(1, n)

        if args.stage == "recon":
            val        = float("nan")
            metric_val = -sums["recon"]
        else:
            val        = val_auc(enc, eff_head, dl_val, device)
            metric_val = val

        probes = {}
        if args.probe_every > 0 and ep % args.probe_every == 0 and args.stage != "recon":
            lat = cache_latents(enc, dl_val, device)
            probes = {
                "probe_auc_y_zsig": probe_auc(lat["zsig"], lat["y"]),
                "probe_auc_y_znui": probe_auc(lat["znui"], lat["y"]),
            }

        sep = probes.get("probe_auc_y_zsig", float("nan")) - \
              probes.get("probe_auc_y_znui", float("nan")) if probes else float("nan")

        print(
            f"[{args.stage} ep {ep:03d}/{args.epochs}] steps={n} time={time.time()-t0:.1f}s | "
            f"recon={sums['recon']:.4f} eff={sums['eff']:.4f} "
            f"adv_det={sums['adv_det']:.4f} adv_grl={sums['adv_grl']:.4f} "
            f"total={sums['total']:.4f} | val_auc={val:.4f}" +
            (f" | probe(zsig)={probes['probe_auc_y_zsig']:.4f} "
             f"probe(znui)={probes['probe_auc_y_znui']:.4f}" if probes else "")
        )

        state = {
            "enc": enc.state_dict(), "dec": dec.state_dict(),
            "eff_head": eff_head.state_dict(), "adv_head": adv_head.state_dict(),
            "c_sig": args.c_sig, "c_nui": args.c_nui,
            "use_norm": bool(args.use_norm), "grl_lambda": args.grl_lambda,
        }
        metrics   = {"loss": sums, "val_auc": val, "probes": probes, "sep": sep, "epoch": ep}
        opt_state = {"main": opt_main.state_dict(), "adv": opt_adv.state_dict()}
        save_ckpt(latest_path, state, opt_state, ep, global_step, metrics)

        if metric_val > best_metric_val:
            best_metric_val = metric_val
            save_ckpt(best_path, state, opt_state, ep, global_step, metrics)

        if args.stage != "recon" and val > best_val_sig:
            best_val_sig = val
            save_ckpt(best_sig_path, state, opt_state, ep, global_step, metrics)

        if args.stage != "recon" and probes and not math.isnan(sep):
            if val >= args.min_val_auc_for_sep and sep > best_sep:
                best_sep = sep
                save_ckpt(best_sep_path, state, opt_state, ep, global_step, metrics)

        with open(out / "train_log.jsonl", "a") as f:
            f.write(json.dumps({"stage": args.stage, "epoch": ep, **metrics}) + "\n")

    if args.stage == "recon":
        opt_state = {"main": opt_main.state_dict(), "adv": opt_adv.state_dict()}
        save_ckpt(recon_snapshot, state, opt_state, args.epochs, global_step,
                  {"note": "recon snapshot"})
        print(f"[recon] wrote snapshot: {recon_snapshot}")

    if args.save_final:
        save_ckpt(final_path, state, opt_state, args.epochs, global_step,
                  {"note": "final", **metrics})
        print(f"[final] wrote: {final_path}")


if __name__ == "__main__":
    main()
