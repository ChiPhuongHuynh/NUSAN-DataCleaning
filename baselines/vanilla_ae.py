#!/usr/bin/env python3
"""
train_vanilla_ae_any.py

Vanilla AE baseline (multi-dataset):
- Encoder: conv -> GAP -> Linear -> z
- Decoder: convtranspose stack (hardcoded for img_size=224)
- Loss: MSE(xhat, x)

Designed to run on:
- CheXpert (grayscale, in_channels=1)
- ISIC/HAM (RGB, in_channels=3)
- Retinal datasets (RGB, in_channels=3)
- Any CSV with at least a path column.

CSV requirements:
- must contain --path-col (default: "path")
Optional:
- view_group column (or any string col) for filtering (e.g., keep frontal/lateral)

Checkpoints (same as your old script):
  out/checkpoints/latest_recon.pt
  out/checkpoints/best_recon.pt   (min recon)
  out/checkpoints/recon.pt        (final snapshot)
"""

import argparse, json, time
from pathlib import Path
from typing import Dict, Any, Optional, List

import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


# ----------------------------
# Optional preproc hook
# ----------------------------
# Your original script did: from preproc import *
# Keep compatibility, but don't hard-fail if preproc.py isn't in PYTHONPATH.
HAS_PREPROC = False
try:
    from preproc3 import (
        center_crop_keep_frac_resize,
        border_crop_frac_resize,
        clahe,
        gamma,
        down_up,
    )
    HAS_PREPROC = True
except Exception:
    HAS_PREPROC = False


# ----------------------------
# Data
# ----------------------------
def load_img(path: str, img_size: int, in_channels: int) -> torch.Tensor:
    """
    Returns torch.Tensor:
      in_channels=1 -> [1,H,W]
      in_channels=3 -> [3,H,W]
    Values in [0,1].
    """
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
        x = x[None, :, :]               # [1,H,W]
    else:
        x = np.transpose(x, (2, 0, 1))  # [3,H,W]
    return torch.from_numpy(x)


def apply_preproc(x: torch.Tensor, preproc_name: str, img_size: int, in_channels: int) -> torch.Tensor:
    """
    Applies your preproc baselines if preproc.py is available.
    If preproc is unavailable, only "none" is allowed.
    """
    preproc_name = str(preproc_name).lower().strip()
    if preproc_name == "none":
        return x

    if not HAS_PREPROC:
        raise RuntimeError(
            f"preproc='{preproc_name}' requested but preproc.py isn't importable. "
            f"Either add preproc.py to PYTHONPATH or use --preproc none."
        )

    # Note: your preproc functions were originally used on grayscale tensors.
    # If you try to apply them to RGB and they don't support it, you'll get a clear error.
    if preproc_name == "center_crop_90":
        return center_crop_keep_frac_resize(x, 0.9, img_size)
    if preproc_name == "border_crop_10":
        return border_crop_frac_resize(x, 0.1, img_size)
    if preproc_name == "clahe":
        return clahe(x)
    if preproc_name == "gamma_0p7":
        return gamma(x, 0.7)
    if preproc_name == "down_up_112":
        return down_up(x, 112)

    raise ValueError(f"Unknown preproc: {preproc_name}")


class ReconCSVDataset(Dataset):
    """
    Generic reconstruction dataset:
      - reads a CSV
      - extracts file paths from --path-col
      - optionally prefixes a --root directory
      - optionally filters rows using a string column (e.g., view_group)

    We ignore labels entirely because it's an AE baseline.
    """
    def __init__(
        self,
        csv_path: str,
        img_size: int,
        in_channels: int,
        path_col: str = "path",
        root: Optional[str] = None,
        filter_view_col: Optional[str] = None,
        keep_views: Optional[List[str]] = None,
        preproc: str = "none",
    ):
        df = pd.read_csv(csv_path)

        if path_col not in df.columns:
            raise ValueError(f"Missing column '{path_col}' in {csv_path}. Columns: {list(df.columns)}")

        df = df.dropna(subset=[path_col]).copy()
        df[path_col] = df[path_col].astype(str)

        # Optional view filtering (e.g., CheXpert "view_group" in {"frontal","lateral"}).
        if filter_view_col and keep_views:
            if filter_view_col not in df.columns:
                raise ValueError(f"--filter-view-col '{filter_view_col}' not found in {csv_path}")
            norm = df[filter_view_col].astype(str).str.lower().str.strip()
            keep = set([v.lower().strip() for v in keep_views])
            df = df[norm.isin(keep)].copy()

        paths = df[path_col].tolist()

        # Optional prefix root if paths are relative
        if root is not None:
            rootp = Path(root)
            paths = [str((rootp / p).resolve()) if not str(p).startswith("/") else p for p in paths]

        self.paths = paths
        self.y = df["effusion"].astype(int).to_numpy()
        #self.v = (df["view_group"] == "lateral").astype(int).to_numpy()
        self.v = (df["view_group"].astype(str).str.lower() == "right").astype(int).to_numpy()
        self.img_size = int(img_size)
        self.in_channels = int(in_channels)
        self.preproc = str(preproc)

    def __len__(self) -> int:
        return len(self.paths)

    #def __getitem__(self, i: int) -> torch.Tensor:
    def __getitem__(self, i:int) -> Any:
        x = load_img(self.paths[i], self.img_size, self.in_channels)
        x = apply_preproc(x, self.preproc, self.img_size, self.in_channels)
        return x, int(self.y[i]), int(self.v[i])


# ----------------------------
# Model
# ----------------------------
class VanillaEncoder(nn.Module):
    def __init__(self, in_channels: int = 1, z_dim: int = 48, use_layernorm: bool = False):
        super().__init__()
        self.z_dim = int(z_dim)

        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, 4, 2, 1), nn.ReLU(True),
            nn.Conv2d(32, 64, 4, 2, 1), nn.ReLU(True),
            nn.Conv2d(64, 128, 4, 2, 1), nn.ReLU(True),
            nn.Conv2d(128, 256, 4, 2, 1), nn.ReLU(True),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(256, self.z_dim)

        self.use_layernorm = bool(use_layernorm)
        if self.use_layernorm:
            self.ln = nn.LayerNorm(self.z_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.pool(self.conv(x)).flatten(1)
        z = self.fc(h)
        if self.use_layernorm:
            z = self.ln(z)
        return z


class Decoder(nn.Module):
    def __init__(self, out_channels: int = 1, z_dim: int = 48, img_size: int = 224):
        super().__init__()
        if img_size != 224:
            raise ValueError(
                "Decoder is hardcoded for img_size=224 (14x14 after 4 downsamples). "
                "Keep --img-size 224 for now, or ask me to make this size-agnostic."
            )

        self.fc = nn.Sequential(nn.Linear(z_dim, 256 * 14 * 14), nn.ReLU(True))
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, 2, 1), nn.ReLU(True),
            nn.ConvTranspose2d(128,  64, 4, 2, 1), nn.ReLU(True),
            nn.ConvTranspose2d( 64,  32, 4, 2, 1), nn.ReLU(True),
            nn.ConvTranspose2d( 32,  16, 4, 2, 1), nn.ReLU(True),
            nn.Conv2d(16, out_channels, 3, 1, 1),
            nn.Sigmoid()
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.fc(z).view(-1, 256, 14, 14)
        return self.deconv(h)


# ----------------------------
# Checkpointing
# ----------------------------
def save_ckpt(path: Path,
              state: Dict[str, Any],
              opt: torch.optim.Optimizer,
              epoch: int,
              step: int,
              metrics: Dict[str, Any]) -> None:
    payload = {"state": state, "opt": opt.state_dict(), "epoch": epoch, "step": step, "metrics": metrics}
    torch.save(payload, str(path))


# ----------------------------
# Train
# ----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv-recon", required=True, help="CSV with at least a path column")
    ap.add_argument("--out", required=True, help="Output run directory")

    ap.add_argument("--path-col", type=str, default="path")
    ap.add_argument("--root", type=str, default=None, help="Optional root to prefix to relative paths")

    ap.add_argument("--filter-view-col", type=str, default=None, help="Optional string column for filtering (e.g., view_group)")
    ap.add_argument("--keep-views", type=str, default=None,
                    help="Comma-separated list of allowed values for filter-view-col, e.g. 'frontal,lateral'")

    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--in-channels", type=int, default=1, choices=[1, 3])
    ap.add_argument("--z-dim", type=int, default=48)
    ap.add_argument("--use-layernorm", action="store_true")

    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--steps-per-epoch", type=int, default=200)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-3)

    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")

    ap.add_argument(
        "--preproc",
        type=str,
        default="none",
        choices=["none", "center_crop_90", "border_crop_10", "clahe", "gamma_0p7", "down_up_112"],
        help="Input preprocessing baseline (requires preproc.py on PYTHONPATH)"
    )

    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ckpt = out / "checkpoints"
    ckpt.mkdir(exist_ok=True)

    with open(out / "config.json", "w") as f:
        json.dump(vars(args), f, indent=2)

    keep_views = None
    if args.keep_views is not None:
        keep_views = [v.strip() for v in args.keep_views.split(",") if v.strip()]

    ds = ReconCSVDataset(
        csv_path=args.csv_recon,
        img_size=args.img_size,
        in_channels=args.in_channels,
        path_col=args.path_col,
        root=args.root,
        filter_view_col=args.filter_view_col,
        keep_views=keep_views,
        preproc=args.preproc,
    )

    dl = DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=0, drop_last=True)

    enc = VanillaEncoder(in_channels=args.in_channels, z_dim=args.z_dim, use_layernorm=args.use_layernorm).to(device)
    dec = Decoder(out_channels=args.in_channels, z_dim=args.z_dim, img_size=args.img_size).to(device)

    mse = nn.MSELoss()
    opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=args.lr)

    latest_path = ckpt / "latest_recon.pt"
    best_path   = ckpt / "best_recon.pt"
    recon_path  = ckpt / "recon.pt"

    best_recon = float("inf")
    global_step = 0

    for ep in range(1, args.epochs + 1):
        enc.train()
        dec.train()
        t0 = time.time()
        recon_sum = 0.0
        n = 0

        it = iter(dl)
        for _ in range(args.steps_per_epoch):
            try:
                x, _, _ = next(it)
            except StopIteration:
                it = iter(dl)
                x, _, _ = next(it)

            x = x.to(device)
            z = enc(x)
            xhat = dec(z)

            Lr = mse(xhat, x)

            opt.zero_grad(set_to_none=True)
            Lr.backward()
            opt.step()

            recon_sum += float(Lr.item())
            n += 1
            global_step += 1

        recon_mean = recon_sum / max(n, 1)
        dt = time.time() - t0

        metrics = {"recon": recon_mean, "epoch_time_s": dt}
        print(f"[ep {ep:03d}/{args.epochs}] recon={recon_mean:.6f} time={dt:.1f}s")

        state = {"enc": enc.state_dict(), "dec": dec.state_dict()}
        save_ckpt(latest_path, state, opt, ep, global_step, metrics)

        if recon_mean < best_recon:
            best_recon = recon_mean
            save_ckpt(best_path, state, opt, ep, global_step, {"best_recon": best_recon})

    # final snapshot
    state = {"enc": enc.state_dict(), "dec": dec.state_dict()}
    save_ckpt(recon_path, state, opt, args.epochs, global_step, {"best_recon": best_recon})
    print(f"Done. best_recon={best_recon:.6f}")
    print(f"Saved to: {out}")


if __name__ == "__main__":
    main()
