#!/usr/bin/env python3
"""
Bottleneck Autoencoder baseline (reconstruction-only), dataset-agnostic.

CSV requirements:
  - must contain column: path
Optional columns (ignored for training):
  - label_col (default: effusion)
  - domain_col (default: view_group)

Supports grayscale (in_channels=1) or RGB (in_channels=3).

Encoder: conv -> GAP -> fc(z_dim)
Decoder: fc -> deconv (assumes img_size=224 -> 14x14 after 4 downsamples)

Saves checkpoints (latest/best by val recon).
"""

import argparse, json, time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


# ----------------------------
# Data
# ----------------------------
def load_image(path: str, img_size: int, in_channels: int) -> torch.Tensor:
    """
    Returns tensor [C,H,W] float in [0,1]
    """
    with Image.open(path) as im:
        if in_channels == 1:
            im = im.convert("L")
        elif in_channels == 3:
            im = im.convert("RGB")
        else:
            raise ValueError(f"in_channels must be 1 or 3, got {in_channels}")
        im = im.resize((img_size, img_size), resample=Image.BILINEAR)

    arr = np.asarray(im, np.float32) / 255.0
    if in_channels == 1:
        # [H,W] -> [1,H,W]
        return torch.from_numpy(arr)[None]
    else:
        # [H,W,3] -> [3,H,W]
        return torch.from_numpy(arr).permute(2, 0, 1)

"""
class AnyImageCSV(Dataset):
    
    #Only requires column: path
    #Optionally returns y/domain if present (but AE training ignores them).
    
    def __init__(self, csv_path: str, img_size: int, in_channels: int,
                 path_col: str = "path", label_col: str = "effusion", domain_col: str = "view_group"):
        df = pd.read_csv(csv_path)
        if path_col not in df.columns:
            raise ValueError(f"Missing column '{path_col}' in {csv_path}")

        df = df.dropna(subset=[path_col]).copy()
        self.paths = df[path_col].astype(str).tolist()

        # Optional: keep these around for debugging / plotting
        self.has_y = (label_col in df.columns)
        self.has_d = (domain_col in df.columns)

        self.y = None
        if self.has_y:
            yy = pd.to_numeric(df[label_col], errors="coerce")
            self.y = yy.fillna(0).astype(int).to_numpy()

        self.d = None
        if self.has_d:
            self.d = df[domain_col].astype(str).fillna("").to_numpy()

        self.img_size = int(img_size)
        self.in_channels = int(in_channels)

    def __len__(self): return len(self.paths)

    def __getitem__(self, i):
        x = load_image(self.paths[i], self.img_size, self.in_channels)

        # Return placeholders so your training loop can stay the same signature (x, y, v)
        y = int(self.y[i]) if self.y is not None else 0
        v = self.d[i] if self.d is not None else ""
        return x, y, v
"""
class AnyImageCSV(Dataset):
    """
    Requires column: path
    Optionally:
      - label_col (binary 0/1)
      - domain_col (string view indicator)

    Always returns:
      x : Tensor [C,H,W]
      y : int (0/1)
      v : int (0/1)  # normalized domain/view indicator
    """
    def __init__(self, csv_path: str, img_size: int, in_channels: int,
                 path_col: str = "path",
                 label_col: str = "effusion",
                 domain_col: str = "view_group"):

        df = pd.read_csv(csv_path)
        if path_col not in df.columns:
            raise ValueError(f"Missing column '{path_col}' in {csv_path}")

        df = df.dropna(subset=[path_col]).copy()
        self.paths = df[path_col].astype(str).tolist()

        # --------------------
        # Labels (optional)
        # --------------------
        self.y = None
        if label_col in df.columns:
            yy = pd.to_numeric(df[label_col], errors="coerce")
            self.y = yy.fillna(0).astype(int).to_numpy()

        # --------------------
        # Domain / view (normalized to int)
        # --------------------
        self.v = None
        if domain_col in df.columns:
            vc = df[domain_col].astype(str).str.lower().str.strip()

            uniq = set(vc.unique())
            if uniq <= {"frontal", "lateral", "front", "lat", "ap", "pa"}:
                # CheXpert-style
                self.v = vc.isin(["lateral", "lat"]).astype(int).to_numpy()

            elif uniq <= {"left", "right"}:
                # EyePACS-style
                self.v = (vc == "right").astype(int).to_numpy()

            else:
                # single-view or unknown → all zeros
                self.v = np.zeros(len(vc), dtype=np.int64)

        else:
            self.v = np.zeros(len(self.paths), dtype=np.int64)

        self.img_size = int(img_size)
        self.in_channels = int(in_channels)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        x = load_image(self.paths[i], self.img_size, self.in_channels)
        y = int(self.y[i]) if self.y is not None else 0
        v = int(self.v[i]) if self.v is not None else 0
        return x, y, v


# ----------------------------
# Model
# ----------------------------
class BottleneckEncoder(nn.Module):
    def __init__(self, z_dim=16, in_channels=1, use_layernorm=False):
        super().__init__()
        self.z_dim = int(z_dim)
        self.in_channels = int(in_channels)

        self.conv = nn.Sequential(
            nn.Conv2d(self.in_channels, 32, 4, 2, 1), nn.ReLU(True),
            nn.Conv2d(32, 64, 4, 2, 1), nn.ReLU(True),
            nn.Conv2d(64, 128, 4, 2, 1), nn.ReLU(True),
            nn.Conv2d(128, 256, 4, 2, 1), nn.ReLU(True),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(256, self.z_dim)

        self.use_layernorm = bool(use_layernorm)
        self.ln = nn.LayerNorm(self.z_dim) if self.use_layernorm else None

    def forward(self, x):
        h = self.pool(self.conv(x)).flatten(1)   # [B,256]
        z = self.fc(h)                           # [B,z_dim]
        if self.ln is not None:
            z = self.ln(z)
        return z


class Decoder(nn.Module):
    def __init__(self, z_dim=16, out_channels=1):
        super().__init__()
        self.z_dim = int(z_dim)
        self.out_channels = int(out_channels)

        # assumes img_size=224 -> 14x14 after 4 downsamples
        self.fc = nn.Sequential(nn.Linear(self.z_dim, 256 * 14 * 14), nn.ReLU(True))
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, 2, 1), nn.ReLU(True),
            nn.ConvTranspose2d(128,  64, 4, 2, 1), nn.ReLU(True),
            nn.ConvTranspose2d(64,   32, 4, 2, 1), nn.ReLU(True),
            nn.ConvTranspose2d(32,   16, 4, 2, 1), nn.ReLU(True),
            nn.Conv2d(16, self.out_channels, 3, 1, 1),
            nn.Sigmoid()
        )

    def forward(self, z):
        h = self.fc(z).view(-1, 256, 14, 14)
        return self.deconv(h)


def save_ckpt(path: Path, state: dict, opt_state: dict, epoch: int, step: int, metrics: dict):
    payload = {"state": state, "opt": opt_state, "epoch": epoch, "step": step, "metrics": metrics}
    torch.save(payload, str(path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv-train", required=True)
    ap.add_argument("--csv-val", required=True)
    ap.add_argument("--out", required=True)

    ap.add_argument("--path-col", type=str, default="path")
    ap.add_argument("--label-col", type=str, default="effusion")      # optional, ignored
    ap.add_argument("--domain-col", type=str, default="view_group")   # optional, ignored

    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--in-channels", type=int, default=1, choices=[1, 3])
    ap.add_argument("--z-dim", type=int, default=16)
    ap.add_argument("--use-layernorm", action="store_true")

    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--steps-per-epoch", type=int, default=200)
    ap.add_argument("--lr", type=float, default=1e-3)

    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    if args.img_size != 224:
        raise ValueError("This script assumes img_size=224 (4 downsamples -> 14x14).")

    torch.manual_seed(args.seed); np.random.seed(args.seed)

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out / "checkpoints"; ckpt_dir.mkdir(exist_ok=True)
    with open(out / "config.json", "w") as f:
        json.dump(vars(args), f, indent=2)

    device = torch.device(args.device)

    ds_tr = AnyImageCSV(args.csv_train, args.img_size, args.in_channels,
                        path_col=args.path_col, label_col=args.label_col, domain_col=args.domain_col)
    ds_va = AnyImageCSV(args.csv_val, args.img_size, args.in_channels,
                        path_col=args.path_col, label_col=args.label_col, domain_col=args.domain_col)

    dl_tr = DataLoader(ds_tr, batch_size=args.batch, shuffle=True, drop_last=True, num_workers=0)
    dl_va = DataLoader(ds_va, batch_size=args.batch, shuffle=False, num_workers=0)

    enc = BottleneckEncoder(args.z_dim, in_channels=args.in_channels, use_layernorm=args.use_layernorm).to(device)
    dec = Decoder(args.z_dim, out_channels=args.in_channels).to(device)

    mse = nn.MSELoss()
    opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=args.lr)

    latest_path = ckpt_dir / "latest.pt"
    best_path = ckpt_dir / "best.pt"
    best_recon = float("inf")
    global_step = 0

    steps_per_epoch = args.steps_per_epoch

    @torch.no_grad()
    def val_recon():
        enc.eval(); dec.eval()
        losses = []
        for x, _, _ in dl_va:
            x = x.to(device)
            xhat = dec(enc(x))
            losses.append(float(mse(xhat, x).item()))
        return float(np.mean(losses)) if losses else float("nan")

    for ep in range(1, args.epochs + 1):
        enc.train(); dec.train()
        t0 = time.time()
        running = []

        for step, (x, _, _) in enumerate(dl_tr, start=1):
            if steps_per_epoch and step > steps_per_epoch:
                break
            global_step += 1
            x = x.to(device)

            xhat = dec(enc(x))
            L = mse(xhat, x)

            opt.zero_grad(set_to_none=True)
            L.backward()
            torch.nn.utils.clip_grad_norm_(list(enc.parameters()) + list(dec.parameters()), 5.0)
            opt.step()

            running.append(float(L.item()))

        train_recon = float(np.mean(running)) if running else float("nan")
        val_recon_loss = val_recon()
        dt = time.time() - t0

        print(f"[bottleneck_ae z={args.z_dim} C={args.in_channels} ep {ep:03d}/{args.epochs}] "
              f"steps={len(running)} time={dt:.1f}s | train_recon={train_recon:.4f} val_recon={val_recon_loss:.4f}")

        state = {
            "enc": enc.state_dict(),
            "dec": dec.state_dict(),
            "z_dim": args.z_dim,
            "in_channels": args.in_channels,
            "use_layernorm": bool(args.use_layernorm),
        }
        metrics = {"train_recon": train_recon, "val_recon": val_recon_loss, "epoch": ep}
        save_ckpt(latest_path, state, {"opt": opt.state_dict()}, ep, global_step, metrics)

        if val_recon_loss < best_recon:
            best_recon = val_recon_loss
            save_ckpt(best_path, state, {"opt": opt.state_dict()}, ep, global_step, metrics)

    print(f"[done] best val_recon={best_recon:.4f} ({best_path})")


if __name__ == "__main__":
    main()
