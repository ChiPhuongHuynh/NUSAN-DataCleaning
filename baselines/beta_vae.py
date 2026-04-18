#!/usr/bin/env python3
"""
train_beta_vae_any.py

β-VAE baseline (dataset-agnostic):
- CSV must contain column: path   (others optional / ignored)
- Supports in_channels=1 (grayscale) or 3 (RGB)
- Encoder: conv -> GAP -> Linear -> (mu, logvar)
- Decoder: fc -> convtranspose decoder (assumes img_size=224 -> 14x14 after 4 downsamples)
- Loss: MSE(xhat,x) + beta * KL(q(z|x)||N(0,I))
- Saves checkpoints (latest/best by val_recon)

This matches your CheXpert script behavior, but works on HAM/ISIC.
"""

import argparse, json, time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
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
        return torch.from_numpy(arr)[None]                 # [1,H,W]
    else:
        return torch.from_numpy(arr).permute(2, 0, 1)      # [3,H,W]


class AnyImageCSV(Dataset):
    """
    Only requires column: path.
    Returns (x, y, v) placeholders for compatibility with your loops.
    """
    def __init__(self, csv_path: str, img_size: int, in_channels: int,
                 path_col: str = "path", label_col: str = "effusion", domain_col: str = "view_group"):
        df = pd.read_csv(csv_path)
        if path_col not in df.columns:
            raise ValueError(f"Missing column '{path_col}' in {csv_path}")

        df = df.dropna(subset=[path_col]).copy()
        self.paths = df[path_col].astype(str).tolist()

        # optional extras (ignored by VAE training, but keeps signature stable)
        self.y = None
        if label_col in df.columns:
            yy = pd.to_numeric(df[label_col], errors="coerce")
            self.y = yy.fillna(0).astype(int).to_numpy()

        self.v = None
        if domain_col in df.columns:
            vv = df[domain_col].astype(str).str.lower().fillna("")
            #self.v = df[domain_col].astype(str).fillna("").to_numpy()
            self.v = (vv == "right").astype(int).to_numpy()
        else: self.v = None

        self.img_size = int(img_size)
        self.in_channels = int(in_channels)

    def __len__(self): return len(self.paths)

    def __getitem__(self, i):
        x = load_image(self.paths[i], self.img_size, self.in_channels)
        y = int(self.y[i]) if self.y is not None else 0
        #v = self.v[i] if self.v is not None else ""
        v = self.v[i] if self.v is not None else 0
        return x, y, v


# ----------------------------
# Model
# ----------------------------
class VAEEncoder(nn.Module):
    def __init__(self, z_dim=48, in_channels=1, use_layernorm=False):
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
        self.fc = nn.Linear(256, 2 * self.z_dim)  # [mu, logvar]

        self.use_layernorm = bool(use_layernorm)
        if self.use_layernorm:
            self.ln_mu = nn.LayerNorm(self.z_dim)
            self.ln_lv = nn.LayerNorm(self.z_dim)

    def forward(self, x):
        h = self.pool(self.conv(x)).flatten(1)  # [B,256]
        out = self.fc(h)                        # [B,2*z_dim]
        mu, logvar = out[:, :self.z_dim], out[:, self.z_dim:]
        if self.use_layernorm:
            mu = self.ln_mu(mu)
            logvar = self.ln_lv(logvar)
        logvar = torch.clamp(logvar, min=-10.0, max=10.0)
        return mu, logvar


class Decoder(nn.Module):
    def __init__(self, z_dim=48, out_channels=1):
        super().__init__()
        self.z_dim = int(z_dim)
        self.out_channels = int(out_channels)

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


def reparam(mu, logvar):
    std = torch.exp(0.5 * logvar)
    eps = torch.randn_like(std)
    return mu + eps * std


def kl_standard_normal(mu, logvar):
    return 0.5 * torch.sum(torch.exp(logvar) + mu**2 - 1.0 - logvar, dim=1)  # [B]


@torch.no_grad()
def eval_recon_kl(enc, dec, dl, device):
    enc.eval(); dec.eval()
    mse_sum, kl_sum, n = 0.0, 0.0, 0
    for x, _, _ in dl:
        x = x.to(device)
        mu, logvar = enc(x)
        z = mu  # deterministic eval
        xhat = dec(z)
        mse = F.mse_loss(xhat, x, reduction="mean").item()
        kl = kl_standard_normal(mu, logvar).mean().item()
        mse_sum += mse
        kl_sum += kl
        n += 1
    return mse_sum / max(1, n), kl_sum / max(1, n)


def save_ckpt(path, state, opt, epoch, step, metrics):
    payload = {"state": state, "opt": opt.state_dict(), "epoch": epoch, "step": step, "metrics": metrics}
    torch.save(payload, str(path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv-train", required=True)
    ap.add_argument("--csv-val", required=True)
    ap.add_argument("--out", required=True)

    ap.add_argument("--path-col", type=str, default="path")
    ap.add_argument("--label-col", type=str, default="effusion")      # optional / ignored
    ap.add_argument("--domain-col", type=str, default="view_group")   # optional / ignored

    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--in-channels", type=int, default=1, choices=[1, 3])
    ap.add_argument("--z-dim", type=int, default=48)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--use-layernorm", action="store_true")

    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--steps-per-epoch", type=int, default=200)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-3)

    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    if args.img_size != 224:
        raise ValueError("This script assumes img_size=224 (4 downsamples -> 14x14).")

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device(args.device)

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    ckpt = out / "checkpoints"; ckpt.mkdir(exist_ok=True)
    with open(out / "config.json", "w") as f:
        json.dump(vars(args), f, indent=2)

    ds_tr = AnyImageCSV(args.csv_train, args.img_size, args.in_channels,
                        path_col=args.path_col, label_col=args.label_col, domain_col=args.domain_col)
    ds_va = AnyImageCSV(args.csv_val, args.img_size, args.in_channels,
                        path_col=args.path_col, label_col=args.label_col, domain_col=args.domain_col)

    dl_tr = DataLoader(ds_tr, batch_size=args.batch, shuffle=True, num_workers=4, drop_last=True, pin_memory=True)
    dl_va = DataLoader(ds_va, batch_size=args.batch, shuffle=False, num_workers=4, pin_memory=True)

    enc = VAEEncoder(args.z_dim, in_channels=args.in_channels, use_layernorm=args.use_layernorm).to(device)
    dec = Decoder(args.z_dim, out_channels=args.in_channels).to(device)
    opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=args.lr)

    latest_path = ckpt / "latest.pt"
    best_path   = ckpt / "best.pt"

    best_val_recon = float("inf")
    global_step = 0

    for ep in range(1, args.epochs + 1):
        enc.train(); dec.train()
        t0 = time.time()
        recon_sum, kl_sum, total_sum, n = 0.0, 0.0, 0.0, 0

        for step, (x, _, _) in enumerate(dl_tr, start=1):
            if args.steps_per_epoch and step > args.steps_per_epoch:
                break
            global_step += 1

            x = x.to(device)
            mu, logvar = enc(x)
            z = reparam(mu, logvar)
            xhat = dec(z)

            recon = F.mse_loss(xhat, x, reduction="mean")
            kl = kl_standard_normal(mu, logvar).mean()
            loss = recon + args.beta * kl

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(enc.parameters()) + list(dec.parameters()), 5.0)
            opt.step()

            recon_sum += float(recon.item())
            kl_sum += float(kl.item())
            total_sum += float(loss.item())
            n += 1

        train_recon = recon_sum / max(1, n)
        train_kl = kl_sum / max(1, n)
        train_total = total_sum / max(1, n)

        val_recon, val_kl = eval_recon_kl(enc, dec, dl_va, device)
        val_total = val_recon + args.beta * val_kl

        dt = time.time() - t0
        print(
            f"[beta_vae z={args.z_dim} beta={args.beta:g} C={args.in_channels} ep {ep:03d}/{args.epochs}] "
            f"steps={n} time={dt:.1f}s | "
            f"train_recon={train_recon:.4f} train_kl={train_kl:.4f} train_total={train_total:.4f} | "
            f"val_recon={val_recon:.4f} val_kl={val_kl:.4f} val_total={val_total:.4f}"
        )

        state = {
            "enc": enc.state_dict(),
            "dec": dec.state_dict(),
            "z_dim": int(args.z_dim),
            "beta": float(args.beta),
            "in_channels": int(args.in_channels),
            "use_layernorm": bool(args.use_layernorm),
        }
        metrics = {
            "train_recon": train_recon, "train_kl": train_kl, "train_total": train_total,
            "val_recon": val_recon, "val_kl": val_kl, "val_total": val_total,
            "epoch": ep,
        }
        save_ckpt(latest_path, state, opt, ep, global_step, metrics)

        if val_recon < best_val_recon:
            best_val_recon = val_recon
            save_ckpt(best_path, state, opt, ep, global_step, metrics)

        with open(out / "train_log.jsonl", "a") as f:
            f.write(json.dumps(metrics) + "\n")

    print(f"[done] best val_recon={best_val_recon:.4f} ({best_path})")


if __name__ == "__main__":
    main()
