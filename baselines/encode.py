#!/usr/bin/env python3
"""
Encode baseline latents

Encodes a dataset with a trained single-latent baseline model and saves the
latent array for downstream evaluation.

Supports vanilla AE, bottleneck AE, and beta-VAE encoders.
For beta-VAE the mean (mu) is saved as the latent representation.

Outputs written to <out>/:
  z.npy       [N, z_dim]  — latent vectors (or mu for beta-VAE)
  y.npy       [N]         — binary labels
  view.npy    [N]         — view/domain labels (0/1)

Example:
  python baselines/encode.py \\
    --ckpt runs/baselines/vanilla_ae/checkpoints/best_recon.pt \\
    --csv  splits/val.csv \\
    --out  runs/baselines/vanilla_ae/latents/val \\
    --z-dim 48 --encoder-type vanilla --in-channels 1
"""

import argparse
from pathlib import Path
import sys

# Allow importing CSVDataset from parent directory
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from train import CSVDataset

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


# ---------------------------------------------------------------------------
# Encoder architectures (must match what was used during training)
# ---------------------------------------------------------------------------
class VanillaEncoder(nn.Module):
    """Encoder shared by vanilla AE and bottleneck AE."""
    def __init__(self, in_channels: int = 1, z_dim: int = 48,
                 use_layernorm: bool = False):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, 4, 2, 1), nn.ReLU(True),
            nn.Conv2d(32, 64, 4, 2, 1), nn.ReLU(True),
            nn.Conv2d(64, 128, 4, 2, 1), nn.ReLU(True),
            nn.Conv2d(128, 256, 4, 2, 1), nn.ReLU(True),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(256, int(z_dim))
        self.ln = nn.LayerNorm(int(z_dim)) if use_layernorm else None

    def forward(self, x):
        z = self.fc(self.pool(self.conv(x)).flatten(1))
        return self.ln(z) if self.ln is not None else z


class BetaVAEEncoder(nn.Module):
    """Returns (mu, logvar); caller should cache mu."""
    def __init__(self, in_channels: int = 1, z_dim: int = 48,
                 use_layernorm: bool = False):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, 4, 2, 1), nn.ReLU(True),
            nn.Conv2d(32, 64, 4, 2, 1), nn.ReLU(True),
            nn.Conv2d(64, 128, 4, 2, 1), nn.ReLU(True),
            nn.Conv2d(128, 256, 4, 2, 1), nn.ReLU(True),
        )
        self.pool   = nn.AdaptiveAvgPool2d((1, 1))
        self.fc_mu  = nn.Linear(256, int(z_dim))
        self.fc_lv  = nn.Linear(256, int(z_dim))
        self.ln     = nn.LayerNorm(int(z_dim)) if use_layernorm else None

    def forward(self, x):
        h  = self.pool(self.conv(x)).flatten(1)
        mu = self.fc_mu(h)
        return (self.ln(mu) if self.ln else mu), self.fc_lv(h)


def load_encoder(enc: nn.Module, ckpt_path: str):
    ck    = torch.load(ckpt_path, map_location="cpu")
    state = ck.get("state", ck.get("model", ck))
    if isinstance(state, dict) and "enc" in state:
        sd = state["enc"]
    elif isinstance(state, dict) and any(k.startswith("conv.") for k in state):
        sd = state
    else:
        raise RuntimeError(
            f"Cannot find encoder weights in checkpoint. "
            f"Top-level keys: {list(state.keys())[:10]}")
    enc.load_state_dict(sd, strict=False)
    print(f"[ok] loaded encoder from {ckpt_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Encode baseline latents")
    ap.add_argument("--ckpt",         required=True)
    ap.add_argument("--csv",          required=True)
    ap.add_argument("--out",          required=True)
    ap.add_argument("--img-size",     type=int, default=224)
    ap.add_argument("--in-channels",  type=int, default=1, choices=[1, 3])
    ap.add_argument("--label-col",    type=str, default="effusion")
    ap.add_argument("--view-col",     type=str, default="view_group")
    ap.add_argument("--z-dim",        type=int, default=48)
    ap.add_argument("--batch-size",   type=int, default=64)
    ap.add_argument("--max-n",        type=int, default=0,
                    help="Subsample to this many examples (0 = all)")
    ap.add_argument("--use-layernorm", action="store_true")
    ap.add_argument("--encoder-type", default="vanilla",
                    choices=["vanilla", "bottleneck", "beta_vae"])
    ap.add_argument("--device", type=str, default="cpu")
    args = ap.parse_args()

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    ds = CSVDataset(args.csv, args.img_size, args.in_channels,
                    label_col=args.label_col, view_col=args.view_col)
    if args.max_n and args.max_n < len(ds):
        idx = np.random.RandomState(0).choice(len(ds), size=args.max_n, replace=False)
        ds.paths = [ds.paths[i] for i in idx]
        ds.y = ds.y[idx]; ds.v = ds.v[idx]

    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    is_vae = (args.encoder_type == "beta_vae")
    if is_vae:
        enc = BetaVAEEncoder(args.in_channels, args.z_dim, args.use_layernorm)
    else:
        enc = VanillaEncoder(args.in_channels, args.z_dim, args.use_layernorm)
    enc.to(device).eval()
    load_encoder(enc, args.ckpt)

    Z, Ys, Vs = [], [], []
    with torch.no_grad():
        for x, y, v in dl:
            x = x.to(device)
            out_enc = enc(x)
            z = out_enc[0] if is_vae else out_enc
            Z.append(z.cpu().numpy())
            Ys.append(np.asarray(y)); Vs.append(np.asarray(v))

    z    = np.concatenate(Z)
    y    = np.concatenate(Ys).astype(np.int64)
    view = np.concatenate(Vs).astype(np.int64)

    np.save(out / "z.npy",    z)
    np.save(out / "y.npy",    y)
    np.save(out / "view.npy", view)
    print(f"Wrote to {out}  |  z={z.shape}  y={y.shape}  view={view.shape}")


if __name__ == "__main__":
    main()
