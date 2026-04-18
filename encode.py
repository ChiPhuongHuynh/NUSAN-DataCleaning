#!/usr/bin/env python3
"""
Encode split latents

Runs a trained SpatialSplitEncoder over a CSV-defined dataset and saves the
resulting latent arrays to disk for downstream evaluation.

Outputs written to <out>/:
  z_sig.npy       [N, Csig]  — signal latents (GAP of zsig_map)
  z_nui.npy       [N, Cnui]  — nuisance latents (GAP of znui_map)
  z_full.npy      [N, Csig+Cnui]  — concatenated
  y.npy           [N]        — binary labels
  view.npy        [N]        — view/domain labels (0/1)
  z_full_zero.npy [N, Csig+Cnui]  — z_sig || 0 (optional, --save-zero-nui)
  z_sig_map.npy   [N, Csig, 14, 14] (optional, --also-save-maps)
  z_nui_map.npy   [N, Cnui, 14, 14] (optional, --also-save-maps)

Example:
  python encode.py \\
    --ckpt runs/my_run/checkpoints/best_carve.pt \\
    --csv  splits/val.csv \\
    --out  runs/my_run/latents/val \\
    --c-sig 32 --c-nui 16 --use-norm --in-channels 1
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from train import SpatialSplitEncoder, CSVDataset


def main():
    ap = argparse.ArgumentParser(description="Encode split latents from a trained model")
    ap.add_argument("--ckpt",        required=True, help="Path to checkpoint (.pt)")
    ap.add_argument("--csv",         required=True, help="CSV file defining the dataset")
    ap.add_argument("--out",         required=True, help="Output directory for .npy files")

    ap.add_argument("--img-size",    type=int, default=224)
    ap.add_argument("--in-channels", type=int, default=1, choices=[1, 3])
    ap.add_argument("--label-col",   type=str, default="effusion")
    ap.add_argument("--view-col",    type=str, default="view_group")

    ap.add_argument("--c-sig",    type=int, default=32)
    ap.add_argument("--c-nui",    type=int, default=16)
    ap.add_argument("--use-norm", action="store_true")

    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--max-n",      type=int, default=0,
                    help="Subsample to this many examples (0 = all)")

    ap.add_argument("--save-zero-nui", action="store_true",
                    help="Also save z_full_zero.npy = [z_sig, 0*z_nui]")
    ap.add_argument("--also-save-maps", action="store_true",
                    help="Also save 4-D spatial maps (z_sig_map.npy, z_nui_map.npy)")

    args = ap.parse_args()
    if args.img_size != 224:
        raise ValueError("This encoder assumes img_size=224 (→ 14×14 after 4 downsamples).")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")

    ds = CSVDataset(args.csv, args.img_size, args.in_channels,
                    label_col=args.label_col, view_col=args.view_col)

    if args.max_n and args.max_n < len(ds):
        rng = np.random.RandomState(0)
        idx = rng.choice(len(ds), size=args.max_n, replace=False)
        ds.paths = [ds.paths[i] for i in idx]
        ds.y = ds.y[idx]
        ds.v = ds.v[idx]

    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    enc = SpatialSplitEncoder(args.in_channels, args.c_sig, args.c_nui,
                              use_norm=args.use_norm).to(device).eval()

    ck = torch.load(args.ckpt, map_location="cpu")
    sd = ck.get("state", ck.get("model", ck))
    if not (isinstance(sd, dict) and "enc" in sd):
        raise RuntimeError("Could not find state['enc'] in checkpoint.")
    enc.load_state_dict(sd["enc"], strict=True)

    Zs, Zn, Ys, Vs = [], [], [], []
    Zs_map, Zn_map = [], []
    Zfull0 = []

    with torch.no_grad():
        for x, y, v in dl:
            zsig_map, znui_map = enc(x.to(device))
            zsig = zsig_map.mean(dim=(2, 3)).cpu().numpy()
            znui = znui_map.mean(dim=(2, 3)).cpu().numpy()

            Zs.append(zsig); Zn.append(znui)
            Ys.append(np.asarray(y)); Vs.append(np.asarray(v))

            if args.save_zero_nui:
                Zfull0.append(np.concatenate([zsig, np.zeros_like(znui)], axis=1))
            if args.also_save_maps:
                Zs_map.append(zsig_map.cpu().numpy())
                Zn_map.append(znui_map.cpu().numpy())

    z_sig  = np.concatenate(Zs)
    z_nui  = np.concatenate(Zn)
    z_full = np.concatenate([z_sig, z_nui], axis=1)
    y      = np.concatenate(Ys).astype(np.int64)
    v      = np.concatenate(Vs).astype(np.int64)

    np.save(out / "z_sig.npy",  z_sig)
    np.save(out / "z_nui.npy",  z_nui)
    np.save(out / "z_full.npy", z_full)
    np.save(out / "y.npy",      y)
    np.save(out / "view.npy",   v)

    if args.save_zero_nui:
        np.save(out / "z_full_zero.npy", np.concatenate(Zfull0))

    if args.also_save_maps:
        z_sig_map = np.concatenate(Zs_map)
        z_nui_map = np.concatenate(Zn_map)
        np.save(out / "z_sig_map.npy", z_sig_map)
        np.save(out / "z_nui_map.npy", z_nui_map)
        if args.save_zero_nui:
            z_nui0_map = np.zeros_like(z_nui_map)
            np.save(out / "z_nui0_map.npy", z_nui0_map)
            np.save(out / "z_full_zero_map.npy",
                    np.concatenate([z_sig_map, z_nui0_map], axis=1))

    print(f"Wrote to {out}")
    print(f"  z_sig={z_sig.shape}  z_nui={z_nui.shape}  z_full={z_full.shape}")
    if args.also_save_maps:
        print(f"  z_sig_map={z_sig_map.shape}  z_nui_map={z_nui_map.shape}")


if __name__ == "__main__":
    main()
