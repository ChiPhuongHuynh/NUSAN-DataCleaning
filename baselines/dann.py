#!/usr/bin/env python3
"""
train_dann_light.py

Lightweight DANN baseline for CheXpert:
- Domain = view_group (frontal=0, lateral=1)
- Task   = effusion (0/1)

Model:
  z = encoder(x)                      # shared feature
  y_hat = eff_head(z)                 # BCE
  d_hat = dom_head(GRL(z))            # CE

Loss:
  L = L_task + lambda_dom(t) * L_dom
  lambda_dom ramps 0 -> lambda_dom_max over first adv_ramp_frac of training.

Checkpoints:
  checkpoints/latest.pt
  checkpoints/best.pt  (max val_auc)

Logs:
  train_log.jsonl
"""

import argparse, json, time, math
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import roc_auc_score


# ----------------------------
# GRL
# ----------------------------
class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambd: float):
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


# ----------------------------
# Data
# ----------------------------
def load_gray(path: str, img_size: int):
    with Image.open(path) as im:
        im = im.convert("L").resize((img_size, img_size), resample=Image.BILINEAR)
    x = np.asarray(im, np.float32) / 255.0
    return torch.from_numpy(x)[None]  # [1,H,W]

class CheXpertCSV(Dataset):
    """
    Requires columns: path, effusion, view_group
    view_group: frontal/lateral -> d in {0,1}
    effusion: {0,1}
    """
    def __init__(self, csv_path: str, img_size: int):
        df = pd.read_csv(csv_path)
        for col in ["path", "effusion", "view_group"]:
            if col not in df.columns:
                raise ValueError(f"Missing column '{col}' in {csv_path}")

        df = df.dropna(subset=["path", "effusion", "view_group"]).copy()
        df["view_group"] = df["view_group"].astype(str).str.lower().str.strip()
        df = df[df["view_group"].isin(["frontal", "lateral"])].copy()

        df["effusion"] = pd.to_numeric(df["effusion"], errors="coerce")
        df = df.dropna(subset=["effusion"]).copy()
        df["effusion"] = (df["effusion"] == 1).astype(int)

        self.paths = df["path"].astype(str).tolist()
        self.y = df["effusion"].astype(int).to_numpy()
        self.d = (df["view_group"] == "lateral").astype(int).to_numpy()
        self.img_size = int(img_size)

    def __len__(self): return len(self.paths)

    def __getitem__(self, i):
        x = load_gray(self.paths[i], self.img_size)
        y = int(self.y[i])
        d = int(self.d[i])
        return x, y, d


# ----------------------------
# Model
# ----------------------------
class Encoder(nn.Module):
    """
    Matches your AE conv backbone: conv -> GAP -> Linear -> z
    """
    def __init__(self, z_dim: int = 48, use_layernorm: bool = False):
        super().__init__()
        self.z_dim = int(z_dim)
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 4, 2, 1), nn.ReLU(True),
            nn.Conv2d(32, 64, 4, 2, 1), nn.ReLU(True),
            nn.Conv2d(64, 128, 4, 2, 1), nn.ReLU(True),
            nn.Conv2d(128, 256, 4, 2, 1), nn.ReLU(True),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(256, self.z_dim)
        self.use_layernorm = bool(use_layernorm)
        if self.use_layernorm:
            self.ln = nn.LayerNorm(self.z_dim)

    def forward(self, x):
        h = self.pool(self.conv(x)).flatten(1)
        z = self.fc(h)
        if self.use_layernorm:
            z = self.ln(z)
        return z

class LinearHead(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.fc = nn.Linear(in_dim, out_dim)
    def forward(self, x):
        return self.fc(x)


# ----------------------------
# Helpers
# ----------------------------
def linear_ramp(step: int, ramp_steps: int, max_val: float) -> float:
    if ramp_steps <= 0:
        return max_val
    t = min(1.0, max(0.0, step / float(ramp_steps)))
    return max_val * t

@torch.no_grad()
def eval_val_auc(enc, eff_head, dl_val, device):
    enc.eval(); eff_head.eval()
    ys, ps = [], []
    for x, y, _d in dl_val:
        x = x.to(device)
        y = y.to(device).float().view(-1)
        z = enc(x)
        logit = eff_head(z).view(-1)
        p = torch.sigmoid(logit).cpu().numpy()
        ys.append(y.cpu().numpy()); ps.append(p)
    ys = np.concatenate(ys); ps = np.concatenate(ps)
    return float(roc_auc_score(ys, ps))

@torch.no_grad()
def eval_domain_acc(enc, dom_head, dl_val, device):
    enc.eval(); dom_head.eval()
    correct, total = 0, 0
    for x, _y, d in dl_val:
        x = x.to(device)
        d = d.to(device).long().view(-1)
        z = enc(x)
        logits = dom_head(z)
        pred = logits.argmax(dim=1)
        correct += int((pred == d).sum().item())
        total += int(d.numel())
    return correct / max(1, total)

def save_ckpt(path: Path, state: dict, opt_state: dict, epoch: int, step: int, metrics: dict):
    payload = {"state": state, "opt": opt_state, "epoch": epoch, "step": step, "metrics": metrics}
    torch.save(payload, str(path))


# ----------------------------
# Main
# ----------------------------
def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--csv-train", required=True)
    ap.add_argument("--csv-val", required=True)
    ap.add_argument("--out", required=True)

    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--z-dim", type=int, default=48)
    ap.add_argument("--use-layernorm", action="store_true")

    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--steps-per-epoch", type=int, default=200)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-3)

    # DANN knobs (keep minimal)
    ap.add_argument("--lambda-dom", type=float, default=0.1, help="max domain loss weight")
    ap.add_argument("--adv-ramp-frac", type=float, default=0.3, help="fraction of steps to ramp lambda-dom 0->max")
    ap.add_argument("--grl-lambda", type=float, default=1.0, help="GRL strength (usually keep 1.0)")

    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")

    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device(args.device)

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    ckpt = out / "checkpoints"; ckpt.mkdir(exist_ok=True)
    with open(out / "config.json", "w") as f:
        json.dump(vars(args), f, indent=2)

    ds_tr = CheXpertCSV(args.csv_train, args.img_size)
    ds_va = CheXpertCSV(args.csv_val, args.img_size)
    dl_tr = DataLoader(ds_tr, batch_size=args.batch, shuffle=True, num_workers=0, drop_last=True)
    dl_va = DataLoader(ds_va, batch_size=args.batch, shuffle=False, num_workers=0)

    enc = Encoder(args.z_dim, use_layernorm=args.use_layernorm).to(device)
    eff_head = LinearHead(args.z_dim, 1).to(device)
    dom_head = LinearHead(args.z_dim, 2).to(device)
    grl = GRL(args.grl_lambda)

    opt = torch.optim.Adam(list(enc.parameters()) + list(eff_head.parameters()) + list(dom_head.parameters()), lr=args.lr)

    bce = nn.BCEWithLogitsLoss()
    ce  = nn.CrossEntropyLoss()

    latest_path = ckpt / "latest.pt"
    best_path   = ckpt / "best.pt"
    best_val_auc = -1e18
    global_step = 0

    total_steps = max(1, args.epochs * args.steps_per_epoch)
    ramp_steps = int(args.adv_ramp_frac * total_steps)

    for ep in range(1, args.epochs + 1):
        enc.train(); eff_head.train(); dom_head.train()
        t0 = time.time()
        sums = dict(task=0.0, dom=0.0, total=0.0, lam=0.0)
        n = 0

        for step, (x, y, d) in enumerate(dl_tr, start=1):
            if args.steps_per_epoch and step > args.steps_per_epoch:
                break
            global_step += 1

            x = x.to(device)
            y = y.to(device).float().view(-1)
            d = d.to(device).long().view(-1)

            z = enc(x)

            # task
            logit_y = eff_head(z).view(-1)
            L_task = bce(logit_y, y)

            # domain (with GRL)
            lam = linear_ramp(global_step, ramp_steps, args.lambda_dom)
            logits_d = dom_head(grl(z))
            L_dom = ce(logits_d, d)

            L = L_task + lam * L_dom

            opt.zero_grad(set_to_none=True)
            L.backward()
            torch.nn.utils.clip_grad_norm_(list(enc.parameters()) + list(eff_head.parameters()) + list(dom_head.parameters()), 5.0)
            opt.step()

            sums["task"] += float(L_task.item())
            sums["dom"]  += float(L_dom.item())
            sums["total"] += float(L.item())
            sums["lam"] += float(lam)
            n += 1

        for k in sums:
            sums[k] /= max(1, n)

        val_auc = eval_val_auc(enc, eff_head, dl_va, device)
        val_dom_acc = eval_domain_acc(enc, dom_head, dl_va, device)

        dt = time.time() - t0
        print(
            f"[dann ep {ep:03d}/{args.epochs}] steps={n} time={dt:.1f}s | "
            f"train_task={sums['task']:.4f} train_dom={sums['dom']:.4f} lam={sums['lam']:.4f} train_total={sums['total']:.4f} | "
            f"val_auc={val_auc:.4f} val_dom_acc={val_dom_acc:.4f}"
        )

        state = {
            "enc": enc.state_dict(),
            "eff_head": eff_head.state_dict(),
            "dom_head": dom_head.state_dict(),
            "z_dim": int(args.z_dim),
            "grl_lambda": float(args.grl_lambda),
        }
        metrics = {"train": sums, "val_auc": val_auc, "val_dom_acc": val_dom_acc, "epoch": ep}
        save_ckpt(latest_path, state, opt.state_dict(), ep, global_step, metrics)

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            save_ckpt(best_path, state, opt.state_dict(), ep, global_step, metrics)

        with open(out / "train_log.jsonl", "a") as f:
            f.write(json.dumps(metrics) + "\n")

    print(f"[done] best val_auc={best_val_auc:.4f} ({best_path})")

if __name__ == "__main__":
    main()
