#!/usr/bin/env python3
"""
Evaluate baseline (single-latent) representations

Evaluates a single latent space z with linear probes for the task label and
optional view/domain label, plus geometry metrics.

Expected per-split directory:
  <split_dir>/z.npy     (or z_full.npy as fallback)
  <split_dir>/y.npy     binary task labels {0, 1}
  <split_dir>/view.npy  domain labels {0, 1}  (optional, skip with --no-view)

Outputs written to <out_dir>/:
  eval_single.json
  eval_single_table.csv

Example:
  python baselines/evaluate.py \\
    --train-dir runs/baselines/vanilla_ae/latents/train \\
    --val-dir   runs/baselines/vanilla_ae/latents/val \\
    --test-dir  runs/baselines/vanilla_ae/latents/test \\
    --out-dir   runs/baselines/vanilla_ae/eval
"""

import argparse
import csv
import json
from pathlib import Path
import sys

# Allow importing metrics from parent directory
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from metrics.class_distance import (
    fisher_ratio, mahalanobis_distance, centroid_gap, silhouette_label_score,
)

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------------------------
# IO
# ---------------------------------------------------------------------------
def load_split(dir_path: str, z_name: str = "z.npy",
               view_name: str = "view.npy", load_view: bool = True) -> dict:
    p = Path(dir_path)
    z_path = p / z_name
    if not z_path.exists():
        z_path = p / "z_full.npy"
        if not z_path.exists():
            raise FileNotFoundError(f"Missing {p/'z.npy'} (or {p/'z_full.npy'})")

    z = np.load(z_path)
    y = np.load(p / "y.npy").astype(np.int64)
    out = {"z": z, "y": y, "z_path": str(z_path)}

    if load_view:
        v_path = p / view_name
        if not v_path.exists():
            raise FileNotFoundError(f"Missing {v_path}")
        v = np.load(v_path).astype(np.int64)
        assert z.shape[0] == y.shape[0] == v.shape[0]
        out["view"] = v
    else:
        assert z.shape[0] == y.shape[0]

    return out


# ---------------------------------------------------------------------------
# Probes
# ---------------------------------------------------------------------------
def safe_auc(y_true, y_score) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def fit_probe(X, y, C: float = 1.0, penalty: str = "l2",
              solver=None, max_iter: int = 5000) -> Pipeline:
    if solver is None:
        solver = "liblinear" if penalty == "l1" else "lbfgs"
    clf = Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(C=C, penalty=penalty, solver=solver,
                                  max_iter=max_iter)),
    ])
    clf.fit(X, y)
    return clf


def predict_proba_binary(clf: Pipeline, X) -> np.ndarray:
    return clf.predict_proba(X)[:, 1]


def oof_auc(X, y, C: float = 1.0, penalty: str = "l2", solver=None,
            folds: int = 5, seed: int = 0) -> float:
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    aucs = []
    for tr, te in skf.split(X, y.astype(int)):
        clf = fit_probe(X[tr], y[tr], C=C, penalty=penalty, solver=solver)
        aucs.append(safe_auc(y[te], predict_proba_binary(clf, X[te])))
    return float(np.nanmean(aucs))


def within_group_auc(y, score, group, group_value):
    mask = (group == group_value)
    return safe_auc(y[mask], score[mask]), int(mask.sum())


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Evaluate single-latent baseline")
    ap.add_argument("--train-dir", required=True)
    ap.add_argument("--val-dir",   required=True)
    ap.add_argument("--test-dir",  required=True)
    ap.add_argument("--out-dir",   required=True)

    ap.add_argument("--z-name",    type=str, default="z.npy",
                    help="Latent filename inside each split dir")
    ap.add_argument("--view-name", type=str, default="view.npy")
    ap.add_argument("--no-view",   action="store_true",
                    help="Skip view probe evaluation")
    ap.add_argument("--C",       type=float, default=1.0)
    ap.add_argument("--penalty", choices=["l2", "l1"], default="l2")
    ap.add_argument("--solver",  type=str, default="",
                    help="Override sklearn solver (optional)")
    ap.add_argument("--oof-folds", type=int, default=5)
    ap.add_argument("--oof-seed",  type=int, default=0)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    solver = args.solver.strip() or None

    load_view = not args.no_view
    train = load_split(args.train_dir, args.z_name, args.view_name, load_view)
    val   = load_split(args.val_dir,   args.z_name, args.view_name, load_view)
    test  = load_split(args.test_dir,  args.z_name, args.view_name, load_view)

    eff_probe  = fit_probe(train["z"], train["y"], C=args.C,
                           penalty=args.penalty, solver=solver)
    view_probe = None
    if load_view and len(np.unique(train.get("view", []))) >= 2:
        view_probe = fit_probe(train["z"], train["view"], C=args.C,
                               penalty=args.penalty, solver=solver)
    elif load_view:
        print("[warn] Training view is constant; skipping view probe.")

    def eval_split(split: dict) -> dict:
        eff_score = predict_proba_binary(eff_probe, split["z"])
        out = {
            "n": int(split["y"].shape[0]),
            "z_path": split["z_path"],
            "eff_auc": safe_auc(split["y"], eff_score),
            "eff_oof_auc": oof_auc(split["z"], split["y"], C=args.C,
                                   penalty=args.penalty, solver=solver,
                                   folds=args.oof_folds, seed=args.oof_seed),
        }
        if view_probe is not None and "view" in split:
            view_score = predict_proba_binary(view_probe, split["z"])
            out.update({
                "view_auc": safe_auc(split["view"], view_score),
                "view_acc": float(accuracy_score(
                    split["view"], (view_score >= 0.5).astype(int))),
                "view_oof_auc": oof_auc(split["z"], split["view"],
                                        C=args.C, penalty=args.penalty,
                                        solver=solver, folds=args.oof_folds,
                                        seed=args.oof_seed),
                "eff_auc_within_group0": within_group_auc(
                    split["y"], eff_score, split["view"], 0)[0],
                "eff_auc_within_group1": within_group_auc(
                    split["y"], eff_score, split["view"], 1)[0],
                "n_group0": within_group_auc(
                    split["y"], eff_score, split["view"], 0)[1],
                "n_group1": within_group_auc(
                    split["y"], eff_score, split["view"], 1)[1],
            })
        out.update({
            "dist_fisher":     fisher_ratio(split["z"], split["y"]),
            "dist_mahal":      mahalanobis_distance(split["z"], split["y"]),
            "dist_gap":        centroid_gap(split["z"], split["y"]),
            "dist_silhouette": silhouette_label_score(split["z"], split["y"]),
        })
        return out

    results = {
        "train": eval_split(train),
        "val":   eval_split(val),
        "test":  eval_split(test),
    }

    print("\n=== Effusion AUC ===")
    for sp in ["train", "val", "test"]:
        r = results[sp]
        print(f"{sp:5s} | eff_auc={r['eff_auc']:.4f}  eff_oof_auc={r['eff_oof_auc']:.4f}")

    if view_probe is not None:
        print("\n=== View AUC (val / test) ===")
        for sp in ["val", "test"]:
            r = results[sp]
            print(f"{sp:5s} | view_auc={r.get('view_auc', float('nan')):.4f}  "
                  f"acc={r.get('view_acc', float('nan')):.4f}")

    json_path = out_dir / "eval_single.json"
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nWrote: {json_path}")

    metrics = ["eff_auc", "eff_oof_auc",
               "dist_fisher", "dist_mahal", "dist_gap", "dist_silhouette"]
    if view_probe is not None:
        metrics += ["view_auc", "view_acc", "view_oof_auc",
                    "eff_auc_within_group0", "eff_auc_within_group1"]

    csv_path = out_dir / "eval_single_table.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["metric", "train", "val", "test"])
        w.writeheader()
        for m in metrics:
            w.writerow({"metric": m,
                        "train": results["train"].get(m, np.nan),
                        "val":   results["val"].get(m, np.nan),
                        "test":  results["test"].get(m, np.nan)})
    print(f"Wrote: {csv_path}")


if __name__ == "__main__":
    main()
