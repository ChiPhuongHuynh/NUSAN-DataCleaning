#!/usr/bin/env python3
"""
evaluate_split_latents_probes.py

Evaluate cached split-latent representations with linear probes + nuisance stress tests.

Expected per-split directory (train/val/test):
  z_sig.npy, z_nui.npy, z_full.npy, y.npy
Optional:
  z_full_zero.npy
  view.npy (only used if --no-view is NOT set)

Core outputs:
  <out_dir>/eval_split.json
  <out_dir>/eval_split_table.csv

Notes:
- "spaces" = representations we probe directly (z_sig, z_nui, z_full, optional z_full_zero)
- "full_spaces" = representations whose probe we use to score stress tests constructed in full-space
  (by default includes z_full and optionally z_full_zero if present).
"""

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# ----------------------------
# IO
# ----------------------------
@dataclass
class SplitData:
    z_sig: np.ndarray
    z_nui: np.ndarray
    z_full: np.ndarray
    y: np.ndarray
    view: Optional[np.ndarray] = None
    z_full_zero: Optional[np.ndarray] = None

    def as_dict(self) -> Dict[str, np.ndarray]:
        d = {"z_sig": self.z_sig, "z_nui": self.z_nui, "z_full": self.z_full, "y": self.y}
        if self.z_full_zero is not None:
            d["z_full_zero"] = self.z_full_zero
        if self.view is not None:
            d["view"] = self.view
        return d


def load_split(dir_path: str, load_view: bool = True) -> SplitData:
    p = Path(dir_path)
    z_sig = np.load(p / "z_sig.npy")
    z_nui = np.load(p / "z_nui.npy")
    z_full = np.load(p / "z_full.npy")
    y = np.load(p / "y.npy").astype(np.int64)

    # Optional z_full_zero
    z_full_zero = None
    z_full_zero_path = p / "z_full_zero.npy"
    if z_full_zero_path.exists():
        z_full_zero = np.load(z_full_zero_path)
        assert z_full_zero.shape[0] == y.shape[0]

    # Optional view
    view = None
    if load_view:
        v_path = p / "view.npy"
        if not v_path.exists():
            raise FileNotFoundError(f"Missing {v_path} (use --no-view to skip view evaluation)")
        view = np.load(v_path).astype(np.int64)
        assert z_sig.shape[0] == y.shape[0] == view.shape[0]
    else:
        assert z_sig.shape[0] == y.shape[0]

    assert z_nui.shape[0] == y.shape[0]
    assert z_full.shape[0] == y.shape[0]

    return SplitData(z_sig=z_sig, z_nui=z_nui, z_full=z_full, y=y, view=view, z_full_zero=z_full_zero)


# ----------------------------
# Probes
# ----------------------------
def safe_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def build_lr(C: float, penalty: str, solver: Optional[str], max_iter: int = 5000) -> Pipeline:
    if solver is None:
        solver = "liblinear" if penalty == "l1" else "lbfgs"

    lr = LogisticRegression(
        C=C,
        penalty=penalty,
        solver=solver,
        max_iter=max_iter,
        class_weight=None,
    )
    return Pipeline([("scaler", StandardScaler()), ("lr", lr)])


def fit_probe(X: np.ndarray, y: np.ndarray, C: float, penalty: str, solver: Optional[str]) -> Pipeline:
    clf = build_lr(C=C, penalty=penalty, solver=solver)
    clf.fit(X, y)
    return clf


def predict_proba_binary(clf: Pipeline, X: np.ndarray) -> np.ndarray:
    p = clf.predict_proba(X)
    return p[:, 1]


def oof_probe_auc(X: np.ndarray, y: np.ndarray, C: float, penalty: str, solver: Optional[str],
                  folds: int = 5, seed: int = 0) -> float:
    y = y.astype(int)
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    aucs: List[float] = []
    for tr, te in skf.split(X, y):
        clf = fit_probe(X[tr], y[tr], C=C, penalty=penalty, solver=solver)
        p = predict_proba_binary(clf, X[te])
        aucs.append(safe_auc(y[te], p))
    return float(np.nanmean(aucs))


# ----------------------------
# Stress tests in "full space"
# ----------------------------
def mean_replace(z_sig: np.ndarray, z_nui: np.ndarray, mean_sig: np.ndarray, mean_nui: np.ndarray, mode: str) -> np.ndarray:
    """
    mode:
      - "sig_plus_mean_nui":  [z_sig, mean_nui]
      - "nui_plus_mean_sig":  [mean_sig, z_nui]
      - "full"             :  [z_sig, z_nui]
    """
    if mode == "sig_plus_mean_nui":
        return np.concatenate([z_sig, np.broadcast_to(mean_nui, z_nui.shape)], axis=1)
    if mode == "nui_plus_mean_sig":
        return np.concatenate([np.broadcast_to(mean_sig, z_sig.shape), z_nui], axis=1)
    if mode == "full":
        return np.concatenate([z_sig, z_nui], axis=1)
    raise ValueError(mode)


def eval_mean_replace(split: SplitData, probe: Pipeline, mean_sig: np.ndarray, mean_nui: np.ndarray) -> Dict[str, float]:
    z1 = mean_replace(split.z_sig, split.z_nui, mean_sig, mean_nui, "sig_plus_mean_nui")
    z2 = mean_replace(split.z_sig, split.z_nui, mean_sig, mean_nui, "nui_plus_mean_sig")
    s1 = predict_proba_binary(probe, z1)
    s2 = predict_proba_binary(probe, z2)
    return {
        "auc_sig_plus_mean_nui": safe_auc(split.y, s1),
        "auc_nui_plus_mean_sig": safe_auc(split.y, s2),
    }


def eval_permute_nui(split: SplitData, probe: Pipeline, n_perm: int = 10, seed: int = 42) -> Dict[str, float]:
    rng = np.random.RandomState(seed)
    aucs: List[float] = []
    for _ in range(n_perm):
        perm = rng.permutation(split.z_nui.shape[0])
        z_perm = np.concatenate([split.z_sig, split.z_nui[perm]], axis=1)
        s = predict_proba_binary(probe, z_perm)
        aucs.append(safe_auc(split.y, s))
    return {
        "auc_sig_plus_permuted_nui_mean": float(np.mean(aucs)),
        "auc_sig_plus_permuted_nui_std": float(np.std(aucs)),
    }


def within_group_auc(y: np.ndarray, score: np.ndarray, group: np.ndarray, group_value: int) -> Tuple[float, int]:
    mask = (group == group_value)
    return safe_auc(y[mask], score[mask]), int(mask.sum())


# ----------------------------
# Evaluation orchestration
# ----------------------------
def determine_spaces(train: SplitData) -> Tuple[List[str], List[str]]:
    spaces = ["z_sig", "z_nui", "z_full"]
    if train.z_full_zero is not None:
        spaces.append("z_full_zero")

    # Probes used for full-space stress tests.
    # Keeping z_full_zero here is okay, but note it becomes an OOD stress test for that probe.
    full_spaces = ["z_full"]
    if train.z_full_zero is not None:
        full_spaces.append("z_full_zero")

    return spaces, full_spaces


def fit_effusion_probes(train: SplitData, spaces: List[str], C: float, penalty: str, solver: Optional[str]) -> Dict[str, Pipeline]:
    d = train.as_dict()
    probes: Dict[str, Pipeline] = {}
    for sp in spaces:
        probes[sp] = fit_probe(d[sp], d["y"], C=C, penalty=penalty, solver=solver)
    return probes


def fit_view_probes(train: SplitData, C: float, penalty: str, solver: Optional[str]) -> Dict[str, Pipeline]:
    """
    Only for base spaces z_sig/z_nui/z_full (no need for z_full_zero).
    """
    assert train.view is not None
    probes: Dict[str, Pipeline] = {}
    probes["z_sig"] = fit_probe(train.z_sig, train.view, C=C, penalty=penalty, solver=solver)
    probes["z_nui"] = fit_probe(train.z_nui, train.view, C=C, penalty=penalty, solver=solver)
    probes["z_full"] = fit_probe(train.z_full, train.view, C=C, penalty=penalty, solver=solver)
    return probes


def eval_split_probes(split: SplitData, spaces: List[str], eff_probes: Dict[str, Pipeline],
                      C: float, penalty: str, solver: Optional[str],
                      do_view: bool, view_probes: Optional[Dict[str, Pipeline]]) -> Dict[str, float]:
    d = split.as_dict()
    out: Dict[str, float] = {"n": int(d["y"].shape[0])}

    # Effusion AUCs + OOF AUCs per space
    for sp in spaces:
        s = predict_proba_binary(eff_probes[sp], d[sp])
        out[f"eff_auc_{sp}"] = safe_auc(d["y"], s)
        out[f"eff_oof_auc_{sp}"] = oof_probe_auc(d[sp], d["y"], C=C, penalty=penalty, solver=solver)

    # Optional view metrics (if enabled and non-constant in train)
    if do_view and (split.view is not None) and (view_probes is not None):
        view_sig  = predict_proba_binary(view_probes["z_sig"],  split.z_sig)
        view_nui  = predict_proba_binary(view_probes["z_nui"],  split.z_nui)
        view_full = predict_proba_binary(view_probes["z_full"], split.z_full)

        out.update({
            "view_auc_sig":  safe_auc(split.view, view_sig),
            "view_auc_nui":  safe_auc(split.view, view_nui),
            "view_auc_full": safe_auc(split.view, view_full),
            "view_acc_sig":  float(accuracy_score(split.view, (view_sig >= 0.5).astype(int))),
            "view_acc_nui":  float(accuracy_score(split.view, (view_nui >= 0.5).astype(int))),
            "view_acc_full": float(accuracy_score(split.view, (view_full >= 0.5).astype(int))),
            "view_oof_auc_sig": oof_probe_auc(split.z_sig, split.view, C=C, penalty=penalty, solver=solver),
            "view_oof_auc_nui": oof_probe_auc(split.z_nui, split.view, C=C, penalty=penalty, solver=solver),
        })

        # Within-view effusion AUC using nuisance effusion probe score (z_nui space)
        eff_nui_score = predict_proba_binary(eff_probes["z_nui"], split.z_nui)
        auc0, n0 = within_group_auc(split.y, eff_nui_score, split.view, 0)
        auc1, n1 = within_group_auc(split.y, eff_nui_score, split.view, 1)
        out["eff_auc_nui_within_group0"] = auc0
        out["eff_auc_nui_within_group1"] = auc1
        out["n_group0"] = n0
        out["n_group1"] = n1

    return out


def build_rows_for_csv(results: Dict, spaces: List[str], full_spaces: List[str], do_view: bool) -> List[Dict[str, float]]:
    rows: List[Dict[str, float]] = []

    # Per-space metrics
    metrics: List[str] = []
    for sp in spaces:
        metrics += [f"eff_auc_{sp}", f"eff_oof_auc_{sp}"]

    if do_view:
        metrics += [
            "view_auc_full", "view_auc_sig", "view_auc_nui",
            "view_acc_full", "view_acc_sig", "view_acc_nui",
            "view_oof_auc_sig", "view_oof_auc_nui",
            "eff_auc_nui_within_group0", "eff_auc_nui_within_group1",
        ]

    for m in metrics:
        row = {"metric": m, "train": np.nan, "val": np.nan, "test": np.nan}
        for sp in ["train", "val", "test"]:
            row[sp] = results[sp].get(m, np.nan)
        rows.append(row)

    # Stress-test metrics per full-space probe
    for sp in full_spaces:
        rows.append({
            "metric": f"meanrep_auc_sig_plus_mean_nui_{sp}",
            "train": np.nan,
            "val": results["mean_replace"][sp]["val"]["auc_sig_plus_mean_nui"],
            "test": results["mean_replace"][sp]["test"]["auc_sig_plus_mean_nui"],
        })
        rows.append({
            "metric": f"meanrep_auc_nui_plus_mean_sig_{sp}",
            "train": np.nan,
            "val": results["mean_replace"][sp]["val"]["auc_nui_plus_mean_sig"],
            "test": results["mean_replace"][sp]["test"]["auc_nui_plus_mean_sig"],
        })
        rows.append({
            "metric": f"permute_auc_sig_plus_permuted_nui_mean_{sp}",
            "train": np.nan,
            "val": results["permute_nui"][sp]["val"]["auc_sig_plus_permuted_nui_mean"],
            "test": results["permute_nui"][sp]["test"]["auc_sig_plus_permuted_nui_mean"],
        })
        rows.append({
            "metric": f"permute_auc_sig_plus_permuted_nui_std_{sp}",
            "train": np.nan,
            "val": results["permute_nui"][sp]["val"]["auc_sig_plus_permuted_nui_std"],
            "test": results["permute_nui"][sp]["test"]["auc_sig_plus_permuted_nui_std"],
        })

    return rows


# ----------------------------
# Main
# ----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-dir", required=True)
    ap.add_argument("--val-dir", required=True)
    ap.add_argument("--test-dir", required=True)
    ap.add_argument("--out-dir", required=True)

    ap.add_argument("--C", type=float, default=1.0, help="LR inverse regularization strength")
    ap.add_argument("--penalty", choices=["l2", "l1"], default="l2")
    ap.add_argument("--solver", type=str, default="", help="override solver (optional)")
    ap.add_argument("--no-view", action="store_true", help="Skip view evaluation (recommended if view not meaningful).")

    # Stress test params
    ap.add_argument("--permute-n", type=int, default=10)
    ap.add_argument("--permute-seed", type=int, default=42)

    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    solver = args.solver.strip() or None

    train = load_split(args.train_dir, load_view=(not args.no_view))
    val = load_split(args.val_dir, load_view=(not args.no_view))
    test = load_split(args.test_dir, load_view=(not args.no_view))

    spaces, full_spaces = determine_spaces(train)

    # Probes for effusion
    eff_probes = fit_effusion_probes(train, spaces, C=args.C, penalty=args.penalty, solver=solver)

    # Optional view probes
    do_view = (not args.no_view) and (train.view is not None) and (len(np.unique(train.view)) >= 2)
    view_probes = None
    if (not args.no_view) and (train.view is not None) and (len(np.unique(train.view)) < 2):
        print("[warn] view is constant in TRAIN; skipping view metrics. (Tip: use --no-view)")
    if do_view:
        view_probes = fit_view_probes(train, C=args.C, penalty=args.penalty, solver=solver)

    # Per-split evaluation
    results: Dict = {
        "train": eval_split_probes(train, spaces, eff_probes, C=args.C, penalty=args.penalty, solver=solver,
                                  do_view=do_view, view_probes=view_probes),
        "val": eval_split_probes(val, spaces, eff_probes, C=args.C, penalty=args.penalty, solver=solver,
                                do_view=do_view, view_probes=view_probes),
        "test": eval_split_probes(test, spaces, eff_probes, C=args.C, penalty=args.penalty, solver=solver,
                                 do_view=do_view, view_probes=view_probes),
    }

    # Stress tests (use train means)
    mean_sig = train.z_sig.mean(axis=0, keepdims=True)
    mean_nui = train.z_nui.mean(axis=0, keepdims=True)

    results["mean_replace"] = {}
    results["permute_nui"] = {}
    for sp in full_spaces:
        probe = eff_probes[sp]
        results["mean_replace"][sp] = {
            "val": eval_mean_replace(val, probe, mean_sig, mean_nui),
            "test": eval_mean_replace(test, probe, mean_sig, mean_nui),
        }
        results["permute_nui"][sp] = {
            "val": eval_permute_nui(val, probe, n_perm=args.permute_n, seed=args.permute_seed),
            "test": eval_permute_nui(test, probe, n_perm=args.permute_n, seed=args.permute_seed),
        }

    # Console report
    print("\n=== Effusion AUC ===")
    for split_name in ["train", "val", "test"]:
        r = results[split_name]
        parts = [f"{sp}={r.get(f'eff_auc_{sp}', np.nan):.4f}" for sp in spaces]
        print(f"{split_name:5s} | " + " | ".join(parts))

    if do_view:
        print("\n=== View AUC / Acc (val/test) ===")
        for split_name in ["val", "test"]:
            r = results[split_name]
            print(f"{split_name:5s} | sig AUC={r['view_auc_sig']:.4f} acc={r['view_acc_sig']:.4f} | "
                  f"nui AUC={r['view_auc_nui']:.4f} acc={r['view_acc_nui']:.4f}")

    print("\n=== Mean-replacement ===")
    for sp in full_spaces:
        for split_name in ["val", "test"]:
            mr = results["mean_replace"][sp][split_name]
            print(f"{split_name:5s} [{sp}] | AUC(z_sig + mean_nui)={mr['auc_sig_plus_mean_nui']:.4f} | "
                  f"AUC(z_nui + mean_sig)={mr['auc_nui_plus_mean_sig']:.4f}")

    print("\n=== Permuted-nuisance ===")
    for sp in full_spaces:
        for split_name in ["val", "test"]:
            pm = results["permute_nui"][sp][split_name]
            print(f"{split_name:5s} [{sp}] | AUC(z_sig + permuted_nui)={pm['auc_sig_plus_permuted_nui_mean']:.4f} "
                  f"(±{pm['auc_sig_plus_permuted_nui_std']:.4f})")

    # Write JSON
    json_path = out_dir / "eval_split.json"
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nWrote: {json_path}")

    # Write CSV
    rows = build_rows_for_csv(results, spaces, full_spaces, do_view=do_view)
    csv_path = out_dir / "eval_split_table.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["metric", "train", "val", "test"])
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"Wrote: {csv_path}")


if __name__ == "__main__":
    main()
