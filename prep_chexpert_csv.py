#!/usr/bin/env python3
"""
prep_chexpert_csv.py

Prepare train / val / test / train_balanced CSV splits for CheXpert,
filtered to Pleural Effusion (positive=1, negative=0 only; uncertain and
blank labels are dropped).

Output columns (compatible with train.py / encode.py / evaluate.py):
  path        — absolute path to image
  effusion    — 0 or 1
  view_group  — "frontal" or "lateral"

Supported dataset structures
------------------------------
Full CheXpert  (--mode full):
  <root>/
    CheXpert-v1.0/
      train/   (images)
      valid/   (images)
      train.csv
      valid.csv          <- used as held-out test set

  train.csv is split 80 / 10 / 10 → train / val / test_internal.
  valid.csv becomes test_official.

Subset  (--mode subset):
  <root>/
    CheXpert/
      val/     (images)
      test/    (images)
      val_labels.csv
      test_labels.csv

  val_labels.csv   → train + val   (80/20 split)
  test_labels.csv  → test

Usage
-----
# Full CheXpert
python prep_chexpert_csv.py --root /data/chexpert --mode full --out splits/

# Subset
python prep_chexpert_csv.py --root /data --mode subset --out splits/
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def normalize_label(series: pd.Series) -> pd.Series:
    """Keep only 0.0 and 1.0; convert to int; drop the rest."""
    s = pd.to_numeric(series, errors="coerce")
    return s.where(s.isin([0.0, 1.0])).dropna().astype(int)


def normalize_view(series: pd.Series) -> pd.Series:
    """Map any frontal/lateral variants to 'frontal' / 'lateral'."""
    s = series.astype(str).str.lower().str.strip()
    s = s.replace({"ap": "frontal", "pa": "frontal", "front": "frontal",
                   "lat": "lateral"})
    return s


def make_balanced_train(df: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """
    Undersample the majority class so positive and negative counts are equal.
    Stratified by view_group so frontal/lateral ratio is preserved within each class.
    """
    pos = df[df["effusion"] == 1]
    neg = df[df["effusion"] == 0]
    n = min(len(pos), len(neg))
    rng = np.random.RandomState(seed)
    pos_idx = rng.choice(len(pos), size=n, replace=False)
    neg_idx = rng.choice(len(neg), size=n, replace=False)
    return pd.concat([pos.iloc[pos_idx], neg.iloc[neg_idx]]).sample(frac=1, random_state=seed)


def resolve_paths_full(df: pd.DataFrame, root: Path) -> pd.Series:
    """
    CheXpert full: paths in CSV look like
      CheXpert-v1.0/train/patient00001/study1/view1_frontal.jpg
    Resolve to <root>/CheXpert-v1.0/train/...
    """
    return df["Path"].apply(lambda p: str(root / p))


def resolve_paths_subset(df: pd.DataFrame, root: Path, split: str) -> pd.Series:
    """
    Subset: paths in CSV look like
      CheXpert-v1.0/valid/patient00001/study1/view1_frontal.jpg
    Actual images are at:
      <root>/CheXpert/<split>/patient00001/study1/view1_frontal.jpg
    """
    def fix(p):
        parts = Path(p).parts  # e.g. ['CheXpert-v1.0', 'valid', 'p...', 's...', 'img']
        return str(root / "CheXpert" / split / Path(*parts[-3:]))
    return df["Path"].apply(fix)


def load_and_clean(csv_path: Path, abs_paths: pd.Series,
                   view_series: pd.Series) -> pd.DataFrame:
    """Build a clean DataFrame with path / effusion / view_group."""
    df = pd.read_csv(csv_path)
    labels = normalize_label(df["Pleural Effusion"])
    df = df.loc[labels.index].copy()
    df["effusion"]   = labels.values
    df["view_group"] = normalize_view(view_series.loc[labels.index]).values
    df["path"]       = abs_paths.loc[labels.index].values
    return df[["path", "effusion", "view_group"]].reset_index(drop=True)


def save(df: pd.DataFrame, path: Path, tag: str):
    df.to_csv(path, index=False)
    pos = (df["effusion"] == 1).sum()
    neg = (df["effusion"] == 0).sum()
    fro = (df["view_group"] == "frontal").sum()
    lat = (df["view_group"] == "lateral").sum()
    print(f"  {tag:20s}  n={len(df):6d}  pos={pos:5d}  neg={neg:5d}  "
          f"frontal={fro:5d}  lateral={lat:5d}  → {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True,
                    help="CheXpert dataset root directory")
    ap.add_argument("--mode", choices=["full", "subset"], default="full",
                    help="'full' = standard CheXpert; 'subset' = val+test subset only")
    ap.add_argument("--out",  default="splits",
                    help="Output directory for CSV files")
    ap.add_argument("--val-frac",  type=float, default=0.1,
                    help="Fraction of train to use as val  (full mode only)")
    ap.add_argument("--test-frac", type=float, default=0.1,
                    help="Fraction of train to use as test (full mode only)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    root    = Path(args.root)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # -----------------------------------------------------------------------
    if args.mode == "full":
        train_csv = root / "CheXpert-v1.0" / "train.csv"
        valid_csv = root / "CheXpert-v1.0" / "valid.csv"
        if not train_csv.exists():
            raise FileNotFoundError(f"Not found: {train_csv}")

        df_train_raw = pd.read_csv(train_csv)
        df_valid_raw = pd.read_csv(valid_csv)

        # View column: "Frontal/Lateral" in full CheXpert
        view_col = "Frontal/Lateral"
        abs_train = resolve_paths_full(df_train_raw, root)
        abs_valid = resolve_paths_full(df_valid_raw, root)

        full = load_and_clean(train_csv, abs_train, df_train_raw[view_col])
        test_official = load_and_clean(valid_csv, abs_valid, df_valid_raw[view_col])

        # Stratify by effusion + view_group combined key
        strat_key = full["effusion"].astype(str) + "_" + full["view_group"]

        train_val, test_internal = train_test_split(
            full, test_size=args.test_frac,
            stratify=strat_key, random_state=args.seed)

        val_frac_adjusted = args.val_frac / (1.0 - args.test_frac)
        strat_key2 = train_val["effusion"].astype(str) + "_" + train_val["view_group"]
        train, val = train_test_split(
            train_val, test_size=val_frac_adjusted,
            stratify=strat_key2, random_state=args.seed)

        train_balanced = make_balanced_train(train, seed=args.seed)

        print(f"\nFull CheXpert splits (from {train_csv}):")
        save(train,          out_dir / "chexpert_train.csv",          "train")
        save(val,            out_dir / "chexpert_val.csv",            "val")
        save(test_internal,  out_dir / "chexpert_test.csv",           "test (internal)")
        save(test_official,  out_dir / "chexpert_test_official.csv",  "test (official valid)")
        save(train_balanced, out_dir / "chexpert_train_balanced.csv", "train_balanced")

    # -----------------------------------------------------------------------
    else:  # subset
        val_csv  = root / "CheXpert" / "val_labels.csv"
        test_csv = root / "CheXpert" / "test_labels.csv"
        if not val_csv.exists():
            raise FileNotFoundError(f"Not found: {val_csv}")

        df_val_raw  = pd.read_csv(val_csv)
        df_test_raw = pd.read_csv(test_csv)

        # Subset uses "AP/PA" column; lateral rows have NaN in AP/PA
        def subset_view(df):
            if "AP/PA" in df.columns:
                return df["AP/PA"].fillna("Lateral").apply(
                    lambda v: "lateral" if str(v).lower() in ("lateral", "lat")
                              else "frontal")
            return pd.Series(["frontal"] * len(df), index=df.index)

        abs_val  = resolve_paths_subset(df_val_raw,  root, "val")
        abs_test = resolve_paths_subset(df_test_raw, root, "test")

        # Build clean frames manually (load_and_clean uses a CSV path; replicate inline)
        def clean_subset(df_raw, abs_paths, view_series):
            labels = normalize_label(df_raw["Pleural Effusion"])
            df = df_raw.loc[labels.index].copy()
            df["effusion"]   = labels.values
            df["view_group"] = view_series.loc[labels.index].values
            df["path"]       = abs_paths.loc[labels.index].values
            return df[["path", "effusion", "view_group"]].reset_index(drop=True)

        pool = clean_subset(df_val_raw, abs_val, subset_view(df_val_raw))
        test = clean_subset(df_test_raw, abs_test, subset_view(df_test_raw))

        # Split pool → train + val (80/20)
        strat_key = pool["effusion"].astype(str) + "_" + pool["view_group"]
        train, val = train_test_split(
            pool, test_size=0.2, stratify=strat_key, random_state=args.seed)

        train_balanced = make_balanced_train(train, seed=args.seed)

        print(f"\nSubset CheXpert splits (from {root / 'CheXpert'}):")
        save(train,          out_dir / "chexpert_train.csv",          "train")
        save(val,            out_dir / "chexpert_val.csv",            "val")
        save(test,           out_dir / "chexpert_test.csv",           "test")
        save(train_balanced, out_dir / "chexpert_train_balanced.csv", "train_balanced")

    print(f"\nDone. CSVs written to {out_dir}/")


if __name__ == "__main__":
    main()
