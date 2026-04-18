#!/usr/bin/env python3
"""
build_isic2019_splits.py

Build ISIC 2019 manifest + stratified splits + balanced probe set.

Inputs (ISIC 2019):
- images dir (contains ISIC_XXXXXX.jpg)
- ground truth CSV: ISIC_2019_Training_GroundTruth.csv
  - columns: image, MEL, NV, BCC, AK, BKL, DF, VASC, SCC, UNK (one-hot)
- (optional) metadata CSV: ISIC_2019_Training_Metadata.csv
  - columns often include: image, anatom_site_general, sex, age_approx, etc.

Outputs (in out-dir):
  isic2019_manifest.csv
  isic2019_train.csv
  isic2019_val.csv
  isic2019_test.csv
  isic2019_train_balanced_probe.csv

Notes:
- Stores binary task label in column 'effusion' for compatibility.
- Stores domain label in column 'view_group' for compatibility (used by DANN).
"""

import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split


def find_image_path(images_dir: Path, image_id: str) -> Path | None:
    for ext in [".jpg", ".jpeg", ".png"]:
        p = images_dir / f"{image_id}{ext}"
        if p.exists():
            return p
    return None


def infer_image_id_column(df: pd.DataFrame) -> str:
    cols = {c.lower(): c for c in df.columns}
    # ISIC2019 GT uses 'image' most commonly
    for key in ["image", "image_id", "isic_id", "isic"]:
        if key in cols:
            return cols[key]
    raise ValueError(f"Could not find image id col in columns={list(df.columns)}")


def make_binary_mel_label_from_gt(gt: pd.DataFrame, image_col: str) -> pd.DataFrame:
    # infer melanoma column
    cols = {c.lower(): c for c in gt.columns}
    mel_col = None
    for key in ["mel", "melanoma"]:
        if key in cols:
            mel_col = cols[key]
            break
    if mel_col is None:
        # ISIC2019 uses 'MEL'
        for c in gt.columns:
            if c.lower() == "mel":
                mel_col = c
                break
    if mel_col is None:
        raise ValueError(f"Could not infer melanoma column in GT. Columns={list(gt.columns)}")

    out = gt[[image_col, mel_col]].copy()
    out = out.rename(columns={image_col: "image_id", mel_col: "effusion"})
    out["image_id"] = out["image_id"].astype(str)
    out["effusion"] = pd.to_numeric(out["effusion"], errors="coerce").fillna(0).astype(int)
    return out


def make_domain_column(manifest: pd.DataFrame, meta: pd.DataFrame | None, mode: str, seed: int) -> pd.Series:
    """
    Returns a categorical 'view_group' proxy with small number of domains.
    - mode="none": single domain (not for DANN)
    - mode="anatom_site": uses anatom_site_general, collapses rare into 'other'
    - mode="sex": uses sex, maps missing->unknown
    - mode="age_bin": bins age_approx into 4 bins + unknown
    - mode="random2": random split into 2 domains (last-resort sanity check)
    """
    rng = np.random.default_rng(seed)

    if mode == "none":
        return pd.Series(["domain0"] * len(manifest), index=manifest.index)

    if mode == "random2":
        return pd.Series(rng.integers(0, 2, size=len(manifest)).astype(str), index=manifest.index).map(
            {"0": "domain0", "1": "domain1"}
        )

    if meta is None:
        raise ValueError(f"domain-mode='{mode}' requires --meta-csv")

    # normalize meta image id column and join
    meta = meta.copy()
    meta_img_col = infer_image_id_column(meta)
    meta = meta.rename(columns={meta_img_col: "image_id"})
    meta["image_id"] = meta["image_id"].astype(str)

    joined = manifest[["image_id"]].merge(meta, on="image_id", how="left")

    cols = {c.lower(): c for c in joined.columns}

    if mode == "anatom_site":
        col = cols.get("anatom_site_general", cols.get("anatom_site_general_challenge", None))
        if col is None:
            raise ValueError(f"Metadata missing anatom_site_general. Columns={list(meta.columns)}")
        s = joined[col].astype(str).str.lower().str.strip()
        s = s.replace({"nan": "unknown", "": "unknown", "none": "unknown"})
        # collapse to a few common bins
        keep = {"torso", "lower extremity", "upper extremity", "head/neck", "palms/soles", "oral/genital", "unknown"}
        s = s.where(s.isin(keep), other="other")
        return s

    if mode == "sex":
        col = cols.get("sex", None)
        if col is None:
            raise ValueError(f"Metadata missing sex. Columns={list(meta.columns)}")
        s = joined[col].astype(str).str.lower().str.strip()
        s = s.replace({"nan": "unknown", "": "unknown"})
        s = s.where(s.isin({"male", "female"}), other="unknown")
        return s

    if mode == "age_bin":
        col = cols.get("age_approx", cols.get("age", None))
        if col is None:
            raise ValueError(f"Metadata missing age_approx/age. Columns={list(meta.columns)}")
        a = pd.to_numeric(joined[col], errors="coerce")
        # bins: <30, 30-45, 45-60, 60+
        bins = [-1, 30, 45, 60, 200]
        labels = ["<30", "30-45", "45-60", "60+"]
        s = pd.cut(a, bins=bins, labels=labels)
        s = s.astype(str).replace({"nan": "unknown"})
        return s

    raise ValueError(f"Unknown domain-mode: {mode}")


def summarize(name: str, df: pd.DataFrame):
    print(f"\n=== {name} ===")
    print("rows:", len(df))
    print("pos rate:", float(df["effusion"].mean()))
    print("counts:\n", df["effusion"].value_counts().sort_index())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True, help="ISIC2019 images folder (contains ISIC_*.jpg)")
    ap.add_argument("--gt-csv", required=True, help="ISIC_2019_Training_GroundTruth.csv")
    ap.add_argument("--meta-csv", default="", help="ISIC_2019_Training_Metadata.csv (optional, needed for domain proxies)")
    ap.add_argument("--out-dir", default="splits", help="Output split directory")

    ap.add_argument("--train-frac", type=float, default=0.8)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--test-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)

    ap.add_argument("--domain-mode", default="anatom_site",
                    choices=["anatom_site", "sex", "age_bin", "random2", "none"],
                    help="What to store in view_group for DANN domains")

    ap.add_argument("--probe-n-pos", type=int, default=2000)
    ap.add_argument("--probe-n-neg", type=int, default=2000)

    args = ap.parse_args()
    assert abs(args.train_frac + args.val_frac + args.test_frac - 1.0) < 1e-6

    images_dir = Path(args.images)
    gt_path = Path(args.gt_csv)
    meta_path = Path(args.meta_csv) if args.meta_csv else None

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    gt = pd.read_csv(gt_path)
    gt_img_col = infer_image_id_column(gt)
    base = make_binary_mel_label_from_gt(gt, gt_img_col)  # columns: image_id, effusion

    # build absolute paths
    paths, keep = [], []
    for iid in base["image_id"].tolist():
        p = find_image_path(images_dir, iid)
        if p is None:
            keep.append(False)
            paths.append("")
        else:
            keep.append(True)
            paths.append(str(p.resolve()))

    base = base.loc[keep].copy()
    base["path"] = [p for p, k in zip(paths, keep) if k]

    # metadata (optional)
    meta = None
    if meta_path is not None:
        meta = pd.read_csv(meta_path)

    # domain proxy stored in view_group
    base["view_group"] = make_domain_column(base, meta, args.domain_mode, args.seed).astype(str)

    manifest = base[["path", "effusion", "view_group", "image_id"]].copy()
    manifest.to_csv(out / "isic2019_manifest.csv", index=False)

    # stratified train/val/test by label
    train_df, temp_df = train_test_split(
        manifest,
        test_size=(args.val_frac + args.test_frac),
        random_state=args.seed,
        stratify=manifest["effusion"],
    )
    test_rel = args.test_frac / (args.val_frac + args.test_frac)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=test_rel,
        random_state=args.seed,
        stratify=temp_df["effusion"],
    )

    train_df[["path", "effusion", "view_group"]].to_csv(out / "isic2019_train.csv", index=False)
    val_df[["path", "effusion", "view_group"]].to_csv(out / "isic2019_val.csv", index=False)
    test_df[["path", "effusion", "view_group"]].to_csv(out / "isic2019_test.csv", index=False)

    # balanced probe from TRAIN only
    rng = np.random.default_rng(args.seed)
    pos = train_df[train_df["effusion"] == 1]
    neg = train_df[train_df["effusion"] == 0]
    n_pos = min(args.probe_n_pos, len(pos))
    n_neg = min(args.probe_n_neg, len(neg))

    pos_s = pos.sample(n=n_pos, random_state=int(rng.integers(0, 2**32 - 1)))
    neg_s = neg.sample(n=n_neg, random_state=int(rng.integers(0, 2**32 - 1)))

    probe = pd.concat([pos_s, neg_s], axis=0).sample(frac=1.0, random_state=int(rng.integers(0, 2**32 - 1)))
    probe[["path", "effusion", "view_group"]].to_csv(out / "isic2019_train_balanced_probe.csv", index=False)

    summarize("ISIC2019 manifest", manifest)
    summarize("ISIC2019 train", train_df)
    summarize("ISIC2019 val", val_df)
    summarize("ISIC2019 test", test_df)
    summarize("ISIC2019 probe (balanced)", probe)

    print("\nWrote:")
    for fn in [
        "isic2019_manifest.csv",
        "isic2019_train.csv",
        "isic2019_val.csv",
        "isic2019_test.csv",
        "isic2019_train_balanced_probe.csv",
    ]:
        print(out / fn)


if __name__ == "__main__":
    main()
