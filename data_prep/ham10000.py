#!/usr/bin/env python3
"""
build_ham10000_splits.py

Build HAM10000 manifest + stratified splits + balanced probe set
(and optionally an ISIC2018 Task3 test manifest).

Expected:
- HAM metadata .tab (has at least: image_id, dx)
- HAM images folder containing <image_id>.jpg
- (Optional) ISIC2018 Task3 test images folder and ground-truth .tab

Outputs:
  splits/ham_manifest.csv
  splits/ham_train.csv
  splits/ham_val.csv
  splits/ham_test.csv
  splits/ham_train_balanced_probe.csv
  splits/isic2018_test.csv (optional)
"""

import os
from pathlib import Path
import argparse
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split


def read_tab_or_csv(path: Path) -> pd.DataFrame:
    # dataverse .tab is typically TSV
    suf = path.suffix.lower()
    if suf == ".tab" or suf == ".tsv":
        return pd.read_csv(path, sep="\t")
    return pd.read_csv(path)


def find_image_path(images_dir: Path, image_id: str) -> Path | None:
    # HAM is usually <image_id>.jpg
    for ext in [".jpg", ".jpeg", ".png"]:
        p = images_dir / f"{image_id}{ext}"
        if p.exists():
            return p
    return None


def make_binary_label(df: pd.DataFrame, mode: str) -> pd.Series:
    dx = df["dx"].astype(str).str.lower().str.strip()
    if mode == "mel_vs_rest":
        return (dx == "mel").astype(int)
    if mode == "nv_vs_rest":
        return (dx == "nv").astype(int)
    if mode == "malignant_vs_benign":
        # common mapping: malignant = mel, bcc, akiec
        malignant = set(["mel", "bcc", "akiec"])
        return dx.isin(malignant).astype(int)
    raise ValueError(f"Unknown label mode: {mode}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ham-meta", required=True, help="HAM10000 metadata .tab/.csv (must include image_id, dx)")
    ap.add_argument("--ham-images", required=True, help="Folder with HAM10000 images (e.g., raw/)")
    ap.add_argument("--out-dir", default="splits", help="Output split directory")

    ap.add_argument("--label-mode", default="mel_vs_rest",
                    choices=["mel_vs_rest", "nv_vs_rest", "malignant_vs_benign"],
                    help="Binary task definition. We store it in column 'effusion' for compatibility.")

    ap.add_argument("--train-frac", type=float, default=0.8)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--test-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)

    # Balanced probe set (from TRAIN only)
    ap.add_argument("--probe-n-pos", type=int, default=6000)
    ap.add_argument("--probe-n-neg", type=int, default=6000)

    # Optional ISIC2018 test
    ap.add_argument("--isic-test-images", default="", help="Folder containing ISIC2018 test images")
    ap.add_argument("--isic-gt", default="", help="ISIC2018 Task3 test ground truth .tab")
    args = ap.parse_args()

    assert abs(args.train_frac + args.val_frac + args.test_frac - 1.0) < 1e-6

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    ham_meta = Path(args.ham_meta)
    ham_images = Path(args.ham_images)

    df = read_tab_or_csv(ham_meta)

    # Robust column handling
    cols = {c.lower(): c for c in df.columns}
    if "image_id" not in cols:
        raise ValueError(f"Missing image_id column. Columns={list(df.columns)}")
    if "dx" not in cols:
        raise ValueError(f"Missing dx column. Columns={list(df.columns)}")

    image_id_col = cols["image_id"]
    dx_col = cols["dx"]

    df = df.rename(columns={image_id_col: "image_id", dx_col: "dx"}).copy()
    df["image_id"] = df["image_id"].astype(str)

    # Build paths
    paths = []
    keep_rows = []
    for i, iid in enumerate(df["image_id"].tolist()):
        p = find_image_path(ham_images, iid)
        if p is None:
            keep_rows.append(False)
            paths.append("")
        else:
            keep_rows.append(True)
            paths.append(str(p.resolve()))
    df = df.loc[keep_rows].copy()
    df["path"] = paths = [p for p, k in zip(paths, keep_rows) if k]

    # Binary label -> stored in 'effusion' for compatibility
    df["effusion"] = make_binary_label(df, args.label_mode).astype(int)

    # Dummy view_group so your loader works unchanged
    df["view_group"] = "frontal"

    manifest = df[["path", "effusion", "view_group", "image_id", "dx"]].copy()
    manifest.to_csv(out / "ham_manifest.csv", index=False)

    # Stratified split (image-level)
    train_df, temp_df = train_test_split(
        manifest,
        test_size=(args.val_frac + args.test_frac),
        random_state=args.seed,
        stratify=manifest["effusion"],
    )

    # split temp into val/test
    test_rel = args.test_frac / (args.val_frac + args.test_frac)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=test_rel,
        random_state=args.seed,
        stratify=temp_df["effusion"],
    )

    # Save splits (only columns trainer expects)
    train_df[["path", "effusion", "view_group"]].to_csv(out / "ham_train.csv", index=False)
    val_df[["path", "effusion", "view_group"]].to_csv(out / "ham_val.csv", index=False)
    test_df[["path", "effusion", "view_group"]].to_csv(out / "ham_test.csv", index=False)

    # Balanced probe set from TRAIN only
    rng = np.random.default_rng(args.seed)
    pos = train_df[train_df["effusion"] == 1]
    neg = train_df[train_df["effusion"] == 0]

    n_pos = min(args.probe_n_pos, len(pos))
    n_neg = min(args.probe_n_neg, len(neg))

    pos_s = pos.sample(n=n_pos, random_state=int(rng.integers(0, 2**32 - 1)))
    neg_s = neg.sample(n=n_neg, random_state=int(rng.integers(0, 2**32 - 1)))

    probe = pd.concat([pos_s, neg_s], axis=0).sample(
        frac=1.0, random_state=int(rng.integers(0, 2**32 - 1))
    )
    probe[["path", "effusion", "view_group"]].to_csv(out / "ham_train_balanced_probe.csv", index=False)

    def summarize(name, d):
        print(f"\n=== {name} ===")
        print("rows:", len(d))
        print("pos rate:", float(d["effusion"].mean()))
        print("counts:\n", d["effusion"].value_counts().sort_index())

    summarize("HAM manifest", manifest)
    summarize("HAM train", train_df)
    summarize("HAM val", val_df)
    summarize("HAM test", test_df)
    summarize("HAM probe (balanced)", probe)

    # Optional: ISIC2018 Task3 test manifest
    if args.isic_test_images and args.isic_gt:
        isic_imgs = Path(args.isic_test_images)
        isic_gt = Path(args.isic_gt)
        gt = read_tab_or_csv(isic_gt)

        # ISIC GT typically has "image" or "image_id" + one-hot class columns
        # We'll try to infer melanoma label if possible.
        gt_cols = {c.lower(): c for c in gt.columns}
        img_col = gt_cols.get("image", gt_cols.get("image_id", None))
        if img_col is None:
            raise ValueError(f"Could not find 'image' or 'image_id' column in ISIC GT. Columns={list(gt.columns)}")

        gt = gt.rename(columns={img_col: "image_id"}).copy()
        gt["image_id"] = gt["image_id"].astype(str)

        # infer melanoma label: column might be "MEL" or "melanoma"
        mel_col = gt_cols.get("mel", gt_cols.get("melanoma", None))
        if mel_col is None:
            # if one-hot columns exist, mel is usually 'MEL'
            # try any column exactly 'MEL' ignoring case
            for c in gt.columns:
                if c.lower() == "mel":
                    mel_col = c
                    break
        if mel_col is None:
            raise ValueError(f"Could not infer melanoma column in ISIC GT. Columns={list(gt.columns)}")

        gt["effusion"] = pd.to_numeric(gt[mel_col], errors="coerce").fillna(0).astype(int)
        gt["view_group"] = "frontal"

        # build paths
        def isic_path(iid: str):
            p = find_image_path(isic_imgs, iid)
            return str(p.resolve()) if p else ""

        gt["path"] = gt["image_id"].apply(isic_path)
        gt = gt[gt["path"].astype(str).str.len() > 0].copy()

        gt[["path", "effusion", "view_group"]].to_csv(out / "isic2018_test.csv", index=False)
        summarize("ISIC2018 test", gt)

        print(f"\nWrote: {out/'isic2018_test.csv'}")

    print("\nWrote:")
    print(out / "ham_manifest.csv")
    print(out / "ham_train.csv")
    print(out / "ham_val.csv")
    print(out / "ham_test.csv")
    print(out / "ham_train_balanced_probe.csv")


if __name__ == "__main__":
    main()
