#!/usr/bin/env python3
"""
build_eyepacs_splits_grouped.py

EyePACS manifest + patient-grouped train/val/test splits
+ balanced probe set from TRAIN only.

Key idea:
- patient_id inferred from image_id (prefix before first "_")
- split is done on unique patient_id (group split)
- stratification is done on patient-level binary label (max level across that patient)

Outputs:
  splits/eyepacs_manifest.csv
  splits/eyepacs_train.csv
  splits/eyepacs_val.csv
  splits/eyepacs_test.csv
  splits/eyepacs_train_balanced_probe.csv
"""

from pathlib import Path
import argparse
import pandas as pd
import numpy as np


IMG_EXTS = [".jpeg", ".jpg", ".png", ".JPG", ".JPEG", ".PNG"]


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def find_image_path(images_dir: Path, image_id: str) -> Path | None:
    for ext in IMG_EXTS:
        p = images_dir / f"{image_id}{ext}"
        if p.exists():
            return p
    return None


def infer_view_group(image_id: str) -> str:
    s = str(image_id).lower()
    if s.endswith("_left"):
        return "left"
    if s.endswith("_right"):
        return "right"
    return "unknown"


def infer_patient_id(image_id: str, mode: str = "prefix") -> str:
    s = str(image_id)
    if mode == "prefix":
        # "12345_left" -> "12345"
        return s.split("_", 1)[0]
    if mode == "first_token":
        # if dataset uses something else, this is identical to prefix in most cases
        return s.split("_")[0]
    raise ValueError(f"Unknown patient id mode: {mode}")


def make_binary_from_level(level_int: pd.Series, label_mode: str) -> pd.Series:
    x = pd.to_numeric(level_int, errors="coerce")
    if x.isna().any():
        raise ValueError("Found non-numeric DR levels in 'level' column.")
    x = x.astype(int)
    if label_mode == "dr_any":
        return (x >= 1).astype(int)
    if label_mode == "referable":
        return (x >= 2).astype(int)
    if label_mode == "severe":
        return (x >= 3).astype(int)
    if label_mode == "pdr":
        return (x == 4).astype(int)
    raise ValueError(f"Unknown label mode: {label_mode}")


def group_stratified_split(patients: pd.DataFrame,
                           train_frac: float,
                           val_frac: float,
                           test_frac: float,
                           seed: int):
    """
    patients: dataframe with columns [patient_id, y_patient] where y_patient is 0/1
    Returns: sets of patient_ids for train/val/test.
    """
    rng = np.random.default_rng(seed)

    # Split independently within each class to preserve class ratio at patient level
    p0 = patients[patients["y_patient"] == 0]["patient_id"].to_numpy()
    p1 = patients[patients["y_patient"] == 1]["patient_id"].to_numpy()

    rng.shuffle(p0)
    rng.shuffle(p1)

    def split_one(arr):
        n = len(arr)
        n_train = int(round(train_frac * n))
        n_val = int(round(val_frac * n))
        # ensure totals don't exceed n
        n_train = min(n_train, n)
        n_val = min(n_val, n - n_train)
        n_test = n - n_train - n_val
        train = arr[:n_train]
        val = arr[n_train:n_train + n_val]
        test = arr[n_train + n_val:]
        assert len(test) == n_test
        return set(train.tolist()), set(val.tolist()), set(test.tolist())

    tr0, va0, te0 = split_one(p0)
    tr1, va1, te1 = split_one(p1)

    train_ids = tr0 | tr1
    val_ids = va0 | va1
    test_ids = te0 | te1

    # sanity: disjoint
    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)

    return train_ids, val_ids, test_ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels-csv", required=True, help="Path to trainLabels.csv (must include image, level)")
    ap.add_argument("--train-images", required=True, help="Folder with EyePACS train images")
    ap.add_argument("--out-dir", default="splits", help="Output split directory")

    ap.add_argument("--label-mode", default="referable",
                    choices=["dr_any", "referable", "severe", "pdr"],
                    help="Binary task definition. Stored in column 'effusion' for compatibility.")

    ap.add_argument("--train-frac", type=float, default=0.8)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--test-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)

    ap.add_argument("--probe-n-pos", type=int, default=6000)
    ap.add_argument("--probe-n-neg", type=int, default=6000)

    ap.add_argument("--patient-id-mode", default="prefix",
                    choices=["prefix", "first_token"],
                    help="How to infer patient id from image_id.")
    ap.add_argument("--drop-unknown-view", action="store_true")
    args = ap.parse_args()

    assert abs(args.train_frac + args.val_frac + args.test_frac - 1.0) < 1e-6

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    labels_csv = Path(args.labels_csv)
    train_images = Path(args.train_images)

    df = read_csv(labels_csv)
    cols = {c.lower(): c for c in df.columns}
    if "image" not in cols or "level" not in cols:
        raise ValueError(f"labels csv must include columns 'image' and 'level'. Columns={list(df.columns)}")

    df = df.rename(columns={cols["image"]: "image_id", cols["level"]: "level"}).copy()
    df["image_id"] = df["image_id"].astype(str)
    df["level"] = pd.to_numeric(df["level"], errors="coerce")
    df = df.dropna(subset=["level"]).copy()
    df["level"] = df["level"].astype(int)

    # Paths
    paths = []
    keep = []
    for iid in df["image_id"].tolist():
        p = find_image_path(train_images, iid)
        if p is None:
            keep.append(False)
            paths.append("")
        else:
            keep.append(True)
            paths.append(str(p.resolve()))
    df = df.loc[keep].copy()
    df["path"] = [p for p, k in zip(paths, keep) if k]

    # Group fields
    df["view_group"] = df["image_id"].apply(infer_view_group)
    if args.drop_unknown_view:
        df = df[df["view_group"] != "unknown"].copy()

    df["patient_id"] = df["image_id"].apply(lambda s: infer_patient_id(s, args.patient_id_mode))

    # Image-level binary label (compat column name)
    df["effusion"] = make_binary_from_level(df["level"], args.label_mode).astype(int)

    # Patient-level label: max severity across that patient's images -> then binarize
    patient_max_level = df.groupby("patient_id")["level"].max().rename("patient_max_level").reset_index()
    patient_max_level["y_patient"] = make_binary_from_level(patient_max_level["patient_max_level"], args.label_mode).astype(int)

    # Group-stratified split over patient ids
    train_ids, val_ids, test_ids = group_stratified_split(
        patient_max_level[["patient_id", "y_patient"]],
        args.train_frac, args.val_frac, args.test_frac, args.seed
    )

    train_df = df[df["patient_id"].isin(train_ids)].copy()
    val_df = df[df["patient_id"].isin(val_ids)].copy()
    test_df = df[df["patient_id"].isin(test_ids)].copy()

    manifest = df[["path", "effusion", "view_group", "image_id", "level", "patient_id"]].copy()
    manifest.to_csv(out / "eyepacs_manifest.csv", index=False)

    train_df[["path", "effusion", "view_group"]].to_csv(out / "eyepacs_train.csv", index=False)
    val_df[["path", "effusion", "view_group"]].to_csv(out / "eyepacs_val.csv", index=False)
    test_df[["path", "effusion", "view_group"]].to_csv(out / "eyepacs_test.csv", index=False)

    # Balanced probe from TRAIN only (image-level sampling, but only from train patients)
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
    probe[["path", "effusion", "view_group"]].to_csv(out / "eyepacs_train_balanced_probe.csv", index=False)

    def summarize(name, d):
        print(f"\n=== {name} ===")
        print("images:", len(d))
        print("patients:", d["patient_id"].nunique() if "patient_id" in d.columns else "n/a")
        if "effusion" in d.columns:
            print("pos rate (image-level):", float(d["effusion"].mean()))
            print("counts:\n", d["effusion"].value_counts().sort_index())

    summarize("EyePACS manifest", manifest)
    summarize("EyePACS train", train_df)
    summarize("EyePACS val", val_df)
    summarize("EyePACS test", test_df)
    summarize("EyePACS probe (balanced)", probe)

    # Additional: patient-level pos rate per split
    def patient_pos_rate(split_ids, name):
        tmp = patient_max_level[patient_max_level["patient_id"].isin(split_ids)]
        print(f"\n--- {name} patient-level ---")
        print("patients:", len(tmp))
        print("pos rate:", float(tmp["y_patient"].mean()))
        print("counts:\n", tmp["y_patient"].value_counts().sort_index())

    patient_pos_rate(train_ids, "TRAIN")
    patient_pos_rate(val_ids, "VAL")
    patient_pos_rate(test_ids, "TEST")

    print("\nWrote:")
    for fn in ["eyepacs_manifest.csv", "eyepacs_train.csv", "eyepacs_val.csv", "eyepacs_test.csv", "eyepacs_train_balanced_probe.csv"]:
        print(out / fn)


if __name__ == "__main__":
    main()
