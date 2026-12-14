"""Part 1: stratified 80/20 train/validation split with a fixed seed.

Usage:
    python src/make_split.py --train_csv data/train.csv --out splits/val_split.csv
    python src/make_split.py --kfold 5          # bonus: splits/folds.csv (ID, Label, fold)

Output CSV columns: ID, Label, split   (split is "train" or "val")
Every later experiment reads this file, so all models see the same validation set.
"""
import argparse
import os
import sys

import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

sys.path.insert(0, os.path.dirname(__file__))
from utils import CLASS_NAMES, SEED, SPLIT_CSV, TRAIN_CSV  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train_csv", default=TRAIN_CSV)
    p.add_argument("--out", default=SPLIT_CSV)
    p.add_argument("--val_size", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--kfold", type=int, default=0, help="if >0, write splits/folds.csv instead")
    args = p.parse_args()

    df = pd.read_csv(args.train_csv)
    if args.kfold:
        skf = StratifiedKFold(n_splits=args.kfold, shuffle=True, random_state=args.seed)
        df["fold"] = -1
        for k, (_, idx) in enumerate(skf.split(df, df["Label"])):
            df.loc[idx, "fold"] = k
        out = os.path.join("splits", "folds.csv")
        df.to_csv(out, index=False)
        print(pd.crosstab(df["Label"], df["fold"]))
        print(f"-> {out}")
        return

    train_idx, val_idx = train_test_split(
        df.index,
        test_size=args.val_size,
        stratify=df["Label"],  # keep class ratios equal in both parts
        random_state=args.seed,
    )
    df["split"] = "train"
    df.loc[val_idx, "split"] = "val"

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    df.to_csv(args.out, index=False)

    # Sanity check: per-class counts and ratios in each part
    table = pd.crosstab(df["Label"], df["split"])
    table.index = [f"{i} {CLASS_NAMES[i]}" for i in table.index]
    table["val_ratio"] = (table["val"] / table.sum(axis=1)).round(3)
    print(table)
    print(f"\ntrain={len(train_idx)}  val={len(val_idx)}  -> {args.out}")


if __name__ == "__main__":
    main()
