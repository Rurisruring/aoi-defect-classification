"""Part 5 (+ bonus TTA / ensemble): predict the test set and write a submission CSV.

    # single model
    python src/predict.py --runs efficientnet_b0_256_flip_e15 --out submissions/sub_effb0.csv
    # single model + TTA, and measure TTA on the validation set first
    python src/predict.py --runs efficientnet_b0_256_flip_e15 --tta --eval_val --out submissions/sub_effb0_tta.csv
    # ensemble of several runs (e.g. the 5 K-fold models), probabilities are averaged
    python src/predict.py --runs effb0_fold0 effb0_fold1 ... --tta --out submissions/sub_kfold_tta.csv

Output: CSV with columns ID, Label (int 0-5), same row order as test.csv.
Also saves the averaged probabilities next to it (*_probs.csv), used by pseudo-labelling.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(__file__))
from dataset import AOIDataset, build_transforms  # noqa: E402
from infer import load_run, predict_probs  # noqa: E402
from utils import CLASS_NAMES, SPLIT_CSV, TEST_CSV, TEST_IMG_DIR, TRAIN_IMG_DIR  # noqa: E402


def probs_for(run, df, img_dir, device, tta, bs, workers):
    model, cfg = load_run(run, device)
    _, tf = build_transforms(cfg["img_size"])
    dl = DataLoader(AOIDataset(df, img_dir, tf), bs, shuffle=False, num_workers=workers, pin_memory=True)
    return predict_probs(model, dl, device, tta=tta)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--tta", action="store_true", help="average over h/v flips (label-preserving only)")
    p.add_argument("--eval_val", action="store_true",
                   help="report val accuracy with and without TTA (only for runs trained on val_split.csv)")
    p.add_argument("--out", default="submissions/submission.csv")
    p.add_argument("--bs", type=int, default=64)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.eval_val:
        split = pd.read_csv(SPLIT_CSV)
        va = split[split.split == "val"].reset_index(drop=True)
        for tta in (False, True):
            pr = np.mean([probs_for(r, va, TRAIN_IMG_DIR, device, tta, args.bs, args.workers)
                          for r in args.runs], axis=0)
            acc = (pr.argmax(1) == va["Label"].values).mean()
            print(f"val acc  TTA={'on ' if tta else 'off'}: {acc:.4f}  ({int((pr.argmax(1) != va['Label']).sum())} errors)")

    test = pd.read_csv(TEST_CSV)
    probs = []
    for r in args.runs:
        print(f"predicting test with {r}  (TTA={'on' if args.tta else 'off'})")
        probs.append(probs_for(r, test, TEST_IMG_DIR, device, args.tta, args.bs, args.workers))
    probs = np.mean(probs, axis=0)

    sub = pd.DataFrame({"ID": test["ID"], "Label": probs.argmax(1).astype(int)})
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    sub.to_csv(args.out, index=False)
    pd.DataFrame(probs, columns=[f"p{i}" for i in range(probs.shape[1])]).assign(ID=test["ID"]).to_csv(
        args.out.replace(".csv", "_probs.csv"), index=False)

    dist = sub["Label"].value_counts().sort_index()
    print(f"\n{len(sub)} rows -> {args.out}")
    print("predicted class distribution:")
    for k, v in dist.items():
        print(f"  {k} {CLASS_NAMES[k]:<10} {v:5d}  ({v/len(sub):.1%})")


if __name__ == "__main__":
    main()
