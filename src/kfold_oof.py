"""Bonus: evaluate K-fold training with out-of-fold (OOF) predictions.

    python src/kfold_oof.py --prefix efficientnet_b0_256_flip_e15 --k 5

Each training image is predicted exactly once, by the fold model that did NOT train on it,
so OOF accuracy is measured on all 2,528 images instead of 506 -> a more reliable estimate.
Writes results/kfold/<prefix>/ : oof_preds.csv, fold_scores.csv, confusion_matrix.png
"""
import argparse
import os
import sys

import pandas as pd
from sklearn.metrics import f1_score

sys.path.insert(0, os.path.dirname(__file__))
from evaluate import plot_confusion  # noqa: E402
from utils import CLASS_NAMES  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prefix", required=True)
    p.add_argument("--k", type=int, default=5)
    args = p.parse_args()

    parts, scores = [], []
    for k in range(args.k):
        vp = pd.read_csv(os.path.join("results", "runs", f"{args.prefix}_fold{k}", "val_preds.csv"))
        vp["fold"] = k
        parts.append(vp)
        scores.append({"fold": k, "n": len(vp), "acc": (vp.Label == vp.pred).mean(),
                       "macro_f1": f1_score(vp.Label, vp.pred, average="macro")})
    oof = pd.concat(parts, ignore_index=True)
    sc = pd.DataFrame(scores)

    out = os.path.join("results", "kfold", args.prefix)
    os.makedirs(out, exist_ok=True)
    oof.to_csv(os.path.join(out, "oof_preds.csv"), index=False)
    sc.to_csv(os.path.join(out, "fold_scores.csv"), index=False)

    acc = (oof.Label == oof.pred).mean()
    print(sc.round(4).to_string(index=False))
    print(f"\nper-fold acc: {sc.acc.mean():.4f} ± {sc.acc.std():.4f}")
    print(f"OOF acc on all {len(oof)} images: {acc:.4f}  ({int((oof.Label != oof.pred).sum())} errors)"
          f"   macro-F1 {f1_score(oof.Label, oof.pred, average='macro'):.4f}")
    plot_confusion(oof.Label, oof.pred, os.path.join(out, "confusion_matrix.png"),
                   f"{args.prefix}  {args.k}-fold OOF")
    wrong = oof[oof.Label != oof.pred]
    print("\nOOF errors (true -> pred):")
    print(pd.crosstab(wrong.Label.map(dict(enumerate(CLASS_NAMES))),
                      wrong.pred.map(dict(enumerate(CLASS_NAMES)))).to_string())
    print(f"-> {out}/")


if __name__ == "__main__":
    main()
