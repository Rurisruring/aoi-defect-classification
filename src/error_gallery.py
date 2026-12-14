"""Part 4: gallery of misclassified validation images, collected from one or more runs.

    python src/error_gallery.py --runs efficientnet_b0_256_flip_e15 baseline_256_none_e30 --max 12

Writes results/figures/error_gallery.png and results/error_list.csv.
Images are listed best run first, so the best model's errors are always shown.
"""
import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from utils import CLASS_NAMES, TRAIN_IMG_DIR  # noqa: E402


def collect_errors(runs):
    rows = []
    for run in runs:
        vp = pd.read_csv(os.path.join("results", "runs", run, "val_preds.csv"))
        probs = vp[[f"p{i}" for i in range(len(CLASS_NAMES))]].values
        for i in np.where(vp["Label"] != vp["pred"])[0]:
            r = vp.iloc[i]
            rows.append({"run": run, "ID": r["ID"], "true": int(r["Label"]), "pred": int(r["pred"]),
                         "conf_pred": probs[i, int(r["pred"])], "conf_true": probs[i, int(r["Label"])]})
    df = pd.DataFrame(rows)
    # mark images that more than one run gets wrong
    df["n_runs_wrong"] = df.groupby("ID")["run"].transform("count")
    return df


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True, help="best run first")
    p.add_argument("--max", type=int, default=12)
    p.add_argument("--cols", type=int, default=4)
    args = p.parse_args()

    df = collect_errors(args.runs)
    df.to_csv(os.path.join("results", "error_list.csv"), index=False)
    print(f"{len(df)} errors in total")
    print(df.groupby("run").size().to_string(), "\n")
    print(pd.crosstab(df["true"].map(dict(enumerate(CLASS_NAMES))),
                      df["pred"].map(dict(enumerate(CLASS_NAMES)))).to_string())

    show = df.drop_duplicates("ID").head(args.max)
    rows = int(np.ceil(len(show) / args.cols))
    fig, axes = plt.subplots(rows, args.cols, figsize=(args.cols * 3, rows * 3.4))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for ax, (_, r) in zip(axes, show.iterrows()):
        ax.imshow(Image.open(os.path.join(TRAIN_IMG_DIR, r["ID"])), cmap="gray", vmin=0, vmax=255)
        both = " (both)" if r["n_runs_wrong"] > 1 else ""
        ax.set_title(f"T: {CLASS_NAMES[r['true']]}  P: {CLASS_NAMES[r['pred']]}\n"
                     f"p={r['conf_pred']:.2f}  {r['run'].split('_')[0]}{both}\n{r['ID']}", fontsize=8)
    fig.suptitle("Misclassified validation images (T = true, P = predicted, p = confidence)")
    fig.tight_layout()
    out = os.path.join("results", "figures", "error_gallery.png")
    fig.savefig(out, dpi=150)
    print(f"\n{len(show)} images -> {out}")


if __name__ == "__main__":
    main()
