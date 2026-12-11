"""Evaluate a finished run: metrics table, confusion matrix, learning curves.

    python src/evaluate.py --run baseline_256_none_e30

Reads results/runs/<run>/{history.csv, val_preds.csv}, writes into the same folder:
    metrics.csv          per-class precision / recall / F1 / support
    confusion_matrix.png
    learning_curves.png
"""
import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import classification_report, confusion_matrix  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from utils import CLASS_NAMES  # noqa: E402


def plot_confusion(y, pred, path, title):
    cm = confusion_matrix(y, pred, labels=range(len(CLASS_NAMES)))
    cm_norm = cm / cm.sum(1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm[i, j]}\n{cm_norm[i, j]:.0%}", ha="center", va="center", fontsize=8,
                    color="white" if cm_norm[i, j] > 0.5 else "black")
    ticks = [f"{i} {n}" for i, n in enumerate(CLASS_NAMES)]
    ax.set_xticks(range(len(ticks)), ticks, rotation=35, ha="right")
    ax.set_yticks(range(len(ticks)), ticks)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046, label="row-normalised (recall)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return cm


def plot_curves(h, path, title):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, key in zip(axes, ["loss", "acc"]):
        ax.plot(h["epoch"], h[f"train_{key}"], label="train")
        ax.plot(h["epoch"], h[f"val_{key}"], label="val")
        ax.set_xlabel("epoch")
        ax.set_ylabel(key)
        ax.grid(alpha=0.3)
        ax.legend()
    best = h["val_acc"].idxmax()
    axes[1].axvline(h.loc[best, "epoch"], color="grey", ls="--", lw=1)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    args = p.parse_args()
    d = os.path.join("results", "runs", args.run)

    vp = pd.read_csv(os.path.join(d, "val_preds.csv"))
    y, pred = vp["Label"].values, vp["pred"].values
    rep = classification_report(y, pred, labels=range(len(CLASS_NAMES)), target_names=CLASS_NAMES,
                                output_dict=True, zero_division=0)
    table = pd.DataFrame(rep).T.loc[CLASS_NAMES + ["macro avg", "weighted avg"]]
    table = table[["precision", "recall", "f1-score", "support"]].round(4)
    table.to_csv(os.path.join(d, "metrics.csv"))
    print(f"val accuracy: {(y == pred).mean():.4f}\n")
    print(table.to_string())

    cm = plot_confusion(y, pred, os.path.join(d, "confusion_matrix.png"), f"{args.run}  (val)")
    off = [(cm[i, j], CLASS_NAMES[i], CLASS_NAMES[j]) for i in range(6) for j in range(6) if i != j and cm[i, j]]
    print("\nmost confused (true -> pred):")
    for c, t, pr in sorted(off, reverse=True)[:5]:
        print(f"  {t:>10} -> {pr:<10} {c}")

    h = pd.read_csv(os.path.join(d, "history.csv"))
    plot_curves(h, os.path.join(d, "learning_curves.png"), args.run)
    gap = h["train_acc"].iloc[-1] - h["val_acc"].iloc[-1]
    print(f"\nfinal train acc {h['train_acc'].iloc[-1]:.4f}, val acc {h['val_acc'].iloc[-1]:.4f}, gap {gap:+.4f}")
    print(f"figures -> {d}/")


if __name__ == "__main__":
    main()
