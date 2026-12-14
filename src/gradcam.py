"""Part 4: Grad-CAM on validation images. Is the model looking at the defect?

    python src/gradcam.py --run efficientnet_b0_256_flip_e15
    python src/gradcam.py --run baseline_256_none_e30 --ids train_00118.png train_00125.png

Default image choice: every misclassified val image of the run, plus one correctly
classified image per class. The heat map explains the PREDICTED class.
Writes results/figures/gradcam_<run>.png.
"""
import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from PIL import Image  # noqa: E402
from pytorch_grad_cam import GradCAM  # noqa: E402
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from dataset import build_transforms  # noqa: E402
from infer import load_run  # noqa: E402
from utils import CLASS_NAMES, SEED, TRAIN_IMG_DIR  # noqa: E402


def target_layer(model, name):
    """Last convolutional feature map: high-level features that still have spatial layout."""
    if name == "baseline":
        return model.features[-1]
    if hasattr(model, "layer4"):          # ResNet
        return model.layer4[-1]
    if hasattr(model, "bn2"):             # timm EfficientNet: conv_head -> bn2 (+act)
        return model.bn2
    return [m for m in model.modules() if isinstance(m, nn.Conv2d)][-1]


def pick_images(run, max_wrong=6, n_correct=1):
    vp = pd.read_csv(os.path.join("results", "runs", run, "val_preds.csv"))
    wrong = vp[vp["Label"] != vp["pred"]].head(max_wrong)
    right = vp[vp["Label"] == vp["pred"]].groupby("Label").sample(n_correct, random_state=SEED)
    return pd.concat([wrong, right])["ID"].tolist(), vp.set_index("ID")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--ids", nargs="*", default=None)
    p.add_argument("--max_wrong", type=int, default=6)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_run(args.run, device)
    _, tf = build_transforms(cfg["img_size"])
    ids, vp = pick_images(args.run, args.max_wrong)
    if args.ids:
        ids = args.ids

    cam = GradCAM(model=model, target_layers=[target_layer(model, cfg["model"])])
    n = len(ids)
    fig, axes = plt.subplots(2, n, figsize=(2.6 * n, 6.2), gridspec_kw={"hspace": 0.35})
    axes = np.array(axes).reshape(2, n)
    for k, img_id in enumerate(ids):
        img = Image.open(os.path.join(TRAIN_IMG_DIR, img_id)).convert("L")
        x = tf(img).unsqueeze(0).to(device)
        with torch.no_grad():
            pred = int(model(x).argmax(1))
        heat = cam(input_tensor=x, targets=[ClassifierOutputTarget(pred)])[0]
        shown = np.asarray(img.resize(heat.shape[::-1]), dtype=np.float32) / 255

        true = int(vp.loc[img_id, "Label"]) if img_id in vp.index else -1
        ok = "✓" if pred == true else "✗"
        axes[0, k].imshow(shown, cmap="gray", vmin=0, vmax=1)
        axes[0, k].set_title(f"{img_id}\nT: {CLASS_NAMES[true] if true >= 0 else '?'}", fontsize=8)
        axes[1, k].imshow(shown, cmap="gray", vmin=0, vmax=1)
        axes[1, k].imshow(heat, cmap="jet", alpha=0.45, vmin=0, vmax=1)
        axes[1, k].set_title(f"P: {CLASS_NAMES[pred]} {ok}", fontsize=9,
                             color="black" if pred == true else "red")
        for ax in axes[:, k]:
            ax.set_xticks([])
            ax.set_yticks([])
    axes[0, 0].set_ylabel("input")
    axes[1, 0].set_ylabel("Grad-CAM (pred)")
    fig.suptitle(f"Grad-CAM — {args.run}")
    fig.tight_layout()
    out = os.path.join("results", "figures", f"gradcam_{args.run}.png")
    fig.savefig(out, dpi=150)
    print(f"{n} images -> {out}")


if __name__ == "__main__":
    main()
