"""Dataset and transforms for AOI images (grayscale PNG, 512x512)."""
import os

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

# Mean/std of the training images (single channel, pixel/255).
# Recompute with `python src/dataset.py --stats` if the data changes.
MEAN, STD = 0.5, 0.25


class AOIDataset(Dataset):
    """Returns (image tensor [1,H,W], label). Label is -1 for the test set.

    cache=True decodes every PNG once and keeps it in RAM as uint8
    (2,528 x 512 x 512 ~ 660 MB), which makes later epochs much faster on Colab.
    """

    def __init__(self, df, img_dir, transform, cache=False):
        self.ids = df["ID"].tolist()
        self.labels = df["Label"].fillna(-1).astype(int).tolist() if "Label" in df else [-1] * len(df)
        self.img_dir = img_dir
        self.transform = transform
        self.cache = [self._load(i) for i in self.ids] if cache else None

    def _load(self, img_id):
        return Image.open(os.path.join(self.img_dir, img_id)).convert("L")

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        img = self.cache[idx] if self.cache is not None else self._load(self.ids[idx])
        return self.transform(img), self.labels[idx]


def build_transforms(img_size, aug="none"):
    """Augmentation levels (see README / report for the reasoning):

    none  : resize only
    flip  : + horizontal flip, vertical flip
            A horizontal line stays horizontal under either flip, a vertical line stays
            vertical, an edge defect stays on an edge -> labels are preserved.
    full  : flip + small shift/scale + brightness/contrast jitter
            Shift is kept small (5%) so edge defects are not pushed out of the image.

    90-degree rotation (and transpose) is deliberately NOT used: it turns a
    horizontal defect into a vertical one, i.e. it changes the correct label.
    """
    norm = [T.ToTensor(), T.Normalize([MEAN], [STD])]
    resize = [T.Resize((img_size, img_size), antialias=True)]

    if aug == "none":
        train = resize + norm
    elif aug == "flip":
        train = resize + [T.RandomHorizontalFlip(), T.RandomVerticalFlip()] + norm
    elif aug == "full":
        train = resize + [
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            T.RandomAffine(degrees=0, translate=(0.05, 0.05), scale=(0.95, 1.05)),
            T.ColorJitter(brightness=0.2, contrast=0.2),
        ] + norm
    else:
        raise ValueError(f"unknown aug: {aug}")

    return T.Compose(train), T.Compose(resize + norm)


if __name__ == "__main__":
    import argparse
    import sys

    import pandas as pd

    sys.path.insert(0, os.path.dirname(__file__))
    from utils import TRAIN_CSV, TRAIN_IMG_DIR

    p = argparse.ArgumentParser()
    p.add_argument("--stats", action="store_true")
    if p.parse_args().stats:
        df = pd.read_csv(TRAIN_CSV)
        px = np.concatenate([
            np.asarray(Image.open(os.path.join(TRAIN_IMG_DIR, i)).convert("L"), dtype=np.float32).ravel()[::16] / 255
            for i in df["ID"]
        ])
        print(f"MEAN={px.mean():.4f}  STD={px.std():.4f}")
