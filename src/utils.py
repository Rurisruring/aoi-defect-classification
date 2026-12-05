"""Shared helpers: seeding, class names, paths."""
import os
import random

import numpy as np

SEED = 42

CLASS_NAMES = ["Normal", "Void", "Horizontal", "Vertical", "Edge", "Particle"]

# Override with environment variables on Colab, e.g. DATA_DIR=/content/data
DATA_DIR = os.environ.get("DATA_DIR", "data")
TRAIN_CSV = os.path.join(DATA_DIR, "train.csv")
TEST_CSV = os.path.join(DATA_DIR, "test.csv")
TRAIN_IMG_DIR = os.path.join(DATA_DIR, "train_images")
TEST_IMG_DIR = os.path.join(DATA_DIR, "test_images")
SPLIT_CSV = os.path.join("splits", "val_split.csv")


def set_seed(seed: int = SEED) -> None:
    """Fix every source of randomness we control."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass
