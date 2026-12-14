"""Load a trained run and predict, with optional test-time augmentation (TTA).

TTA uses the same label-preserving transforms as training (Part 3 rule):
identity, horizontal flip, vertical flip, both flips. No 90-degree rotation.
"""
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
from models import build_model  # noqa: E402


def load_run(run, device):
    """Rebuild the model from results/runs/<run>/config.json and load outputs/<run>/best.pth."""
    with open(os.path.join("results", "runs", run, "config.json")) as f:
        cfg = json.load(f)
    model = build_model(cfg["model"], pretrained=False)
    state = torch.load(os.path.join("outputs", run, "best.pth"), map_location=device)
    model.load_state_dict(state)
    return model.to(device).eval(), cfg


TTA_OPS = {
    "id": lambda x: x,
    "hflip": lambda x: torch.flip(x, dims=[3]),
    "vflip": lambda x: torch.flip(x, dims=[2]),
    "hvflip": lambda x: torch.flip(x, dims=[2, 3]),
}


@torch.no_grad()
def predict_probs(model, loader, device, tta=False):
    """Return softmax probabilities [N, C]. With tta=True, average over the 4 flips."""
    ops = list(TTA_OPS.values()) if tta else [TTA_OPS["id"]]
    out = []
    for x, _ in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            p = sum(torch.softmax(model(op(x)).float(), 1) for op in ops) / len(ops)
        out.append(p.cpu())
    return torch.cat(out).numpy()
