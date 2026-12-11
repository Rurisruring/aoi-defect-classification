"""Train one model and log the run.

Examples
    # Part 2 baseline (from scratch)
    python src/train.py --model baseline --img_size 256 --aug none --epochs 30 --lr 1e-3
    # Part 3 transfer learning
    python src/train.py --model resnet18 --img_size 256 --aug flip --epochs 15
    python src/train.py --model efficientnet_b0 --img_size 256 --aug full --epochs 15

Writes
    outputs/<run>/best.pth              best weights by val accuracy   (git-ignored)
    results/runs/<run>/history.csv      per-epoch loss / accuracy
    results/runs/<run>/val_preds.csv    best model's predictions + probabilities on val
    results/runs/<run>/config.json
    results/experiments.csv             one row appended per run (Part 3 experiment log)
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(__file__))
from dataset import AOIDataset, build_transforms  # noqa: E402
from models import build_model, count_params  # noqa: E402
from utils import SEED, SPLIT_CSV, TRAIN_IMG_DIR, set_seed  # noqa: E402

FOLDS_CSV = os.path.join("splits", "folds.csv")


def get_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="baseline")
    p.add_argument("--no_pretrained", action="store_true")
    p.add_argument("--img_size", type=int, default=256)
    p.add_argument("--aug", default="none", choices=["none", "flip", "full"])
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--bs", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--fold", type=int, default=-1, help="-1: use val_split.csv; k>=0: use fold k of folds.csv")
    p.add_argument("--extra_train", default="", help="CSV of extra (ID, Label) rows, e.g. pseudo-labels")
    p.add_argument("--extra_img_dir", default="")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--cache", action="store_true", help="keep decoded train/val images in RAM")
    p.add_argument("--name", default="", help="run name (auto if empty)")
    p.add_argument("--max_batches", type=int, default=0, help="debug: stop each epoch early")
    return p.parse_args(argv)


def load_split(fold):
    if fold < 0:
        df = pd.read_csv(SPLIT_CSV)
        return df[df.split == "train"], df[df.split == "val"]
    df = pd.read_csv(FOLDS_CSV)
    return df[df.fold != fold], df[df.fold == fold]


def run_epoch(model, loader, device, criterion, optimizer=None, scaler=None, max_batches=0):
    train = optimizer is not None
    model.train(train)
    total_loss, correct, n = 0.0, 0, 0
    all_probs, all_labels = [], []
    with torch.set_grad_enabled(train):
        for b, (x, y) in enumerate(loader):
            if max_batches and b >= max_batches:
                break
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                logits = model(x)
                loss = criterion(logits, y)
            if train:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            total_loss += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            n += len(y)
            if not train:
                all_probs.append(torch.softmax(logits.float(), 1).cpu().numpy())
                all_labels.append(y.cpu().numpy())
    out = {"loss": total_loss / n, "acc": correct / n}
    if not train:
        out["probs"] = np.concatenate(all_probs)
        out["labels"] = np.concatenate(all_labels)
    return out


def main(argv=None):
    args = get_args(argv)
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"

    run = args.name or f"{args.model}_{args.img_size}_{args.aug}_e{args.epochs}" + (
        f"_fold{args.fold}" if args.fold >= 0 else "") + (
        "_pseudo" if args.extra_train else "")
    out_dir, res_dir = os.path.join("outputs", run), os.path.join("results", "runs", run)
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(res_dir, exist_ok=True)

    # ---- data ----
    tr_df, va_df = load_split(args.fold)
    tf_train, tf_eval = build_transforms(args.img_size, args.aug)
    train_ds = AOIDataset(tr_df, TRAIN_IMG_DIR, tf_train, cache=args.cache)
    if args.extra_train:
        from torch.utils.data import ConcatDataset
        extra = AOIDataset(pd.read_csv(args.extra_train), args.extra_img_dir, tf_train)
        train_ds = ConcatDataset([train_ds, extra])
        print(f"+ {len(extra)} extra training images from {args.extra_train}")
    val_ds = AOIDataset(va_df, TRAIN_IMG_DIR, tf_eval, cache=args.cache)
    g = torch.Generator().manual_seed(args.seed)
    train_dl = DataLoader(train_ds, args.bs, shuffle=True, num_workers=args.workers,
                          pin_memory=True, drop_last=True, generator=g)
    val_dl = DataLoader(val_ds, args.bs * 2, shuffle=False, num_workers=args.workers, pin_memory=True)

    # ---- model ----
    model = build_model(args.model, pretrained=not args.no_pretrained).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    print(f"run={run}  device={gpu}  params={count_params(model)/1e6:.2f}M  "
          f"train={len(train_ds)}  val={len(val_ds)}")

    # ---- train ----
    history, best_acc, best = [], -1.0, None
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        te = time.time()
        tr = run_epoch(model, train_dl, device, criterion, optimizer, scaler, args.max_batches)
        va = run_epoch(model, val_dl, device, criterion, max_batches=args.max_batches)
        scheduler.step()
        history.append({"epoch": ep, "train_loss": tr["loss"], "train_acc": tr["acc"],
                        "val_loss": va["loss"], "val_acc": va["acc"],
                        "lr": optimizer.param_groups[0]["lr"], "sec": time.time() - te})
        flag = ""
        if va["acc"] > best_acc:
            best_acc, best = va["acc"], va
            torch.save(model.state_dict(), os.path.join(out_dir, "best.pth"))
            flag = " *"
        print(f"ep {ep:2d}  train {tr['loss']:.4f}/{tr['acc']:.4f}  "
              f"val {va['loss']:.4f}/{va['acc']:.4f}  {time.time()-te:.0f}s{flag}")
    train_min = (time.time() - t0) / 60

    # ---- save logs ----
    pd.DataFrame(history).to_csv(os.path.join(res_dir, "history.csv"), index=False)
    n = len(best["labels"])
    vp = pd.DataFrame(best["probs"], columns=[f"p{i}" for i in range(best["probs"].shape[1])])
    vp.insert(0, "pred", best["probs"].argmax(1))
    vp.insert(0, "Label", best["labels"])
    vp.insert(0, "ID", va_df["ID"].values[:n])
    vp.to_csv(os.path.join(res_dir, "val_preds.csv"), index=False)
    with open(os.path.join(res_dir, "config.json"), "w") as f:
        json.dump(vars(args) | {"run": run, "gpu": gpu}, f, indent=2)

    macro_f1 = f1_score(vp["Label"], vp["pred"], average="macro")
    row = {"time": datetime.now().strftime("%Y-%m-%d %H:%M"), "run": run, "model": args.model,
           "pretrained": args.model != "baseline" and not args.no_pretrained,
           "img_size": args.img_size, "aug": args.aug, "epochs": args.epochs, "lr": args.lr,
           "fold": args.fold, "best_val_acc": round(best_acc, 4), "val_macro_f1": round(macro_f1, 4),
           "train_min": round(train_min, 1), "gpu": gpu}
    log = os.path.join("results", "experiments.csv")
    pd.DataFrame([row]).to_csv(log, mode="a", header=not os.path.exists(log), index=False)
    print(f"\nbest val acc {best_acc:.4f}  macro-F1 {macro_f1:.4f}  time {train_min:.1f} min")
    print(f"weights -> {out_dir}/best.pth   logs -> {res_dir}/")
    return run


if __name__ == "__main__":
    main()
