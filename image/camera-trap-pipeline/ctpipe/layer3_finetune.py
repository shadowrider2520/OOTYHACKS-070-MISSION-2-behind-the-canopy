"""Layer 3: fine-tune the winning backbone + a cosine classifier head.

Recipe (LP-FT, Kumar et al. 2022): first train only the head for a few epochs
(linear probe), then unfreeze the backbone and train end-to-end with layer-wise
LR decay. Going straight to full fine-tuning with a random head distorts the
pre-trained features; LP-FT avoids that and usually beats both pure linear
probing and naive fine-tuning, especially out-of-distribution.

Head init:  BioCLIP -> class text embeddings from the taxonomy (zero-shot head)
            DINOv2  -> class-mean prototypes of the training embeddings
After training: temperature scaling on val (calibrated MSP) and an MSP threshold
chosen so that `--tpr` of known val crops are accepted. Both go into meta.json.

Output (in --work/model):
    best.pt, meta.json, gallery.npz (train features for explainability),
    history.csv, curves.png, confusion_val.png, report_test.json
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import WeightedRandomSampler
from tqdm import tqdm

from .common import get_device, load_json, make_loader, save_json, seed_everything
from .model import Classifier, run_model, softmax_np


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    lt, yt = torch.tensor(logits), torch.tensor(y)
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=200)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(lt / log_t.exp(), yt)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.detach().exp().clamp(0.05, 20))


def cosine_schedule(opt, total, warmup):
    def f(step):
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))

    return torch.optim.lr_scheduler.LambdaLR(opt, f)


def init_head(model: Classifier, train_df, args, device):
    bb = model.backbone
    if hasattr(bb, "encode_text") and args.taxonomy and Path(args.taxonomy).exists():
        from .taxonomy import class_text_embeddings, load_taxonomy

        W = class_text_embeddings(bb, model.classes, load_taxonomy(args.taxonomy), device)
        print("[layer3] head initialised from BioCLIP taxonomy text embeddings")
    else:
        loader = make_loader(train_df, bb.eval_tf, {c: i for i, c in enumerate(model.classes)},
                             batch_size=args.batch_size, num_workers=args.num_workers)
        _, feats, y = run_model(model, loader, device)
        W = torch.stack([torch.tensor(feats[y == i].mean(0)) for i in range(len(model.classes))])
        print("[layer3] head initialised from class-mean prototypes")
    model.head.init_from(W.to(device).float())


def train_epoch(model, loader, opt, sched, scaler, device, label_smoothing, clip=1.0):
    model.train()
    tot, n = 0.0, 0
    for x, y, _ in loader:
        x, y = x.to(device), y.to(device)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=scaler is not None):
            loss = F.cross_entropy(model(x), y, label_smoothing=label_smoothing)
        opt.zero_grad(set_to_none=True)
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], clip)
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], clip)
            opt.step()
        sched.step()
        tot += loss.item() * len(y)
        n += len(y)
    return tot / max(1, n)


def evaluate(model, loader, device):
    logits, _, y = run_model(model, loader, device)
    pred = logits.argmax(1)
    return accuracy_score(y, pred), f1_score(y, pred, average="macro"), logits, y


def save_plots(hist: pd.DataFrame, cm, classes, out: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    ax[0].plot(hist["epoch"], hist["train_loss"], label="train loss")
    ax[0].set_xlabel("epoch"); ax[0].legend()
    ax[1].plot(hist["epoch"], hist["val_acc"], label="val acc")
    ax[1].plot(hist["epoch"], hist["val_f1"], label="val macro-F1")
    ax[1].axvline(hist.loc[hist["phase"] == "finetune", "epoch"].min() - 0.5, ls=":", c="grey")
    ax[1].set_ylim(0, 1); ax[1].set_xlabel("epoch"); ax[1].legend()
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(out / "curves.png", dpi=150); plt.close(fig)

    k = len(classes)
    fig, a = plt.subplots(figsize=(0.45 * k + 3, 0.45 * k + 2.5))
    cmn = cm / cm.sum(1, keepdims=True).clip(1)
    a.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    a.set_xticks(range(k), classes, rotation=90, fontsize=7)
    a.set_yticks(range(k), classes, fontsize=7)
    a.set_xlabel("predicted"); a.set_ylabel("true"); a.set_title("Validation confusion (row-normalised)")
    fig.tight_layout(); fig.savefig(out / "confusion_val.png", dpi=150); plt.close(fig)


def run(args):
    seed_everything(args.seed)
    work = Path(args.work)
    out = work / "model"
    out.mkdir(parents=True, exist_ok=True)
    device = get_device(args.device)
    backbone = args.backbone or load_json(work / "winner.json")["winner"]

    df = pd.read_csv(work / "split.csv").fillna({"label": ""})
    tr, va, te = (df[df["split"] == s].reset_index(drop=True) for s in ("train", "val", "test"))
    classes = sorted(tr["label"].unique())
    c2i = {c: i for i, c in enumerate(classes)}
    print(f"[layer3] backbone={backbone}  classes={len(classes)}  train={len(tr)} val={len(va)} test={len(te)}  device={device}")

    model = Classifier(backbone, classes, dropout=args.dropout).to(device)
    bb = model.backbone
    init_head(model, tr, args, device)

    # class-balanced sampling (camera-trap data is extremely long-tailed)
    sampler = None
    if args.balanced:
        counts = tr["label"].value_counts()
        w = tr["label"].map(lambda l: 1.0 / counts[l]).values
        sampler = WeightedRandomSampler(torch.tensor(w, dtype=torch.double), num_samples=len(tr), replacement=True)
    train_loader = make_loader(tr, bb.train_tf, c2i, args.batch_size, shuffle=True, num_workers=args.num_workers, sampler=sampler)
    val_loader = make_loader(va, bb.eval_tf, c2i, args.batch_size, num_workers=args.num_workers)
    scaler = torch.amp.GradScaler("cuda") if device == "cuda" and args.amp else None

    hist, best_f1, bad, best_state = [], -1.0, 0, None
    phases = [("probe", args.probe_epochs, 0), ("finetune", args.epochs, args.unfreeze)]
    epoch = 0
    for phase, n_ep, unfreeze in phases:
        if n_ep <= 0:
            continue
        bb.freeze_all_but_last(unfreeze)
        head_params = list(model.head.parameters())
        groups = [{"params": head_params, "lr": args.head_lr, "weight_decay": 0.0}]
        if unfreeze != 0:
            groups += bb.llrd_param_groups(args.lr, args.llrd, args.weight_decay)
        opt = torch.optim.AdamW(groups)
        steps = n_ep * len(train_loader)
        sched = cosine_schedule(opt, steps, warmup=min(len(train_loader), steps // 10 + 1))
        n_train = sum(p.numel() for g in groups for p in g["params"])
        print(f"[layer3] phase={phase} epochs={n_ep} trainable params={n_train/1e6:.2f}M")
        bad = 0
        for _ in range(n_ep):
            epoch += 1
            t0 = time.time()
            loss = train_epoch(model, train_loader, opt, sched, scaler, device, args.label_smoothing)
            acc, f1, _, _ = evaluate(model, val_loader, device)
            hist.append({"epoch": epoch, "phase": phase, "train_loss": loss, "val_acc": acc, "val_f1": f1})
            print(f"  ep {epoch:3d} [{phase}] loss={loss:.4f} val_acc={acc:.3f} val_f1={f1:.3f} ({time.time()-t0:.0f}s)")
            if f1 > best_f1:
                best_f1, bad = f1, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if phase == "finetune" and bad >= args.patience:
                    print("  early stop")
                    break

    model.load_state_dict(best_state)
    hist = pd.DataFrame(hist)
    hist.to_csv(out / "history.csv", index=False)

    # calibration + MSP threshold on val
    _, _, val_logits, val_y = evaluate(model, val_loader, device)
    T = fit_temperature(val_logits, val_y)
    msp_val = softmax_np(val_logits / T).max(1)
    thr = float(np.quantile(msp_val, 1 - args.tpr))
    print(f"[layer3] best val macro-F1={best_f1:.3f}; temperature={T:.3f}; MSP threshold@{args.tpr:.0%}TPR={thr:.3f}")
    cm = confusion_matrix(val_y, val_logits.argmax(1), labels=range(len(classes)))
    save_plots(hist, cm, classes, out)

    report = {}
    if len(te):
        te_loader = make_loader(te, bb.eval_tf, c2i, args.batch_size, num_workers=args.num_workers)
        acc, f1, logits, y = evaluate(model, te_loader, device)
        report = {"test_acc": acc, "test_macro_f1": f1,
                  "per_class": classification_report(y, logits.argmax(1), labels=range(len(classes)),
                                                     target_names=classes, output_dict=True, zero_division=0)}
        print(f"[layer3] closed-set TEST acc={acc:.3f} macro-F1={f1:.3f}")
    save_json(report, out / "report_test.json")

    # explainability gallery: features of every training crop (eval transform)
    g_loader = make_loader(tr, bb.eval_tf, c2i, args.batch_size, num_workers=args.num_workers)
    _, g_feats, g_y = run_model(model, g_loader, device)
    np.savez_compressed(out / "gallery.npz", feats=g_feats, y=g_y, path=tr["path"].values)

    torch.save(best_state, out / "best.pt")
    save_json({"backbone": backbone, "classes": classes, "temperature": T, "msp_threshold": thr,
               "tpr": args.tpr, "best_val_macro_f1": best_f1, "args": vars(args)}, out / "meta.json")
    print(f"[layer3] saved model to {out}")


def add_args(p: argparse.ArgumentParser):
    p.add_argument("--work", default="work")
    p.add_argument("--backbone", default=None, help="Override layer-2 winner")
    p.add_argument("--taxonomy", default="configs/taxonomy_nilgiris.csv")
    p.add_argument("--probe-epochs", type=int, default=3, help="Head-only epochs before unfreezing (LP-FT)")
    p.add_argument("--epochs", type=int, default=15, help="Fine-tune epochs")
    p.add_argument("--unfreeze", type=int, default=-1, help="-1 = all blocks, N = last N blocks")
    p.add_argument("--lr", type=float, default=2e-5, help="Backbone LR for the top block")
    p.add_argument("--head-lr", type=float, default=1e-3)
    p.add_argument("--llrd", type=float, default=0.75, help="Layer-wise LR decay")
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--balanced", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--patience", type=int, default=4)
    p.add_argument("--tpr", type=float, default=0.95, help="Fraction of known val crops the MSP gate must accept")
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto")
