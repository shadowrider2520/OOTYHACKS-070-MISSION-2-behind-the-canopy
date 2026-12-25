"""Layer 2: embed crops with BioCLIP and DINOv2, compare, pick the winner.

Both backbones are scored the same way on the same split, with frozen weights:
  * linear probe (logistic regression on train, scored on val)  -> accuracy, macro-F1
  * k-NN (k=5, cosine)                                          -> accuracy
  * silhouette of species clusters                              -> how separable the space is
  * open-set AUROC (MSP of the linear probe, val vs unknown_test)
  * BioCLIP only: zero-shot accuracy from taxonomy text, no training at all

The winner (highest macro-F1 by default, AUROC as tie-break) is written to
winner.json and is what layer 3 fine-tunes.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, silhouette_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from .backbones import load_backbone
from .common import get_device, make_loader, make_split, save_json


def ensure_split(work: Path, holdout: list[str], seed: int = 42) -> pd.DataFrame:
    sp = work / "split.csv"
    if sp.exists():
        return pd.read_csv(sp).fillna({"label": ""})
    crops = pd.read_csv(work / "crops.csv").fillna({"label": ""})
    df = make_split(crops, holdout_classes=holdout, seed=seed)
    df.to_csv(sp, index=False)
    print(f"[split] {df['split'].value_counts().to_dict()}  (held-out as unknown: {holdout})")
    return df


@torch.no_grad()
def extract(backbone, df, device, batch_size=64, num_workers=2):
    backbone.eval().to(device)
    loader = make_loader(df, backbone.eval_tf, batch_size=batch_size, num_workers=num_workers)
    out = []
    for x, _, _ in tqdm(loader, desc=f"embed[{backbone.name}]"):
        out.append(F.normalize(backbone(x.to(device)).float(), dim=-1).cpu())
    return torch.cat(out).numpy()


def evaluate_embeddings(E, df, classes):
    c2i = {c: i for i, c in enumerate(classes)}
    tr, va, unk = (df["split"] == s for s in ("train", "val", "unknown_test"))
    ytr = df.loc[tr, "label"].map(c2i).values
    yva = df.loc[va, "label"].map(c2i).values
    sc = StandardScaler().fit(E[tr.values])
    lr = LogisticRegression(max_iter=3000, class_weight="balanced")
    lr.fit(sc.transform(E[tr.values]), ytr)
    p_va = lr.predict_proba(sc.transform(E[va.values]))
    pred = lr.classes_[p_va.argmax(1)]
    knn = KNeighborsClassifier(n_neighbors=min(5, tr.sum()), metric="cosine").fit(E[tr.values], ytr)
    m = {
        "linear_acc": accuracy_score(yva, pred),
        "linear_macro_f1": f1_score(yva, pred, average="macro"),
        "knn_acc": accuracy_score(yva, knn.predict(E[va.values])),
    }
    known = tr | va
    yk = df.loc[known, "label"].map(c2i).values
    if len(set(yk)) > 1:
        m["silhouette"] = float(silhouette_score(E[known.values], yk, metric="cosine"))
    if unk.sum() > 0:
        p_unk = lr.predict_proba(sc.transform(E[unk.values]))
        msp = np.r_[p_va.max(1), p_unk.max(1)]
        is_known = np.r_[np.ones(va.sum()), np.zeros(unk.sum())]
        m["openset_auroc_msp"] = float(roc_auc_score(is_known, msp))
    return m


def zero_shot(backbone, E, df, classes, taxonomy_csv, device):
    from .taxonomy import class_text_embeddings, load_taxonomy

    tax = load_taxonomy(taxonomy_csv)
    T = class_text_embeddings(backbone, classes, tax, device).cpu().numpy()
    va = (df["split"] == "val").values
    pred = (E[va] @ T.T).argmax(1)
    y = df.loc[va, "label"].map({c: i for i, c in enumerate(classes)}).values
    return {"zeroshot_acc": accuracy_score(y, pred), "zeroshot_macro_f1": f1_score(y, pred, average="macro")}


def plot_comparison(res: pd.DataFrame, path: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cols = [c for c in ["linear_macro_f1", "linear_acc", "knn_acc", "openset_auroc_msp", "zeroshot_acc"] if c in res]
    fig, ax = plt.subplots(figsize=(1.6 * len(cols) + 2, 3.6))
    w = 0.8 / len(res)
    for i, (name, row) in enumerate(res.iterrows()):
        ax.bar(np.arange(len(cols)) + i * w, [row.get(c, np.nan) for c in cols], w, label=name)
    ax.set_xticks(np.arange(len(cols)) + w * (len(res) - 1) / 2, cols, rotation=15)
    ax.set_ylim(0, 1)
    ax.set_title("Frozen-embedding comparison (val split)")
    ax.legend()
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run(args):
    work = Path(args.work)
    device = get_device(args.device)
    df = ensure_split(work, args.holdout, args.seed)
    use = df[df["split"].isin(["train", "val", "unknown_test"])].reset_index(drop=True)
    classes = sorted(use.loc[use["split"] == "train", "label"].unique())
    print(f"[layer2] {len(classes)} known classes, {len(use)} crops, device={device}")

    results = {}
    for name in args.backbones:
        bb = load_backbone(name)
        E = extract(bb, use, device, args.batch_size, args.num_workers)
        np.savez_compressed(work / f"emb_{name}.npz", emb=E, path=use["path"].values,
                            label=use["label"].values, split=use["split"].values)
        m = evaluate_embeddings(E, use, classes)
        if hasattr(bb, "encode_text") and args.taxonomy:
            m.update(zero_shot(bb, E, use, classes, args.taxonomy, device))
        m["dim"] = E.shape[1]
        results[name] = m
        print(f"[layer2] {name}: " + ", ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in m.items()))
        del bb
        if device == "cuda":
            torch.cuda.empty_cache()

    res = pd.DataFrame(results).T
    res.to_csv(work / "embedding_comparison.csv")
    plot_comparison(res, work / "embedding_comparison.png")
    key = args.select_by if args.select_by in res else "linear_macro_f1"
    tie = "openset_auroc_msp" if "openset_auroc_msp" in res else key
    winner = res.sort_values([key, tie], ascending=False).index[0]
    save_json({"winner": winner, "selected_by": key, "results": results}, work / "winner.json")
    print(f"\n[layer2] WINNER: {winner}  (by {key})\n{res.round(3).to_string()}")
    return winner


def add_args(p: argparse.ArgumentParser):
    p.add_argument("--work", default="work")
    p.add_argument("--backbones", nargs="+", default=["bioclip", "dinov2_b"],
                   help="any of: bioclip bioclip2 dinov2_s dinov2_b dinov2_l dinov2_b_reg debug")
    p.add_argument("--taxonomy", default="configs/taxonomy_nilgiris.csv")
    p.add_argument("--holdout", nargs="*", default=[],
                   help="Species to hide from training and treat as 'unknown' (open-set test)")
    p.add_argument("--select-by", default="linear_macro_f1")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto")
