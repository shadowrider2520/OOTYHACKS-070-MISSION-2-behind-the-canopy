"""Layer 4: known / unknown split with Maximum Softmax Probability, then
HDBSCAN on the unknowns to surface candidate new species / groups.

Known / unknown gate (--score):
    knn (default)  similarity to the training photos: mean cosine similarity of the
                   crop's embedding to its k nearest training crops. Far from every
                   training photo = unknown. Threshold: keep --tpr of known VAL crops.
                   On iWildCam this caught clearly more held-out species than MSP at
                   the same false-alarm rate (it does not rely on the classifier's
                   over-confidence for look-alike species).
    msp            MSP(x) = max_c softmax(logits(x) / T)_c, threshold from layer 3.
Unknowns -> L2-normalised embeddings -> PCA/UMAP -> HDBSCAN

Each unknown cluster is a "discovery": a group of crops the classifier could not
name but that look alike. We report its size, medoid image, the nearest known
species and how far it is from it (novelty), and, when ground truth exists
(held-out species), purity / ARI so you can show judges it really works.

Output (in --work/openset):
    predictions.csv, clusters.json, metrics.json,
    cluster_<k>.jpg montages, embedding_map.png, msp_hist.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import HDBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, roc_auc_score, roc_curve

from .common import get_device, load_rgb, save_json
from .model import energy_np, load_trained, run_model, softmax_np
from .common import make_loader


def reduce(X: np.ndarray, dims: int, method: str, seed: int = 42):
    dims = min(dims, X.shape[0] - 1, X.shape[1])
    if method == "umap":
        try:
            import umap

            return umap.UMAP(n_components=dims, metric="cosine", n_neighbors=min(15, len(X) - 1),
                             min_dist=0.0, random_state=seed).fit_transform(X)
        except ImportError:
            print("[layer4] umap-learn not installed, falling back to PCA")
    return PCA(n_components=dims, random_state=seed).fit_transform(X)


def montage(paths, out, n=16, thumb=128, title=None):
    from PIL import Image, ImageDraw

    paths = list(paths)[:n]
    cols = min(len(paths), 8)
    rows = int(np.ceil(len(paths) / cols))
    top = 22 if title else 0
    canvas = Image.new("RGB", (cols * thumb, rows * thumb + top), "white")
    for i, p in enumerate(paths):
        im = load_rgb(p)
        im.thumbnail((thumb, thumb))
        canvas.paste(im, ((i % cols) * thumb, top + (i // cols) * thumb))
    if title:
        ImageDraw.Draw(canvas).text((4, 4), title, fill="black")
    canvas.save(out, quality=90)


def knn_similarity(X: np.ndarray, G: np.ndarray, k: int = 5, chunk: int = 2048) -> np.ndarray:
    """Mean cosine similarity of each row of X to its k most similar rows of G (both L2-normalised)."""
    k = min(k, len(G))
    out = np.empty(len(X), np.float32)
    for i in range(0, len(X), chunk):
        S = X[i:i + chunk] @ G.T
        out[i:i + chunk] = np.sort(S, 1)[:, -k:].mean(1)
    return out


def knn_gate(work: Path, model, meta, G, args, device) -> float:
    """Threshold on kNN similarity that keeps `tpr` of the known VAL crops (val is never in the gallery)."""
    sp = pd.read_csv(work / "split.csv").fillna({"label": ""})
    val = sp[sp["split"] == "val"].reset_index(drop=True)
    loader = make_loader(val, model.backbone.eval_tf, batch_size=args.batch_size, num_workers=args.num_workers)
    _, vf, _ = run_model(model, loader, device, temperature=meta["temperature"])
    vs = knn_similarity(vf, G, args.k)
    return float(np.quantile(vs, 1 - args.tpr))


def plot_maps(df, feats, out: Path, thr: float, score: str = "msp"):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # score histogram (the score that decides known / unknown)
    col = "knn_sim" if score == "knn" else "msp"
    xlabel = "similarity to nearest training photos (kNN)" if score == "knn" else "max softmax probability"
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    if "gt_known" in df and df["gt_known"].notna().any():
        for flag, name in [(True, "truly known species"), (False, "truly unknown species")]:
            ax.hist(df.loc[df["gt_known"] == flag, col], bins=40, range=(0, 1), alpha=0.6, label=name)
        ax.legend(fontsize=8)
    else:
        ax.hist(df[col], bins=40, range=(0, 1))
    ax.axvline(thr, c="k", ls="--")
    ax.text(thr, ax.get_ylim()[1] * 0.9, f" threshold {thr:.2f}\n <- unknown | known ->", fontsize=8)
    ax.set_xlabel(xlabel); ax.set_ylabel("crops")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(out / "score_hist.png", dpi=150); plt.close(fig)

    # 2-D map
    try:
        import umap

        xy = umap.UMAP(n_components=2, metric="cosine", random_state=0).fit_transform(feats)
    except ImportError:
        from sklearn.manifold import TSNE

        xy = TSNE(2, perplexity=min(30, len(feats) - 1), init="pca", random_state=0).fit_transform(feats)
    df = df.assign(x=xy[:, 0], y=xy[:, 1])
    fig, ax = plt.subplots(figsize=(7, 6))
    k = df[df["is_known"]]
    ax.scatter(k["x"], k["y"], s=8, c="#bbbbbb", label="known (classified)")
    u = df[~df["is_known"]]
    for cid, g in u.groupby("cluster"):
        if cid == -1:
            ax.scatter(g["x"], g["y"], s=10, marker="x", c="#555555", label="unknown, unclustered")
        else:
            ax.scatter(g["x"], g["y"], s=16, label=f"U{cid} (n={len(g)})")
    ax.legend(fontsize=7, loc="best", markerscale=1.5)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("Embedding map: known vs discovered clusters")
    fig.tight_layout(); fig.savefig(out / "embedding_map.png", dpi=150); plt.close(fig)


def run(args):
    work = Path(args.work)
    out = work / "openset"
    out.mkdir(parents=True, exist_ok=True)
    device = get_device(args.device)
    model, meta = load_trained(work / "model", device)
    classes = meta["classes"]
    thr = args.threshold if args.threshold is not None else meta["msp_threshold"]

    if args.crops:
        df = pd.read_csv(args.crops).fillna({"label": ""})
    else:
        sp = pd.read_csv(work / "split.csv").fillna({"label": ""})
        df = sp[sp["split"].isin(["test", "unknown_test"])].reset_index(drop=True)
    print(f"[layer4] {len(df)} crops, MSP threshold={thr:.3f}")

    loader = make_loader(df, model.backbone.eval_tf, batch_size=args.batch_size, num_workers=args.num_workers)
    logits, feats, _ = run_model(model, loader, device, temperature=meta["temperature"])
    probs = softmax_np(logits)
    df["pred"] = [classes[i] for i in probs.argmax(1)]
    df["msp"] = probs.max(1)
    df["energy"] = energy_np(logits)
    top2 = np.sort(probs, 1)[:, -2:] if probs.shape[1] > 1 else np.c_[np.zeros(len(probs)), probs]
    df["margin"] = top2[:, 1] - top2[:, 0]
    gallery = np.load(work / "model" / "gallery.npz", allow_pickle=True)
    G = gallery["feats"].astype(np.float32)
    G /= np.linalg.norm(G, axis=1, keepdims=True)
    df["knn_sim"] = knn_similarity(feats, G, args.k)
    msp_thr = meta["msp_threshold"]
    if args.score == "knn":
        thr = args.threshold if args.threshold is not None else knn_gate(work, model, meta, G, args, device)
        df["is_known"] = df["knn_sim"] >= thr
    else:
        df["is_known"] = df["msp"] >= thr
    print(f"[layer4] known/unknown gate: {args.score}, threshold={thr:.3f}")
    save_json({"score": args.score, "threshold": thr, "k": args.k, "tpr": args.tpr, "msp_threshold": msp_thr},
              out / "gate.json")
    df["final_label"] = np.where(df["is_known"], df["pred"], "unknown")

    # --- HDBSCAN on unknowns ---------------------------------------------------
    df["cluster"] = -2  # -2 = not clustered because known
    unk = np.where(~df["is_known"].values)[0]
    clusters = []
    protos = np.stack([gallery["feats"][gallery["y"] == i].mean(0) for i in range(len(classes))])
    protos /= np.linalg.norm(protos, axis=1, keepdims=True)
    if len(unk) >= max(args.min_cluster_size, 3):
        Z = reduce(feats[unk], args.reduce_dims, args.reduce, args.seed)
        hdb = HDBSCAN(min_cluster_size=args.min_cluster_size, min_samples=args.min_samples,
                      cluster_selection_method=args.selection).fit(Z)
        df.loc[unk, "cluster"] = hdb.labels_
        df.loc[unk, "cluster_prob"] = hdb.probabilities_
        for cid in sorted(set(hdb.labels_) - {-1}):
            idx = unk[hdb.labels_ == cid]
            c = feats[idx].mean(0)
            c /= np.linalg.norm(c)
            medoid = idx[np.argmax(feats[idx] @ c)]
            sims = protos @ c
            nn = int(sims.argmax())
            cohesion = float((feats[idx] @ c).mean())
            info = {
                "cluster": f"U{cid}", "size": int(len(idx)),
                "medoid": df.at[medoid, "path"],
                "nearest_known": classes[nn], "nearest_known_sim": float(sims[nn]),
                "novelty": float(1 - sims[nn]), "cohesion": cohesion,
                "mean_msp": float(df.loc[idx, "msp"].mean()),
                "mean_knn_sim": float(df.loc[idx, "knn_sim"].mean()),
                "members": df.loc[idx, "path"].tolist(),
            }
            if (df.loc[idx, "label"] != "").all():
                vc = df.loc[idx, "label"].value_counts()
                info["gt_majority"], info["gt_purity"] = vc.index[0], float(vc.iloc[0] / len(idx))
            clusters.append(info)
            order = idx[np.argsort(-(feats[idx] @ c))]
            montage(df.loc[order, "path"], out / f"cluster_U{cid}.jpg",
                    title=f"U{cid}: n={len(idx)}, nearest known={classes[nn]} (sim {sims[nn]:.2f})")
        n_noise = int((hdb.labels_ == -1).sum())
        print(f"[layer4] {len(unk)} unknown crops -> {len(clusters)} clusters, {n_noise} unclustered")
    else:
        print(f"[layer4] only {len(unk)} unknown crops; skipping clustering")

    # --- metrics (only when ground truth exists) ------------------------------
    metrics = {"score": args.score, "threshold": thr, "n": len(df), "n_known_pred": int(df["is_known"].sum()),
               "n_unknown_pred": int((~df["is_known"]).sum()), "n_clusters": len(clusters)}
    has_gt = (df["label"] != "").all()
    if has_gt:
        df["gt_known"] = df["label"].isin(classes)
        if df["gt_known"].nunique() == 2:
            metrics["auroc_knn"] = float(roc_auc_score(df["gt_known"], df["knn_sim"]))
            metrics["auroc_msp"] = float(roc_auc_score(df["gt_known"], df["msp"]))
            metrics["auroc_energy"] = float(roc_auc_score(df["gt_known"], df["energy"]))
            fpr, tpr, _ = roc_curve(df["gt_known"], df["knn_sim" if args.score == "knn" else "msp"])
            metrics["fpr_at_95tpr"] = float(fpr[np.searchsorted(tpr, 0.95)])
        metrics["known_flagged_unknown"] = float((~df.loc[df["gt_known"], "is_known"]).mean())
        kn = df[df["gt_known"]]
        metrics["closed_set_acc_on_known"] = float((kn["pred"] == kn["label"]).mean()) if len(kn) else None
        truth = np.where(df["gt_known"], df["label"], "unknown")
        metrics["open_set_acc"] = float((df["final_label"].values == truth).mean())
        metrics["unknown_recall"] = float((~df.loc[~df["gt_known"], "is_known"]).mean()) if (~df["gt_known"]).any() else None
        u = df[(~df["is_known"]) & (~df["gt_known"]) & (df["cluster"] >= -1)]
        if len(u) > 1 and u["label"].nunique() > 1:
            metrics["cluster_ari"] = float(adjusted_rand_score(u["label"], u["cluster"]))
            metrics["cluster_nmi"] = float(normalized_mutual_info_score(u["label"], u["cluster"]))
    for k, v in metrics.items():
        print(f"  {k}: {v:.3f}" if isinstance(v, float) else f"  {k}: {v}")

    df.to_csv(out / "predictions.csv", index=False)
    np.save(out / "features.npy", feats)
    np.save(out / "probs.npy", probs)
    save_json(clusters, out / "clusters.json")
    save_json(metrics, out / "metrics.json")
    if len(df) > 5:
        plot_maps(df, feats, out, thr, args.score)
    print(f"[layer4] wrote {out}")


def add_args(p: argparse.ArgumentParser):
    p.add_argument("--work", default="work")
    p.add_argument("--crops", default=None, help="crops.csv from a layer-1 run on new images (default: test split)")
    p.add_argument("--score", default="knn", choices=["knn", "msp"],
                   help="Known/unknown gate: kNN similarity to training photos (default) or max softmax prob")
    p.add_argument("--k", type=int, default=5, help="Neighbours for the kNN score")
    p.add_argument("--tpr", type=float, default=0.95, help="kNN gate keeps this fraction of known val crops")
    p.add_argument("--threshold", type=float, default=None, help="Override the gate threshold (for the chosen --score)")
    p.add_argument("--min-cluster-size", type=int, default=5)
    p.add_argument("--min-samples", type=int, default=None)
    p.add_argument("--selection", default="eom", choices=["eom", "leaf"])
    p.add_argument("--reduce", default="pca", choices=["pca", "umap"])
    p.add_argument("--reduce-dims", type=int, default=16)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto")
