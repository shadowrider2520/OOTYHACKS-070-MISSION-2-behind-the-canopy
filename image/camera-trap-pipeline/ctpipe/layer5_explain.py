"""Layer 5: explain each decision so a judge can see *why*.

For every explained crop we produce one panel and one JSON record with four
kinds of evidence:
  1. Grad-CAM heat-map: which pixels pushed the predicted class up.
  2. Calibrated confidence: top-5 probabilities vs the MSP threshold.
  3. Nearest reference crops: the k most similar *training* crops (cosine
     similarity in the fine-tuned embedding space), i.e. "it looks like these".
  4. (optional, --taxonomy-evidence) order/family/genus placement: the fine-tuned model's
     probabilities summed up the tree (default) or zero-shot BioCLIP (--taxonomy-source bioclip),
     so an unknown can still be placed: "not a known species, but most likely
     order Carnivora, family Viverridae".
plus a one-paragraph plain-English rationale built from the above.

Output (in --work/explain): <id>.jpg panels, explanations.json, index.html
"""
from __future__ import annotations

import argparse
import json
import html
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .common import get_device, load_json, load_rgb, save_json
from .model import load_trained


class GradCAM:
    def __init__(self, model):
        self.model = model
        self.act = None
        self.grad = None
        layer = model.backbone.cam_layer
        layer.register_forward_hook(self._fwd)

    def _fwd(self, _m, _i, out):
        out = out[0] if isinstance(out, tuple) else out
        self.act = out
        if out.requires_grad:
            out.register_hook(lambda g: setattr(self, "grad", g))

    def __call__(self, x: torch.Tensor, class_idx: int | None = None):
        self.model.eval()
        x = x.clone().requires_grad_(True)  # keeps the graph alive even with frozen weights
        logits = self.model(x)
        c = int(logits.argmax(1)) if class_idx is None else class_idx
        self.model.zero_grad(set_to_none=True)
        logits[0, c].backward()
        bb = self.model.backbone
        A = bb.tokens_to_grid(self.act.detach())
        G = bb.tokens_to_grid(self.grad.detach())
        w = G.mean((2, 3), keepdim=True)
        cam = F.relu((w * A).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam.cpu().numpy(), logits.detach()


def overlay(img, cam, size):
    import matplotlib.cm as cm

    base = np.asarray(img.resize((size, size))).astype(np.float32) / 255
    heat = cm.jet(cam)[..., :3]
    return np.clip(0.55 * base + 0.45 * heat, 0, 1)


def attention_location(cam: np.ndarray) -> str:
    h, w = cam.shape
    ys, xs = np.nonzero(cam > 0.6)
    if len(xs) == 0:
        return "diffuse"
    v = ["upper", "middle", "lower"][min(2, int(ys.mean() / h * 3))]
    hpos = ["left", "centre", "right"][min(2, int(xs.mean() / w * 3))]
    area = (cam > 0.6).mean()
    return f"{v}-{hpos} of the crop ({area:.0%} of the area)"


class TreePlacement:
    """Taxonomic placement from the FINE-TUNED model: its calibrated class probabilities
    are added up the tree (order -> family -> genus), each rank chosen inside the
    previous one, so the answer is always consistent. No download, and far more
    reliable on camera-trap crops than zero-shot BioCLIP. For an unknown animal the
    probability is spread over its look-alikes, e.g. buffalo + impala + dik-dik ->
    'order Artiodactyla, family Bovidae'."""

    source = "fine-tuned model, probabilities summed up the tree"

    def __init__(self, taxonomy_csv, classes, ranks=("order", "family", "genus")):
        from .taxonomy import load_taxonomy

        tax = load_taxonomy(taxonomy_csv)
        by_label = {str(r["label"]): r for _, r in tax.iterrows()}
        self.rows = [by_label.get(c, {}) for c in classes]
        self.ranks = ranks
        missing = [c for c, r in zip(classes, self.rows) if not len(r)]
        if missing:
            print(f"[layer5] taxonomy has no row for {missing}; they are left out of the tree placement")

    def __call__(self, p):
        out, keep = {}, np.ones(len(self.rows), bool)
        for r in self.ranks:
            scores = {}
            for i, row in enumerate(self.rows):
                v = str(row.get(r, "") or "") if len(row) else ""
                if keep[i] and v:
                    scores[v] = scores.get(v, 0.0) + float(p[i])
            if not scores:
                break
            best = max(scores, key=scores.get)
            out[r] = {"taxon": best, "prob": scores[best]}
            keep &= np.array([len(row) > 0 and str(row.get(r, "") or "") == best for row in self.rows])
        return out


class TaxonomyEvidence:
    source = "zero-shot BioCLIP"
    """Zero-shot taxonomic placement with the *pre-trained* BioCLIP (its text and
    image towers are still aligned; the fine-tuned one may not be).

    Scores the full Linnaean prompt of every KNOWN species, then adds the
    probabilities up the tree, so order / family / genus are always consistent
    with each other (genus inside family inside order). For an unknown animal this
    reads as "not a known species, but probably family Bovidae". Held-out species
    are excluded on purpose: naming them here would leak the answer."""

    def __init__(self, taxonomy_csv, device, classes=None, ranks=("order", "family", "genus")):
        from .backbones import BioClipBackbone
        from .taxonomy import load_taxonomy, prompts_for

        self.bb = BioClipBackbone("bioclip").to(device).eval()
        self.device = device
        tax = load_taxonomy(taxonomy_csv)
        if classes:
            tax = tax[tax["label"].isin(classes)]
        self.rows = [r for _, r in tax.iterrows()]
        self.ranks = ranks
        T = torch.stack([F.normalize(self.bb.encode_text(prompts_for(r), device).mean(0), dim=-1) for r in self.rows])
        self.T = F.normalize(T, dim=-1)

    @torch.no_grad()
    def __call__(self, img):
        x = self.bb.eval_tf(img).unsqueeze(0).to(self.device)
        f = F.normalize(self.bb(x), dim=-1)
        p = (100 * f @ self.T.T).softmax(-1)[0].cpu().numpy()
        out, keep = {}, np.ones(len(self.rows), bool)
        for r in self.ranks:  # walk down the tree: each rank chosen inside the previous one
            scores = {}
            for i, row in enumerate(self.rows):
                if keep[i] and row.get(r):
                    scores[row[r]] = scores.get(row[r], 0.0) + float(p[i])
            if not scores:
                break
            best = max(scores, key=scores.get)
            out[r] = {"taxon": best, "prob": scores[best]}
            keep &= np.array([row.get(r) == best for row in self.rows])
        return out


def rationale(rec, thr, gate="msp"):
    top = rec["top5"][0]
    nn_labels = [n["label"] for n in rec["neighbours"]]
    agree = sum(l == top["label"] for l in nn_labels)
    s = []
    if gate == "knn":
        sim = rec["knn_sim"]
        if rec["is_known"]:
            s.append(f"Classified as **{top['label']}** with calibrated confidence {top['prob']:.2f}. "
                     f"It closely resembles the training photos (similarity {sim:.3f}, known if at least {thr:.3f}).")
        else:
            s.append(f"Flagged **unknown**: it does not closely resemble any training photo (similarity {sim:.3f}, "
                     f"below the {thr:.3f} needed for a known species), so the model refuses to name it. "
                     f"Its closest guess would have been {top['label']} ({top['prob']:.2f}).")
    elif rec["is_known"]:
        s.append(f"Classified as **{top['label']}** with calibrated confidence {top['prob']:.2f} "
                 f"(above the {thr:.2f} known/unknown threshold).")
    else:
        s.append(f"Flagged **unknown**: the highest class probability is {top['prob']:.2f} "
                 f"({top['label']}), below the {thr:.2f} threshold, so the model refuses to name it.")
        if rec.get("cluster") not in (None, -1, -2):
            s.append(f"It was grouped with {rec['cluster_size'] - 1} other unknown crops into "
                     f"candidate group U{rec['cluster']}.")
    if len(rec["top5"]) > 1 and (rec["is_known"] or gate != "knn"):
        s.append(f"Runner-up was {rec['top5'][1]['label']} ({rec['top5'][1]['prob']:.2f}).")
    s.append(f"The model focused on the {rec['attention']}.")
    s.append(f"{agree} of its {len(nn_labels)} most similar reference images are {top['label']} "
             f"(mean similarity {np.mean([n['sim'] for n in rec['neighbours']]):.2f}).")
    if rec.get("taxonomy"):
        t = rec["taxonomy"]
        parts = ", ".join(f"{r} {v['taxon']} ({v['prob']:.2f})" for r, v in t.items())
        src = rec.get("taxonomy_source", "")
        if rec["is_known"]:
            s.append(f"Taxonomic placement ({src}): {parts}.")
        else:
            s.append(f"Where it probably sits in the tree of life ({src}): {parts}; "
                     f"the genus is only the closest KNOWN relative, not a claim about this animal.")
    eco = eco_lines(rec)
    if eco:
        s.append(f"{eco_title(rec)}: " + "; ".join(eco) + ".")
    return " ".join(s)


CHECK_NAME = {"range": "Range (GBIF)", "activity": "Time of day", "site": "Camera site", "burst": "Burst",
              "timestamp": "Camera clock"}


def eco_title(rec):
    pl = rec.get("plausibility") or {}
    only_range = all(c["check"] == "range" for c in pl.get("checks", []))
    return "Ecological check (GBIF range)" if only_range else "Ecological checks"


def eco_lines(rec):
    """Plain-English ecological lines. With only the GBIF range check (default) this is a single line, e.g.
    'tapirus_bairdii: very many records (1,000+) of wild sightings in North & Central America since 2015'."""
    pl = rec.get("plausibility")
    if pl is None:
        return []
    if not rec["is_known"]:
        return ["not applicable: no species was named"]
    order = ["range", "activity", "site", "burst", "timestamp"]
    checks = sorted(pl["checks"], key=lambda c: order.index(c["check"]) if c["check"] in order else 9)
    only_range = all(c["check"] == "range" for c in checks)
    return [c["text"] if only_range else f"{CHECK_NAME.get(c['check'], c['check'])}, {c['status'].upper()}: {c['text']}"
            for c in checks]


def make_panel(img, cam, rec, nbr_paths, out_path, size, thr, gate="msp"):
    import textwrap

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    main = rec.get("rationale_main", rec["rationale"]).replace("**", "")
    text = textwrap.wrap(main, 165)
    eco = eco_lines(rec)
    if eco:
        text += ["", eco_title(rec) + ":"] + [ln for e in eco for ln in textwrap.wrap(e, 160, initial_indent="\u2022 ",
                                                                                      subsequent_indent="   ")]
    TOP = 7.13                                   # inches used by title, images and neighbours
    H = TOP + 0.2 * len(text) + 0.3
    fy = lambda inch: 1 - inch / H               # inches from the top -> figure fraction
    k = len(nbr_paths)
    fig = plt.figure(figsize=(13, H))
    verdict = rec["final_label"].upper() if not rec["is_known"] else rec["final_label"]
    deciding = (f"similarity to training photos {rec['knn_sim']:.3f} (known if \u2265 {thr:.3f})" if gate == "knn"
                else f"calibrated confidence {rec['msp']:.2f} (known if \u2265 {thr:.2f})")
    fig.text(0.5, fy(0.12), f"{verdict}  |  {deciding}", ha="center", va="top", fontsize=14, fontweight="bold")
    pl = rec.get("plausibility")
    if pl and pl["status"] != "not checked":
        col = {"ok": "#1f6f5c", "unusual": "#b26b00", "implausible": "#b3261e"}.get(pl["status"], "#555")
        fig.text(0.5, fy(0.5), f"{eco_title(rec)}: {pl['status'].upper()}", ha="center", va="top", fontsize=10,
                 color=col, fontweight="bold")
    # images on the left, bar chart in its own box on the right with room for its labels
    top = fig.add_gridspec(1, 2, left=0.02, right=0.58, top=fy(0.94), bottom=fy(4.26), wspace=0.08)
    a0 = fig.add_subplot(top[0, 0]); a0.imshow(img.resize((size, size))); a0.set_title("camera-trap crop", fontsize=11)
    a1 = fig.add_subplot(top[0, 1]); a1.imshow(overlay(img, cam, size)); a1.set_title("Grad-CAM: where the model looked", fontsize=11)
    a2 = fig.add_axes([0.74, fy(4.02), 0.24, (4.02 - 0.94) / H])
    labs = [t["label"].replace("_", "\n", 1) for t in rec["top5"]][::-1]  # genus / species on two lines
    probs = [t["prob"] for t in rec["top5"]][::-1]
    a2.barh(labs, probs, color=["#2a7" if rec["is_known"] and i == len(labs) - 1 else "#99a" for i in range(len(labs))])
    a2.set_xlabel("probability", fontsize=9)
    if gate != "knn":
        a2.axvline(thr, c="k", ls="--", lw=1)
        a2.text(thr + 0.015, 0.5, f"known/unknown threshold {thr:.2f}", fontsize=8, rotation=90, va="center",
                transform=a2.get_xaxis_transform())
    a2.set_xlim(0, 1); a2.tick_params(labelsize=8.5); a2.set_title("top-5 calibrated probabilities", fontsize=11)
    for sp in ("top", "right"):
        a2.spines[sp].set_visible(False)
    mid = fig.add_gridspec(1, max(k, 1), left=0.02, right=0.98, top=fy(5.0), bottom=fy(6.81), wspace=0.08)
    for j, (p, n) in enumerate(zip(nbr_paths, rec["neighbours"])):
        a = fig.add_subplot(mid[0, j]); a.imshow(load_rgb(p).resize((size, size)))
        a.set_title(f"{n['label']}\nsimilarity {n['sim']:.2f}", fontsize=9)
    fig.text(0.02, fy(4.47), "most similar training crops", fontsize=10, style="italic", va="center")
    for a in fig.axes:
        if a is not a2:
            a.axis("off")
    for i, line in enumerate(text):
        bold = line.startswith("Ecological check") and line.endswith(":")
        fig.text(0.02, fy(TOP + 0.2 * i), line, va="top", fontsize=10, fontweight="bold" if bold else "normal")
    fig.savefig(out_path, dpi=110); plt.close(fig)


def write_html(records, out: Path):
    cards = []
    for r in records:
        cards.append(
            f'<div class="card {"unk" if not r["is_known"] else ""}"><img src="{html.escape(Path(r["panel"]).name)}">'
            f'<p>{html.escape(r["rationale"]).replace("**", "")}</p></div>'
        )
    out.write_text(
        "<!doctype html><meta charset=utf-8><title>Camera-trap explanations</title>"
        "<style>body{font-family:system-ui;margin:24px;background:#fafafa}"
        ".card{background:#fff;border-left:5px solid #2a7;margin:0 0 18px;padding:10px;box-shadow:0 1px 3px #0002}"
        ".unk{border-color:#d63}img{max-width:100%}p{font-size:14px;line-height:1.45}</style>"
        "<h1>Why the model decided what it decided</h1>" + "".join(cards)
    )


CATEGORY_TEXT = {
    "confident": "confident known species",
    "unknown_far": "unknown: unlike every training photo",
    "borderline": "known, but only just above the threshold",
    "unknown_near": "unknown, only just below the threshold",
    "cluster": "unknown, member of a discovered group",
    "eco_flag": "known, but ecologically unusual",
}


def select_mix(preds, args, work, knn_thr=None):
    """A varied, judge-friendly set: one crop per species / case type, interleaved so that the first
    panels already show the variety (confident known, unknown, borderline, near-threshold, group, eco flag)."""
    score = "knn_sim" if ("knn_sim" in preds and knn_thr is not None) else "msp"
    p = preds.copy()
    p["src"] = p["source_image"].astype(str)
    known, unk = p[p["is_known"]], p[~p["is_known"]]

    def distinct(df, by, n):
        """first n rows with a new value of `by` (species) and a new source photo"""
        out, seen_by, seen_src = [], set(), set()
        for _, r in df.iterrows():
            if (by and r[by] in seen_by) or r["src"] in seen_src:
                continue
            out.append(r); seen_src.add(r["src"])
            if by:
                seen_by.add(r[by])
            if len(out) >= n:
                break
        return out

    # most common species first, each with its most typical (most similar) crop
    order = known["final_label"].value_counts().index.tolist()
    best = known.sort_values(score, ascending=False).drop_duplicates("final_label").set_index("final_label", drop=False)
    cats = {
        "confident": [best.loc[sp] for sp in order[: args.n]],
        "unknown_far": distinct(unk.sort_values(score), None, 2),
        "borderline": distinct(known.sort_values(score), "final_label", 3),
        "unknown_near": distinct(unk.sort_values(score, ascending=False), "pred", 2),
        "cluster": [g.sort_values("cluster_prob", ascending=False).iloc[0] if "cluster_prob" in g else g.iloc[0]
                    for cid, g in unk[unk["cluster"] >= 0].groupby("cluster")],
        "eco_flag": [],
    }
    pl_file = work / "plausibility" / "checks.csv"
    if pl_file.exists():
        pl = pd.read_csv(pl_file)
        flagged = set(pl.loc[pl["status"].isin(["implausible", "unusual"]), "path"])
        cand = known[known["path"].isin(flagged)].sort_values(score, ascending=False)
        cats["eco_flag"] = distinct(cand, "final_label", 2)
    # interleave the categories so any prefix of the list is varied
    rows, used = [], set()
    queues = {k: list(v) for k, v in cats.items()}
    while any(queues.values()) and len(rows) < args.max:
        for k in CATEGORY_TEXT:
            while queues[k]:
                r = queues[k].pop(0)
                if r["path"] not in used:
                    used.add(r["path"]); rows.append(r.copy()); rows[-1]["category"] = k
                    break
            if len(rows) >= args.max:
                break
    out = pd.DataFrame(rows).reset_index(drop=True)
    print("[layer5] selected:", out["category"].value_counts().to_dict())
    return out


def run(args):
    work = Path(args.work)
    out = work / "explain"
    out.mkdir(parents=True, exist_ok=True)
    old = list(out.glob("*.jpg")) + [out / "index.html", out / "explanations.json"]
    for o in old:  # start clean: panels from earlier runs would otherwise mix with the new ones
        o.unlink(missing_ok=True)
    device = get_device(args.device)
    model, meta = load_trained(work / "model", device)
    classes, T, thr = meta["classes"], meta["temperature"], meta["msp_threshold"]
    gate_file = work / "openset" / "gate.json"
    gate = load_json(gate_file) if gate_file.exists() else {"score": "msp", "threshold": thr, "k": 5}
    gscore, gthr, gk = gate["score"], gate["threshold"], gate.get("k", 5)
    preds = pd.read_csv(work / "openset" / "predictions.csv").fillna({"label": ""})
    clusters = {int(c["cluster"][1:]): c for c in load_json(work / "openset" / "clusters.json")}
    gallery = np.load(work / "model" / "gallery.npz", allow_pickle=True)
    G, Gy, Gp = gallery["feats"].astype(np.float32), gallery["y"], gallery["path"]
    G /= np.linalg.norm(G, axis=1, keepdims=True)

    if args.paths:
        sel = preds[preds["path"].isin(args.paths)]
    else:
        sel = select_mix(preds, args, work, gthr if gscore == "knn" else None)

    cam = GradCAM(model)
    taxo = None
    if args.taxonomy_evidence:
        taxo = (TaxonomyEvidence(args.taxonomy, device, classes) if args.taxonomy_source == "bioclip"
                else TreePlacement(args.taxonomy, classes))
    tf = model.backbone.eval_tf
    size = tf.transforms[1].size if hasattr(tf.transforms[1], "size") else 224
    size = size[0] if isinstance(size, (list, tuple)) else size

    pl_file = work / "plausibility" / "checks.csv"
    plaus = pd.read_csv(pl_file).set_index("path") if pl_file.exists() else None
    if plaus is not None:
        print(f"[layer5] adding ecological checks from {pl_file}")

    records = []
    for i, row in enumerate(sel.itertuples(index=False)):
        img = load_rgb(row.path)
        x = tf(img).unsqueeze(0).to(device)
        heat, logits = cam(x)
        with torch.no_grad():
            _, f = model(x, return_features=True)
            f = F.normalize(f.float(), dim=-1).cpu().numpy()[0]
        p = torch.softmax(logits.float().cpu()[0] / T, -1).numpy()
        top = np.argsort(-p)[:5]
        sims = G @ f
        nn = np.argsort(-sims)[: args.k]
        knn_sim = float(np.sort(sims)[-gk:].mean())
        known = (knn_sim >= gthr) if gscore == "knn" else (p[top[0]] >= gthr)
        rec = {
            "path": row.path, "label_gt": row.label, "pred": classes[top[0]], "msp": float(p[top[0]]),
            "is_known": bool(known), "final_label": classes[top[0]] if known else "unknown",
            "knn_sim": knn_sim, "gate": gscore,
            "top5": [{"label": classes[j], "prob": float(p[j])} for j in top],
            "neighbours": [{"label": classes[int(Gy[j])], "sim": float(sims[j]), "path": str(Gp[j])} for j in nn],
            "attention": attention_location(heat),
            "cluster": int(row.cluster) if not pd.isna(row.cluster) else None,
        }
        if rec["cluster"] is not None and rec["cluster"] >= 0 and rec["cluster"] in clusters:
            c = clusters[rec["cluster"]]
            rec["cluster_size"] = c["size"]
            rec["cluster_nearest_known"] = c["nearest_known"]
        if taxo is not None:
            rec["taxonomy"] = taxo(img) if isinstance(taxo, TaxonomyEvidence) else taxo(p)
            rec["taxonomy_source"] = taxo.source
        if plaus is not None and row.path in plaus.index:
            pr = plaus.loc[row.path]
            pr = pr.iloc[0] if isinstance(pr, pd.DataFrame) else pr
            rec["plausibility"] = {"status": pr["status"], "checks": json.loads(pr["checks"])}
        rec["category"] = getattr(row, "category", "")
        rec["rationale"] = rationale(rec, gthr, gscore)
        rec["rationale_main"] = rationale({k: v for k, v in rec.items() if k != "plausibility"}, gthr, gscore)
        rec["panel"] = str(out / f"{i:03d}_{Path(row.path).stem}.jpg")
        make_panel(img, heat, rec, [Gp[j] for j in nn], rec["panel"], size, gthr, gscore)
        records.append(rec)
        print(f"[layer5] {Path(row.path).name}: {rec['final_label']} (msp {rec['msp']:.2f})")

    save_json(records, out / "explanations.json")
    write_html(records, out / "index.html")
    print(f"[layer5] {len(records)} explanations -> {out/'index.html'}")


def add_args(p: argparse.ArgumentParser):
    p.add_argument("--work", default="work")
    p.add_argument("--paths", nargs="*", help="Specific crop paths to explain")
    p.add_argument("--n", type=int, default=6, help="Confident knowns to include")
    p.add_argument("--max", type=int, default=30)
    p.add_argument("--k", type=int, default=5, help="Nearest reference crops to show")
    p.add_argument("--taxonomy", default="configs/taxonomy_nilgiris.csv")
    p.add_argument("--taxonomy-evidence", action="store_true", help="Add order/family/genus placement")
    p.add_argument("--taxonomy-source", default="model", choices=["model", "bioclip"],
                   help="model = fine-tuned classifier's probabilities summed up the tree (default, no download); "
                        "bioclip = zero-shot BioCLIP")
    p.add_argument("--device", default="auto")
