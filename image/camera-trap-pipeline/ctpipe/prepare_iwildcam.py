"""Layer 0: turn the WILDS iWildCam v2.0 release into the folder layout the
pipeline expects, pick the species to train on and the 2 to hide as "unknown".

WILDS layout (after extracting iwildcam_v2.0.tar.gz):
    iwildcam_v2.0/metadata.csv     split, filename, y, location_remapped, seq_id, datetime, ...
    iwildcam_v2.0/categories.csv   y, category_id, name   (name = scientific name, lower case)
    iwildcam_v2.0/train/<filename> every image, whatever its split

We:
  * drop non-animal classes (empty, human, vehicle, ...),
  * keep the `--top` most frequent species that have >= `--min-images` images,
  * cap each species at `--per-class` images (sampled across many sequences),
  * symlink the images into out/<species_label>/ (no copying, saves Kaggle disk),
  * write meta.csv (path, label, group=sequence id, location) so splits never put
    frames of one camera burst in both train and test,
  * write labels.txt (for the GBIF taxonomy filler) and holdout.txt.

Holdout: by default the species ranked 4th and 9th by frequency, i.e. common
enough to form a cluster but never seen in training. Override with --holdout.
"""
from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

import pandas as pd

NON_ANIMAL = re.compile(r"^(empty|human|homo sapiens|vehicle|motorcycle|car|truck|bicycle|unknown|start|end|misfire|.*\bsp\.?$)", re.I)


def label_of(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")


def read_meta(root: Path) -> pd.DataFrame:
    meta = pd.read_csv(root / "metadata.csv")
    cats = pd.read_csv(root / "categories.csv")
    cats.columns = [c.lower() for c in cats.columns]
    name_col = "name" if "name" in cats.columns else cats.columns[-1]
    meta = meta.merge(cats[["y", name_col]].rename(columns={name_col: "species"}), on="y", how="left")
    group = "seq_id" if "seq_id" in meta.columns else "location_remapped"
    meta["group"] = meta[group].astype(str)
    meta["location"] = meta.get("location_remapped", "")
    return meta


def run(args):
    root = Path(args.root)
    out = Path(args.out)
    meta = read_meta(root)
    meta = meta[~meta["species"].fillna("empty").str.match(NON_ANIMAL)]
    counts = meta["species"].value_counts()
    counts = counts[counts >= args.min_images]
    species = list(counts.index[: args.top])
    if args.include:
        species += [s for s in args.include if s not in species]
    print(f"[prepare] {len(counts)} species with >= {args.min_images} images; using {len(species)}")

    if args.holdout:
        holdout = [label_of(h) for h in args.holdout]
    else:
        ranks = [r for r in args.holdout_ranks if r < len(species)]
        holdout = [label_of(species[r]) for r in ranks]

    rows = []
    for sp in species:
        sub = meta[meta["species"] == sp]
        # spread the cap across sequences: one frame per sequence first, then more
        sub = sub.sample(frac=1, random_state=args.seed)
        sub = sub.assign(_r=sub.groupby("group").cumcount()).sort_values("_r").head(args.per_class)
        lab = label_of(sp)
        d = out / lab
        d.mkdir(parents=True, exist_ok=True)
        for fn, grp, loc in sub[["filename", "group", "location"]].itertuples(index=False):
            src = (root / "train" / fn).resolve()
            dst = d / fn
            if not dst.exists():
                if args.copy:
                    import shutil

                    shutil.copy2(src, dst)
                else:
                    os.symlink(src, dst)
            rows.append({"path": str(dst), "label": lab, "group": grp, "location": loc, "species": sp})

    df = pd.DataFrame(rows)
    df.to_csv(out / "meta.csv", index=False)
    (out / "labels.txt").write_text("\n".join(sorted(df["label"].unique())) + "\n")
    (out / "holdout.txt").write_text(" ".join(holdout) + "\n")
    summary = df.groupby("label").agg(images=("path", "size"), sequences=("group", "nunique"),
                                      cameras=("location", "nunique")).sort_values("images", ascending=False)
    summary["role"] = ["HELD OUT (unknown)" if l in holdout else "train" for l in summary.index]
    print(summary.to_string())
    print(f"\n[prepare] {len(df)} images -> {out}")
    print(f"[prepare] held-out 'unknown' species: {holdout}")


def add_args(p: argparse.ArgumentParser):
    p.add_argument("--root", required=True, help="Extracted iwildcam_v2.0 folder (has metadata.csv)")
    p.add_argument("--out", default="data/iwildcam")
    p.add_argument("--top", type=int, default=20, help="Number of most frequent species to use")
    p.add_argument("--min-images", type=int, default=150)
    p.add_argument("--per-class", type=int, default=400, help="Cap per species (speed)")
    p.add_argument("--include", nargs="*", default=[], help="Extra species names to force in")
    p.add_argument("--holdout", nargs="*", default=None, help="Species to hide (default: ranks 4 and 9)")
    p.add_argument("--holdout-ranks", nargs=2, type=int, default=[3, 8])
    p.add_argument("--copy", action="store_true", help="Copy instead of symlink")
    p.add_argument("--seed", type=int, default=42)
