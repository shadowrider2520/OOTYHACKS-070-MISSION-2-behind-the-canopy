"""Taxonomy text for BioCLIP.

BioCLIP was trained on text that mixes the full Linnaean string with the common
name, e.g. "a photo of Animalia Chordata Mammalia Artiodactyla Cervidae Axis axis
with common name chital". This module turns a taxonomy CSV into those prompts
and, optionally, fills in missing rows from the free GBIF Species API (no API key)
so you only need a list of class names.

CSV columns: label, common_name, kingdom, phylum, class, order, family, genus,
species (epithet), description (optional visual cue, e.g. "reddish deer with white spots").
"""
from __future__ import annotations

import argparse
import json

import pandas as pd

RANKS = ["kingdom", "phylum", "class", "order", "family", "genus", "species"]


def load_taxonomy(path: str) -> pd.DataFrame:
    df = pd.read_csv(path).fillna("")
    df["label"] = df["label"].astype(str)
    return df.set_index("label", drop=False)


def taxonomic_string(row, upto: str = "species") -> str:
    parts = []
    for r in RANKS[: RANKS.index(upto) + 1]:
        v = str(row.get(r, "")).strip()
        if r == "species" and v and row.get("genus") and v.lower().startswith(str(row["genus"]).lower()):
            v = v.split(maxsplit=1)[-1]  # tolerate binomials in the species column
        if v:
            parts.append(v)
    return " ".join(parts)


def prompts_for(row) -> list[str]:
    tax = taxonomic_string(row)
    common = row.get("common_name") or str(row["label"]).replace("_", " ")
    out = [
        f"a photo of {tax}.",
        f"a photo of {tax} with common name {common}.",
        f"a camera trap photo of a {common}.",
        f"a photo of {common}.",
    ]
    if row.get("description"):
        out.append(f"a camera trap photo of a {common}, a {row['description']}.")
    return out


def rank_prompts(tax: pd.DataFrame, rank: str) -> dict[str, list[str]]:
    """{taxon_at_rank: [prompt]} used for hierarchical evidence on unknowns
    ("not a known species, but very likely family Viverridae")."""
    out = {}
    for _, row in tax.iterrows():
        key = str(row.get(rank, ""))
        if key and key not in out:
            out[key] = [f"a photo of {taxonomic_string(row, upto=rank)}."]
    return out


def class_text_embeddings(backbone, labels: list[str], tax: pd.DataFrame, device):
    """Mean of normalised prompt embeddings per class -> (C, D) tensor. BioCLIP only."""
    import torch
    import torch.nn.functional as F

    embs = []
    for lab in labels:
        row = tax.loc[lab] if lab in tax.index else {"label": lab, "common_name": lab.replace("_", " ")}
        e = backbone.encode_text(prompts_for(row), device).mean(0)
        embs.append(F.normalize(e, dim=-1))
    return torch.stack(embs)


# ----------------------------------------------------------------------------
# Optional: fill taxonomy from GBIF (free, no API key, no signup)
# ----------------------------------------------------------------------------

GBIF = "https://api.gbif.org/v1"


def _gbif_get(path: str, params: dict | None = None, retries: int = 3):
    import time
    import urllib.parse
    import urllib.request

    url = f"{GBIF}/{path}" + ("?" + urllib.parse.urlencode(params) if params else "")
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "ctpipe-taxonomy/1.0"})
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.load(r)
        except Exception as e:  # network blip or rate limit: back off and retry
            if attempt == retries - 1:
                raise RuntimeError(f"GBIF request failed: {url}: {e}") from e
            time.sleep(2 ** attempt)


def _english_name(usage_key) -> str:
    try:
        res = _gbif_get(f"species/{usage_key}/vernacularNames", {"limit": 200}).get("results", [])
    except RuntimeError:
        return ""
    eng = [v["vernacularName"] for v in res if v.get("language") in ("eng", "en") and v.get("vernacularName")]
    if not eng:
        return ""
    # Most-cited English name wins (GBIF lists one row per source checklist).
    best = max(set(eng), key=lambda n: (eng.count(n), -len(n)))
    return best.strip()


def gbif_row(label: str, kingdom_hint: str = "Animalia") -> dict | None:
    """Look up one label (e.g. "tayassu_pecari" or "Panthera tigris") on GBIF's
    backbone taxonomy. Returns a CSV row, or None when GBIF has no confident match."""
    name = label.replace("_", " ").strip()
    m = _gbif_get("species/match", {"name": name, "kingdom": kingdom_hint, "strict": "false"})
    if m.get("matchType") in (None, "NONE") or m.get("confidence", 0) < 80:
        # Common-name labels ("tiger", "sambar"): search vernacular names instead.
        hits = _gbif_get("species/search", {"q": name, "qField": "VERNACULAR", "rank": "SPECIES",
                                            "datasetKey": "d7dddbf4-2cf0-4f39-9b2a-bb099caae36c",  # GBIF backbone
                                            "limit": 1}).get("results", [])
        if not hits:
            return None
        m = _gbif_get("species/match", {"name": hits[0].get("canonicalName", ""), "strict": "true"})
        if m.get("matchType") in (None, "NONE"):
            return None
    key = m.get("acceptedUsageKey") or m.get("usageKey")
    if m.get("status") == "SYNONYM" and m.get("acceptedUsageKey"):
        acc = _gbif_get(f"species/{key}")  # resolve synonym to the accepted name's ranks
        m = {**m, **{r: acc.get(r, "") for r in RANKS[:-1]}, "species": acc.get("species", ""),
             "rank": acc.get("rank", m.get("rank"))}
    epithet = ""
    if m.get("species"):
        epithet = m["species"].split(maxsplit=1)[-1] if " " in m["species"] else m["species"]
    row = {"label": label, "common_name": _english_name(key) or name}
    row.update({r: m.get(r, "") or "" for r in RANKS[:-1]})
    row["species"] = epithet
    row["description"] = ""  # optional visual cue: add by hand if you want it in the prompts
    return row


def fill_from_gbif(labels: list[str], kingdom_hint: str = "Animalia") -> pd.DataFrame:
    """Linnaean taxonomy + English common name for each label from the GBIF
    Species API. Free and keyless; needs internet (Kaggle: Settings > Internet on).
    Labels GBIF can't match are reported and fall back to the label text."""
    rows, missing = [], []
    for i, lab in enumerate(labels, 1):
        try:
            r = gbif_row(lab, kingdom_hint)
        except RuntimeError as e:
            print(f"[taxonomy] {e}")
            r = None
        (rows.append(r) if r else missing.append(lab))
        if i % 20 == 0 or i == len(labels):
            print(f"[taxonomy] {i}/{len(labels)} labels looked up")
    if missing:
        print(f"[taxonomy] no GBIF match for: {sorted(missing)} (they fall back to the label text)")
    return pd.DataFrame(rows, columns=["label", "common_name", *RANKS, "description"])


def main(args):
    if args.fill_with_llm:
        args.fill_from_gbif = True  # old flag name kept so existing commands still work
    if args.fill_from_gbif:
        labels = [l.strip() for l in open(args.labels) if l.strip()]
        existing = load_taxonomy(args.csv) if args.csv else None
        missing = [l for l in labels if existing is None or l not in existing.index]
        print(f"[taxonomy] looking up {len(missing)} labels on GBIF")
        new = fill_from_gbif(missing) if missing else pd.DataFrame()
        merged = pd.concat([existing.reset_index(drop=True) if existing is not None else None, new], ignore_index=True)
        merged = merged[merged["label"].isin(labels)] if args.only_labels else merged
        merged.to_csv(args.out, index=False)
        print(f"[taxonomy] wrote {args.out}")
    else:
        tax = load_taxonomy(args.csv)
        for _, row in tax.iterrows():
            print(row["label"], "->", prompts_for(row)[1])


def add_args(p: argparse.ArgumentParser):
    p.add_argument("--csv", default="configs/taxonomy_nilgiris.csv")
    p.add_argument("--fill-from-gbif", action="store_true",
                   help="Fill missing rows from the GBIF Species API (free, no key)")
    p.add_argument("--fill-with-llm", action="store_true", help="Deprecated alias for --fill-from-gbif")
    p.add_argument("--labels", help="Text file, one class label per line (for --fill-from-gbif)")
    p.add_argument("--region", default="", help="Unused; kept for backward compatibility")
    p.add_argument("--out", default="configs/taxonomy_filled.csv")
    p.add_argument("--only-labels", action="store_true", help="Keep only rows for --labels in the output")
