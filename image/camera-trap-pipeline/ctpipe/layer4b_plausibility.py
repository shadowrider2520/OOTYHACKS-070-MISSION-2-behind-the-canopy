"""Layer 4b: ecological plausibility checks on camera-trap metadata.

A prediction can be confident and still make no ecological sense. By default only the GBIF
RANGE check runs: it uses outside knowledge (GBIF), so it does not depend on the time or
camera-site distribution of the training photos. The other checks are optional (--checks).

Checks (per crop):
  range       (default, see below)
  -- optional, from the training metadata: --checks activity site burst timestamp --
  timestamp   Is the photo's date/time usable? Missing, unparseable or out-of-range
              camera clocks are reported and the time check is skipped.
  activity    Is the predicted species normally active at this hour? P(hour | species)
              from training photos (smoothed over neighbouring hours), compared with an
              animal active all day: ratio < 0.10 implausible, < 0.35 unusual.
  site        Has the predicted species ever been photographed at this camera site in
              training? Never seen at a well-sampled site -> unusual.
  range       Does the predicted species live on this camera's continent? iWildCam hides
              real camera locations, so each camera's continent is inferred from the
              species in its TRAINING photos (impala + zebra -> Africa). Then GBIF counts
              recent wild records (default 2015 onward; human/machine observations with
              coordinates, so zoo and museum animals do not count) of the predicted species
              on that continent: none -> implausible (or unusual if only older records
              exist), very few -> unusual. Counts are reported as bands, not exact numbers.
  burst       Camera traps fire bursts of 3-10 shots. If this crop's prediction disagrees
              with the majority of the other crops in its burst -> unusual (and the
              majority species is suggested). Also applied to crops called "unknown".

Status per crop: implausible > unusual > ok ("not checked" for unknown crops with no burst note).

Validation (ground truth available): if the checks are useful, wrong predictions should be
flagged much more often than correct ones. summary.json reports exactly that.

Output (work/plausibility/): checks.csv, summary.json, activity.json, activity_hours.png,
                             site_continents.csv, gbif_counts.csv, gbif_cache.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .common import save_json

RATIO_IMPLAUSIBLE, RATIO_UNUSUAL = 0.10, 0.35
MIN_TIMED_PHOTOS = 30      # species needs this many timed training photos for the activity check
MIN_SITE_PHOTOS = 20       # site needs this many training photos before "never seen here" counts
YEAR_RANGE = (2000, 2025)


def load_metadata(wilds_root: Path) -> pd.DataFrame:
    m = pd.read_csv(wilds_root / "metadata.csv")
    keep = [c for c in ["filename", "datetime", "location_remapped", "location", "seq_id", "sequence"] if c in m.columns]
    m = m[keep].copy()
    m["site"] = m["location_remapped"] if "location_remapped" in m else m.get("location")
    m["dt"] = pd.to_datetime(m["datetime"], errors="coerce") if "datetime" in m else pd.NaT
    return m.drop_duplicates("filename").set_index("filename")


def timestamp_status(dt) -> tuple[str, str]:
    if pd.isna(dt):
        return "missing", "no usable timestamp: time check skipped"
    if not (YEAR_RANGE[0] <= dt.year <= YEAR_RANGE[1]):
        return "suspicious", f"camera clock says {dt:%Y-%m-%d}: likely unset, time check skipped"
    return "ok", ""


def activity_table(train: pd.DataFrame, labels, min_timed: int = MIN_TIMED_PHOTOS) -> dict[str, list[float]]:
    """P(hour | species) from one row per training PHOTO (herds would otherwise dominate)."""
    photos = train.dropna(subset=["hour"]).drop_duplicates(["src", "label"])
    table = {}
    for lab in labels:
        h = photos.loc[photos["label"] == lab, "hour"].astype(int)
        if len(h) < min_timed:
            continue
        c = np.bincount(h, minlength=24).astype(float)
        c = (np.roll(c, 1) + 2 * c + np.roll(c, -1)) / 4 + 0.5  # circular smoothing + Laplace
        table[lab] = (c / c.sum()).tolist()
    return table


CONTINENTS = ["AFRICA", "ASIA", "EUROPE", "NORTH_AMERICA", "SOUTH_AMERICA", "OCEANIA"]
CONTINENT_NAME = {"AFRICA": "Africa", "ASIA": "Asia", "EUROPE": "Europe", "OCEANIA": "Oceania",
                  "NORTH_AMERICA": "North & Central America", "SOUTH_AMERICA": "South America"}
DOMESTIC = {"bos_taurus", "bos_indicus", "capra_hircus", "ovis_aries", "canis_familiaris", "canis_lupus_familiaris",
            "felis_catus", "equus_caballus", "equus_asinus", "sus_domesticus", "gallus_gallus", "bubalus_bubalis"}
WILD_BASIS = ["HUMAN_OBSERVATION", "MACHINE_OBSERVATION", "OBSERVATION"]


def band(n: int) -> str:
    """Approximate wording for a GBIF record count (exact counts change daily and suggest false precision)."""
    if n == 0:
        return "no records"
    if n < 10:
        return "very few records (1-9)"
    if n < 100:
        return "some records (10-99)"
    if n < 1000:
        return "many records (100-999)"
    return "very many records (1,000+)"


class GbifRange:
    """Counts of recent wild GBIF records per species and continent, cached to disk."""

    def __init__(self, cache: Path, since: int, until: int):
        self.cache_path, self.since, self.until = cache, since, until
        self.cache = json.loads(cache.read_text()) if cache.exists() else {}

    def _save(self):
        self.cache_path.write_text(json.dumps(self.cache, indent=1))

    def key(self, label: str):
        k = f"key|{label}"
        if k not in self.cache:
            from .taxonomy import _gbif_get

            name = label.replace("_", " ").capitalize()
            m = _gbif_get("species/match", {"name": name})
            ok = m.get("matchType") not in (None, "NONE") and m.get("rank") in ("SPECIES", "SUBSPECIES")
            self.cache[k] = (m.get("acceptedUsageKey") or m.get("usageKey")) if ok else None
            self._save()
        return self.cache[k]

    def count(self, label: str, continent: str, since: int | None = None) -> int | None:
        since = since or self.since
        k = f"n|{label}|{continent}|{since}-{self.until}"
        if k not in self.cache:
            from .taxonomy import _gbif_get

            tk = self.key(label)
            if tk is None:
                return None
            params = [("taxonKey", tk), ("continent", continent), ("year", f"{since},{self.until}"),
                      ("hasCoordinate", "true"), ("hasGeospatialIssue", "false"), ("occurrenceStatus", "PRESENT"),
                      ("limit", 0)] + [("basisOfRecord", b) for b in WILD_BASIS]
            self.cache[k] = int(_gbif_get("occurrence/search", params)["count"])
            self._save()
        return self.cache[k]

    def home_continents(self, label: str, min_share: float = 0.10) -> list[str]:
        counts = {c: self.count(label, c) or 0 for c in CONTINENTS}
        tot = sum(counts.values())
        return [c for c, n in counts.items() if tot and n / tot >= min_share]


def site_continents(train: pd.DataFrame, gr: GbifRange, min_photos: int = 5, min_share: float = 0.6) -> pd.DataFrame:
    """Infer each camera site's continent from the wild species in its training photos."""
    homes = {lab: gr.home_continents(lab) for lab in sorted(train["label"].unique()) if lab not in DOMESTIC}
    rows = []
    photos = train.drop_duplicates(["src", "label"])
    for site, g in photos.groupby("site"):
        votes = {}
        for lab in g["label"]:
            for c in homes.get(lab, []):
                votes[c] = votes.get(c, 0) + 1 / len(homes[lab])
        tot = sum(votes.values())
        best = max(votes, key=votes.get) if votes else None
        share = votes[best] / tot if best else 0.0
        rows.append({"site": site, "photos": len(g), "continent": best if (len(g) >= min_photos and share >= min_share) else None,
                     "share": round(share, 3), "species": ", ".join(sorted(g["label"].unique()))})
    return pd.DataFrame(rows), homes


def worst(statuses):
    return "implausible" if "implausible" in statuses else "unusual" if "unusual" in statuses else "ok"


def run(args):
    work = Path(args.work)
    out = work / "plausibility"
    out.mkdir(parents=True, exist_ok=True)
    meta = load_metadata(Path(args.wilds_root))

    def attach(df):
        df = df.copy()
        df["src"] = df["source_image"].map(lambda p: Path(str(p)).name)
        info = meta.reindex(df["src"])
        df["dt"] = info["dt"].values
        df["site"] = info["site"].values
        df["hour"] = [d.hour if pd.notna(d) and YEAR_RANGE[0] <= d.year <= YEAR_RANGE[1] else np.nan for d in df["dt"]]
        return df

    split = pd.read_csv(work / "split.csv").fillna({"label": ""})
    train = attach(split[split["split"] == "train"])
    preds = attach(pd.read_csv(work / "openset" / "predictions.csv").fillna({"label": ""}))
    known_labels = sorted(train["label"].unique())
    print(f"[plaus] {len(preds)} crops to check | training reference: {train['src'].nunique()} photos, "
          f"{train['dt'].notna().mean():.0%} with timestamps")

    act = activity_table(train, known_labels, args.min_timed_photos)
    tr_photos = train.drop_duplicates(["src", "label"])
    site_counts = tr_photos.groupby(["site", "label"]).size()
    site_total = tr_photos.groupby("site").size()
    burst_col = "group"

    gr, site_cont = None, {}
    if not args.no_range and "range" in args.checks:
        import datetime

        gr = GbifRange(out / "gbif_cache.json", args.gbif_since, datetime.date.today().year)
        try:
            sc, homes = site_continents(train, gr)
            sc.to_csv(out / "site_continents.csv", index=False)
            site_cont = dict(zip(sc["site"], sc["continent"]))
            pd.DataFrame([{"species": lab, "home_continents": ", ".join(CONTINENT_NAME[c] for c in h),
                           **{CONTINENT_NAME[c]: gr.count(lab, c) for c in CONTINENTS}} for lab, h in homes.items()]
                         ).to_csv(out / "gbif_counts.csv", index=False)
            n_known = sum(v is not None for v in site_cont.values())
            print(f"[plaus] GBIF range check: {n_known}/{len(site_cont)} camera sites assigned a continent "
                  f"({pd.Series([v for v in site_cont.values() if v]).value_counts().to_dict()})")
        except RuntimeError as e:
            print(f"[plaus] GBIF unreachable ({e}); range check skipped. Turn Internet on to use it.")
            gr = None

    # majority known prediction per burst (excluding the crop itself)
    kp = preds[preds["final_label"] != "unknown"]
    burst_votes = kp.groupby(burst_col)["final_label"].agg(list).to_dict()

    rows = []
    for i, r in preds.iterrows():
        checks = []
        ts, ts_text = timestamp_status(r["dt"])
        if ts != "ok" and "timestamp" in args.checks:
            checks.append({"check": "timestamp", "status": "unusual" if ts == "suspicious" else "ok", "text": ts_text})
        lab = r["final_label"]
        if lab != "unknown":
            if "activity" in args.checks and lab in act and not np.isnan(r["hour"]):
                ratio = act[lab][int(r["hour"])] * 24
                st = "ok" if ratio >= RATIO_UNUSUAL else "unusual" if ratio >= RATIO_IMPLAUSIBLE else "implausible"
                word = "normally" if st == "ok" else "rarely" if st == "unusual" else "almost never"
                checks.append({"check": "activity", "status": st, "ratio": round(float(ratio), 3), "hour": int(r["hour"]),
                               "text": f"{lab} is {word} photographed at {int(r['hour']):02d}:00 "
                                       f"({ratio:.2f}x an animal active all day)"})
            if "site" in args.checks and pd.notna(r["site"]) and site_total.get(r["site"], 0) >= args.min_site_photos:
                n = int(site_counts.get((r["site"], lab), 0))
                checks.append({"check": "site", "status": "ok" if n > 0 else "unusual", "photos_here": n,
                               "text": (f"{lab} seen {n} times at this camera site in training" if n else
                                        f"{lab} never photographed at this camera site in training "
                                        f"({int(site_total[r['site']])} training photos from it)")})
        if lab != "unknown" and gr is not None and "range" in args.checks:
            cont = site_cont.get(r["site"])
            if lab in DOMESTIC:
                checks.append({"check": "range", "status": "ok", "skipped": True,
                               "text": f"{lab} is domestic: range not checked"})
            elif cont is None:
                checks.append({"check": "range", "status": "ok", "skipped": True,
                               "text": "camera continent unknown (too few training photos): range check skipped"})
            else:
                n = gr.count(lab, cont)
                if n is not None:
                    where = CONTINENT_NAME[cont]
                    if n == 0:
                        old_n = gr.count(lab, cont, since=args.gbif_fallback_since) or 0
                        st = "unusual" if old_n > 0 else "implausible"
                        txt = (f"{lab}: no wild records in {where} since {args.gbif_since}, only older ones "
                               f"({band(old_n)} since {args.gbif_fallback_since})" if old_n else
                               f"{lab}: no wild records in {where} (checked back to {args.gbif_fallback_since}): "
                               f"outside its known range")
                    else:
                        st = "unusual" if n < 10 else "ok"
                        txt = f"{lab}: {band(n)} of wild sightings in {where} since {args.gbif_since}"
                    checks.append({"check": "range", "status": st, "continent": cont, "gbif_records": n,
                                   "band": band(n), "text": txt})
        votes = list(burst_votes.get(r[burst_col], []))
        if lab != "unknown" and lab in votes:
            votes.remove(lab)  # the crop does not vote for itself
        if len(votes) >= 2 and "burst" in args.checks:
            maj, n_maj = pd.Series(votes).value_counts().index[0], int(pd.Series(votes).value_counts().iloc[0])
            if n_maj / len(votes) > 0.5 and maj != lab:
                checks.append({"check": "burst", "status": "unusual", "majority": maj,
                               "text": f"the rest of its burst says {maj} ({n_maj} of {len(votes)} other crops)"})
            elif maj == lab:
                checks.append({"check": "burst", "status": "ok", "text": f"agrees with its burst ({n_maj} of {len(votes)})"})
        sts = [c["status"] for c in checks if not c.get("skipped")]
        status = "not checked" if not sts else worst(sts) if (lab != "unknown" or any(s != "ok" for s in sts)) else "not checked"
        rows.append({"path": r["path"], "label": r["label"], "final_label": lab, "status": status,
                     "hour": r["hour"], "site": r["site"],
                     "flags": " | ".join(c["text"] for c in checks if c["status"] != "ok"),
                     "checks": json.dumps(checks)})
    res = pd.DataFrame(rows)
    res.to_csv(out / "checks.csv", index=False)
    save_json({"activity": act, "thresholds": {"implausible": RATIO_IMPLAUSIBLE, "unusual": RATIO_UNUSUAL}},
              out / "activity.json")

    # --- validation against ground truth ---------------------------------------
    summary = {"n": len(res), "status_counts": res["status"].value_counts().to_dict(),
               "species_with_activity_profile": len(act),
               "flag_counts": {c: int(res["checks"].str.contains(f'"check": "{c}", "status": "(?:unusual|implausible)"',
                                                                   regex=True).sum()) for c in ["activity", "site", "range", "burst", "timestamp"]}}
    named = res[res["final_label"] != "unknown"].copy()
    if named["label"].str.len().gt(0).any():
        named["correct"] = named["final_label"] == named["label"]
        named["flagged"] = named["status"].isin(["unusual", "implausible"])
        summary["named_crops"] = len(named)
        summary["error_rate_if_flagged"] = float(1 - named.loc[named.flagged, "correct"].mean()) if named.flagged.any() else None
        summary["error_rate_if_ok"] = float(1 - named.loc[~named.flagged, "correct"].mean()) if (~named.flagged).any() else None
        summary["wrong_predictions_flagged"] = float(named.loc[~named.correct, "flagged"].mean()) if (~named.correct).any() else None
        summary["correct_predictions_flagged"] = float(named.loc[named.correct, "flagged"].mean())
        known_set = set(known_labels)
        missed = named[~named["label"].isin(known_set) & named["label"].str.len().gt(0)]
        summary["missed_unknowns_flagged"] = float(missed["flagged"].mean()) if len(missed) else None
        # what a burst majority vote would do for crops the burst check disagrees with
        fix = []
        for _, r in named[named["checks"].str.contains('"check": "burst", "status": "unusual"')].iterrows():
            maj = next(c["majority"] for c in json.loads(r["checks"]) if c["check"] == "burst")
            fix.append(maj == r["label"])
        summary["burst_majority_would_be_right"] = float(np.mean(fix)) if fix else None
        per = {}
        for c in ["activity", "site", "range", "burst", "timestamp"]:
            hit = named["checks"].str.contains(f'"check": "{c}", "status": "(?:unusual|implausible)"', regex=True)
            per[c] = {"wrong_flagged": float(hit[~named.correct].mean()) if (~named.correct).any() else None,
                      "correct_flagged": float(hit[named.correct].mean()), "n_flagged": int(hit.sum())}
        summary["per_check"] = per
    save_json(summary, out / "summary.json")
    print(json.dumps(summary, indent=1))

    # --- activity clock figure ---------------------------------------------------
    if act and "activity" in args.checks:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        labs = sorted(act, key=lambda l: int(np.argmax(act[l])))
        M = np.array([act[l] for l in labs]) * 24
        fig, ax = plt.subplots(figsize=(9, 0.32 * len(labs) + 1.4))
        im = ax.imshow(M, aspect="auto", cmap="YlGn", vmin=0, vmax=max(3, M.max()))
        ax.set_yticks(range(len(labs))); ax.set_yticklabels(labs, fontsize=8)
        ax.set_xticks(range(0, 24, 2)); ax.set_xticklabels([f"{h:02d}" for h in range(0, 24, 2)], fontsize=8)
        ax.set_xlabel("hour of day (camera clock)")
        ax.set_title("When each species is photographed (training photos; 1.0 = an animal active all day)", fontsize=10)
        fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
        fig.tight_layout(); fig.savefig(out / "activity_hours.png", dpi=150); plt.close(fig)
    print(f"[plaus] checks run: {', '.join(args.checks)} -> {out}/checks.csv, summary.json")


def add_args(p: argparse.ArgumentParser):
    p.add_argument("--work", default="work")
    p.add_argument("--wilds-root", required=True, help="Folder with iWildCam metadata.csv (the checkpoint's ckpt/ works)")
    p.add_argument("--min-timed-photos", type=int, default=MIN_TIMED_PHOTOS,
                   help="Training photos with a timestamp a species needs before its activity hours are trusted")
    p.add_argument("--checks", nargs="+", default=["range"], choices=["range", "activity", "site", "burst", "timestamp"],
                   help="Checks to run. Default: only the GBIF range check, which does not depend on the training "
                        "data's time or camera-site distribution")
    p.add_argument("--no-range", action="store_true", help="Skip the GBIF continent range check (no internet)")
    p.add_argument("--gbif-since", type=int, default=2015, help="Only count GBIF records from this year on")
    p.add_argument("--gbif-fallback-since", type=int, default=2000,
                   help="If none since --gbif-since, look back to this year: older-only records -> 'unusual'")
    p.add_argument("--min-site-photos", type=int, default=MIN_SITE_PHOTOS,
                   help="Training photos a camera site needs before 'never seen here' counts")
