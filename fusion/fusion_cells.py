# %% [markdown]
# # Beyond the Canopy: multimodal fusion (audio + camera trap)
#
# **What this notebook does, in plain English.** The audio model and the camera model each give their own answer
# (known species, unfamiliar, noise or ambiguous). This notebook puts both answers in one table, makes their
# confidence numbers mean the same thing, and then combines them with clear rules: when both agree, when they
# disagree, when one heard only noise, and when one of them is missing. It then checks whether the species
# named makes sense for the place (ecological plausibility).
#
# **Honest limits (say this to the judges).** The audio test set (BirdCLEF birds, Western Ghats; RFCx; ESC-50)
# and the camera test set (iWildCam, mostly African and Central American mammals) share no species, no sites
# and no times. So there is no real moment where the same animal was both heard and seen. The rules are shown
# working on (1) made-up unit tests and (2) a demo that pairs real test items at random. Each model's real
# accuracy is reported separately. No "fused accuracy" is claimed.
#
# This is decision-level late fusion: each model runs on its own, and only their answers are combined.
# The same idea is used in camera-trap + acoustic monitoring projects that combine detections after each
# detector runs, instead of training one big joint model.

# %% [markdown]
# ## Cell 1: settings and finding the files
# Looks through `/kaggle/input` for the result files, so you don't have to type paths.
# Attach two datasets: the audio export folder and the image results folder (see the Kaggle steps).

# %%
import os, json, hashlib, re
from pathlib import Path
import numpy as np
import pandas as pd

SEED = 42
RNG = np.random.default_rng(SEED)
ROOTS = ["/kaggle/input", "/kaggle/working", "../results", "results"]

def find(name, must_have_col=None, near=None):
    """Return the first file called `name`. If `near` is given, look in that folder first."""
    roots = ([near] if near else []) + ROOTS
    for r in roots:
        rp = Path(r)
        if not rp.exists():
            continue
        for p in sorted(rp.rglob(name)):
            if must_have_col is None:
                return str(p)
            try:
                if must_have_col in pd.read_csv(p, nrows=1).columns:
                    return str(p)
            except Exception:
                pass
    return None

F = {}
F["audio_pred"]  = find("audio_predictions.csv")
F["audio_plus"]  = find("test_decisions_plus.csv")
F["audio_cfg"]   = find("decision_config.json")
F["audio_flags"] = find("site_species_flags.csv")
F["image_pred"]  = find("predictions.csv", must_have_col="knn_sim")
IMG_DIR = str(Path(F["image_pred"]).parent) if F["image_pred"] else None
F["image_gate"]    = find("gate.json", near=IMG_DIR)
F["image_metrics"] = find("metrics.json", near=IMG_DIR)
F["image_meta"]    = find("meta.csv", near=IMG_DIR)
F["image_labels"]  = find("labels.txt", near=IMG_DIR)
F["image_holdout"] = find("holdout.txt", near=IMG_DIR)
for k, v in F.items():
    print(f"{k:14s} -> {v}")
assert F["audio_pred"] and F["image_pred"], "Attach both result folders as Kaggle datasets first."

OUT = Path("/kaggle/working/fusion") if Path("/kaggle/working").exists() else Path("fusion_out")
OUT.mkdir(parents=True, exist_ok=True)
print("outputs go to:", OUT)

# %% [markdown]
# ## Cell 2: load both models' answers
# Audio: one row per test window (2.5 s steps). Camera: one row per animal crop.
# `meta.csv` (camera location and time) is optional; if it is attached, its columns are joined on the image id.

# %%
A = pd.read_csv(F["audio_pred"])
if F["audio_plus"]:
    plus = pd.read_csv(F["audio_plus"])
    if len(plus) == len(A):
        for c in ["bio_prob_cal", "species_conf_cal", "group"]:
            if c in plus.columns:
                A[c] = plus[c].values
cfg = json.load(open(F["audio_cfg"]))
AUDIO_VOCAB = set(cfg["KNOWN"])                      # species the audio model can name

I = pd.read_csv(F["image_pred"])
gate = json.load(open(F["image_gate"])) if F["image_gate"] else {"threshold": 0.632}
I["image_id"] = I["source_image"].map(lambda p: Path(str(p)).stem)
if F["image_labels"]:
    labels = open(F["image_labels"]).read().split()          # one label per line
    holdout = open(F["image_holdout"]).read().split() if F["image_holdout"] else []   # space- or line-separated
    IMAGE_VOCAB = set(labels) - set(holdout)
    print("labels.txt:", len(labels), "| holdout.txt:", holdout)
else:
    IMAGE_VOCAB = set(I["pred"].unique()) | set(I.loc[I["gt_known"], "label"])
IMAGE_HELD_OUT = sorted(set(I.loc[~I["gt_known"], "label"]))
if F["image_holdout"]:
    print("holdout.txt matches the unknown species in predictions.csv:", sorted(holdout) == IMAGE_HELD_OUT)
NON_ANIMAL = {"motorcycle"}            # a camera class that is not an animal: treated as a false trigger
print("camera crops predicted as a non-animal class:", int(I["pred"].isin(NON_ANIMAL).sum()))

I["site"], I["time"] = None, pd.NaT
meta = None
if F["image_meta"]:
    # meta.csv (from ckpt_stage3.zip): path, label, group, location, species. `location` is iWildCam's camera id
    # (a number, no coordinates). There is no date or time column.
    meta = pd.read_csv(F["image_meta"])
    print("meta.csv columns:", list(meta.columns), "| images:", len(meta), "| camera locations:", meta["location"].nunique())
    meta["image_id"] = meta["path"].map(lambda p: Path(str(p)).stem)
    I["site"] = I["image_id"].map(dict(zip(meta["image_id"], "cam" + meta["location"].astype(str))))
    timecol = next((c for c in meta.columns if "date" in c.lower() or "time" in c.lower()), None)
    if timecol:
        I["time"] = pd.to_datetime(I["image_id"].map(dict(zip(meta["image_id"], meta[timecol]))), errors="coerce")
    print(f"camera crops with a location: {I['site'].notna().sum()} / {len(I)}; with a time: {I['time'].notna().sum()}")

print(f"audio windows: {len(A)} | audio species it knows: {len(AUDIO_VOCAB)}")
print(f"camera crops: {len(I)} | camera species it knows: {len(IMAGE_VOCAB)} | held-out (unknown) species: {IMAGE_HELD_OUT}")

# %% [markdown]
# ## Cell 3: do the two models share any species?
# Compares every name each side can produce or was tested on: exact names, scientific genus names,
# and the eBird codes of the two camera birds. If the overlap is zero, no real "same animal" match exists.

# %%
def norm(s):
    return re.sub(r"[\s\-]+", "_", str(s).strip().lower())

audio_names = {norm(x) for x in AUDIO_VOCAB | set(A["true_label"].dropna())}
image_names = {norm(x) for x in (IMAGE_VOCAB | set(I["label"])) - NON_ANIMAL}
exact = sorted(audio_names & image_names)

genus = lambda n: n.split("_")[0]
audio_sci = {n for n in audio_names if "_" in n and n.split("_")[0].isalpha() and len(n.split("_")) == 2}
genus_overlap = sorted({genus(n) for n in audio_sci} & {genus(n) for n in image_names})

# eBird codes typed from eBird's naming scheme; audio labels use eBird codes.
EBIRD = {"crax_rubra": "grecur1", "meleagris_ocellata": "ocetur1"}
code_hits = {k: v for k, v in EBIRD.items() if v in audio_names}

# Sound classes that describe the same kind of animal as a camera species (concept match, not same animal)
CONCEPT = {"cow": "bos_taurus"}
concept_rows = A[A["true_label"].isin(CONCEPT)].groupby(["true_label", "true_class", "decision"]).size()

overlap = {
    "exact_name_overlap": exact,
    "genus_overlap": genus_overlap,
    "camera_birds_in_audio_list": code_hits,
    "shared_sites_or_times": "none: camera sites are iWildCam camera ids with no coordinates or times; audio has no time",
    "non_animal_camera_classes": sorted(NON_ANIMAL & set(labels)) if F["image_labels"] else [],
    "concept_match": "ESC-50 'cow' clips (audio calls them unfamiliar) vs camera 'bos_taurus' (held-out unknown)",
}
print(json.dumps(overlap, indent=1))
print(concept_rows)

# %% [markdown]
# ## Cell 4: a small taxonomy and range table for the camera species
# The camera files only give scientific names. This table adds the animal class (bird or mammal) and the
# biogeographic realms where each species naturally lives. It is typed from standard field-guide knowledge,
# not downloaded, so check it if a judge asks. All audio species are birds (BirdCLEF list).
# Realms: AFR Afrotropic, NEO Neotropic, NEA Nearctic, IND Indomalayan, PAL Palearctic. `ANY` = domestic.

# %%
TAXA = pd.DataFrame([
    # species, common name, class, realms
    ("aepyceros_melampus", "impala", "Mammalia", "AFR"),
    ("agouti_paca", "lowland paca", "Mammalia", "NEO"),
    ("bos_taurus", "domestic cattle", "Mammalia", "ANY"),
    ("cephalophus_nigrifrons", "black-fronted duiker", "Mammalia", "AFR"),
    ("crax_rubra", "great curassow", "Aves", "NEO"),
    ("cricetomys_gambianus", "Gambian pouched rat", "Mammalia", "AFR"),
    ("dasyprocta_punctata", "Central American agouti", "Mammalia", "NEO"),
    ("equus_quagga", "plains zebra", "Mammalia", "AFR"),
    ("leopardus_pardalis", "ocelot", "Mammalia", "NEO|NEA"),
    ("loxodonta_africana", "African bush elephant", "Mammalia", "AFR"),
    ("madoqua_guentheri", "Guenther's dik-dik", "Mammalia", "AFR"),
    ("mazama_temama", "Central American red brocket", "Mammalia", "NEO"),
    ("meleagris_ocellata", "ocellated turkey", "Aves", "NEO"),
    ("panthera_onca", "jaguar", "Mammalia", "NEO|NEA"),
    ("puma_concolor", "puma", "Mammalia", "NEO|NEA"),
    ("syncerus_caffer", "African buffalo", "Mammalia", "AFR"),
    ("tapirus_bairdii", "Baird's tapir", "Mammalia", "NEO"),
    ("tayassu_pecari", "white-lipped peccary", "Mammalia", "NEO"),
    ("urocyon_cinereoargenteus", "gray fox", "Mammalia", "NEA|NEO"),
], columns=["species", "common", "taxon_class", "realms"]).set_index("species")
missing_taxa = sorted((set(I["label"]) | IMAGE_VOCAB) - set(TAXA.index) - NON_ANIMAL)
print("camera species missing from the table:", missing_taxa or "none")

def site_realm(lat, lon):
    """Very rough realm boxes, only for the plausibility demo."""
    if pd.isna(lat) or pd.isna(lon):
        return None
    if -170 <= lon <= -30:
        return "NEA" if lat > 23 else "NEO"
    if (66 <= lon <= 100 and -10 <= lat <= 36) or (100 < lon <= 150 and -10 <= lat <= 25):
        return "IND"
    if -20 <= lon <= 55 and lat <= 15:
        return "AFR"
    if lat > 15:
        return "PAL"
    return None

def parse_site(s):
    m = re.match(r"^\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*$", str(s))
    if m:
        return float(m.group(1)), float(m.group(2))
    if "puerto rico" in str(s).lower():
        return 18.3, -65.8          # RFCx, approximate (as in the audio export)
    return np.nan, np.nan

A[["lat", "lon"]] = A["site"].apply(lambda s: pd.Series(parse_site(s)))
A["realm"] = [site_realm(la, lo) for la, lo in zip(A["lat"], A["lon"])]

# The audio notebook already checks its own species against the site (distance to the nearest
# training recording of that species). Reuse those "out of range" flags here.
A["eco_note"] = None
if F["audio_flags"]:
    fl = pd.read_csv(F["audio_flags"])
    fl = fl[fl["flag"].astype(str).str.contains("out of range") & fl["window"].notna()]
    flagged = set(zip(fl["window"].astype(int), fl["label"].astype(str)))
    hit = [(w, sp) in flagged for w, sp in zip(A["window"], A["top1_species"].astype(str))]
    A.loc[hit, "eco_note"] = "audio: species far from its training recordings"
print("audio windows with an out-of-range flag:", A["eco_note"].notna().sum())
print(A["realm"].value_counts(dropna=False))

# Camera locations have no coordinates, so their realm is learnt from the TRAINING images at that camera
# (meta.csv rows that are not test images, known species only). A camera gets a realm only if at least
# 90% of its training animals point to the same realm.
I["realm"] = None
if meta is not None:
    tr = meta[~meta["image_id"].isin(I["image_id"]) & meta["label"].isin(TAXA.index)].copy()
    tr = tr[TAXA.loc[tr["label"], "realms"].values != "ANY"]
    tr["realm1"] = TAXA.loc[tr["label"], "realms"].str.split("|").str[0].values
    loc_realm = {}
    for loc, g in tr.groupby("location"):
        top = g["realm1"].value_counts()
        if len(g) >= 3 and top.iloc[0] / len(g) >= 0.9:
            loc_realm["cam" + str(loc)] = top.index[0]
    I["realm"] = I["site"].map(loc_realm)
    print(f"camera locations with a realm: {len(loc_realm)} of {meta['location'].nunique()} | "
          f"test crops with a realm: {I['realm'].notna().sum()} / {len(I)}")
    print(I["realm"].value_counts(dropna=False))

# %% [markdown]
# ## Cell 5: each model's own real numbers (kept separate)
# A window or crop counts as right when its decision matches the truth, and, for "known", the species
# name is right too. Ambiguous audio windows are left out of the accuracy and counted as a rate,
# the same way the audio notebook reports its 4-way number.

# %%
A["truth_class"] = A["true_class"]
A["right_class"] = A["decision"] == A["true_class"]
A["right"] = A["right_class"] & ((A["decision"] != "known") | (A["top1_species"] == A["true_label"]))
I["decision"] = np.where(I["is_known"], "known", "unfamiliar")
I.loc[I["is_known"] & I["final_label"].isin(NON_ANIMAL), "decision"] = "noise"   # a motorcycle is not a species
I["truth_class"] = np.where(I["gt_known"], "known", "unfamiliar")
I.loc[I["label"].isin(NON_ANIMAL), "truth_class"] = "noise"
I["right_class"] = I["decision"] == I["truth_class"]
I["right"] = I["right_class"] & ((I["decision"] != "known") | (I["pred"] == I["label"]))

na = A["decision"] != "ambiguous"
per_modality = {
    "audio": {
        "windows": int(len(A)),
        "4-way accuracy (class, non-ambiguous)": round(float(A.loc[na, "right_class"].mean()), 4),
        "4-way accuracy incl. species name (non-ambiguous)": round(float(A.loc[na, "right"].mean()), 4),
        "ambiguous rate": round(float(1 - na.mean()), 4),
    },
    "camera": {
        "crops": int(len(I)),
        "open-set accuracy (class)": round(float(I["right_class"].mean()), 4),
        "open-set accuracy incl. species name": round(float(I["right"].mean()), 4),
        "closed-set accuracy on known crops": round(float((I.loc[I["gt_known"], "pred"] == I.loc[I["gt_known"], "label"]).mean()), 4),
        "unknown recall": round(float((I.loc[~I["gt_known"], "decision"] == "unfamiliar").mean()), 4),
    },
}
print(json.dumps(per_modality, indent=1))

# %% [markdown]
# ## Cell 6: make both models' confidence mean the same thing (calibration)
# The audio model's 0.9 and the camera model's 0.9 don't mean the same. Here each number is turned into a
# real probability with Platt scaling (a 2-number logistic fit, like scikit-learn's `CalibratedClassifierCV`
# with `method="sigmoid"`). We fit on half of each test set (split by recording / camera sequence, so frames
# of one event never sit on both sides) and judge it only on the other half.
# - `p_correct`: chance the named species is right.
# - `p_unknown`: chance the item is truly an unfamiliar species.
# - `p_noise` (audio only): 1 - calibrated biological probability from the audio notebook.

# %%
def half(key):
    return "calib" if int(hashlib.md5(str(key).encode()).hexdigest(), 16) % 2 == 0 else "eval"

A["split"] = A["clip"].map(half)
I["split"] = I["group"].map(half)

def logit(p):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))

def platt_fit(x, y, iters=3000, lr=0.1):
    """Fit p = sigmoid(a*x + b) with plain gradient descent (no extra library needed)."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    mu, sd = x.mean(), x.std() + 1e-9
    z = (x - mu) / sd
    a, b = 1.0, 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(a * z + b)))
        a -= lr * np.mean((p - y) * z)
        b -= lr * np.mean(p - y)
    return lambda xx: 1 / (1 + np.exp(-(a * (np.asarray(xx, float) - mu) / sd + b)))

def ece(p, y, bins=10):
    p = np.asarray(p, float); y = np.asarray(y, float)
    idx = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(p[idx == b].mean() - y[idx == b].mean()) * (idx == b).mean() for b in range(bins) if (idx == b).any()))

cal_report = {}
def calibrate(df, name, raw, target, rows, transform=logit):
    fit_rows = rows & (df["split"] == "calib")
    ev_rows = rows & (df["split"] == "eval")
    f = platt_fit(transform(df.loc[fit_rows, raw]), df.loc[fit_rows, target])
    out = pd.Series(np.nan, index=df.index)
    out[rows] = f(transform(df.loc[rows, raw]))
    before = df.loc[ev_rows, raw] if transform is logit else None
    cal_report[name] = {
        "fit rows": int(fit_rows.sum()), "eval rows": int(ev_rows.sum()),
        "ECE before (eval half)": round(ece(before, df.loc[ev_rows, target]), 4) if before is not None else None,
        "ECE after (eval half)": round(ece(out[ev_rows], df.loc[ev_rows, target]), 4),
    }
    return out

ident = lambda v: np.asarray(v, float)
not_noise = A["decision"] != "noise"
A["is_right_species"] = (A["top1_species"] == A["true_label"]).astype(int)
A["is_unknown"] = (A["true_class"] == "unfamiliar").astype(int)
A["p_correct"] = calibrate(A, "audio p_correct", "top1_conf", "is_right_species", not_noise)
A["p_unknown"] = calibrate(A, "audio p_unknown", "unk_score", "is_unknown", not_noise, transform=ident)
A["p_noise"] = 1 - A["bio_prob_cal"] if "bio_prob_cal" in A else (A["decision"] == "noise").astype(float)

all_i = pd.Series(True, index=I.index)
I["is_right_species"] = (I["pred"] == I["label"]).astype(int)
I["is_unknown"] = (~I["gt_known"]).astype(int)
I["p_correct"] = calibrate(I, "camera p_correct", "msp", "is_right_species", all_i)
I["p_unknown"] = calibrate(I, "camera p_unknown", "knn_sim", "is_unknown", all_i, transform=ident)
I["p_noise"] = np.where(I["decision"] == "noise", I["msp"], 0.0)   # only a non-animal class counts as noise
print(json.dumps(cal_report, indent=1))

# %% [markdown]
# ## Cell 7: one standard observation table for both modalities
# Every audio window and every camera crop becomes one row with the same columns. This is the table
# the fusion rules read, and the one the dashboard can show.

# %%
def taxon_of(mod, sp):
    if sp is None or (isinstance(sp, float) and np.isnan(sp)):
        return None
    if mod == "audio":
        return "Aves" if sp in AUDIO_VOCAB else None
    return TAXA["taxon_class"].get(sp)

obs_a = pd.DataFrame({
    "modality": "audio",
    "item_id": "A" + A["window"].astype(str),
    "event_hint": A["clip"],
    "site": A["site"], "realm": A["realm"], "time": pd.NaT,
    "decision": A["decision"],
    "species": np.where(A["decision"] == "known", A["top1_species"], None),
    "candidate": A["top1_species"],
    "p_correct": A["p_correct"], "p_unknown": A["p_unknown"], "p_noise": A["p_noise"],
    "cluster": np.where(A["cluster"] >= 0, "A" + A["cluster"].astype(str), None),
    "split": A["split"], "truth_class": A["truth_class"], "truth_label": A["true_label"], "right": A["right"],
    "eco_note": A["eco_note"],
})
obs_i = pd.DataFrame({
    "modality": "image",
    "item_id": "I" + I.index.astype(str),
    "event_hint": I["group"],
    "site": I["site"], "realm": I["realm"], "time": I["time"],
    "decision": I["decision"],
    "species": np.where(I["decision"] == "known", I["final_label"], None),
    "candidate": I["pred"],
    "p_correct": I["p_correct"], "p_unknown": I["p_unknown"], "p_noise": I["p_noise"],
    "cluster": np.where(I["cluster"] >= 0, "I" + I["cluster"].astype(str), None),
    "split": I["split"], "truth_class": I["truth_class"], "truth_label": I["label"], "right": I["right"],
    "eco_note": None,
})
OBS = pd.concat([obs_a, obs_i], ignore_index=True)
OBS["taxon_class"] = [taxon_of(m, s) for m, s in zip(OBS["modality"], OBS["candidate"])]
OBS.to_csv(OUT / "observations_unified.csv", index=False)
print(OBS.groupby(["modality", "decision"]).size())
OBS.head()

# %% [markdown]
# ## Cell 8: the fusion rules
# Each rule has a short id so the output says exactly which rule fired and why.
#
# | id | situation | what the fusion does |
# |---|---|---|
# | F1 | only one modality has data | keep that answer as it is (missing modality is fine) |
# | F2 | one side has only noise (audio noise, or a camera non-animal class like motorcycle) | trust the other side (animals can be silent) |
# | F3 | audio unsure (ambiguous) | camera decides; audio's guess kept as an unconfirmed hint |
# | F4 | both name the same species | agree; confidence goes up (noisy-OR) |
# | F5 | both name species of different classes (bird call + mammal photo) | not a conflict: two animals, report both |
# | F6 | both name different species of the same class | conflict: the better-calibrated answer wins, confidence drops, sent for review |
# | F7 | one says known, the other says unfamiliar, and the species is not in the other model's list | consistent: the other model never learnt it, keep the known answer |
# | F8 | one says known, the other says unfamiliar, and the other model does know that species | real conflict: compare p_correct vs p_unknown; never force an unfamiliar item into a species |
# | F9 | both unfamiliar | unfamiliar, stronger together; link the two clusters as a candidate cross-modal pattern |
# | E  | named species not native to the site's realm (camera species), or far from its training recordings (audio's own check) | flagged implausible, downgraded to ambiguous and sent for review |
#
# "noisy-OR" assumes the two models make independent mistakes; that is an assumption, stated here.

# %%
CONF_STRONG = 0.80
VOCAB = {"audio": AUDIO_VOCAB, "image": IMAGE_VOCAB}

def noisy_or(p, q):
    return 1 - (1 - p) * (1 - q)

def contest(pw, pl):
    """Probability the winner is right when two answers exclude each other."""
    return pw * (1 - pl) / max(pw * (1 - pl) + pl * (1 - pw), 1e-9)

def _realms(sp):
    if sp in TAXA.index:
        return set(TAXA.loc[sp, "realms"].split("|"))
    return None

def _cl(m):
    c = m.get("cluster") if m is not None else None
    return c if isinstance(c, str) and c else None

def fuse(a=None, i=None, realm=None):
    """a, i: dicts (rows of OBS) or None. realm: realm code of the event site, or None."""
    realm = realm if isinstance(realm, str) else None
    audio_eco = a.get("eco_note") if (a is not None and a.get("decision") == "known") else None
    audio_eco = audio_eco if isinstance(audio_eco, str) else None
    r = dict(rule="", decision=None, species=[], conf=np.nan, p_unknown=np.nan,
             review=False, clusters=[], why=[], eco_flag="")
    a_noise = a is not None and a.get("decision") == "noise"
    i_noise = i is not None and i.get("decision") == "noise"
    if (a_noise or a is None) and (i_noise or i is None) and (a_noise or i_noise):
        r.update(rule="F1" if (a is None or i is None) else "F2", decision="noise", decision_before_eco="noise",
                 conf=max(m["p_noise"] for m in (a, i) if m is not None), why="no animal: noise only", priority=0.0)
        return r
    if a_noise:
        r["why"].append("audio heard only noise, so the camera decides (animals can be silent)")
        a, r["rule"] = None, "F2"
    if i_noise:
        r["why"].append("camera trigger was not an animal, so the audio decides")
        i, r["rule"] = None, "F2"
    present = [m for m in (a, i) if m is not None]
    if not present:
        r.update(rule="none", decision="no data")
        return r

    if len(present) == 1:
        m = present[0]
        r["rule"] = r["rule"] or "F1"
        r["decision"] = m["decision"]
        if m["decision"] == "known":
            r.update(species=[m["species"]], conf=m["p_correct"])
        elif m["decision"] == "unfamiliar":
            r.update(conf=m["p_unknown"], p_unknown=m["p_unknown"])
        else:
            r.update(conf=m["p_correct"], review=True)
        if _cl(m):
            r["clusters"] = [_cl(m)]
        r["why"].append(f"only {m['modality']} evidence: {m['decision']}")
    else:
        da, di = a["decision"], i["decision"]
        if da == "ambiguous":
            r["rule"] = "F3"
            r["decision"] = di
            if di == "known":
                r.update(species=[i["species"]], conf=i["p_correct"])
                if taxon_of("audio", a["candidate"]) == TAXA["taxon_class"].get(i["species"]):
                    r["review"] = True
                    r["why"].append("audio unsure but its guess is the same class as the photo")
            else:
                r.update(decision="ambiguous", conf=i["p_unknown"], p_unknown=i["p_unknown"], review=True)
            r["why"].append(f"audio unsure (hint: {a['candidate']}), camera says {di}")
            r["clusters"] = [c for c in (_cl(i),) if c]
        elif da == "known" and di == "known":
            sa, si = a["species"], i["species"]
            if sa == si:
                r.update(rule="F4", decision="known", species=[sa], conf=noisy_or(a["p_correct"], i["p_correct"]))
                r["why"].append("both name the same species")
            elif taxon_of("audio", sa) != TAXA["taxon_class"].get(si):
                r.update(rule="F5", decision="known", species=[sa, si],
                         conf=min(a["p_correct"], i["p_correct"]))
                r["why"].append("a bird call and a different-class animal on camera: two animals, not a conflict")
            else:
                w, l = (a, i) if a["p_correct"] >= i["p_correct"] else (i, a)
                r.update(rule="F6", decision="known", species=[w["species"]],
                         conf=contest(w["p_correct"], l["p_correct"]), review=True)
                r["why"].append(f"same class, different species: {w['modality']} wins, {l['species']} kept for review")
        elif da == "unfamiliar" and di == "unfamiliar":
            pu = noisy_or(a["p_unknown"], i["p_unknown"])
            r.update(rule="F9", decision="unfamiliar", conf=pu, p_unknown=pu, review=True,
                     clusters=[c for c in (_cl(a), _cl(i)) if c])
            r["why"].append("both unfamiliar: stronger together; clusters linked as a candidate pattern")
        else:
            k, u = (a, i) if da == "known" else (i, a)
            if k["species"] not in VOCAB[u["modality"]]:
                r.update(rule="F7", decision="known", species=[k["species"]], conf=k["p_correct"],
                         clusters=[c for c in (_cl(u),) if c],
                         review=bool(k["p_correct"] < CONF_STRONG))
                r["why"].append(f"{u['modality']} never learnt {k['species']}, so its 'unfamiliar' is consistent")
            else:
                r["rule"], r["review"] = "F8", True
                if k["p_correct"] >= u["p_unknown"]:
                    r.update(decision="known", species=[k["species"]], conf=contest(k["p_correct"], u["p_unknown"]))
                    r["why"].append(f"{u['modality']} knows {k['species']} but called it unfamiliar; known side is stronger")
                else:
                    r.update(decision="unfamiliar", conf=contest(u["p_unknown"], k["p_correct"]),
                             p_unknown=u["p_unknown"], clusters=[c for c in (_cl(u),) if c])
                    r["why"].append("unfamiliar side is stronger: not forced into a species")

    # E: ecological plausibility against the event site's realm
    r["decision_before_eco"] = r["decision"]
    if r["species"] and (realm or audio_eco):
        bad = [s for s in r["species"] if realm and _realms(s) is not None and "ANY" not in _realms(s) and realm not in _realms(s)]
        bad_note = ("not native to " + realm + ": " + ", ".join(bad)) if bad else ""
        if audio_eco and a["species"] in r["species"]:
            bad.append(a["species"])
            bad_note = "; ".join(x for x in (bad_note, audio_eco + ": " + a["species"]) if x)
        if bad:
            r["eco_flag"] = bad_note
            r["rule"] += "+E"
            r["review"] = True
            if r["decision"] == "known":
                r["decision"] = "ambiguous"
                r["conf"] = r["conf"] * 0.5
            r["why"].append(r["eco_flag"])
    pu = r["p_unknown"] if not np.isnan(r["p_unknown"]) else 0.0
    r["priority"] = round(100 * min(1.0, 0.5 * pu + 0.3 * r["review"] + 0.2 * bool(r["eco_flag"])), 1)
    r["why"] = "; ".join(r["why"])
    return r

# %% [markdown]
# ## Cell 9: unit tests with made-up inputs
# These inputs are invented, only to prove each rule fires when it should. They are not results.

# %%
def mk(mod, dec, sp=None, pc=0.9, pu=0.1, pn=0.0, cl=None):
    return dict(modality=mod, decision=dec, species=sp if dec == "known" else None, candidate=sp,
                p_correct=pc, p_unknown=pu, p_noise=pn, cluster=cl)

TESTS = [
    ("only audio, known",              mk("audio", "known", "comkin1"), None, None, "F1"),
    ("only camera, unfamiliar",        None, mk("image", "unfamiliar", "mazama_temama", pu=0.9, cl="I1"), None, "F1"),
    ("audio noise + camera known",     mk("audio", "noise", pn=0.95), mk("image", "known", "puma_concolor"), None, "F2"),
    ("audio ambiguous + camera known", mk("audio", "ambiguous", "categr", pc=0.4), mk("image", "known", "crax_rubra"), None, "F3"),
    ("same species (synthetic name)",  mk("audio", "known", "crax_rubra", pc=0.7), mk("image", "known", "crax_rubra", pc=0.8), None, "F4"),
    ("bird call + mammal photo",       mk("audio", "known", "comkin1"), mk("image", "known", "panthera_onca"), None, "F5"),
    ("bird call + different bird photo", mk("audio", "known", "comkin1", pc=0.6), mk("image", "known", "crax_rubra", pc=0.9), None, "F6"),
    ("camera known, audio never learnt it", mk("audio", "unfamiliar", "categr", pu=0.8, cl="A13"), mk("image", "known", "puma_concolor", pc=0.95), None, "F7"),
    ("audio knows it but camera says unfamiliar", mk("audio", "known", "crax_rubra", pc=0.6), mk("image", "unfamiliar", "crax_rubra", pu=0.9, cl="I2"), None, "F8"),
    ("both unfamiliar",                mk("audio", "unfamiliar", pu=0.8, cl="A12"), mk("image", "unfamiliar", pu=0.7, cl="I0"), None, "F9"),
    ("African elephant photo at an Indian site", None, mk("image", "known", "loxodonta_africana", pc=0.95), "IND", "F1+E"),
    ("camera saw a motorcycle, audio known", mk("audio", "known", "comkin1"), dict(mk("image", "noise"), p_noise=1.0), None, "F2"),
]
rows = []
for name, ta, ti, realm, expect in TESTS:
    if ta is not None and "crax_rubra" in (ta.get("species") or "", ta.get("candidate") or ""):
        VOCAB["audio"] = AUDIO_VOCAB | {"crax_rubra"}         # pretend the audio list had it, for this test only
    out = fuse(ta, ti, realm)
    VOCAB["audio"] = AUDIO_VOCAB
    rows.append(dict(test=name, expected=expect, got=out["rule"], decision=out["decision"],
                     species=", ".join(out["species"]), conf=round(out["conf"], 3) if out["conf"] == out["conf"] else None,
                     review=out["review"], why=out["why"]))
RULE_TESTS = pd.DataFrame(rows)
RULE_TESTS["pass"] = RULE_TESTS["expected"] == RULE_TESTS["got"]
RULE_TESTS.to_csv(OUT / "fusion_rule_tests.csv", index=False)
print(f"rule tests passed: {RULE_TESTS['pass'].sum()} / {len(RULE_TESTS)}")
RULE_TESTS[["test", "expected", "got", "decision", "species", "conf", "review", "pass"]]

# %% [markdown]
# ## Cell 10: demo on real test items, paired at random (clearly a demo)
# We take real items from the **eval half only**, and pair an audio window with a camera crop for every
# combination of decisions (and with one side missing). The numbers inside each pair are real model
# outputs; the pairing is not a real field event. The event site is the audio recording's site, so the
# plausibility check (E) correctly notices that African or Central American mammals don't fit an Indian site.
# Camera-only pairs use the camera's own realm (learnt from its training images).

# %%
N_PER = 60
ev = OBS[OBS["split"] == "eval"]
pools = {(m, d): ev[(ev["modality"] == m) & (ev["decision"] == d)] for m in ("audio", "image")
         for d in ("known", "unfamiliar", "ambiguous", "noise")}
combos = [(da, di) for da in ("known", "unfamiliar", "ambiguous", "noise", None)
          for di in ("known", "unfamiliar", None) if not (da is None and di is None)]
demo = []
for da, di in combos:
    for _ in range(N_PER):
        ra = pools[("audio", da)].sample(1, random_state=int(RNG.integers(1e9))).iloc[0].to_dict() if da else None
        ri = pools[("image", di)].sample(1, random_state=int(RNG.integers(1e9))).iloc[0].to_dict() if di else None
        realm = ra["realm"] if ra else (ri["realm"] if ri else None)
        out = fuse(ra, ri, realm)
        wrong = [not m["right"] for m in (ra, ri) if m is not None and m["decision"] != "ambiguous"]
        demo.append(dict(audio_decision=da or "missing", image_decision=di or "missing",
                         audio_item=ra["item_id"] if ra else None, image_item=ri["item_id"] if ri else None,
                         audio_truth=ra["truth_label"] if ra else None, image_truth=ri["truth_label"] if ri else None,
                         site_realm=realm, any_model_wrong=any(wrong), **out))
DEMO = pd.DataFrame(demo)
DEMO["species"] = DEMO["species"].map(lambda s: ", ".join(s))
DEMO["clusters"] = DEMO["clusters"].map(lambda s: ", ".join(s))
DEMO["rule_core"] = DEMO["rule"].str.replace("+E", "", regex=False)
DEMO.to_csv(OUT / "fusion_demo_pairs.csv", index=False)

print("Which rule fired, for each pairing (before the plausibility step):")
print(pd.crosstab([DEMO["audio_decision"], DEMO["image_decision"]], DEMO["rule_core"]))
single = DEMO[(DEMO["audio_decision"] == "missing") | (DEMO["image_decision"] == "missing")]
single_kept = (single["decision_before_eco"] == single[["audio_decision", "image_decision"]]
               .apply(lambda r: r["image_decision"] if r["audio_decision"] == "missing" else r["audio_decision"], axis=1)).mean()
both = DEMO[(DEMO["audio_decision"] != "missing") & (DEMO["image_decision"] != "missing")]
flag = both.groupby("review")["any_model_wrong"].mean()
print(f"\nmissing modality: the remaining answer is kept unchanged in {single_kept:.0%} of single-modality cases")
print(f"pairs sent for review: {both['review'].mean():.0%}")
print(f"share of pairs where a model was wrong: review={flag.get(True, np.nan):.2f} vs not-review={flag.get(False, np.nan):.2f}")
print(f"plausibility flag fired on {DEMO['eco_flag'].astype(bool).mean():.0%} of demo pairs "
      f"(expected: the photos were not taken at the audio sites)")

# %% [markdown]
# ## Cell 10b: real plausibility check on camera results alone
# This one is not a demo: every eval-half camera crop is checked against its own camera's realm.
# If the model names an African species at a camera whose training animals are all Central American,
# the name is probably wrong. We count how often those flagged names really are wrong.

# %%
cam = OBS[(OBS["modality"] == "image") & (OBS["split"] == "eval") & (OBS["decision"] == "known")]
cam_out = pd.DataFrame([fuse(None, row, row["realm"]) for row in cam.to_dict("records")], index=cam.index)
cam_flag = cam_out["eco_flag"].astype(bool)
cam_with_realm = cam["realm"].notna()
eco_check = {
    "camera known crops checked (eval half, camera has a realm)": int(cam_with_realm.sum()),
    "flagged not native": int(cam_flag.sum()),
    "wrong-name rate when flagged": round(float((~cam.loc[cam_flag, "right"].astype(bool)).mean()), 3) if cam_flag.any() else None,
    "wrong-name rate when not flagged": round(float((~cam.loc[~cam_flag & cam_with_realm, "right"].astype(bool)).mean()), 3),
}
print(json.dumps(eco_check, indent=1))

# %% [markdown]
# ## Cell 11: concept-matched showcase: a cow heard, cattle seen
# The only real overlap in meaning: ESC-50 has "cow" sound clips, and the camera test has cattle
# (`bos_taurus`), which the camera model never learnt (held-out). Both models should say "unfamiliar".
# This shows rule F9 on matching animals. It is still not the same animal at the same place.

# %%
cow_a = OBS[(OBS["modality"] == "audio") & (OBS["truth_label"] == "cow")]
cow_i = OBS[(OBS["modality"] == "image") & (OBS["truth_label"] == "bos_taurus")].sample(len(cow_a), random_state=SEED)
cow = pd.DataFrame([dict(audio_item=x["item_id"], audio_decision=x["decision"], image_item=y["item_id"],
                         image_decision=y["decision"], **fuse(x, y))
                    for x, y in zip(cow_a.to_dict("records"), cow_i.to_dict("records"))])
cow["clusters"] = cow["clusters"].map(lambda s: ", ".join(s))
cow.to_csv(OUT / "fusion_cow_showcase.csv", index=False)
print(cow[["audio_decision", "image_decision", "rule", "decision", "conf", "clusters"]])

# %% [markdown]
# ## Cell 12: real site and time matching (ready for field data)
# If both sides ever have a site and a time, this pairs audio and camera items recorded at the same site
# within `WINDOW_MIN` minutes, and runs the same rules on those real events. Today it finds 0 pairs,
# because the audio export has no time, meta.csv has camera ids but no time, and the two datasets
# come from different places.

# %%
WINDOW_MIN = 10
def real_pairs(obs, window_min=WINDOW_MIN):
    a = obs[(obs["modality"] == "audio") & obs["site"].notna() & obs["time"].notna()]
    i = obs[(obs["modality"] == "image") & obs["site"].notna() & obs["time"].notna()]
    if a.empty or i.empty:
        return pd.DataFrame(), (f"audio items with site+time: {len(a)}, camera items with site+time: {len(i)}")
    m = a.merge(i, on="site", suffixes=("_a", "_i"))
    m = m[(m["time_a"] - m["time_i"]).abs() <= pd.Timedelta(minutes=window_min)]
    return m, f"{len(m)} real same-site, same-time pairs"
REAL, msg = real_pairs(OBS)
print("real pairs:", msg)

# %% [markdown]
# ## Cell 13: save a summary for the dashboard and the write-up

# %%
summary = {
    "species_overlap": overlap,
    "per_modality_real_numbers": per_modality,
    "calibration": cal_report,
    "rule_tests_passed": f"{int(RULE_TESTS['pass'].sum())}/{len(RULE_TESTS)}",
    "demo": {
        "pairs": int(len(DEMO)),
        "rule_counts": DEMO["rule_core"].value_counts().to_dict(),
        "missing_modality_answer_kept": round(float(single_kept), 3),
        "review_rate_both_present": round(float(both["review"].mean()), 3),
        "model_wrong_rate_if_review": round(float(flag.get(True, np.nan)), 3),
        "model_wrong_rate_if_not_review": round(float(flag.get(False, np.nan)), 3),
        "eco_flag_rate": round(float(DEMO["eco_flag"].astype(bool).mean()), 3),
    },
    "cow_showcase_rules": cow["rule"].value_counts().to_dict(),
    "camera_plausibility_check": eco_check,
    "real_site_time_pairs": msg,
    "note": "Demo pairs are random pairings of real test items; not field events. No fused accuracy is claimed.",
}
json.dump(summary, open(OUT / "fusion_summary.json", "w"), indent=1, default=str)
print(json.dumps(summary, indent=1, default=str))
print("\nfiles:", sorted(p.name for p in OUT.iterdir()))
