# %% [markdown]
# # PS2 Beyond the Canopy: IMAGE pipeline (camera-trap photos)
# Mirrors the audio notebook: **photo -> MegaDetector crop (or "empty" = noise) -> ConvNeXt-Tiny classifier ->
# kNN + thresholds tuned on validation -> 4-way decision (known / unfamiliar / noise / ambiguous) ->
# UMAP + HDBSCAN clusters of unknowns -> test once -> test_decisions.csv**
#
# Team training rules: train / val / test split (grouped by camera site when the data has sites),
# batches over epochs, train and val loss + accuracy printed every epoch with an over/underfitting note,
# final test accuracy printed once at the end.
#
# **Run order:** set `DEBUG = True`, Run All (a few minutes). If it finishes, set `DEBUG = False` and Run All again.
# Kaggle settings: Accelerator = GPU, Internet = On (for ConvNeXt weights and MegaDetector, first run only).

# %%
# ==== Cell 1: Config (the only cell you normally edit) ====
import os, sys, json, math, random, time, warnings
from pathlib import Path
warnings.filterwarnings("ignore")

DEBUG = True                  # True = small slice for a quick end-to-end check
SEED = 42

INPUT = Path(os.environ.get("PS2_INPUT", "/kaggle/input"))
WORK = Path(os.environ.get("PS2_WORK", "/kaggle/working"))
WORK.mkdir(parents=True, exist_ok=True)

# Where the photos are. Leave DATA_DIRS empty to auto-find under /kaggle/input.
#  - folder-per-class sets (Animal Image 90, Indian Animal Dataset...): point at the folder holding the class folders
#  - Conservision-style sets (train_features.csv + train_labels.csv with one column per class): auto-detected
DATA_DIRS = []
EMPTY_LABELS = {"blank", "empty", "none", "background", "nothing"}   # these class names mean "no animal" = noise

BACKBONE = "convnext_tiny"    # convnext_tiny | efficientnet_b0 | resnet18 | resnet34 | mobilenet_v3_large
IMAGE_SIZE = int(os.environ.get("PS2_IMG", 224))
BATCH = 32
EPOCHS = 3 if DEBUG else 12
LR = 3e-4                     # fine-tuning a pretrained CNN: keep it small
WEIGHT_DECAY = 0.05
PATIENCE = 4                  # early stop if val accuracy hasn't improved for this many epochs
FREEZE_BACKBONE = False       # True = train only the last layer (fast, for very small datasets)

MIN_IMG_PER_CLASS = 20
MAX_IMG_PER_CLASS = 40 if DEBUG else 600
MAX_CLASSES = 10 if DEBUG else None     # None = every eligible class
N_HELDOUT_CLASSES = 4 if DEBUG else 6   # never trained on; used as "unknown" (half val, half test)
KNN_K = 5

USE_MEGADETECTOR = True       # False = skip detection and classify whole photos
MD_MODEL = "MDV5A"
MD_MIN_CONF = 0.20            # animal box needs at least this confidence, else the frame counts as empty
MAX_MD_IMAGES = 300 if DEBUG else None

random.seed(SEED)
import numpy as np
np.random.seed(SEED)
print("DEBUG =", DEBUG, "| backbone:", BACKBONE, "| input:", INPUT, "| work:", WORK)

# %%
# ==== Cell 2: Imports ====
try:
    import umap  # noqa
except ImportError:
    os.system(f"{sys.executable} -m pip install -q umap-learn")
import pandas as pd
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (f1_score, roc_auc_score, classification_report, confusion_matrix,
                             adjusted_rand_score, normalized_mutual_info_score)
from sklearn.neighbors import NearestNeighbors
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import models as tvm, transforms
import matplotlib
import matplotlib.pyplot as plt
torch.manual_seed(SEED)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
print("torch device:", DEV)
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# %%
# ==== Cell 3 (Step 1): build one table of photos: path, label, group (camera site) ====
def norm_label(s):
    return str(s).strip().lower().replace(" ", "_")

def from_conservision_csv(root):
    """train_features.csv (id, filepath, site) + train_labels.csv (id + one 0/1 column per class)."""
    feats = next(iter(sorted(root.rglob("train_features.csv"))), None)
    labs = next(iter(sorted(root.rglob("train_labels.csv"))), None)
    if feats is None or labs is None:
        return None
    f, l = pd.read_csv(feats), pd.read_csv(labs)
    cls_cols = [c for c in l.columns if c != "id"]
    l["label"] = l[cls_cols].idxmax(axis=1)
    df = f.merge(l[["id", "label"]], on="id")
    path_col = next(c for c in df.columns if "path" in c.lower())
    df["path"] = df[path_col].map(lambda p: str((feats.parent / p).resolve()))
    df["group"] = "site::" + df["site"].astype(str) if "site" in df else "img::" + df["id"].astype(str)
    print(f"Conservision-style CSV found in {feats.parent} ({len(df)} photos, groups = camera sites)")
    return df[["path", "label", "group"]]

def from_class_folders(root):
    """root/<class>/*.jpg (also root/train/<class>, root/test/<class>: all pooled, we re-split by group)."""
    rows = []
    for img in root.rglob("*"):
        if img.suffix.lower() in IMG_EXT and img.is_file():
            cls = img.parent.name
            if cls.lower() in ("train", "test", "val", "valid", "images"):
                continue
            rows.append((str(img), cls, f"img::{img}"))   # no site info: each photo is its own group
    if not rows:
        return None
    print(f"Folder-per-class data found in {root} ({len(rows)} photos, no camera-site info)")
    return pd.DataFrame(rows, columns=["path", "label", "group"])

roots = [Path(d) for d in DATA_DIRS] or [INPUT]
parts = []
for r in roots:
    t = from_conservision_csv(r)
    parts.append(t if t is not None else from_class_folders(r))
meta = pd.concat([p for p in parts if p is not None], ignore_index=True)
meta["label"] = meta.label.map(norm_label)
meta = meta[meta.path.map(os.path.exists)].drop_duplicates("path").reset_index(drop=True)
meta["is_empty"] = meta.label.isin(EMPTY_LABELS)

counts = meta[~meta.is_empty].label.value_counts()
eligible = counts[counts >= MIN_IMG_PER_CLASS].index.tolist()
rng = np.random.default_rng(SEED)
rng.shuffle(eligible)
if MAX_CLASSES:
    eligible = eligible[:MAX_CLASSES + N_HELDOUT_CLASSES]
HELDOUT = sorted(eligible[:N_HELDOUT_CLASSES])              # never trained on
KNOWN = sorted(eligible[N_HELDOUT_CLASSES:])
HELDOUT_VAL, HELDOUT_TEST = HELDOUT[: len(HELDOUT) // 2], HELDOUT[len(HELDOUT) // 2:]
keep = meta.label.isin(eligible) | meta.is_empty
meta = meta[keep].sample(frac=1, random_state=SEED)
meta = meta[meta.groupby("label").cumcount() < MAX_IMG_PER_CLASS].reset_index(drop=True)
meta["heldout"] = meta.label.isin(HELDOUT)
HAS_EMPTY = bool(meta.is_empty.any())
CLASSES = KNOWN + (["empty"] if HAS_EMPTY else [])           # what the classifier learns
meta.loc[meta.is_empty, "label"] = "empty"
print(f"{len(KNOWN)} known classes, {len(HELDOUT)} hidden ({len(HELDOUT_VAL)} val / {len(HELDOUT_TEST)} test), "
      f"empty frames: {int(meta.is_empty.sum())}")
print("known:", KNOWN, "\nhidden:", HELDOUT)

# %%
# ==== Cell 4 (Step 2): grouped 70/15/15 split BEFORE any training ====
def grouped_split(df, seed=SEED):
    gss = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
    tr, rest = next(gss.split(df, groups=df.group))
    rest_df = df.iloc[rest]
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed)
    va, te = next(gss2.split(rest_df, groups=rest_df.group))
    out = pd.Series("train", index=df.index)
    out.iloc[rest[va]] = "val"
    out.iloc[rest[te]] = "test"
    return out

meta["split"] = None
free = ~meta.heldout
meta.loc[free, "split"] = grouped_split(meta[free])
# hidden classes: never in train; drop photos whose camera site already sits in another split
groups_in = lambda s: set(meta.group[meta.split == s])
for cl_list, target, other in [(HELDOUT_VAL, "val", "test"), (HELDOUT_TEST, "test", "val")]:
    blocked = groups_in("train") | groups_in(other)
    m = meta.heldout & meta.label.isin(cl_list)
    meta.loc[m & ~meta.group.isin(blocked), "split"] = target
n_drop = int((meta.heldout & meta.split.isna()).sum())
meta = meta[meta.split.notna()].reset_index(drop=True)
print("hidden-class photos dropped to avoid site overlap:", n_drop)
for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
    assert not (groups_in(a) & groups_in(b)), f"group leak between {a} and {b}"
assert not (meta.heldout & (meta.split == "train")).any(), "hidden class leaked into train"
for s_ in ("val", "test"):
    if not (meta.heldout & (meta.split == s_)).any():
        print(f"WARNING: no hidden-class photos in {s_}. Raise N_HELDOUT_CLASSES or MAX_IMG_PER_CLASS.")
print(pd.crosstab(meta.label, meta.split).reindex(columns=["train", "val", "test"], fill_value=0))

# %%
# ==== Cell 5 (Step 3): MegaDetector -> one crop per photo (biggest-confidence animal box) ====
# Empty frames (no animal box over MD_MIN_CONF) become "noise" evidence for the decision rule.
CROP_DIR = WORK / ("crops_debug" if DEBUG else "crops")
CROP_DIR.mkdir(exist_ok=True)
meta["img"] = meta.path            # what the classifier reads (crop if we have one)
meta["md_conf"] = np.nan

def run_megadetector(meta):
    cache = CROP_DIR / "md_results.csv"
    if cache.exists():
        print("Loading cached MegaDetector results from", cache)
        return pd.read_csv(cache, index_col=0)
    try:
        from megadetector.detection.run_detector import load_detector
    except ImportError:
        os.system(f"{sys.executable} -m pip install -q megadetector")
        from megadetector.detection.run_detector import load_detector
    if os.environ.get("PS2_FAKE_MD"):                  # offline smoke-test hook only, ignore on Kaggle
        class _Fake:
            def generate_detections_one_image(self, im, image_id=None, detection_threshold=0.05):
                a = np.asarray(im.convert("L"), dtype=np.float32)
                dets = [] if a.std() < 18 else [dict(category="1", conf=0.9, bbox=[0.2, 0.2, 0.6, 0.6])]
                return dict(detections=dets)
        det = _Fake()
    else:
        det = load_detector(MD_MODEL)
    idx = meta.index if MAX_MD_IMAGES is None else meta.index[:MAX_MD_IMAGES]
    out = {}
    t0 = time.time()
    for n, i in enumerate(idx):
        try:
            im = Image.open(meta.at[i, "path"]).convert("RGB")
            res = det.generate_detections_one_image(im, image_id=str(i), detection_threshold=0.05)
            animals = [d for d in res.get("detections") or [] if str(d["category"]) == "1"]
            if animals:
                best = max(animals, key=lambda d: d["conf"])
                x, y, w, h = best["bbox"]                    # normalised x_min, y_min, width, height
                W, H = im.size
                pad = 0.1
                box = (max(0, (x - pad * w) * W), max(0, (y - pad * h) * H),
                       min(W, (x + w + pad * w) * W), min(H, (y + h + pad * h) * H))
                crop_path = CROP_DIR / f"{i}.jpg"
                im.crop(tuple(int(v) for v in box)).save(crop_path, quality=92)
                out[i] = dict(md_conf=best["conf"], img=str(crop_path) if best["conf"] >= MD_MIN_CONF else meta.at[i, "path"])
            else:
                out[i] = dict(md_conf=0.0, img=meta.at[i, "path"])
        except Exception as e:
            out[i] = dict(md_conf=np.nan, img=meta.at[i, "path"])
        if n % 200 == 0:
            print(f"MegaDetector {n}/{len(idx)}  ({time.time() - t0:.0f}s)")
    df = pd.DataFrame.from_dict(out, orient="index")
    df.to_csv(cache)
    return df

if USE_MEGADETECTOR:
    try:
        md = run_megadetector(meta)
        meta.loc[md.index, "md_conf"] = md.md_conf
        meta.loc[md.index, "img"] = md.img
        has = meta.md_conf.notna()
        print(f"MegaDetector ran on {int(has.sum())} photos | animal found: {(meta.md_conf[has] >= MD_MIN_CONF).mean():.2%}")
        print("empty-frame check: share of 'empty' photos with no animal box:",
              f"{(meta.md_conf[has & meta.is_empty] < MD_MIN_CONF).mean():.2%}" if (has & meta.is_empty).any() else "n/a")
    except Exception as e:
        print(f"MegaDetector unavailable ({type(e).__name__}: {e}). Using whole photos.")
        USE_MEGADETECTOR = False

# %%
# ==== Cell 6 (Step 4): ConvNeXt-Tiny (or another torchvision backbone) with a separate embedding ====
HEADS = {  # name: (builder, weights enum, path of the final Linear)
    "convnext_tiny": (tvm.convnext_tiny, "ConvNeXt_Tiny_Weights", "classifier.2"),
    "efficientnet_b0": (tvm.efficientnet_b0, "EfficientNet_B0_Weights", "classifier.1"),
    "resnet18": (tvm.resnet18, "ResNet18_Weights", "fc"),
    "resnet34": (tvm.resnet34, "ResNet34_Weights", "fc"),
    "mobilenet_v3_large": (tvm.mobilenet_v3_large, "MobileNet_V3_Large_Weights", "classifier.3"),
}

def _walk(m, path):
    parts = path.split(".")
    for p in parts[:-1]:
        m = m[int(p)] if p.isdigit() else getattr(m, p)
    return m, parts[-1]

class Classifier(nn.Module):
    """backbone -> embedding (used for kNN novelty) -> dropout + linear head (class scores)."""
    def __init__(self, name, n_out, pretrained=True, freeze=False):
        super().__init__()
        builder, wname, head_path = HEADS[name]
        loaded = False
        try:
            self.backbone = builder(weights=getattr(tvm, wname).DEFAULT if pretrained else None)
            loaded = pretrained
        except Exception as e:
            print(f"[warn] pretrained weights for {name} not available ({type(e).__name__}); training from random weights")
            self.backbone = builder(weights=None)
        parent, last = _walk(self.backbone, head_path)
        old = parent[int(last)] if last.isdigit() else getattr(parent, last)
        if last.isdigit():
            parent[int(last)] = nn.Identity()
        else:
            setattr(parent, last, nn.Identity())
        self.dim = old.in_features
        if freeze and loaded:
            for p in self.backbone.parameters():
                p.requires_grad = False
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(self.dim, n_out))
    def embed(self, x):
        return self.backbone(x)
    def forward(self, x):
        return self.head(self.embed(x))

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
train_tf = transforms.Compose([
    transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.6, 1.0)), transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(0.3, 0.3, 0.2, 0.02), transforms.RandomGrayscale(0.1),   # night IR shots are grey
    transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
eval_tf = transforms.Compose([
    transforms.Resize(int(IMAGE_SIZE * 1.14)), transforms.CenterCrop(IMAGE_SIZE),
    transforms.ToTensor(), transforms.Normalize(MEAN, STD)])

class ImgDS(Dataset):
    def __init__(self, idx, y, tf):
        self.idx, self.y, self.tf = np.asarray(idx), np.asarray(y), tf
    def __len__(self):
        return len(self.idx)
    def __getitem__(self, i):
        im = Image.open(meta.at[self.idx[i], "img"]).convert("RGB")
        return self.tf(im), int(self.y[i])

c_of = {c: i for i, c in enumerate(CLASSES)}
c_idx = {s: meta.index[(meta.split == s) & ~meta.heldout].values for s in ["train", "val", "test"]}
c_y = {s: meta.loc[c_idx[s], "label"].map(c_of).values.astype(np.int64) for s in c_idx}
cnt = np.bincount(c_y["train"], minlength=len(CLASSES)).astype(np.float32)
cls_w = torch.tensor(cnt.sum() / (len(CLASSES) * np.maximum(cnt, 1)), device=DEV)   # rare classes count more
print("train photos per class:", dict(zip(CLASSES, cnt.astype(int))))
NW = 2
mk = lambda s, tf, shuf: DataLoader(ImgDS(c_idx[s], c_y[s], tf), batch_size=BATCH, shuffle=shuf,
                                    num_workers=NW, pin_memory=DEV == "cuda", drop_last=shuf and len(c_idx[s]) > BATCH)
model = Classifier(BACKBONE, len(CLASSES), pretrained=True, freeze=FREEZE_BACKBONE).to(DEV)
n_par = sum(p.numel() for p in model.parameters())
n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Model: {BACKBONE} | params {n_par:,} ({n_par / 1e6:.2f}M) | trainable {n_tr:,} | embedding dim {model.dim}")

# %%
# ==== Cell 7 (Step 5): train in batches, validate every epoch ====
def run_epoch(model, loader, opt=None, scaler=None):
    train = opt is not None
    model.train(train)
    tot, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(DEV, non_blocking=True), y.to(DEV, non_blocking=True)
            with torch.autocast(device_type="cuda" if DEV == "cuda" else "cpu", enabled=scaler is not None):
                lg = model(x)
                loss = F.cross_entropy(lg, y, weight=cls_w if train else None, label_smoothing=0.1 if train else 0.0)
            if train:
                opt.zero_grad(set_to_none=True)
                if scaler is not None:
                    scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
                else:
                    loss.backward(); opt.step()
            tot += loss.item() * len(y); correct += (lg.argmax(1) == y).sum().item(); n += len(y)
    return tot / max(n, 1), correct / max(n, 1)

opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=WEIGHT_DECAY)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
scaler = torch.amp.GradScaler("cuda") if DEV == "cuda" else None
tr_loader, va_loader = mk("train", train_tf, True), mk("val", eval_tf, False)
hist, best, best_ep, wait = [], -1.0, 0, 0
for ep in range(1, EPOCHS + 1):
    t0 = time.time()
    tl, ta = run_epoch(model, tr_loader, opt, scaler)
    vl, va = run_epoch(model, va_loader)
    sched.step()
    gap = ta - va
    flag = ("  <- possible underfitting" if ta < 0.5 else "  <- possible overfitting" if gap > 0.15 else "  good fit")
    print(f"[image] epoch {ep:02d} | train loss {tl:.4f} acc {ta:.4f} | val loss {vl:.4f} acc {va:.4f} | {time.time() - t0:.0f}s{flag}")
    hist.append(dict(epoch=ep, train_loss=tl, train_acc=ta, val_loss=vl, val_acc=va))
    if va > best:
        best, best_ep, wait = va, ep, 0
        torch.save(dict(state=model.state_dict(), classes=CLASSES, backbone=BACKBONE, image_size=IMAGE_SIZE),
                   WORK / "image_classifier.pt")
    else:
        wait += 1
        if wait >= PATIENCE:
            print(f"[image] early stop, best epoch {best_ep}"); break
model.load_state_dict(torch.load(WORK / "image_classifier.pt", map_location=DEV)["state"])
print(f"[image] best val accuracy {best:.4f} at epoch {best_ep}")
h = pd.DataFrame(hist); h.to_csv(WORK / "image_history.csv", index=False)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
ax[0].plot(h.epoch, h.train_loss, label="train"); ax[0].plot(h.epoch, h.val_loss, label="val"); ax[0].set_title("loss"); ax[0].legend()
ax[1].plot(h.epoch, h.train_acc, label="train"); ax[1].plot(h.epoch, h.val_acc, label="val"); ax[1].set_title("accuracy"); ax[1].legend()
plt.savefig(WORK / "image_curves.png", dpi=110, bbox_inches="tight"); plt.show()

# %%
# ==== Cell 8 (Step 6): tune on VALIDATION only: kNN novelty distance + thresholds ====
@torch.no_grad()
def probs_and_emb(idx):
    model.eval()
    P, E = [], []
    loader = DataLoader(ImgDS(idx, np.zeros(len(idx)), eval_tf), batch_size=64, shuffle=False, num_workers=NW)
    for x, _ in loader:
        x = x.to(DEV)
        e = model.embed(x)
        P.append(model.head(e).softmax(1).float().cpu().numpy()); E.append(e.float().cpu().numpy())
    if not P:
        return np.zeros((0, len(CLASSES))), np.zeros((0, model.dim))
    return np.concatenate(P), np.concatenate(E)

def l2n(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-9)

EMPTY_I = c_of.get("empty")
known_cols = [c_of[c] for c in KNOWN]
bank_idx = c_idx["train"][meta.loc[c_idx["train"], "label"].isin(KNOWN).values]
_, BANK = probs_and_emb(bank_idx)
knn = NearestNeighbors(n_neighbors=min(KNN_K, len(BANK)), metric="cosine").fit(l2n(BANK))
def unk_score(E, P):
    d = knn.kneighbors(l2n(E))[0].mean(1) if len(E) else np.zeros(0)
    return d - 0.5 * P[:, known_cols].max(1)          # higher = more unknown (same formula as audio)

val_known = c_idx["val"][meta.loc[c_idx["val"], "label"].isin(KNOWN).values]
val_unk = meta.index[(meta.split == "val") & meta.heldout].values
Pk, Ek = probs_and_emb(val_known)
sk = unk_score(Ek, Pk)
if len(val_unk):
    Pu, Eu = probs_and_emb(val_unk)
    su = unk_score(Eu, Pu)
    yv = np.r_[np.zeros(len(sk)), np.ones(len(su))]
    print("val unknown AUROC (kNN - 0.5*maxprob): %.4f" % roc_auc_score(yv, np.r_[sk, su]))
T_LOW, T_HIGH = np.quantile(sk, 0.80), np.quantile(sk, 0.95)
MIN_CONF = 0.50               # top known-class prob below this -> not "known"
NOISE_MIN = 0.60              # classifier's "empty" prob needed to call noise
print(f"unknown-score thresholds: known <= {T_LOW:.4f} < ambiguous < {T_HIGH:.4f} <= unfamiliar")

# %%
# ==== Cell 9 (Step 7): the 4-way decision rule ====
# 1. MegaDetector found no animal (conf < MD_MIN_CONF) or classifier says "empty" >= NOISE_MIN -> noise
# 2. unknown score <= T_LOW and top known prob >= MIN_CONF -> known (with species)
# 3. unknown score >= T_HIGH -> unfamiliar
# 4. anything else -> ambiguous
def decide_arrays(P, E, md_confs):
    sc = unk_score(E, P)
    out = []
    for k in range(len(P)):
        mdc = md_confs[k]
        p_empty = P[k, EMPTY_I] if EMPTY_I is not None else 0.0
        top = known_cols[int(P[k, known_cols].argmax())]
        top_p = float(P[k, top])
        if (USE_MEGADETECTOR and not np.isnan(mdc) and mdc < MD_MIN_CONF) or p_empty >= NOISE_MIN:
            d = "noise"
        elif sc[k] <= T_LOW and top_p >= MIN_CONF:
            d = "known"
        elif sc[k] >= T_HIGH:
            d = "unfamiliar"
        else:
            d = "ambiguous"
        out.append(dict(decision=d, species=CLASSES[top] if d == "known" else "",
                        gate="empty" if d == "noise" else "animal", gate_conf=float(1 - p_empty),
                        md_conf=None if np.isnan(mdc) else float(mdc), unk_score=float(sc[k]),
                        confidence=top_p if d == "known" else float(1 - p_empty)))
    return out

def decide(idx):
    P, E = probs_and_emb(idx)
    return pd.DataFrame(decide_arrays(P, E, meta.loc[idx, "md_conf"].values.astype(float)), index=idx), E

def truth(row):
    if row.is_empty:
        return "noise"
    return "unfamiliar" if row.heldout else "known"

# %%
# ==== Cell 10 (Step 9): FINAL TEST (run once) ====
print("=" * 70, "\nFINAL TEST (used once)\n" + "=" * 70)
te_loss, te_acc = run_epoch(model, mk("test", eval_tf, False))
Pt, _ = probs_and_emb(c_idx["test"])
print(f"Classifier TEST accuracy (known + empty classes): {te_acc:.4f} | test loss {te_loss:.4f} | {len(c_idx['test'])} photos")
print(classification_report(c_y["test"], Pt.argmax(1), labels=list(range(len(CLASSES))), target_names=CLASSES, zero_division=0))
cm = confusion_matrix(c_y["test"], Pt.argmax(1), labels=list(range(len(CLASSES))))
plt.figure(figsize=(max(5, len(CLASSES) * 0.5), max(4, len(CLASSES) * 0.45)))
plt.imshow(cm, cmap="Blues"); plt.xticks(range(len(CLASSES)), CLASSES, rotation=90); plt.yticks(range(len(CLASSES)), CLASSES)
plt.title("Image classifier: test confusion matrix"); plt.colorbar()
plt.savefig(WORK / "image_confusion.png", dpi=110, bbox_inches="tight"); plt.show()

test_known = c_idx["test"][meta.loc[c_idx["test"], "label"].isin(KNOWN).values]
test_unk = meta.index[(meta.split == "test") & meta.heldout].values
if len(test_unk) and len(test_known):
    Pk_t, Ek_t = probs_and_emb(test_known); Pu_t, Eu_t = probs_and_emb(test_unk)
    sk_t, su_t = unk_score(Ek_t, Pk_t), unk_score(Eu_t, Pu_t)
    y = np.r_[np.zeros(len(sk_t)), np.ones(len(su_t))]
    fpr95 = (sk_t >= np.quantile(su_t, 0.05)).mean()
    print(f"Unknown detection [hidden classes]: AUROC {roc_auc_score(y, np.r_[sk_t, su_t]):.4f} | FPR@95%TPR {fpr95:.4f}")

test_idx = meta.index[meta.split == "test"].values
dec, E_test = decide(test_idx)
dec["truth"] = meta.loc[test_idx].apply(truth, axis=1)
order = ["known", "unfamiliar", "noise", "ambiguous"]
print("\n4-way decision (rows = truth, cols = decision):")
print(pd.crosstab(dec.truth, dec.decision).reindex(columns=order, fill_value=0))
decided = dec[dec.decision != "ambiguous"]
four_way_acc = (decided.decision == decided.truth).mean() if len(decided) else float("nan")
print(f"4-way accuracy on non-ambiguous photos: {four_way_acc:.4f} | ambiguous rate: {(dec.decision == 'ambiguous').mean():.4f}")
kn = dec[(dec.truth == "known") & (dec.decision == "known")]
if len(kn):
    print(f"known photos also given the right species: {(kn.species == meta.loc[kn.index, 'label']).mean():.4f}")
out_csv = dec.join(meta[["path", "label", "group"]].rename(columns={"label": "primary"}))
out_csv.insert(0, "source", "image")
out_csv.to_csv(WORK / "image_test_decisions.csv")

# %%
# ==== Cell 11 (Step 8): UMAP + HDBSCAN on photos the system called "unfamiliar" ====
from sklearn.cluster import HDBSCAN
pos = {i: k for k, i in enumerate(test_idx)}
unf = dec.index[dec.decision == "unfamiliar"].values
print("unfamiliar photos to cluster:", len(unf))
if len(unf) >= 10:
    Eu = l2n(E_test[[pos[i] for i in unf]])
    nn_ = min(15, len(unf) - 1)
    Z = umap.UMAP(n_components=min(10, len(unf) - 2), n_neighbors=nn_, min_dist=0.0, metric="cosine",
                  random_state=SEED).fit_transform(Eu)
    cl = HDBSCAN(min_cluster_size=max(3, len(unf) // 50), min_samples=2).fit_predict(Z)
    true = meta.loc[unf, "label"].values
    m = cl >= 0
    print(f"clusters: {cl.max() + 1} | photos left unclustered: {(~m).mean():.2%}")
    if m.sum() > 1:
        print(f"cluster quality vs true hidden class: ARI {adjusted_rand_score(true[m], cl[m]):.4f} | NMI {normalized_mutual_info_score(true[m], cl[m]):.4f}")
    Z2 = umap.UMAP(n_components=2, n_neighbors=nn_, metric="cosine", random_state=SEED).fit_transform(Eu)
    plt.figure(figsize=(6, 5)); plt.scatter(Z2[:, 0], Z2[:, 1], c=cl, s=10, cmap="tab20")
    plt.title("Unfamiliar photos: UMAP 2-D, coloured by HDBSCAN cluster (-1 = unclustered)")
    plt.savefig(WORK / "image_unknown_clusters.png", dpi=110, bbox_inches="tight"); plt.show()
    pd.DataFrame({"path": meta.loc[unf, "path"].values, "cluster": cl, "true": true}).to_csv(
        WORK / "image_unknown_clusters.csv", index=False)
else:
    print("Too few unfamiliar photos to cluster (need 10). Raise N_HELDOUT_CLASSES or MAX_IMG_PER_CLASS.")

# %%
# ==== Cell 12: summary + saved files + predict() for the backend ====
print("=" * 70)
print(f"FINAL TEST ACCURACY | image classifier: {te_acc:.4f} | 4-way (non-ambiguous): {four_way_acc:.4f}")
print("=" * 70)
np.save(WORK / "image_knn_bank.npy", l2n(BANK).astype(np.float32))
json.dump(dict(KNOWN=KNOWN, HELDOUT=HELDOUT, CLASSES=CLASSES, BACKBONE=BACKBONE, IMAGE_SIZE=IMAGE_SIZE,
               T_LOW=float(T_LOW), T_HIGH=float(T_HIGH), MIN_CONF=MIN_CONF, NOISE_MIN=NOISE_MIN,
               MD_MIN_CONF=MD_MIN_CONF, KNN_K=KNN_K, USE_MEGADETECTOR=USE_MEGADETECTOR),
          open(WORK / "image_decision_config.json", "w"), indent=1)

@torch.no_grad()
def predict_image(path, md_conf=float("nan")):
    """One photo (ideally already cropped by MegaDetector) -> decision dict, for the FastAPI backend."""
    model.eval()
    x = eval_tf(Image.open(path).convert("RGB")).unsqueeze(0).to(DEV)
    e = model.embed(x)
    P = model.head(e).softmax(1).float().cpu().numpy()
    return decide_arrays(P, e.float().cpu().numpy(), [md_conf])[0]

print("example:", predict_image(meta.loc[test_idx[0], "img"]))
print("Saved to", WORK, ":", sorted(p.name for p in WORK.iterdir() if p.is_file() and p.name.startswith("image")))
