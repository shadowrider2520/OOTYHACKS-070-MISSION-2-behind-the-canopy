# Camera-trap open-set species discovery (OOTY Hacks)

Five-layer image pipeline. Each layer is one command, reads the previous layer's
output from `work/`, and can be re-run on its own.

```
camera-trap images
   │  Layer 1  detect    MegaDetector v6 → animal boxes → square crops        work/crops.csv
   │  Layer 2  embed     BioCLIP vs DINOv2 frozen embeddings, pick winner      work/winner.json
   │  Layer 3  finetune  LP-FT: train head, then fine-tune backbone (LLRD)    work/model/
   │  Layer 4  openset   MSP gate → known / unknown → HDBSCAN on unknowns     work/openset/
   ▼  Layer 5  explain   Grad-CAM + nearest references + taxonomy + text       work/explain/index.html
```

## Kaggle + iWildCam (the main path)

1. Upload `camera-trap-pipeline.zip` as a private Kaggle Dataset.
2. Upload `notebooks/kaggle_iwildcam.ipynb` as a new notebook; attach that dataset.
3. Settings: GPU T4 x2, Internet on. No API keys needed.
4. Run all. The notebook streams iWildCam v2.0 (WILDS, ~11 GB) into scratch disk, picks the 20
   most frequent animal species (400 images max each, spread across camera sequences), hides 2 of
   them as "unknown", looks up the taxonomy CSV on GBIF (free, keyless), then runs layers 1–5 on the GPU.

Splits are grouped by camera **sequence**, so near-identical burst frames never sit in both
train and test (that leak would inflate accuracy).

## Install (local)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # GPU strongly recommended for layers 2–3
bash tests/smoke_test.sh                 # 1-minute CPU check, no downloads
```

## Data layout

Labelled training images go in one folder per species (names must match the `label`
column of `configs/taxonomy_nilgiris.csv` if you want BioCLIP text prompts):

```
data/train/chital/IMG_0001.jpg
data/train/sambar/...
```

Unlabelled field images can be any folder (use `--unlabelled` in layer 1).

## Run

```bash
# Layer 1: MegaDetector crops (use --passthrough for pre-cropped sets like ATRW)
python -m ctpipe detect --images data/train --out work   # --backend json --md-json md.json to skip running MD

# Layer 2: compare backbones. --holdout hides species from training so layer 4
# can be scored honestly on "never-seen" animals.
python -m ctpipe embed --work work --backbones bioclip dinov2_b --holdout nilgiri_marten mouse_deer

# Layer 3: fine-tune the winner (or force one with --backbone dinov2_b)
python -m ctpipe finetune --work work --epochs 15

# Layer 4: known/unknown + clustering. Defaults to the test + held-out crops;
# point --crops at a layer-1 crops.csv from new field images for real use.
python -m ctpipe openset --work work

# Layer 5: explanations (add --taxonomy-evidence for zero-shot order/family/genus)
python -m ctpipe explain --work work --taxonomy-evidence
```

Or all at once: `bash run_all.sh data/train nilgiri_marten mouse_deer`.

## What each layer does, and why

**1. Detection.** MegaDetector v6 (`MDV6-yolov10-e` default). The default `--backend ultralytics`
runs the official MDV6 checkpoint with `ultralytics` only, batched on GPU; `--backend pytorchwildlife`
uses Microsoft's package (also supports `MDV5a`); `--backend json --md-json file.json` reads boxes
from an existing MegaDetector output file, so no detector runs at all.
Keeps `animal` boxes ≥ `--conf` (0.2), pads 15 % for context, makes square crops. Empty
frames (often 70 %+ of a camera-trap dump) are counted in `detections.json` and dropped here,
which is the cheapest "noise filter" in the whole system.

**2. Embedding comparison.** Both models are scored with frozen weights on the same split:
linear-probe macro-F1, k-NN accuracy, silhouette, open-set AUROC, and for BioCLIP a
zero-shot accuracy from taxonomy text alone. BioCLIP prompts follow its training format
(`"a photo of Animalia Chordata Mammalia Artiodactyla Cervidae Axis axis with common name chital."`)
and come from the taxonomy CSV. `python -m ctpipe taxonomy --fill-from-gbif --labels labels.txt`
fills missing rows from the free GBIF Species API (no key or signup); check the result by hand.

**3. Fine-tuning (weights not frozen).** Two phases: a few head-only epochs, then the whole
backbone trains with layer-wise LR decay (top block `--lr 2e-5`, each lower block ×0.75).
This "linear-probe-then-fine-tune" recipe keeps the pre-trained features from being
wrecked by a random head. Cosine-similarity head, initialised from BioCLIP text embeddings
or DINOv2 class prototypes. Class-balanced sampling, label smoothing, AMP, early stopping on
val macro-F1. Then temperature scaling on val so the softmax is calibrated, and the MSP
threshold is set so 95 % of known val crops pass (`--tpr`).

**4. Open-set.** Default gate (`--score knn`): mean cosine similarity of a crop to its 5 nearest training crops; below the threshold that keeps 95 % of known validation crops (`--tpr`) → `unknown`. It does not depend on the classifier's confidence, which stays high for look-alike species (cattle vs buffalo). `--score msp` uses `MSP = max softmax(logits / T)` instead. Unknown
embeddings → PCA (or `--reduce umap`) → `sklearn.cluster.HDBSCAN`. Each cluster gets a montage,
medoid, nearest known species, novelty (1 − cosine to that species' prototype) and, if
labels exist, purity. Metrics: AUROC (MSP and energy), FPR@95TPR, open-set accuracy,
unknown recall, ARI/NMI of clusters vs the true held-out species.

**4b. Ecological check (GBIF range).** `python -m ctpipe plausibility --work work --wilds-root <folder with metadata.csv>`
asks, for every named crop, whether the species lives on its camera's continent. iWildCam hides camera locations, so
each camera's continent is inferred from the species in its training photos; GBIF then counts wild records (human or
machine observations with coordinates, 2015 onward; zoo and museum records excluded). Output reads like
"tapirus_bairdii: very many records (1,000+) of wild sightings in North & Central America since 2015"; exact counts
are kept in `gbif_counts.csv`. Because it relies on outside knowledge, it does not depend on the training photos'
time or camera-site distribution. Optional extra checks from the training metadata: `--checks activity site burst timestamp`.

**5. Explainability.** Per crop: Grad-CAM on the last transformer block (patch tokens
reshaped to a grid), calibrated top-5 vs threshold, the 5 most similar training crops,
optional BioCLIP zero-shot placement at order/family/genus (useful for unknowns: "not a known
species, but probably family Viverridae"), and a plain-English rationale. `index.html`
lays them out for judges; `explanations.json` feeds the dashboard.


## Knobs that matter

| Flag | Default | When to change |
|---|---|---|
| `detect --conf` | 0.2 | Raise to 0.3–0.5 if many false boxes on vegetation |
| `embed --backbones` | bioclip dinov2_b | `bioclip2` / `dinov2_l` if you have ≥16 GB VRAM |
| `finetune --unfreeze` | -1 (all) | `4` = only last 4 blocks, if data is tiny or VRAM is short |
| `finetune --tpr` | 0.95 | Lower → more unknowns flagged (higher unknown recall, more false alarms) |
| `openset --min-cluster-size` | 5 | Smaller for rare animals, larger for cleaner clusters |

## Offline / testing

* `CTPIPE_DINOV2_REPO=/path/to/dinov2` loads DINOv2 code from a local clone.
* `CTPIPE_RANDOM_WEIGHTS=1` builds the real architectures with random weights (pipeline tests only).
* Weights are downloaded on first use: MegaDetector from Zenodo, BioCLIP from Hugging Face, DINOv2 from Meta's CDN. Download them before the hackathon wifi gets busy.
