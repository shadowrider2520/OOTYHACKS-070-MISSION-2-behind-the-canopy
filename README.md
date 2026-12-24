# Beyond the Canopy: open-set wildlife monitoring from sound and camera traps

OOTY HACKS 2026 · Mission 02 (PS2), *Beyond the Canopy*, plus the bonus mission *The Ghost Population*.

**Team ID:** OOTYHACKS-070

Most wildlife tools force every sound or photo into a species they already know. In a real forest that means new or rare animals get the wrong name, noise gets counted as wildlife, and raw detection counts get read as real population change. This project labels every detection as **known** (with its species), **unfamiliar**, **noise** or **ambiguous**, groups the unfamiliar ones so an expert can look at them first, and corrects for false alarms before it reports a population loss.

![Architecture](docs/architecture.png)

## What is in this repository

| Part | Notebook | What it does |
|---|---|---|
| Audio | `audio/beyond_the_canopy_audio.ipynb` | 5 s windows → frozen Google **Perch 2.0** embeddings → 1D-CNN noise gate (bird / other_bio / noise) and multi-label species head → kNN + Mahalanobis unknown score, thresholds tuned on validation only → 4-way decision → **UMAP + HDBSCAN** clusters of unknown sounds. Add-ons: calibration, heat-map explanations, noise stress test, priority ranking of clusters, species-by-site summary with GBIF range flags, export cell. |
| Camera traps | `image/` (see note below) | Animal crops from iWildCam camera traps → fine-tuned classifier → kNN unknown gate (5 nearest training crops) → known / unfamiliar → clusters of unfamiliar crops, with explanations. |
| Fusion | `fusion/beyond_the_canopy_fusion.ipynb` | Decision-level (late) fusion: one table for both models, calibrated confidences, rules F1 to F9 for agree / disagree / noise / missing modality, plus an ecological plausibility check. |
| Ghost Population (bonus), main model | `ghost-population/Ghost_Final_DOHMM.ipynb` | Dynamic occupancy hidden Markov model (DO-HMM) by Bavish Nithin R: detection and false-alarm models, habitat, arrivals and departures between waves, exact scoring of all 16 presence histories, 500 site-level bootstrap refits for 95% ranges, Shapley explanations, MILP field plan checked by dynamic programming. Section 11 (added 24 Dec) tests it on hidden CAL sites. See `ghost-population/README.md`. |
| Ghost Population, cross-check model | `ghost-population/ghost_population.ipynb` | Linked-wave occupancy model with false alarms, habitat and effort; CPU only, numpy + pandas. Agrees closely with the main model (presence correlation 0.996 at W0, 0.992 at W3; 16 of 20 field sites shared). |
| Dashboard | `dashboard/index.html` (same file in `docs/index.html`) | One self-contained HTML page with all results, including the interactive **Explain a decision** section. Opens offline in any browser; no internet, server or API key. |

> **Camera notebook note:** the camera results in `results/camera/` come from our team's camera-trap notebook built by Ragul Ponraj R and run on Kaggle on 23 Dec 2026. Its notebook goes in `image/` next to the template. `image/ps2_image_pipeline.ipynb` is the camera pipeline template that mirrors the audio decision rule (MegaDetector crop → ConvNeXt-Tiny → kNN unknown score → 4-way rule); its own README explains how to run it.

## Results (held-out test sets)

| Model | Measure | Result |
|---|---|---|
| Audio (9,886 test windows, 23 Dec run) | 4-way accuracy on decided windows | **0.890** |
| | Windows left as ambiguous | 9.75% |
| | Unknown AUROC, BirdCLEF species hidden from training | 0.847 |
| | Unknown AUROC, Rainforest Connection recordings | 0.985 |
| | Noise stress test, clean → 0 dB: species top-1 / unknown AUROC | 0.795 → 0.700 / 0.858 → 0.801 |
| Camera (3,547 test crops: 1,330 of known species, 2,217 of 2 held-out species) | Accuracy on known species | **0.946** |
| | Unknown AUROC (kNN score) | 0.942 |
| | Held-out animals flagged as unfamiliar (recall) | 0.641 |
| | Open-set accuracy, all crops | 0.745 |
| Fusion | Rule tests | 12 / 12 pass |
| | Plausibility check on real camera calls: names flagged as not native to that camera's region | 95, all 95 wrong (29.8% wrong when not flagged) |
| Ghost Population, main DO-HMM (5-fold hold-out, 60 CAL sites) | Occupancy AUROC / accuracy | **0.969** / 0.907 (raw sightings 0.745) |
| | Mean change W0 to W3: predicted vs true | −5.3 vs −5.2 points (raw sightings +0.5) |
| | W0-to-W3 loss AUROC / F1 (101 true losses, 50% joint rule) | 0.919 / **0.674** |
| | BLIND sites | 76 likely losses, 18 ghost alerts, 104 false-persistence alerts, change −8.5 points |
| | Field plan | 20 sites, 30 of 30 units: North 9, South 6, Central 5 |
| Ghost cross-check model (2-fold hold-out) | Occupancy AUROC / loss F1 (147 adjacent-wave losses) | 0.968 / 0.543 |

The audio numbers come from `results/audio/audio_predictions.csv`, the camera numbers from `results/camera/metrics.json`, fusion from `results/fusion/fusion_summary.json`, Ghost main model from `results/ghost-population-dohmm/` (`cal_holdout.json`, `summary.json`), and the Ghost cross-check from `results/ghost-population/cv_results.json`. The two Ghost loss F1 values use different loss definitions (W0 to W3 vs any adjacent pair of waves), so they are not directly comparable.

## Explainable AI: the interactive "Explain a decision" section

Open the dashboard and pick any single result to see why it was decided:

- **Audio window** (all 9,886 test windows): gate result and score against its cut-offs, the unknown score against T_LOW and T_HIGH, named species with calibrated confidence and runner-up, nearest known species, region check, unfamiliar cluster, and the spectrogram where one was exported. Heat-map explanations below.
- **Camera crop** (all 3,547 test crops): similarity to training photos against the known threshold, top class and margin, top 5 species and nearest training photos where exported, and the unfamiliar cluster it joined.
- **Fusion row** (840 demo pairs): a step-by-step trace of which rule (F1 to F9) fired, the region check, and the final decision.
- **Ghost site** (60 BLIND sites, main DO-HMM): why the site scores what it does, whether it is in the 30-unit plan, and for each species estimated presence with its 95% range against raw sightings, alerts, and what moved the change.

Each item has a **plain-English summary** written by fixed templates from the exported numbers (no AI text generator), a **Download list (CSV)** button for the current filter, and a **Printable report** button (use the browser's Save as PDF). Everything runs inside the page, offline.

## Future work

- **Adaption Labs APIs** (suggested by a teammate; Adaption is listed as an event sponsor): use a hosted language model to turn the exported explanations into longer reports. Not integrated: it needs internet and an API key, which breaks the offline requirement, and generated text would need checking against the numbers. The template summaries above cover the same use offline.
- Pair audio and camera recordings from the same sites and times, so fusion can be measured instead of shown by rule.
- Feed the audio model's detector table into the Ghost model once audio data with surveys, sites and waves exists.

## How to run each notebook on Kaggle

General steps: on Kaggle click **Create → New Notebook**, then **File → Import Notebook** and pick the `.ipynb` file. Add the inputs listed below with **+ Add Input**, then **Run All**. Outputs appear in `/kaggle/working`.

**Audio** (`audio/beyond_the_canopy_audio.ipynb`)
1. Settings panel: Internet **On**. GPU recommended; the 23 Dec results were trained on CPU, which also works.
2. Add inputs: competition `birdclef-2024`, competition `rfcx-species-audio-detection`, dataset `mmoreaux/environmental-sound-classification-50`, dataset `mariotsaberlin/animal-sound-archive-berlin`, and model `google/bird-vocalization-classifier` (TensorFlow 2, `perch_v2`, or `perch_v2_cpu` without a GPU). Competition data needs the competition rules accepted on Kaggle first.
3. Run with `DEBUG = True` first, then `DEBUG = False` for the full run. The last cell writes `audio_exports.zip`.

**Camera** (`image/`): follow `image/README.md`. Add an iWildCam / camera-trap dataset as input.

**Fusion** (`fusion/beyond_the_canopy_fusion.ipynb`)
- On Kaggle: upload `results/audio` and `results/camera` as two Kaggle datasets and add them as inputs. The first cell finds the files by itself.
- Or locally: clone this repo, open the notebook from the `fusion/` folder (needs `numpy` and `pandas`). It reads `../results/` directly.

**Ghost Population, main** (`ghost-population/Ghost_Final_DOHMM.ipynb`): needs numpy, pandas, scipy ≥ 1.9, scikit-learn, matplotlib, threadpoolctl. Put the folder `PS2_THE_GHOST_POPULATION_Datasets_Final` beside the notebook (or add it as a Kaggle input) and Run All; about 70 seconds on CPU.

**Ghost Population, cross-check** (`ghost-population/ghost_population.ipynb`): add the organisers' Ghost Population dataset (the folder with `surveys.csv`) as an input and Run All. numpy + pandas only, no GPU or internet.

**Dashboard**: download `dashboard/index.html` and open it in a browser, or use the GitHub Pages link if one is given in the submission.

## Folder map

```
audio/              audio notebook (fixes 1-7 + export cell) and the export cell as a .py file
image/              camera-trap notebook(s) and how to run them
fusion/             fusion notebook and its source cells (.py)
ghost-population/   bonus mission: main DO-HMM notebook, cross-check notebook, README, local-app.zip (local Ghost and detection-replay app, CPU)
dashboard/          offline results dashboard (index.html)
docs/               whole-system architecture (PDF), full team activity log and history (PDF), architecture picture,
                    audio to-do list, history of audio fixes, dashboard copy for GitHub Pages
results/audio/      23 Dec audio exports: predictions, decision config, calibration, clusters, pictures
results/camera/     23 Dec camera results: predictions, metrics, clusters, explanations, labels
results/fusion/     fusion summary, rule tests, demo pairs
results/ghost-population-dohmm/  main model: BLIND presence with 95% ranges, trends, alerts, explanations, field plan, hold-out scores
results/ghost-population/  cross-check model: presence, BLIND losses, site priority, chosen field sites, hold-out scores
```

## Honest limits

- **Fusion has no real paired events.** The public audio data (Western Ghats birds from BirdCLEF, RFCx, ESC-50, Berlin archive) and the camera data (iWildCam, African and Central American animals) share no species, no sites and no times. So fusion is rule-based and shown on a labelled demo that pairs real test items at random, plus one real check on the camera results. No fused accuracy is claimed.
- **Overlapping calls:** in 2-bird test mixes, both birds were named only 13% of the time (22 Dec run).
- **Species head overfits:** about 0.95 train vs 0.73 validation accuracy; a more regularised head and a self-supervised (BYOL) adapter were tried and both lost on validation.
- **No time data in the audio sets**, so the "when" part of the distribution question is not covered.
- **The Ghost model uses only the bonus tables.** The audio export is written in the Ghost detector-table columns, but the audio data has no surveys, sites or waves, so it can't feed the Ghost model yet.

## Datasets and models (credits)

- BirdCLEF 2024 (Kaggle competition): Western Ghats bird recordings. CC BY-NC-SA 4.0.
- Rainforest Connection Species Audio Detection (Kaggle competition, RFCx): tropical bird and frog recordings. Competition rules.
- ESC-50 (Karol J. Piczak), Kaggle copy `mmoreaux/environmental-sound-classification-50`. CC BY-NC-SA 4.0 as listed on Kaggle.
- Animal Sound Archive Berlin, Kaggle copy `mariotsaberlin/animal-sound-archive-berlin`.
- iWildCam 2022 (Kaggle competition): camera-trap images. Competition rules.
- Google Perch 2.0 bird vocalization classifier (`google/bird-vocalization-classifier` on Kaggle Models). Apache 2.0.
- GBIF occurrence data for species range checks.
- The Ghost Population datasets: provided by the OOTY HACKS organisers for the bonus mission.

Raw datasets, embeddings and model weights are not in this repo (see `.gitignore`); the notebooks download or read them on Kaggle.

## Team and contributions

Team ID: OOTYHACKS-070

| Member | Part |
|---|---|
| Mithun Prasath K | Audio pipeline |
| Ragul Ponraj R | Camera-trap image pipeline |
| Bavish Nithin R | Ghost Population notebook and research |
| Gowshik Ram | Dashboard and add-ons |
