# Live camera-trap demo: Kaggle GPU → local dashboard

This guide runs our trained camera pipeline on **new photos or videos** and shows the results in the local dashboard.

**Why the models run on Kaggle:** the pipeline needs about 4 GB of deep-learning software (PyTorch, ultralytics), a 1 GB trained model and a GPU to be fast. Installing that on the dashboard laptop would also put heavy software next to the organisers' Ghost Population setup, which must stay offline and unchanged. So Kaggle does the detection, and the dashboard only imports the result. Nothing is computed on the laptop.

```
new photo/video → Kaggle (GPU): MegaDetector v6 box → fine-tuned DINOv2 species → kNN unknown gate → GBIF range check
               → detection_bundle.zip (log rows + annotated photo, crop, Grad-CAM)
               → dashboard: Image & video → Import a Kaggle detection bundle → Detection history
```

## Files used

| File | Where |
|---|---|
| Notebook with the demo cell (cell 7) and sample outputs | `image/kaggle_iwildcam_with_demo.ipynb` |
| Demo cell on its own | `kaggle-demo/kaggle_demo_cell.py` |
| Pipeline code (the `ctpipe` package) | `image/camera-trap-pipeline/` |
| Trained model checkpoint (about 1 GB, not in this repo) | Kaggle dataset `ctp-checkpoint` |
| Dashboard | `ghost-population/local-app.zip` |

## Part A: run the models on Kaggle (about 15 minutes)

1. **Collect photos.** Take 3 to 10 camera-trap photos (`.jpg`/`.png`) or short videos (`.mp4`). The model knows 17 species (see `results/camera/labels.txt`), e.g. African elephant, plains zebra, jaguar, puma, impala, African buffalo, Baird's tapir and gray fox. Any other animal should come out as **Unknown / Needs review**: that is the unknown-species gate working.
2. **Upload them.** On Kaggle, go to **Datasets → + New Dataset**, add the files, set the title to **`demo-media`** and click **Create**.
3. **Open the notebook.** Go to **Create → New Notebook**, then **File → Import Notebook**, and pick `image/kaggle_iwildcam_with_demo.ipynb`.
4. **Settings (right-hand panel).**
   - **Accelerator:** GPU T4
   - **Internet:** On (needed to download the MegaDetector weights and to query GBIF)
5. **Add three inputs** with **+ Add Input**:
   - the code dataset: a Kaggle dataset containing the `image/camera-trap-pipeline/` folder (ours is `ooty_hacks03`)
   - the checkpoint dataset **`ctp-checkpoint`**
   - your **`demo-media`** dataset
6. **Set the region.** In the last cell (cell 7), set `REGION` to where the camera was deployed: `'ASIA'` for India, or `AFRICA`, `EUROPE`, `NORTH_AMERICA`, `SOUTH_AMERICA`, `OCEANIA`. Set it to `None` to skip the range check.
7. **Run these cells in order:**
   - **0a** copies the code and installs packages
   - **R** resumes from the checkpoint, so no retraining is needed
   - **4** builds the unknown-animal gate (a few minutes)
   - **7** is the demo

   The other cells are skipped automatically or not needed.
8. **Check the output.** Cell 7 prints one line per file and shows the annotated photos. Each box carries two separate scores: the **box score** (MegaDetector: "an animal is here") and the **species score** (the classifier's calibrated probability).
9. **Download the bundle.** Get **`detection_bundle.zip`** from the link under the cell, or from **Output → detection_bundle.zip → Download**.

If cell 7 says `0 demo files`, Kaggle mounted the dataset under another path. The first line of the cell searches `/kaggle/input` for any folder whose name starts with `demo`, so make sure the dataset name starts with `demo`.

## Part B: show it in the dashboard (about 2 minutes)

1. **Set up the dashboard (first time only).** Unzip `ghost-population/local-app.zip`, install **Python 3.12 (64-bit)** with "Add python.exe to PATH" ticked, then double-click `Canopy\01_Setup.bat`.
2. **Start it.** Double-click `Canopy\02_Start.bat` and leave the black window open. The browser opens `http://127.0.0.1:8765/`.
3. **Import the bundle.** Go to **Image & video → Run or import → Import a Kaggle detection bundle** and choose `detection_bundle.zip`. A card appears for each animal with its annotated photo, species, scores and reason.
4. **Look at the history.** Open **Detection history** and filter by species or by **Unknown / Needs review**. Click a row to see the crop, Grad-CAM heatmap and every recorded field.

Importing the same bundle again adds **0 rows**: records are never duplicated. The dashboard writes only to its separate detection log, never to the organiser files.

## What to expect (our test, 24 Dec 2026, REGION = ASIA)

| Photo | Result | Why |
|---|---|---|
| Puma | puma_concolor, species 0.95 | correct, known species |
| Tiger | named ocelot → **Needs review** | tigers are not among the 17 training species, so the classifier picked its closest cat; GBIF has no wild ocelot records in Asia |
| White-tailed deer | named red brocket → **Needs review** | closest-deer guess, caught by the GBIF range check |
| African elephant | **Needs review** | real elephant species, but outside its known range in Asia |

The range check uses GBIF records of wild sightings since 2015 (it falls back to 2000), reported in bands such as "very many records (1,000+)". It checks where a species lives, not whether this photo is right, so a flagged record means **review it**, not **wrong**.

## Limits

- **Detection runs on Kaggle, not the laptop.** The dashboard's "Run detection" button only replays results that were already recorded on Kaggle.
- **No live audio yet.** Live audio needs the trained audio models (`gate.pt`, `species.pt`) saved from a full **Save & Run All** of the audio notebook. `kaggle-demo/kaggle_audio_demo_cell.py` is ready for when they are saved.
- **Capture time is left blank** unless the photo's EXIF data includes a time zone, so no UTC time is guessed.
