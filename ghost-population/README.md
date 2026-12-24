# Ghost Population (bonus mission)

Two models were built. Both follow the mission rules: they learn only from the 60 CAL sites, analyse the 60 BLIND sites without their hidden truth, and pick field sites within 30 units with at least 2 sites per region.

| Notebook | Role | Author |
|---|---|---|
| `Ghost_Final_DOHMM.ipynb` | **Main model.** Dynamic occupancy hidden Markov model (DO-HMM): sensor models for detection and false alarms, habitat start, arrival and departure between waves, exact scoring of all 16 presence histories (checked against forward-backward), 500 site-level bootstrap refits for 95% ranges, Shapley explanations, MILP field plan checked by dynamic programming. | Bavish Nithin R |
| `ghost_population.ipynb` (+ `ghost_population_cells.py`) | Cross-check model: linked-wave occupancy model with false alarms, habitat and effort, numpy + pandas only. | team |

**Added in team review on 24 Dec 2026:** section 11 at the end of `Ghost_Final_DOHMM.ipynb`, a 5-fold hold-out test on CAL sites (12 hidden sites per fold, 4 per region). The rest of the notebook is unchanged. Re-running the whole notebook on 24 Dec reproduced the team's saved results exactly.

## Main model results (`results/ghost-population-dohmm/`)

- BLIND sites: mean presence change W0 to W3 −8.5 points; 76 likely losses, 40 gains, 18 ghost alerts (sightings fell, species still present), 104 false-persistence alerts (reports but estimated absent).
- Field plan: 20 sites, 30 of 30 units, North 9, South 6, Central 5 (16 of 20 sites shared with the cross-check model).
- Hold-out on hidden CAL sites (`cal_holdout.json`): occupancy AUROC 0.969, Brier 0.068, accuracy 0.907 (raw sightings 0.745); mean change predicted −5.3 points vs true −5.2 (raw sightings +0.5); W0-to-W3 loss AUROC 0.919, F1 0.674 with the 50% joint rule (precision 0.719, recall 0.634 on 101 true losses).
- Priority weights (50% decline, 25% W3 uncertainty, 15% conflicting evidence, 10% effort gap) are the team's choice; two other weightings are tested in the notebook.

## How to run

`Ghost_Final_DOHMM.ipynb`: Python 3 with numpy, pandas, scipy ≥ 1.9, scikit-learn, matplotlib, threadpoolctl. Put the organisers' folder `PS2_THE_GHOST_POPULATION_Datasets_Final` beside the notebook (or set `DATA_DIR`), then Run All. About 70 seconds on a CPU. Works on Kaggle too (it finds `surveys.csv` under `/kaggle/input`).

`ghost_population.ipynb`: numpy + pandas only; add the dataset as input and Run All.

## Local dashboard app (`local-app.zip`)

Unzip `local-app.zip`; it holds the `local-app` folder, kept zipped because it has over 100 files.

A local web app by the team (FastAPI on the laptop, CPU only), secondary to the main dashboard (`dashboard/index.html`). Start with `local-app/START_HERE.txt`; detection details are in `local-app/DETECTION_README.txt`.

- **Ghost Population pages:** re-run the DO-HMM model on the mission CSVs, with BLIND predictions, ghost review, the field planner and CSV exports. Expected: CAL accuracy 2,175/2,400 (90.625%), BLIND W0 to W3 change −8.53 points, 76 likely losses, 18 ghost alerts, 20 sites for 30 units. `03_Verify.bat` checks all 4,800 probabilities against the reference run.
- **Image, audio and fusion pages:** browse a detection log of recorded results (3,547 camera rows, 11,051 audio rows) with Grad-CAM panels, spectrograms and 10 fusion example panels. "Run detection" on the laptop is replay mode: it returns the recorded result for a file the models already processed. New photos or videos are processed on Kaggle's GPU (cell 7 of `local-app/Kaggle/kaggle_iwildcam.ipynb`) and the resulting bundle is imported into the app. Live audio inference is not included; audio rows come from recorded Perch results.
- No model weights are stored in the app, and it is not a live real-time detector.
