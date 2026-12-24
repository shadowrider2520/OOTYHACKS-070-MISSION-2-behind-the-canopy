# Image pipeline notebook (PS2, camera-trap photos)

`ps2_image_pipeline.ipynb` is the image half of PS2. It does the same job as the audio notebook, so its outputs line up with it:

**photo → MegaDetector crops the animal (no animal = noise) → ConvNeXt-Tiny classifier → kNN distance + thresholds tuned on validation → known / unfamiliar / noise / ambiguous → UMAP + HDBSCAN groups the unknowns → test once → `image_test_decisions.csv`**

It keeps the team rules: a train / val / test split (by camera site when the data has sites), training in batches, train and val loss and accuracy every epoch with an overfitting or underfitting note, and the final test accuracy printed once.

## How to run it on Kaggle (beginner steps)

1. On Kaggle, click **Create → New Notebook**, then **File → Import Notebook** and pick `ps2_image_pipeline.ipynb`.
2. In the right-hand panel, set **Accelerator** to **GPU** and turn **Internet** **On**. The internet is needed once, to download the ConvNeXt weights and MegaDetector.
3. Click **+ Add Input** and add one image dataset:
   - **Camera-trap photos with sites** (best): a Conservision-style set with `train_features.csv` (columns `id`, `filepath`, `site`) and `train_labels.csv` (one 0/1 column per species, including `blank`). The notebook finds these by itself and splits by camera site.
   - **Or a folder-per-species set** from the dataset doc, such as the Animal Image Dataset (90 animals) or the Indian Animal Dataset. Photos are split one by one, because these sets have no site information.
4. Leave `DEBUG = True` in Cell 1 and click **Run All**. It should finish in a few minutes.
5. If it finishes, set `DEBUG = False` and click **Run All** again for the real scores.
6. Your results are in the **Output** panel: `image_test_decisions.csv`, `image_classifier.pt`, `image_curves.png`, `image_confusion.png`, `image_unknown_clusters.csv` and `.png`, `image_decision_config.json` and `image_knn_bank.npy`.

## What to read in the output

- **Epoch lines:** `[image] epoch 03 | train loss … acc … | val loss … acc …` plus *good fit*, *possible overfitting* or *possible underfitting*.
- **Classifier TEST accuracy:** how often it names the right species (or "empty") on photos it never saw.
- **Unknown detection AUROC:** how well it separates hidden species from known ones. 0.5 is a coin flip and 1.0 is perfect.
- **4-way table and accuracy, plus the ambiguous rate:** the same numbers as the audio notebook. Report both, because a high ambiguous rate makes the accuracy look better than it is.

## Things you can change in Cell 1

| Setting | What it does |
|---|---|
| `DATA_DIRS` | Leave empty to auto-find the data, or list folders yourself |
| `BACKBONE` | `convnext_tiny` (28M params, default), `efficientnet_b0` (4M, faster), `resnet18`, `resnet34`, `mobilenet_v3_large` |
| `EPOCHS`, `LR`, `BATCH`, `IMAGE_SIZE` | Training length, speed and memory |
| `FREEZE_BACKBONE` | `True` trains only the last layer, which is fast and good for tiny datasets |
| `N_HELDOUT_CLASSES` | How many species are hidden to test "unknown" detection |
| `MAX_IMG_PER_CLASS`, `MAX_CLASSES` | Make it smaller to run faster |
| `USE_MEGADETECTOR`, `MD_MIN_CONF` | Turn detection off, or change how sure it must be that an animal is there |
| `EMPTY_LABELS` | Class names that mean "no animal" (`blank`, `empty`...) |

If MegaDetector fails to install or download, the notebook says so and carries on with whole photos.

## The 4-way decision rule

1. MegaDetector finds no animal box above `MD_MIN_CONF`, or the classifier says "empty" with at least 0.60 → **noise**
2. Unknown score at or below `T_LOW` and the top species at 0.50 or more → **known** (with the species)
3. Unknown score at or above `T_HIGH` → **unfamiliar**
4. Anything else → **ambiguous**

The unknown score is the kNN cosine distance to training photos minus 0.5 × the top species probability, the same formula as the audio notebook. `T_LOW` and `T_HIGH` are the 80th and 95th percentiles of that score on validation photos of known species.

## For the backend

`predict_image(path, md_conf)` at the end of the notebook gives one photo's decision as a dict. The backend needs `image_classifier.pt`, `image_knn_bank.npy` and `image_decision_config.json`.

## What was tested (20 Dec 2026, CPU, fake data only)

- Every cell ran end to end in the `.ipynb` on fake camera-trap photos in both layouts: a site-split CSV with `blank` frames, and folder-per-species.
- MegaDetector's crop and empty-frame code ran with a stand-in detector. ResNet18 and ConvNeXt-Tiny both trained.
- The clustering cell ran on a forced set of 43 unknowns.
- The scores from those runs mean nothing, because the data was fake and the weights were random.

**Not tested:** real Kaggle data, the real MegaDetector (its weights couldn't download here), the pretrained ConvNeXt weights (also blocked here), a GPU, and the exact column names of the real Conservision files. If the auto-find picks the wrong data, set `DATA_DIRS` by hand.
