# Camera results (iWildCam v2.0, final Kaggle run, 24 Dec 2026)

Files in the parent folder (`metrics.json`, `predictions.csv`, `gate.json`, `clusters.json`) are the open-set results:
3,547 test crops (1,330 of 17 known species, 2,217 of 2 held-out species), accuracy on known species 0.946,
unknown AUROC (kNN) 0.942, unknown recall 0.641, known crops wrongly flagged 4.3%.

| Folder | What it shows |
|---|---|
| `backbone_comparison/` | BioCLIP vs DINOv2 ViT-B/14 on frozen features (linear probe macro-F1 0.771 vs 0.874); DINOv2 was chosen (`winner.json`) |
| `finetune/` | LP-FT fine-tuning: training curves, validation confusion matrix, per-class test report, temperature and class list (`meta.json`) |
| `openset_plots/` | kNN-similarity histogram (known vs unknown), softmax histogram, UMAP map of test crops, sample crops of each unknown cluster |
| `gbif_range_check/` | GBIF range check per crop (`checks.csv`), summary, exact GBIF counts (`gbif_counts.csv`), inferred camera continents |
| `explain_v2/` | 18 explanation panels (Grad-CAM, top-5, family-tree placement, GBIF range sentence) and `explanations.json`. Supersedes `../explanations.json` (earlier run, no range check) |

GBIF range check: 72 crops flagged as outside the named species' known range, all 72 wrong names (precision 100%);
0 correct names flagged; 8.5% of all wrong names caught; 1,871 crops not checked (unknown animals or cameras with no inferred continent).
