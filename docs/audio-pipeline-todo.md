# OOTY HACKS audio pipeline to-do (updated 22 Dec 2026)

Audio only, before combining with the image pipeline. Deadline: 25 Dec.
Main model: v1 (notebook ootyhacks-v1-fix1to7.ipynb). Fix code: audio-fixes-from-to.md.
PS2 sets no numeric targets; the 0.85 AUROC and 10% goals are our own.

## Current list (22 Dec)

Done:
- [x] Threshold fix in v1 (now Q_LOW 0.86, Q_HIGH 0.92, fix 3)
- [x] Port v2's add-ons onto v1, checking numbers after each (add-ons 8 to 16 run; no number moved)
- [x] Self-supervised adapter (fix 14): BYOL run on 12,000 soundscape windows; val unknown AUROC 0.7881 -> 0.7112, so dropped; raw Perch kept
- [x] Overlapping calls: 2-bird mixes in training; second-name floor (fix 5) tested, validation chose none
- [x] Missing and broken records (fix 7): all drop counts 0, 0 broken windows
- [x] Species-by-site summary with unusual-pattern flags (add-on 15)
- [x] Test-set checks (fix 1), decide rule with top-1 fallback (fix 2), better unknown score kNN-5 + Mahalanobis (fix 4), clustering (fix 6)

Still open:
1. Save Version on Kaggle for the fix 7 run. Its final test confirmed the numbers: 4-way 0.8881, ambiguous 9.34%, gate 0.9920, top-1 0.7539, hidden AUROC 0.8473.
2. Overlapping calls: both birds named in only 13% of 592 test mixes (recall 0.43, precision 0.77). A threshold doesn't help; needs a better species head.
3. Species head overfitting: about 0.95 train vs 0.73 val. A regularised head (mixup, time masking, dropout 0.6) lost on val mAP (0.6772 vs 0.6892).
4. Hidden-species AUROC 0.847, just under our 0.85 goal. Note: 210 known training recordings list a hidden species in the background.
5. other_bio class in the noise gate: F1 0.72 on 64 test windows (192 training windows).
6. No time data: the "when" part of PS2 F (distribution) is not covered.
7. Optional: BYOL retry with gentler settings (no window mixing, lr 1e-4, 8 epochs, stay-close-to-Perch penalty). Report only.
8. Save test_decisions.csv and collect dashboard visuals (spectrograms, heat maps, stress-test curve) from /kaggle/working/addons.

After audio (team's side): multimodal fusion, planned as late fusion by species name plus site and time.

---

# Earlier lists (kept as a record)


Audio only, before combining with the image pipeline. Deadline: 25 Dec.

## List 1: first 8-step list
1. Threshold fix in v1: T_HIGH = np.quantile(sk, 0.90), T_LOW = np.quantile(sk, 0.85); re-run from that cell.
2. Copy the same fix into v2 (v2 still has the old threshold lines).
3. Free the Kaggle GPU (only one GPU session allowed).
4. Run v2 in DEBUG first to check all 48 cells run.
5. Run v2 in full.
6. Keep only what helps: compare v2 with v1, drop any add-on that lowers scores.
7. Save audio outputs as a file: one row per window with species, confidence, unknown score, decision (v1 already writes test_decisions.csv).
8. Collect audio visuals for the dashboard: spectrograms, heat-map explanations, stress-test curve.

## List 2: refined list (v2 core fails on accuracy, so v1 stays the main model)
1. Threshold fix in v1 (same lines as above), re-run from that cell.
2. Copy v2's add-on cells onto the end of v1, one at a time:
   - confidence calibration
   - heat-map explanations
   - GBIF ecology check
   - noise stress-test curve
   - priority score
   - recurrence test on v1's clusters
3. After each add-on, check that v1's numbers stay the same.
4. Save audio outputs as a file (test_decisions.csv).
5. Collect audio visuals for the dashboard.
6. ~~Put overlapping-call handling and the self-supervised adapter in the Future plan~~ (replaced by list 3, 21 Dec).

## List 3: added 21 Dec after checking against PS2 (audio requirements still uncovered)
1. Overlapping signals (Requirement B): take overlap handling from the fix 1 notebook, which worked.
2. Self-supervised learning (D, mission objective): port v2's BYOL adapter onto v1; it is kept only if it helps.
3. Missing values and inconsistent labels (A): add handling of missing or broken records.
4. Biodiversity distribution and unusual patterns (F): summary cell from test_decisions.csv of which species show up where and when, flagging unusual sites.

## Task steps (merged, 6 max)
1. Apply the 0.90 and 0.85 threshold fix in v1 and re-run
2. Port v2's add-ons and self-supervised adapter onto v1, checking numbers after each
3. Add overlapping-call handling from the fix 1 notebook
4. Handle missing and broken records in the data cells
5. Add a species-by-site-and-time summary that flags unusual patterns
6. Save test_decisions.csv and collect visuals for the dashboard
