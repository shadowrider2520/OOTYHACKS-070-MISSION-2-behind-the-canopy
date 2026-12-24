# ==== EXPORT: audio results for the dashboard (read-only; run after every other cell) ====
# Saves the model's answer for every 4-way test window, the same answers in the Ghost detector-table
# layout, and copies the add-on pictures and tables, then zips it all for one download.
import shutil, zipfile
EXP = WORK / "exports"
if EXP.exists():
    shutil.rmtree(EXP)                                    # a re-run starts clean
EXP.mkdir()

# 1) one row per test window --------------------------------------------------------------
xp_idx = np.asarray(dec.index)
xp_ps = predict(species, xp_idx, "species")               # species probabilities, same head as the decide cell
xp_top = xp_ps.argmax(1)
xp_rec = (AO_REC.loc[xp_idx].values if "AO_REC" in globals() else win.loc[xp_idx, "rec"].astype(int).values)
xp_clip = [os.path.basename(str(meta.path[r])) if r >= 0 else "" for r in xp_rec]   # "" = mix or unmatched meta row
xp_cl = pd.Series(-1, index=xp_idx)                       # -1 = not clustered (not unfamiliar, or HDBSCAN noise)
if (WORK / "unknown_clusters.csv").exists():
    xp_c = pd.read_csv(WORK / "unknown_clusters.csv").set_index("win").cluster
    xp_cl.loc[xp_c.index.intersection(xp_idx)] = xp_c.loc[xp_c.index.intersection(xp_idx)].values
xp_pred = pd.DataFrame({
    "window": xp_idx,
    "clip": xp_clip,
    "source": win.loc[xp_idx, "source"].values,
    "start_s": win.loc[xp_idx, "start_s"].values,
    "decision": dec.decision.values,                      # known / unfamiliar / noise / ambiguous
    "named_species": [";".join(s) for s in dec.species],  # species named when the decision is known
    "top1_species": [KNOWN[j] for j in xp_top],
    "top1_conf": xp_ps[np.arange(len(xp_idx)), xp_top].round(4),
    "confidence": dec.confidence.round(4).values,         # gate prob x species prob for known, gate prob otherwise
    "gate": dec.gate.values,
    "gate_conf": dec.gate_conf.round(4).values,
    "unk_score": dec.unk_score.round(5).values,
    "reason": dec.reason.values,
    "cluster": xp_cl.values,
    "true_class": dec.truth.values,                       # known / unfamiliar / noise
    "true_label": win.loc[xp_idx, "primary"].astype(str).values,
    "site": (AO_DEC.loc[xp_idx, "site"].values if "AO_DEC" in globals() else ""),
})
xp_pred.to_csv(EXP / "audio_predictions.csv", index=False)

# 2) the same answers in the Ghost detector_outputs.csv layout ------------------------------
# Audio has no survey, site visit or wave, so survey_id stays empty; species are BirdCLEF codes, not SP01-SP10.
xp_rows = []
for k, i in enumerate(xp_idx):
    if xp_pred["decision"].iat[k] == "known" and xp_pred["named_species"].iat[k]:
        for s_ in xp_pred["named_species"].iat[k].split(";"):
            xp_rows.append((k, s_, 1, float(xp_ps[k, KNOWN.index(s_)])))
    else:
        xp_rows.append((k, xp_pred["top1_species"].iat[k], 0, float(xp_pred["top1_conf"].iat[k])))
xp_k = np.array([r[0] for r in xp_rows])
xp_ghost = pd.DataFrame({
    "survey_id": "",                                       # no survey in the audio data
    "species_id": [r[1] for r in xp_rows],
    "reported_detection": [r[2] for r in xp_rows],
    "model_score": np.round([r[3] for r in xp_rows], 4),
    "event_count": [r[2] for r in xp_rows],                  # one 5 s window = one event when detected
    "audio_clip": xp_pred["clip"].values[xp_k],
    "audio_start_s": xp_pred["start_s"].values[xp_k],
    "audio_decision": xp_pred["decision"].values[xp_k],
})
xp_ghost.to_csv(EXP / "audio_detector_outputs.csv", index=False)

# 3) pictures and tables already made by the add-ons and the clustering cell ---------------
xp_copied = []
if "AO_DIR" in globals() and AO_DIR.exists():
    for f_ in sorted(AO_DIR.iterdir()):
        if f_.suffix in (".png", ".csv", ".json") and f_.name != "gbif_cache.json":
            shutil.copy2(f_, EXP / f_.name); xp_copied.append(f_.name)
for f_ in ["unknown_clusters.png", "unknown_clusters.csv", "test_decisions.csv", "decision_config.json"]:
    if (WORK / f_).exists():
        shutil.copy2(WORK / f_, EXP / f_); xp_copied.append(f_)
(EXP / "README.txt").write_text(
    "audio_predictions.csv: one row per 4-way test window (decision, species, confidences, cluster, truth).\n"
    "audio_detector_outputs.csv: same answers in the Ghost detector_outputs.csv columns, plus audio_ columns.\n"
    "  survey_id is empty because the audio data has no surveys, sites or waves; species_id are BirdCLEF codes.\n"
    "  It shows the format can plug into the Ghost platform; it is not an input the Ghost model can use as is.\n"
    "Everything else: copied unchanged from /kaggle/working and /kaggle/working/addons.\n")

ZIP = WORK / "audio_exports.zip"
with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as z:
    for f_ in sorted(EXP.iterdir()):
        z.write(f_, f_.name)

print("test windows exported:", len(xp_pred))
print(xp_pred["decision"].value_counts().reindex(["known", "unfamiliar", "noise", "ambiguous"], fill_value=0).to_string())
print("clustered windows:", int((xp_pred["cluster"] >= 0).sum()), "| clusters:", int(xp_pred["cluster"].max() + 1) if len(xp_pred) else 0)
print("detector-layout rows:", len(xp_ghost), "| detections (1):", int(xp_ghost["reported_detection"].sum()))
print("files copied:", len(xp_copied))
print(f"zip: {ZIP} ({ZIP.stat().st_size / 1e6:.1f} MB): download it from the Output panel on the right")
