## Add-ons 8 to 16 (they leave every existing number alone)

**Where they go:** every add-on is a NEW cell added at the very end of the notebook, after your last cell (the one that prints `FINAL TEST ACCURACY` and `Saved to`). So "from" is always *nothing*. Nothing earlier is edited, so no printed number can move.

**How I made sure:** the add-ons only read the trained heads and arrays. They use their own random numbers (`AO_SEED`), their own variable names (checked automatically against every name in your notebook), and write only to a new folder, `/kaggle/working/addons/`. They never touch `test_decisions.csv`, `unknown_clusters.csv` or `decision_config.json`.

**Run order:** A0 first (shared helpers), then 8, 9, 10, 11, 12, 13, 15, 16. 12 needs 11. 13 needs Internet on (it already is).

**One risk:** add-ons 9, 10 and 12 load Perch (TensorFlow) after torch. The 20 Dec crash was TensorFlow loading before torch, so this is the other order, but I can't test it here. If the kernel restarts at one of those cells, run the notebook from the top again; the add-on embeddings are cached in the addons folder after the first time.

### A0. Shared helpers for all add-ons

**From:** nothing. **To:** a new cell at the end of the notebook (after the previous add-on).

```python
# ==== ADD-ON A0: shared helpers for add-ons 8-16 ====
# Read-only: uses the trained heads and arrays, never changes an earlier variable or file.
import matplotlib.pyplot as plt
from concurrent.futures import ThreadPoolExecutor
AO_DIR = WORK / ("addons_debug" if DEBUG else "addons")      # every add-on output goes here
AO_DIR.mkdir(exist_ok=True)
AO_SEED = SEED + 1000                                         # add-ons use their own random numbers

@torch.no_grad()
def ao_logits(model, idx=None, X=None):
    """Raw head outputs (before softmax/sigmoid) for cached windows (idx) or an array X (N, T, 1536)."""
    model.eval()
    src = X if X is not None else SEQ
    rows = np.arange(len(X)) if X is not None else np.asarray(idx)
    out = []
    for i in range(0, len(rows), 512):
        x = torch.from_numpy(np.asarray(src[rows[i:i + 512]], dtype=np.float32)).to(DEV)
        out.append(model(x).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 0), np.float32)

def ao_gate_p(lg, T=1.0):
    return torch.softmax(torch.tensor(lg, dtype=torch.float32) / T, 1).numpy()

def ao_sp_p(lg, T=1.0):
    return torch.sigmoid(torch.tensor(lg, dtype=torch.float32) / T).numpy()

def ao_knn_dist_emb(E):
    """Same kNN unknown distance as knn_dist(), but for any embeddings (also noisy copies)."""
    if len(E) == 0:
        return np.zeros(0)
    d, _ = knn.kneighbors(l2n(np.asarray(E, np.float32)))
    return d.mean(1)

def ao_decide_arrays(pg, ps, sc):
    """A copy of the rule in decide() (cell 23) for windows that are not in EMB/SEQ.
    If you ever change decide(), copy the same change here."""
    out = []
    for i in range(len(ps)):
        g = GATE_CLASSES[int(pg[i].argmax())]
        labels = [KNOWN[j] for j in np.where(ps[i] >= TH)[0]]
        if pg[i, 2] >= NOISE_MIN:
            d = "noise"
        elif pg[i].max() < GATE_MIN_CONF:
            d = "ambiguous"
        elif g == "other_bio":
            d = "unfamiliar"
        elif g == "noise":
            d = "ambiguous"
        elif sc[i] <= T_LOW and labels:
            d = "known"
        elif sc[i] >= T_HIGH:
            d = "unfamiliar"
        else:
            d = "ambiguous"
        out.append(dict(decision=d, species=labels if d == "known" else []))
    return pd.DataFrame(out, columns=["decision", "species"])

def ao_perch():
    """Perch 2.0, loaded once for all add-ons. f(batch) -> (emb, seq); f(batch, full=True) -> (emb, time x freq grid)."""
    if "AO_PERCH" in globals():
        return globals()["AO_PERCH"]
    if os.environ.get("PS2_FAKE_PERCH"):                     # offline smoke-test hook only
        base = load_perch()
        def f(batch, full=False):
            e, s = base(np.asarray(batch, np.float32))
            return (e, np.repeat(s[:, :, None, :], 4, 2)) if full else (e, s)
    else:
        import tensorflow as tf
        import kagglehub
        for g_ in tf.config.list_physical_devices("GPU"):
            try:
                tf.config.experimental.set_memory_growth(g_, True)
            except RuntimeError:
                pass                                         # TensorFlow already started earlier
        try:
            md = kagglehub.model_download("google/bird-vocalization-classifier/tensorFlow2/perch_v2")
        except Exception:
            md = kagglehub.model_download("google/bird-vocalization-classifier/tensorFlow2/perch_v2_cpu")
        model = tf.saved_model.load(md)
        infer = model.signatures["serving_default"]
        def f(batch, full=False):
            out = infer(inputs=tf.constant(np.asarray(batch, np.float32)))
            emb, sp = out["embedding"].numpy(), out["spatial_embedding"].numpy()
            return (emb, sp) if full else (emb, sp.mean(axis=2))
        f.model = model                                      # keep the model alive
    globals()["AO_PERCH"] = f
    return f

def ao_embed_waves(W, name=None):
    """Perch on extra 5 s windows (N, 160000) -> dict(emb, seq). Cached in AO_DIR when a name is given."""
    fn = AO_DIR / f"{name}.npz" if name else None
    if fn is not None and fn.exists():
        z = np.load(fn)
        return dict(emb=z["emb"], seq=z["seq"])
    f = ao_perch(); E, Q = [], []
    for i in range(0, len(W), 64):
        e, s = f(np.asarray(W[i:i + 64], np.float32))
        E.append(e.astype(np.float32)); Q.append(s.astype(np.float16))
    out = dict(emb=np.concatenate(E), seq=np.concatenate(Q))
    if fn is not None:
        np.savez(fn, **out)
    return out

def ao_window_wave(i):
    """Reload the exact 5 s waveform of a cached single window (not a mix, and its meta row must match)."""
    rr = ao_rec(i)
    if rr < 0:
        raise ValueError(f"window {i} has no matching meta row, so its audio can't be reloaded")
    r = meta.loc[rr]
    y = load_audio(r.path, r.t0 if pd.notna(r.t0) else None, r.t1 if pd.notna(r.t1) else None)
    s = int(round(float(win.start_s[i]) * SR)); w = y[s:s + WIN]
    return np.pad(w, (0, WIN - len(w))).astype(np.float32)

def ao_frame_db(W, T):
    """Loudness (dB) of T equal time slices of each window: (N, 160000) -> (N, T)."""
    W = np.asarray(W, np.float32); n = W.shape[1] // T
    fr = W[:, :n * T].reshape(len(W), T, n)
    return 20 * np.log10(np.sqrt((fr ** 2).mean(-1)) + 1e-12)

def ao_locations():
    """lat/lon for every meta row. BirdCLEF: from its metadata (bc). RFCx: Puerto Rico centroid (approximate).
    ESC-50, the Berlin archive and mixes have no location."""
    lat = pd.Series(np.nan, index=meta.index); lon = pd.Series(np.nan, index=meta.index)
    if {"filename", "latitude", "longitude"} <= set(bc.columns):
        b = bc.drop_duplicates("filename").set_index("filename")
        m = meta.source == "birdclef"
        fn = meta.path[m].map(lambda p: os.path.relpath(p, BIRDCLEF_DIR / "train_audio"))
        lat[m] = pd.to_numeric(fn.map(b.latitude), errors="coerce").values
        lon[m] = pd.to_numeric(fn.map(b.longitude), errors="coerce").values
    rf = meta.source == "rfcx"
    lat[rf], lon[rf] = 18.22, -66.59
    bad = (lat.abs() > 90) | (lon.abs() > 180) | ((lat == 0) & (lon == 0))
    lat[bad], lon[bad] = np.nan, np.nan
    return lat, lon

AO_LAT, AO_LON = ao_locations()

# A window's "rec" is the meta row it was cut from. If the embeddings cache (windows.csv) was built from a
# different meta, rec can point past the end of meta or at the wrong recording. So a rec is only trusted
# when that meta row has the same source, group and primary as the window itself.
_m_src, _m_grp, _m_pri = meta.source.values, meta.group.values, meta.primary.astype(str).values
_w_rec = win.rec.astype(int)
_ok = _w_rec.between(0, len(meta) - 1)
_rc = _w_rec.where(_ok, 0).values
AO_REC = pd.Series(np.where(_ok.values & (_m_src[_rc] == win.source.values) & (_m_grp[_rc] == win.group.values)
                            & (_m_pri[_rc] == win.primary.astype(str).values), _w_rec.values, -1), index=win.index)
def ao_rec(i):
    """The window's meta row, or -1 for a mix or a window whose meta row doesn't match."""
    return int(AO_REC[i])

def ao_latlon(i):
    r = ao_rec(i)
    return (AO_LAT[r], AO_LON[r]) if r >= 0 else (np.nan, np.nan)

def ao_site(i):
    """Site name used by the add-ons: a 1-degree grid cell, or a label when there is no location."""
    if win.source[i] == "mix":
        return "mix (no site)"
    r = ao_rec(i)
    if r < 0:
        return "no meta row"
    if meta.source[r] == "rfcx":
        return "Puerto Rico (RFCx, approx.)"
    if np.isfinite(AO_LAT[r]) and np.isfinite(AO_LON[r]):
        return f"{AO_LAT[r]:.0f},{AO_LON[r]:.0f}"
    return "no location"

# one table that every add-on adds columns to; saved as a NEW file (test_decisions.csv is not touched)
AO_DEC = dec.join(win[["source", "primary", "start_s", "rec", "group"]])
AO_DEC["meta_ok"] = [ao_rec(i) >= 0 for i in AO_DEC.index]          # False = mix or no matching meta row
AO_DEC["site"] = [ao_site(i) for i in AO_DEC.index]
bad_rec = win.loc[(AO_REC < 0) & (win.source != "mix")]
print("single windows whose meta row doesn't match (all of win):", len(bad_rec),
      "| in the 4-way test:", int((~AO_DEC.meta_ok & (AO_DEC.source != "mix")).sum()))
if len(bad_rec):
    print(pd.crosstab(bad_rec.source, bad_rec.split))
AO_DEC.to_csv(AO_DIR / "test_decisions_plus.csv")
print("add-on folder:", AO_DIR, "| test windows:", len(AO_DEC),
      "| with a location:", int(sum(np.isfinite(ao_latlon(i)[0]) for i in AO_DEC.index)))
```

**What it does:** Sets up the add-ons folder, functions to get head outputs for any windows, a word-for-word copy of your `decide()` rule for windows that aren't in EMB/SEQ (noisy copies), one Perch loader, and each window's location and site. It only trusts a window's meta row when that row has the same source, group and species as the window, so a stale cache can't send it to the wrong recording.

**Expected output:** First `single windows whose meta row doesn't match (all of win): X | in the 4-way test: Y`, with a source × split table when X is above 0. Then `add-on folder: /kaggle/working/addons | test windows: N | with a location: M`. N is the number of rows in your 4-way table (10,486 in today's run).

**Changed from v2:** New (v2 spread these across its core cells). The location lookup reads lat/lon straight from the BirdCLEF metadata already in memory (`bc`), so it needs no change to your data cells.

### 8. Calibrated confidence

**From:** nothing. **To:** a new cell at the end of the notebook (after the previous add-on).

```python
# ==== ADD-ON 8: confidence calibration (reported only; decisions and thresholds stay raw) ====
# One "temperature" T per head is fitted on VALIDATION logits. Dividing logits by T never changes
# which class wins, and nothing below feeds back into TH, T_LOW/T_HIGH or decide().
def ao_fit_temperature(logits, y, kind):
    lg = torch.tensor(np.asarray(logits), dtype=torch.float32)
    yt = torch.tensor(np.asarray(y))
    logT = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([logT], lr=0.1, max_iter=200)
    def closure():
        opt.zero_grad()
        z = lg / logT.exp()
        loss = (F.cross_entropy(z, yt.long()) if kind == "gate"
                else F.binary_cross_entropy_with_logits(z, yt.float()))
        loss.backward()
        return loss
    opt.step(closure)
    return float(logT.detach().exp().clamp(0.05, 20))

def ao_ece(conf, correct, n_bins=10):
    """Expected calibration error: average gap between confidence and accuracy, over 10 bins."""
    bins = np.linspace(0, 1, n_bins + 1); e, rows = 0.0, []
    for a, b in zip(bins[:-1], bins[1:]):
        m = (conf > a) & (conf <= b)
        if m.any():
            e += m.mean() * abs(conf[m].mean() - correct[m].mean())
            rows.append((conf[m].mean(), correct[m].mean(), int(m.sum())))
    return float(e), rows

# fit on validation only (val singles + val mixes for the species head, as its thresholds were)
sp_fit_idx, sp_fit_y = (va_idx, va_y) if "va_idx" in globals() else (s_idx["val"], s_y["val"])
T_GATE = ao_fit_temperature(ao_logits(gate, g_idx["val"]), g_y["val"], "gate")
T_SP = ao_fit_temperature(ao_logits(species, sp_fit_idx), sp_fit_y, "species")
print(f"fitted on val: T_gate = {T_GATE:.3f} | T_species = {T_SP:.3f}  (above 1 = the raw head was overconfident)")

# measure on test, once
lg_gt, lg_st = ao_logits(gate, g_idx["test"]), ao_logits(species, s_idx["test"])
yt_g, yt_s = g_y["test"], s_y["test"]
cal_rows = {}
fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
for k, (cal_name, raw, cal, correct) in enumerate([
        ("noise gate (top class)", ao_gate_p(lg_gt), ao_gate_p(lg_gt, T_GATE),
         lambda p_: p_.argmax(1) == yt_g),
        ("species head (top-1 species)", ao_sp_p(lg_st), ao_sp_p(lg_st, T_SP),
         lambda p_: yt_s[np.arange(len(p_)), p_.argmax(1)] > 0)]):
    for lab, p_, sty in [("before", raw, "o--"), ("after", cal, "s-")]:
        e, rows_ = ao_ece(p_.max(1), correct(p_).astype(float))
        cal_rows[f"{cal_name} ECE {lab}"] = e
        if rows_:
            ax[k].plot([r[0] for r in rows_], [r[1] for r in rows_], sty, label=f"{lab} (ECE {e:.3f})")
    ax[k].plot([0, 1], [0, 1], color="0.6", lw=1); ax[k].set_title(cal_name)
    ax[k].set_xlabel("predicted confidence"); ax[k].set_ylabel("observed accuracy"); ax[k].legend()
plt.suptitle("Reliability on TEST (temperature fitted on val)"); plt.tight_layout()
plt.savefig(AO_DIR / "reliability.png", dpi=120); plt.show()
for k, v in cal_rows.items():
    print(f"{k:42s}: {v:.4f}")

# calibrated confidence for every 4-way test window (extra columns only)
pg_c = ao_gate_p(ao_logits(gate, AO_DEC.index.values), T_GATE)
ps_c = ao_sp_p(ao_logits(species, AO_DEC.index.values), T_SP)
AO_DEC["gate_conf_cal"] = pg_c.max(1)
AO_DEC["bio_prob_cal"] = pg_c[:, 0] + pg_c[:, 1]                    # P(bird) + P(other_bio)
AO_DEC["species_conf_cal"] = [max([ps_c[k, sp_of[s]] for s in sp_list], default=np.nan)
                              for k, sp_list in enumerate(AO_DEC.species)]
AO_DEC.to_csv(AO_DIR / "test_decisions_plus.csv")
json.dump(dict(T_gate=T_GATE, T_species=T_SP, **cal_rows), open(AO_DIR / "calibration.json", "w"), indent=1)
```

**What it does:** Learns one number per head (a temperature) on validation that turns overconfident probabilities into honest ones, then measures on test how far confidence is from accuracy, before and after. It only adds columns; your decisions and thresholds stay on the raw probabilities.

**Expected output:** `fitted on val: T_gate = … | T_species = …` (T_species above 1 is likely, since the head overfits), then four ECE lines, before and after, for the gate and the species head. After should be lower; if one goes up, keep raw for that head. Saves `addons/reliability.png` and `addons/calibration.json`, and adds `gate_conf_cal`, `bio_prob_cal`, `species_conf_cal` to `addons/test_decisions_plus.csv`.

**Changed from v2:** v2 fitted on its own `species_mix` head and changed `predict()` to return logits. Mine fits on your actual `species` head, on the same val windows its thresholds were tuned on (singles + mixes), and uses its own logits function, so `predict()` is untouched. v2 also replaced `dec`; mine writes a new file.

### 9. Noise stress test

**From:** nothing. **To:** a new cell at the end of the notebook (after the previous add-on).

```python
# ==== ADD-ON 9: noise stress test (ESC-50 test-fold noise mixed into test birds at 20, 10, 5, 0 dB) ====
AO_SNR = [20, 10, 5, 0]
AO_N_STRESS = 60 if DEBUG else 400
rng_st = np.random.default_rng(AO_SEED + 9)
ok_known = np.array([i for i in s_idx["test"] if ao_rec(i) >= 0])     # only windows whose audio can be reloaded
ok_hidden = np.array([i for i in test_unk_bc if ao_rec(i) >= 0], dtype=int)
st_known = np.sort(rng_st.choice(ok_known, min(AO_N_STRESS, len(ok_known)), replace=False))
st_hidden = (np.sort(rng_st.choice(ok_hidden, min(AO_N_STRESS, len(ok_hidden)), replace=False))
             if len(ok_hidden) else np.array([], int))
noise_rows = meta.index[(meta.source == "esc50") & (meta.gate == "noise") & (meta.split == "test")]

# safety check: the copied rule gives the same answers as decide() on real cached windows
chk = st_known[:200]
lg_ = ao_logits(species, chk)
d_copy = ao_decide_arrays(ao_gate_p(ao_logits(gate, chk)), ao_sp_p(lg_),
                          unk_score(ao_knn_dist_emb(EMB[chk]), ao_sp_p(lg_).max(1)))
same = (d_copy.decision.values == decide(chk).decision.values).mean()
print(f"rule copy matches decide() on {same:.1%} of {len(chk)} test windows (should be 100%)")

stress = {}
if len(st_known) and len(noise_rows):
    with ThreadPoolExecutor(8) as ex_:
        base = np.stack(list(ex_.map(ao_window_wave, np.r_[st_known, st_hidden])))
        def noise_wave(r):
            y_ = load_audio(meta.path[r])[:WIN]
            return np.pad(y_, (0, WIN - len(y_))).astype(np.float32)
        noise_w = np.stack(list(ex_.map(noise_wave, noise_rows)))
    pick_n = rng_st.integers(0, len(noise_w), len(base))        # same noise clip for a window at every level
    nk = len(st_known)
    st_pos = pd.Series(np.arange(len(s_idx["test"])), index=s_idx["test"])[st_known].values
    yk = s_y["test"][st_pos]
    rms = lambda a: np.sqrt((a ** 2).mean(-1, keepdims=True)) + 1e-9
    for snr in ["clean"] + AO_SNR:
        if snr == "clean":
            Wm = base
        else:
            nz = noise_w[pick_n]
            Wm = base + nz * rms(base) / (rms(nz) * 10 ** (snr / 20))
            Wm = (Wm / np.maximum(1, np.abs(Wm).max(1, keepdims=True))).astype(np.float32)
        Xs = ao_embed_waves(Wm, f"stress_{snr}_{len(base)}")
        pg_ = ao_gate_p(ao_logits(gate, X=Xs["seq"]))
        ps_ = ao_sp_p(ao_logits(species, X=Xs["seq"]))
        sc_ = unk_score(ao_knn_dist_emb(Xs["emb"]), ps_.max(1))
        d_ = ao_decide_arrays(pg_, ps_, sc_)
        ik, ih = np.arange(nk), np.arange(nk, len(base))
        row = {"species top-1 (known)": float(yk[np.arange(nk), ps_[ik].argmax(1)].mean()),
               "gate says bird (known)": float((pg_[ik].argmax(1) == 0).mean()),
               "known -> known": float((d_.decision.values[ik] == "known").mean()),
               "known -> ambiguous": float((d_.decision.values[ik] == "ambiguous").mean()),
               "known -> noise": float((d_.decision.values[ik] == "noise").mean()),
               "known -> unfamiliar": float((d_.decision.values[ik] == "unfamiliar").mean())}
        if len(ih):
            row["unknown AUROC (hidden vs known)"] = float(roc_auc_score(np.r_[np.zeros(nk), np.ones(len(ih))], sc_))
            row["hidden -> unfamiliar"] = float((d_.decision.values[ih] == "unfamiliar").mean())
        stress[str(snr)] = row
    stress_df = pd.DataFrame(stress).T
    print(f"windows per level: {nk} known + {len(st_hidden)} hidden | noise clips: {len(noise_w)} (ESC-50 fold 5)")
    print(stress_df.round(4).to_string())
    xs = [25] + AO_SNR
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for col_ in ["species top-1 (known)", "gate says bird (known)", "known -> known",
                 "unknown AUROC (hidden vs known)", "hidden -> unfamiliar"]:
        if col_ in stress_df:
            ax.plot(xs, stress_df[col_].values, "o-", label=col_)
    ax.set_xticks(xs); ax.set_xticklabels(["clean"] + [f"{s} dB" for s in AO_SNR]); ax.invert_xaxis()
    ax.set_ylim(0, 1.02); ax.set_xlabel("signal-to-noise ratio (louder noise to the right)"); ax.legend(fontsize=8)
    ax.set_title("Noise stress test: ESC-50 test-fold noise mixed into test windows"); plt.tight_layout()
    plt.savefig(AO_DIR / "noise_stress.png", dpi=120); plt.show()
    stress_df.to_csv(AO_DIR / "noise_stress.csv")
else:
    print("No test windows or no ESC-50 test noise clips, so the stress test was skipped.")
```

**What it does:** Takes up to 400 known test windows and 400 hidden-species test windows, mixes ESC-50 test-fold noise into them at 20, 10, 5 and 0 dB, and runs the whole system again at each level. The same noise clip is used for a window at every level, so only loudness changes.

**Expected output:** First `rule copy matches decide() on 100.0% of 200 test windows`. If it's below 100%, your live `decide()` differs from the copy in A0: tell me and I'll fix the copy. Then a table with rows clean, 20, 10, 5, 0 and columns species top-1, gate says bird, known→known/ambiguous/noise/unfamiliar, unknown AUROC and hidden→unfamiliar. The numbers should fall as noise rises. Saves `addons/noise_stress.png` and `addons/noise_stress.csv`.

**Changed from v2:** v2 ran its own decision rule (with `known+unfamiliar` and the mix bank) and its `species_mix` head, so its curve described a different system from v1. Mine uses an exact copy of your v1 rule, with a built-in check that it matches `decide()`. I also fixed a pandas indexing trap (positions vs labels) and gave it its own random numbers.

### 10. Heat-map explanations

**From:** nothing. **To:** a new cell at the end of the notebook (after the previous add-on).

```python
# ==== ADD-ON 10: explanations (nearest known species + heat maps) ====
# * nearest known species: the K nearest TRAINING windows vote, so every test decision gets
#   "what it sounds most like" (KNN_K neighbours, same kNN bank as the unknown score).
# * heat maps for a few example windows: mel spectrogram, per-second novelty, and a
#   time x Perch-band novelty map (bright = unlike anything in training).
AO_N_PER_DECISION = 2                                   # example figures per decision type
AO_PATCH_WINDOWS = 120 if DEBUG else 600                # training windows used for the patch bank
AO_PATCH_MAX = 40_000
AO_STEP_MAX = 60_000
rng_ex = np.random.default_rng(AO_SEED + 10)

bank_sp = win.loc[s_idx["train"], "primary"].values     # species of every kNN bank window (same order as BANK)
def ao_nearest_known(E):
    d, nb = knn.kneighbors(l2n(np.asarray(E, np.float32)))
    out = []
    for dd, nn_ in zip(d, nb):
        vc = pd.Series(bank_sp[nn_]).value_counts()
        out.append(dict(nearest_species=vc.index[0], nearest_share=vc.iloc[0] / len(nn_),
                        nearest_dist=float(dd[bank_sp[nn_] == vc.index[0]].mean()),
                        runner_up=vc.index[1] if len(vc) > 1 else ""))
    return pd.DataFrame(out)

nk_tab = ao_nearest_known(EMB[AO_DEC.index.values]); nk_tab.index = AO_DEC.index
for c_ in nk_tab:
    AO_DEC[c_] = nk_tab[c_]
AO_DEC.to_csv(AO_DIR / "test_decisions_plus.csv")
print(AO_DEC[["decision", "species", "nearest_species", "nearest_share", "nearest_dist"]].head(8).to_string())

# per-time-step bank: Perch time steps of random TRAINING windows (no test data)
rows_b = rng_ex.choice(s_idx["train"], min(len(s_idx["train"]), AO_STEP_MAX // max(SEQ.shape[1], 1)), replace=False)
STEP_BANK = torch.from_numpy(l2n(np.asarray(SEQ[np.sort(rows_b)], np.float32).reshape(-1, SEQ.shape[-1]))).to(DEV)

@torch.no_grad()
def ao_bank_dist(Q, bank):
    """Cosine kNN distance of each row of Q (n, C) to a bank, averaged over KNN_K neighbours."""
    q = torch.from_numpy(l2n(np.asarray(Q, np.float32))).to(DEV)
    out = []
    for i in range(0, len(q), 4096):
        out.append(1 - (q[i:i + 4096] @ bank.T).topk(min(KNN_K, len(bank)), 1).values.mean(1))
    return torch.cat(out).cpu().numpy()

# patch bank: full Perch time x band grid of random TRAINING windows, loud time steps only
pb_file = AO_DIR / f"patch_bank_{AO_PATCH_WINDOWS}.npy"
if pb_file.exists():
    PBANK = np.load(pb_file)
else:
    ok_train = np.array([i for i in s_idx["train"] if ao_rec(i) >= 0])
    pick_ = rng_ex.choice(ok_train, min(AO_PATCH_WINDOWS, len(ok_train)), replace=False)
    with ThreadPoolExecutor(8) as ex_:
        Wb = np.stack(list(ex_.map(ao_window_wave, pick_)))
    parts = []
    for i in range(0, len(Wb), 32):
        _, grid_ = ao_perch()(Wb[i:i + 32], full=True)            # (b, T, F, 1536)
        fd_ = ao_frame_db(Wb[i:i + 32], grid_.shape[1])
        act = (fd_ >= fd_.max(1, keepdims=True) - 15) & (fd_ > SILENCE_DBFS)
        parts.append(grid_[act].reshape(-1, grid_.shape[-1]).astype(np.float16))
    PBANK = np.concatenate(parts)
    if len(PBANK) > AO_PATCH_MAX:
        PBANK = PBANK[rng_ex.choice(len(PBANK), AO_PATCH_MAX, replace=False)]
    np.save(pb_file, PBANK)
PBANK_T = torch.from_numpy(l2n(PBANK.astype(np.float32))).to(DEV)
print("patch bank:", PBANK.shape, "| time-step bank:", tuple(STEP_BANK.shape))

# pick examples: the first single windows (not mixes) of each decision type
ex_rows = []
for want in ["unfamiliar", "known", "ambiguous", "noise"]:
    cand_ = AO_DEC.index[(AO_DEC.decision == want) & AO_DEC.meta_ok]
    ex_rows += [int(i) for i in cand_[:AO_N_PER_DECISION]]
for k, i in enumerate(ex_rows):
    w = ao_window_wave(i)
    _, ao_grid = ao_perch()(w[None], full=True); ao_grid = ao_grid[0]          # (T, F, 1536)
    T_, F_ = ao_grid.shape[:2]
    patch = ao_bank_dist(ao_grid.reshape(-1, ao_grid.shape[-1]), PBANK_T).reshape(T_, F_)
    step = ao_bank_dist(np.asarray(SEQ[i], np.float32), STEP_BANK)   # novelty of each time step of the cached window
    mel = librosa.power_to_db(librosa.feature.melspectrogram(y=w, sr=SR, n_fft=1024, hop_length=320, n_mels=128), ref=np.max)
    ex_r = AO_DEC.loc[i]
    fig, ax = plt.subplots(3, 1, figsize=(9, 7), gridspec_kw=dict(height_ratios=[3, 1.2, 1.6]))
    ax[0].imshow(mel, origin="lower", aspect="auto", extent=[0, 5, 0, 128], cmap="magma")
    ax[0].set_ylabel("mel band (low to high)")
    ax[0].set_title(f"window {i} | true: {ex_r.primary} ({ex_r.truth}) | decision: {ex_r.decision} {list(ex_r.species)}\n"
                    f"nearest known: {ex_r.nearest_species} ({ex_r.nearest_share:.0%} of {KNN_K} neighbours, dist {ex_r.nearest_dist:.3f})", fontsize=9)
    ax[1].plot((np.arange(len(step)) + 0.5) * 5 / len(step), step, "k.-")
    ax[1].set_xlim(0, 5); ax[1].set_ylabel("step novelty")
    im = ax[2].imshow(patch.T, origin="lower", aspect="auto", extent=[0, 5, -0.5, F_ - 0.5], cmap="viridis")
    ax[2].set_ylabel("Perch band"); ax[2].set_xlabel("seconds")
    plt.colorbar(im, ax=ax[2], fraction=0.04, pad=0.01, label="patch novelty")
    plt.tight_layout(); plt.savefig(AO_DIR / f"explain_{k}_{ex_r.decision}.png", dpi=110); plt.show()
print("explanation figures saved:", len(ex_rows))
```

**What it does:** For every test window it finds the nearest known species (what it sounds most like). For 2 example windows of each decision type it saves a figure: the spectrogram, how unusual each time step is, and a time × Perch-band heat map where bright patches are the parts of the sound that look like nothing in training.

**Expected output:** A table of the first 8 test windows with `nearest_species`, `nearest_share`, `nearest_dist`; then `patch bank: (…, 1536) | time-step bank: (…, 1536)`; then `explanation figures saved: 8` and 8 images `addons/explain_0_unfamiliar.png` … `explain_7_noise.png`.

**Changed from v2:** v2's version needed parts of v2's failed core (its per-step head, `frame_novelty`, `T_STEPS`, `FDB`). Mine computes per-step novelty straight from your cached Perch time steps, loads Perch with its own loader instead of editing `load_perch()`, and both banks use training windows only.

### 11. Priority score

**From:** nothing. **To:** a new cell at the end of the notebook (after the previous add-on).

```python
# ==== ADD-ON 11: transparent priority score for the unfamiliar clusters (from cell 26) ====
# Score out of 100 = 0.35 novelty + 0.25 biological + 0.25 recurrence + 0.15 size. Every term is printed.
# The weights are a hand-set starting point, not learned.
AO_PRIORITY_W = dict(novelty=0.35, biological=0.25, recurrence=0.25, size=0.15)
AO_RECUR_MIN = 2 if DEBUG else 3                  # recordists AND recordings needed to count as "recurring"
AO_SK_SORTED = np.sort(sk)                        # unknown scores of familiar VAL windows (from the threshold cell)

def ao_bio_prob(idx):
    lg = ao_logits(gate, idx)
    p = ao_gate_p(lg, T_GATE) if "T_GATE" in globals() else ao_gate_p(lg)   # calibrated if add-on 8 ran
    return p[:, 0] + p[:, 1]

def ao_window_table(idx, clusters, unk):
    """One row per window: cluster, who recorded it, where, how biological and how novel it is."""
    idx = np.asarray(idx)
    return pd.DataFrame(dict(win=idx, cluster=clusters, recordist=win.loc[idx, "group"].values,
                             recording=win.loc[idx, "rec"].values, site=[ao_site(i) for i in idx],
                             truth=[truth(win.loc[i]) for i in idx], species=win.loc[idx, "primary"].values,
                             bio=ao_bio_prob(idx), unk_score=unk,
                             novelty=np.searchsorted(AO_SK_SORTED, unk, side="right") / max(len(AO_SK_SORTED), 1)))

def ao_cluster_stats(P):
    g = P[P.cluster >= 0].groupby("cluster")
    st = pd.DataFrame(dict(n_windows=g.size(), n_recordists=g.recordist.nunique(), n_recordings=g.recording.nunique(),
                           n_sites=g.site.apply(lambda s: s[~s.isin(["no location", "mix (no site)", "no meta row"])].nunique()),
                           biological=g.bio.mean(), novelty=g.novelty.mean(),
                           majority_truth=g.truth.agg(lambda s: s.value_counts().index[0]),
                           top_species=g.species.agg(lambda s: s.value_counts().index[0])))
    st["recurrence"] = (np.minimum(st.n_recordists, st.n_recordings) / AO_RECUR_MIN).clip(upper=1.0)
    st["size"] = np.log1p(st.n_windows.astype(float)) / np.log1p(st.n_windows.astype(float).max())
    st["priority"] = 100 * sum(AO_PRIORITY_W[k] * st[k] for k in AO_PRIORITY_W)
    st = st.sort_values("priority", ascending=False)
    st.insert(0, "rank", np.arange(1, len(st) + 1))
    st["why"] = [f"novelty {r.novelty:.2f}, bio {r.biological:.2f}, {int(r.n_recordists)} recordists, "
                 f"{int(r.n_recordings)} recordings, {int(r.n_windows)} windows" for r in st.itertuples()]
    return st

if "cl" in globals() and "unf" in globals() and len(unf) == len(cl):
    AO_P = ao_window_table(unf, cl, dec.loc[unf, "unk_score"].values)
    AO_CLUSTERS = ao_cluster_stats(AO_P)
    print(AO_CLUSTERS.round(3).drop(columns="why").to_string())
    AO_CLUSTERS.to_csv(AO_DIR / "priority_clusters.csv")
    # window-level list: the window's own novelty and biology, plus its cluster's recurrence and size
    cmap = AO_CLUSTERS[["recurrence", "size"]]
    AO_P = AO_P.join(cmap, on="cluster").fillna({"recurrence": 0.0, "size": 0.0})
    AO_P["priority"] = 100 * sum(AO_PRIORITY_W[k] * AO_P[{"biological": "bio"}.get(k, k)] for k in AO_PRIORITY_W)
    AO_P.sort_values("priority", ascending=False).to_csv(AO_DIR / "priority_windows.csv", index=False)
    print("\ntop 10 unusual windows:")
    print(AO_P.sort_values("priority", ascending=False).head(10)[["win", "cluster", "species", "truth", "site", "priority"]].round(1).to_string(index=False))
else:
    print("No clusters from cell 26 in this run (fewer than 10 unfamiliar windows), so no priority list.")
```

**What it does:** Ranks the unfamiliar clusters from your cell 26 (and every unfamiliar window) by a score out of 100: how unusual (0.35), how biological (0.25), how often it recurs across recordists and recordings (0.25) and cluster size (0.15). Every term is printed, so a judge can see why something ranks high. The weights are my hand-set starting point.

**Expected output:** A table with one row per cluster: rank, n_windows, n_recordists, n_recordings, n_sites, biological, novelty, majority_truth, top_species, priority. Then `top 10 unusual windows`. Saves `addons/priority_clusters.csv` and `addons/priority_windows.csv`.

**Changed from v2:** v2 scored clusters from its own re-clustering, measured novelty against v2's val scores, and didn't count recordings. Mine scores your existing cell 26 clusters, uses your validation unknown scores (`sk`) for novelty, and counts both recordists and recordings.

### 12. Artefact vs biology (recurrence test)

**From:** nothing. **To:** a new cell at the end of the notebook (after the previous add-on).

```python
# ==== ADD-ON 12: recurrence test, biology vs artefact (tags only; needs add-on 11) ====
# A real new species shows up again and again: different recordists and recordings. A faulty microphone
# or one odd recording shows up in ONE place. Each cluster from cell 26 gets one tag:
#   bio < 0.5                              -> "noise-like"
#   novelty < 0.5 (as familiar as a typical known val window) -> "near a known species (re-check)"
#   >= AO_RECUR_MIN recordists AND recordings -> "recurring: candidate species"
#   otherwise                              -> "one-off: artefact or single individual"
# Control: synthetic "one recorder" artefact windows (tone pulses + clicks) must NOT come out as a candidate.
AO_N_ARTEFACT = 24

def ao_tag(r):
    if r.biological < 0.5:
        return "noise-like"
    if r.novelty < 0.5:
        return "near a known species (re-check)"
    if r.n_recordists >= AO_RECUR_MIN and r.n_recordings >= AO_RECUR_MIN:
        return "recurring: candidate species"
    return "one-off: artefact or single individual"

def ao_cluster(X):
    """Same settings as cell 26: UMAP 10-D (cosine), then HDBSCAN."""
    if len(X) < 10:
        return np.full(len(X), -1)
    Z_ = umap.UMAP(n_components=10, n_neighbors=min(15, len(X) - 1), min_dist=0.0, metric="cosine",
                   random_state=SEED).fit_transform(X)
    return HDBSCAN(min_cluster_size=max(5, len(X) // 50), min_samples=3).fit_predict(Z_)

if "AO_CLUSTERS" in globals() and len(AO_CLUSTERS):
    AO_CLUSTERS["tag"] = [ao_tag(r) for r in AO_CLUSTERS.itertuples()]
    print(AO_CLUSTERS[["rank", "n_windows", "n_recordists", "n_recordings", "biological", "novelty",
                       "tag", "majority_truth", "top_species"]].round(3).to_string())
    print("\ntag vs majority truth:")
    print(pd.crosstab(AO_CLUSTERS.tag, AO_CLUSTERS.majority_truth))
    AO_CLUSTERS.to_csv(AO_DIR / "priority_clusters.csv")         # same file as add-on 11, now with the tag

    # ---- control: synthetic one-recorder artefact ----
    rng_a = np.random.default_rng(AO_SEED + 12)
    tt = np.arange(WIN) / SR; art = []
    for k in range(AO_N_ARTEFACT):
        f0 = 2800 * (1 + rng_a.uniform(-0.03, 0.03)); period = rng_a.uniform(0.22, 0.28)
        y_art = 0.3 * np.sin(2 * np.pi * f0 * tt) * ((tt % period) < 0.05) + 0.003 * rng_a.standard_normal(WIN)
        for c_ in rng_a.integers(0, WIN - 50, 6):
            y_art[c_:c_ + 30] += rng_a.uniform(0.3, 0.6) * np.sign(rng_a.standard_normal())
        art.append(sosfiltfilt(SOS, y_art).astype(np.float32))
    ART = ao_embed_waves(np.stack(art), f"artefact_{AO_N_ARTEFACT}")
    pg_a = ao_gate_p(ao_logits(gate, X=ART["seq"])); ps_a = ao_sp_p(ao_logits(species, X=ART["seq"]))
    sc_a = unk_score(ao_knn_dist_emb(ART["emb"]), ps_a.max(1))
    dec_a = ao_decide_arrays(pg_a, ps_a, sc_a)
    print("\nsynthetic artefact windows, decisions:", dec_a.decision.value_counts().to_dict())
    keep_a = np.where(dec_a.decision.values != "known")[0]
    if len(keep_a):
        # cluster the unfamiliar test windows together with the artefacts (a separate control run;
        # the clusters above are not changed)
        cl_c = ao_cluster(np.r_[EMB[unf], ART["emb"][keep_a]])
        Pc = pd.DataFrame(dict(cluster=cl_c,
                               recordist=list(win.loc[unf, "group"].values) + ["artefact::recorder_A"] * len(keep_a),
                               recording=list(win.loc[unf, "rec"].values) + [-999] * len(keep_a),
                               site=[ao_site(i) for i in unf] + ["no location"] * len(keep_a),
                               truth=[truth(win.loc[i]) for i in unf] + ["synthetic artefact"] * len(keep_a),
                               species=list(win.loc[unf, "primary"].values) + ["ARTEFACT"] * len(keep_a),
                               bio=np.r_[ao_bio_prob(unf), (ao_gate_p(ao_logits(gate, X=ART["seq"][keep_a]), globals().get("T_GATE", 1.0))[:, :2].sum(1))],
                               novelty=np.searchsorted(AO_SK_SORTED, np.r_[dec.loc[unf, "unk_score"].values, sc_a[keep_a]], side="right") / max(len(AO_SK_SORTED), 1)))
        st_c = ao_cluster_stats(Pc)
        st_c["tag"] = [ao_tag(r) for r in st_c.itertuples()]
        art_tags = Pc.cluster.values[-len(keep_a):]
        art_tags = pd.Series([st_c.tag.get(c_, "unclustered") if c_ >= 0 else "unclustered" for c_ in art_tags])
        print("control: tags given to the artefact windows:", art_tags.value_counts().to_dict())
        print("PASS: no artefact window tagged as a candidate species" if not (art_tags == "recurring: candidate species").any()
              else "CHECK: some artefact windows were tagged as a candidate species")
    else:
        print("control: every artefact window was called known, so it never reaches clustering (worth noting).")
else:
    print("Run add-on 11 first (it builds the cluster table).")
```

**What it does:** Tags each cluster from cell 26: `recurring: candidate species` (seen across several recordists and recordings), `one-off: artefact or single individual`, `near a known species (re-check)` or `noise-like`. As a control it makes 24 fake 'faulty microphone' windows, which must not come out as a candidate species.

**Expected output:** The cluster table with a `tag` column, a tag × majority-truth table, the decisions for the 24 artefact windows, then `PASS: no artefact window tagged as a candidate species`. If it prints CHECK instead, the artefacts most likely fell into a big mixed cluster with real windows (the same giant-blob problem as fix 6); send me that output. On my fake-data run it printed CHECK, because my stand-in for clustering is crude, so only your Kaggle run can show the real result. Adds the tag to `addons/priority_clusters.csv`.

**Changed from v2:** v2 pooled ambiguous and `known+unfamiliar` windows together and re-clustered them all, so its tags didn't match v1's clusters. Mine tags your cell 26 clusters directly, and runs the artefact control as a separate clustering so your real clusters stay as they are.

### 13. Ecological plausibility (GBIF)

**From:** nothing. **To:** a new cell at the end of the notebook (after the previous add-on).

```python
# ==== ADD-ON 13: GBIF ecological plausibility check (flags only; decisions are not changed) ====
# For every test window called "known" that has a location, GBIF is asked how many occurrence records each
# named species has within +-AO_GBIF_BOX degrees of the site. Fewer than AO_GBIF_MIN -> flagged implausible.
# Needs Internet on Kaggle. If GBIF can't be reached, nothing is flagged and the cell says so.
import requests
AO_GBIF_BOX = 2.0
AO_GBIF_MIN = 3
AO_GBIF_MAX_QUERIES = 300 if DEBUG else 3000
AO_SCI = (bc.drop_duplicates("primary_label").set_index("primary_label").scientific_name.to_dict()
          if "scientific_name" in bc else {})               # eBird code -> scientific name
gbif_file = AO_DIR / "gbif_cache.json"
gbif_cache = json.load(open(gbif_file)) if gbif_file.exists() else {}
gbif_state = dict(live=0, failed=0, offline=False)

def ao_gbif_count(sp, lat, lon):
    la, lo = int(round(lat)), int(round(lon))
    key = f"{sp}|{la}|{lo}"
    if key in gbif_cache:
        return gbif_cache[key]
    if os.environ.get("PS2_FAKE_GBIF"):                     # offline test hook
        c = 50 if (0 <= la <= 35 and 60 <= lo <= 100) else 0
    elif gbif_state["offline"] or gbif_state["live"] >= AO_GBIF_MAX_QUERIES or sp not in AO_SCI:
        return None                                         # unknown: never flag on missing data
    else:
        gbif_state["live"] += 1
        params = dict(scientificName=AO_SCI[sp], limit=0,
                      decimalLatitude=f"{max(-90, la - AO_GBIF_BOX)},{min(90, la + AO_GBIF_BOX)}",
                      decimalLongitude=f"{max(-180, lo - AO_GBIF_BOX)},{min(180, lo + AO_GBIF_BOX)}")
        try:
            rq = requests.get("https://api.gbif.org/v1/occurrence/search", params=params, timeout=15)
            rq.raise_for_status(); c = int(rq.json()["count"])
        except Exception as ex_:
            gbif_state["failed"] += 1
            if gbif_state["failed"] >= 3:
                gbif_state["offline"] = True
                print("GBIF unreachable (is Internet on?). Check skipped from here on:", ex_)
            return None
    gbif_cache[key] = c
    return c

checked, implausible = [], []
for i, row_ in AO_DEC.iterrows():
    lat, lon = ao_latlon(i)
    if row_.decision != "known" or not (np.isfinite(lat) and np.isfinite(lon)):
        checked.append(False); implausible.append([]); continue
    gb_counts = {s: ao_gbif_count(s, lat, lon) for s in row_.species}
    implausible.append([s for s, c in gb_counts.items() if c is not None and c < AO_GBIF_MIN])
    checked.append(any(c is not None for c in gb_counts.values()))
json.dump(gbif_cache, open(gbif_file, "w"))
AO_DEC["gbif_checked"] = checked
AO_DEC["implausible_species"] = implausible
AO_DEC["eco_plausible"] = [np.nan if not c else (len(b) == 0) for c, b in zip(checked, implausible)]
# what the decision WOULD be if implausible species were removed (shown only, not used)
AO_DEC["decision_if_gbif"] = [("ambiguous" if (d == "known" and set(sp) <= set(b) and len(b)) else d)
                              for d, sp, b in zip(AO_DEC.decision, AO_DEC.species, AO_DEC.implausible_species)]
AO_DEC.to_csv(AO_DIR / "test_decisions_plus.csv")

def ao_four_way(col):
    d_ = AO_DEC[AO_DEC[col] != "ambiguous"]
    return float((d_[col] == d_.truth).mean()), float((AO_DEC[col] == "ambiguous").mean())
rf = (AO_DEC.source == "rfcx").values
gbif_summary = {}
for lab, col in [("as now", "decision"), ("if GBIF flags were applied", "decision_if_gbif")]:
    acc_, amb_ = ao_four_way(col)
    gbif_summary[lab] = {"4-way acc (non-ambiguous)": acc_, "ambiguous rate": amb_,
                    "RFCx called known": float((AO_DEC[col].values[rf] == "known").mean()) if rf.any() else np.nan,
                    "true known kept known": float((AO_DEC[col][AO_DEC.truth == "known"] == "known").mean())}
print(pd.DataFrame(gbif_summary).T.round(4).to_string())
print(f"windows checked: {int(AO_DEC.gbif_checked.sum())} | flagged implausible: {int((AO_DEC.eco_plausible == False).sum())} "
      f"| live GBIF queries: {gbif_state['live']} | failed: {gbif_state['failed']} | offline: {gbif_state['offline']}")
```

**What it does:** For each test window called known that has a location, asks GBIF whether the named species has at least 3 records within 2° of that site, and flags the ones that don't. It only flags; your decisions stay the same. It also shows what the 4-way numbers would be if the flags were applied, so you can decide.

**Expected output:** A two-row table, `as now` vs `if GBIF flags were applied`, with 4-way accuracy, ambiguous rate, RFCx called known and true known kept known. The `as now` row must equal today's 4-way numbers (0.8682, 0.1474). Then a line with windows checked, flagged, live queries and failed. Adds `gbif_checked`, `implausible_species`, `eco_plausible`, `decision_if_gbif` to `addons/test_decisions_plus.csv`.

**Changed from v2:** v2 replaced the decisions (`dec = dec_eco`), which changes your numbers. Mine only flags. v2 also queried GBIF with the eBird code when a scientific name was missing, which returns 0 and falsely flags the species; mine skips those.

### 15. Site and time summary

**From:** nothing. **To:** a new cell at the end of the notebook (after the previous add-on).

```python
# ==== ADD-ON 15: species by site (and time) summary, with unusual patterns flagged ====
# Site = 1-degree grid cell from the recording's lat/lon (RFCx = Puerto Rico, approximate).
# Time: the Kaggle BirdCLEF metadata has no recording date, so time is "n/a" unless meta has a "date" column
# (for example the organisers' data). Three flags:
#   1. out of range: a species named at a site more than AO_RANGE_KM from every TRAINING recording of it
#   2. unusual site: a site whose share of "unfamiliar" windows is more than 2 standard deviations above the others
#   3. spread unknown: an unfamiliar cluster (cell 26) that shows up at 2 or more sites
AO_RANGE_KM = 1000
AO_MIN_SITE_WINDOWS = 20

def ao_km(lat1, lon1, lat2, lon2):
    p = np.pi / 180
    a = (np.sin((lat2 - lat1) * p / 2) ** 2 + np.cos(lat1 * p) * np.cos(lat2 * p) * np.sin((lon2 - lon1) * p / 2) ** 2)
    return 2 * 6371 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))

time_col = "date" if "date" in meta else None
S15 = AO_DEC.copy()
if time_col:
    rr_ = np.array([ao_rec(i) for i in S15.index])
    S15["time"] = np.where(rr_ >= 0, pd.to_datetime(meta[time_col].values[np.maximum(rr_, 0)], errors="coerce").strftime("%Y-%m"), "n/a")
else:
    S15["time"] = "n/a"
S15["label"] = [list(sp_) if d == "known" else [d] for d, sp_ in zip(S15.decision, S15.species)]
long = S15.explode("label")
table = long.groupby(["site", "time", "label"]).size().rename("windows").reset_index()
table.to_csv(AO_DIR / "site_species_summary.csv", index=False)
print("sites:", S15.site.nunique(), "| rows in the site x time x label table:", len(table))
print(table.sort_values("windows", ascending=False).head(10).to_string(index=False))

flags = []
# 1. out of range, using TRAINING recordings only
tr_rows = sorted({ao_rec(i) for i in s_idx["train"]} - {-1})          # meta rows the species head trained on
tr = meta.loc[tr_rows]
tr_pts = {sp_: np.c_[AO_LAT[g.index].values, AO_LON[g.index].values] for sp_, g in tr.groupby("primary")}
for i, row_ in S15[S15.decision == "known"].iterrows():
    lat, lon = ao_latlon(i)
    if not np.isfinite(lat):
        continue
    for sp_ in row_.species:
        pts = tr_pts.get(sp_, np.zeros((0, 2)))
        pts = pts[np.isfinite(pts).all(1)]
        if len(pts):
            dmin = float(ao_km(lat, lon, pts[:, 0], pts[:, 1]).min())
            if dmin > AO_RANGE_KM:
                flags.append(dict(flag="out of range", site=row_.site, label=sp_, window=i,
                                  detail=f"{dmin:.0f} km from the nearest training recording", truth=row_.truth))
# 2. unusual site
sr = S15.groupby("site").agg(n=("decision", "size"), unf=("decision", lambda s: (s == "unfamiliar").mean()))
sr = sr[(sr.n >= AO_MIN_SITE_WINDOWS) & ~sr.index.isin(["no location", "mix (no site)", "no meta row"])]
if len(sr) >= 3:
    for site_, row_ in sr.iterrows():
        rest = sr.drop(site_)
        z = (row_.unf - rest.unf.mean()) / (rest.unf.std() + 1e-9)
        if z > 2:
            flags.append(dict(flag="unusual site", site=site_, label="unfamiliar share", window=np.nan,
                              detail=f"{row_.unf:.0%} unfamiliar vs {rest.unf.mean():.0%} elsewhere (z {z:.1f}, {int(row_.n)} windows)", truth=""))
# 3. unfamiliar clusters seen at several sites
if "cl" in globals() and "unf" in globals() and len(cl) == len(unf):
    cs = pd.DataFrame(dict(cluster=cl, site=[ao_site(i) for i in unf]))
    cs = cs[(cs.cluster >= 0) & ~cs.site.isin(["no location", "mix (no site)", "no meta row"])]
    for c_, g in cs.groupby("cluster"):
        if g.site.nunique() >= 2:
            flags.append(dict(flag="unknown at several sites", site=", ".join(sorted(g.site.unique())[:5]),
                              label=f"cluster {c_}", window=np.nan, detail=f"{len(g)} windows at {g.site.nunique()} sites", truth=""))
flags = pd.DataFrame(flags, columns=["flag", "site", "label", "window", "detail", "truth"])
flags.to_csv(AO_DIR / "site_species_flags.csv", index=False)
print("\nflags:", flags.flag.value_counts().to_dict() if len(flags) else "none")
print(flags.head(15).to_string(index=False))
```

**What it does:** Builds a species × site × time table from the test decisions (site = a 1° grid cell; RFCx = Puerto Rico, approximate). It flags three unusual patterns: a species named more than 1,000 km from every training recording of it, a site with far more unfamiliar windows than the others, and an unfamiliar cluster that shows up at two or more sites.

**Expected output:** `sites: … | rows in the site x time x label table: …`, the 10 biggest rows, then `flags: {…}` and up to 15 flagged rows. Saves `addons/site_species_summary.csv` and `addons/site_species_flags.csv`. Time shows `n/a`, because the Kaggle BirdCLEF metadata has no recording date; it fills in by itself if your data gets a `date` column.

**Changed from v2:** New (v2 had no version). The range check uses training recordings only, so no test labels are used to flag.

### 16. Dashboard outputs

**From:** nothing. **To:** a new cell at the end of the notebook (after the previous add-on).

```python
# ==== ADD-ON 16: dashboard outputs (spectrograms + one manifest of every audio output) ====
AO_SPEC_PER_DECISION = 3
spec_files = []
for want in ["known", "unfamiliar", "ambiguous", "noise"]:
    for i in AO_DEC.index[(AO_DEC.decision == want) & AO_DEC.meta_ok][:AO_SPEC_PER_DECISION]:
        w = ao_window_wave(int(i))
        mel = librosa.power_to_db(librosa.feature.melspectrogram(y=w, sr=SR, n_fft=1024, hop_length=320, n_mels=128), ref=np.max)
        row_ = AO_DEC.loc[i]
        plt.figure(figsize=(7, 3))
        plt.imshow(mel, origin="lower", aspect="auto", extent=[0, 5, 0, 128], cmap="magma")
        plt.title(f"{want}: {list(row_.species) if want == 'known' else row_.primary} | site {row_.site}", fontsize=9)
        plt.xlabel("seconds"); plt.ylabel("mel band"); plt.tight_layout()
        f_ = AO_DIR / f"spectrogram_{want}_{int(i)}.png"
        plt.savefig(f_, dpi=100); plt.close(); spec_files.append(f_.name)
AO_DEC.to_csv(AO_DIR / "test_decisions_plus.csv")

expected = {
    "test_decisions_plus.csv": "one row per test window: decision, species, site, calibrated confidence, nearest species, GBIF flags",
    "reliability.png": "calibration before/after (add-on 8)", "calibration.json": "temperatures and ECE (add-on 8)",
    "noise_stress.png": "accuracy vs noise level (add-on 9)", "noise_stress.csv": "numbers behind the curve (add-on 9)",
    "priority_clusters.csv": "ranked unfamiliar clusters with tags (add-ons 11-12)",
    "priority_windows.csv": "ranked unusual windows (add-on 11)",
    "site_species_summary.csv": "species x site x time counts (add-on 15)", "site_species_flags.csv": "unusual patterns (add-on 15)",
}
manifest = {k: dict(what=v, present=(AO_DIR / k).exists()) for k, v in expected.items()}
for f_ in sorted(AO_DIR.glob("explain_*.png")):
    manifest[f_.name] = dict(what="heat-map explanation (add-on 10)", present=True)
for f_ in spec_files:
    manifest[f_] = dict(what="mel spectrogram of an example window (add-on 16)", present=True)
for f_ in ["test_decisions.csv", "unknown_clusters.csv", "unknown_clusters.png", "decision_config.json"]:
    manifest["../" + f_] = dict(what="original v1 output (unchanged)", present=(WORK / f_).exists())
json.dump(manifest, open(AO_DIR / "dashboard_manifest.json", "w"), indent=1)
print(pd.DataFrame(manifest).T.to_string())
ao_missing = [k for k, v in manifest.items() if not v["present"]]
print("\nall dashboard files present" if not ao_missing else f"\nmissing (that add-on did not run): {ao_missing}")
```

**What it does:** Saves spectrogram images of 3 example windows per decision type and writes one manifest that lists every audio output for the dashboard, and whether each file is there.

**Expected output:** A table of files with `what` and `present`, then `all dashboard files present`. If some are missing, it names the add-on that didn't run. Saves 12 `addons/spectrogram_*.png` and `addons/dashboard_manifest.json`.

**Changed from v2:** New (v2 had no version).

### How the add-ons were tested
- **Ran:** all 9 cells, start to finish, on fake data (170 fake windows, fake Perch), using small stand-ins for torch, scikit-learn, UMAP and librosa, which aren't installed here.
- **Nothing changed:** a before/after snapshot of every existing variable and file showed nothing changed, and `decide()` gave the same decisions afterwards.
- **Name clashes fixed:** the first run caught 12 reused names, such as `grid`, `summary`, `pos` and `missing`, which could have broken a later re-run of an earlier cell. I renamed them all.
- **Not tested:** real Perch, GPU, real numbers and the live GBIF API. Only your Kaggle run shows those.

## Fixes 1 to 7 and 14 (these can move your numbers, on purpose)

Apply and re-run one at a time, in this order, so you can see what each one changes. The "from" lines are from the v1 notebook you uploaded plus the overlap changes from today; if a line in your copy looks slightly different, match it by eye. Fixes 2 and 5 build on each other, and fix 4 uses names from fix 2.

### 1. The 600 extra unknown windows: find where they come from

**Final test cell (the 4-way part), from:**
```python
test_idx = win.index[win.split == "test"].values
```
**to:**
```python
assert win.index.is_unique, "win has repeated row numbers: restart and run from the top (the mix cell may have run twice)"
test_idx = win.index[(win.split == "test") & (win.source != "mix")].values   # single windows only, never mixes
dup_ = win.loc[test_idx].duplicated(["rec", "start_s"]).values
if dup_.any():
    print(f"WARNING: {dup_.sum()} test windows repeated the same recording and start time; dropped from the 4-way test")
    test_idx = test_idx[~dup_]
```

**From:** nothing. **To:** a new cell right after the final test cell.
```python
# ---- Fix 1. Test-set check: where every 4-way test window comes from ----
tw = win.loc[test_idx].copy()
tw["truth"] = dec.loc[test_idx, "truth"].values
tw["kind"] = np.where(tw.source == "birdclef",
                      np.where(tw.heldout, "birdclef (hidden species)", "birdclef (known species)"),
                      tw.source + "/" + tw.gate)
print("4-way test windows by source (rows) and truth (columns):")
print(pd.crosstab(tw.kind, tw.truth, margins=True))
print("\nrecordings and windows per source:")
print(tw.groupby("kind").agg(recordings=("rec", "nunique"), windows=("rec", "size")))

# a) the same audio counted twice?
same_emb = int(pd.DataFrame(np.round(EMB[test_idx, :16], 5)).duplicated().sum())
print("\nrepeated (recording, start) pairs:", int(tw.duplicated(["rec", "start_s"]).sum()),
      "| test windows with exactly the same Perch embedding as another:", same_emb)
print("RFCx rows in meta that repeat the same file and start time:",
      int(meta[meta.source == "rfcx"].duplicated(["path", "t0"]).sum()))
# b) does the cached windows.csv still match meta? (a stale cache would shift labels and splits)
single = win[win.source != "mix"]
ok_ = single.rec.between(0, len(meta) - 1).values
cols_ = ["source", "group", "split"]
mism = int((single.loc[ok_, cols_].astype(str).values
            != meta.loc[single.rec[ok_].values, cols_].astype(str).values).any(1).sum() + (~ok_).sum())
print("cached windows that no longer match meta:", mism)
# c) leak checks, now including the mixes
for a_, b_ in [("train", "val"), ("train", "test"), ("val", "test")]:
    assert not (set(win.group[win.split == a_]) & set(win.group[win.split == b_])), f"group leak between {a_} and {b_}"
for sp_split in ("train", "val", "test"):
    parts_ = {g for gg in win.group[win.split == f"{sp_split}_mix"] for g in gg[len("mix::"):].split("|")}
    other_ = set(win.group[win.split.isin([x for x in ("train", "val", "test") if x != sp_split])])
    assert not (parts_ & other_), f"{sp_split} mixes use recordings from another split"
print("leak checks passed (single windows and mixes)")
print(f"\nunfamiliar truth windows: {int((tw.truth == 'unfamiliar').sum())}  (1,596 on 20 Dec, 2,196 on 21 Dec)")
```

**What it does:** The first change keeps mixes and exact repeats out of the 4-way test, and stops the run if `win` has repeated row numbers. The new cell prints where every 4-way test window comes from, checks for the same audio counted twice and for cached windows that no longer match `meta`, and runs the leak checks again with the mixes included.

**What I found in the code:** nothing in the uploaded code adds 600 windows to the 4-way test, since mixes are `test_mix`, not `test`. Your add-on A0 error is the strongest lead: some cached windows point at a `meta` row that doesn't exist (10459), so the embeddings cache was built from a different `meta`. `extract_all()` reuses `/kaggle/working/emb` whenever `windows.csv` exists, even after the data cells change.

**Expected output:** a table of 4-way test windows by source and truth, with an `All` column. The `unfamiliar` total is 2,196 if nothing changed, and its rows show which source holds the extra windows. Then the repeat counts (should be 0), `cached windows that no longer match meta: N`, and `leak checks passed (single windows and mixes)`. If N is above 0, or a leak check fails, delete `/kaggle/working/emb` and `/kaggle/working/mix` and run from the top, so the cache is rebuilt from the current `meta`.

**Can it move numbers?** Only if mixes or repeats were in the test set, which is the point. The new cell only reads.

### 2. Ambiguous rate (14.7% → 10% or less)

**Threshold cell, from:**
```python
def knn_dist(idx):
    if len(idx) == 0:
        return np.zeros(0)
    d, _ = knn.kneighbors(l2n(EMB[idx]))
    return d.mean(1)
```
**to:**
```python
def knn_dist_emb(E):
    """kNN unknown distance for any Perch embeddings (fix 4 can swap in a better one)."""
    if len(E) == 0:
        return np.zeros(0)
    d, _ = knn.kneighbors(l2n(np.asarray(E, np.float32)))
    return d.mean(1)
def knn_dist(idx):
    idx = np.asarray(idx)
    return knn_dist_emb(EMB[idx]) if len(idx) else np.zeros(0)
```

**Decide cell (replace the whole `decide()` function; keep `truth()` below it), from:**
```python
def decide(idx):
    pg = predict(gate, idx, "gate")
    ps = predict(species, idx, "species")
    sc = unk_score(knn_dist(idx), ps.max(1))
    out = []
    for i in range(len(idx)):
        g = GATE_CLASSES[int(pg[i].argmax())]
        labels = [KNOWN[j] for j in np.where(ps[i] >= TH)[0]]
        if pg[i, 2] >= NOISE_MIN:
            d = "noise"
        elif pg[i].max() < GATE_MIN_CONF:
            d = "ambiguous"
        elif g == "other_bio":
            d = "unfamiliar"
        elif g == "noise":
            d = "ambiguous"
        elif sc[i] <= T_LOW and labels:
            d = "known"
        elif sc[i] >= T_HIGH:
            d = "unfamiliar"
        else:
            d = "ambiguous"
        conf = float(pg[i].max() * (ps[i].max() if d == "known" else 1.0))
        out.append(dict(decision=d, species=labels if d == "known" else [], gate=g,
                        gate_conf=float(pg[i].max()), unk_score=float(sc[i]), confidence=conf))
    return pd.DataFrame(out, index=idx)
```
**to:**
```python
MIX_MIN = None       # fix 5 tunes this; None = per-species thresholds only (the old behaviour)
TOP1_FLOOR = None    # tuned at the end of this cell; None = no top-1 fallback (the old behaviour)

def name_species(ps):
    """Which species are named in each window: (N, S) probabilities -> (N, S) True/False."""
    P = ps >= TH
    if MIX_MIN is not None and ps.shape[1] >= 2:            # fix 5: also name the top 2 if each is >= MIX_MIN
        top2 = np.argsort(-ps, 1)[:, :2]
        r_ = np.arange(len(ps))[:, None]
        P[r_, top2] |= ps[r_, top2] >= MIX_MIN
    return P

def decide_from(pg, ps, sc, index):
    """The 4-way rule on ready-made gate probs, species probs and unknown scores (any windows)."""
    P = name_species(ps)
    out = []
    for i in range(len(ps)):
        g = GATE_CLASSES[int(pg[i].argmax())]
        named = np.where(P[i])[0]
        top1 = int(ps[i].argmax())
        if pg[i, 2] >= NOISE_MIN:
            d, why = "noise", "gate: noise"
        elif pg[i].max() < GATE_MIN_CONF:
            d, why = "ambiguous", "gate unsure"
        elif g == "other_bio":
            d, why = "unfamiliar", "gate: other_bio"
        elif g == "noise":
            d, why = "ambiguous", "gate: weak noise"
        elif sc[i] <= T_LOW and len(named):
            d, why = "known", "low score, species over threshold"
        elif sc[i] <= T_LOW and TOP1_FLOOR is not None and ps[i, top1] >= TOP1_FLOOR:
            d, why, named = "known", "low score, top-1 fallback", np.array([top1])
        elif sc[i] >= T_HIGH:
            d, why = "unfamiliar", "high score"
        elif sc[i] <= T_LOW:
            d, why = "ambiguous", "low score, no species over threshold"
        else:
            d, why = "ambiguous", "score in the middle band"
        conf = float(pg[i].max() * (ps[i].max() if d == "known" else 1.0))
        out.append(dict(decision=d, species=[KNOWN[j] for j in named] if d == "known" else [], gate=g,
                        gate_conf=float(pg[i].max()), unk_score=float(sc[i]), confidence=conf, reason=why))
    return pd.DataFrame(out, index=index)

def decide(idx):
    idx = np.asarray(idx)
    pg = predict(gate, idx, "gate")
    ps = predict(species, idx, "species")
    return decide_from(pg, ps, unk_score(knn_dist(idx), ps.max(1)), idx)

def tune_top1_floor():
    """VAL only. Among windows with a low unknown score but no species over its threshold, find the
    top-1 probability above which "known bird" beats "hidden species" (best balanced accuracy)."""
    pvu = predict(species, val_unk, "species") if len(val_unk) else np.zeros((0, S), np.float32)
    a = pv.max(1)[(sk <= T_LOW) & ~name_species(pv).any(1)]            # known val birds stuck as ambiguous
    b = pvu.max(1)[(su <= T_LOW) & ~name_species(pvu).any(1)] if len(pvu) else np.zeros(0)
    print(f"val windows with a low unknown score but no species named: {len(a)} known, {len(b)} hidden")
    if not len(a):
        return None
    if not len(b):
        return 0.0
    grid_f = np.round(np.arange(0, 1.0, 0.05), 2)
    bal = [((a >= f).mean() + (b < f).mean()) / 2 for f in grid_f]
    f = float(grid_f[int(np.argmax(bal))])
    print(f"top-1 fallback floor = {f:.2f} | val known rescued {(a >= f).mean():.3f} | val hidden let through {(b >= f).mean():.3f}")
    return f

TOP1_FLOOR = tune_top1_floor()
```

**Final test cell, from:**
```python
print(f"4-way accuracy on non-ambiguous windows: {four_way_acc:.4f} | ambiguous rate: {(dec.decision == 'ambiguous').mean():.4f}")
```
**to:**
```python
print(f"4-way accuracy on non-ambiguous windows: {four_way_acc:.4f} | ambiguous rate: {(dec.decision == 'ambiguous').mean():.4f}")
print("\nwhy each window got its decision (rows = truth):")
print(pd.crosstab(dec.truth, dec.reason))
```

**Add-on A0 (so add-ons 9 and 12 follow the new rule), from:**
```python
def ao_decide_arrays(pg, ps, sc):
    """A copy of the rule in decide() (cell 23) for windows that are not in EMB/SEQ.
    If you ever change decide(), copy the same change here."""
```
**to:**
```python
def ao_decide_arrays(pg, ps, sc):
    """Uses decide_from() (fix 2), so it always follows the live rule, including fixes 2 and 5."""
    return decide_from(pg, ps, sc, np.arange(len(ps)))[["decision", "species"]].reset_index(drop=True)
def _ao_decide_arrays_old(pg, ps, sc):
    """The old copy, kept only so the lines below still run; not used."""
```

**What it does:** Every decision now records its reason. When a window's unknown score is low (it sounds familiar) but no species passed its own threshold, it used to be "ambiguous". Now it takes the top-1 species, if that species' probability is above a floor learned on validation. The floor is the value that best separates known val birds from hidden val species in exactly that situation. `knn_dist` is split into two functions so fixes 4 and 9 can score any embeddings. With no floor (`None`), it gives exactly the old decisions; I checked that on fake data.

**Expected output:** in the decide cell, `val windows with a low unknown score but no species named: X known, Y hidden` and `top-1 fallback floor = … | val known rescued … | val hidden let through …`. In the final test cell, a new table `why each window got its decision`. The known row's "low score, no species over threshold" column shows how many of the 1,199 ambiguous known windows were stuck there; those should mostly move to known. Watch the `unfamiliar → known` cell (239 now), since some hidden species may slip through.

**Can it move numbers?** Yes: ambiguous rate, known→known, and maybe unfamiliar→known.

### 3. Known birds called unfamiliar (11% → under 10%)

**Threshold cell (your edited threshold line; match it by eye), from:**
```python
T_LOW, T_HIGH = np.quantile(sk, 0.85), np.quantile(sk, 0.90)
```
**to:**
```python
Q_LOW, Q_HIGH = 0.86, 0.92        # my suggestion; compare with the other rows of the table below
def band_table(sk_, su_, pairs):
    """VAL only: what each pair of cut-offs does to known and hidden-species windows."""
    rows_ = []
    for ql, qh in pairs:
        lo, hi = np.quantile(sk_, ql), np.quantile(sk_, qh)
        rows_.append({"Q_LOW": ql, "Q_HIGH": qh,
                      "known: low (can be known)": (sk_ <= lo).mean(),
                      "known: middle (ambiguous)": ((sk_ > lo) & (sk_ < hi)).mean(),
                      "known: high (unfamiliar)": (sk_ >= hi).mean(),
                      "hidden: high (unfamiliar)": (su_ >= hi).mean() if len(su_) else np.nan,
                      "hidden: low (may pass as known)": (su_ <= lo).mean() if len(su_) else np.nan})
    return pd.DataFrame(rows_).round(3)
print(band_table(sk, su, [(0.80, 0.95), (0.85, 0.90), (Q_LOW, Q_HIGH), (0.88, 0.93), (0.90, 0.95)]).to_string(index=False))
T_LOW, T_HIGH = np.quantile(sk, Q_LOW), np.quantile(sk, Q_HIGH)
```

**What it does:** prints a validation table for five pairs of cut-offs: how many known val windows land low, in the middle or high, and how many hidden-species val windows land high or low. Then it uses `Q_LOW, Q_HIGH = 0.86, 0.92`, my suggestion. By construction about 8% of known val windows land above `T_HIGH`; last run, test came out about 1 point above val, so expect roughly 9% on test. AUROC can't change, since it doesn't depend on the cut-offs.

**Expected output:** the five-row table, then the usual `unknown-score thresholds:` line. In the 4-way table, known→unfamiliar should drop from 874 to roughly 700 to 750 if test behaves like last run. Pick another row of the table if you prefer a different balance.

**Can it move numbers?** Yes: the 4-way table and ambiguous rate (the middle band grows from 5% to 6% of val).

### 4. Hidden-species unknown AUROC (0.838 → 0.85 or more)

**From:** nothing. **To:** a new cell right after the threshold cell, before the decide cell.
```python
# ---- Fix 4. A better unknown score, chosen on VALIDATION only (goes right after the threshold cell) ----
# Candidates: today's kNN-5 distance, kNN-1, kNN-20, Mahalanobis distance to the nearest known species
# (shared covariance), and kNN-5 + Mahalanobis averaged. Each is put on the same scale as today's kNN-5
# distance, so the "- 0.5 * max prob" part of unk_score keeps its weight. The winner must beat today's
# score by more than 0.005 val AUROC, otherwise nothing changes.
from sklearn.covariance import LedoitWolf
knn_dist_emb_old = knn_dist_emb if "knn_dist_emb" in globals() else (
    lambda E: knn.kneighbors(l2n(np.asarray(E, np.float32)))[0].mean(1) if len(E) else np.zeros(0))
knn20 = NearestNeighbors(n_neighbors=min(20, len(BANK)), metric="cosine").fit(BANK)
def _knn_k(E, k):
    d, _ = knn20.kneighbors(l2n(np.asarray(E, np.float32)))
    return d[:, :k].mean(1)

y_tr = s_primary["train"]
has_ = np.array([(y_tr == j).any() for j in range(S)])
MU = np.stack([BANK[y_tr == j].mean(0) for j in range(S) if has_[j]]).astype(np.float32)
PREC = LedoitWolf().fit(BANK - MU[np.searchsorted(np.where(has_)[0], y_tr)]).precision_.astype(np.float32)
MUP = MU @ PREC
MUPM = (MUP * MU).sum(1)
def _maha(E):
    out = []
    for i in range(0, len(E), 2048):
        X_ = l2n(np.asarray(E[i:i + 2048], np.float32))
        d2 = ((X_ @ PREC) * X_).sum(1)[:, None] - 2 * X_ @ MUP.T + MUPM[None, :]
        out.append(np.sqrt(np.clip(d2.min(1), 0, None)))
    return np.concatenate(out) if out else np.zeros(0)

Ek_, Eu_ = EMB[val_known], EMB[val_unk]
ref_ = knn_dist_emb_old(Ek_)
def _rescale(fn):
    d0 = fn(Ek_); m0, s0 = d0.mean(), d0.std() + 1e-9
    return lambda E: (fn(E) - m0) / s0 * ref_.std() + ref_.mean()
cands_ = {"kNN-5 (now)": knn_dist_emb_old, "kNN-1": _rescale(lambda E: _knn_k(E, 1)),
          "kNN-20": _rescale(lambda E: _knn_k(E, 20)), "Mahalanobis": _rescale(_maha)}
cands_["kNN-5 + Mahalanobis"] = _rescale(lambda E: (knn_dist_emb_old(E) + cands_["Mahalanobis"](E)) / 2)
yv_ = np.r_[np.zeros(len(Ek_)), np.ones(len(Eu_))]
auc_ = {n: roc_auc_score(yv_, np.r_[unk_score(f(Ek_), mk_), unk_score(f(Eu_), mu_)]) for n, f in cands_.items()}
print(pd.Series(auc_, name="val unknown AUROC").round(4).to_string())
best_ = max(auc_, key=auc_.get)
if auc_[best_] <= auc_["kNN-5 (now)"] + 0.005:
    best_ = "kNN-5 (now)"
print("unknown score used from here on:", best_)

knn_dist_emb = cands_[best_]
def knn_dist(idx):
    idx = np.asarray(idx)
    return knn_dist_emb(EMB[idx]) if len(idx) else np.zeros(0)
dk, du = knn_dist(val_known), knn_dist(val_unk)
sk, su = unk_score(dk, mk_), unk_score(du, mu_)
T_LOW = np.quantile(sk, globals().get("Q_LOW", 0.85))
T_HIGH = np.quantile(sk, globals().get("Q_HIGH", 0.90))
print(f"unknown-score thresholds: known <= {T_LOW:.4f} < ambiguous < {T_HIGH:.4f} <= unfamiliar")
```

**What it does:** tries four other unknown scores next to today's kNN-5 distance: kNN with 1 or 20 neighbours, the Mahalanobis distance to the nearest known species (a standard method for spotting new classes with pretrained embeddings), and kNN-5 + Mahalanobis averaged. Each is put on the same scale as today's score. It picks the best by **validation** AUROC and keeps today's score unless the new one wins by more than 0.005. Then it recomputes the cut-offs with the same quantiles as fix 3.

**Expected output:** a list of 5 val AUROCs. The `kNN-5 (now)` line must show 0.7881, the same as your threshold cell. Then `unknown score used from here on: …` and new cut-offs. In the final test, `Unknown detection [hidden BirdCLEF species]: AUROC` changes only if a new score was chosen. I can't promise 0.85: only your run shows whether any of these beats today's on your data.

**Can it move numbers?** Yes, if a new score wins: both unknown AUROC lines and the 4-way table.

### 5. Overlapping calls (both birds named in 12% of mixes)

**Decide cell (the last line of fix 2's version), from:**
```python
TOP1_FLOOR = tune_top1_floor()
```
**to:**
```python
# ---- Fix 5. one extra floor for overlapping calls, tuned on VAL singles + VAL mixes ----
def micro_f1(P_, Y_):
    tp_ = (P_ & Y_).sum()
    return 2 * tp_ / max(P_.sum() + Y_.sum(), 1)
n_sv = len(s_idx["val"])                         # va_idx = val singles first, then val mixes
Yv_ = va_y.astype(bool)
res_ = []
for m_ in [None] + list(np.round(np.arange(0.05, 0.96, 0.05), 2)):
    MIX_MIN = m_
    P_ = name_species(pv_all)
    res_.append(dict(MIX_MIN=m_, singles_f1=micro_f1(P_[:n_sv], Yv_[:n_sv]), mixes_f1=micro_f1(P_[n_sv:], Yv_[n_sv:]),
                     mixes_all_named=float(((P_[n_sv:] & Yv_[n_sv:]).sum(1) == Yv_[n_sv:].sum(1)).mean()) if len(Yv_) > n_sv else np.nan))
res_ = pd.DataFrame(res_)
res_["mean_f1"] = (res_.singles_f1 + res_.mixes_f1) / 2
print(res_.round(4).to_string(index=False))
best_row = res_.iloc[int(res_.mean_f1.values.argmax())]
MIX_MIN = None if (pd.isna(best_row.MIX_MIN) or best_row.mean_f1 <= res_.mean_f1[0] + 0.002) else float(best_row.MIX_MIN)
print("MIX_MIN =", MIX_MIN, "(None = no change)")

TOP1_FLOOR = tune_top1_floor()          # (unchanged line from fix 2, now after MIX_MIN)
```

**Test-mix cell (9e), from:**
```python
    P = predict(species, ti, "species") >= TH
```
**to:**
```python
    P = name_species(predict(species, ti, "species"))
```

**What it does:** many mixes get only one name because the second bird stays under its own per-species threshold (median 0.85). This adds one extra floor: the top 2 species are both named when each is at or above `MIX_MIN`. `MIX_MIN` is chosen on validation as the value with the best average F1 over val singles and val mixes, so naming extra birds on single windows is penalised too. If nothing beats today's rule by 0.002, it stays `None` and nothing changes.

**Expected output:** a table of candidate `MIX_MIN` values with `singles_f1`, `mixes_f1`, `mixes_all_named`, then `MIX_MIN = …`. In the test-mix line, `all birds named` and `recall` should go up and `precision` down a little from 0.804. If precision drops much below about 0.75, tell me and we'll tighten it.

**Can it move numbers?** Yes: the test-mix line, and the species named on known windows.

### 6. Clustering (ARI 0.04, one 1,144-window blob)

**Cluster cell (cell 26), from:** the whole cell. **To:**
```python
# ---- Step 8: UMAP + HDBSCAN on windows the system called "unfamiliar" (fix 6) ------------
import umap
from sklearn.cluster import HDBSCAN
HDB_MIN_SIZE = 10          # was max(5, n // 50), about 49 in the full run: too big, it merged everything
HDB_METHOD = "leaf"        # "leaf" splits big mixed clusters into their tighter parts ("eom" was the default)

def score_label(i):
    """Label used only to SCORE the clusters (never to make them)."""
    r_ = win.loc[i]
    if r_.source == "asa":
        return None                            # ASA 'primary' is a file name, not a species: left out of the score
    if r_.source == "birdclef" and not r_.heldout:
        return "KNOWN::" + r_.primary          # a known bird the system wrongly called unfamiliar
    return r_.primary

unf = dec.index[dec.decision == "unfamiliar"].values
print("unfamiliar windows to cluster:", len(unf))
if len(unf) >= 10:
    Z = umap.UMAP(n_components=10, n_neighbors=min(15, len(unf) - 1), min_dist=0.0, metric="cosine",
                  random_state=SEED).fit_transform(EMB[unf])
    cl = HDBSCAN(min_cluster_size=min(HDB_MIN_SIZE, max(2, len(unf) // 2)), min_samples=3,
                 cluster_selection_method=HDB_METHOD).fit_predict(Z)
    lab_ = np.array([score_label(i) for i in unf], dtype=object)
    src_ = win.loc[unf, "source"].values
    true_unknown = (src_ == "rfcx") | ((src_ == "birdclef") & win.loc[unf, "heldout"].values)
    has_lab = np.array([x is not None for x in lab_])
    m = cl >= 0
    print(f"clusters: {cl.max() + 1} | windows left as HDBSCAN noise: {(~m).mean():.2%}")
    for name_, keep_ in [("all scorable windows (ASA left out)", m & has_lab),
                         ("true unknowns only (hidden BirdCLEF + RFCx)", m & true_unknown)]:
        if keep_.sum() > 1:
            print(f"cluster quality, {name_}: ARI {adjusted_rand_score(lab_[keep_], cl[keep_]):.4f} | "
                  f"NMI {normalized_mutual_info_score(lab_[keep_], cl[keep_]):.4f} | windows {int(keep_.sum())}")
    true = win.loc[unf, "primary"].values
    summary = (pd.DataFrame({"cluster": cl, "true": true, "source": src_,
                             "known_bird": [str(x).startswith("KNOWN::") for x in lab_]})
               .query("cluster >= 0").groupby("cluster")
               .agg(size=("true", "size"), top_true=("true", lambda s: s.value_counts().index[0]),
                    purity=("true", lambda s: s.value_counts(normalize=True).iloc[0]),
                    known_birds=("known_bird", "mean"), top_source=("source", lambda s: s.value_counts().index[0])))
    print(summary.sort_values("size", ascending=False).head(20))
    Z2 = umap.UMAP(n_components=2, n_neighbors=min(15, len(unf) - 1), metric="cosine", random_state=SEED).fit_transform(EMB[unf])
    import matplotlib.pyplot as plt
    plt.figure(figsize=(7, 6)); plt.scatter(Z2[:, 0], Z2[:, 1], c=cl, s=6, cmap="tab20")
    plt.title("Unfamiliar windows: UMAP 2-D, coloured by HDBSCAN cluster (-1 = unclustered)")
    plt.savefig(WORK / "unknown_clusters.png", dpi=120, bbox_inches="tight"); plt.show()
    pd.DataFrame({"win": unf, "cluster": cl}).to_csv(WORK / "unknown_clusters.csv", index=False)
```

**What it does:** two causes I found in the code. First, HDBSCAN's minimum cluster size was `len(unf) // 50`, about 49 windows, so it merged loosely related sounds into one blob. It's now 10, with `leaf` selection, which splits big mixed clusters. Second, the score was unfair: Berlin archive windows use the *file name* as their label, so every one counts as its own "species", and the 874 known birds wrongly called unfamiliar are in there too. ARI is now reported twice: on all windows except the Berlin archive, and on the true unknowns only (hidden BirdCLEF + RFCx). The summary also shows each cluster's share of known birds.

**Expected output:** `clusters: …` (more than 12), two `cluster quality` lines, and a cluster table with a `known_birds` column. My guess is that the old blob was mostly known birds and Berlin archive windows; the `known_birds` and `top_source` columns will show it. Same files as before (`unknown_clusters.csv`, `unknown_clusters.png`).

**Can it move numbers?** Only the clustering numbers.

### 7. Missing metadata and inconsistent annotations

**BirdCLEF cell (1a), from:**
```python
bc = pd.read_csv(BIRDCLEF_DIR / "train_metadata.csv")
bc = bc.drop_duplicates("filename")
```
**to:**
```python
bc = pd.read_csv(BIRDCLEF_DIR / "train_metadata.csv")
fixes = {}                                              # fix 7: what was cleaned, printed after meta is built
n_raw = len(bc)
bc = bc.drop_duplicates("filename")
fixes["BirdCLEF: repeated file names dropped"] = n_raw - len(bc)
bad_ = bc.filename.isna() | bc.primary_label.isna() | (bc.primary_label.astype(str).str.strip() == "")
fixes["BirdCLEF: rows with no file or no label dropped"] = int(bad_.sum())
bc = bc[~bad_].copy()
bc["primary_label"] = bc.primary_label.astype(str).str.strip()
fixes["BirdCLEF: rows with no author (kept; grouped together, as before)"] = int(bc.author.isna().sum())
for c_ in ("latitude", "longitude"):
    bc[c_] = pd.to_numeric(bc[c_], errors="coerce") if c_ in bc else np.nan
impossible_ = (bc.latitude.abs() > 90) | (bc.longitude.abs() > 180) | ((bc.latitude == 0) & (bc.longitude == 0))
fixes["BirdCLEF: impossible locations set to missing"] = int(impossible_.sum())
bc.loc[impossible_, ["latitude", "longitude"]] = np.nan
fixes["BirdCLEF: rows with no location (kept)"] = int(bc.latitude.isna().sum())
```

**BirdCLEF cell (1a), from:**
```python
def parse_secondary(s):
    try:
        v = eval(s) if isinstance(s, str) else []
        return [x for x in v if isinstance(x, str)]
    except Exception:
        return []
```
**to:**
```python
import ast
def parse_secondary(s):
    """"['a', 'b']" -> ['a', 'b']. Safe (no eval). Blank, broken or odd values -> []."""
    try:
        v = ast.literal_eval(s) if isinstance(s, str) and s.strip() else []
        v = v if isinstance(v, (list, tuple)) else []
        return [x.strip() for x in v if isinstance(x, str) and x.strip()]
    except Exception:
        return []
```

**BirdCLEF cell (1a), from:**
```python
rows = []
for sp in eligible:
    sub = bc[bc.primary_label == sp].sample(frac=1, random_state=SEED).head(MAX_RECS_PER_SPECIES)
    for r in sub.itertuples():
        sec = [x for x in parse_secondary(r.secondary_labels) if x in KNOWN]
        labels = sorted(set([sp] + sec)) if sp in KNOWN else []
        rows.append(dict(source="birdclef", path=str(BIRDCLEF_DIR / "train_audio" / r.filename),
                         group=f"bc_author::{r.author}", gate="bird", primary=sp,
                         species=labels, heldout=sp in HELDOUT, t0=None, t1=None))
print("BirdCLEF recordings:", len(rows))
```
**to:**
```python
rows, n_sec_self, n_sec_hidden = [], 0, 0
for sp in eligible:
    sub = bc[bc.primary_label == sp].sample(frac=1, random_state=SEED).head(MAX_RECS_PER_SPECIES)
    for r in sub.itertuples():
        sec_all = parse_secondary(r.secondary_labels)
        n_sec_self += sp in sec_all                                  # secondary label repeats the primary
        n_sec_hidden += (sp in KNOWN) and any(x in HELDOUT for x in sec_all)
        sec = [x for x in sec_all if x in KNOWN]
        labels = sorted(set([sp] + sec)) if sp in KNOWN else []
        rows.append(dict(source="birdclef", path=str(BIRDCLEF_DIR / "train_audio" / r.filename),
                         group=f"bc_author::{r.author}", gate="bird", primary=sp,
                         species=labels, heldout=sp in HELDOUT, t0=None, t1=None,
                         lat=r.latitude, lon=r.longitude))
fixes["BirdCLEF: secondary label equal to the primary (ignored)"] = n_sec_self
fixes["BirdCLEF: known-species recordings that also list a hidden species (kept, counted)"] = n_sec_hidden
print("BirdCLEF recordings:", len(rows))
```

**ESC-50 cell (1b), from:**
```python
esc = pd.read_csv(ESC_CSV)
```
**to:**
```python
esc = pd.read_csv(ESC_CSV)
bad_ = esc.filename.isna() | esc.category.isna() | ~pd.to_numeric(esc.fold, errors="coerce").isin([1, 2, 3, 4, 5])
fixes["ESC-50: rows with no file, no class or a bad fold dropped"] = int(bad_.sum())
esc = esc[~bad_].copy()
```

**Berlin archive cell (1c), from:**
```python
    asa_files = [p for p in ASA_DIR.rglob("*") if p.suffix.lower() in AUDIO_EXT]
```
**to:**
```python
    asa_all = [p for p in ASA_DIR.rglob("*") if p.suffix.lower() in AUDIO_EXT]
    asa_files = [p for p in asa_all if p.stat().st_size > 1024]      # skip empty or broken files
    fixes["ASA: empty or tiny audio files skipped"] = len(asa_all) - len(asa_files)
```

**RFCx cell (1d), from:**
```python
    tp = pd.read_csv(RFCX_CSV).drop_duplicates(["recording_id", "species_id", "t_min"])
```
**to:**
```python
    tp = pd.read_csv(RFCX_CSV)
    for c_ in ("t_min", "t_max"):
        tp[c_] = pd.to_numeric(tp[c_], errors="coerce")
    swap_ = tp.t_min > tp.t_max
    fixes["RFCx: start and end times swapped back"] = int(swap_.sum())
    tp.loc[swap_, ["t_min", "t_max"]] = tp.loc[swap_, ["t_max", "t_min"]].values
    bad_ = tp.recording_id.isna() | tp.species_id.isna() | tp.t_min.isna() | tp.t_max.isna() | (tp.t_max - tp.t_min <= 0)
    fixes["RFCx: rows with a missing field or zero length dropped"] = int(bad_.sum())
    tp = tp[~bad_].drop_duplicates(["recording_id", "species_id", "t_min"])
```

**RFCx cell (1d), at the end, from:**
```python
meta = pd.DataFrame(rows)
meta = meta[meta.path.map(os.path.exists)].reset_index(drop=True)
print(meta.groupby(["source", "gate"]).size())
```
**to:**
```python
meta = pd.DataFrame(rows)
exists_ = meta.path.map(os.path.exists)
fixes["all sources: rows whose audio file is missing dropped"] = int((~exists_).sum())
meta = meta[exists_].reset_index(drop=True)
for c_ in ("lat", "lon"):
    if c_ not in meta:
        meta[c_] = np.nan
print(meta.groupby(["source", "gate"]).size())
print("\nFix 7, data cleaning:")
for k_, v_ in fixes.items():
    print(f"  {k_}: {v_}")
```

**Embeddings cell (`extract_all`), from:**
```python
def extract_all(meta):
    if (EMB_DIR / "windows.csv").exists():
        print("Loading cached embeddings from", EMB_DIR)
        return (pd.read_csv(EMB_DIR / "windows.csv"), np.load(EMB_DIR / "emb.npy"),
                np.load(EMB_DIR / "seq.npy", mmap_mode="r"))
```
**to:**
```python
def extract_all(meta):
    if (EMB_DIR / "windows.csv").exists():
        print("Loading cached embeddings from", EMB_DIR)
        w_ = pd.read_csv(EMB_DIR / "windows.csv")
        # fix 7: the cache must still describe the same meta rows, or every label and split would shift
        cols_ = ["source", "group", "split"]
        ok_ = w_.rec.between(0, len(meta) - 1).values
        bad_ = (~ok_).sum() + (w_.loc[ok_, cols_].astype(str).values
                               != meta.loc[w_.rec[ok_].values, cols_].astype(str).values).any(1).sum()
        if bad_:
            raise RuntimeError(f"{bad_} cached windows no longer match meta (the data cells changed). "
                               f"Delete {EMB_DIR} (and the mix folder) and run again to rebuild the cache.")
        return w_, np.load(EMB_DIR / "emb.npy"), np.load(EMB_DIR / "seq.npy", mmap_mode="r")
```

**From:** nothing. **To:** a new cell right after the mix cell (4b).
```python
# ---- Fix 7. windows whose Perch output is broken (NaN or infinite) are dropped ----
bad_w = ~np.isfinite(EMB).all(1)
for i in range(0, len(SEQ), 4096):
    bad_w[i:i + 4096] |= ~np.isfinite(np.asarray(SEQ[i:i + 4096], np.float32)).all(axis=(1, 2))
print("windows with broken (NaN/inf) Perch output:", int(bad_w.sum()))
if bad_w.any():
    win = win.drop(index=win.index[bad_w[win.index.values]])
```

**What it does:** cleans each source and counts what it fixed. BirdCLEF: repeated files, rows with no file or label, impossible locations (set to missing) and secondary labels that repeat the primary. It also counts known recordings that list a hidden species, and reads secondary labels safely (no `eval`). ESC-50: rows with no file, class or valid fold. Berlin archive: empty files. RFCx: swapped start/end times, missing fields and zero-length calls. All sources: missing audio files. It also adds `lat`/`lon` to `meta`, stops the run when the embeddings cache no longer matches `meta`, and drops windows whose Perch output is NaN or infinite.

**Expected output:** a `Fix 7, data cleaning:` list with a count per line, and `windows with broken (NaN/inf) Perch output: 0`. I expect most counts to be 0, but I haven't seen Kaggle's copies, so the printout is the real answer. **Important:** if any "dropped", "skipped" or "swapped" count is above 0 (except the missing-audio line, which v1 already dropped), `meta` changed and the cache no longer fits. With the stale cache that your A0 error points to, expect the guard to stop the run even if every count is 0. The new guard will then stop with `cached windows no longer match meta… Delete /kaggle/working/emb (and the mix folder)`. That costs one full Perch rebuild, but it's the right result.

**Can it move numbers?** Only if something was dropped or fixed, and then the guard makes you rebuild.

### 14. Self-supervised learning (BYOL adapter)

**From:** nothing. **To:** a new cell at the very end, after add-on 16 (it uses A0's helpers).
```python
# ---- Fix 14. Self-supervised learning: BYOL adapter on frozen Perch (needs add-on A0) ----
# Learns from UNLABELLED BirdCLEF 2024 soundscapes (no labels used). A small residual adapter on each Perch
# time step starts as "do nothing" (raw Perch) and is trained so two noisy views of the same window match.
# It is KEPT only if it beats raw Perch on VALIDATION (unknown AUROC +0.005 or clustering NMI +0.02).
# Report only: nothing earlier in the notebook uses it, so none of your current numbers can change.
import copy
BYOL_N_FILES = 40 if DEBUG else 1000         # unlabelled soundscape files
BYOL_WIN_PER_FILE = 6 if DEBUG else 12       # loudest 5 s windows kept per file
BYOL_EPOCHS = 3 if DEBUG else 25
BYOL_BATCH, BYOL_LR, BYOL_TAU = 128, 3e-4, 0.99
rng_by = np.random.default_rng(AO_SEED + 14)

sc_files = sorted((BIRDCLEF_DIR / "unlabeled_soundscapes").glob("*.ogg"))
sc_files = [sc_files[i] for i in rng_by.permutation(len(sc_files))[:BYOL_N_FILES]]
print("soundscape files used:", len(sc_files))
SCW = None
if len(sc_files) >= 5:
    name_ = f"byol_sc{BYOL_N_FILES}x{BYOL_WIN_PER_FILE}"
    if (AO_DIR / f"{name_}.npz").exists():
        SCW = ao_embed_waves(None, name_); sc_file_of = np.load(AO_DIR / f"{name_}_file.npy")
    else:
        def sc_work(p):
            try:
                return windows_of(load_audio(str(p)), BYOL_WIN_PER_FILE)[0]
            except Exception as ex_:
                print("skip", p, ex_); return np.zeros((0, WIN), np.float32)
        parts_e, parts_q, file_of = [], [], []
        with ThreadPoolExecutor(8) as ex_:                         # 50 files at a time, so RAM stays small
            for c0 in tqdm(range(0, len(sc_files), 50), desc="soundscapes -> Perch"):
                Ws = list(ex_.map(sc_work, sc_files[c0:c0 + 50]))
                for fi, W in enumerate(Ws):
                    if len(W):
                        e_ = ao_embed_waves(W)
                        parts_e.append(e_["emb"]); parts_q.append(e_["seq"]); file_of += [c0 + fi] * len(W)
        SCW = dict(emb=np.concatenate(parts_e), seq=np.concatenate(parts_q))
        np.savez(AO_DIR / f"{name_}.npz", **SCW)
        sc_file_of = np.array(file_of, int)
        np.save(AO_DIR / f"{name_}_file.npy", sc_file_of)
    files_ = np.unique(sc_file_of); rng_by.shuffle(files_)
    va_files = files_[: max(1, len(files_) // 5)]                     # 80 / 20 split BY FILE
    sc_va = np.where(np.isin(sc_file_of, va_files))[0]; sc_tr = np.where(~np.isin(sc_file_of, va_files))[0]
    print(f"soundscape windows: {len(sc_file_of)} | adapter-train {len(sc_tr)} | adapter-val {len(sc_va)}")
else:
    print("No unlabelled soundscapes found (is birdclef-2024 attached?), so the adapter is skipped.")

class Adapter(nn.Module):
    def __init__(self, c=1536, h=512):
        super().__init__()
        self.ln = nn.LayerNorm(c)
        self.mlp = nn.Sequential(nn.Linear(c, h), nn.GELU(), nn.Linear(h, c))
        nn.init.zeros_(self.mlp[2].weight); nn.init.zeros_(self.mlp[2].bias)   # starts as raw Perch
    def forward(self, x):
        return x + self.mlp(self.ln(x))
    def pooled(self, x):
        return self(x).mean(1)

def byol_mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Linear(h, o))

class BYOL(nn.Module):
    def __init__(self):
        super().__init__()
        self.adapter, self.proj, self.pred = Adapter(), byol_mlp(1536, 1024, 256), byol_mlp(256, 1024, 256)
        self.t_adapter, self.t_proj = copy.deepcopy(self.adapter), copy.deepcopy(self.proj)
        for p in list(self.t_adapter.parameters()) + list(self.t_proj.parameters()):
            p.requires_grad = False
    def loss(self, v1, v2):
        def one(a, b):
            p = F.normalize(self.pred(self.proj(self.adapter.pooled(a))), dim=1)
            with torch.no_grad():
                z = F.normalize(self.t_proj(self.t_adapter.pooled(b)), dim=1)
            return (2 - 2 * (p * z).sum(1)).mean()
        return one(v1, v2) + one(v2, v1)
    @torch.no_grad()
    def ema(self, tau):
        for o, t in [(self.adapter, self.t_adapter), (self.proj, self.t_proj)]:
            for po, pt in zip(o.parameters(), t.parameters()):
                pt.mul_(tau).add_((1 - tau) * po)

def augment(x):
    """Two random 'views' of the same windows: shift, time mask, feature dropout, noise, a little mixing."""
    B, T, C = x.shape
    x = torch.roll(x, int(rng_by.integers(-(T // 4), T // 4 + 1)), dims=1)
    L = int(rng_by.integers(0, T // 4 + 1)); s0 = int(rng_by.integers(0, T - L + 1))
    if L:
        x = x.clone(); x[:, s0:s0 + L] = 0
    x = F.dropout(x, 0.1) + 0.05 * x.std() * torch.randn_like(x)
    a = torch.rand(B, 1, 1, device=x.device) * 0.3
    return (1 - a) * x + a * x[torch.randperm(B, device=x.device)]

@torch.no_grad()
def rep(idx, adapter):
    """Clip vectors (time-pooled Perch sequence), through the adapter or raw when adapter is None."""
    idx = np.asarray(idx); out = []
    for i in range(0, len(idx), 512):
        x = torch.from_numpy(np.asarray(SEQ[idx[i:i + 512]], np.float32)).to(DEV)
        out.append((x.mean(1) if adapter is None else adapter.eval().pooled(x)).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 1536), np.float32)

def byol_cluster(X):
    if len(X) < 10:
        return np.full(len(X), -1)
    Z_ = umap.UMAP(n_components=10, n_neighbors=min(15, len(X) - 1), min_dist=0.0, metric="cosine",
                   random_state=SEED).fit_transform(X)
    return HDBSCAN(min_cluster_size=max(5, len(X) // 50), min_samples=3).fit_predict(Z_)

def nmi_of(true, cl_):
    m_ = cl_ >= 0
    return float(normalized_mutual_info_score(true[m_], cl_[m_])) if m_.sum() > 1 else float("nan")

def knn_eval(adapter):
    """VAL only: kNN species accuracy and unknown AUROC (val hidden vs val known) on clip vectors."""
    B_ = NearestNeighbors(n_neighbors=KNN_K, metric="cosine").fit(l2n(rep(s_idx["train"], adapter)))
    dk_, nk_ = B_.kneighbors(l2n(rep(val_known, adapter)))
    du_ = B_.kneighbors(l2n(rep(val_unk, adapter)))[0] if len(val_unk) else np.zeros((0, KNN_K))
    acc_ = float((s_primary["train"][nk_[:, 0]] == s_primary["val"]).mean())
    auc = (roc_auc_score(np.r_[np.zeros(len(dk_)), np.ones(len(du_))], np.r_[dk_.mean(1), du_.mean(1)])
           if len(du_) else float("nan"))
    return acc_, float(auc)

ADAPTER = None
if SCW is not None:
    torch.manual_seed(SEED)
    byol = BYOL().to(DEV)
    opt_b = torch.optim.AdamW([p for p in byol.parameters() if p.requires_grad], lr=BYOL_LR, weight_decay=1e-4)
    def batches(ix, shuffle):
        ix = rng_by.permutation(ix) if shuffle else ix
        for i in range(0, len(ix), BYOL_BATCH):
            b = np.sort(ix[i:i + BYOL_BATCH])
            if len(b) >= 2:
                yield torch.from_numpy(np.asarray(SCW["seq"][b], np.float32)).to(DEV)
    acc0, auc0 = knn_eval(None)
    print(f"[byol] epoch 00 (raw Perch) | val kNN acc {acc0:.4f} | val unknown AUROC {auc0:.4f}")
    best_auc, best_ep = auc0, 0
    torch.save(byol.adapter.state_dict(), AO_DIR / "byol_adapter.pt")
    for ep in range(1, BYOL_EPOCHS + 1):
        byol.train(); tl, n = 0.0, 0
        for x in batches(sc_tr, True):
            loss = byol.loss(augment(x), augment(x))
            opt_b.zero_grad(); loss.backward(); opt_b.step(); byol.ema(BYOL_TAU)
            tl += loss.item() * len(x); n += len(x)
        byol.eval(); vl, vn = 0.0, 0
        with torch.no_grad():
            for x in batches(sc_va, False):
                vl += byol.loss(augment(x), augment(x)).item() * len(x); vn += len(x)
        acc_e, auc_e = knn_eval(byol.adapter)
        print(f"[byol] epoch {ep:02d} | train loss {tl / max(n, 1):.4f} | val loss {vl / max(vn, 1):.4f} | "
              f"val kNN acc {acc_e:.4f} | val unknown AUROC {auc_e:.4f}")
        if np.isfinite(auc_e) and auc_e > best_auc:
            best_auc, best_ep = auc_e, ep
            torch.save(byol.adapter.state_dict(), AO_DIR / "byol_adapter.pt")
    best_ad = Adapter().to(DEV)
    best_ad.load_state_dict(byol.adapter.state_dict() if best_ep == 0 else torch.load(AO_DIR / "byol_adapter.pt", map_location=DEV))
    if best_ep == 0:
        best_ep = BYOL_EPOCHS; _, best_auc = knn_eval(best_ad)        # no epoch beat raw on AUROC: still check NMI
    true_vu = win.loc[val_unk, "primary"].values
    nmi_raw = nmi_of(true_vu, byol_cluster(rep(val_unk, None))) if len(val_unk) >= 10 else float("nan")
    nmi_ad = nmi_of(true_vu, byol_cluster(rep(val_unk, best_ad))) if len(val_unk) >= 10 else float("nan")
    keep = (best_auc > auc0 + 0.005) or (np.isfinite(nmi_ad) and np.isfinite(nmi_raw) and nmi_ad > nmi_raw + 0.02)
    print(f"\nVAL raw Perch: AUROC {auc0:.4f} NMI {nmi_raw:.4f} | adapter (epoch {best_ep}): AUROC {best_auc:.4f} NMI {nmi_ad:.4f}")
    print("DECISION:", "KEEP the adapter (it helped on val)" if keep else "DROP the adapter, keep raw Perch (no val gain)")
    ADAPTER = best_ad if keep else None
    # TEST, once: raw vs adapter, clip-kNN unknown detection and clustering of the true unknowns
    byol_test = {}
    for lab_, ad_ in [("raw Perch", None), ("BYOL adapter", best_ad)]:
        B_ = NearestNeighbors(n_neighbors=KNN_K, metric="cosine").fit(l2n(rep(s_idx["train"], ad_)))
        dk_t = B_.kneighbors(l2n(rep(s_idx["test"], ad_)))[0].mean(1)
        row_t = {}
        for nm_, ui_ in [("hidden BirdCLEF", test_unk_bc), ("RFCx", test_unk_rf)]:
            if len(ui_):
                du_t = B_.kneighbors(l2n(rep(ui_, ad_)))[0].mean(1)
                row_t[f"AUROC {nm_}"] = roc_auc_score(np.r_[np.zeros(len(dk_t)), np.ones(len(du_t))], np.r_[dk_t, du_t])
        tu_ = np.r_[test_unk_bc, test_unk_rf]
        row_t["NMI hidden+RFCx"] = nmi_of(win.loc[tu_, "primary"].values, byol_cluster(rep(tu_, ad_))) if len(tu_) >= 10 else float("nan")
        byol_test[lab_] = row_t
    print("\nTEST (once):")
    print(pd.DataFrame(byol_test).T.round(4))
```

**What it does:** trains a small adapter on top of frozen Perch using unlabelled BirdCLEF 2024 soundscapes, no labels at all. It learns to give two noisy versions of the same window the same vector. The adapter starts as "do nothing", so it can't start worse than raw Perch. It's kept only if it beats raw Perch on **validation** (unknown AUROC +0.005 or clustering NMI +0.02). This is report only: nothing earlier uses it, so none of your current numbers can change.

**Expected output:** `soundscape files used: …` (up to 1,000), the window counts, then `[byol] epoch 00 (raw Perch) …` and one line per epoch with train loss and val loss. Both losses should fall. Then the val comparison, `DECISION: KEEP …` or `DROP …`, and a small TEST table, raw Perch vs adapter, with both AUROCs and NMI.

**Changed from v2:** it uses its own random numbers (v2 used numpy's shared one), loads soundscapes 50 files at a time (v2's way would hold about 8 GB of audio in RAM at once), and replaces v2's leftover pieces (`_seq`, `pooled`, `cluster`) with small functions in the cell.

### How fixes 1 to 7 and 14 were tested
- **Ran on fake data** with the same stand-ins as the add-ons: fixes 1 to 6 and the NaN check from 7 ran start to finish, then the final test, the 9e line and the new cluster cell.
- **Fix 2 matches the old rule:** with no floor, `decide()` gave exactly the old decisions and species on every test window.
- **A bug the first test missed:** my first version of fix 5 ran its tuning at the top of the decide cell, before `name_species` existed. It only passed because the test reused an old session. Re-run from scratch, it failed, so I moved it to the end of the cell; it now passes from a clean start.
- **Fix 5's rule checked by hand:** with `MIX_MIN = 0.4`, a window at 0.5 / 0.45 names both birds; with no floor it names neither. The top-1 fallback names the top species only when the score is low.
- **Fix 7 caught every planted problem:** on a fake metadata file with one problem of each kind, every count was right, and the cache guard stopped a mismatched cache.
- **Fix 14:** syntax only. Training needs real torch, which isn't installed here.
- **Not tested:** any real number. Only your Kaggle run shows whether 2 to 6 reach the targets, which are my suggestions, not the organisers'.

## Validation of all 16 (21 Dec)

I re-read every cell against your v1 notebook plus today's overlap changes, checked every variable name automatically, and re-ran the fake-data tests from a clean start. The fake test can't prove anything about real data: it missed the stale-cache KeyError until I copied that case into it.

**Add-ons (should change no existing number)**
- **A0:** OK after the KeyError fix. Risk: a Berlin archive file name that looks like a number can come back from the cache CSV changed, so that window shows as "no meta row" and is skipped. Harmless.
- **8 calibration:** OK. Fitted on val only, test used once. Risk: "after" ECE can come out higher for one head; then keep raw confidence for that head.
- **9 stress test:** OK with today's edits. Its own check must print 100%. Not checkable here: loading Perch after torch, and run time (about 4,000 extra windows through Perch).
- **10 heat maps:** OK with the `meta_ok` edits. Both banks use training windows only. Not checkable here: the size of Perch's time × band grid (the code reads it from Perch's output).
- **11 priority:** OK. Uses `sk`, `cl`, `unf` and `truth`, which all exist. The weights are my choice.
- **12 recurrence:** Risk: the control can print CHECK if the fake artefacts fall into a big mixed cluster. That's information, not a crash.
- **13 GBIF:** OK. Built-in proof it changes nothing: its "as now" row must equal 0.8682 and 0.1474. Risk: if GBIF is slow or unreachable, it skips and says so.
- **15 site summary:** OK. Time is n/a because Kaggle's BirdCLEF metadata has no dates.
- **16 dashboard:** OK.
- **The "changes nothing" claim** holds as long as the add-ons sit after your last cell: they only add new names and write to `/kaggle/working/addons`. I checked this on fake data, including a stale-cache case.

**Fixes (change numbers on purpose)**
- **1:** OK. Its leak asserts stop the cell on purpose if a leak exists.
- **2:** OK. With no floor it gives the same decisions (tested). Risk: hidden species passing as known, so watch the unfamiliar→known cell. Needs the A0 edit for add-ons 9 and 12.
- **3:** OK. The val table shows the trade-off before you commit.
- **4:** OK, chosen on val only. It must sit before the decide cell. Not measured: Ledoit-Wolf on about 30,000 × 1,536 should take about a minute.
- **5:** A real bug found and fixed by the clean re-test (wrong place in the cell). Risk: precision drops.
- **6:** OK. Labels are used only to score, never to cluster. Risk: more small clusters and more windows left unclustered. Add-ons 11, 12 and 15 use the new clusters automatically.
- **7:** Biggest practical risk: with a stale cache, its guard will most likely stop the run and force one full Perch rebuild. Plan time for that.
- **14:** Only checked for syntax here. It reports only. It's the slowest cell (up to 1,000 soundscapes through Perch, then 25 epochs), so try it with `DEBUG = True` first.

**Most important:** the stale embeddings cache. Until fix 1's check shows 0 mismatched windows, no number in this notebook can be fully trusted, the old ones included.
