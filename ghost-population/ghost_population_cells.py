# %% CELL 1: setup and data path
import os, glob, numpy as np, pandas as pd
DATA_DIR = None   # set this if auto-find fails, e.g. '/kaggle/input/ghost-population'
if DATA_DIR is None:
    hits = glob.glob('/kaggle/input/**/surveys.csv', recursive=True) + glob.glob('./**/surveys.csv', recursive=True)
    DATA_DIR = os.path.dirname(hits[0])
print('DATA_DIR =', DATA_DIR, sorted(os.listdir(DATA_DIR)))
WAVES = ['W0', 'W1', 'W2', 'W3']
REGIONS = ['CENTRAL', 'NORTH', 'SOUTH']

# %% CELL 2: cleaning (FIX 4: 0 active minutes = not surveyed)
def load(d, keep_zero_minutes=False):
    rd = lambda f: pd.read_csv(f'{d}/{f}', dtype=str, keep_default_na=False, na_values=['', 'NA', 'NULL', 'nan', 'None'])
    S, D, H, R, Si, Sp = (rd(f) for f in ['surveys.csv', 'detector_outputs.csv', 'habitat_by_wave.csv',
                                         'reference_occupancy.csv', 'sites.csv', 'species.csv'])
    up = lambda s: s.str.strip().str.upper()
    for df, cols in [(S, ['survey_id', 'site_id', 'wave', 'firmware']), (D, ['survey_id', 'species_id']),
                     (H, ['site_id', 'wave']), (R, ['site_id', 'species_id', 'wave']), (Si, ['site_id', 'region'])]:
        for c in cols:
            df[c] = up(df[c])
    S['modality'] = S.modality.str.strip().str.lower()
    S['time_of_day'] = S.time_of_day.str.strip().str.lower()
    log = {}
    n = len(S); S = S.drop_duplicates(); log['dup_survey_rows'] = n - len(S)
    n = len(D); D = D.drop_duplicates(); log['dup_detector_rows'] = n - len(D)
    log['orphan_detector_rows'] = int((~D.survey_id.isin(S.survey_id)).sum())
    D = D[D.survey_id.isin(S.survey_id)]
    for c in ['scheduled_minutes', 'active_minutes', 'noise_index', 'obstruction_index', 'rain_index']:
        S[c] = pd.to_numeric(S[c], errors='coerce')
    for c in ['noise_index', 'obstruction_index', 'rain_index']:      # -0.25 is a fake value
        S.loc[S[c] < 0, c] = np.nan
        S[c] = S[c].fillna(S.groupby('modality')[c].transform('median'))
    am = S.active_minutes
    log['zero_minutes'] = int((am == 0).sum()); log['blank_or_negative_minutes'] = int((am.isna() | (am < 0)).sum())
    log['minutes_over_schedule'] = int((am > S.scheduled_minutes).sum())
    S['active_minutes'] = np.minimum(am, S.scheduled_minutes)
    bad = S.active_minutes.isna() | (S.active_minutes < 0)
    S = S[~bad] if keep_zero_minutes else S[~bad & (S.active_minutes > 0)]   # FIX 4
    D = D[D.survey_id.isin(S.survey_id)].copy()
    y = D.reported_detection.str.strip().str.lower().map({'1': 1, '0': 0, 'true': 1, 'false': 0})
    ec = pd.to_numeric(D.event_count, errors='coerce')
    log['detections_blank'] = int(y.isna().sum())
    y = y.fillna((ec > 0).astype(float).where(ec.notna()))            # event_count > 0 always means detected
    if keep_zero_minutes:                                              # old bug, for comparison only
        zm = D.survey_id.isin(S.survey_id[S.active_minutes == 0]); y = y.where(~(zm & y.isna()), 0.0)
    D['y'] = y; D = D[D.y.notna()]
    log['detections_blank_after_fill'] = int(y.isna().sum())
    hc = ['canopy_fraction', 'fragmentation', 'disturbance_index', 'water_availability']
    for c in hc:
        H[c] = pd.to_numeric(H[c], errors='coerce')
    H = H.groupby(['site_id', 'wave'], as_index=False)[hc].mean()
    full = pd.MultiIndex.from_product([Si.site_id, WAVES], names=['site_id', 'wave']).to_frame(index=False)
    H = full.merge(H, how='left'); log['habitat_cells_missing'] = int(H[hc].isna().sum().sum())
    for c in hc:
        H[c] = H.groupby('site_id')[c].transform(lambda s: s.interpolate(limit_direction='both'))
        H[c] = H[c].fillna(H.groupby('wave')[c].transform('median'))
    for c in ['audio_suitability', 'camera_suitability', 'conservation_weight']:
        Sp[c] = Sp[c].astype(float)
    for c in ['elevation_m', 'initial_canopy', 'initial_isolation']:
        Si[c] = Si[c].astype(float)
    Si['audit_cost'] = Si.audit_cost.astype(int); R['occupied'] = R.occupied.astype(int)
    return dict(S=S, D=D, H=H, R=R, Si=Si, Sp=Sp, log=log)

data = load(DATA_DIR)
print(data['log'])
print('surveys kept:', len(data['S']), '| detector rows kept:', len(data['D']))

# %% CELL 3: small helpers (weighted logistic regression + scores)
def sig(x):
    return 1 / (1 + np.exp(-np.clip(x, -30, 30)))

def wlogit(X, t, w, beta, lam=1.0, iters=5):
    for _ in range(iters):
        p = sig(X @ beta)
        g = X.T @ (w * (t - p)) - lam * beta
        H = (X * (w * p * (1 - p))[:, None]).T @ X + lam * np.eye(X.shape[1])
        beta = beta + np.linalg.solve(H, g)
    return beta

def zs(a):
    a = np.asarray(a, float); return (a - a.mean()) / (a.std() + 1e-9)

def auroc(y, s):
    y = np.asarray(y); s = np.asarray(s)
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    r = np.empty(len(s)); r[np.argsort(s, kind='stable')] = np.arange(1, len(s) + 1)
    sums = np.zeros(len(cnt)); np.add.at(sums, inv, r); r = (sums / cnt)[inv]
    n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

def avg_precision(y, s):
    y = np.asarray(y)[np.argsort(-s)]; prec = np.cumsum(y) / np.arange(1, len(y) + 1)
    return (prec * y).sum() / y.sum()

def prf(y, flag):
    tp = (flag & (y == 1)).sum(); fp = (flag & (y == 0)).sum(); fn = (~flag & (y == 1)).sum()
    p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1)
    return 2 * p * r / max(p + r, 1e-9), p, r

def best_cutoff(y, s):
    best = (0, 0.5)
    for th in np.unique(np.round(s, 3)):
        f = prf(y, s >= th)[0]
        if f > best[0]:
            best = (f, th)
    return best[1]

# %% CELL 4: model inputs (FIX 5: habitat used)
def build(data, use_habitat=True):
    S, D, H, Si, Sp = data['S'], data['D'], data['H'], data['Si'], data['Sp']
    sites = Si.site_id.tolist(); spp = Sp.species_id.tolist(); nS, nP, T = len(sites), len(spp), 4
    si = {s: i for i, s in enumerate(sites)}; pi = {s: i for i, s in enumerate(spp)}
    m = D.merge(S, on='survey_id').merge(Sp, on='species_id')
    chain = m.site_id.map(si).values * nP + m.species_id.map(pi).values      # one chain = one site + species
    wave = m.wave.map({w: i for i, w in enumerate(WAVES)}).values
    aud = (m.modality == 'audio').values.astype(float); cam = 1 - aud
    f2 = (m.firmware == 'F2').values.astype(float)
    lm = zs(np.log(np.maximum(m.active_minutes.values, 1)))
    guilds = sorted(Sp.guild.unique()); gi = {g: i for i, g in enumerate(guilds)}; gid = m.guild.map(gi).values
    spmod = np.zeros((len(m), 2 * nP)); spmod[np.arange(len(m)), m.species_id.map(pi).values * 2 + cam.astype(int)] = 1
    tg = np.zeros((len(m), 2 * len(guilds)))
    tg[np.arange(len(m)), gid * 2] = (m.time_of_day == 'night').values; tg[np.arange(len(m)), gid * 2 + 1] = (m.time_of_day == 'day').values
    conds = [np.c_[zs(m[c].values) * aud, zs(m[c].values) * cam] for c in ['noise_index', 'obstruction_index', 'rain_index']]
    # detection when PRESENT
    Xdet = np.hstack([spmod, np.c_[f2 * aud, f2 * cam, lm * aud, lm * cam]] + conds + [tg])
    # FIX 1: false alarm when ABSENT
    suit = np.where(aud == 1, m.audio_suitability.values, m.camera_suitability.values)
    Xfa = np.c_[aud, cam, f2 * aud, f2 * cam, lm, zs(m.noise_index.values), zs(m.obstruction_index.values), zs(m.rain_index.values), zs(suit)]
    hc = ['canopy_fraction', 'fragmentation', 'disturbance_index', 'water_availability']
    Hh = H.set_index(['site_id', 'wave'])
    hab = np.stack([np.stack([Hh.loc[(s, w), hc].values.astype(float) for w in WAVES]) for s in sites])
    hab = (hab - hab.reshape(-1, 4).mean(0)) / hab.reshape(-1, 4).std(0)
    reg = Si.region.values; regd = np.c_[reg == 'NORTH', reg == 'SOUTH'].astype(float)
    cs = np.repeat(np.arange(nS), nP); cp = np.tile(np.arange(nP), nS)
    sp_g = Sp.guild.map(gi).values; gone = np.eye(len(guilds))[sp_g[cp]]
    Xpsi = [np.eye(nP)[cp], regd[cs]]                                      # presence at W0
    if use_habitat:
        Xpsi += [hab[cs, 0], zs(Si.elevation_m)[cs, None], zs(Si.initial_isolation)[cs, None], hab[cs, 0, :1] * gone]
    Xtr = []                                                               # return / disappear between waves
    for k in range(T - 1):
        parts = [np.ones((nS * nP, 1)), np.tile(np.eye(T - 1)[k, 1:], (nS * nP, 1)), regd[cs], gone[:, 1:]]
        if use_habitat:
            parts += [hab[cs, k + 1], (hab[cs, k + 1, 0] - hab[cs, k, 0])[:, None]]
        Xtr.append(np.hstack(parts))
    return dict(chain=chain, wave=wave, y=m.y.values.astype(float), Xdet=Xdet, Xfa=Xfa, Xpsi=np.hstack(Xpsi),
                Xtr=np.stack(Xtr), nS=nS, nP=nP, T=T, sites=sites, spp=spp, m_region=m.site_id.map(dict(zip(sites, reg))).values)

M = build(data)
print('chains (site x species):', M['nS'] * M['nP'], '| survey-species rows:', len(M['y']),
      '| detection inputs:', M['Xdet'].shape[1], '| false-alarm inputs:', M['Xfa'].shape[1])

# %% CELL 5: linked-wave occupancy model with false alarms (FIX 1, FIX 2, FIX 3)
def emissions(M, b_det, b_fa, fp=True):
    p11 = sig(M['Xdet'] @ b_det)                                        # P(detect | present)
    p10 = sig(M['Xfa'] @ b_fa) if fp else np.full(len(p11), 1e-9)      # P(detect | absent) = false alarm
    y = M['y']; L = np.zeros((M['nS'] * M['nP'], M['T'], 2))
    np.add.at(L, (M['chain'], M['wave'], 1), y * np.log(p11) + (1 - y) * np.log1p(-p11))
    np.add.at(L, (M['chain'], M['wave'], 0), y * np.log(p10) + (1 - y) * np.log1p(-p10))
    return L, p11, p10

def forward_backward(L, psi, gam, eps, linked=True):
    C, T, _ = L.shape
    if not linked:                                                     # old version: waves independent
        lp = np.log(np.stack([1 - psi, psi], -1) + 1e-300) + L
        po = np.exp(lp - np.logaddexp.reduce(lp, -1)[..., None])
        return po, None, np.logaddexp.reduce(lp, -1).sum()
    la = np.log(np.stack([np.stack([1 - gam, gam], -1), np.stack([eps, 1 - eps], -1)], -2) + 1e-300)
    a = np.zeros((C, T, 2)); b = np.zeros((C, T, 2))
    a[:, 0] = np.log(np.stack([1 - psi, psi], -1) + 1e-300) + L[:, 0]
    for t in range(1, T):
        a[:, t] = np.logaddexp.reduce(a[:, t - 1, :, None] + la[:, t - 1], axis=1) + L[:, t]
    for t in range(T - 2, -1, -1):
        b[:, t] = np.logaddexp.reduce(la[:, t] + (L[:, t + 1] + b[:, t + 1])[:, None, :], axis=2)
    ll = np.logaddexp.reduce(a[:, -1], axis=1)
    post = np.exp(a + b - ll[:, None, None])
    xi = np.exp(a[:, :-1, :, None] + la + (L[:, 1:] + b[:, 1:])[:, :, None, :] - ll[:, None, None, None])
    return post, xi, ll.sum()

def fit(M, labels=None, fp=True, linked=True, iters=300, tol=0.01):
    """EM. labels: chains x waves, 0/1 for CAL training sites, -1 = unknown."""
    C, T = M['nS'] * M['nP'], M['T']; Xg = M['Xtr']
    b_det = np.zeros(M['Xdet'].shape[1]); b_fa = np.zeros(M['Xfa'].shape[1]); b_fa[:2] = -3.5
    b_psi = np.zeros(M['Xpsi'].shape[1]); b_g = np.zeros(Xg.shape[2]); b_g[0] = -2; b_e = b_g.copy()
    Xpw = np.hstack([np.repeat(M['Xpsi'], T, 0), np.tile(np.eye(T)[:, 1:], (C, 1))]); b_pw = np.zeros(Xpw.shape[1])
    clamp = np.zeros((C, T, 2))
    if labels is not None:
        clamp[labels == 1, 0] = -1e4; clamp[labels == 0, 1] = -1e4
    X2 = Xg.transpose(1, 0, 2).reshape(C * (T - 1), -1); prev = -np.inf
    for it in range(iters):
        L, _, _ = emissions(M, b_det, b_fa, fp)
        if linked:
            psi = sig(M['Xpsi'] @ b_psi); gam = sig(np.einsum('kcj,j->ck', Xg, b_g)); eps = sig(np.einsum('kcj,j->ck', Xg, b_e))
        else:
            psi = sig(Xpw @ b_pw).reshape(C, T); gam = eps = None
        post, xi, ll = forward_backward(L + clamp, psi, gam, eps, linked)
        w1 = post[:, :, 1][M['chain'], M['wave']]
        b_det = wlogit(M['Xdet'], M['y'], w1, b_det)
        if fp:
            b_fa = wlogit(M['Xfa'], M['y'], 1 - w1, b_fa)
        if linked:
            b_psi = wlogit(M['Xpsi'], post[:, 0, 1], np.ones(C), b_psi)
            p0 = post[:, :-1, 0].reshape(-1); p1 = post[:, :-1, 1].reshape(-1)
            b_g = wlogit(X2, np.clip(xi[:, :, 0, 1].reshape(-1) / np.maximum(p0, 1e-12), 0, 1), p0, b_g)
            b_e = wlogit(X2, np.clip(xi[:, :, 1, 0].reshape(-1) / np.maximum(p1, 1e-12), 0, 1), p1, b_e)
        else:
            b_pw = wlogit(Xpw, post[:, :, 1].reshape(-1), np.ones(C * T), b_pw)
        if abs(ll - prev) < tol and it > 10:
            break
        prev = ll
    return dict(b_det=b_det, b_fa=b_fa, b_psi=b_psi, b_g=b_g, b_e=b_e, b_pw=b_pw, fp=fp, linked=linked, iters=it + 1)

def predict(M, par):
    """P(present) per chain x wave and P(loss) per chain x interval, from detections only."""
    C, T = M['nS'] * M['nP'], M['T']
    L, p11, p10 = emissions(M, par['b_det'], par['b_fa'], par['fp'])
    if par['linked']:
        post, xi, _ = forward_backward(L, sig(M['Xpsi'] @ par['b_psi']), sig(np.einsum('kcj,j->ck', M['Xtr'], par['b_g'])),
                                       sig(np.einsum('kcj,j->ck', M['Xtr'], par['b_e'])))
        ploss = xi[:, :, 1, 0]                       # FIX 3: P(present at t AND absent at t+1)
    else:
        Xpw = np.hstack([np.repeat(M['Xpsi'], T, 0), np.tile(np.eye(T)[:, 1:], (C, 1))])
        post, _, _ = forward_backward(L, sig(Xpw @ par['b_pw']).reshape(C, T), None, None, False)
        q = post[:, :, 1]; ploss = q[:, :-1] * (1 - q[:, 1:])
    return post[:, :, 1], ploss, p11, p10

par0 = fit(M)
print('EM converged in', par0['iters'], 'iterations (no CAL answers used, just a smoke test)')

# %% CELL 6: CAL hold-out test (FIX 6)
def truth_labels(data, M):
    R = data['R']; nP = M['nP']
    si = {s: i for i, s in enumerate(M['sites'])}; pi = {s: i for i, s in enumerate(M['spp'])}
    lab = -np.ones((M['nS'] * nP, 4), int)
    lab[R.site_id.map(si).values * nP + R.species_id.map(pi).values, R.wave.map({w: i for i, w in enumerate(WAVES)}).values] = R.occupied.values
    return lab

def chains_of(M, sites):
    si = {s: i for i, s in enumerate(M['sites'])}
    return np.concatenate([np.arange(si[s] * M['nP'], (si[s] + 1) * M['nP']) for s in sites])

def true_losses(lab, c):
    return ((lab[c, :-1] == 1) & (lab[c, 1:] == 0)).ravel()

LAB = truth_labels(data, M)
REG = dict(zip(data['Si'].site_id, data['Si'].region))
CAL = sorted(set(data['R'].site_id)); BLIND = [s for s in M['sites'] if s not in CAL]
rng = np.random.default_rng(0); FOLD_A = []
for r in REGIONS:
    s = [x for x in CAL if REG[x] == r]; rng.shuffle(s); FOLD_A += s[:10]
FOLD_B = [s for s in CAL if s not in FOLD_A]
print('CAL', len(CAL), '| BLIND', len(BLIND), '| fold A', len(FOLD_A), '| fold B', len(FOLD_B))

def cal_holdout(M, lab, fp=True, linked=True):
    C = M['nS'] * M['nP']; Q = np.full((C, 4), np.nan); PL = np.full((C, 3), np.nan); tp = fp_ = fn = 0
    for train, test in [(FOLD_A, FOLD_B), (FOLD_B, FOLD_A)]:
        ctr, cte = chains_of(M, train), chains_of(M, test)
        l = -np.ones_like(lab); l[ctr] = lab[ctr]                  # only the training half's answers
        q, pl, _, _ = predict(M, fit(M, l, fp=fp, linked=linked))
        th = best_cutoff(true_losses(lab, ctr).astype(int), pl[ctr].ravel())   # cut-off from training half
        Q[cte], PL[cte] = q[cte], pl[cte]
        y = true_losses(lab, cte); f = pl[cte].ravel() >= th
        tp += (f & y).sum(); fp_ += (f & ~y).sum(); fn += (~f & y).sum()
    cc = chains_of(M, CAL); yt = lab[cc].ravel(); q = Q[cc].ravel(); yl = true_losses(lab, cc).astype(int)
    p = tp / max(tp + fp_, 1); r = tp / max(tp + fn, 1)
    sc = dict(occ_auroc=auroc(yt, q), brier=np.mean((q - yt) ** 2), accuracy=np.mean((q >= .5) == yt),
              loss_auroc=auroc(yl, PL[cc].ravel()), loss_ap=avg_precision(yl, PL[cc].ravel()),
              loss_precision=p, loss_recall=r, loss_f1=2 * p * r / max(p + r, 1e-9), true_losses=int(yl.sum()))
    return Q, PL, {k: round(float(v), 3) for k, v in sc.items()}

def naive_detected(M):
    C = M['nS'] * M['nP']; N = np.zeros((C, 4)); seen = np.zeros((C, 4))
    np.maximum.at(N, (M['chain'], M['wave']), M['y']); np.add.at(seen, (M['chain'], M['wave']), 1)
    N[seen == 0] = np.nan
    return N

def region_trend(M, lab, Q, sites):
    N = naive_detected(M); rows = []
    for r in REGIONS:
        c = chains_of(M, [s for s in sites if REG[s] == r]); row = {'region': r}
        for t in range(4):
            row[f'model_W{t}'] = round(float(np.nanmean(Q[c, t])), 3)
            row[f'naive_W{t}'] = round(float(np.nanmean(N[c, t])), 3)
            if (lab[c, t] >= 0).all():
                row[f'true_W{t}'] = round(float(lab[c, t].mean()), 3)
        rows.append(row)
    return pd.DataFrame(rows)

Q_CV, PL_CV, score_full = cal_holdout(M, LAB)
print('Held-out CAL scores (fixed model):', score_full)
print(region_trend(M, LAB, Q_CV, CAL).to_string(index=False))

# %% CELL 7: fix-by-fix check (each row turns one fix off; takes about a minute)
rows = [dict(version='all fixes', **score_full)]
for name, kw in [('fix 1 off: no false alarms', dict(fp=False)), ('fix 2 off: waves not linked', dict(linked=False))]:
    Qx, _, sc = cal_holdout(M, LAB, **kw); rows.append(dict(version=name, **sc))
    if 'false alarms' in name:
        Q_NOFP = Qx
M_noh = build(data, use_habitat=False)
rows.append(dict(version='fix 5 off: no habitat', **cal_holdout(M_noh, LAB)[2]))
d0 = load(DATA_DIR, keep_zero_minutes=True); M0 = build(d0)
rows.append(dict(version='fix 4 off: 0-minute surveys kept as absences', **cal_holdout(M0, truth_labels(d0, M0))[2]))
print(pd.DataFrame(rows).to_string(index=False))

cc = chains_of(M, CAL); yl = true_losses(LAB, cc); drop = (Q_CV[cc, :-1] - Q_CV[cc, 1:]).ravel()
f, p, r = prf(yl.astype(int), drop > 0)
print(f'\nfix 3 off (loss = any fall in presence probability): flagged {int((drop > 0).sum())}, precision {p:.3f}, recall {r:.3f}, F1 {f:.3f}')
q_in, pl_in, _, _ = predict(M, fit(M, LAB))                       # all CAL answers used, scored on the same sites
yl2 = yl.astype(int); th = best_cutoff(yl2, pl_in[cc].ravel())
print(f'fix 6 off (no hold-out, scored on training sites): loss AP {avg_precision(yl2, pl_in[cc].ravel()):.3f}, F1 {prf(yl2, pl_in[cc].ravel() >= th)[0]:.3f}  <- too optimistic')
south = chains_of(M, [s for s in CAL if REG[s] == 'SOUTH'])
print('\nSOUTH (held-out CAL), W0..W3')
print('  true             ', np.round(LAB[south].mean(0), 3))
print('  before fix 1     ', np.round(Q_NOFP[south].mean(0), 3))
print('  after fix 1      ', np.round(Q_CV[south].mean(0), 3))
print('  raw detected     ', np.round(np.nanmean(naive_detected(M)[south], 0), 3))

# %% CELL 8: final model (all 60 CAL sites) -> BLIND sites
cc = chains_of(M, CAL)
LOSS_CUTOFF = best_cutoff(true_losses(LAB, cc).astype(int), PL_CV[cc].ravel())   # tuned on held-out predictions
PAR = fit(M, LAB)
Q, PL, P11, P10 = predict(M, PAR)
print('loss cut-off:', LOSS_CUTOFF)
print('\nBLIND sites: presence (model) vs raw detected share, W0..W3')
for r in REGIONS:
    c = chains_of(M, [s for s in BLIND if REG[s] == r])
    print(f'  {r:8s} model {np.round(Q[c].mean(0), 3)}  raw {np.round(np.nanmean(naive_detected(M)[c], 0), 3)}')
print('\nfalse-alarm chance by region, W0..W3')
for r in REGIONS:
    print(f'  {r:8s}', [round(float(P10[(M["m_region"] == r) & (M["wave"] == t)].mean()), 3) for t in range(4)])

N = naive_detected(M); W = data['Sp'].set_index('species_id').conservation_weight; rows = []
for c in chains_of(M, BLIND):
    s, sp = M['sites'][c // M['nP']], M['spp'][c % M['nP']]
    for k in range(3):
        rows.append(dict(site_id=s, region=REG[s], species_id=sp, interval=f'W{k}->W{k+1}', p_loss=PL[c, k],
                         p_before=Q[c, k], p_after=Q[c, k + 1], raw_before=N[c, k], raw_after=N[c, k + 1]))
LOSSES = pd.DataFrame(rows)
LOSSES['genuine_loss'] = LOSSES.p_loss >= LOSS_CUTOFF
LOSSES['misleading_drop'] = (LOSSES.raw_before == 1) & (LOSSES.raw_after == 0) & ~LOSSES.genuine_loss
LOSSES['misleading_rise'] = (LOSSES.raw_before == 0) & (LOSSES.raw_after == 1) & (LOSSES.p_after < 0.5)
print('\n', LOSSES.groupby('region')[['genuine_loss', 'misleading_drop', 'misleading_rise']].sum())

SITES = []
for s in BLIND:
    c = chains_of(M, [s]); ws = W.loc[M['spp']].values
    unc = (4 * Q[c] * (1 - Q[c])).mean(1); risk = PL[c].max(1)
    SITES.append(dict(site_id=s, region=REG[s], cost=int(data['Si'].set_index('site_id').audit_cost[s]),
                      uncertainty=(ws * unc).sum(), loss_risk=(ws * risk).sum(), value=(ws * (unc + risk)).sum()))
SITES = pd.DataFrame(SITES)
print('\nregion priority (mean per BLIND site):'); print(SITES.groupby('region')[['value', 'uncertainty', 'loss_risk']].mean().round(2))

# %% CELL 9: field sites (budget 30, at least 2 per region, exact search)
BUDGET = 30
best = {(0, 0, 0, 0): (0.0, [])}
for _, row in SITES.iterrows():
    new = dict(best)
    for (b, n_c, n_n, n_s), (v, picks) in best.items():
        nb = b + row.cost
        if nb > BUDGET:
            continue
        cnt = [n_c, n_n, n_s]; j = REGIONS.index(row.region); cnt[j] = min(cnt[j] + 1, 2)
        key = (nb, *cnt)
        if key not in new or new[key][0] < v + row.value:
            new[key] = (v + row.value, picks + [row.site_id])
    best = new
value, picks = max(((v, p) for k, (v, p) in best.items() if k[1:] == (2, 2, 2)), key=lambda x: x[0])
FIELD = SITES[SITES.site_id.isin(picks)].sort_values(['region', 'value'], ascending=[True, False])
print(f'{len(FIELD)} sites | cost {FIELD.cost.sum()} of {BUDGET} | per region {FIELD.region.value_counts().to_dict()}')
print(FIELD.round(2).to_string(index=False))

# %% CELL 10: save results for the dashboard
out = '/kaggle/working' if os.path.isdir('/kaggle/working') else '.'
pres = pd.DataFrame([dict(site_id=M['sites'][c // M['nP']], species_id=M['spp'][c % M['nP']], wave=WAVES[t],
                          p_present=round(float(Q[c, t]), 4), split='CAL' if M['sites'][c // M['nP']] in CAL else 'BLIND')
                     for c in range(len(Q)) for t in range(4)])
pres.to_csv(f'{out}/ghost_presence.csv', index=False)
LOSSES.to_csv(f'{out}/ghost_losses_blind.csv', index=False)
SITES.to_csv(f'{out}/ghost_site_priority.csv', index=False)
FIELD.to_csv(f'{out}/ghost_field_sites.csv', index=False)
print('saved to', out, os.listdir(out))
