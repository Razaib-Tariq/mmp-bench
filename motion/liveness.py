import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler

FPS = 15.0
DEV = ['hmd', 'left_controller', 'right_controller']


def load_session(csv):
    cols = ['delta_time_ms'] + [f'{d}_pos_{a}' for d in DEV for a in 'xyz'] + [f'{d}_rot_{a}' for d in DEV for a in 'wxyz']
    df = pd.read_csv(csv, usecols=cols).dropna()
    df = df[~df.delta_time_ms.duplicated()].sort_values('delta_time_ms')
    t = df.delta_time_ms.values / 1000.0
    grid = np.arange(t[0], t[-1], 1.0 / FPS)
    X = np.stack([np.interp(grid, t, df[c].values) for c in cols[1:]], 1)
    pos = {d: X[:, 3 * i:3 * i + 3] for i, d in enumerate(DEV)}
    rot = {d: X[:, 9 + 4 * i:9 + 4 * i + 4] for i, d in enumerate(DEV)}
    for d in DEV:
        rot[d] = rot[d] / np.linalg.norm(rot[d], axis=1, keepdims=True)
        rot[d] *= np.sign(rot[d][:, :1] + 1e-9)
    feats = [pos['hmd'][:, 1:2],
             pos['left_controller'] - pos['hmd'], pos['right_controller'] - pos['hmd'],
             pos['left_controller'] - pos['right_controller'],
             rot['hmd'], rot['left_controller'], rot['right_controller']]
    F = np.concatenate(feats, 1)
    V = np.vstack([np.zeros((1, F.shape[1])), np.diff(F, axis=0) * FPS])
    return np.concatenate([F, V], 1).astype(np.float32)


def players(data_root):
    out = {}
    for p in sorted((Path(data_root) / 'players').iterdir()):
        ses = sorted(d for d in p.iterdir() if (d / 'vr-controllers.csv').exists())
        if len(ses) == 2:
            out[p.name] = [d / 'vr-controllers.csv' for d in ses]
    return out


def split_ids(ids, seed, n_test=20, n_cal=10):
    perm = list(np.random.default_rng(seed).permutation(sorted(ids)))
    return perm[:n_test], perm[n_test:n_test + n_cal], perm[n_test + n_cal:]


def select(files, ids, seed, role, n_test, n_cal):
    if seed is not None:
        test, cal, proj = split_ids(sorted(files), seed, n_test, n_cal)
        return {'test': test, 'calibration': cal, 'projection': proj}[role]
    if ids:
        ids = [p.strip() for p in ids.split(',') if p.strip()]
        missing = [p for p in ids if p not in files]
        if missing:
            raise SystemExit(f'players without two motion sessions: {",".join(missing)}')
        return ids
    return sorted(files)


def windows(F, w, hop):
    n, s = int(w * FPS), int(hop * FPS)
    starts = range(0, len(F) - n + 1, s)
    out = []
    for a in starts:
        x = F[a:a + n]
        out.append(np.concatenate([x.mean(0), x.std(0), x.min(0), x.max(0)]))
    return np.array(out, np.float32)


def fit(feats, proj, w, hop):
    W = {p: [windows(F, w, hop) for F in feats[p]] for p in proj}
    Xp = np.concatenate([W[p][s] for p in proj for s in (0, 1)])
    yp = np.concatenate([[p] * len(W[p][s]) for p in proj for s in (0, 1)])
    sc = StandardScaler().fit(Xp)
    lda = LinearDiscriminantAnalysis(n_components=len(proj) - 1).fit(sc.transform(Xp), yp)
    model = {'scaler': sc, 'lda': lda, 'window_s': w, 'hop_s': hop, 'fps': FPS, 'players': list(proj)}
    model['cohort'] = np.concatenate([lda.transform(sc.transform(W[q][1]))[::10] for q in proj])
    return model


def embed(model, F):
    X = windows(F, model['window_s'], model['hop_s'])
    if len(X) == 0:
        return np.zeros((0, model['cohort'].shape[1]), model['cohort'].dtype)
    return model['lda'].transform(model['scaler'].transform(X))


def save_model(model, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'wb') as f:
        pickle.dump(model, f)


def load_model(path):
    with open(path, 'rb') as f:
        return pickle.load(f)


def score(Z, tmpl):
    Z = Z / np.linalg.norm(Z, axis=1, keepdims=True)
    return Z @ (tmpl / np.linalg.norm(tmpl))


def enroll(model, E):
    tmpl = E.mean(0)
    cs = score(model['cohort'], tmpl)
    return {'template': tmpl, 'mean': cs.mean(), 'std': cs.std() + 1e-6}


def zscore(E, t):
    return (score(E, t['template']) - t['mean']) / t['std']


def save_template(t, user, model, path):
    out = {'user': user, 'window_s': model['window_s'], 'hop_s': model['hop_s'],
           'template': t['template'].tolist(), 'template_dtype': str(t['template'].dtype),
           'mean': float(t['mean']), 'mean_dtype': str(np.asarray(t['mean']).dtype),
           'std': float(t['std']), 'std_dtype': str(np.asarray(t['std']).dtype)}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(out, indent=1))


def load_template(path):
    d = json.loads(Path(path).read_text())
    d['template'] = np.array(d['template'], d['template_dtype'])
    d['mean'] = np.dtype(d['mean_dtype']).type(d['mean'])
    d['std'] = np.dtype(d['std_dtype']).type(d['std'])
    return d


def segments(E, hop, skip, length, n):
    m, first = int(length / hop), int(skip / hop)
    return [E[first + i * m: first + (i + 1) * m] for i in range(n) if first + (i + 1) * m <= len(E)]


def roll_mean(S, m):
    c = np.concatenate([np.zeros((S.shape[0], 1)), np.cumsum(S, 1)], 1)
    i = np.arange(S.shape[1])
    lo = np.maximum(0, i + 1 - m)
    return (c[:, i + 1] - c[:, lo]) / (i + 1 - lo)


def stream_stat(R, m, k):
    L = R.shape[1]
    starts = np.arange(m - 1, L - k + 1)
    if len(starts) == 0:
        return np.full(R.shape[0], np.inf)
    M = np.max(np.stack([R[:, starts + j] for j in range(k)], 0), 0)
    return M.min(1)


def first_flag_idx(R, thr, m, k):
    F = R < thr
    F[:, :m - 1] = False
    L = R.shape[1]
    if L < k:
        return np.full(R.shape[0], -1)
    run = np.ones((R.shape[0], L - k + 1), bool)
    for j in range(k):
        run &= F[:, j:L - k + 1 + j]
    hit = run.any(1)
    return np.where(hit, run.argmax(1) + k - 1, -1)


def threshold(Z, m, k, far):
    return float(np.quantile(stream_stat(roll_mean(Z, m), 1, k), far))
