import glob
import json
import os

import numpy as np
import pandas as pd

WER_CAP = 2.0
WER_MISSING = 1.0


def read_jsonl(patterns):
    files = []
    for p in patterns:
        hits = sorted(glob.glob(p))
        if not hits:
            raise SystemExit(f'no file matches {p}')
        files += hits
    return pd.DataFrame([json.loads(l) for f in files for l in open(f) if l.strip()])


def valid(d):
    if 'error' in d:
        bad = d.error.notna()
        if bad.any():
            print(f'skipping {int(bad.sum())} clip(s) that failed to score')
        d = d[~bad]
    return d.reset_index(drop=True)


def signals(d):
    d = d.copy()
    wer = d['wer_gap'] if 'wer_gap' in d else pd.Series(np.nan, index=d.index)
    conf = d['sync_conf'] if 'sync_conf' in d else pd.Series(np.nan, index=d.index)
    d['wer'] = pd.to_numeric(wer, errors='coerce').fillna(WER_MISSING).clip(upper=WER_CAP)
    d['conf'] = pd.to_numeric(conf, errors='coerce')
    return d


def ecdf(ref):
    ref = np.sort(np.asarray(ref, dtype=np.float64))
    return lambda x: np.searchsorted(ref, x, side='right') / len(ref)


def apply(d, cal):
    d = signals(d)
    med = cal['sync_median']
    Fw, Fs = ecdf(cal['wer_reference']), ecdf(cal['sync_distance_reference'])
    d['p_wer'] = Fw(d.wer.values)
    d['p_sync'] = np.where(d.conf.notna(), Fs(np.abs(d.conf.fillna(med).values - med)), 0.0)
    d['fused'] = np.maximum(d.p_wer, d.p_sync)
    return d


def calibrate(genuine, far):
    g = signals(genuine)
    conf = g.conf.dropna()
    med = float(np.median(conf))
    dist = np.sort(np.abs(conf.values - med))
    cal = {'n_genuine': int(len(g)), 'target_fpr': float(far), 'sync_median': med,
           'wer_reference': np.sort(g.wer.values).tolist(), 'sync_distance_reference': dist.tolist()}
    fused = apply(genuine, cal).fused.values
    t = float(np.quantile(fused, 1 - far))
    cal['threshold'] = t
    cal['word_error_bound'] = float(np.quantile(g.wer.values, t))
    cal['sync_half_width'] = float(np.quantile(dist, t))
    return cal


def load_calibration(path):
    with open(path) as f:
        return json.load(f)


def save_calibration(cal, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    order = ['n_genuine', 'target_fpr', 'threshold', 'word_error_bound', 'sync_median', 'sync_half_width',
             'wer_reference', 'sync_distance_reference']
    with open(path, 'w') as f:
        json.dump({k: cal[k] for k in order}, f)


GENUINE = {'genuine', 'real', '0'}
FAKE = {'fake', '1'}


def read_labels(path):
    lab = pd.read_csv(path, dtype=str)
    lab.columns = [c.strip().lower() for c in lab.columns]
    if not {'path', 'label'} <= set(lab.columns):
        raise SystemExit('labels CSV needs the columns path,label (and optionally speaker)')
    v = lab.label.str.strip().str.lower()
    unknown = ~v.isin(GENUINE | FAKE)
    if unknown.any():
        raise SystemExit(f'unknown labels: {sorted(v[unknown].unique())[:5]} (use genuine or fake)')
    lab['_y'] = v.isin(FAKE).astype(int)
    if 'speaker' in lab:
        lab['_speaker'] = lab.speaker.fillna('').str.strip()
    return lab


def match_key(paths, key):
    if key == 'name':
        return paths.map(lambda p: os.path.basename(str(p)))
    return paths.map(lambda p: os.path.normpath(str(p)))


def join(d, lab, key):
    d, lab = d.copy(), lab.copy()
    d['_k'], lab['_k'] = match_key(d.path, key), match_key(lab.path, key)
    for name, t in (('scores', d), ('labels', lab)):
        if t._k.duplicated().any():
            raise SystemExit(f'duplicate {key} in {name}: {t._k[t._k.duplicated()].iloc[0]}')
    cols = ['_k', '_y'] + (['_speaker'] if '_speaker' in lab else [])
    m = d.merge(lab[cols], on='_k', how='inner')
    missing = len(lab) - len(m)
    if missing:
        print(f'{missing} labelled clip(s) have no score and are left out')
    return m.drop(columns=['_k'])
