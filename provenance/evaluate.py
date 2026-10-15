import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import common as C


def boot_clusters(df, col, unit, B, rng):
    g = df.groupby(unit)[col].agg(['sum', 'count'])
    s, c = g['sum'].values, g['count'].values
    idx = rng.integers(0, len(g), (B, len(g)))
    return np.percentile(s[idx].sum(1) / c[idx].sum(1) * 100, [2.5, 97.5])


def rates(d, B, seed):
    pos, neg = d[d.clash], d[~d.clash]
    out = {'n_clash_items': int(len(pos)), 'n_consistent_items': int(len(neg)),
           'clash_detected': int(pos.flag.sum()),
           'clash_detection_rate_pct': 100.0 * float(pos.flag.mean()) if len(pos) else None,
           'false_clashes': int(neg.flag.sum()),
           'false_clash_rate_pct': 100.0 * float(neg.flag.mean()) if len(neg) else None}
    if B and 'speaker' in d:
        rng = np.random.default_rng(seed)
        for name, sub in (('clash_detection', pos), ('false_clash', neg)):
            if len(sub) and sub.speaker.notna().all():
                lo, hi = boot_clusters(sub.assign(f=sub.flag.astype(float)), 'f', 'speaker', B, rng)
                out[f'{name}_speaker_ci_pct'] = [round(float(lo), 2), round(float(hi), 2)]
                out[f'{name}_n_speakers'] = int(sub.speaker.nunique())
    return out


def main():
    ap = argparse.ArgumentParser(description='Clash detection rate and false clashes of verify.py outputs against labels.')
    ap.add_argument('--pred', required=True, nargs='+', help='verify.py outputs (.json or .csv)')
    ap.add_argument('--labels', required=True, help='CSV with columns file, clash (1 = falsely claims capture) and optional speaker')
    ap.add_argument('--by', default=None, help='labels column to also report per value, e.g. condition')
    ap.add_argument('--bootstrap', type=int, default=0, help='speaker-level bootstrap resamples (0: none)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default=None, help='JSON report (default: stdout only)')
    a = ap.parse_args()
    pred = pd.concat([C.read_records(p) for p in a.pred], ignore_index=True)
    assert not pred.file.duplicated().any(), 'duplicate file names across --pred'
    lab = pd.read_csv(a.labels)
    lab['clash'] = lab.clash.astype(str).str.lower().isin(['1', 'true', 'yes', 'clash'])
    d = lab.merge(pred[['file', 'verdict']], on='file', how='left')
    missing = int(d.verdict.isna().sum())
    d = d[d.verdict.notna()].copy()
    d['flag'] = d.verdict == 'integrity_clash'
    rep = {'n_labels': int(len(lab)), 'missing_predictions': missing, 'all': rates(d, a.bootstrap, a.seed)}
    if a.by:
        rep['by_' + a.by] = {str(k): rates(g, a.bootstrap, a.seed) for k, g in d.groupby(a.by)}
    rep['verdict_counts'] = {str(k): int(v) for k, v in d.verdict.value_counts().items()}
    s = json.dumps(rep, indent=1)
    print(s)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(s)


if __name__ == '__main__':
    main()
