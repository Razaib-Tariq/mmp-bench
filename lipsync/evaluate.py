import argparse
import json

import numpy as np
from sklearn.metrics import roc_auc_score

import fusion


def metrics(y, s, thr):
    pos, neg = s[y == 1], s[y == 0]
    auc = roc_auc_score(y, s) if len(pos) and len(neg) else np.nan
    tpr = float((pos > thr).mean()) if len(pos) else np.nan
    fpr = float((neg > thr).mean()) if len(neg) else np.nan
    return {'auc': float(auc), 'tpr': tpr, 'fpr': fpr}


def main():
    ap = argparse.ArgumentParser(description='Clip-level AUC, TPR and FPR of CMIR-A/V at a calibrated threshold, '
                                             'with an optional speaker-level bootstrap interval.')
    ap.add_argument('scores', nargs='+', help='detect.py output(s) (jsonl; glob patterns allowed)')
    ap.add_argument('--labels', required=True, help='CSV with columns path,label (genuine/fake) and optionally speaker')
    ap.add_argument('--calibration', '--threshold', dest='calibration', required=True, help='calibration JSON from calibrate.py')
    ap.add_argument('--key', choices=['path', 'name'], default='path', help='match labels to scores by full path or file name')
    ap.add_argument('--bootstrap', type=int, default=0, help='speaker-level bootstrap replicates (0 = off; needs a speaker column)')
    ap.add_argument('--seed', type=int, default=0, help='bootstrap seed')
    ap.add_argument('--out', default=None, help='optional JSON with the results')
    a = ap.parse_args()
    cal = fusion.load_calibration(a.calibration)
    d = fusion.valid(fusion.read_jsonl(a.scores))
    d = fusion.join(d, fusion.read_labels(a.labels), a.key)
    d = fusion.apply(d, cal)
    y, s, thr = d._y.values, d.fused.values, cal['threshold']
    res = {'n_genuine': int((y == 0).sum()), 'n_fake': int((y == 1).sum()),
           'threshold': thr, 'target_fpr': cal['target_fpr'], **metrics(y, s, thr)}
    if a.bootstrap:
        if '_speaker' not in d:
            raise SystemExit('--bootstrap needs a speaker column in the labels CSV')
        spk = d._speaker.values
        if (spk == '').any():
            raise SystemExit('--bootstrap needs a speaker id for every labelled clip')
        ids = np.array(sorted(set(spk), key=lambda x: (0, int(x), '') if x.isdigit() else (1, 0, x)), dtype=object)
        rows_of = {i: np.flatnonzero(spk == i) for i in ids}
        rng = np.random.default_rng(a.seed)
        bs = []
        for _ in range(a.bootstrap):
            draw = rng.choice(ids, len(ids), replace=True)
            ix = np.concatenate([rows_of[i] for i in draw])
            bs.append(metrics(y[ix], s[ix], thr))
        for k in ('auc', 'tpr', 'fpr'):
            v = np.array([b[k] for b in bs])
            res[f'{k}_lo'], res[f'{k}_hi'] = (float(q) for q in np.nanquantile(v, [0.025, 0.975]))
        res['bootstrap'], res['n_speakers'] = a.bootstrap, int(len(ids))
    print(f"clips: {res['n_genuine']} genuine, {res['n_fake']} fake; "
          f"threshold {thr:.6f} (target FPR {cal['target_fpr']:g})")
    for k, name, scale, spec in (('auc', 'AUC', 1, '.4f'), ('tpr', 'TPR', 100, '.2f'), ('fpr', 'FPR', 100, '.2f')):
        line = f'{name}: {scale * res[k]:{spec}}'
        if f'{k}_lo' in res:
            line += f" [{scale * res[f'{k}_lo']:{spec}}, {scale * res[f'{k}_hi']:{spec}}]"
        print(line + ('%' if scale == 100 else ''))
    if 'bootstrap' in res:
        print(f"95% intervals: {res['bootstrap']} speaker-level bootstrap replicates over {res['n_speakers']} speakers")
    if a.out:
        with open(a.out, 'w') as f:
            json.dump(res, f, indent=1)


if __name__ == '__main__':
    main()
