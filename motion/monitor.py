import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import liveness as lv


def main():
    ap = argparse.ArgumentParser(description='Score a session for a claimed user over time and report when it is flagged.')
    ap.add_argument('--model', required=True, help='model file from train.py')
    ap.add_argument('--template', required=True, help='template of the claimed user from enroll.py')
    ap.add_argument('--threshold', required=True, help='threshold file from calibrate.py')
    ap.add_argument('--session', required=True, help='motion file to score (vr-controllers.csv)')
    ap.add_argument('--out', required=True, help='score trace to write (.csv)')
    ap.add_argument('--start', type=float, default=0.0, help='seconds of the session skipped before scoring')
    ap.add_argument('--length', type=float, default=0.0, help='seconds to score (0: to the end of the session)')
    a = ap.parse_args()
    model = lv.load_model(a.model)
    t = lv.load_template(a.template)
    c = json.loads(Path(a.threshold).read_text())
    w, hop = model['window_s'], model['hop_s']
    if (t['window_s'], t['hop_s']) != (w, hop) or (c['window_s'], c['hop_s']) != (w, hop):
        raise SystemExit('model, template and threshold use different windows')
    E = lv.embed(model, lv.load_session(a.session))
    first = int(a.start / hop)
    E = E[first:first + int(a.length / hop)] if a.length > 0 else E[first:]
    if len(E) == 0:
        raise SystemExit('no complete window in the scored span')
    m = max(1, int(round(c['evidence_s'] / hop)))
    s = lv.zscore(E, t)
    R = lv.roll_mean(s[None], m)
    j = int(lv.first_flag_idx(R, c['threshold'], 1, c['k'])[0])
    R = R[0]
    ts = w + np.arange(len(E)) * hop
    flag = np.zeros(len(E), int)
    if j >= 0:
        flag[j] = 1
    pd.DataFrame({'t_s': ts, 'window_score': s, 'evidence_score': R, 'below': (R < c['threshold']).astype(int),
                  'flag': flag}).to_csv(a.out, index=False, float_format='%.6f')
    when = f'{ts[j]:g}' if j >= 0 else 'none'
    print(f'user {t["user"]}  threshold {c["threshold"]:.6f}  windows {len(E)}  flag_s {when}  -> {a.out}')


if __name__ == '__main__':
    main()
