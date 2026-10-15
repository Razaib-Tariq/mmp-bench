import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import liveness as lv

FEATS = {}


def run(args):
    seed, a = args
    ids = sorted(FEATS)
    test, cal, proj = lv.split_ids(ids, seed, a.n_test, a.n_cal)
    model = lv.fit(FEATS, proj, a.window, a.hop)
    emb = {p: [lv.embed(model, F) for F in FEATS[p]] for p in test + cal}
    tmpl = {p: lv.enroll(model, emb[p][0]) for p in test + cal}

    def streams(p):
        return lv.segments(emb[p][1], a.hop, a.skip, a.stream, a.n_streams)

    m = max(1, int(round(a.evidence / a.hop)))
    thr = lv.threshold(np.array([lv.zscore(E, tmpl[p]) for p in cal for E in streams(p)]), m, a.k, a.far)
    gen = np.array([lv.zscore(E, tmpl[p]) for p in test for E in streams(p)])
    imp = np.array([lv.zscore(E, tmpl[p]) for p in test for q in test if q != p for E in streams(q)])
    Rg, Ri = lv.roll_mean(gen, m), lv.roll_mean(imp, m)
    wg, wi = Rg[:, m - 1:].ravel(), Ri[:, m - 1:].ravel()
    auc = roc_auc_score(np.r_[np.zeros(len(wg)), np.ones(len(wi))], -np.r_[wg, wi])
    ji, jg = lv.first_flag_idx(Ri, thr, 1, a.k), lv.first_flag_idx(Rg, thr, 1, a.k)
    ttf = np.where(ji >= 0, a.window + ji * a.hop, np.nan)
    row = {'seed': seed, 'window_auc': float(auc), 'impostor_flagged_within_30s': float(np.mean(ttf <= a.deadline)),
           'impostor_flagged_by_end': float(np.mean(ji >= 0)), 'genuine_flagged': float(np.mean(jg >= 0)),
           'threshold': thr, 'n_genuine_streams': len(gen), 'n_impostor_streams': len(imp)}
    row = {k.replace('30s', f'{a.deadline:g}s'): v for k, v in row.items()}
    print(', '.join(f'{k} {v:.4f}' if isinstance(v, float) else f'{k} {v}' for k, v in row.items()), flush=True)
    return row


def main():
    global FEATS
    ap = argparse.ArgumentParser(description='Evaluate motion liveness on identity splits of the players.')
    ap.add_argument('--data_root', required=True, help='folder that contains players/<id>/<session>/vr-controllers.csv')
    ap.add_argument('--out', required=True, help='results file to write (.csv)')
    ap.add_argument('--seeds', default='0', help='comma-separated identity split seeds')
    ap.add_argument('--workers', type=int, default=1, help='splits run in parallel')
    ap.add_argument('--n_test', type=int, default=20, help='test players per split')
    ap.add_argument('--n_cal', type=int, default=10, help='calibration players per split')
    ap.add_argument('--window', type=float, default=8.0, help='window length in s')
    ap.add_argument('--hop', type=float, default=1.0, help='window hop in s')
    ap.add_argument('--evidence', type=float, default=60.0, help='longest evidence span in s')
    ap.add_argument('--k', type=int, default=3, help='consecutive hops below the threshold that raise a flag')
    ap.add_argument('--far', type=float, default=0.01, help='target share of calibration streams flagged')
    ap.add_argument('--skip', type=float, default=60.0, help='seconds of the second session skipped before the first stream')
    ap.add_argument('--stream', type=float, default=120.0, help='stream length in s')
    ap.add_argument('--n_streams', type=int, default=10, help='streams per player')
    ap.add_argument('--deadline', type=float, default=30.0, help='time limit in s of the early-flag share')
    a = ap.parse_args()
    files = lv.players(a.data_root)
    FEATS = {p: [lv.load_session(f) for f in files[p]] for p in sorted(files)}
    seeds = [int(s) for s in a.seeds.split(',')]
    if a.workers > 1 and len(seeds) > 1:
        with Pool(min(a.workers, len(seeds))) as pool:
            rows = pool.map(run, [(s, a) for s in seeds])
    else:
        rows = [run((s, a)) for s in seeds]
    df = pd.DataFrame(rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    if len(df) > 1:
        cols = [c for c in df.columns if c.startswith(('window', 'impostor', 'genuine'))]
        for c in cols:
            print(f'{c}: mean {df[c].mean():.4f}  sd {df[c].std():.4f}  min {df[c].min():.4f}  max {df[c].max():.4f}')
    print(f'-> {a.out}')


if __name__ == '__main__':
    main()
