import argparse
import json
from pathlib import Path

import numpy as np

import liveness as lv


def main():
    ap = argparse.ArgumentParser(description='Set the stream threshold at a target false-alarm rate on genuine streams of calibration players.')
    ap.add_argument('--model', required=True, help='model file from train.py')
    ap.add_argument('--data_root', required=True, help='folder that contains players/<id>/<session>/vr-controllers.csv')
    ap.add_argument('--out', required=True, help='threshold file to write (.json)')
    ap.add_argument('--players', default='', help='comma-separated calibration player ids (default: every player with two sessions not used by the model)')
    ap.add_argument('--split_seed', type=int, default=None, help='use the calibration players of this identity split')
    ap.add_argument('--n_test', type=int, default=20, help='test players per split')
    ap.add_argument('--n_cal', type=int, default=10, help='calibration players per split')
    ap.add_argument('--far', type=float, default=0.01, help='target share of genuine streams flagged')
    ap.add_argument('--k', type=int, default=3, help='consecutive hops below the threshold that raise a flag')
    ap.add_argument('--evidence', type=float, default=60.0, help='longest evidence span in s (mean over the last windows)')
    ap.add_argument('--skip', type=float, default=60.0, help='seconds of the second session skipped before the first stream')
    ap.add_argument('--stream', type=float, default=120.0, help='stream length in s')
    ap.add_argument('--n_streams', type=int, default=10, help='streams per player')
    a = ap.parse_args()
    model = lv.load_model(a.model)
    files = lv.players(a.data_root)
    if a.split_seed is None and not a.players:
        files = {p: f for p, f in files.items() if p not in set(model['players'])}
    ids = lv.select(files, a.players, a.split_seed, 'calibration', a.n_test, a.n_cal)
    hop = model['hop_s']
    Z = []
    for p in ids:
        E0, E1 = (lv.embed(model, lv.load_session(f)) for f in files[p])
        t = lv.enroll(model, E0)
        Z += [lv.zscore(E, t) for E in lv.segments(E1, hop, a.skip, a.stream, a.n_streams)]
    if not Z:
        raise SystemExit('no calibration stream')
    Z = np.array(Z)
    m = max(1, int(round(a.evidence / hop)))
    thr = lv.threshold(Z, m, a.k, a.far)
    flagged = float(np.mean(lv.first_flag_idx(lv.roll_mean(Z, m), thr, 1, a.k) >= 0))
    out = {'threshold': thr, 'far_target': a.far, 'k': a.k, 'evidence_s': a.evidence, 'window_s': model['window_s'],
           'hop_s': hop, 'stream_s': a.stream, 'n_streams': len(Z), 'streams_flagged': flagged, 'players': ids}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(f'threshold {thr:.6f}  streams {len(Z)}  flagged {flagged:.3f}  -> {a.out}')


if __name__ == '__main__':
    main()
