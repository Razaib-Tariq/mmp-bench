import argparse

import fusion


def main():
    ap = argparse.ArgumentParser(description='Calibrate CMIR-A/V on genuine videos only: percentile references of word error '
                                             'and SyncNet confidence, and the fused-score threshold at a target false-positive rate.')
    ap.add_argument('scores', nargs='+', help='detect.py output(s) for genuine videos (jsonl; glob patterns allowed)')
    ap.add_argument('--out', required=True, help='calibration JSON to write')
    ap.add_argument('--fpr', type=float, default=0.05, help='target false-positive rate on genuine videos (default 0.05)')
    ap.add_argument('--labels', default=None, help='optional labels CSV (path,label); only clips labelled genuine are used')
    ap.add_argument('--key', choices=['path', 'name'], default='path', help='match labels to scores by full path or file name')
    a = ap.parse_args()
    if not 0 < a.fpr < 1:
        raise SystemExit('--fpr must be in (0, 1)')
    d = fusion.valid(fusion.read_jsonl(a.scores))
    if a.labels:
        d = fusion.join(d, fusion.read_labels(a.labels), a.key)
        d = d[d._y == 0].reset_index(drop=True)
    if len(d) == 0:
        raise SystemExit('no genuine clips')
    cal = fusion.calibrate(d, a.fpr)
    fusion.save_calibration(cal, a.out)
    lo, hi = cal['sync_median'] - cal['sync_half_width'], cal['sync_median'] + cal['sync_half_width']
    print(f"genuine clips: {cal['n_genuine']}")
    print(f"target FPR: {cal['target_fpr']:g}")
    print(f"fused threshold: {cal['threshold']:.6f}")
    print(f"approximately: flag if word error > {cal['word_error_bound']:.4f} "
          f"or SyncNet confidence outside [{lo:.4f}, {hi:.4f}]")
    print(f'written: {a.out}')


if __name__ == '__main__':
    main()
