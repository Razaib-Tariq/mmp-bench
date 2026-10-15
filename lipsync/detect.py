import argparse
import json
import os
import shutil
import tempfile
import time
import traceback
from pathlib import Path

import pandas as pd

import fusion
import models

VIDEO_EXT = {'.mp4', '.mov', '.mkv', '.avi', '.webm', '.m4v'}


def collect(inputs, list_file):
    items = list(inputs)
    if list_file:
        items += [l.strip() for l in open(list_file) if l.strip()]
    out = []
    for it in items:
        p = Path(it)
        if p.is_dir():
            out += [str(q) for q in sorted(p.rglob('*')) if q.is_file() and q.suffix.lower() in VIDEO_EXT]
        elif p.is_file():
            out.append(str(p))
        else:
            raise SystemExit(f'not found: {it}')
    seen = set()
    return [x for x in out if not (x in seen or seen.add(x))]


def fmt(v, spec):
    return '-' if v is None or v != v else format(v, spec)


def main():
    ap = argparse.ArgumentParser(description='Score videos with the CMIR-A/V lip-sync detector: speech transcript (Whisper) '
                                             'against lip-reading transcript (Auto-AVSR), and SyncNet audio-visual confidence.')
    ap.add_argument('inputs', nargs='*', help='video files and/or folders (searched recursively)')
    ap.add_argument('--list', default=None, help='text file with one video path per line')
    ap.add_argument('--out', required=True, help='output jsonl, one record per clip (appended; clips already in it are skipped)')
    ap.add_argument('--calibration', '--threshold', dest='calibration', default=None,
                    help='calibration JSON from calibrate.py; adds percentile scores, the fused score and the flag')
    models.add_model_args(ap)
    a = ap.parse_args()
    videos = collect(a.inputs, a.list)
    if not videos:
        raise SystemExit('no videos given')
    cal = fusion.load_calibration(a.calibration) if a.calibration else None
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {json.loads(l)['path'] for l in open(out) if l.strip()}
    todo = [v for v in videos if v not in done]
    print(f'{len(videos)} video(s), {len(todo)} to score', flush=True)
    if not todo:
        return
    vsr_ckpt = models.configure(a)
    sc = models.Scorer(a.device, vsr_ckpt)
    tmp = tempfile.mkdtemp(prefix='cmir_', dir=a.tmp_dir)
    print('\t'.join(['word_error', 'sync_conf', 'fused', 'flagged', 'path']), flush=True)
    t0 = time.time()
    try:
        with open(out, 'a') as f:
            for v in todo:
                rec = {'path': v}
                try:
                    rec.update(sc.score(v, tmp))
                except Exception:
                    rec['error'] = traceback.format_exc()[-400:]
                if cal is not None and 'error' not in rec:
                    r = fusion.apply(pd.DataFrame([rec]), cal).iloc[0]
                    rec['p_wer'], rec['p_sync'], rec['fused'] = float(r.p_wer), float(r.p_sync), float(r.fused)
                    rec['threshold'] = cal['threshold']
                    rec['flagged'] = 'yes' if rec['fused'] > cal['threshold'] else 'no'
                f.write(json.dumps(rec) + '\n'); f.flush()
                if 'error' in rec:
                    print(f'error\t{v}\t{rec["error"].strip().splitlines()[-1]}', flush=True)
                else:
                    print('\t'.join([fmt(rec.get('wer_gap'), '.3f'), fmt(rec.get('sync_conf'), '.3f'),
                                     fmt(rec.get('fused'), '.4f'), rec.get('flagged', '-'), v]), flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f'scored {len(todo)} clip(s) in {time.time() - t0:.1f} s -> {out}', flush=True)


if __name__ == '__main__':
    main()
