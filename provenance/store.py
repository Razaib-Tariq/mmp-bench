import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor

import common as C
import lookup as L
from verify import safe_read


def main():
    ap = argparse.ArgumentParser(description='Build the fingerprint store (audio hashes and manifests) from a folder of signed originals.')
    ap.add_argument('--signed_dir', required=True, help='folder of signed originals (searched recursively)')
    ap.add_argument('--out', required=True, help='store folder to write')
    ap.add_argument('--negatives_dir', default=None,
                    help='optional folder of clips absent from the store; the threshold becomes min(cap, lowest negative bit-error rate)')
    ap.add_argument('--cap', type=float, default=L.CAP, help='bit-error threshold cap')
    ap.add_argument('--workers', type=int, default=8)
    C.add_tool_args(ap, trust=True)
    a = ap.parse_args()
    C.set_tools(a)
    files = C.media_files(a.signed_dir)
    if not files:
        raise SystemExit('no media files found')
    L.CAP = a.cap
    fps = L.fingerprints([p for _, p in files], a.workers)
    with ThreadPoolExecutor(a.workers) as ex:
        mans = list(ex.map(safe_read, [p for _, p in files]))
    keep = [i for i, f in enumerate(fps) if len(f) >= L.MIN_OV]
    skipped = [files[i][0] for i in range(len(files)) if i not in set(keep)]
    store_fps = {files[i][0]: fps[i] for i in keep}
    entries = {}
    for i in keep:
        m = mans[i]
        raw = subprocess.run([C.c2patool(), str(files[i][1])], capture_output=True, text=True).stdout.strip()
        entries[files[i][0]] = {'present': bool(m.get('present')), 'trusted': bool(m.get('trusted')),
                                'binding_valid': bool(m.get('binding_valid')), 'src_type': m.get('src_type'),
                                'claim': C.claim_of(m.get('src_type')) if m.get('present') else 'none',
                                'persona': bool(m.get('persona')), 'generator': m.get('generator'),
                                'manifest': json.loads(raw) if raw.startswith('{') else None}
    thr, neg_min = a.cap, None
    if a.negatives_dir:
        negs = C.media_files(a.negatives_dir)
        st = L.Store(store_fps)
        nf = [f for f in L.fingerprints([p for _, p in negs], a.workers) if st.fits(f)]
        if nf:
            thr, neg_min = L.calibrate(st, nf, a.workers)
    info = {'threshold': thr, 'cap': a.cap, 'negatives_min_ber': neg_min, 'n_entries': len(store_fps), 'skipped_short': skipped}
    L.save_store(a.out, store_fps, entries, info)
    n_unsigned = sum(not e['present'] for e in entries.values())
    print(f'store {a.out}: {len(store_fps)} entries ({n_unsigned} without manifest), threshold {thr:.4f}, skipped {len(skipped)}')


if __name__ == '__main__':
    main()
