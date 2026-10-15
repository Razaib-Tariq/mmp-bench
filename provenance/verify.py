import argparse
import json
import math
from concurrent.futures import ThreadPoolExecutor

import common as C


def c2pa_read(path):
    r = C.run([C.c2patool(), str(path), 'trust', '--trust_anchors', C.CFG['trust_anchors']])
    out = r.stdout.strip()
    if not out.startswith('{'):
        return {'present': False, 'raw_error': (r.stderr or r.stdout)[-300:]}
    d = json.loads(out)
    vr = d.get('validation_results', {}).get('activeManifest', {})
    succ = {x['code'] for x in vr.get('success', [])}
    fail = {x['code'] for x in vr.get('failure', [])}
    act = d['manifests'][d['active_manifest']]
    actions, src_type, persona = [], None, None
    for a in act.get('assertions', []):
        if a['label'].startswith('c2pa.actions'):
            for x in a['data'].get('actions', []):
                actions.append(x.get('action'))
                src_type = src_type or x.get('digitalSourceType')
        if a['label'] == C.PERSONA_LABEL:
            persona = a['data']
    ingredients = act.get('ingredients', [])
    parent_ok = any(i.get('relationship') == 'parentOf' and i.get('active_manifest') for i in ingredients)
    parent_fail = any(i.get('relationship') == 'parentOf' and
                      any(v.get('code', '').endswith('mismatch') for v in (i.get('validation_status') or []))
                      for i in ingredients)
    if parent_ok and (src_type is None or persona is None):
        for i in ingredients:
            pm = d['manifests'].get(i.get('active_manifest', ''), {})
            for a in pm.get('assertions', []):
                if a['label'].startswith('c2pa.actions'):
                    for x in a['data'].get('actions', []):
                        src_type = src_type or x.get('digitalSourceType')
                if a['label'] == C.PERSONA_LABEL:
                    persona = persona or a['data']
    return {
        'present': True,
        'state': d.get('validation_state'),
        'sig_valid': 'claimSignature.validated' in succ and not any(f.startswith('claimSignature') for f in fail),
        'binding_valid': any(c.endswith('Hash.match') or c == 'assertion.dataHash.match' for c in succ)
                         and not any(f.endswith('Hash.mismatch') for f in fail),
        'trusted': 'signingCredential.trusted' in succ,
        'failures': sorted(fail),
        'actions': actions,
        'src_type': src_type,
        'persona': persona is not None,
        'generator': (act.get('claim_generator_info') or [{}])[0].get('name'),
        'parent_ok': parent_ok and not parent_fail,
        'n_manifests': len(d.get('manifests', {})),
    }


def safe_read(path):
    try:
        return c2pa_read(path)
    except Exception as e:
        return {'present': False, 'raw_error': str(e)[-300:]}


def trusted_claim(m):
    return bool(m.get('present') and m.get('binding_valid') and m.get('trusted'))


def needs_lookup(m):
    return not (trusted_claim(m) and C.claim_of(m.get('src_type')) in ('capture', 'ai'))


def verdict(m, wm_prob, lookup_claim=None, wm_thr=C.WM_THR):
    wm = wm_prob is not None and not (isinstance(wm_prob, float) and math.isnan(wm_prob)) and wm_prob > wm_thr
    att = C.claim_of(m.get('src_type')) if m.get('present') else 'none'
    if not needs_lookup(m):
        claim, basis = att, 'manifest'
    elif lookup_claim is not None:
        claim, basis = lookup_claim, 'lookup'
    else:
        claim, basis = 'none', 'none'
    if claim == 'capture' and wm:
        return 'integrity_clash', basis
    if basis == 'lookup' and claim == 'ai' and att == 'capture':
        return 'integrity_clash', basis
    if claim == 'capture':
        return 'trusted_origin', basis
    if claim == 'ai':
        return 'ai_labeled', basis
    if wm:
        return 'ai_labeled', 'watermark'
    return 'unknown', 'none'


def lookup_files(store_dir, paths, threshold, workers):
    import lookup as L
    fps, info = L.load_store(store_dir)
    st = L.Store(fps, info['threshold'] if threshold is None else threshold)
    qs = L.fingerprints(paths, workers)
    ok = [i for i, q in enumerate(qs) if st.fits(q)]
    res = [{'lookup_error': 'query longer than the store supports'} for _ in qs]
    for i, sc in zip(ok, st.scores([qs[i] for i in ok], workers) if ok else []):
        k, e, n = st.decide(sc)
        res[i] = {'lookup_key': k, 'lookup_ber': e, 'lookup_overlap': n,
                  'lookup_claim': C.claim_of(info['entries'][k].get('src_type')) if k is not None else None}
    return res, st.thr


def main():
    ap = argparse.ArgumentParser(description='Cross-layer provenance verdict for a media file or a folder of files.')
    ap.add_argument('--input', required=True, help='media file or folder (searched recursively)')
    ap.add_argument('--store', default=None, help='fingerprint store folder from store.py (enables the lookup)')
    ap.add_argument('--out', default=None, help='output file, .json or .csv (default: JSON to stdout)')
    ap.add_argument('--wm_threshold', type=float, default=C.WM_THR, help='AudioSeal detection threshold')
    ap.add_argument('--threshold', type=float, default=None, help='lookup bit-error threshold (default: the store value)')
    ap.add_argument('--device', default='cpu', help='device for watermark detection')
    ap.add_argument('--workers', type=int, default=8)
    C.add_tool_args(ap, trust=True)
    a = ap.parse_args()
    C.set_tools(a)
    from watermark import detect_watermarks
    files = C.media_files(a.input)
    if not files:
        raise SystemExit('no media files found')
    with ThreadPoolExecutor(a.workers) as ex:
        mans = list(ex.map(safe_read, [p for _, p in files]))
    probs = detect_watermarks([p for _, p in files], a.device)
    look = [{} for _ in files]
    idx = [i for i, m in enumerate(mans) if needs_lookup(m)]
    thr = None
    if a.store and idx:
        res, thr = lookup_files(a.store, [files[i][1] for i in idx], a.threshold, a.workers)
        for i, r in zip(idx, res):
            look[i] = r
    rows = []
    for (name, _), m, p, lk in zip(files, mans, probs, look):
        v, basis = verdict(m, p, lk.get('lookup_claim'), a.wm_threshold)
        rows.append({'file': name, 'verdict': v, 'basis': basis,
                     'manifest_present': bool(m.get('present')), 'binding_valid': bool(m.get('binding_valid')),
                     'trusted': bool(m.get('trusted')), 'claim': C.claim_of(m.get('src_type')) if m.get('present') else 'none',
                     'persona': bool(m.get('persona')), 'validation_state': m.get('state'),
                     'wm_prob': None if p != p else round(p, 6), 'watermark': bool(p == p and p > a.wm_threshold),
                     'lookup_key': lk.get('lookup_key'), 'lookup_claim': lk.get('lookup_claim'),
                     'lookup_ber': lk.get('lookup_ber'), 'lookup_overlap': lk.get('lookup_overlap'),
                     'lookup_threshold': thr if a.store and needs_lookup(m) else None,
                     'error': lk.get('lookup_error')})
    C.write_records(rows, a.out)
    if a.out:
        from collections import Counter
        print(dict(Counter(r['verdict'] for r in rows)), '->', a.out)


if __name__ == '__main__':
    main()
