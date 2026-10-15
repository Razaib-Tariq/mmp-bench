import argparse
import json
import tempfile
from pathlib import Path

import common as C
from watermark import make_master


def manifest(path, src_type, title, persona, cert, key, generator):
    assertions = [{'label': 'c2pa.actions', 'data': {'actions': [{'action': 'c2pa.created', 'digitalSourceType': src_type}]}}]
    if persona is not None:
        assertions.append({'label': C.PERSONA_LABEL, 'data': persona})
    m = {
        'alg': 'es256',
        'private_key': key,
        'sign_cert': cert,
        'claim_generator_info': [{'name': generator, 'version': '0.1'}],
        'title': title,
        'assertions': assertions,
    }
    Path(path).write_text(json.dumps(m))


def load_persona(path):
    d = json.loads(Path(path).read_text())
    if 'data' in d and d.get('label', C.PERSONA_LABEL) == C.PERSONA_LABEL:
        d = d['data']
    missing = [k for k in ('prov:entity', 'prov:activity', 'prov:agent') if k not in d]
    if missing:
        raise ValueError(f'persona assertion lacks {missing}')
    return d


def sign(src, out, claim, cert, key, persona=None, watermark=False, device='cpu', generator='mmp-bench', title=None):
    src, out = Path(src), Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    src_type = C.SRC_AI if claim == 'ai' else C.SRC_CAPTURE
    with tempfile.TemporaryDirectory() as tmp:
        master = make_master(src, tmp, device) if watermark else src
        mj = Path(tmp) / 'manifest.json'
        manifest(mj, src_type, title or src.name, persona, str(Path(cert).resolve()), str(Path(key).resolve()), generator)
        r = C.run([C.c2patool(), str(master), '-m', str(mj), '-o', str(out), '-f'])
        if r.returncode != 0:
            raise RuntimeError(r.stderr[-500:])
    return out


def main():
    ap = argparse.ArgumentParser(description='Sign a media file with a C2PA manifest that declares camera capture or AI generation.')
    ap.add_argument('--input', required=True, help='media file to sign')
    ap.add_argument('--out', required=True, help='signed output file (same container as the input)')
    ap.add_argument('--claim', required=True, choices=['capture', 'ai'], help='declared digital source type')
    ap.add_argument('--cert', required=True, help='signing certificate chain (PEM, leaf first)')
    ap.add_argument('--key', required=True, help='signing private key (PEM, PKCS#8)')
    ap.add_argument('--persona', default=None, help='persona assertion JSON (schema/persona_provenance_schema.json)')
    ap.add_argument('--watermark', action='store_true', help='embed an AudioSeal watermark before signing')
    ap.add_argument('--device', default='cpu', help='device for watermark embedding')
    ap.add_argument('--generator', default='mmp-bench', help='claim generator name written into the manifest')
    ap.add_argument('--title', default=None, help='manifest title (default: input file name)')
    C.add_tool_args(ap)
    a = ap.parse_args()
    C.set_tools(a)
    persona = load_persona(a.persona) if a.persona else None
    o = sign(a.input, a.out, a.claim, a.cert, a.key, persona, a.watermark, a.device, a.generator, a.title)
    print(o)


if __name__ == '__main__':
    main()
