import json
import subprocess
from pathlib import Path

SRC_CAPTURE = 'http://cv.iptc.org/newscodes/digitalsourcetype/digitalCapture'
SRC_AI = 'http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia'
PERSONA_LABEL = 'org.mmpbench.persona'
WM_THR = 0.5
MEDIA_EXT = {'.mp4', '.mov', '.m4v', '.mkv', '.webm', '.m4a', '.wav', '.mp3', '.aac', '.flac', '.ogg'}
AUDIO_EXT = {'.m4a', '.wav', '.mp3', '.aac', '.flac', '.ogg'}
CFG = {'ffmpeg': 'ffmpeg', 'c2patool': 'c2patool', 'trust_anchors': None}


def add_tool_args(ap, trust=False):
    ap.add_argument('--ffmpeg', default='ffmpeg', help='ffmpeg executable')
    ap.add_argument('--c2patool', default='c2patool', help='c2patool executable')
    if trust:
        ap.add_argument('--trust_anchors', required=True, help='PEM file of trusted root certificates')


def set_tools(a):
    CFG['ffmpeg'] = a.ffmpeg
    CFG['c2patool'] = a.c2patool
    if getattr(a, 'trust_anchors', None):
        CFG['trust_anchors'] = str(Path(a.trust_anchors).resolve())


def ffmpeg():
    return CFG.get('ffmpeg', 'ffmpeg')


def c2patool():
    return CFG.get('c2patool', 'c2patool')


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def ff(*args):
    r = run([ffmpeg(), '-v', 'error', '-y', *args])
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-800:])


def media_files(path):
    p = Path(path)
    if p.is_file():
        return [(p.name, p)]
    fs = sorted(q for q in p.rglob('*') if q.is_file() and q.suffix.lower() in MEDIA_EXT)
    return [(q.relative_to(p).as_posix(), q) for q in fs]


def claim_of(src_type):
    s = str(src_type or '')
    if s.endswith('digitalCapture'):
        return 'capture'
    if s.endswith('trainedAlgorithmicMedia'):
        return 'ai'
    return 'other' if s else 'none'


def write_records(rows, out):
    if out is None:
        print(json.dumps(rows, indent=1))
        return
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix.lower() == '.csv':
        import pandas as pd
        pd.DataFrame(rows).to_csv(out, index=False)
    else:
        out.write_text(json.dumps(rows, indent=1))


def read_records(path):
    import pandas as pd
    p = Path(path)
    if p.suffix.lower() == '.csv':
        return pd.read_csv(p, keep_default_na=False, na_values=[''])
    return pd.DataFrame(json.loads(p.read_text()))
