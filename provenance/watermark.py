import tempfile
from pathlib import Path

import common as C


def make_master(src, work, device, watermark=True):
    import soundfile as sf
    import torch
    from audioseal import AudioSeal
    d = Path(work)
    d.mkdir(parents=True, exist_ok=True)
    wav = d / 'master.wav'
    C.ff('-i', str(src), '-vn', '-ac', '1', '-ar', '16000', str(wav))
    if watermark:
        gen = AudioSeal.load_generator('audioseal_wm_16bits').to(device)
        x, sr = sf.read(wav, dtype='float32')
        xt = torch.tensor(x, device=device)[None, None]
        with torch.no_grad():
            y = (xt + gen.get_watermark(xt, sr)).clamp(-1, 1)
        sf.write(wav, y[0, 0].cpu().numpy(), sr)
    if Path(src).suffix.lower() in C.AUDIO_EXT:
        m = d / 'master.m4a'
        C.ff('-i', str(wav), '-c:a', 'aac', '-b:a', '128k', str(m))
    else:
        m = d / 'master.mp4'
        C.ff('-i', str(src), '-i', str(wav), '-map', '0:v:0', '-map', '1:a:0', '-c:v', 'copy',
             '-c:a', 'aac', '-b:a', '128k', '-shortest', str(m))
    return m


def detect_watermarks(paths, device='cpu'):
    import soundfile as sf
    import torch
    from audioseal import AudioSeal
    det = AudioSeal.load_detector('audioseal_detector_16bits').to(device)
    probs = []
    with tempfile.TemporaryDirectory() as tmp:
        for i, o in enumerate(paths):
            wav = str(Path(tmp) / f'{i}.det.wav')
            try:
                C.ff('-i', str(o), '-vn', '-ac', '1', '-ar', '16000', wav)
                x, sr = sf.read(wav, dtype='float32')
                with torch.no_grad():
                    p, _ = det.detect_watermark(torch.tensor(x, device=device)[None, None], sr)
                probs.append(float(p))
            except Exception:
                probs.append(float('nan'))
    return probs
