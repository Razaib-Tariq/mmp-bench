import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import common as C

MIN_OV_FRAC, MIN_OV, CAP = 0.5, 64, 0.35
NFFT = 1 << 15
_S = {}


def fp(path):
    raw = subprocess.run([C.ffmpeg(), '-v', 'error', '-i', str(path), '-vn', '-ac', '1', '-ar', '5000', '-f', 's16le', '-'],
                         capture_output=True).stdout
    x = np.frombuffer(raw, np.int16).astype(np.float32)
    n, hop = 2048, 58
    if len(x) < n + hop * 8:
        return np.zeros(0, np.uint32)
    frames = np.lib.stride_tricks.sliding_window_view(x, n)[::hop] * np.hanning(n)
    spec = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    freqs = np.fft.rfftfreq(n, 1 / 5000)
    edges = np.geomspace(300, 2000, 34)
    E = np.stack([spec[:, (freqs >= edges[i]) & (freqs < edges[i + 1])].sum(1) for i in range(33)], 1)
    D = (E[1:, :-1] - E[1:, 1:]) - (E[:-1, :-1] - E[:-1, 1:])
    bits = (D > 0).astype(np.uint64)
    w = (1 << np.arange(31, -1, -1)).astype(np.uint64)
    return (bits @ w).astype(np.uint32)


def fingerprints(paths, workers):
    with ProcessPoolExecutor(workers) as ex:
        return list(ex.map(fp, paths))


def planes(f):
    return ((f[:, None] >> np.arange(31, -1, -1, dtype=np.uint32)) & 1).astype(np.float32).T * 2 - 1


def best_ber(q):
    keys, S, lens = _S['keys'], _S['S'], _S['lens']
    Lq = len(q)
    assert Lq + max(_S['lens']) <= NFFT, 'query too long for the FFT length'
    if Lq < MIN_OV:
        return [(1.0, 0)] * len(keys)
    Q = np.fft.rfft(planes(q), NFFT, axis=1)
    out = []
    for i in range(0, len(keys), 64):
        Cc = np.fft.irfft(np.einsum('pf,kpf->kf', np.conj(Q), S[i:i + 64]), NFFT, axis=1)
        for j in range(Cc.shape[0]):
            Ls = lens[i + j]
            k = np.arange(-(Lq - 1), Ls)
            n = np.minimum(Lq, Ls - k) - np.maximum(0, -k)
            c = Cc[j, k % NFFT]
            ok = n >= max(MIN_OV, MIN_OV_FRAC * min(Lq, Ls))
            if not ok.any():
                out.append((1.0, 0))
                continue
            e = (1 - c[ok] / (32.0 * n[ok])) / 2
            a = int(np.argmin(e))
            out.append((float(e[a]), int(n[ok][a])))
    return out


class Store:
    def __init__(self, fps, thr=None):
        global NFFT
        self.keys = list(fps)
        _S['keys'] = self.keys
        _S['lens'] = [len(fps[k]) for k in self.keys]
        NFFT = 1 << int(np.ceil(np.log2(3 * max(_S['lens']) + 1)))
        _S['S'] = np.stack([np.fft.rfft(planes(fps[k]), NFFT, axis=1).astype(np.complex64) for k in self.keys])
        self.thr = thr

    def scores(self, qs, workers=32):
        with ProcessPoolExecutor(workers) as ex:
            return list(ex.map(best_ber, qs, chunksize=4))

    def decide(self, sc):
        b = int(np.argmin([e for e, _ in sc]))
        e, n = sc[b]
        return (self.keys[b] if e < self.thr else None), e, n

    def fits(self, q):
        return len(q) + max(_S['lens']) <= NFFT


def calibrate(store, neg_fps, workers):
    best = [min(e for e, _ in s) for s in store.scores(neg_fps, workers)]
    return min(CAP, float(np.min(best)) - 1e-6), float(np.min(best))


def save_store(path, fps, entries, info):
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    keys = list(fps)
    np.savez_compressed(out / 'fingerprints.npz', **{f'f{i}': fps[k] for i, k in enumerate(keys)})
    (out / 'store.json').write_text(json.dumps({**info, 'keys': keys, 'entries': entries}, indent=1))


def load_store(path):
    p = Path(path)
    d = json.loads((p / 'store.json').read_text())
    z = np.load(p / 'fingerprints.npz', allow_pickle=False)
    fps = {k: z[f'f{i}'] for i, k in enumerate(d['keys'])}
    return fps, d
