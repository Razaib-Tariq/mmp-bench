import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

FFMPEG = 'ffmpeg'
FFPROBE = 'ffprobe'
SYNCNET_MODEL = None


def add_model_args(ap):
    ap.add_argument('--auto_avsr_dir', required=True, help='Auto-AVSR repository')
    ap.add_argument('--syncnet_dir', required=True, help='syncnet_python repository')
    ap.add_argument('--vsr_ckpt', default=None, help='lip-reading checkpoint (default <auto_avsr_dir>/weights/vsr_trlrs2lrs3vox2avsp_base.pth)')
    ap.add_argument('--syncnet_model', default=None, help='SyncNet weights (default <syncnet_dir>/data/syncnet_v2.model)')
    ap.add_argument('--ffmpeg', default='ffmpeg', help='ffmpeg binary (ffprobe is taken from the same folder)')
    ap.add_argument('--device', default='cuda', help='torch device')
    ap.add_argument('--tmp_dir', default=None, help='scratch folder (default: system temp)')


def set_ffmpeg(ffmpeg):
    global FFMPEG, FFPROBE
    FFMPEG = ffmpeg if os.sep in ffmpeg else (shutil.which(ffmpeg) or ffmpeg)
    d, b = os.path.split(FFMPEG)
    FFPROBE = os.path.join(d, b.replace('ffmpeg', 'ffprobe'))


def configure(a):
    global SYNCNET_MODEL
    set_ffmpeg(a.ffmpeg)
    sys.path.insert(0, str(Path(a.auto_avsr_dir)))
    sys.path.insert(0, str(Path(a.syncnet_dir)))
    SYNCNET_MODEL = a.syncnet_model or str(Path(a.syncnet_dir) / 'data' / 'syncnet_v2.model')
    return a.vsr_ckpt or str(Path(a.auto_avsr_dir) / 'weights' / 'vsr_trlrs2lrs3vox2avsp_base.pth')


def decode(path, tmp):
    w, h = map(int, subprocess.run(
        [FFPROBE, '-v', 'error', '-select_streams', 'v:0', '-show_entries',
         'stream=width,height', '-of', 'csv=p=0', path], capture_output=True, text=True).stdout.strip().split(',')[:2])
    raw = subprocess.run([FFMPEG, '-v', 'error', '-i', path, '-r', '25', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'],
                         capture_output=True).stdout
    frames = np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)
    wav = os.path.join(tmp, 'a.wav')
    subprocess.run([FFMPEG, '-v', 'error', '-y', '-i', path, '-vn', '-ac', '1', '-ar', '16000', '-acodec', 'pcm_s16le', wav],
                   check=True)
    from scipy.io import wavfile
    _, audio = wavfile.read(wav)
    return frames, audio, wav


class Scorer:
    def __init__(self, device, vsr_ckpt):
        import torch, whisper, mediapipe as mp
        from whisper.normalizers import EnglishTextNormalizer
        from lightning import ModelModule
        from datamodule.transforms import VideoTransform
        from preparation.detectors.mediapipe.video_process import VideoProcess
        from SyncNetInstance import SyncNetInstance
        self.torch, self.device = torch, device
        self.asr = whisper.load_model('large-v3', device='cpu').to(device)
        self.norm = EnglishTextNormalizer()
        args = argparse.Namespace(modality='video', ctc_weight=0.1)
        self.vsr = ModelModule(args)
        self.vsr.model.load_state_dict(torch.load(vsr_ckpt, map_location='cpu'))
        self.vsr.eval().to(device)
        self.vtf = VideoTransform(subset='test')
        self.vproc = VideoProcess(convert_gray=False)
        self.fd = mp.solutions.face_detection.FaceDetection(min_detection_confidence=0.5, model_selection=1)
        self.kp = mp.solutions.face_detection.FaceKeyPoint
        self.sync = SyncNetInstance(device=device)
        self.sync.loadParameters(SYNCNET_MODEL)
        self.sync.eval()

    def detect(self, frames):
        lms, boxes = [], []
        for f in frames:
            r = self.fd.process(f)
            if not r.detections:
                lms.append(None); boxes.append(None); continue
            ih, iw = f.shape[:2]
            best = max(r.detections, key=lambda d: d.location_data.relative_bounding_box.width)
            kp = best.location_data.relative_keypoints
            lms.append(np.array([[int(kp[self.kp(i).value].x * iw), int(kp[self.kp(i).value].y * ih)] for i in range(4)]))
            b = best.location_data.relative_bounding_box
            boxes.append((b.xmin * iw, b.ymin * ih, b.width * iw, b.height * ih))
        return lms, boxes

    def run_vsr(self, frames, lms):
        torch = self.torch
        v = self.vproc(frames, lms)
        if v is None:
            return None
        v = self.vtf(torch.tensor(v).permute(0, 3, 1, 2))
        with torch.no_grad():
            return self.vsr(v.to(self.device))

    def run_sync(self, frames, boxes, audio):
        import cv2, python_speech_features
        from scipy import signal
        torch = self.torch
        idx = [i for i, b in enumerate(boxes) if b is not None]
        if len(idx) < 0.5 * len(boxes) or len(boxes) < 12:
            return None, None
        xs = np.interp(range(len(boxes)), idx, [boxes[i][0] + boxes[i][2] / 2 for i in idx])
        ys = np.interp(range(len(boxes)), idx, [boxes[i][1] + boxes[i][3] / 2 for i in idx])
        ss = np.interp(range(len(boxes)), idx, [max(boxes[i][2], boxes[i][3]) / 2 for i in idx])
        xs, ys, ss = (signal.medfilt(a, kernel_size=13) for a in (xs, ys, ss))
        cs = 0.4
        crops = []
        for f, x, y, s in zip(frames, xs, ys, ss):
            bsi = int(s * (1 + 2 * cs))
            p = np.pad(f[:, :, ::-1], ((bsi, bsi), (bsi, bsi), (0, 0)), 'constant', constant_values=110)
            my, mx = y + bsi, x + bsi
            face = p[int(my - s):int(my + s * (1 + 2 * cs)), int(mx - s * (1 + cs)):int(mx + s * (1 + cs))]
            crops.append(cv2.resize(face, (224, 224)))
        im = np.stack(crops, axis=3)[None].transpose(0, 3, 4, 1, 2)
        imtv = torch.from_numpy(im.astype(np.float32))
        mfcc = np.stack([np.array(i) for i in zip(*python_speech_features.mfcc(audio, 16000))])
        cct = torch.from_numpy(mfcc[None, None].astype(np.float32))
        n = min(len(crops), len(audio) // 640) - 5
        if n < 10:
            return None, None
        imf, ccf = [], []
        with torch.no_grad():
            for i in range(0, n, 50):
                rng = range(i, min(n, i + 50))
                imf.append(getattr(self.sync, '__S__').forward_lip(
                    torch.cat([imtv[:, :, v:v + 5] for v in rng], 0).to(self.device)).cpu())
                ccf.append(getattr(self.sync, '__S__').forward_aud(
                    torch.cat([cct[:, :, :, v * 4:v * 4 + 20] for v in rng], 0).to(self.device)).cpu())
        imf, ccf = torch.cat(imf), torch.cat(ccf)
        vshift = 15
        ccp = torch.nn.functional.pad(ccf, (0, 0, vshift, vshift))
        d = torch.stack([torch.nn.functional.pairwise_distance(imf[[i]].repeat(2 * vshift + 1, 1), ccp[i:i + 2 * vshift + 1])
                         for i in range(len(imf))], 1)
        md = d.mean(1)
        mv, mi = md.min(0)
        return float(vshift - mi), float(md.median() - mv)

    def score(self, path, tmp):
        import jiwer
        frames, audio, wav = decode(path, tmp)
        rec = {'n_frames': int(len(frames)), 'dur': round(len(audio) / 16000, 3)}
        a = self.asr.transcribe(wav, language='en', temperature=0.0, condition_on_previous_text=False, fp16=True)
        rec['asr'] = a['text'].strip()
        lms, boxes = self.detect(frames)
        rec['face_frac'] = round(float(np.mean([l is not None for l in lms])), 3)
        rec['vsr'] = None
        if rec['face_frac'] > 0:
            try:
                rec['vsr'] = self.run_vsr(frames, lms)
            except Exception as e:
                rec['vsr_error'] = str(e)[-200:]
        ra, rv = self.norm(rec['asr']), self.norm(rec['vsr'] or '')
        rec['asr_n'], rec['vsr_n'] = ra, rv
        rec['n_asr_words'] = len(ra.split())
        rec['wer_gap'] = jiwer.wer(ra, rv) if ra.strip() and rv.strip() else (1.0 if ra.strip() else None)
        rec['sync_offset'], rec['sync_conf'] = self.run_sync(frames, boxes, audio)
        return rec
