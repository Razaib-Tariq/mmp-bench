# Lip-sync deepfake detector

Flags talking-head videos whose lips do not say what the audio says. It compares a lip-reading transcript with a
speech transcript and adds lip-synchrony confidence. The threshold is set on genuine videos only, so no fakes are
needed to calibrate it.

## Install

```bash
pip install torch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
git clone https://github.com/mpc001/auto_avsr && git -C auto_avsr checkout 182b628
git clone https://github.com/joonson/syncnet_python && git -C syncnet_python checkout 907c0b5
```

Place `vsr_trlrs2lrs3vox2avsp_base.pth` (Auto-AVSR model zoo) in `auto_avsr/weights/` and run
`(cd syncnet_python && bash download_model.sh)`. Whisper large-v3 downloads on first use. ffmpeg must be on `PATH`.

## Data

Any talking-head video with English speech. Example data: DeepSpeak v2
(https://huggingface.co/datasets/faridlab/deepspeak_v2, gated: accept the terms, then
`pip install -U huggingface_hub && hf auth login` and
`hf download faridlab/deepspeak_v2 --repo-type dataset --local-dir deepspeak_v2`).

## Usage

```bash
M="--auto_avsr_dir auto_avsr --syncnet_dir syncnet_python"
python detect.py videos/ --out scores.jsonl --calibration calibration/deepspeak_v2_train_genuine.json $M
python detect.py genuine_videos/ --out genuine_scores.jsonl $M
python calibrate.py genuine_scores.jsonl --fpr 0.05 --out my_calibration.json
python evaluate.py scores.jsonl --labels labels.csv --calibration my_calibration.json --bootstrap 2000
```

`detect.py` writes one JSON line per video (transcripts, word error, SyncNet confidence and, with `--calibration`, the
fused score and `flagged`). `labels.csv` has columns `path,label[,speaker]` with `label` genuine or fake.
`evaluate.py` prints AUC, TPR and FPR, with speaker-level 95% intervals when `--bootstrap` is set.
`calibration/deepspeak_v2_train_genuine.json` is a ready calibration (5% target FPR) from DeepSpeak v2 training-split
genuine videos.
