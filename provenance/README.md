# Provenance verifier

Signs media with C2PA content credentials and checks a file on three layers: its manifest, its AudioSeal watermark,
and, when no trusted manifest is attached (for example after a platform re-encode), an audio fingerprint lookup in a
store of signed originals. A camera-capture claim that meets an AI watermark is reported as an integrity clash.

Verdicts: `trusted_origin`, `ai_labeled`, `integrity_clash`, `unknown`.

## Install

```bash
pip install -r requirements.txt
```

Also needed: ffmpeg, OpenSSL, and `c2patool` 0.27.22 (release archives of https://github.com/contentauth/c2pa-rs).

## Data

Any video or audio files. Example data: DeepSpeak v2
(https://huggingface.co/datasets/faridlab/deepspeak_v2, gated: accept the terms, then
`pip install -U huggingface_hub && hf auth login` and
`hf download faridlab/deepspeak_v2 --repo-type dataset --local-dir deepspeak_v2`).

## Usage

```bash
bash make_test_pki.sh pki
python sign.py --input clip.mp4 --out signed/clip.mp4 --claim capture --cert pki/signer_chain.pem --key pki/signer_leaf.key --persona schema/example_assertion.json
python sign.py --input fake.mp4 --out signed/fake.mp4 --claim ai --watermark --cert pki/signer_chain.pem --key pki/signer_leaf.key
python store.py --signed_dir signed --out store --trust_anchors pki/trust_anchors.pem
python verify.py --input queries --store store --trust_anchors pki/trust_anchors.pem --out verdicts.csv
python evaluate.py --pred verdicts.csv --labels labels.csv --bootstrap 2000
```

`verify.py` writes one row per file with the verdict, its basis (manifest, lookup, watermark or none), and the
manifest, watermark and lookup fields. `labels.csv` has columns `file,clash[,speaker]`. `evaluate.py` prints the share
of clashes detected and the false clashes, with speaker-level 95% intervals when `--bootstrap` is set. The persona
assertion schema is in `schema/`.
