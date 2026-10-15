# Motion liveness

Flags an impostor in VR from head and hand motion. Each second, an 8 s window of motion is projected with LDA and
compared with the claimed user's enrolled template. The stream is flagged when its score, averaged over up to 60 s,
stays below a threshold for 3 seconds. The threshold is set on genuine streams for a target false-alarm rate.

## Install

```bash
pip install -r requirements.txt
```

## Data

Who Is Alyx? (CC BY-NC-SA 4.0). The motion files are stored with DVC:

```bash
git clone https://github.com/cschell/who-is-alyx
pip install dvc
(cd who-is-alyx && dvc pull players/*/*/vr-controllers.csv.dvc)
```

## Usage

```bash
python train.py --data_root who-is-alyx --split_seed 0 --out model.pkl
python calibrate.py --model model.pkl --data_root who-is-alyx --split_seed 0 --out threshold.json
python enroll.py --model model.pkl --session who-is-alyx/players/31/2022-02-09/vr-controllers.csv --user 31 --out user31.json
python monitor.py --model model.pkl --template user31.json --threshold threshold.json \
  --session who-is-alyx/players/66/2022-06-29/vr-controllers.csv --out trace.csv
python evaluate.py --data_root who-is-alyx --seeds 0,1,2,3,4,5,6,7,8,9 --workers 10 --out results.csv
```

`monitor.py` prints the flag time (or `none`) and writes the per-second scores to `trace.csv`. `evaluate.py` reports,
per identity split, the window AUC, the share of impostor streams flagged within 30 s and by the end, and the share
of genuine streams flagged. Set `OMP_NUM_THREADS=8` to repeat a run exactly.
