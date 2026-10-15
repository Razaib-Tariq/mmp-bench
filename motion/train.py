import argparse

import liveness as lv


def main():
    ap = argparse.ArgumentParser(description='Fit the LDA projection of motion windows on a set of players and save it.')
    ap.add_argument('--data_root', required=True, help='folder that contains players/<id>/<session>/vr-controllers.csv')
    ap.add_argument('--out', required=True, help='model file to write (.pkl)')
    ap.add_argument('--players', default='', help='comma-separated player ids (default: every player with two sessions)')
    ap.add_argument('--split_seed', type=int, default=None, help='use the projection players of this identity split')
    ap.add_argument('--n_test', type=int, default=20, help='test players per split')
    ap.add_argument('--n_cal', type=int, default=10, help='calibration players per split')
    ap.add_argument('--window', type=float, default=8.0, help='window length in s')
    ap.add_argument('--hop', type=float, default=1.0, help='window hop in s')
    a = ap.parse_args()
    files = lv.players(a.data_root)
    ids = lv.select(files, a.players, a.split_seed, 'projection', a.n_test, a.n_cal)
    if len(ids) < 2:
        raise SystemExit('at least two players are needed')
    feats = {p: [lv.load_session(f) for f in files[p]] for p in ids}
    model = lv.fit(feats, ids, a.window, a.hop)
    lv.save_model(model, a.out)
    print(f'players {len(ids)}  dims {model["cohort"].shape[1]}  window {a.window:g} s  cohort {len(model["cohort"])}  -> {a.out}')


if __name__ == '__main__':
    main()
