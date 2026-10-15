import argparse

import liveness as lv


def main():
    ap = argparse.ArgumentParser(description="Build a user's template from one enrollment session.")
    ap.add_argument('--model', required=True, help='model file from train.py')
    ap.add_argument('--session', required=True, help='enrollment motion file (vr-controllers.csv)')
    ap.add_argument('--user', required=True, help='user id stored with the template')
    ap.add_argument('--out', required=True, help='template file to write (.json)')
    a = ap.parse_args()
    model = lv.load_model(a.model)
    E = lv.embed(model, lv.load_session(a.session))
    if len(E) == 0:
        raise SystemExit('session shorter than one window')
    t = lv.enroll(model, E)
    lv.save_template(t, a.user, model, a.out)
    print(f'user {a.user}  windows {len(E)}  cohort mean {float(t["mean"]):.4f}  sd {float(t["std"]):.4f}  -> {a.out}')


if __name__ == '__main__':
    main()
