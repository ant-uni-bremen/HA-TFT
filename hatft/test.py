"""Test ONE trained network on an SINR series: predictions and their RMSE and MAE per lead.

  python -m hatft.test --model runs/ha_tft__uniform__seed0 --data test.npz
  python -m hatft.test --model runs/mo_tft__seed0 --data test.npz
  python -m hatft.test --model runs/spec_tft__h4__seed0 --data test.npz

--data is a series file (hatft/windows.py, README). Every anchor whose input window (L samples) and ten targets
lie inside one segment is predicted; the scaler of the training file is applied.

Output in <model>/test_<name of the data file>/ (or --out):
  predictions.npz  anchor     (N,)        index of the first target sample in the series file
                   target_db  (N, 10)     SINR of leads 1..10 [dB]
                   pred_db    ha_tft   (N, 6, 10)  [k, l-1] = lead-l output when queried with h = calH[k]
                              mo_tft   (N, 10)     [l-1]    = lead-l output
                              spec_tft (N, 1)      lead-h output of the network of horizon h
  metrics.csv      RMSE and MAE [dB] at lead h: HA-TFT queried with h (h in calH), MO-TFT at every lead 1..10,
                   a horizon-specific TFT at its own h
"""
import argparse
import os

import numpy as np
import pandas as pd

from . import windows as W
from .common import HORIZON_SET, MAX_HORIZON, ensure_dir, load_json, require_gpu, save_json


def _predict(model, series_tf, anchors, L, batch, horizon=None):
    import tensorflow as tf
    off_x = tf.range(-L, 0, dtype=tf.int32)[None, :]

    def gather(a):
        X = tf.gather(series_tf, a[:, None] + off_x)
        if horizon is None:
            return X
        return {'sequence_input': X, 'horizon_input': tf.fill(tf.shape(a), tf.constant(horizon, tf.int32))}

    ds = tf.data.Dataset.from_tensor_slices(anchors).batch(batch).map(gather).prefetch(tf.data.AUTOTUNE)
    return model.predict(ds, verbose=0)


def _row(name, h, lead, err):
    return {'network': name, 'query_h': h, 'lead': lead, 'n': int(err.size),
            'rmse_db': float(np.sqrt(np.mean(err ** 2))), 'mae_db': float(np.mean(np.abs(err)))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', required=True, help='folder of one trained network (<out>/<tag> of hatft.train)')
    ap.add_argument('--data', required=True, help='series file of the test samples (.npz or .csv)')
    ap.add_argument('--out', default=None, help='output folder (default: <model>/test_<data file name>)')
    ap.add_argument('--batch', type=int, default=1024)
    args = ap.parse_args()

    for f in ('best.weights.h5', 'scaler.json', 'run_config.json'):
        if not os.path.isfile(os.path.join(args.model, f)):
            raise SystemExit(f"{args.model}: {f} missing (train the network with hatft.train first)")
    cfg = load_json(os.path.join(args.model, 'run_config.json'))
    scaler = load_json(os.path.join(args.model, 'scaler.json'))
    kind, L, hh = cfg['kind'], int(cfg['L']), cfg['h']
    name = os.path.basename(os.path.normpath(args.model))

    series = W.load_series(args.data)
    a = W.anchors(series['segment'], L, MAX_HORIZON)
    if len(a) == 0:
        raise SystemExit(f"no test window: every window needs L + {MAX_HORIZON} = {L + MAX_HORIZON} "
                         f"consecutive samples of one segment")
    target = series['sinr_db'][a[:, None] + np.arange(MAX_HORIZON)[None, :]]

    import tensorflow as tf
    from . import models as M
    require_gpu(tf)
    for g in tf.config.list_physical_devices('GPU'):
        tf.config.experimental.set_memory_growth(g, True)
    model, _, _ = M.build_model(kind, L, MAX_HORIZON)
    model.load_weights(os.path.join(args.model, 'best.weights.h5'))
    series_tf = tf.constant(W.scaled(series, scaler))
    c0, s0 = scaler['center'][0], scaler['scale'][0]

    rows = []
    if kind in M.HA_KINDS:
        pred = np.stack([_predict(model, series_tf, a, L, args.batch, horizon=h) for h in HORIZON_SET], axis=1)
        pred = (pred * s0 + c0).astype(np.float32)                            # back to dB
        for k, h in enumerate(HORIZON_SET):
            rows.append(_row(name, h, h, pred[:, k, h - 1] - target[:, h - 1]))
    else:
        pred = (_predict(model, series_tf, a, L, args.batch) * s0 + c0).astype(np.float32)
        if kind in M.MO_KINDS:
            rows += [_row(name, None, l, pred[:, l - 1] - target[:, l - 1]) for l in range(1, MAX_HORIZON + 1)]
        else:
            rows.append(_row(name, None, hh, pred[:, 0] - target[:, hh - 1]))

    out = ensure_dir(args.out or os.path.join(args.model,
                                              'test_' + os.path.splitext(os.path.basename(args.data))[0]))
    np.savez_compressed(os.path.join(out, 'predictions.npz'), anchor=a, target_db=target.astype(np.float32),
                        pred_db=pred, kind=np.array(kind), L=np.array(L), horizon_set=np.array(HORIZON_SET))
    metrics = pd.DataFrame(rows)
    metrics.to_csv(os.path.join(out, 'metrics.csv'), index=False)
    save_json({'model': os.path.abspath(args.model), 'data': os.path.abspath(args.data), 'n_windows': int(len(a))},
              os.path.join(out, 'test_config.json'))
    print(metrics.to_string(index=False))
    print(f"[done] {name}: {len(a):,} windows -> {out}")


if __name__ == "__main__":
    main()
