"""Train ONE network (HA-TFT, MO-TFT or a horizon-specific TFT) on your SINR series.

  python -m hatft.train --train train.npz --val val.npz --out runs --kind ha_tft
  python -m hatft.train --train train.npz --val val.npz --out runs --kind ha_tft --labels rtt
  python -m hatft.train --train train.npz --val val.npz --out runs --kind mo_tft
  python -m hatft.train --train train.npz --val val.npz --out runs --kind spec_tft --h 4

--train and --val are series files (hatft/windows.py, README): sinr_db, elev_deg and optionally segment and h.
Every window of L input samples with its ten targets inside one segment is used (every stride-th of the
training file with --stride). Every network is trained with the same procedure:
Adam, cosine decay from 1e-3 to 1e-7 over (epochs x steps per epoch), batch 512, at most 300 epochs, early
stopping on the validation loss with patience 15; the weights of the best validation epoch are kept. Both
features are scaled with a RobustScaler fitted on the samples of the training file.

Output in <out>/<tag>/ :
  best.weights.h5, model.keras, scaler.json, history.json, run_config.json, training_log.csv,
  label_counts.csv (HA-TFT)
"""
import argparse
import os
import platform
import sys
import time

import numpy as np
import pandas as pd

from . import windows as W
from .common import (ALL_KINDS, HORIZON_SET, MAX_HORIZON, TS_MS, code_fingerprint, ensure_dir, file_sha256,
                     h_rtt_continuous, quantize_up, require_gpu, save_json)


PAPER_RESEED_KINDS = ('mo_tft', 'spec_tft')       # see --seeding
PAPER_RESEED = 1234


def make_labels(strategy, series, a, rng, ts_ms):
    """Training horizon label h_i of the windows with anchors a.
    'uniform' : drawn uniformly from calH = {1, 2, 4, 6, 8, 10}, independently of the elevation (the paper);
    'rtt'     : the delay floor H_RTT of the window's elevation and elevation rate, rounded up into calH;
    'file'    : the array h of the series file at the anchors."""
    H = np.array(HORIZON_SET)
    if strategy == 'uniform':
        return rng.choice(H, size=len(a)).astype(np.int32)
    if strategy == 'rtt':
        elev = series['elev_deg']
        rate = np.abs(elev[a] - elev[a - 1]) / (ts_ms / 1000.0)
        return quantize_up(h_rtt_continuous(elev[a], rate))
    if strategy == 'file':
        if 'h' not in series:
            raise SystemExit("--labels file needs an array 'h' in both series files (--train and --val)")
        h = series['h'][a].astype(np.int32)
        bad = ~np.isin(h, H)
        if bad.any():
            raise SystemExit(f"--labels file: {int(bad.sum())} windows have a label outside {HORIZON_SET}")
        return h
    raise ValueError(strategy)


def collect_windows(series, scaler, L, strategy, rng, ts_ms, stride=1):
    """Scaled series, anchors (with all MAX_HORIZON targets in the segment) and labels of one series file."""
    x = W.scaled(series, scaler)
    a = W.anchors(series['segment'], L, MAX_HORIZON)[::stride]
    return x, a.astype(np.int32), make_labels(strategy, series, a, rng, ts_ms).astype(np.int32)


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--train', required=True, help='series file of the training samples (.npz or .csv)')
    ap.add_argument('--val', required=True, help='series file of the validation samples (early stopping)')
    ap.add_argument('--out', required=True, help='root folder of the trained networks')
    ap.add_argument('--kind', default='ha_tft', choices=ALL_KINDS)
    ap.add_argument('--labels', default='uniform', choices=['uniform', 'rtt', 'file'],
                    help='training-label rule of HA-TFT')
    ap.add_argument('--h', type=int, default=None, help='horizon of a horizon-specific TFT (spec_tft)')
    ap.add_argument('--seed', type=int, default=0, help='training seed')
    ap.add_argument('--seeding', default='paper', choices=['paper', 'strict'],
                    help="paper: as in the runs of the paper, the global TensorFlow and NumPy seeds are reset to "
                         "1234 just before mo_tft and spec_tft are built, so that --seed sets their weight "
                         "initialisation and batch order but not their dropout masks; strict: --seed sets all "
                         "three for every network. Both are the same for ha_tft.")
    ap.add_argument('--L', type=int, default=300, help='input window length in samples')
    ap.add_argument('--ts-ms', type=float, default=TS_MS, help='sampling period in ms (elevation rate of --labels rtt)')
    ap.add_argument('--epochs', type=int, default=300, help='epoch cap')
    ap.add_argument('--batch', type=int, default=512)
    ap.add_argument('--patience', type=int, default=15)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--lr-alpha', type=float, default=1e-4, help='CosineDecay alpha (final LR = lr x alpha)')
    ap.add_argument('--stride', type=int, default=1, help='use every stride-th training window (quick tests)')
    ap.add_argument('--verbose', type=int, default=2)
    args = ap.parse_args()

    import tensorflow as tf
    from . import models as M

    if args.kind in M.SPEC_KINDS and args.h not in HORIZON_SET:
        raise SystemExit("--h must be one of %s for horizon-specific networks" % HORIZON_SET)
    is_ha = args.kind in M.HA_KINDS
    strategy = args.labels if is_ha else 'uniform'          # labels are ignored by the other networks
    tag = M.model_tag(args.kind, strategy, args.h, args.seed)
    mdir = ensure_dir(os.path.join(args.out, tag))
    if os.path.isfile(os.path.join(mdir, 'history.json')):
        print(f"[skip] {tag} already trained in {mdir}")
        return
    s_tr, s_va = W.load_series(args.train), W.load_series(args.val)

    require_gpu(tf)
    for g in tf.config.list_physical_devices('GPU'):
        tf.config.experimental.set_memory_growth(g, True)
    tf.keras.utils.set_random_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    scaler = W.fit_scaler(s_tr)
    save_json(scaler, os.path.join(mdir, 'scaler.json'))
    x_tr, a_tr, h_tr = collect_windows(s_tr, scaler, args.L, strategy, rng, args.ts_ms, args.stride)
    x_va, a_va, h_va = collect_windows(s_va, scaler, args.L, strategy, rng, args.ts_ms)
    if len(a_tr) == 0 or len(a_va) == 0:
        raise SystemExit(f"no training or validation window: every window needs L + {MAX_HORIZON} = "
                         f"{args.L + MAX_HORIZON} consecutive samples of one segment")
    if is_ha:
        counts = pd.DataFrame({'h': HORIZON_SET,
                               'train': [int(np.sum(h_tr == h)) for h in HORIZON_SET],
                               'val': [int(np.sum(h_va == h)) for h in HORIZON_SET]})
        counts.to_csv(os.path.join(mdir, 'label_counts.csv'), index=False)
        print("training-label counts per h:\n", counts.to_string(index=False))

    L, H = args.L, MAX_HORIZON
    off_x = tf.range(-L, 0, dtype=tf.int32)[None, :]
    off_y = tf.range(0, H, dtype=tf.int32)[None, :]
    kind, hh = args.kind, args.h

    def make_ds(x, a, h, training):
        series_tf = tf.constant(x)                           # (N, 2) scaled [SINR, elevation]
        sinr_tf = tf.constant(x[:, 0])

        def gather(a, h):
            X = tf.gather(series_tf, a[:, None] + off_x)     # samples i-L .. i-1
            y = tf.gather(sinr_tf, a[:, None] + off_y)       # samples i .. i+9  (leads 1..10)
            if is_ha:
                return ({'sequence_input': X, 'horizon_input': h},
                        tf.concat([y, tf.cast(h, tf.float32)[:, None]], axis=1))
            if kind in M.MO_KINDS:
                return X, y
            return X, y[:, hh - 1:hh]                        # horizon-specific network: lead h only

        ds = tf.data.Dataset.from_tensor_slices((a, h))
        if training:
            ds = ds.shuffle(len(a), seed=args.seed, reshuffle_each_iteration=True)
        return ds.batch(args.batch).map(gather, num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)

    ds_tr, ds_va = make_ds(x_tr, a_tr, h_tr, True), make_ds(x_va, a_va, h_va, False)
    steps = int(np.ceil(len(a_tr) / args.batch))

    if args.seeding == 'paper' and kind in PAPER_RESEED_KINDS:
        # In the runs of the paper, building these networks reset the global seeds (a side effect of the model
        # code used then). Keras 2 seeds weight initialisers from Python's `random`, which the reset does not
        # touch, and the shuffle seed is already fixed; the reset fixes the dropout masks.
        tf.random.set_seed(PAPER_RESEED)
        np.random.seed(PAPER_RESEED)
    model, n_out, _ = M.build_model(kind, L, H)
    sched = tf.keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=args.lr, decay_steps=args.epochs * steps, alpha=args.lr_alpha)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=sched),
                  loss=M.HorizonMaskedMAE(H) if is_ha else 'mae')
    w_path = os.path.join(mdir, 'best.weights.h5')
    t0 = time.time()
    hist = model.fit(
        ds_tr, epochs=args.epochs, validation_data=ds_va, verbose=args.verbose,
        callbacks=[tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=args.patience, mode='min',
                                                    restore_best_weights=False),
                   tf.keras.callbacks.ModelCheckpoint(w_path, monitor='val_loss', save_best_only=True,
                                                      save_weights_only=True, mode='min', verbose=0),
                   tf.keras.callbacks.CSVLogger(os.path.join(mdir, 'training_log.csv'))])
    wall = time.time() - t0
    model.load_weights(w_path)
    try:
        model.save(os.path.join(mdir, 'model.keras'))
    except Exception as e:                                   # the weights file is what hatft.test uses
        print(f"[warn] model.keras not written ({e}); best.weights.h5 is sufficient")

    vl = [float(v) for v in hist.history['val_loss']]
    gpus = tf.config.list_physical_devices('GPU')
    try:
        gpu_name = tf.config.experimental.get_device_details(gpus[0]).get('device_name') if gpus else None
    except Exception:
        gpu_name = None
    save_json({
        'tag': tag, 'kind': kind, 'labels': strategy if is_ha else None, 'h': hh, 'seed': args.seed,
        'n_params': int(model.count_params()), 'n_outputs': int(n_out),
        'n_train_windows': int(len(a_tr)), 'n_val_windows': int(len(a_va)), 'steps_per_epoch': steps,
        'epochs_cap': args.epochs, 'epochs_run': len(vl), 'best_epoch': int(np.argmin(vl)) + 1,
        'best_val_loss': float(np.min(vl)), 'stopped_early': bool(len(vl) < args.epochs),
        'wall_time_s': wall, 'loss': [float(v) for v in hist.history['loss']], 'val_loss': vl,
    }, os.path.join(mdir, 'history.json'))
    save_json({
        'args': vars(args), 'kind': kind, 'labels': strategy if is_ha else None, 'h': hh, 'seed': args.seed,
        'model_hp': M.HP, 'L': L, 'T_s_ms': args.ts_ms, 'horizon_set': HORIZON_SET, 'max_horizon': H,
        'train_file': {'path': os.path.abspath(args.train), 'sha256': file_sha256(args.train)},
        'val_file': {'path': os.path.abspath(args.val), 'sha256': file_sha256(args.val)},
        'optimizer': 'Adam', 'lr_schedule': {
            'type': 'CosineDecay', 'initial': args.lr, 'alpha': args.lr_alpha,
            'final_lr': args.lr * args.lr_alpha, 'decay_steps': args.epochs * steps},
        'batch': args.batch, 'early_stopping_patience': args.patience, 'shuffle': 'full, reshuffled every epoch',
        'scaler': 'RobustScaler fitted on the training samples', 'loss': 'HorizonMaskedMAE' if is_ha else 'MAE',
        'versions': {'python': sys.version.split()[0], 'tensorflow': tf.__version__, 'numpy': np.__version__,
                     'pandas': pd.__version__, 'platform': platform.platform()},
        'gpu': gpu_name, 'code': code_fingerprint(),
    }, os.path.join(mdir, 'run_config.json'))
    print(f"[done] {tag}: best val_loss {np.min(vl):.5f} at epoch {int(np.argmin(vl)) + 1} "
          f"({len(vl)} epochs, {wall/60:.1f} min) -> {mdir}")


if __name__ == "__main__":
    main()
