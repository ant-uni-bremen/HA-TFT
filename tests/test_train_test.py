"""End-to-end smoke test of training (one epoch) and testing on synthetic random series."""
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("tensorflow")
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
HSET = [1, 2, 4, 6, 8, 10]


def _series(seed, n_seg=3, n=1500):
    """Random series for the test only: an AR(1) SINR around an elevation-dependent level, elevation arcs."""
    rng = np.random.default_rng(seed)
    sinr, elev, seg = [], [], []
    for s in range(n_seg):
        t = np.linspace(0.0, np.pi, n)
        e = 20.0 + 70.0 * np.sin(t) * rng.uniform(0.6, 1.0)
        x = np.zeros(n)
        for i in range(1, n):
            x[i] = 0.95 * x[i - 1] + rng.normal(0.0, 1.0)
        sinr.append(0.1 * e - 2.0 + x)
        elev.append(e)
        seg.append(np.full(n, s))
    return {'sinr_db': np.concatenate(sinr), 'elev_deg': np.concatenate(elev), 'segment': np.concatenate(seg)}


def _run(*args):
    env = dict(os.environ, TF_CPP_MIN_LOG_LEVEL='2', PYTHONPATH=ROOT)
    r = subprocess.run([sys.executable, '-m', *args], cwd=ROOT, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    return r.stdout


def test_train_and_test(tmp_path):
    tr, va, te = (str(tmp_path / f) for f in ('train.npz', 'val.npz', 'test.csv'))
    s_tr = _series(1)
    s_tr['h'] = np.random.default_rng(9).choice(HSET, size=len(s_tr['sinr_db']))    # labels for --labels file
    np.savez(tr, **s_tr)
    s_va = _series(2, n_seg=1)
    s_va['h'] = np.random.default_rng(8).choice(HSET, size=len(s_va['sinr_db']))
    np.savez(va, **s_va)
    pd.DataFrame(_series(3, n_seg=2)).to_csv(te, index=False)                       # .csv input
    out = str(tmp_path / 'runs')
    common = ['--train', tr, '--val', va, '--out', out, '--L', '40', '--stride', '8', '--epochs', '1',
              '--verbose', '0']
    _run('hatft.train', *common, '--kind', 'ha_tft')
    _run('hatft.train', *common, '--kind', 'ha_tft', '--labels', 'file')
    _run('hatft.train', *common, '--kind', 'mo_tft')
    _run('hatft.train', *common, '--kind', 'spec_tft', '--h', '2')
    tags = ('ha_tft__uniform__seed0', 'ha_tft__file__seed0', 'mo_tft__seed0', 'spec_tft__h2__seed0')
    for tag in tags:
        for f in ('best.weights.h5', 'scaler.json', 'history.json', 'run_config.json'):
            assert os.path.isfile(os.path.join(out, tag, f)), (tag, f)
    counts = pd.read_csv(os.path.join(out, 'ha_tft__file__seed0', 'label_counts.csv'))
    assert counts['h'].tolist() == HSET and counts['train'].sum() > 0

    n_test = 2 * (1500 - 40 - 10 + 1)                                               # windows of the test file
    for tag, shape, n_rows in (('ha_tft__uniform__seed0', (n_test, 6, 10), 6), ('mo_tft__seed0', (n_test, 10), 10),
                               ('spec_tft__h2__seed0', (n_test, 1), 1)):
        _run('hatft.test', '--model', os.path.join(out, tag), '--data', te)
        d = os.path.join(out, tag, 'test_test')
        p = np.load(os.path.join(d, 'predictions.npz'))
        assert p['pred_db'].shape == shape and p['target_db'].shape == (n_test, 10)
        m = pd.read_csv(os.path.join(d, 'metrics.csv'))
        assert len(m) == n_rows and np.all(np.isfinite(m['rmse_db'])) and np.all(m['n'] == n_test)
    m = pd.read_csv(os.path.join(out, 'ha_tft__uniform__seed0', 'test_test', 'metrics.csv'))
    assert m['query_h'].tolist() == HSET and m['lead'].tolist() == HSET
