"""Series files, windows inside segments and scaling (no TensorFlow); references written with plain loops."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from hatft import windows as W   # noqa: E402


def _segments(rng, n_seg=6, lo=5, hi=80):
    lengths = rng.integers(lo, hi, size=n_seg)
    ids = rng.permutation(1000)[:n_seg]                          # ids need not be sorted, only change at cuts
    return np.repeat(ids, lengths), lengths


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("L,n_future", [(1, 1), (7, 10), (30, 10), (60, 5)])
def test_anchors_brute_force(seed, L, n_future):
    seg, lengths = _segments(np.random.default_rng(seed))
    ref = []
    for i in range(len(seg)):
        if i - L >= 0 and i + n_future - 1 < len(seg) and len(set(seg[i - L:i + n_future])) == 1:
            ref.append(i)
    a = W.anchors(seg, L, n_future)
    assert a.tolist() == ref
    assert len(a) == sum(max(0, int(n) - L - n_future + 1) for n in lengths)


def test_segment_bounds():
    seg = np.array([3, 3, 3, 7, 7, 3, 3, 3, 3])                 # id 3 twice: two segments
    rs, re = W.segment_bounds(seg)
    assert rs.tolist() == [0, 0, 0, 3, 3, 5, 5, 5, 5]
    assert re.tolist() == [2, 2, 2, 4, 4, 8, 8, 8, 8]


def test_load_npz_and_csv(tmp_path):
    rng = np.random.default_rng(5)
    seg, _ = _segments(rng)
    s = {'sinr_db': rng.normal(3, 4, len(seg)), 'elev_deg': rng.uniform(20, 90, len(seg)), 'segment': seg}
    np.savez(tmp_path / 's.npz', **s)
    pd.DataFrame(s).to_csv(tmp_path / 's.csv', index=False)
    a, b = W.load_series(str(tmp_path / 's.npz')), W.load_series(str(tmp_path / 's.csv'))
    for k in ('sinr_db', 'elev_deg', 'segment'):
        assert np.allclose(a[k], b[k], rtol=0, atol=1e-12)
    np.savez(tmp_path / 'one.npz', sinr_db=s['sinr_db'], elev_deg=s['elev_deg'])
    assert np.all(W.load_series(str(tmp_path / 'one.npz'))['segment'] == 0)      # no segment: one segment


def test_load_rejects_bad_files(tmp_path):
    np.savez(tmp_path / 'a.npz', sinr_db=np.zeros(5))
    with pytest.raises(KeyError):
        W.load_series(str(tmp_path / 'a.npz'))
    np.savez(tmp_path / 'b.npz', sinr_db=np.array([0.0, np.nan]), elev_deg=np.zeros(2))
    with pytest.raises(ValueError):
        W.load_series(str(tmp_path / 'b.npz'))
    np.savez(tmp_path / 'c.npz', sinr_db=np.zeros(3), elev_deg=np.zeros(4))
    with pytest.raises(ValueError):
        W.load_series(str(tmp_path / 'c.npz'))


def test_scaler_is_median_and_iqr():
    rng = np.random.default_rng(1)
    s = {'sinr_db': rng.normal(2, 5, 1001), 'elev_deg': rng.uniform(20, 90, 1001)}
    sc = W.fit_scaler(s)
    for j, k in enumerate(('sinr_db', 'elev_deg')):
        q25, q50, q75 = np.percentile(s[k], [25, 50, 75])
        assert sc['center'][j] == pytest.approx(q50)
        assert sc['scale'][j] == pytest.approx(q75 - q25)
    x = W.scaled(s, sc)
    assert x.dtype == np.float32 and x.shape == (1001, 2)
    assert np.median(x[:, 0]) == pytest.approx(0.0, abs=1e-6)
