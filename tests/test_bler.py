"""Parametric BLER model with the bundled NR thresholds (no TensorFlow)."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from hatft.bler import CQI_SE, LinkModel   # noqa: E402

# Gamma_m and sigma_m of the paper's table of NR thresholds (rounded to 0.01 dB)
GAMMA = [-7.59, -5.85, -3.88, -1.50, 0.57, 2.31, 4.16, 5.97, 8.13, 9.90, 11.86, 13.46, 15.46, 17.66, 19.41]
SIGMA = [0.34, 0.27, 0.22, 0.17, 0.15, 0.14, 0.15, 0.15, 0.16, 0.17, 0.17, 0.14, 0.15, 0.16, 0.17]


def test_bundled_table_is_the_table_of_the_paper():
    lm = LinkModel()
    assert np.round(lm.gamma, 2).tolist() == GAMMA
    assert np.round(lm.sigma, 2).tolist() == SIGMA


def test_bler_at_threshold_is_beta():
    lm = LinkModel()
    b = lm.bler(lm.gamma, np.arange(1, 16))
    assert np.allclose(b, 0.1, atol=1e-5)


def test_cqi_selection_and_se():
    lm = LinkModel()
    g = np.linspace(-15, 30, 2001)
    m = lm.sel_cqi(g)
    assert m[0] == 0 and m[-1] == 15 and np.all(np.diff(m) >= 0)
    sel = m > 0                                                # m* = max{m : Gamma_m <= g}
    assert np.all(lm.gamma[m[sel] - 1] <= g[sel])
    assert np.all((m[sel] == 15) | (lm.gamma[np.minimum(m[sel], 14)] > g[sel]))
    b = lm.bler(g, m)
    se = lm.se(m, b)
    assert np.all(se >= 0) and np.all(se <= CQI_SE.max())
    assert np.all(np.isnan(b[m == 0])) and np.all(se[m == 0] == 0)


def test_rejects_bad_tables(tmp_path):
    p = tmp_path / "bad.csv"
    p.write_text("cqi,gamma_dB,sigma_dB\n" + "\n".join(f"{c},{1.0},{0.2}" for c in range(1, 16)))
    with pytest.raises(ValueError):
        LinkModel(str(p))
