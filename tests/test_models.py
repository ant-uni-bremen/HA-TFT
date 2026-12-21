"""Networks: parameter counts (L = 300), output shapes and the horizon-masked loss."""
import os
import sys

import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from hatft import models as M   # noqa: E402

PARAMS_L300 = {'ha_tft': 205_761, 'mo_tft': 200_961, 'spec_tft': 200_961}   # parameter counts of the paper


@pytest.mark.parametrize("kind", M.ALL_KINDS)
def test_parameters_and_shapes(kind):
    model, n_out, needs_h = M.build_model(kind, 300, 10)
    assert model.count_params() == PARAMS_L300[kind]
    x = np.zeros((3, 300, 2), np.float32)
    y = model({'sequence_input': x, 'horizon_input': np.array([1, 4, 10], np.int32)}, training=False) \
        if needs_h else model(x, training=False)
    assert tuple(y.shape) == (3, n_out)
    assert n_out == (10 if kind in ('ha_tft', 'mo_tft') else 1)
    tf.keras.backend.clear_session()


def test_horizon_masked_mae():
    loss = M.HorizonMaskedMAE(4)
    y_pred = np.zeros((2, 4), np.float32)
    targets = np.array([[1.0, 2.0, 3.0, 4.0], [1.0, 1.0, 1.0, 1.0]], np.float32)
    h = np.array([[2.0], [4.0]], np.float32)                  # leads 1..2 of row 0, leads 1..4 of row 1
    got = float(loss(np.concatenate([targets, h], axis=1), y_pred))
    assert got == pytest.approx((1 + 2 + 1 + 1 + 1 + 1) / 6.0)


def test_ha_tft_depends_on_the_horizon():
    tf.keras.utils.set_random_seed(0)
    model, _, _ = M.build_model('ha_tft', 40, 10)
    x = np.random.default_rng(0).standard_normal((2, 40, 2)).astype(np.float32)
    y1 = model({'sequence_input': x, 'horizon_input': np.array([1, 1], np.int32)}, training=False).numpy()
    y8 = model({'sequence_input': x, 'horizon_input': np.array([8, 8], np.int32)}, training=False).numpy()
    assert not np.allclose(y1, y8)
    tf.keras.backend.clear_session()
