"""Constants and small helpers shared by the HA-TFT code. No TensorFlow import."""
import hashlib
import json
import os

import numpy as np

# ----------------------------------------------------------------------------
# Constants of the paper
# ----------------------------------------------------------------------------
HORIZON_SET = [1, 2, 4, 6, 8, 10]          # horizon set calH
MAX_HORIZON = 10                            # H_max
TS_MS = 10.0                                # sampling period T_s [ms] (default of --ts-ms)

# network kinds (hatft/models.py)
HA_KINDS = ('ha_tft',)
MO_KINDS = ('mo_tft',)
SPEC_KINDS = ('spec_tft',)
ALL_KINDS = HA_KINDS + MO_KINDS + SPEC_KINDS

# Delay floor (Sec. V of the paper):
#   H_RTT(theta, theta_dot) = H_base + alpha_d (1 / sin(theta) - 1) + mu_d |theta_dot|   [samples],
# rounded UP to the smallest element of calH that is not below it.
H_BASE, ALPHA_D, MU_D = 1.0, 2.5, 0.3
_TOL = 1e-9                                 # 2.0000000001 is still 2


def h_rtt_continuous(theta_deg, rate_deg_s=0.0):
    """Delay-floor bound in samples (elevation clipped below at 15 deg, result clipped to [1, 10])."""
    theta_safe = np.maximum(theta_deg, 15.0)
    v = H_BASE + ALPHA_D * (1.0 / np.sin(np.radians(theta_safe)) - 1.0) + MU_D * np.abs(rate_deg_s)
    return np.clip(v, 1.0, 10.0)


def ceil_in_set(x, hset=HORIZON_SET):
    """Smallest element of calH that is >= x (the largest element if x exceeds all of them)."""
    up = [h for h in sorted(hset) if h >= x - _TOL]
    return up[0] if up else max(hset)


def quantize_up(v, hset=HORIZON_SET):
    """Vectorised ceil_in_set: smallest element of calH >= v (clipped to the largest element)."""
    v = np.asarray(v, dtype=float)
    hs = np.sort(np.asarray(hset, dtype=float))
    idx = np.searchsorted(hs, v - _TOL, side='left')
    return hs[np.minimum(idx, len(hs) - 1)].astype(np.int32)


def require_gpu(tf):
    """With HATFT_REQUIRE_GPU=1, stop at once when TensorFlow sees no GPU (useful in batch jobs, where a node
    with a broken GPU stack would otherwise train on its CPU for days)."""
    if os.environ.get('HATFT_REQUIRE_GPU') == '1' and not tf.config.list_physical_devices('GPU'):
        raise SystemExit(f"no GPU visible to TensorFlow on node {os.uname().nodename} (HATFT_REQUIRE_GPU=1)")


# ----------------------------------------------------------------------------
# I/O helpers
# ----------------------------------------------------------------------------
def ensure_dir(p):
    os.makedirs(p, exist_ok=True)
    return p


def save_json(obj, path):
    def _default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=_default)


def load_json(path):
    with open(path) as f:
        return json.load(f)


def file_sha256(path, n=12):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:n]


def code_fingerprint():
    """Short hashes of the package's source files (written into every run_config.json)."""
    here = os.path.dirname(os.path.abspath(__file__))
    return {fn: file_sha256(os.path.join(here, fn)) for fn in sorted(os.listdir(here)) if fn.endswith(".py")}
