"""Your SINR series as input of training and testing: reading, windows and scaling. No TensorFlow import.

Series file
-----------
One SINR series, sampled every T_s (10 ms in the paper), as a NumPy archive (.npz) or a table (.csv) with
these arrays (columns):

    sinr_db    SINR [dB]
    elev_deg   elevation angle of the serving satellite [deg]
    segment    optional: integer id of a contiguous segment. A new segment starts wherever the id changes
               between consecutive samples (for instance at a gap or a handover); no input window and no target
               crosses a segment boundary. Without it the whole file is one segment.
    h          optional, used by `train --labels file`: training horizon label (an element of calH) of the
               window whose first target is this sample; other samples are ignored.

Window with anchor i (index of its first target sample):
    input   = samples i-L .. i-1, features [SINR, elevation], scaled
    targets = SINR of samples i .. i+H_max-1 (leads 1 .. H_max)
"""
import os

import numpy as np

REQUIRED = ('sinr_db', 'elev_deg')


def load_series(path):
    """Reads a series file (.npz or .csv). Returns a dict with float64 'sinr_db', 'elev_deg', int64 'segment'
    and, when present, int64 'h'."""
    ext = os.path.splitext(path)[1].lower()
    if ext == '.npz':
        with np.load(path) as z:
            cols = {k: np.asarray(z[k]) for k in z.files}
    elif ext == '.csv':
        import pandas as pd
        df = pd.read_csv(path)
        cols = {k: df[k].to_numpy() for k in df.columns}
    else:
        raise ValueError(f"{path}: series files are .npz or .csv")
    missing = [c for c in REQUIRED if c not in cols]
    if missing:
        raise KeyError(f"{path}: missing {missing}; found {sorted(cols)}")
    n = len(cols['sinr_db'])
    out = {'sinr_db': np.asarray(cols['sinr_db'], dtype=np.float64),
           'elev_deg': np.asarray(cols['elev_deg'], dtype=np.float64)}
    out['segment'] = (np.asarray(cols['segment']).astype(np.int64) if 'segment' in cols
                      else np.zeros(n, dtype=np.int64))
    if 'h' in cols:
        out['h'] = np.asarray(cols['h']).astype(np.int64)
    for k, v in out.items():
        if v.ndim != 1 or len(v) != n:
            raise ValueError(f"{path}: '{k}' must be a 1-D array of length {n}")
    if not (np.all(np.isfinite(out['sinr_db'])) and np.all(np.isfinite(out['elev_deg']))):
        raise ValueError(f"{path}: sinr_db and elev_deg must be finite")
    return out


def segment_bounds(segment):
    """First and last index of the segment of every sample."""
    seg = np.asarray(segment)
    n = len(seg)
    new = np.ones(n, dtype=bool)
    if n > 1:
        new[1:] = seg[1:] != seg[:-1]
    sid = np.cumsum(new) - 1
    starts = np.flatnonzero(new)
    ends = np.append(starts[1:], n) - 1
    return starts[sid], ends[sid]


def anchors(segment, L, n_future):
    """Anchors i (ascending) whose input window i-L .. i-1 and targets i .. i+n_future-1 lie in one segment."""
    rs, re = segment_bounds(segment)
    i = np.arange(len(rs))
    return i[(i - L >= rs) & (i + n_future - 1 <= re)].astype(np.int32)


def fit_scaler(series):
    """RobustScaler (median, interquartile range) of the columns [SINR, elevation] of the training samples."""
    from sklearn.preprocessing import RobustScaler
    sc = RobustScaler().fit(np.column_stack([series['sinr_db'], series['elev_deg']]))
    return {'center': sc.center_.tolist(), 'scale': sc.scale_.tolist()}


def scaled(series, scaler):
    """(N, 2) float32 array of the scaled features [SINR, elevation]."""
    c, s = np.asarray(scaler['center']), np.asarray(scaler['scale'])
    return np.column_stack([(series['sinr_db'] - c[0]) / s[0],
                            (series['elev_deg'] - c[1]) / s[1]]).astype(np.float32)
