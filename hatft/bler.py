"""Parametric BLER model, CQI selection and spectral efficiency (link abstraction of the paper).

BLER of CQI m at SINR g [dB] (Appendix A of the paper):
    BLER_m(g) = 0.5 * erfc( (g - Gamma_m) / (sqrt(2) * sigma_m) + delta ),   delta = erfc^-1(2 * beta),
so that BLER_m(Gamma_m) = beta (beta = 0.1). Gamma_m and sigma_m come from link-level simulation of the
5G NR LDPC transport-block chain over AWGN (linklevel/nr_cqi_thresholds.py); the table of the paper is
bundled as hatft/resources/nr_cqi_thresholds.csv.

CQI selection with back-off Delta:   m* = max{ m : Gamma_m <= g_hat - Delta }   (m* = 0: no transmission)
Spectral efficiency (goodput):       eta_{m*} * (1 - BLER_{m*}(g))              (0 for m* = 0)
with the efficiencies eta_m of TS 38.214 Table 5.2.2.1-2.
"""
import os

import numpy as np
import pandas as pd
from scipy.special import erfc, erfcinv

# TS 38.214 Table 5.2.2.1-2 efficiencies (index 0 = out of range, no transmission)
CQI_SE = np.array([0.0, 0.1523, 0.2344, 0.3770, 0.6016, 0.8770, 1.1758, 1.4766, 1.9141,
                   2.4063, 2.7305, 3.3223, 3.9023, 4.5234, 5.1152, 5.5547])

NR_THRESHOLDS_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'resources', 'nr_cqi_thresholds.csv')


class LinkModel:
    """Link abstraction with the CQI thresholds Gamma_m and slopes sigma_m of a CSV table
    (columns cqi, gamma_dB, sigma_dB; one row per CQI 1..15). Default: the NR table of the paper."""

    def __init__(self, thresholds=NR_THRESHOLDS_CSV, beta=0.10):
        t = pd.read_csv(thresholds).sort_values('cqi')
        if list(t['cqi']) != list(range(1, 16)):
            raise ValueError("threshold table must have one row per CQI 1..15")
        self.gamma = t['gamma_dB'].values.astype(float)
        self.sigma = t['sigma_dB'].values.astype(float)
        if not (np.all(np.isfinite(self.gamma)) and np.all(np.isfinite(self.sigma)) and np.all(self.sigma > 0)):
            raise ValueError("threshold table: gamma_dB and sigma_dB must be finite, sigma_dB > 0")
        if np.any(np.diff(self.gamma) <= 0):
            raise ValueError("CQI thresholds must be strictly increasing")
        self.beta = float(beta)
        self.delta = round(float(erfcinv(2.0 * self.beta)), 4)      # 0.9062 for beta = 0.1, as in the paper
        # index 0 (no transmission) gets dummy entries
        self._g = np.concatenate([[np.nan], self.gamma])
        self._s = np.concatenate([[np.nan], self.sigma])

    def sel_cqi(self, v_db):
        """m* = max{m : Gamma_m <= v} for v = g_hat - Delta [dB]; 0 = no CQI supportable."""
        return np.searchsorted(self.gamma, np.asarray(v_db, dtype=float), side='right').astype(np.int16)

    def bler(self, true_db, cqi):
        """BLER of CQI `cqi` at the true SINR [dB]; NaN for cqi == 0 (no transmission is not a decoding failure)."""
        cqi = np.asarray(cqi)
        x = (np.asarray(true_db, dtype=float) - self._g[cqi]) / (np.sqrt(2.0) * self._s[cqi]) + self.delta
        b = np.clip(0.5 * erfc(x), 1e-6, 1.0 - 1e-6)
        return np.where(cqi == 0, np.nan, b)

    def se(self, cqi, bler):
        """Spectral efficiency eta_m (1 - BLER) [bit/s/Hz]; 0 for cqi == 0."""
        cqi = np.asarray(cqi)
        return np.where(cqi == 0, 0.0, CQI_SE[cqi] * (1.0 - np.nan_to_num(bler, nan=1.0)))

    def se_optimal(self, true_db):
        """Perfect-CSI reference: CQI selected from the true SINR, SE = eta (1 - beta)."""
        return CQI_SE[self.sel_cqi(true_db)] * (1.0 - self.beta)

    def table(self):
        return pd.DataFrame({'cqi': np.arange(1, 16), 'eta': CQI_SE[1:], 'gamma_dB': self.gamma,
                             'sigma_dB': self.sigma})
