#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
nr_cqi_thresholds.py -- SINR thresholds of the 15 CQIs from link-level curves of the 5G NR LDPC
                        transport-block chain over AWGN (the NR thresholds of the paper)

For every CQI of TS 38.214 Table 5.2.2.1-2 the script
  1. takes the MCS with the same modulation and code rate
       CQI 2..15 -> MCS 0,2,4,6,8,11,13,15,18,20,22,24,26,28 of Table 5.1.3.1-1
       CQI 1     -> MCS 4 of Table 5.1.3.1-3   (QPSK 78/1024 is not in Table 5.1.3.1-1)
  2. simulates TB CRC + segmentation + LDPC (TS 38.212) + rate matching + QAM over AWGN and
     counts transport-block errors on an SNR grid (SNR = Es/N0 per resource element),
  3. sets  Gamma_m = SNR at BLER = 0.1  (log-linear interpolation),
  4. fits  sigma_m of the BLER model  BLER = 0.5 erfc((g - Gamma_m)/(sqrt(2) sigma_m) + delta),
     delta = erfc^-1(0.2), by least squares over the points with BLER in [fit_lo, 0.5]
     (the procedure of Appendix A of the paper).

Output  <out>.csv         cqi, modulation, Qm, R_x1024, eta, mcs_table, mcs_index, tbs, n_coded_bits,
                          gamma_dB, sigma_dB, ...      (hatft.bler.LinkModel reads cqi, gamma_dB, sigma_dB)
        <out>_curves.csv  cqi, snr_dB, bler, n_blocks, n_errors
        <out>_meta.txt    Sionna version and simulation settings
        <out>.png         link-level points and the fitted BLER model

Ran with Sionna 1.2.0 + TensorFlow 2.14 and with Sionna 1.2.2 + TensorFlow 2.21 (an environment separate
from the one of the hatft package, which needs TensorFlow <= 2.15). Needs numpy, scipy and, for the figure,
matplotlib.
CQI 1-3 have R < 1/5, which Sionna's LDPC encoder does not accept; they are simulated with the
rate-1/5 code and circular-buffer repetition (see the comment in the code).
The thresholds depend on the transport-block size; the table of the paper uses 25 PRBs:

  python nr_cqi_thresholds.py --out nr_cqi_thresholds --num-prbs 25
"""
import argparse
import os
import time

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
import csv

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import erfc, erfcinv

# (CQI, Qm, R x 1024, efficiency, MCS table, MCS index)  -- TS 38.214 Tables 5.2.2.1-2, 5.1.3.1-1, 5.1.3.1-3
CQI_TABLE = [
    (1, 2, 78, 0.1523, '5.1.3.1-3', 4), (2, 2, 120, 0.2344, '5.1.3.1-1', 0), (3, 2, 193, 0.3770, '5.1.3.1-1', 2),
    (4, 2, 308, 0.6016, '5.1.3.1-1', 4), (5, 2, 449, 0.8770, '5.1.3.1-1', 6), (6, 2, 602, 1.1758, '5.1.3.1-1', 8),
    (7, 4, 378, 1.4766, '5.1.3.1-1', 11), (8, 4, 490, 1.9141, '5.1.3.1-1', 13), (9, 4, 616, 2.4063, '5.1.3.1-1', 15),
    (10, 6, 466, 2.7305, '5.1.3.1-1', 18), (11, 6, 567, 3.3223, '5.1.3.1-1', 20), (12, 6, 666, 3.9023, '5.1.3.1-1', 22),
    (13, 6, 772, 4.5234, '5.1.3.1-1', 24), (14, 6, 873, 5.1152, '5.1.3.1-1', 26), (15, 6, 948, 5.5547, '5.1.3.1-1', 28),
]
MOD = {2: 'QPSK', 4: '16QAM', 6: '64QAM'}
DELTA = float(erfcinv(0.2))                      # 0.9062: BLER(Gamma_m) = 0.1


def model_bler(g, gamma, sigma):
    return 0.5 * erfc((g - gamma) / (np.sqrt(2.0) * sigma) + DELTA)


def fit_curve(snr, bler, n_err, fit_lo, min_err):
    """Gamma at BLER = 0.1 by interpolation of log10(BLER); sigma by least squares on log10(BLER)."""
    snr, bler, n_err = map(np.asarray, (snr, bler, n_err))
    o = np.argsort(snr)
    snr, bler, n_err = snr[o], bler[o], n_err[o]
    above = np.flatnonzero(bler >= 0.1)
    below = np.flatnonzero((bler < 0.1) & (bler > 0))
    if len(above) == 0 or len(below) == 0:
        return np.nan, np.nan, np.nan, 0
    i, j = above[-1], below[below > above[-1]][0] if np.any(below > above[-1]) else below[0]
    x0, x1, y0, y1 = snr[i], snr[j], np.log10(bler[i]), np.log10(bler[j])
    gamma = float(x0 + (np.log10(0.1) - y0) * (x1 - x0) / (y1 - y0))
    m = (bler >= fit_lo) & (bler <= 0.5) & (n_err >= min_err)
    if m.sum() < 2:
        return gamma, np.nan, np.nan, int(m.sum())
    cost = lambda s: float(np.mean((np.log10(model_bler(snr[m], gamma, s)) - np.log10(bler[m])) ** 2))
    r = minimize_scalar(cost, bounds=(0.05, 5.0), method='bounded')
    return gamma, float(r.x), float(np.sqrt(r.fun)), int(m.sum())


def write_csv(path, rows):
    """List of dicts -> CSV (columns in the order of the first row)."""
    if not rows:
        return
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default='nr_cqi_thresholds')
    ap.add_argument('--num-prbs', type=int, default=25)
    ap.add_argument('--num-ofdm-symbols', type=int, default=14)
    ap.add_argument('--num-dmrs-per-prb', type=int, default=12, help='REs of DMRS per PRB (12 = one DMRS symbol)')
    ap.add_argument('--bp-iter', type=int, default=20)
    ap.add_argument('--step', type=float, default=0.1, help='SNR grid step in dB (the LDPC waterfall is < 1 dB wide)')
    ap.add_argument('--batch', type=int, default=200)
    ap.add_argument('--target-errors', type=int, default=200, help='stop an SNR point after this many TB errors')
    ap.add_argument('--max-blocks', type=int, default=200000)
    ap.add_argument('--stop-bler', type=float, default=5e-4, help='stop the scan once BLER falls below this')
    ap.add_argument('--fit-lo', type=float, default=1e-3)
    ap.add_argument('--fit-min-errors', type=int, default=20)
    ap.add_argument('--cqis', default='1-15')
    ap.add_argument('--seed', type=int, default=1)
    a = ap.parse_args()

    import tensorflow as tf
    import sionna
    from sionna.phy.nr import TBEncoder, TBDecoder, calculate_tb_size
    from sionna.phy.mapping import Mapper, Demapper, BinarySource
    from sionna.phy.channel import AWGN
    try:
        sionna.phy.config.seed = a.seed
    except Exception:
        tf.random.set_seed(a.seed)
    lo, hi = (int(x) for x in a.cqis.split('-')) if '-' in a.cqis else (int(a.cqis), int(a.cqis))

    rows, curves = [], []
    for cqi, qm, r1024, eta, mtab, midx in CQI_TABLE:
        if not (lo <= cqi <= hi):
            continue
        R = r1024 / 1024.0
        res = calculate_tb_size(modulation_order=qm, target_coderate=R, num_prbs=a.num_prbs,
                                num_ofdm_symbols=a.num_ofdm_symbols, num_dmrs_per_prb=a.num_dmrs_per_prb)
        tbs, cb, n_cbs, G = (int(np.asarray(res[0])), int(np.asarray(res[1])), int(np.asarray(res[2])),
                             int(np.sum(np.asarray(res[5]))))
        rep_idx, n_m = None, G
        if R >= 0.2:
            enc = TBEncoder(target_tb_size=tbs, num_coded_bits=G, target_coderate=R, num_bits_per_symbol=qm,
                            channel_type='PDSCH')
        else:
            # R < 1/5 (CQI 1-3): the LDPC encoder of Sionna needs r >= 1/5.  NR reaches lower rates by reading
            # the circular buffer of the rate-1/5 code (BG2) more than once; this is reproduced here by cyclic
            # repetition of the rate-1/5 codeword and LLR combining at the receiver (rv0).
            n_m, enc = (5 * cb * n_cbs) // qm * qm, None
            while enc is None:
                try:
                    enc = TBEncoder(target_tb_size=tbs, num_coded_bits=n_m, target_coderate=0.2,
                                    num_bits_per_symbol=qm, channel_type='PDSCH')
                except ValueError:
                    n_m -= qm
            rep_idx = tf.constant(np.arange(G) % n_m, tf.int32)
        dec = TBDecoder(enc, num_bp_iter=a.bp_iter)
        src, mapper, demapper, awgn = BinarySource(), Mapper("qam", qm), Demapper("app", "qam", qm), AWGN()

        @tf.function
        def run(snr_db):
            no = tf.pow(10.0, -snr_db / 10.0)                     # unit-energy constellation: Es/N0 = 1/no
            b = src([a.batch, enc.k])
            c = enc(b)
            if rep_idx is not None:
                c = tf.gather(c, rep_idx, axis=1)
            llr = demapper(awgn(mapper(c), no), no)
            if rep_idx is not None:
                llr = tf.transpose(tf.math.unsorted_segment_sum(tf.transpose(llr), rep_idx, n_m))
            b_hat, crc_ok = dec(llr)
            err = tf.logical_or(tf.logical_not(crc_ok), tf.reduce_any(tf.not_equal(b, b_hat), axis=-1))
            return tf.reduce_sum(tf.cast(err, tf.int32))

        t0 = time.time()
        snr = np.floor(10.0 * np.log10(2.0 ** eta - 1.0) / 0.5) * 0.5              # start at the Shannon limit
        while int(run(tf.constant(snr, tf.float32))) >= a.batch and snr < 40.0:     # coarse search (0.5 dB) for
            snr += 0.5                                                              # the foot of the waterfall
        snr = round((snr - 0.5) / a.step) * a.step
        pts = []
        while True:
            n_err = n_blk = 0
            while n_err < a.target_errors and n_blk < a.max_blocks:
                n_err += int(run(tf.constant(snr, tf.float32)))
                n_blk += a.batch
            bler = n_err / n_blk
            pts.append((snr, bler, n_blk, n_err))
            curves.append({'cqi': cqi, 'snr_dB': snr, 'bler': bler, 'n_blocks': n_blk, 'n_errors': n_err})
            if bler < a.stop_bler or n_err == 0 or len(pts) > 200:
                break
            snr = round((snr + a.step) / a.step) * a.step
        s, b, _, e = map(np.array, zip(*pts))
        gamma, sigma, rmse, n_fit = fit_curve(s, b, e, a.fit_lo, a.fit_min_errors)
        rows.append({'cqi': cqi, 'modulation': MOD[qm], 'Qm': qm, 'R_x1024': r1024, 'eta': eta,
                     'mcs_table': mtab, 'mcs_index': midx, 'tbs': tbs, 'n_code_blocks': n_cbs, 'n_coded_bits': G,
                     'repetition_of_rate_1_5_code': round(G / n_m, 3) if rep_idx is not None else 1.0,
                     'gamma_dB': gamma, 'sigma_dB': sigma, 'fit_rmse_log10': rmse, 'n_fit_points': n_fit,
                     'gap_to_shannon_dB': gamma - 10.0 * np.log10(2.0 ** eta - 1.0)})
        print(f"CQI {cqi:2d} {MOD[qm]:>5s} R={r1024:4d}/1024 TBS={tbs:6d}: Gamma = {gamma:7.3f} dB, "
              f"sigma = {sigma:5.3f} dB ({n_fit} fit points, {time.time() - t0:5.0f} s)", flush=True)
        write_csv(a.out + '.csv', rows)                                       # written after every CQI
        write_csv(a.out + '_curves.csv', curves)

    col = lambda key, rr=rows: np.array([r[key] for r in rr], dtype=float)
    meta = (f"# sionna {sionna.__version__}; PRBs={a.num_prbs}, symbols={a.num_ofdm_symbols}, DMRS REs/PRB="
            f"{a.num_dmrs_per_prb}, 1 layer; BP {a.bp_iter} it.; target errors {a.target_errors}, max blocks {a.max_blocks}")
    with open(a.out + '_meta.txt', 'w') as f:
        f.write(meta + "\n")
    if len(rows) == 15 and np.any(np.diff(col('gamma_dB')) <= 0):
        print("WARNING: thresholds are not strictly increasing; increase --target-errors / --max-blocks")
    bad = [r['cqi'] for r in rows if not np.isfinite(r['sigma_dB']) or r['n_fit_points'] < 4]
    if bad:
        print(f"WARNING: sigma of CQI {bad} rests on fewer than 4 link-level points (or is missing); "
              f"use a smaller --step and more --max-blocks. hatft.bler.LinkModel rejects a table with a missing sigma.")
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        cq, cs, cb = col('cqi', curves), col('snr_dB', curves), col('bler', curves)
        fig, ax = plt.subplots(figsize=(11, 5))
        for r in rows:
            m = (cq == r['cqi']) & (cb > 0)
            ln, = ax.semilogy(cs[m], cb[m], 'o', ms=3)
            if np.isfinite(r['sigma_dB']) and m.any():
                g = np.linspace(cs[m].min(), cs[m].max(), 200)
                ax.semilogy(g, model_bler(g, r['gamma_dB'], r['sigma_dB']), '-', lw=1, color=ln.get_color())
        ax.axhline(0.1, color='k', ls=':', lw=0.8)
        ax.set_ylim(5e-4, 1.2)
        ax.set_xlabel('SNR per RE [dB]')
        ax.set_ylabel('TB error rate')
        ax.grid(alpha=0.3, which='both')
        fig.savefig(a.out + '.png', dpi=200, bbox_inches='tight')
    except Exception as ex:
        print(f"[figure skipped: {ex}]")
    print(meta)
    print(f"{'cqi':>4} {'mod':>6} {'R_x1024':>8} {'eta':>7} {'mcs':>4} {'tbs':>6} {'gamma_dB':>9} {'sigma_dB':>9}")
    for r in rows:
        print(f"{r['cqi']:4d} {r['modulation']:>6s} {r['R_x1024']:8d} {r['eta']:7.4f} {r['mcs_index']:4d} {r['tbs']:6d} "
              f"{r['gamma_dB']:9.3f} {r['sigma_dB']:9.3f}")


if __name__ == "__main__":
    main()
