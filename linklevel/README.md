# NR CQI thresholds by link-level simulation

`nr_cqi_thresholds.py` simulates, for each of the 15 CQIs of TS 38.214 Table 5.2.2.1-2, the 5G NR LDPC
transport-block chain (TB CRC, segmentation, LDPC of TS 38.212, rate matching, QAM) over AWGN with
[Sionna](https://github.com/NVlabs/sionna), and fits the BLER model of the paper,

    BLER_m(g) = 0.5 erfc( (g - Gamma_m) / (sqrt(2) sigma_m) + delta ),   delta = erfc^-1(0.2),

so that `Gamma_m` is the SNR at BLER = 0.1. The table of the paper (25 PRBs) is
`hatft/resources/nr_cqi_thresholds.csv`.

It needs its own environment (Sionna 1.x requires a newer TensorFlow than the `hatft` package):

```bash
python3.11 -m venv .venv-sionna && source .venv-sionna/bin/activate
pip install -r linklevel/requirements.txt
python linklevel/nr_cqi_thresholds.py --out nr_cqi_thresholds --num-prbs 25     # a GPU is recommended
```

Outputs: `<out>.csv` (one row per CQI with MCS, TBS, `gamma_dB`, `sigma_dB`, ...), `<out>_curves.csv`
(link-level points), `<out>_meta.txt` (settings) and `<out>.png`. A table written by the script can be passed to
`hatft.bler.LinkModel(thresholds=...)`.
