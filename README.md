# HA-TFT: Horizon-Aware Temporal Fusion Transformer

Code of the paper

> M. Vakilifard, C. Bockelmann, A. Dekorsy, "Horizon-Aware Temporal Fusion Transformer Architecture for Adaptive
> SINR Prediction and Proactive Link Adaptation in LEO Satellite Direct-to-Device Communications,"
> IEEE Open Journal of the Communications Society, submitted for publication.
>
> This work has been submitted to the IEEE for possible publication. Copyright may be transferred without notice, after which this version may no longer be accessible.

HA-TFT predicts the SINR of a LEO direct-to-device link at a requested horizon `h`. One network serves every
horizon of the set `calH = {1, 2, 4, 6, 8, 10}` samples: it is trained on randomly drawn horizons with a loss
masked beyond the requested horizon, and a learnable horizon embedding joins the SINR history and the elevation
context in a three-way gated fusion.

The repository contains

* `hatft/` HA-TFT, the multi-output TFT (MO-TFT) and the horizon-specific TFTs of the paper, training and testing
  on your own SINR series, and the parametric BLER model with the 5G NR CQI thresholds of the paper;
* `linklevel/` the link-level simulation (Sionna) that produced the NR CQI thresholds;
* `scripts/` training and testing of all networks in one call;
* `tests/` unit and end-to-end tests on synthetic random series.

It contains no SINR data: the networks are trained and tested on series files that you provide.

## Networks

| `--kind`   | network                                                                    | parameters (L = 300) |
|------------|----------------------------------------------------------------------------|---------------------:|
| `ha_tft`   | HA-TFT: horizon embedding as second input, 10 outputs, horizon-masked MAE  |              205,761 |
| `mo_tft`   | multi-output TFT: HA-TFT without the horizon embedding, 10 outputs, MAE    |              200,961 |
| `spec_tft` | horizon-specific TFT, one network per `h`, trained on lead `h`, MAE         |              200,961 |

`d_model = 64`, 4 heads, `d_ff = 128`, 2 encoder and 2 decoder layers, dropout 0.3; HA-TFT adds an `11 x 64`
horizon embedding. Input: a window of `L` samples (300 in the paper) of `[SINR (dB), elevation (deg)]`, scaled
with a RobustScaler fitted on the training samples.

## Installation

TensorFlow 2.12 to 2.15 (Keras 2) is required: the networks apply TensorFlow functions (`tf.tile`,
`tf.expand_dims`, ...) to Keras tensors, which Keras 3 (TensorFlow >= 2.16) rejects.

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e ".[test]"            # or pin the tested versions: pip install -r requirements.txt && pip install -e .
pytest                              # 1 to 2 minutes on a CPU
```

## Series files

Training, validation and testing each read one series file, sampled every `T_s` (10 ms in the paper), as a
NumPy archive (`.npz`) or a table (`.csv`) with these arrays (columns):

| array      | content                                                                                         |
|------------|-------------------------------------------------------------------------------------------------|
| `sinr_db`  | SINR [dB]                                                                                       |
| `elev_deg` | elevation angle of the serving satellite [deg]                                                  |
| `segment`  | optional: integer id of a contiguous segment; a new segment starts wherever the id changes      |
| `h`        | optional, for `--labels file`: training horizon label of the window whose first target is this sample |

```python
import numpy as np
np.savez('train.npz', sinr_db=sinr_db, elev_deg=elev_deg, segment=segment)   # 1-D arrays of equal length
```

A window with anchor `i` takes the samples `i-L .. i-1` as input and the SINR of the samples `i .. i+9` as the
targets of the leads 1 to 10. Every anchor whose input and ten targets lie inside one segment is used, so no window
crosses a gap, a handover or any other cut that you mark by a new segment id. A window needs `L + 10` consecutive
samples of one segment.

## Training

```bash
python -m hatft.train --train train.npz --val val.npz --out runs --kind ha_tft
python -m hatft.train --train train.npz --val val.npz --out runs --kind mo_tft
python -m hatft.train --train train.npz --val val.npz --out runs --kind spec_tft --h 4
```

Every network is trained with the procedure of the paper: Adam, cosine learning-rate decay from `1e-3` to `1e-7`
over (epochs x steps per epoch), batch 512, an epoch cap of 300, early stopping on the validation loss with
patience 15, and the weights of the best validation epoch (`--lr`, `--lr-alpha`, `--batch`, `--epochs`,
`--patience`, `--L`; `--stride k` uses every k-th training window for quick tests).

Training labels of HA-TFT (`--labels`):

* `uniform` (default, the paper): the horizon of every training and validation window is drawn uniformly from
  `calH`;
* `rtt`: the delay floor of the window, `H_RTT = 1 + 2.5 (1/sin(theta) - 1) + 0.3 |theta_dot|` samples (`theta`
  in deg, clipped below at 15 deg; `theta_dot` in deg/s; clipped to [1, 10]) rounded up into `calH`, with the
  elevation of the window's first target sample and its change over one sample (`--ts-ms`, default 10);
* `file`: the array `h` of the series files (training and validation).

Seeds (`--seed`, `--seeding`): with `paper` (default), the global TensorFlow and NumPy seeds are reset to 1234 just
before `mo_tft` and `spec_tft` are built, as happened in the runs of the paper; `--seed` then sets the weight
initialisation and the batch order of these networks, but not their dropout masks. With `strict`, `--seed` sets
all three for every network. The two settings give the same result for `ha_tft`.

In batch jobs, `HATFT_REQUIRE_GPU=1` stops a run at once if TensorFlow sees no GPU.

Output in `runs/<tag>/` (e.g. `ha_tft__uniform__seed0`, `mo_tft__seed0`, `spec_tft__h4__seed0`):
`best.weights.h5`, `model.keras`, `scaler.json`, `history.json`, `run_config.json`, `training_log.csv` and, for
HA-TFT, `label_counts.csv`. A network that is already trained is skipped.

## Testing

```bash
python -m hatft.test --model runs/ha_tft__uniform__seed0 --data test.npz
```

Output in `runs/<tag>/test_<name of the data file>/`:

* `predictions.npz`: `anchor` (N,), `target_db` (N, 10) and `pred_db` in dB, of shape (N, 6, 10) for HA-TFT
  (`[k, l-1]` = lead-`l` output when queried with `h = calH[k]`), (N, 10) for MO-TFT and (N, 1) for a
  horizon-specific TFT (its lead-`h` output);
* `metrics.csv`: RMSE and MAE in dB at lead `h`, for HA-TFT queried with `h` (`h` in `calH`), for MO-TFT at every
  lead 1 to 10, and for a horizon-specific TFT at its own `h`.

## All networks in one call

```bash
bash scripts/train_and_test.sh train.npz val.npz test.npz runs 0          # seed 0; options of hatft.train may follow
```

trains HA-TFT, MO-TFT and the six horizon-specific TFTs and tests them on `test.npz`.

## Using the code from Python

CQI selection with a back-off and the resulting BLER and spectral efficiency:

```python
import numpy as np
from hatft.bler import LinkModel
lm = LinkModel()                                      # NR thresholds of the paper (hatft/resources), BLER target 0.1
predicted_sinr_db, true_sinr_db, backoff_db = np.array([5.0, 12.0]), np.array([4.0, 13.5]), 1.0
cqi = lm.sel_cqi(predicted_sinr_db - backoff_db)      # m* = max{m : Gamma_m <= predicted - backoff}
se = lm.se(cqi, lm.bler(true_sinr_db, cqi))           # eta_m (1 - BLER), 0 without transmission
```

A trained network:

```python
from hatft.models import build_model
model, _, _ = build_model('ha_tft', 300)
model.load_weights('runs/ha_tft__uniform__seed0/best.weights.h5')
# inputs: {'sequence_input': (B, 300, 2) scaled with scaler.json, 'horizon_input': (B,) int}; outputs (B, 10)
```

## NR CQI thresholds

`hatft/resources/nr_cqi_thresholds.csv` holds the thresholds `Gamma_m` and slopes `sigma_m` of the 15 CQIs, from
link-level simulation of the NR LDPC transport-block chain over AWGN (25 PRBs). `linklevel/` contains the script
that produced them; it runs in its own environment with Sionna, see `linklevel/README.md`.

## Citation

If you use this code, please cite the paper (the reference will be completed on publication):

```bibtex
@article{vakilifard_hatft,
  author  = {Vakilifard, Mohammadamin and Bockelmann, Carsten and Dekorsy, Armin},
  title   = {Horizon-Aware Temporal Fusion Transformer Architecture for Adaptive {SINR} Prediction and Proactive
             Link Adaptation in {LEO} Satellite Direct-to-Device Communications},
  journal = {IEEE Open Journal of the Communications Society},
  note    = {submitted for publication}
}
```

## License

MIT, see `LICENSE`.
