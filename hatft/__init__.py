"""HA-TFT: Horizon-Aware Temporal Fusion Transformer for SINR prediction in LEO direct-to-device links.

Modules
-------
common   constants (horizon set, sampling period), delay floor H_RTT, I/O helpers
windows  series files: reading, windows inside contiguous segments, scaling
layers   Keras layers: horizon embedding, positional encoding, Transformer encoder and decoder blocks
models   HA-TFT, multi-output TFT (MO-TFT) and horizon-specific TFT
train    command-line training of one network on your series files
test     command-line test of one trained network: predictions, RMSE and MAE per lead
bler     parametric BLER model, CQI selection and spectral efficiency with NR link-level thresholds

`common`, `windows` and `bler` do not import TensorFlow.
"""
__version__ = "1.0.0"
