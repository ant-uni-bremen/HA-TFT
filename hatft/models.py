"""HA-TFT, the multi-output TFT and the horizon-specific TFTs of the paper (TensorFlow <= 2.15, Keras 2).

kind      network                                        output   trained on
--------  ---------------------------------------------  -------  ------------------------------------------
ha_tft    HA-TFT: horizon embedding as a second input    (B, 10)  leads 1..h_i of each window (masked MAE)
mo_tft    multi-output TFT: HA-TFT without the horizon   (B, 10)  leads 1..10 (MAE)
          embedding, same size and training budget
spec_tft  horizon-specific TFT (one network per h)       (B, 1)   lead h (MAE)

Inputs: a window of L samples with two features, [SINR (dB), elevation (deg)], both scaled with the
RobustScaler of the training samples; HA-TFT also takes the integer horizon h.
"""
import tensorflow as tf
from tensorflow.keras.layers import Concatenate, Dense, Dropout, GRU, Input, TimeDistributed
from tensorflow.keras.models import Model

from .common import ALL_KINDS, HA_KINDS, MO_KINDS, SPEC_KINDS
from .layers import HorizonEmbedding, PositionalEncoding, TransformerDecoderBlock, TransformerEncoderBlock

__all__ = ['HP', 'HorizonMaskedMAE', 'create_ha_tft', 'create_tft', 'build_model', 'model_tag',
           'ALL_KINDS', 'HA_KINDS', 'MO_KINDS', 'SPEC_KINDS']

# hyper-parameters of the Transformer-based networks (parameter table of the paper)
HP = dict(d_model=64, num_heads=4, num_layers=2, dff=128, dropout_rate=0.3)


# =============================================================================
# Loss
# =============================================================================
class HorizonMaskedMAE(tf.keras.losses.Loss):
    """Horizon-masked MAE of HA-TFT. y_true = [targets of leads 1..max_horizon, h]: the absolute errors of the
    leads j <= h are averaged; leads beyond h do not contribute to the gradient."""
    def __init__(self, max_horizon=10, name='horizon_masked_mae'):
        super().__init__(name=name)
        self.max_horizon = max_horizon

    def call(self, y_true, y_pred):
        horizon_values = y_true[:, -1]
        y_true_values = y_true[:, :-1]
        indices = tf.range(self.max_horizon, dtype=tf.float32)
        indices = tf.expand_dims(indices, 0)
        horizon_expanded = tf.expand_dims(horizon_values, 1)
        mask = tf.cast(indices < horizon_expanded, tf.float32)
        abs_error = tf.abs(y_true_values - y_pred)
        masked_error = abs_error * mask
        return tf.reduce_sum(masked_error) / (tf.reduce_sum(mask) + 1e-8)


# =============================================================================
# Networks
# =============================================================================
def create_ha_tft(input_shape, max_horizon=10, d_model=64, num_heads=4, num_layers=2, dff=128,
                  dropout_rate=0.3):
    """
    Horizon-Aware Temporal Fusion Transformer.

    Inputs : sequence_input (batch, L, 2) = [SINR, elevation];  horizon_input (batch,) integer h
    Output : (batch, max_horizon) SINR predictions of leads 1..max_horizon

    The horizon embedding e_h enters (i) a three-way gated fusion with the SINR projection and the elevation
    context and (ii) the initialisation of the decoder queries.
    """
    sequence_input = Input(shape=input_shape, name='sequence_input')
    horizon_input = Input(shape=(), dtype=tf.int32, name='horizon_input')

    sinr_input = sequence_input[:, :, 0:1]
    elev_input = sequence_input[:, :, 1:2]

    # horizon embedding, repeated over the window
    horizon_emb = HorizonEmbedding(max_horizon, d_model)(horizon_input)              # (batch, d_model)
    horizon_emb_seq = tf.expand_dims(horizon_emb, axis=1)
    horizon_emb_seq = tf.tile(horizon_emb_seq, [1, input_shape[0], 1])              # (batch, L, d_model)

    # static elevation context
    elev_context = tf.reduce_mean(elev_input, axis=1, keepdims=True)
    elev_context = Dense(d_model, activation='relu')(elev_context)
    elev_context = tf.tile(elev_context, [1, input_shape[0], 1])

    # SINR projection
    sinr_proj = Dense(d_model)(sinr_input)

    # three-way gated fusion of SINR, elevation and horizon
    combined = Concatenate()([sinr_proj, elev_context, horizon_emb_seq])
    gate = Dense(d_model, activation='sigmoid')(combined)
    x = gate * sinr_proj + (1 - gate) * (elev_context + horizon_emb_seq)

    x = PositionalEncoding(input_shape[0], d_model)(x)
    x = Dropout(dropout_rate)(x)

    # encoder: GRU + self-attention blocks
    x = GRU(d_model, return_sequences=True)(x)
    for _ in range(num_layers):
        x = TransformerEncoderBlock(d_model, num_heads, dff, dropout_rate)(x)

    # decoder: queries initialised with the last encoder state plus the horizon embedding
    decoder_init = x[:, -1:, :] + tf.expand_dims(horizon_emb, axis=1)
    decoder_input = tf.tile(decoder_init, [1, max_horizon, 1])
    decoder_input = PositionalEncoding(max_horizon, d_model)(decoder_input)
    for _ in range(num_layers):
        decoder_input = TransformerDecoderBlock(d_model, num_heads, dff, dropout_rate)(decoder_input, x)

    outputs = TimeDistributed(Dense(1))(decoder_input)
    outputs = tf.squeeze(outputs, axis=-1)                                           # (batch, max_horizon)
    return Model(inputs=[sequence_input, horizon_input], outputs=outputs, name="HA_TFT")


def create_tft(input_shape, horizon, d_model=64, num_heads=4, num_layers=2, dff=128, dropout_rate=0.3):
    """TFT without horizon embedding: two-way gated fusion of SINR and elevation, GRU + Transformer encoder,
    Transformer decoder with `horizon` outputs. horizon = 10: multi-output TFT (MO-TFT); horizon = 1:
    horizon-specific TFT (one network per h, trained on lead h)."""
    inputs = Input(shape=input_shape)

    sinr_input = inputs[:, :, 0:1]
    elev_input = inputs[:, :, 1:2]

    elev_context = tf.reduce_mean(elev_input, axis=1, keepdims=True)
    elev_context = Dense(d_model, activation='relu')(elev_context)
    elev_context = tf.tile(elev_context, [1, input_shape[0], 1])

    sinr_proj = Dense(d_model)(sinr_input)

    gate = Dense(d_model, activation='sigmoid')(Concatenate()([sinr_proj, elev_context]))
    x = gate * sinr_proj + (1 - gate) * elev_context

    x = PositionalEncoding(input_shape[0], d_model)(x)
    x = Dropout(dropout_rate)(x)
    x = GRU(d_model, return_sequences=True)(x)

    for _ in range(num_layers):
        x = TransformerEncoderBlock(d_model, num_heads, dff, dropout_rate)(x)

    decoder_init = x[:, -1:, :]
    decoder_input = tf.tile(decoder_init, [1, horizon, 1])
    decoder_input = PositionalEncoding(horizon, d_model)(decoder_input)
    for _ in range(num_layers):
        decoder_input = TransformerDecoderBlock(d_model, num_heads, dff, dropout_rate)(decoder_input, x)

    outputs = TimeDistributed(Dense(1))(decoder_input)
    outputs = tf.squeeze(outputs, axis=-1)
    return Model(inputs, outputs, name=f"TFT_{horizon}out")


def build_model(kind, L, max_horizon=10):
    """Returns (model, n_outputs, needs_horizon_input) for a window of L samples."""
    shp = (L, 2)
    if kind == 'ha_tft':
        return create_ha_tft(shp, max_horizon, **HP), max_horizon, True
    if kind == 'mo_tft':
        return create_tft(shp, max_horizon), max_horizon, False
    if kind == 'spec_tft':
        return create_tft(shp, 1), 1, False
    raise ValueError(f"unknown model kind '{kind}', choose from {ALL_KINDS}")


def model_tag(kind, labels=None, h=None, seed=0):
    """Folder name of one trained network, e.g. ha_tft__uniform__seed0, mo_tft__seed0, spec_tft__h4__seed0."""
    t = kind
    if kind in HA_KINDS:
        t += f"__{labels}"
    if kind in SPEC_KINDS:
        t += f"__h{int(h)}"
    return t + f"__seed{int(seed)}"


if __name__ == "__main__":
    for k in ALL_KINDS:
        m, n_out, needs_h = build_model(k, 300)
        print(f"{k:13s} params={m.count_params():>9,d}  outputs={n_out:>2d}  horizon_input={needs_h}")
