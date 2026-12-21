"""Keras layers of HA-TFT, MO-TFT and the horizon-specific TFTs (TensorFlow <= 2.15, Keras 2)."""
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.initializers import glorot_uniform
from tensorflow.keras.layers import Dense, Dropout, LayerNormalization, MultiHeadAttention


@keras.utils.register_keras_serializable(package='hatft')
class HorizonEmbedding(layers.Layer):
    """Learnable embedding of the prediction horizon h: one d_model-vector per horizon value.
    The table has max_horizon + 1 rows, indexed directly by h = 0 .. max_horizon."""
    def __init__(self, max_horizon=10, d_model=64, **kwargs):
        super().__init__(**kwargs)
        self.max_horizon = max_horizon
        self.d_model = d_model

    def build(self, input_shape):
        self.horizon_embedding = self.add_weight(
            name='horizon_embedding',
            shape=(self.max_horizon + 1, self.d_model),
            initializer='glorot_uniform',
            trainable=True
        )
        super().build(input_shape)

    def call(self, horizon):
        """horizon: integer tensor (batch,) -> embedding (batch, d_model)."""
        return tf.gather(self.horizon_embedding, horizon)

    def get_config(self):
        config = super().get_config()
        config.update({"max_horizon": self.max_horizon, "d_model": self.d_model})
        return config

    @classmethod
    def from_config(cls, config):
        return cls(**config)


@keras.utils.register_keras_serializable(package='hatft')
class PositionalEncoding(layers.Layer):
    """Sinusoidal positional encoding."""
    def __init__(self, max_len, d_model, **kwargs):
        super().__init__(**kwargs)
        self.max_len = max_len
        self.d_model = d_model

        position = np.arange(max_len)[:, np.newaxis]
        div_term = np.exp(np.arange(0, d_model, 2) * (-np.log(10000.0) / d_model))

        pe = np.zeros((max_len, d_model))
        pe[:, 0::2] = np.sin(position * div_term)
        pe[:, 1::2] = np.cos(position * div_term)

        self.pe = tf.constant(pe, dtype=tf.float32)

    def call(self, x):
        seq_len = tf.shape(x)[1]
        return x + self.pe[:seq_len, :]

    def get_config(self):
        config = super().get_config()
        config.update({"max_len": self.max_len, "d_model": self.d_model})
        return config

    @classmethod
    def from_config(cls, config):
        return cls(**config)


@keras.utils.register_keras_serializable(package='hatft')
class TransformerEncoderBlock(layers.Layer):
    """Transformer encoder block: multi-head self-attention and feed-forward network, each with dropout,
    a residual connection and layer normalisation."""
    def __init__(self, d_model, num_heads, dff, dropout_rate=0.1, **kwargs):
        super().__init__(**kwargs)
        self.d_model = d_model
        self.num_heads = num_heads
        self.dff = dff
        self.dropout_rate = dropout_rate

    def build(self, input_shape):
        self.mha = MultiHeadAttention(
            num_heads=self.num_heads,
            key_dim=self.d_model // self.num_heads,
            dropout=self.dropout_rate
        )
        self.ffn = keras.Sequential([
            Dense(self.dff, activation='relu', kernel_initializer=glorot_uniform()),
            Dropout(self.dropout_rate),
            Dense(self.d_model, kernel_initializer=glorot_uniform())
        ])
        self.layernorm1 = LayerNormalization(epsilon=1e-6)
        self.layernorm2 = LayerNormalization(epsilon=1e-6)
        self.dropout1 = Dropout(self.dropout_rate)
        self.dropout2 = Dropout(self.dropout_rate)
        super().build(input_shape)

    def call(self, x, training=False):
        attn_output = self.mha(x, x, x, training=training)
        attn_output = self.dropout1(attn_output, training=training)
        out1 = self.layernorm1(x + attn_output)
        ffn_output = self.ffn(out1)
        ffn_output = self.dropout2(ffn_output, training=training)
        return self.layernorm2(out1 + ffn_output)

    def get_config(self):
        config = super().get_config()
        config.update({
            "d_model": self.d_model, "num_heads": self.num_heads,
            "dff": self.dff, "dropout_rate": self.dropout_rate
        })
        return config

    @classmethod
    def from_config(cls, config):
        return cls(**config)


@keras.utils.register_keras_serializable(package='hatft')
class TransformerDecoderBlock(layers.Layer):
    """Transformer decoder block: masked (causal) self-attention, cross-attention to the encoder output and
    feed-forward network, each with dropout, a residual connection and layer normalisation."""
    def __init__(self, d_model, num_heads, dff, dropout_rate=0.1, **kwargs):
        super().__init__(**kwargs)
        self.d_model = d_model
        self.num_heads = num_heads
        self.dff = dff
        self.dropout_rate = dropout_rate

    def build(self, input_shape):
        self.masked_mha = MultiHeadAttention(
            num_heads=self.num_heads,
            key_dim=self.d_model // self.num_heads,
            dropout=self.dropout_rate
        )
        self.cross_mha = MultiHeadAttention(
            num_heads=self.num_heads,
            key_dim=self.d_model // self.num_heads,
            dropout=self.dropout_rate
        )
        self.ffn = keras.Sequential([
            Dense(self.dff, activation='relu', kernel_initializer=glorot_uniform()),
            Dropout(self.dropout_rate),
            Dense(self.d_model, kernel_initializer=glorot_uniform())
        ])
        self.layernorm1 = LayerNormalization(epsilon=1e-6)
        self.layernorm2 = LayerNormalization(epsilon=1e-6)
        self.layernorm3 = LayerNormalization(epsilon=1e-6)
        self.dropout1 = Dropout(self.dropout_rate)
        self.dropout2 = Dropout(self.dropout_rate)
        self.dropout3 = Dropout(self.dropout_rate)
        super().build(input_shape)

    def call(self, x, encoder_output, training=False, use_causal_mask=True):
        attn1 = self.masked_mha(query=x, key=x, value=x,
                                use_causal_mask=use_causal_mask, training=training)
        attn1 = self.dropout1(attn1, training=training)
        out1 = self.layernorm1(x + attn1)

        attn2 = self.cross_mha(query=out1, key=encoder_output, value=encoder_output,
                               training=training)
        attn2 = self.dropout2(attn2, training=training)
        out2 = self.layernorm2(out1 + attn2)

        ffn_output = self.ffn(out2)
        ffn_output = self.dropout3(ffn_output, training=training)
        return self.layernorm3(out2 + ffn_output)

    def get_config(self):
        config = super().get_config()
        config.update({
            "d_model": self.d_model, "num_heads": self.num_heads,
            "dff": self.dff, "dropout_rate": self.dropout_rate
        })
        return config

    @classmethod
    def from_config(cls, config):
        return cls(**config)
