"""
BiLSTM stack that consumes the CNN-encoded per-frame features and produces
either:
  (a) a single sequence-level gloss prediction (fixed-vocabulary classification,
      one gloss per clip) — the default, simpler mode, or
  (b) a per-frame logit sequence suitable for CTC decoding (continuous,
      multi-gloss-per-clip recognition) — controlled by cfg["model_cnn_lstm"]["use_ctc_loss"].

Start with mode (a) — it's simpler to train, debug, and grade. Mode (b) is
the "real" continuous-recognition setup (multiple glosses per clip, unknown
alignment) but needs CTC loss, a blank token, and considerably more data to
train reliably. The mode switch is here so you can grow into it without
rewriting the model.
"""

import tensorflow as tf
from tensorflow.keras import layers


def build_lstm_head(cnn_output, num_classes: int, cfg: dict) -> tf.keras.layers.Layer:
    model_cfg = cfg["model_cnn_lstm"]
    x = cnn_output

    lstm_units_list = model_cfg["lstm_units"]
    for i, units in enumerate(lstm_units_list):
        return_sequences = model_cfg["use_ctc_loss"] or (i < len(lstm_units_list) - 1)
        lstm_layer = layers.LSTM(units, return_sequences=return_sequences, dropout=model_cfg["dropout"])
        if model_cfg["bidirectional"]:
            lstm_layer = layers.Bidirectional(lstm_layer)
        x = lstm_layer(x)

    if model_cfg["use_ctc_loss"]:
        # Per-frame logits over (num_classes + 1) for the CTC blank token
        outputs = layers.TimeDistributed(
            layers.Dense(num_classes + 1, activation="softmax"), name="ctc_logits"
        )(x)
    else:
        # Single clip-level classification
        x = layers.Dense(model_cfg["dense_units"], activation="relu")(x)
        x = layers.Dropout(model_cfg["dropout"])(x)
        outputs = layers.Dense(num_classes, activation="softmax", name="gloss_output")(x)

    return outputs
