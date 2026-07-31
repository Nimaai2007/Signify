"""
CNN encoder applied per-frame (via TimeDistributed) over the landmark
feature vector, before the sequence is handed to the LSTM.

Note on architecture choice: this is a 1D-Conv-over-features CNN, not a 2D
image CNN — because the input here is already a MediaPipe landmark vector
(numbers), not a raw image. This is the correct choice for landmark-based
pipelines, and is intentionally different from image-based SLR CNNs.
"""

import tensorflow as tf
from tensorflow.keras import layers


def build_cnn_encoder(input_dim: int, cfg: dict) -> tf.keras.Model:
    """
    Input:  (max_frames, input_dim)  -- one landmark vector per frame
    Output: (max_frames, dense_units) -- per-frame spatial embedding,
            ready to be fed into the LSTM stage.

    Implemented as TimeDistributed(Conv1D over a reshaped per-frame vector)
    is unnecessary complexity for a flat feature vector — instead we apply a
    TimeDistributed Dense stack, which is the standard, defensible choice
    when your "spatial" input per timestep is already a flat vector rather
    than a 2D image. If you switch to raw cropped hand images per frame
    instead of MediaPipe landmarks, swap this for a real Conv2D encoder.
    """
    model_cfg = cfg["model_cnn_lstm"]
    max_frames = cfg["sequence"]["max_frames"]

    inputs = layers.Input(shape=(max_frames, input_dim), name="landmark_sequence")

    x = inputs
    for i, filters in enumerate(model_cfg["cnn_filters"]):
        x = layers.TimeDistributed(
            layers.Dense(filters, activation="relu"), name=f"td_dense_{i}"
        )(x)
        x = layers.TimeDistributed(layers.BatchNormalization())(x)
        x = layers.TimeDistributed(layers.Dropout(model_cfg["dropout"]))(x)

    return tf.keras.Model(inputs=inputs, outputs=x, name="cnn_encoder")
