"""
Shared custom layers: attention pooling and masking helpers for
variable-length landmark sequences (clips are padded to max_frames, but the
padded tail shouldn't count toward the prediction).
"""

import tensorflow as tf
from tensorflow.keras import layers


class AttentionPooling(layers.Layer):
    """
    Learns a per-frame importance weight and produces a single weighted-sum
    vector over the time axis. Useful as an alternative to always taking the
    LSTM's last hidden state, especially when the sign's most informative
    frames aren't necessarily the last ones.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.score_dense = None

    def build(self, input_shape):
        # input_shape: (batch, time, features)
        self.score_dense = layers.Dense(1)
        super().build(input_shape)

    def call(self, inputs, mask=None):
        # inputs: (batch, time, features)
        scores = self.score_dense(inputs)  # (batch, time, 1)
        scores = tf.squeeze(scores, axis=-1)  # (batch, time)

        if mask is not None:
            mask_value = tf.cast(mask, scores.dtype)
            scores = scores + (1.0 - mask_value) * -1e9  # push masked positions to ~0 after softmax

        weights = tf.nn.softmax(scores, axis=1)  # (batch, time)
        weights = tf.expand_dims(weights, axis=-1)  # (batch, time, 1)

        pooled = tf.reduce_sum(inputs * weights, axis=1)  # (batch, features)
        return pooled

    def compute_mask(self, inputs, mask=None):
        # This layer collapses the time dimension, so no mask propagates onward.
        return None


def build_frame_mask(sequence_lengths, max_frames: int) -> tf.Tensor:
    """
    sequence_lengths: (batch,) int tensor of the TRUE (pre-padding) number of
    frames for each sample.
    Returns a (batch, max_frames) boolean mask, True for real frames, False
    for padded frames. Use with layers.Masking or pass explicitly to
    AttentionPooling's `mask` argument.
    """
    return tf.sequence_mask(sequence_lengths, maxlen=max_frames)
