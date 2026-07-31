import numpy as np
import pytest

from src.data_pipeline.sequence_builder import pad_or_truncate


def test_pad_short_sequence():
    seq = np.ones((10, 5))
    padded = pad_or_truncate(seq, max_frames=20)
    assert padded.shape == (20, 5)
    assert np.all(padded[:10] == 1)
    assert np.all(padded[10:] == 0)


def test_truncate_long_sequence():
    seq = np.ones((30, 5))
    truncated = pad_or_truncate(seq, max_frames=20)
    assert truncated.shape == (20, 5)
    assert np.all(truncated == 1)


def test_exact_length_sequence_unchanged():
    seq = np.arange(20 * 5).reshape(20, 5).astype(float)
    result = pad_or_truncate(seq, max_frames=20)
    assert np.array_equal(result, seq)
