"""
Landmark-sequence augmentation, applied ONLY to the training split.

These are simple, defensible augmentations for landmark (not pixel) data —
they perturb coordinates/timing rather than doing image-space transforms,
since we're operating on MediaPipe keypoints, not raw frames.

None of these are guaranteed to improve accuracy for your specific dataset —
treat them as a starting toolkit and validate on your val set whether each
one helps or hurts before keeping it enabled.
"""

import numpy as np


def mirror_horizontal(seq: np.ndarray) -> np.ndarray:
    """
    Flip x-coordinates to simulate a mirrored signer (e.g. left-handed vs
    right-handed signing). Assumes x is stored as the first of every 3-or-4
    value landmark group and is normalized to roughly [0, 1] or [-1, 1].
    NOTE: this is a simplification — a fully correct mirror should also swap
    left/right hand landmark blocks with each other. Verify visually before
    trusting this for training.
    """
    mirrored = seq.copy()
    mirrored[:, 0::3] *= -1  # assumes x at every 3rd index; verify against your feature layout
    return mirrored


def add_jitter(seq: np.ndarray, noise_std: float = 0.01, rng: np.random.Generator = None) -> np.ndarray:
    """Add small Gaussian noise to simulate landmark detection jitter."""
    rng = rng or np.random.default_rng()
    noise = rng.normal(loc=0.0, scale=noise_std, size=seq.shape)
    return seq + noise


def time_warp(seq: np.ndarray, warp_factor_range=(0.85, 1.15), rng: np.random.Generator = None) -> np.ndarray:
    """
    Randomly speed up or slow down the sequence by resampling along the time
    axis, then pad/truncate back to original length by the caller.
    """
    rng = rng or np.random.default_rng()
    factor = rng.uniform(*warp_factor_range)
    t = seq.shape[0]
    new_t = max(1, int(round(t * factor)))
    indices = np.linspace(0, t - 1, new_t)
    warped = np.stack([seq[int(round(i))] for i in indices], axis=0)
    return warped


def augment_batch(X: np.ndarray, rng_seed: int = None) -> np.ndarray:
    """Apply a random augmentation to each sample in a batch (train split only)."""
    rng = np.random.default_rng(rng_seed)
    augmented = []
    for seq in X:
        choice = rng.integers(0, 3)
        if choice == 0:
            augmented.append(add_jitter(seq, rng=rng))
        elif choice == 1:
            warped = time_warp(seq, rng=rng)
            # re-pad/truncate to match original length
            t_orig = seq.shape[0]
            if warped.shape[0] >= t_orig:
                augmented.append(warped[:t_orig])
            else:
                pad = np.zeros((t_orig - warped.shape[0], seq.shape[1]), dtype=seq.dtype)
                augmented.append(np.concatenate([warped, pad], axis=0))
        else:
            augmented.append(mirror_horizontal(seq))
    return np.stack(augmented, axis=0)
