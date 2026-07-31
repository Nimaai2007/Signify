"""
Normalization applied to raw landmark sequences before they reach the model.

Wrist-relative normalization: re-centers hand landmarks around the wrist
point so that the model learns hand SHAPE and MOTION rather than absolute
position on screen (a signer standing slightly left/right, or closer/further
from the camera, shouldn't change the predicted gloss).

This mirrors the normalization approach carried forward from Signify.
"""

import numpy as np


def normalize_sequence(seq: np.ndarray, cfg: dict) -> np.ndarray:
    """
    seq: (T, D) raw landmark sequence as produced by landmark_extractor.py
    Applies wrist-relative normalization to the hand blocks, leaves pose and
    face blocks as-is (pose is already roughly camera-relative and is used
    for overall body/arm position, which IS meaningful signal here — unlike
    in the static-alphabet Signify case where only hand shape mattered).

    NOTE: the slicing indices below depend on the exact feature layout
    produced by landmark_extractor.py (pose, then left hand, then right hand,
    then face subset, concatenated in that order). If you change the
    extractor's output order, update this function's slicing to match.
    """
    mp_cfg = cfg["mediapipe"]
    pose_dim = mp_cfg["num_pose_landmarks"] * 4
    hand_dim = mp_cfg["num_hand_landmarks"] * 3
    face_dim = len(mp_cfg["face_landmark_subset"]) * 3

    pose_block = seq[:, :pose_dim]
    left_hand_block = seq[:, pose_dim : pose_dim + hand_dim].copy()
    right_hand_block = seq[:, pose_dim + hand_dim : pose_dim + 2 * hand_dim].copy()
    face_block = seq[:, pose_dim + 2 * hand_dim : pose_dim + 2 * hand_dim + face_dim]

    left_hand_block = _center_hand_on_wrist(left_hand_block)
    right_hand_block = _center_hand_on_wrist(right_hand_block)

    return np.concatenate([pose_block, left_hand_block, right_hand_block, face_block], axis=1)


def _center_hand_on_wrist(hand_block: np.ndarray) -> np.ndarray:
    """
    hand_block: (T, num_hand_landmarks * 3), landmark 0 is the wrist in
    MediaPipe's hand landmark ordering.
    Subtracts the wrist (x, y, z) from every landmark in the same frame.
    """
    t, d = hand_block.shape
    num_landmarks = d // 3
    reshaped = hand_block.reshape(t, num_landmarks, 3)

    wrist = reshaped[:, 0:1, :]  # (T, 1, 3), landmark index 0 = wrist
    # If wrist is all-zero (hand not detected that frame), leave that frame as-is
    # to avoid dividing meaningful zeros by a "missing" wrist.
    is_missing = np.all(wrist == 0, axis=-1, keepdims=True)
    centered = np.where(is_missing, reshaped, reshaped - wrist)

    return centered.reshape(t, d)
