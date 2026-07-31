"""
Tests for landmark_extractor.py.

NOTE: these tests exercise the pure feature-flattening logic
(_extract_landmarks_from_results) using mock MediaPipe result objects rather
than real webcam/video input, so they don't require a camera or any test
video files to run in CI.
"""

import numpy as np
import pytest

from src.utils.path_utils import load_config
from src.data_pipeline.landmark_extractor import _extract_landmarks_from_results


class _FakeLandmark:
    def __init__(self, x, y, z, visibility=1.0):
        self.x, self.y, self.z, self.visibility = x, y, z, visibility


class _FakeLandmarkList:
    def __init__(self, landmarks):
        self.landmark = landmarks


class _FakeResults:
    def __init__(self, pose=None, left_hand=None, right_hand=None, face=None):
        self.pose_landmarks = pose
        self.left_hand_landmarks = left_hand
        self.right_hand_landmarks = right_hand
        self.face_landmarks = face


@pytest.fixture
def cfg():
    return load_config()


def test_all_missing_landmarks_returns_zero_vector(cfg):
    results = _FakeResults()  # nothing detected
    vector = _extract_landmarks_from_results(results, cfg)

    mp_cfg = cfg["mediapipe"]
    expected_dim = (
        mp_cfg["num_pose_landmarks"] * 4
        + mp_cfg["num_hand_landmarks"] * 3 * 2
        + len(mp_cfg["face_landmark_subset"]) * 3
    )
    assert vector.shape == (expected_dim,)
    assert np.all(vector == 0)


def test_pose_landmarks_populate_correct_slice(cfg):
    mp_cfg = cfg["mediapipe"]
    pose_landmarks = _FakeLandmarkList(
        [_FakeLandmark(0.1, 0.2, 0.3, 0.9) for _ in range(mp_cfg["num_pose_landmarks"])]
    )
    results = _FakeResults(pose=pose_landmarks)
    vector = _extract_landmarks_from_results(results, cfg)

    pose_dim = mp_cfg["num_pose_landmarks"] * 4
    pose_slice = vector[:pose_dim]
    assert np.allclose(pose_slice[:4], [0.1, 0.2, 0.3, 0.9])
    # everything after the pose block should still be zero (no hands/face detected)
    assert np.all(vector[pose_dim:] == 0)
