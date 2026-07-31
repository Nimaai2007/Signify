"""
Extract MediaPipe Holistic landmarks (pose + both hands + a face subset)
from each video clip, saving one .npy array per clip.

Expects input layout (see download_hf_dataset.py / manual organization):
    data/raw/external/gloss_organized/<GLOSS_WORD>/clip_0001.mp4
    data/raw/external/gloss_organized/<GLOSS_WORD>/clip_0002.mp4
    ...
    (or the equivalent under data/raw/self_collected/)

Produces:
    data/interim/landmarks/<GLOSS_WORD>/clip_0001.npy   # shape: (T, D)

Where D = pose_landmarks*4 + 2*hand_landmarks*3 + face_subset*3
(4 values per pose landmark: x, y, z, visibility; 3 per hand/face landmark: x, y, z)
"""

from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp

from src.utils.path_utils import load_config, resolve_path
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)

mp_holistic = mp.solutions.holistic


def _extract_landmarks_from_results(results, cfg) -> np.ndarray:
    """Flatten one frame's MediaPipe Holistic output into a single feature vector."""
    mp_cfg = cfg["mediapipe"]

    # Pose: x, y, z, visibility per landmark
    if results.pose_landmarks:
        pose = np.array(
            [[lm.x, lm.y, lm.z, lm.visibility] for lm in results.pose_landmarks.landmark]
        ).flatten()
    else:
        pose = np.zeros(mp_cfg["num_pose_landmarks"] * 4)

    # Left hand: x, y, z per landmark
    if results.left_hand_landmarks:
        left_hand = np.array(
            [[lm.x, lm.y, lm.z] for lm in results.left_hand_landmarks.landmark]
        ).flatten()
    else:
        left_hand = np.zeros(mp_cfg["num_hand_landmarks"] * 3)

    # Right hand: x, y, z per landmark
    if results.right_hand_landmarks:
        right_hand = np.array(
            [[lm.x, lm.y, lm.z] for lm in results.right_hand_landmarks.landmark]
        ).flatten()
    else:
        right_hand = np.zeros(mp_cfg["num_hand_landmarks"] * 3)

    # Face: only a subset of points (full 468 is unnecessary and slow)
    face_subset_idx = mp_cfg["face_landmark_subset"]
    if results.face_landmarks:
        all_face = results.face_landmarks.landmark
        face = np.array(
            [[all_face[i].x, all_face[i].y, all_face[i].z] for i in face_subset_idx]
        ).flatten()
    else:
        face = np.zeros(len(face_subset_idx) * 3)

    return np.concatenate([pose, left_hand, right_hand, face])


def extract_landmarks_from_video(video_path: Path, cfg: dict) -> np.ndarray:
    """Run MediaPipe Holistic over every frame of a video, return (T, D) array."""
    mp_cfg = cfg["mediapipe"]
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise IOError(f"Could not open video file: {video_path}")

    frame_features = []
    with mp_holistic.Holistic(
        min_detection_confidence=mp_cfg["min_detection_confidence"],
        min_tracking_confidence=mp_cfg["min_tracking_confidence"],
    ) as holistic:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_rgb.flags.writeable = False
            results = holistic.process(frame_rgb)
            frame_features.append(_extract_landmarks_from_results(results, cfg))

    cap.release()

    if not frame_features:
        raise ValueError(f"No frames could be read from {video_path}. File may be corrupt or empty.")

    return np.stack(frame_features, axis=0)  # (T, D)


def process_all_videos():
    """Walk every gloss folder under raw data dirs and extract landmarks."""
    cfg = load_config()
    raw_dirs = [
        resolve_path(cfg["paths"]["raw_external_dir"]) / "gloss_organized",
        resolve_path(cfg["paths"]["raw_self_collected_dir"]),
    ]
    out_root = resolve_path(cfg["paths"]["landmarks_dir"], create=True)

    total_clips, total_failed = 0, 0

    for raw_dir in raw_dirs:
        if not raw_dir.exists():
            logger.warning(f"Raw dir not found, skipping: {raw_dir}")
            continue

        gloss_folders = [d for d in raw_dir.iterdir() if d.is_dir()]
        logger.info(f"Found {len(gloss_folders)} gloss folders under {raw_dir}")

        for gloss_dir in gloss_folders:
            gloss_name = gloss_dir.name
            out_dir = out_root / gloss_name
            out_dir.mkdir(parents=True, exist_ok=True)

            video_files = list(gloss_dir.glob("*.mp4")) + list(gloss_dir.glob("*.avi")) + list(gloss_dir.glob("*.mov"))
            for video_path in video_files:
                out_path = out_dir / (video_path.stem + ".npy")
                if out_path.exists():
                    continue  # already extracted, skip (idempotent re-runs)

                try:
                    landmarks = extract_landmarks_from_video(video_path, cfg)
                    np.save(out_path, landmarks)
                    total_clips += 1
                except Exception as e:
                    logger.error(f"Failed on {video_path}: {e}")
                    total_failed += 1

    logger.info(f"Landmark extraction complete: {total_clips} clips processed, {total_failed} failed.")


if __name__ == "__main__":
    process_all_videos()
