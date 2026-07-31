"""
Build fixed-length, padded sequences from extracted landmarks, and produce
the train/val/test splits + gloss vocabulary that training scripts consume.

Input:  data/interim/landmarks/<GLOSS>/clip_xxxx.npy   (T_variable, D)
Output: data/processed/{train,val,test}/X.npy  (N, max_frames, D)
        data/processed/{train,val,test}/y.npy  (N,)  -- integer gloss ids
        data/vocab/gloss_vocab.json             -- gloss <-> id mapping
"""

import json
from pathlib import Path

import numpy as np

from src.utils.path_utils import load_config, resolve_path
from src.utils.logging_utils import get_logger
from src.data_pipeline.dataset_split import stratified_split
from src.features.normalize import normalize_sequence

logger = get_logger(__name__)


def pad_or_truncate(seq: np.ndarray, max_frames: int) -> np.ndarray:
    """Pad with zeros at the end, or truncate, so every sequence has the same T."""
    t, d = seq.shape
    if t == max_frames:
        return seq
    if t > max_frames:
        return seq[:max_frames]
    pad = np.zeros((max_frames - t, d), dtype=seq.dtype)
    return np.concatenate([seq, pad], axis=0)


def build_vocab(landmarks_root: Path) -> dict:
    """Scan gloss folder names to build a stable gloss -> integer id mapping."""
    gloss_names = sorted([d.name for d in landmarks_root.iterdir() if d.is_dir()])
    if not gloss_names:
        raise ValueError(
            f"No gloss folders found under {landmarks_root}. "
            "Run landmark_extractor.py first."
        )
    vocab = {gloss: idx for idx, gloss in enumerate(gloss_names)}
    logger.info(f"Built vocabulary with {len(vocab)} glosses.")
    return vocab


def load_all_samples(landmarks_root: Path, vocab: dict, cfg: dict):
    """Load every .npy file, normalize, pad, and pair with its integer label."""
    seq_cfg = cfg["sequence"]
    samples, labels = [], []

    for gloss_name, gloss_id in vocab.items():
        gloss_dir = landmarks_root / gloss_name
        npy_files = list(gloss_dir.glob("*.npy"))
        if not npy_files:
            logger.warning(f"No samples found for gloss '{gloss_name}', skipping.")
            continue

        for npy_path in npy_files:
            raw_seq = np.load(npy_path)
            if seq_cfg["frame_sample_stride"] > 1:
                raw_seq = raw_seq[:: seq_cfg["frame_sample_stride"]]

            normalized = normalize_sequence(raw_seq, cfg) if seq_cfg["normalize_wrist_relative"] else raw_seq
            padded = pad_or_truncate(normalized, seq_cfg["max_frames"])

            samples.append(padded)
            labels.append(gloss_id)

    if not samples:
        raise ValueError("No samples were loaded at all. Check landmarks_dir contents.")

    X = np.stack(samples, axis=0)
    y = np.array(labels, dtype=np.int64)
    logger.info(f"Loaded {X.shape[0]} total samples, feature dim = {X.shape[2]}.")
    return X, y


def save_split(X, y, out_dir: Path, split_name: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "X.npy", X)
    np.save(out_dir / "y.npy", y)
    logger.info(f"Saved {split_name} split: X={X.shape}, y={y.shape} -> {out_dir}")


def main():
    cfg = load_config()
    landmarks_root = resolve_path(cfg["paths"]["landmarks_dir"])
    vocab_path = resolve_path(cfg["paths"]["vocab_path"], create=True)

    vocab = build_vocab(landmarks_root)
    with open(vocab_path, "w") as f:
        json.dump(vocab, f, indent=2)
    logger.info(f"Saved vocab to {vocab_path}")

    X, y = load_all_samples(landmarks_root, vocab, cfg)

    # NOTE: for a real signer-independent evaluation, split by SIGNER ID if your
    # dataset provides one, not just randomly by clip — random splits can leak
    # the same signer into train and test, inflating reported accuracy.
    # stratified_split() below does a random stratified split as a reasonable
    # default; swap in a signer-aware split if your metadata supports it.
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = stratified_split(
        X, y, val_size=0.15, test_size=0.15, seed=cfg["project"]["seed"]
    )

    save_split(X_train, y_train, resolve_path(cfg["paths"]["processed_train_dir"]), "train")
    save_split(X_val, y_val, resolve_path(cfg["paths"]["processed_val_dir"]), "val")
    save_split(X_test, y_test, resolve_path(cfg["paths"]["processed_test_dir"]), "test")


if __name__ == "__main__":
    main()
