"""
Decode model output logits into a gloss sequence (list of predicted words).

Two modes, matching cfg["model_cnn_lstm"]["use_ctc_loss"]:
  - Non-CTC (default): each clip -> single softmax over the gloss vocab ->
    argmax -> one gloss per clip. Trivial "decoding" (just argmax).
  - CTC: per-frame logits -> CTC greedy/beam decode -> collapsed gloss
    sequence (handles repeated frames + blank tokens).

For a genuinely continuous SLR system (multiple signs per unsegmented video
stream), you eventually want the CTC path, since it doesn't require you to
pre-segment video into one-gloss-per-clip. The non-CTC path is the simpler
starting point and matches the default data pipeline (one gloss folder per
clip) built in this project.
"""

import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from src.utils.path_utils import load_config, resolve_path
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


def load_vocab() -> dict:
    cfg = load_config()
    vocab_path = resolve_path(cfg["paths"]["vocab_path"])
    with open(vocab_path, "r") as f:
        vocab = json.load(f)
    return vocab


def invert_vocab(vocab: dict) -> dict:
    return {v: k for k, v in vocab.items()}


def decode_single_clip(logits: np.ndarray, id_to_gloss: dict, confidence_threshold: float = 0.0):
    """
    logits: (num_classes,) softmax output for ONE clip (non-CTC mode).
    Returns (gloss_string_or_None, confidence_float).
    """
    pred_id = int(np.argmax(logits))
    confidence = float(logits[pred_id])
    if confidence < confidence_threshold:
        return None, confidence
    return id_to_gloss.get(pred_id, "<UNK>"), confidence


def ctc_greedy_decode(logits_sequence: np.ndarray, id_to_gloss: dict, blank_index: int):
    """
    logits_sequence: (T, num_classes + 1) per-frame softmax output (CTC mode).
    blank_index: the index reserved for the CTC blank token (== num_classes).

    Greedy CTC decode: argmax per frame, then collapse repeated consecutive
    tokens and drop blanks. This is a simplified decode — a beam search
    decoder (see tf.nn.ctc_beam_search_decoder) will generally do better and
    is worth switching to once the greedy version works end-to-end.
    """
    frame_preds = np.argmax(logits_sequence, axis=-1)  # (T,)

    collapsed = []
    prev = None
    for token_id in frame_preds:
        if token_id != prev and token_id != blank_index:
            collapsed.append(token_id)
        prev = token_id

    return [id_to_gloss.get(int(t), "<UNK>") for t in collapsed]


def decode_batch(model_output: np.ndarray, cfg: dict):
    """
    Dispatch to the right decode path based on config. Returns a list of
    gloss sequences (each a list of one or more gloss strings, one list per
    input sample in the batch).
    """
    vocab = load_vocab()
    id_to_gloss = invert_vocab(vocab)

    if cfg["model_cnn_lstm"]["use_ctc_loss"]:
        blank_index = len(vocab)  # reserved last index, see lstm_sequence_model.py
        return [
            ctc_greedy_decode(sample_logits, id_to_gloss, blank_index)
            for sample_logits in model_output
        ]
    else:
        results = []
        threshold = cfg["inference"]["prediction_confidence_threshold"]
        for sample_logits in model_output:
            gloss, conf = decode_single_clip(sample_logits, id_to_gloss, threshold)
            results.append([gloss] if gloss else [])
        return results
