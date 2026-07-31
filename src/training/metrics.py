"""
Metrics, deliberately kept in one shared module so Stage A (recognition) and
Stage B (translation) are always reported separately and consistently:

  - Stage A (SLR):  accuracy, Word Error Rate (WER) — jiwer library
  - Stage B (SLT):  BLEU — sacrebleu library

Never blend these into a single "accuracy" number in reports — they measure
different things and conflating them hides which stage is actually failing.
"""

from typing import List

import jiwer
import sacrebleu
import numpy as np


def compute_clip_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Simple exact-match accuracy for the single-gloss-per-clip case."""
    return float(np.mean(y_true == y_pred))


def compute_wer(reference_gloss_sequences: List[str], hypothesis_gloss_sequences: List[str]) -> float:
    """
    Word Error Rate between predicted and true gloss sequences.
    Both args are lists of space-joined gloss strings, e.g.:
        reference_gloss_sequences = ["ME GO STORE", "YOU WANT EAT"]
        hypothesis_gloss_sequences = ["ME GO STORE", "YOU EAT"]
    """
    return jiwer.wer(reference_gloss_sequences, hypothesis_gloss_sequences)


def compute_bleu(reference_sentences: List[str], hypothesis_sentences: List[str]) -> float:
    """
    Corpus-level BLEU score for translated English sentences vs. reference
    (ground-truth) English sentences.
    sacrebleu expects references as a list of lists (supports multiple refs
    per hypothesis) — we wrap single-reference lists accordingly.
    """
    bleu = sacrebleu.corpus_bleu(hypothesis_sentences, [reference_sentences])
    return bleu.score


def summarize_metrics(
    y_true_ids: np.ndarray,
    y_pred_ids: np.ndarray,
    reference_glosses: List[str] = None,
    hypothesis_glosses: List[str] = None,
    reference_english: List[str] = None,
    hypothesis_english: List[str] = None,
) -> dict:
    """Convenience wrapper to compute whichever metrics have inputs provided."""
    results = {"clip_accuracy": compute_clip_accuracy(y_true_ids, y_pred_ids)}

    if reference_glosses is not None and hypothesis_glosses is not None:
        results["wer"] = compute_wer(reference_glosses, hypothesis_glosses)

    if reference_english is not None and hypothesis_english is not None:
        results["bleu"] = compute_bleu(reference_english, hypothesis_english)

    return results
