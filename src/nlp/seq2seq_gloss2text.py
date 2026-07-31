"""
Optional Stage B upgrade: fine-tune a small seq2seq model (default: t5-small)
to translate gloss sequences directly into fluent English, instead of (or in
addition to) the rule-based baseline in grammar_rules.py.

DO NOT enable this (cfg["nlp"]["enable_seq2seq"]) until you have:
  1. A real, reasonably-sized set of PAIRED (gloss_sequence, english_sentence)
     examples. Rule-based output from grammar_rules.py does NOT count as
     real training data — training on your own rules' output just teaches
     the model to imitate the rules, not to translate better than them.
  2. Verified those pairs are correct (not machine-generated guesses).

Realistic expectation, stated plainly: fine-tuning t5-small on a small
academic-project-sized paired corpus (tens to low hundreds of examples) will
likely NOT reach strong BLEU scores — seq2seq translation models generally
need substantially more paired data than that. Treat this file as a stretch
goal / research extension, and report its BLEU score honestly next to the
rule-based baseline's, rather than assuming it will outperform it.
"""

from pathlib import Path

import numpy as np
from transformers import (
    T5Tokenizer,
    TFT5ForConditionalGeneration,
)

from src.utils.path_utils import load_config, resolve_path
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


def load_paired_dataset(csv_path: Path):
    """
    Expects a CSV with columns: gloss_sequence, english_sentence
    e.g.:
        gloss_sequence,english_sentence
        "ME GO STORE","I am going to the store"

    You must create this file yourself from real annotated data — it is not
    generated automatically anywhere else in this project.
    """
    import pandas as pd

    if not csv_path.exists():
        raise FileNotFoundError(
            f"Paired gloss->English dataset not found at {csv_path}. "
            "This file must be created manually from verified annotated data "
            "before training the seq2seq model — see this module's docstring."
        )
    df = pd.read_csv(csv_path)
    required_cols = {"gloss_sequence", "english_sentence"}
    if not required_cols.issubset(df.columns):
        raise KeyError(f"Expected columns {required_cols}, found {list(df.columns)}")
    return df


def build_model_and_tokenizer(cfg: dict):
    model_name = cfg["nlp"]["seq2seq_base_model"]
    logger.info(f"Loading base model '{model_name}' for fine-tuning...")
    tokenizer = T5Tokenizer.from_pretrained(model_name)
    model = TFT5ForConditionalGeneration.from_pretrained(model_name)
    return model, tokenizer


def prepare_training_data(df, tokenizer, max_input_len=32, max_target_len=32):
    """Tokenize gloss sequences (input) and English sentences (target)."""
    inputs = tokenizer(
        [f"translate gloss to english: {g}" for g in df["gloss_sequence"]],
        max_length=max_input_len,
        padding="max_length",
        truncation=True,
        return_tensors="tf",
    )
    targets = tokenizer(
        list(df["english_sentence"]),
        max_length=max_target_len,
        padding="max_length",
        truncation=True,
        return_tensors="tf",
    )
    return inputs, targets


def translate(gloss_sequence, model, tokenizer, max_length=32) -> str:
    """Run inference: gloss token list -> English sentence string."""
    gloss_str = " ".join(gloss_sequence)
    input_text = f"translate gloss to english: {gloss_str}"
    input_ids = tokenizer(input_text, return_tensors="tf").input_ids
    output_ids = model.generate(input_ids, max_length=max_length)
    return tokenizer.decode(output_ids[0], skip_special_tokens=True)


if __name__ == "__main__":
    cfg = load_config()
    if not cfg["nlp"]["enable_seq2seq"]:
        logger.warning(
            "cfg['nlp']['enable_seq2seq'] is False. This script is a stretch-goal "
            "component — read this file's docstring before enabling it."
        )
    else:
        paired_csv = resolve_path("data/vocab/gloss_to_english_pairs.csv")
        df = load_paired_dataset(paired_csv)
        model, tokenizer = build_model_and_tokenizer(cfg)
        logger.info(f"Loaded {len(df)} paired examples. Proceed to train_gloss2text.py for the training loop.")
