"""
Fine-tuning loop for the optional Stage B seq2seq model (t5-small by
default). See src/nlp/seq2seq_gloss2text.py for the honest caveats about
data volume requirements before using this.

This script will refuse to run unless cfg["nlp"]["enable_seq2seq"] is True,
to avoid accidentally burning compute/time on a stretch-goal component
before the Stage A model (the actual core deliverable) is working.
"""

import json

import tensorflow as tf

from src.utils.path_utils import load_config, resolve_path
from src.utils.logging_utils import get_logger
from src.nlp.seq2seq_gloss2text import (
    load_paired_dataset,
    build_model_and_tokenizer,
    prepare_training_data,
    translate,
)
from src.training.metrics import compute_bleu

logger = get_logger(__name__)


def main():
    cfg = load_config()

    if not cfg["nlp"]["enable_seq2seq"]:
        logger.error(
            "cfg['nlp']['enable_seq2seq'] is False. Set it to true in "
            "config/config.yaml only once you have a verified paired "
            "gloss->English dataset (see seq2seq_gloss2text.py docstring). "
            "Exiting without training."
        )
        return

    nlp_cfg = cfg["nlp"]
    paired_csv = resolve_path("data/vocab/gloss_to_english_pairs.csv")

    df = load_paired_dataset(paired_csv)
    if len(df) < 200:
        logger.warning(
            f"Only {len(df)} paired examples found. Fine-tuning a seq2seq "
            "model on this little data is unlikely to beat the rule-based "
            "baseline in grammar_rules.py — proceeding anyway, but treat "
            "results with appropriate skepticism and compare BLEU scores "
            "directly against the rule-based baseline before choosing one."
        )

    # Simple train/val split for the seq2seq fine-tuning
    split_idx = int(len(df) * 0.85)
    train_df, val_df = df.iloc[:split_idx], df.iloc[split_idx:]

    model, tokenizer = build_model_and_tokenizer(cfg)
    train_inputs, train_targets = prepare_training_data(train_df, tokenizer)

    optimizer = tf.keras.optimizers.Adam(learning_rate=nlp_cfg["seq2seq_learning_rate"])
    model.compile(optimizer=optimizer)

    logger.info("Starting seq2seq fine-tuning...")
    model.fit(
        x={"input_ids": train_inputs["input_ids"], "attention_mask": train_inputs["attention_mask"]},
        y=train_targets["input_ids"],
        batch_size=nlp_cfg["seq2seq_batch_size"],
        epochs=nlp_cfg["seq2seq_epochs"],
    )

    # Evaluate BLEU on held-out val split
    hypotheses = [translate(gloss.split(), model, tokenizer) for gloss in val_df["gloss_sequence"]]
    references = list(val_df["english_sentence"])
    bleu_score = compute_bleu(references, hypotheses)
    logger.info(f"Seq2seq val BLEU: {bleu_score:.2f}")

    model_out_dir = resolve_path(cfg["paths"]["gloss2text_model_dir"], create=True)
    model.save_pretrained(str(model_out_dir))
    tokenizer.save_pretrained(str(model_out_dir))

    with open(model_out_dir / "eval_bleu.json", "w") as f:
        json.dump({"bleu": bleu_score, "num_val_examples": len(val_df)}, f, indent=2)

    logger.info(f"Seq2seq model saved to {model_out_dir}")


if __name__ == "__main__":
    main()
