"""
Train Stage A: the CNN+LSTM gloss recognition model.

Loads the processed train/val splits (produced by sequence_builder.py),
builds the model (cnn_lstm_hybrid.py), trains with early stopping and
checkpointing, and reports accuracy + WER on the held-out val set.
"""

import json

import numpy as np
import tensorflow as tf

from src.utils.path_utils import load_config, resolve_path
from src.utils.logging_utils import get_logger
from src.models.cnn_lstm_hybrid import build_cnn_lstm_model
from src.training.metrics import compute_clip_accuracy, compute_wer

logger = get_logger(__name__)


def load_split(split_dir):
    X = np.load(split_dir / "X.npy")
    y = np.load(split_dir / "y.npy")
    return X, y


def main():
    cfg = load_config()
    model_cfg = cfg["model_cnn_lstm"]

    train_dir = resolve_path(cfg["paths"]["processed_train_dir"])
    val_dir = resolve_path(cfg["paths"]["processed_val_dir"])
    model_out_dir = resolve_path(cfg["paths"]["cnn_lstm_model_dir"], create=True)
    vocab_path = resolve_path(cfg["paths"]["vocab_path"])

    logger.info("Loading processed train/val splits...")
    X_train, y_train = load_split(train_dir)
    X_val, y_val = load_split(val_dir)

    with open(vocab_path, "r") as f:
        vocab = json.load(f)
    num_classes = len(vocab)
    input_dim = X_train.shape[-1]

    logger.info(f"input_dim={input_dim}, num_classes={num_classes}, "
                f"train_samples={X_train.shape[0]}, val_samples={X_val.shape[0]}")

    if model_cfg["use_ctc_loss"]:
        raise NotImplementedError(
            "use_ctc_loss=True requires a custom training loop with explicit "
            "input/label length tensors (tf.keras.backend.ctc_batch_cost or "
            "tf.nn.ctc_loss), which is NOT implemented in this starter script. "
            "Keep use_ctc_loss=False until you've built that custom loop, or "
            "extend this function accordingly."
        )

    model = build_cnn_lstm_model(input_dim, num_classes, cfg)
    model.summary()

    checkpoint_path = model_out_dir / "best_model.keras"
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=model_cfg["early_stopping_patience"],
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(checkpoint_path),
            monitor="val_loss",
            save_best_only=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=4, min_lr=1e-6
        ),
    ]

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        batch_size=model_cfg["batch_size"],
        epochs=model_cfg["epochs"],
        callbacks=callbacks,
    )

    # Final evaluation on val set: accuracy + WER
    val_probs = model.predict(X_val)
    val_preds = np.argmax(val_probs, axis=-1)

    id_to_gloss = {v: k for k, v in vocab.items()}
    reference_glosses = [id_to_gloss[i] for i in y_val]
    hypothesis_glosses = [id_to_gloss[i] for i in val_preds]

    acc = compute_clip_accuracy(y_val, val_preds)
    wer = compute_wer(reference_glosses, hypothesis_glosses)

    logger.info(f"Final val accuracy: {acc:.4f}")
    logger.info(f"Final val WER: {wer:.4f}")

    history_path = model_out_dir / "training_history.json"
    with open(history_path, "w") as f:
        json.dump(history.history, f, indent=2)

    logger.info(f"Model saved to {checkpoint_path}, history saved to {history_path}")


if __name__ == "__main__":
    main()
