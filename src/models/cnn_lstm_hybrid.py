"""
The combined CNN + LSTM hybrid model — this is the model you actually
compile, train, and save for Stage A (gloss recognition).

build_cnn_lstm_model() wires together:
    landmark sequence -> cnn_encoder -> lstm_sequence_model -> gloss logits
"""

import tensorflow as tf

from src.models.cnn_encoder import build_cnn_encoder
from src.models.lstm_sequence_model import build_lstm_head


def build_cnn_lstm_model(input_dim: int, num_classes: int, cfg: dict) -> tf.keras.Model:
    """
    Args:
        input_dim: size of the flattened per-frame landmark feature vector
                   (pose + both hands + face subset). Determined at data-load
                   time from X.shape[-1], not hardcoded, since it depends on
                   your mediapipe config (holistic vs hands-only, face subset size).
        num_classes: number of distinct glosses (size of gloss_vocab.json)
        cfg: loaded config.yaml dict
    """
    cnn_encoder = build_cnn_encoder(input_dim, cfg)
    lstm_output = build_lstm_head(cnn_encoder.output, num_classes, cfg)

    model = tf.keras.Model(inputs=cnn_encoder.input, outputs=lstm_output, name="cnn_lstm_slr")

    model_cfg = cfg["model_cnn_lstm"]
    optimizer = tf.keras.optimizers.Adam(learning_rate=model_cfg["learning_rate"])

    if model_cfg["use_ctc_loss"]:
        # CTC loss requires custom label/logit-length handling in the training
        # loop (see train_cnn_lstm.py) — a plain model.compile(loss=...) call
        # is NOT sufficient for CTC. This branch is a placeholder reminder;
        # actual CTC loss wiring happens in training/train_cnn_lstm.py.
        model.compile(optimizer=optimizer)
    else:
        model.compile(
            optimizer=optimizer,
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )

    return model


if __name__ == "__main__":
    # Quick smoke test with dummy shapes — NOT a substitute for real training,
    # just verifies the model builds and compiles without shape errors.
    from src.utils.path_utils import load_config

    cfg = load_config()
    # Derive the real feature dim from config rather than guessing, so this
    # smoke test matches what landmark_extractor.py actually produces.
    mp_cfg = cfg["mediapipe"]
    dummy_input_dim = (
        mp_cfg["num_pose_landmarks"] * 4
        + mp_cfg["num_hand_landmarks"] * 3 * 2
        + len(mp_cfg["face_landmark_subset"]) * 3
    )
    dummy_num_classes = 50
    print(f"Smoke-testing model build with input_dim={dummy_input_dim} (derived from config.yaml)")
    m = build_cnn_lstm_model(dummy_input_dim, dummy_num_classes, cfg)
    m.summary()
