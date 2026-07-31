"""
End-to-end real-time pipeline:

    webcam frame -> MediaPipe Holistic landmarks -> rolling frame buffer
        -> (once buffer full) normalize + pad -> CNN+LSTM model -> gloss id
        -> temporal smoothing -> accumulated gloss sequence
        -> grammar_rules.py (or seq2seq, if enabled) -> English sentence
        -> on-screen overlay + optional TTS

IMPORTANT CAVEAT: this pipeline uses a SLIDING WINDOW of fixed length
(cfg.sequence.max_frames) as a simple approximation of "continuous"
recognition — it repeatedly classifies the most recent N frames as if they
were one clip. This is a reasonable, honest starting point, but it is NOT
the same as a true continuous/streaming CTC-based recognizer that natively
handles variable-length, unsegmented signing. If sliding-window accuracy
proves insufficient, that's the point to invest in the CTC training path
(use_ctc_loss: true) rather than tuning this window further.
"""

import json
import time
from collections import deque

import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf

from src.utils.path_utils import load_config, resolve_path
from src.utils.logging_utils import get_logger
from src.features.normalize import normalize_sequence
from src.nlp.gloss_sequence_decoder import load_vocab, invert_vocab, decode_single_clip
from src.nlp.grammar_rules import gloss_to_english
from src.inference.smoothing import PredictionSmoother
from src.inference.tts_output import TTSEngine
from src.data_pipeline.landmark_extractor import _extract_landmarks_from_results

logger = get_logger(__name__)

mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils


def load_trained_model(cfg):
    model_path = resolve_path(cfg["paths"]["cnn_lstm_model_dir"]) / "best_model.keras"
    if not model_path.exists():
        raise FileNotFoundError(
            f"No trained model found at {model_path}. Run "
            "src/training/train_cnn_lstm.py first."
        )
    return tf.keras.models.load_model(model_path)


def run_realtime_pipeline():
    cfg = load_config()
    seq_cfg = cfg["sequence"]
    inf_cfg = cfg["inference"]

    model = load_trained_model(cfg)
    vocab = load_vocab()
    id_to_gloss = invert_vocab(vocab)

    smoother = PredictionSmoother(
        window_size=inf_cfg["smoothing_window"],
        min_gap_frames=inf_cfg["min_gloss_gap_frames"],
    )
    tts = TTSEngine() if inf_cfg["enable_tts"] else None

    frame_buffer = deque(maxlen=seq_cfg["max_frames"])
    accumulated_glosses = []
    last_sentence = ""

    cap = cv2.VideoCapture(inf_cfg["webcam_index"])
    if not cap.isOpened():
        raise IOError(f"Could not open webcam at index {inf_cfg['webcam_index']}")

    logger.info("Starting real-time pipeline. Press 'q' to quit, 'c' to clear accumulated sentence.")

    with mp_holistic.Holistic(
        min_detection_confidence=cfg["mediapipe"]["min_detection_confidence"],
        min_tracking_confidence=cfg["mediapipe"]["min_tracking_confidence"],
    ) as holistic:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                logger.warning("Failed to read frame from webcam.")
                break

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_rgb.flags.writeable = False
            results = holistic.process(frame_rgb)

            landmark_vector = _extract_landmarks_from_results(results, cfg)
            frame_buffer.append(landmark_vector)

            if len(frame_buffer) == seq_cfg["max_frames"]:
                window = np.stack(frame_buffer, axis=0)
                if seq_cfg["normalize_wrist_relative"]:
                    window = normalize_sequence(window, cfg)
                window_batch = np.expand_dims(window, axis=0)  # (1, T, D)

                probs = model.predict(window_batch, verbose=0)[0]
                gloss, confidence = decode_single_clip(
                    probs, id_to_gloss, inf_cfg["prediction_confidence_threshold"]
                )

                emitted = smoother.update(gloss)
                if emitted:
                    accumulated_glosses.append(emitted)
                    logger.info(f"Emitted gloss: {emitted} (confidence={confidence:.2f})")

            # Draw landmarks for visual feedback during the live demo
            mp_drawing.draw_landmarks(frame, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS)
            mp_drawing.draw_landmarks(frame, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
            mp_drawing.draw_landmarks(frame, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)

            current_sentence = gloss_to_english(accumulated_glosses) if accumulated_glosses else ""
            cv2.putText(
                frame, current_sentence, (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA,
            )
            cv2.imshow("continu-signify — live translation", frame)

            if current_sentence and current_sentence != last_sentence and tts:
                tts.speak(current_sentence)
                last_sentence = current_sentence

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("c"):
                accumulated_glosses.clear()
                last_sentence = ""

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_realtime_pipeline()
