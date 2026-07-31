#!/usr/bin/env bash
# Launches the real-time webcam inference pipeline.
# Requires a trained model at models_store/cnn_lstm/best_model.keras
# (run src/training/train_cnn_lstm.py first).
#
# Run from the project root: bash scripts/run_inference.sh

set -e

python -m src.inference.realtime_pipeline
