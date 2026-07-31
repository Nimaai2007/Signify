#!/usr/bin/env bash
# Runs the full data pipeline in order: landmark extraction -> sequence building.
# Assumes you've already downloaded a dataset via download_hf_dataset.py and
# organized/copied raw videos into data/raw/external/gloss_organized/ or
# data/raw/self_collected/.
#
# Run from the project root: bash scripts/run_data_pipeline.sh

set -e

echo "Step 1/2: Extracting MediaPipe landmarks from raw videos..."
python -m src.data_pipeline.landmark_extractor

echo "Step 2/2: Building padded train/val/test sequences + vocab..."
python -m src.data_pipeline.sequence_builder

echo "Data pipeline complete. See data/processed/ and data/vocab/gloss_vocab.json"
