#!/usr/bin/env bash
# Sets up a Python virtual environment and installs verified, pinned
# dependencies. Run from the project root: bash scripts/setup_env.sh

set -e

python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt

# See requirements.txt header for why this step is necessary: mediapipe's
# metadata lists jax/jaxlib as deps, but they're only used by an audio
# submodule this project doesn't touch, and their version requirements
# conflict with tensorflow's numpy pin. Verified safe to remove.
.venv/bin/pip uninstall -y jax jaxlib

echo ""
echo "Verifying core imports..."
.venv/bin/python3 -c "
import mediapipe as mp
import tensorflow as tf
import cv2
print('mediapipe:', mp.__version__)
print('tensorflow:', tf.__version__)
print('opencv:', cv2.__version__)
print(mp.solutions.holistic)
print('Environment verified OK.')
"

echo ""
echo "Environment ready. Activate it in future shells with:"
echo "    source .venv/bin/activate"
