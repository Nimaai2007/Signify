# Signify

Continuous sign language recognition and translation system. Takes webcam or video input, extracts skeletal landmarks, classifies sign sequences, and translates them into grammatical English with text-to-speech output.

> **Note on accuracy:** I've written this README from memory of the project's design, not from the actual repo files. Please double-check file paths, script names, and commands below against your real repository structure before treating this as final — some details may not match exactly.

## Overview

`Signify` is a continuous (video-based) sign language recognition pipeline, built as a follow-up to an earlier static ISL alphabet recognizer (**Signify**). Unlike single-frame alphabet recognition, this project works on sequences of frames to recognize connected signs and produce natural English output.

**Pipeline stages:**

1. **Landmark extraction** — OpenCV captures video frames; MediaPipe Holistic extracts skeletal/hand/face landmarks per frame.
2. **Sequence classification** — A CNN+LSTM model consumes sequences of landmark features and classifies them into sign "glosses" (Stage A: Sign Language Recognition, evaluated via WER).
3. **Grammar / translation layer** — A rule-based system converts recognized gloss sequences into grammatical English (Stage B: Sign Language Translation, evaluated via BLEU). An optional fine-tuned T5-small seq2seq model can replace the rule-based layer if paired gloss↔English training data is available.
4. **Text-to-speech** — The final English output is converted to speech.

---

## Interactive Local Web Interface (Frontend Dashboard)

A breathtaking **localhost web frontend dashboard** is included to run, visualize, and interact with the pipeline in real time. It features a modern, ultra-realistic **heavy liquid glass design (glassmorphism)** following Apple's WWDC 2025/2026 design language, loaded with depth, specular rim reflections, and interactive widgets.

### Features
*   **Zero-Latency Skeletal Overlay:** Accesses your webcam using browser HTML5 APIs, runs client-side MediaPipe joint tracking, and draws an interactive, glowing neon-green/cyan holographic skeletal overlay on top of the mirrored video stream.
*   **Heavy Liquid Glass Panels:** Beautifully frosted dark glass panels rendered over an organic, slow-animated gradient aurora background (`#4f46e5` to `#9333ea` to `#0d9488`), with high text-contrast and `@supports` fallbacks for older browsers.
*   **Interactive Sign Language Simulator:** Clicking standard glossary tags (such as `HELLO`, `ME`, `TOMORROW`, `WANT`, `STORE`, `THANK YOU`) allows you to simulate sign language classification instantly, feeding clips into the translation engine to view rule reorderings in real time.
*   **Live Parameter Control:** Sliders to configure prediction confidence limit, temporal smoothing window frame size, and min gloss gap. Switch seamlessly between rule-based grammar and neural seq2seq (T5-Small) modes.
*   **Console Logging & Diagnostics:** A live scrolling diagnostic terminal and animated confidence trend chart showing pipeline latency, FPS, and model telemetry.
*   **Integrated Speech Synthesis:** Local high-quality text-to-speech (TTS) that vocalizes English translations automatically.

### Running the Frontend
To launch the interactive local frontend, run:

```bash
bash scripts/run_frontend.sh
```

Then open your browser and navigate to:
**[http://localhost:5000](http://localhost:5000)**

---

## Requirements

- Python 3.9–3.12 (verify against your actual `python_requires` / CI config)
- A working webcam (for live inference) or video files (for offline inference)

### Verified dependency versions

MediaPipe and TensorFlow have a known dependency conflict (via protobuf → numpy → jax/ml_dtypes). The following pinned versions were verified to work together:

```
mediapipe==0.10.14
tensorflow==2.16.1
opencv-python==4.10.0.84
numpy==1.26.4
scipy==1.11.4
protobuf==4.25.9
flask==3.1.3
pyyaml==6.0.1
```

**I'm not fully certain these are the final pins used in your shipped repo** — verify against your actual `requirements.txt` before publishing this README.

## Installation

```bash
# Clone the repository
git clone https://github.com/<your-username>/Signify.git
cd Signify

# Create and activate a virtual environment
python -m venv venv
source venv/bin/activate    # on Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Post-install step required due to the mediapipe/tensorflow conflict
pip uninstall -y jax jaxlib
```

> Verify the exact `requirements.txt` filename and whether a `setup.py` / `pyproject.toml` install path (`pip install -e .`) is used instead — I don't have your actual repo layout in front of me.

## Usage

I don't have your actual entry-point script names (e.g. whether it's `main.py`, `run.py`, `app.py`, or a CLI module), so treat the commands below as **placeholders to replace with your real script names**:

```bash
# Example — replace with your actual script/module name
python main.py --source webcam

# Example — offline inference on a video file
python main.py --source video --path path/to/video.mp4
```

## Running Tests

```bash
pytest tests/
```

(Verify the actual test directory name and that `pytest` — vs. `unittest` — is what your project uses.)

## Project Structure

I don't have the verified folder tree, so please replace this section with your actual structure. Based on the design discussed, it likely includes something like:

```
Signify/
├── data/                  # sample videos / datasets (if any)
├── models_store/          # trained model artifacts (named to avoid Python package path collisions)
├── src/ or continu_signify/
│   ├── landmark_extraction/
│   ├── model/              # CNN+LSTM
│   ├── grammar/             # rule-based gloss → English
│   ├── tts/
├── tests/
├── requirements.txt
└── README.md
```

**This tree is a best guess based on the design, not a confirmed listing — please replace it with `tree` output or your actual structure.**

## Known Limitations

- No verified pretrained ISL model is used as a base; the model is trained from scratch on available/synthetic data.
- Sliding-window inference approximates streaming recognition rather than implementing true CTC-based streaming.
- The optional T5-small translation layer requires real paired training data to be effective; without it, the rule-based grammar layer is the primary translation method.

## License

Add your license here (e.g. MIT, Apache 2.0) — not something I can determine on your behalf.

## Acknowledgments

Builds on design patterns from an earlier project, **Signify** (static ISL alphabet recognition).
