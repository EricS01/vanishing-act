#!/bin/bash
# One-time setup: Python environment + model files.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-/opt/homebrew/bin/python3.12}
[ -d .venv ] || "$PY" -m venv .venv
.venv/bin/pip install -q --upgrade pip
.venv/bin/pip install -q -r requirements.txt
mkdir -p models
B=https://storage.googleapis.com/mediapipe-models
get() { [ -s "models/$1" ] || curl -sSfL -o "models/$1" "$2"; }
get hand_landmarker.task   $B/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
get selfie_segmenter.tflite  $B/image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite
echo "Setup done. Start with ./run.sh"
