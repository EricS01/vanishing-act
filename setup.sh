#!/bin/bash
# One-time setup: Python environment + model files.
set -euo pipefail
cd "$(dirname "$0")"

fail() { printf '\n\033[31mSetup stopped:\033[0m %s\n\n' "$1" >&2; exit 1; }

if [ "$(uname -s)" != "Darwin" ]; then
  fail "Vanishing Act currently runs on Macs only."
fi
if [ "$(uname -m)" != "arm64" ]; then
  fail "Vanishing Act needs a Mac with Apple silicon (M1 or newer). Intel Macs are not supported."
fi

# Find a Python 3.10-3.14. Order: $PYTHON, then 3.12 (the tested version), then others.
PY=${PYTHON:-}
if [ -z "$PY" ]; then
  for v in 3.12 3.13 3.14 3.11 3.10; do
    for c in "python$v" "/opt/homebrew/bin/python$v" "/usr/local/bin/python$v" \
             "/Library/Frameworks/Python.framework/Versions/$v/bin/python$v"; do
      if command -v "$c" >/dev/null 2>&1; then PY=$(command -v "$c"); break 2; fi
    done
  done
fi
if [ -z "$PY" ]; then
  fail "Python is not installed (or is too old).
Download it from https://www.python.org/downloads/ (the yellow \"Download Python\" button),
install it, then close Terminal, open it again and run this setup again."
fi
echo "Using $("$PY" -V) at $PY"

echo "Step 1 of 2: installing the app's building blocks. This takes a few minutes the first time..."
[ -d .venv ] || "$PY" -m venv .venv || fail "Could not create the Python environment."
.venv/bin/pip install -q --upgrade pip || fail "Could not update pip. Check your internet connection and try again."
.venv/bin/pip install -q -r requirements.txt \
  || fail "Could not install the required packages. Check your internet connection and try again."

echo "Step 2 of 2: downloading the hand and person detection models..."
mkdir -p models
B=https://storage.googleapis.com/mediapipe-models
get() {
  [ -s "models/$1" ] && return
  curl -sSfL -o "models/$1.part" "$2" && mv "models/$1.part" "models/$1" \
    || fail "Could not download $1. Check your internet connection and try again."
}
get hand_landmarker.task   $B/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
get selfie_segmenter.tflite  $B/image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite

if [ ! -d "/Applications/OBS.app" ]; then
  printf '\nNote: OBS was not found in your Applications folder. You need it for the virtual camera:\n'
  printf '      download it from https://obsproject.com and follow Steps 2 and 3 in the README.\n'
fi
printf '\n\033[32mSetup done.\033[0m To start Vanishing Act, drag run.sh into Terminal and press Return.\n'
