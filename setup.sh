#!/bin/bash
# One-time setup: Python environment + model files. run.sh runs this by itself the first time.
# Python comes from uv (https://docs.astral.sh/uv/), which downloads its own copy, so nothing
# needs to be installed first. Set $PYTHON to use a Python you already have instead.
set -euo pipefail
cd "$(dirname "$0")"

fail() { printf '\n\033[31mSetup stopped:\033[0m %s\n\n' "$1" >&2; exit 1; }
NET="Check your internet connection and try again."

if [ "$(uname -s)" != "Darwin" ]; then
  fail "Vanishing Act currently runs on Macs only."
fi
if [ "$(uname -m)" != "arm64" ]; then
  fail "Vanishing Act needs a Mac with Apple silicon (M1 or newer). Intel Macs are not supported."
fi

echo "Setting up Vanishing Act. This takes a few minutes the first time..."

# uv: use one already installed, otherwise download it into .tools/ (nothing outside this folder).
UV=$(command -v uv || true)
if [ -z "$UV" ]; then
  UV=.tools/uv
  if [ ! -x "$UV" ]; then
    echo "Step 1 of 3: downloading the installer tool..."
    mkdir -p .tools
    curl -sSfL https://github.com/astral-sh/uv/releases/latest/download/uv-aarch64-apple-darwin.tar.gz \
      | tar -xzf - -C .tools --strip-components 1 \
      || fail "Could not download the installer tool. $NET"
  fi
fi
# Keep uv's download cache inside this folder, and delete it when setup finishes.
export UV_CACHE_DIR="$PWD/.tools/cache"

echo "Step 2 of 3: installing Python and the app's building blocks..."
if [ -d .venv ] && ! .venv/bin/python -c '' 2>/dev/null; then
  rm -rf .venv   # left over from an interrupted setup, or its Python is gone
fi
if [ ! -d .venv ]; then
  if [ -n "${PYTHON:-}" ]; then
    "$UV" venv -q --python "$PYTHON" .venv || fail "Could not use the Python at $PYTHON."
  else
    # Always uv's own Python 3.12 (the tested version), never whatever else is on the Mac.
    UV_PYTHON_PREFERENCE=only-managed "$UV" venv -q --python 3.12 .venv \
      || fail "Could not install Python. $NET"
  fi
fi
"$UV" pip install -q --python .venv/bin/python -r requirements.txt \
  || fail "Could not install the required packages. $NET"
"$UV" cache clean -q 2>/dev/null || true

echo "Step 3 of 3: downloading the hand and person detection models..."
mkdir -p models
B=https://storage.googleapis.com/mediapipe-models
get() {
  [ -s "models/$1" ] && return
  curl -sSfL -o "models/$1.part" "$2" && mv "models/$1.part" "models/$1" \
    || fail "Could not download $1. $NET"
}
get hand_landmarker.task   $B/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
get selfie_segmenter.tflite  $B/image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite

if [ ! -d "/Applications/OBS.app" ]; then
  printf '\nNote: OBS was not found in your Applications folder. You need it for the virtual camera:\n'
  printf '      download it from https://obsproject.com and follow Steps 1 and 2 in the README.\n'
fi
printf '\n\033[32mSetup done.\033[0m\n'
