#!/bin/bash
cd "$(dirname "$0")"
# First run (or a broken install): set up first, then start.
if ! .venv/bin/python -c '' 2>/dev/null || [ ! -s models/hand_landmarker.task ] || [ ! -s models/selfie_segmenter.tflite ]; then
  bash ./setup.sh || exit 1
  printf 'Starting Vanishing Act...\n\n'
fi
exec .venv/bin/python -m vanishing_act "$@"
