#!/bin/bash
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ] || [ ! -s models/hand_landmarker.task ] || [ ! -s models/selfie_segmenter.tflite ]; then
  printf 'Vanishing Act is not set up yet. Drag setup.sh into Terminal and press Return first.\n' >&2
  exit 1
fi
exec .venv/bin/python -m vanishing_act "$@"
