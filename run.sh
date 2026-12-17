#!/bin/bash
cd "$(dirname "$0")"
exec .venv/bin/python -m vanishing_act "$@"
