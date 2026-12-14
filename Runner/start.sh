#!/bin/bash
# Open the Futsal 3D Reconstruction runner window (Anaconda base Python has PyQt5).
cd "$(dirname "$0")/.." && exec "${PYTHON:-python3}" Runner/futsal_runner.py "$@"
