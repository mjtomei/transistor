#!/usr/bin/env bash
set -euo pipefail
cd ~/transistor
PYTHONPATH=. python3 -u spice_verify/verify_calibrated_all3.py
