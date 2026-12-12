#!/usr/bin/env bash
set -euo pipefail
pkill -f exp_conv2_learning || true
pkill -f run_w16_3080 || true
cd ~/transistor
PYTHONPATH=. python3 -u spice_verify/check_s2_s3a_cs.py
