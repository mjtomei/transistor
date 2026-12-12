#!/usr/bin/env bash
set -euo pipefail
cd ~/transistor
mkdir -p spice_verify/v2_pd_corners
PYTHONPATH=. python3 -u spice_verify/diag_gpu_power_corners.py
