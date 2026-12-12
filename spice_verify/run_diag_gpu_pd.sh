#!/usr/bin/env bash
set -euo pipefail
cd ~/transistor
PYTHONPATH=. python3 -u spice_verify/diag_gpu_pd_v2.py
