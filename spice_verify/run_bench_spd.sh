#!/usr/bin/env bash
set -euo pipefail
export PATH=/usr/local/cuda/bin:$PATH
cd ~/transistor
PYTHONPATH=. python3 -u spice_verify/bench_v2_delay_speed.py
