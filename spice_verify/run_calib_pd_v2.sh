#!/usr/bin/env bash
set -euo pipefail
export PATH=/usr/local/cuda/bin:$PATH
cd ~/transistor
CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d '.')
nvcc -O3 --use_fast_math -std=c++17 -arch=sm_${CC} --compiler-options -fPIC -shared sim/cuda_conv.cu -o sim/libcuda_conv.so
echo "COMPILED libcuda_conv.so (sm_${CC}) OK!"
PYTHONPATH=. python3 -u spice_verify/calibrate_power_delay_v2.py
