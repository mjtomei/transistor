#!/usr/bin/env bash
set -e
export PATH="/usr/local/cuda/bin:$PATH"
cd ~/transistor
nvcc -O3 -shared -Xcompiler -fPIC -arch=sm_86 sim/cuda_conv.cu -o sim/libcuda_conv.so.new
mv sim/libcuda_conv.so.new sim/libcuda_conv.so
PYTHONPATH=. python3 -u spice_verify/verify_v2_lut_gpu.py
