#!/usr/bin/env bash
set -e
cd ~/transistor
nvcc -O3 -arch=sm_86 -Xcompiler -fPIC -shared sim/cuda_conv.cu -o sim/libcuda_conv.so
PYTHONPATH=. python3 -u spice_verify/bench_bsim_lut_gpu.py
