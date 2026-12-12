#!/usr/bin/env bash
set -e
cd ~/transistor
nvcc -O3 -shared -Xcompiler -fPIC -arch=sm_86 sim/cuda_conv.cu -o sim/libcuda_conv.so.new
mv sim/libcuda_conv.so.new sim/libcuda_conv.so
mkdir -p spice_verify/w16_small_verify
PYTHONPATH=. python3 -u spice_verify/verify_multicorner_lut.py
