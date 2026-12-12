#!/usr/bin/env bash
set -e
cd ~/transistor
nvcc -O3 -arch=sm_86 -Xcompiler -fPIC -shared sim/cuda_conv.cu -o sim/libcuda_conv.so
echo "[COMPILED OK] sim/libcuda_conv.so"
