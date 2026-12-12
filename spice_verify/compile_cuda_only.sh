#!/usr/bin/env bash
set -e
export PATH="/usr/local/cuda/bin:$PATH"
cd ~/transistor
nvcc -O3 -shared -Xcompiler -fPIC -arch=sm_86 sim/cuda_conv.cu -o sim/libcuda_conv.so.new
mv sim/libcuda_conv.so.new sim/libcuda_conv.so
echo "CUDA_COMPILED_OK"
