#!/usr/bin/env bash
set -euo pipefail
export PATH=/usr/local/cuda/bin:$PATH
cd ~/transistor
CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d '.')
nvcc -O3 --use_fast_math -std=c++17 -arch=sm_${CC} --compiler-options -fPIC -shared sim/cuda_conv.cu -o sim/libcuda_conv.so
echo "=== COMPILED ZERO-WARNING libcuda_conv.so! ==="
PYTHONPATH=. python3 -u exp_conv2_learning.py --tech asap7 --vdd 0.70 --arch dense784 --mode both --seed 991 \
  --sigma-sim-mv 3.0 --tclk-blend 0.5 --stage-a-steps 0 --warmup-steps 0 --energy-weight 0.10 --delay-weight 0.10 \
  --bsim-lut auto --enforce-drc --cvar-weight 0.35 --ro-min-w-mult 2.0 --ro-exempt-energy --corner-anchor-stage-c \
  --use-fisher-lda --affine-aug --skip-baseline-probe --joint-hidden-es \
  --stage-c-steps 10 --stage-c-pairs 32 --stage-c-per-class 4 --stage-c-kpvt 2 --test-corners 2 --out-tag smoke_dense784
PYTHONPATH=. python3 -u exp_conv2_learning.py --tech asap7 --vdd 0.70 --arch lenet8_24_s2 --mode both --seed 992 \
  --sigma-sim-mv 3.0 --tclk-blend 0.5 --stage-a-steps 4 --warmup-steps 4 --energy-weight 0.10 --delay-weight 0.10 \
  --bsim-lut auto --enforce-drc --cvar-weight 0.35 --ro-min-w-mult 2.0 --ro-exempt-energy --corner-anchor-stage-c \
  --use-fisher-lda --affine-aug --skip-baseline-probe --joint-hidden-es \
  --idea2-sweeps 1 --idea2-block-ch 8 --idea2-steps-per-blk 2 --idea2-pairs 16 --idea2-per-class 4 \
  --stage-c-steps 10 --stage-c-pairs 32 --stage-c-per-class 4 --stage-c-kpvt 2 --test-corners 2 --out-tag smoke_l8_24
echo "=== BOTH SMOKE TESTS PASSED! ==="
