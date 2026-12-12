#!/usr/bin/env bash
set -e
cd ~/transistor
mkdir -p results/wave16

echo "=== [3080 Ti] 1/4: ASAP7 Stage-1 Low-Vdd lenet16_96 @ 0.55V (BSIM-CMG LUT + 10mV sigma_sim + DRC) ==="
PYTHONPATH=. python3 -u exp_conv2_learning.py \
  --tech asap7 --vdd 0.55 --arch lenet16_96 --mode both --seed 1601 \
  --bsim-lut auto --sigma-sim-mv 10.0 --t-settle-mult 2.6 --enforce-drc \
  --joint-hidden-es --stage-a-steps 120 --warmup-steps 250 \
  --idea2-sweeps 2 --idea2-block-ch 16 --idea2-steps-per-blk 12 --idea2-pairs 96 \
  --stage-c-steps 1000 --stage-c-pairs 512 --stage-c-per-class 16 \
  --energy-weight 0.04 --delay-weight 0.08 --affine-aug --test-corners 20 \
  --out-tag wave16/w16_asap7_s1_lenet16_96_v055

echo "=== [3080 Ti] 2/4: ASAP7 Stage-2 lenet16_96 @ 0.70V (BSIM-CMG LUT + 10mV sigma_sim + DRC) ==="
PYTHONPATH=. python3 -u exp_conv2_learning.py \
  --tech asap7 --vdd 0.70 --arch lenet16_96 --mode both --seed 1602 \
  --bsim-lut auto --sigma-sim-mv 10.0 --t-settle-mult 3.3 --enforce-drc \
  --stage-a-steps 80 --warmup-steps 250 \
  --idea2-sweeps 2 --idea2-block-ch 16 --idea2-steps-per-blk 12 --idea2-pairs 96 \
  --stage-c-steps 1200 --stage-c-pairs 512 --stage-c-per-class 16 \
  --energy-weight 0.005 --delay-weight 0.005 --affine-aug --test-corners 20 \
  --out-tag wave16/w16_asap7_s2_lenet16_96_v070

echo "=== [3080 Ti] 3/4: ASAP7 Stage-3A Boosted lenet24_160 k5 @ 0.70V ==="
PYTHONPATH=. python3 -u exp_conv2_learning.py \
  --tech asap7 --vdd 0.70 --arch lenet24_160 --mode both --seed 1603 \
  --bsim-lut auto --sigma-sim-mv 10.0 --t-settle-mult 3.3 --enforce-drc \
  --boost-base-ckpts results/wave16/w16_asap7_s2_lenet16_96_v070.npz --boost-gamma 5.0 --boost-mix 0.70 \
  --stage-a-steps 80 --warmup-steps 250 \
  --idea2-sweeps 2 --idea2-block-ch 16 --idea2-steps-per-blk 12 --idea2-pairs 96 \
  --stage-c-steps 1200 --stage-c-pairs 512 --stage-c-per-class 16 \
  --energy-weight 0.002 --delay-weight 0.002 --affine-aug --test-corners 20 \
  --out-tag wave16/w16_asap7_s3a_lenet24_160_k5

echo "=== [3080 Ti] 4/4: ASAP7 Stage-3B Boosted lenet24_160_k3 @ 0.70V ==="
PYTHONPATH=. python3 -u exp_conv2_learning.py \
  --tech asap7 --vdd 0.70 --arch lenet24_160_k3 --mode both --seed 1604 \
  --bsim-lut auto --sigma-sim-mv 10.0 --t-settle-mult 3.3 --enforce-drc \
  --boost-base-ckpts results/wave16/w16_asap7_s2_lenet16_96_v070.npz results/wave16/w16_asap7_s3a_lenet24_160_k5.npz --boost-gamma 5.5 --boost-mix 0.75 \
  --stage-a-steps 80 --warmup-steps 250 \
  --idea2-sweeps 2 --idea2-block-ch 16 --idea2-steps-per-blk 12 --idea2-pairs 96 \
  --stage-c-steps 1200 --stage-c-pairs 512 --stage-c-per-class 16 \
  --energy-weight 0.002 --delay-weight 0.002 --affine-aug --test-corners 20 \
  --out-tag wave16/w16_asap7_s3b_lenet24_160_k3
