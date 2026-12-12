#!/usr/bin/env bash
set -e
cd ~/transistor
mkdir -p results/wave16

echo "=== [3080] 1/4: PTM65 Stage-1 Low-Vdd lenet16_64 @ 1.15V (BSIM4 LUT + 55nm metal + 8mV sigma_sim) ==="
PYTHONPATH=. python3 -u exp_conv2_learning.py \
  --tech ptm65 --vdd 1.15 --arch lenet16_64 --mode both --seed 1611 \
  --bsim-lut auto --sigma-sim-mv 8.0 --t-settle-mult 2.8 --enforce-drc \
  --joint-hidden-es --stage-a-steps 50 --warmup-steps 200 \
  --idea2-sweeps 2 --idea2-block-ch 16 --idea2-steps-per-blk 10 --idea2-pairs 64 \
  --stage-c-steps 1000 --stage-c-pairs 512 --stage-c-per-class 16 \
  --energy-weight 0.03 --delay-weight 0.06 --affine-aug --test-corners 20 \
  --out-tag wave16/w16_ptm65_s1_lenet16_64_v115

echo "=== [3080] 2/4: SKY130A Stage-1 Low-Vdd lenet16_64 @ 1.65V (BSIM4 LVT LUT + Magic PEX + 23mV sigma_sim + DRC) ==="
PYTHONPATH=. python3 -u exp_conv2_learning.py \
  --tech sky130 --vdd 1.65 --arch lenet16_64 --mode both --seed 1621 \
  --bsim-lut auto --sigma-sim-mv 23.0 --t-settle-mult 3.4 --enforce-drc \
  --joint-hidden-es --stage-a-steps 50 --warmup-steps 200 \
  --idea2-sweeps 2 --idea2-block-ch 16 --idea2-steps-per-blk 10 --idea2-pairs 64 \
  --stage-c-steps 1000 --stage-c-pairs 512 --stage-c-per-class 16 \
  --energy-weight 0.03 --delay-weight 0.06 --affine-aug --test-corners 20 \
  --out-tag wave16/w16_sky130_s1_lenet16_64_v165

echo "=== [3080] 3/4: PTM65 Stage-2 lenet16_96 @ 1.15V ==="
PYTHONPATH=. python3 -u exp_conv2_learning.py \
  --tech ptm65 --vdd 1.15 --arch lenet16_96 --mode both --seed 1612 \
  --bsim-lut auto --sigma-sim-mv 8.0 --t-settle-mult 2.8 --enforce-drc \
  --stage-a-steps 80 --warmup-steps 250 \
  --idea2-sweeps 2 --idea2-block-ch 16 --idea2-steps-per-blk 12 --idea2-pairs 96 \
  --stage-c-steps 1000 --stage-c-pairs 512 --stage-c-per-class 16 \
  --energy-weight 0.005 --delay-weight 0.005 --affine-aug --test-corners 20 \
  --out-tag wave16/w16_ptm65_s2_lenet16_96_v115

echo "=== [3080] 4/4: SKY130A Stage-2 lenet16_96 @ 1.65V ==="
PYTHONPATH=. python3 -u exp_conv2_learning.py \
  --tech sky130 --vdd 1.65 --arch lenet16_96 --mode both --seed 1622 \
  --bsim-lut auto --sigma-sim-mv 23.0 --t-settle-mult 3.4 --enforce-drc \
  --stage-a-steps 80 --warmup-steps 250 \
  --idea2-sweeps 2 --idea2-block-ch 16 --idea2-steps-per-blk 12 --idea2-pairs 96 \
  --stage-c-steps 1000 --stage-c-pairs 512 --stage-c-per-class 16 \
  --energy-weight 0.005 --delay-weight 0.005 --affine-aug --test-corners 20 \
  --out-tag wave16/w16_sky130_s2_lenet16_96_v165
