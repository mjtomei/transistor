#!/usr/bin/env python3
"""Wave 18 RunPod Orchestrator: 100% SPICE-Matched Zero-Fitted-Parameter BSIM-LUT v2
(DC Voltage 0.03-0.26 mV, 13-Corner DC Power 0.00%-0.23%, 13-Corner D2D Delay 0.1%-4.5% with
t_settle_mult = ln(20) = 2.995732, exact per-pixel C_load, 5-pt log-space Simpson ODE, clockable
T_clk blend 0.5) + Full 7-Tier Geometric Cascade Ladder across all 3 foundry PDKs!

6 Pods (39 Trunks = 13 identical tiers/roles per PDK across ASAP7 7 nm @ 0.70V, PTM65 65 nm @ 1.15V + 55 nm metal, SKY130A 130 nm LVT @ 1.65V):
  1. w18_asap7_ladder  : 9 trunks — dense784 (sp15, sp50), lenet4_12_s2, lenet8_24_s2 (x2), lenet12_32_s2, lenet16_64 (x3)
  2. w18_asap7_s2s3    : 4 trunks — lenet16_96 + lenet32_224 k5 (1:1), k3 (1:1:1), k7 (1:1:1:1) [stageC=1400]
  3. w18_ptm65_ladder  : 9 trunks — dense784 (sp15, sp50), lenet4_12_s2, lenet8_24_s2 (x2), lenet12_32_s2, lenet16_64 (x3)
  4. w18_ptm65_s2s3    : 4 trunks — lenet16_96 + lenet32_224 k5 (1:1), k3 (1:1:1), k7 (1:1:1:1) [stageC=1400]
  5. w18_sky130_ladder : 9 trunks — dense784 (sp15, sp50), lenet4_12_s2, lenet8_24_s2 (x2), lenet12_32_s2, lenet16_64 (x3)
  6. w18_sky130_s2s3   : 4 trunks — lenet16_96 + lenet32_224 k5 (1:1), k3 (1:1:1), k7 (1:1:1:1) [stageC=1400]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
import urllib.request

WORKDIR = "/home/matt/transistor"
OUT_DIR = os.path.join(WORKDIR, "results/runpod_wave18")
STATE_PATH = os.path.join(WORKDIR, "results/runpod_wave18_state.json")
IMAGE = "runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04"

# Fast modern Ada/Blackwell GPUs only (avoid slow A40s so all 6 pods finish in ~4-5 hrs!)
GPU_PRIORITY = [
    ("NVIDIA GeForce RTX 5090", "COMMUNITY"),
    ("NVIDIA GeForce RTX 5090", "SECURE"),
    ("NVIDIA GeForce RTX 4090", "COMMUNITY"),
    ("NVIDIA GeForce RTX 4090", "SECURE"),
    ("NVIDIA RTX 6000 Ada Generation", "COMMUNITY"),
    ("NVIDIA RTX 6000 Ada Generation", "SECURE"),
    ("NVIDIA L40S", "COMMUNITY"),
    ("NVIDIA L40S", "SECURE"),
    ("NVIDIA L40", "COMMUNITY"),
    ("NVIDIA L40", "SECURE"),
    ("NVIDIA RTX 5000 Ada Generation", "COMMUNITY"),
    ("NVIDIA RTX 5000 Ada Generation", "SECURE"),
    ("NVIDIA RTX PRO 5000 Blackwell", "COMMUNITY"),
    ("NVIDIA RTX PRO 5000 Blackwell", "SECURE"),
    ("NVIDIA RTX PRO 4500 Blackwell", "COMMUNITY"),
    ("NVIDIA RTX PRO 4500 Blackwell", "SECURE"),
    ("NVIDIA RTX PRO 4500 Blackwell Server Edition", "COMMUNITY"),
    ("NVIDIA RTX PRO 4500 Blackwell Server Edition", "SECURE"),
    ("NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition", "SECURE"),
    ("NVIDIA RTX PRO 6000 Blackwell Workstation Edition", "COMMUNITY"),
    ("NVIDIA RTX PRO 6000 Blackwell Server Edition", "COMMUNITY"),
    ("NVIDIA RTX A6000", "COMMUNITY"),
    ("NVIDIA RTX A6000", "SECURE"),
    ("NVIDIA GeForce RTX 3090 Ti", "COMMUNITY"),
    ("NVIDIA GeForce RTX 3090", "COMMUNITY"),
]

POD_PDK = {
    "w18_asap7_ladder": "asap7_rvt",
    "w18_asap7_s2s3": "asap7_rvt",
    "w18_ptm65_ladder": "ptm65",
    "w18_ptm65_s2s3": "ptm65",
    "w18_sky130_ladder": "sky130_lvt",
    "w18_sky130_s2s3": "sky130_lvt",
}

COMMON_FLAGS = (
    "--bsim-lut auto --enforce-drc --t-settle-mult 2.995732 --tclk-blend 0.5 "
    "--cvar-weight 0.35 --ro-min-w-mult 2.0 --ro-exempt-energy --corner-anchor-stage-c "
    "--use-fisher-lda --affine-aug --skip-baseline-probe --joint-hidden-es "
    "--idea2-sweeps 2 --idea2-steps-per-blk 14 --idea2-pairs 128 --idea2-per-class 8 "
    "--stage-c-steps 1000 --stage-c-pairs 512 --stage-c-per-class 14 --stage-c-kpvt 4 --test-corners 20"
)

DENSE_FLAGS = (
    "--bsim-lut auto --enforce-drc --t-settle-mult 2.995732 --tclk-blend 0.5 "
    "--cvar-weight 0.35 --ro-min-w-mult 2.0 --corner-anchor-stage-c --skip-baseline-probe "
    "--stage-c-steps 600 --stage-c-pairs 256 --stage-c-per-class 14 --stage-c-kpvt 4 --test-corners 20"
)

POD_JOBS: dict[str, str] = {
    "w18_asap7_ladder": f"""#!/usr/bin/env bash
set -euo pipefail
export PATH=/usr/local/cuda/bin:/usr/local/nvidia/bin:$PATH
cd /workspace/transistor

echo "=== [W18 ASAP7 TIER-0A] dense784_sp15 (~2.3k active T) @ 0.70V ==="
python3 -u exp_conv2_learning.py \\
  --tech asap7 --vdd 0.70 --arch dense784 --ro-keep-frac 0.15 --mode both --seed 18099 \\
  --sigma-sim-mv 3.0 --stage-a-steps 0 --warmup-steps 0 \\
  --energy-weight 0.005 --delay-weight 0.005 {DENSE_FLAGS} \\
  --out-tag w18_asap7_d784_sp15

echo "=== [W18 ASAP7 TIER-0B] dense784_sp50 (~8k active T) @ 0.70V ==="
python3 -u exp_conv2_learning.py \\
  --tech asap7 --vdd 0.70 --arch dense784 --ro-keep-frac 0.50 --mode both --seed 18100 \\
  --sigma-sim-mv 3.0 --stage-a-steps 0 --warmup-steps 0 \\
  --energy-weight 0.005 --delay-weight 0.005 {DENSE_FLAGS} \\
  --out-tag w18_asap7_d784_sp50

for CFG in "lenet4_12_s2 0.10 0.10 l4_12_ew10 18104 4 800" "lenet8_24_s2 0.04 0.04 l8_24_ew04 18105 8 800" "lenet8_24_s2 0.30 0.30 l8_24_ew30 18106 8 800" "lenet12_32_s2 0.15 0.15 l12_32_ew15 18107 8 800" "lenet16_64 0.04 0.04 s1_ew04_dw04 18101 16 1000" "lenet16_64 0.25 0.25 s1_ew25_dw25 18102 16 1000" "lenet16_64 0.50 0.50 s1_ew50_dw50 18103 16 1000"; do
  set -- $CFG
  ARCH=$1; EW=$2; DW=$3; TAG=$4; SEED=$5; BCH=$6; SC=$7
  echo "=== [W18 ASAP7 LADDER] $ARCH @ 0.70V | ew=$EW dw=$DW (stageC=$SC) ==="
  python3 -u exp_conv2_learning.py \\
    --tech asap7 --vdd 0.70 --arch $ARCH --mode both --seed $SEED \\
    --sigma-sim-mv 3.0 --stage-a-steps 200 --warmup-steps 200 --idea2-block-ch $BCH \\
    --energy-weight $EW --delay-weight $DW {COMMON_FLAGS} --stage-c-steps $SC \\
    --out-tag w18_asap7_${{TAG}}
done
touch /workspace/transistor/ALL_DONE
echo "POD_COMPLETE_w18_asap7_ladder"
""",

    "w18_asap7_s2s3": f"""#!/usr/bin/env bash
set -euo pipefail
export PATH=/usr/local/cuda/bin:/usr/local/nvidia/bin:$PATH
cd /workspace/transistor
echo "=== [W18 ASAP7 S2] lenet16_96 @ 0.70V ==="
python3 -u exp_conv2_learning.py \\
  --tech asap7 --vdd 0.70 --arch lenet16_96 --mode both --seed 18111 \\
  --sigma-sim-mv 3.0 --stage-a-steps 180 --warmup-steps 200 --idea2-block-ch 16 \\
  --energy-weight 0.15 --delay-weight 0.15 {COMMON_FLAGS} --stage-c-steps 1000 \\
  --out-tag w18_asap7_s2_v070

echo "=== [W18 ASAP7 S3A] Residual 1:1 Charge-Share lenet32_224 k5 @ 0.70V (res_beta=0.50, stageC=1400) ==="
python3 -u exp_conv2_learning.py \\
  --tech asap7 --vdd 0.70 --arch lenet32_224 --mode both --seed 18112 \\
  --sigma-sim-mv 3.0 --stage-a-steps 140 --warmup-steps 200 --idea2-block-ch 16 \\
  --boost-base-ckpts results/w18_asap7_s2_v070.npz --boost-gamma 3.0 --boost-mix 0.55 --boost-max-ratio 30.0 --res-beta 0.50 \\
  --energy-weight 0.12 --delay-weight 0.12 {COMMON_FLAGS} --stage-c-steps 1400 \\
  --out-tag w18_asap7_s3a_res50

echo "=== [W18 ASAP7 S3B] Residual 1:1:1 Charge-Share lenet32_224_k3 @ 0.70V (res_beta=0.67, stageC=1400) ==="
python3 -u exp_conv2_learning.py \\
  --tech asap7 --vdd 0.70 --arch lenet32_224_k3 --mode both --seed 18113 \\
  --sigma-sim-mv 3.0 --stage-a-steps 140 --warmup-steps 200 --idea2-block-ch 16 \\
  --boost-base-ckpts results/w18_asap7_s2_v070.npz results/w18_asap7_s3a_res50.npz --boost-gamma 3.5 --boost-mix 0.60 --boost-max-ratio 40.0 --res-beta 0.67 \\
  --energy-weight 0.12 --delay-weight 0.12 {COMMON_FLAGS} --stage-c-steps 1400 \\
  --out-tag w18_asap7_s3b_res67

echo "=== [W18 ASAP7 S3C] Residual 1:1:1:1 Charge-Share lenet32_224_k7 @ 0.70V (res_beta=0.75, stageC=1400) ==="
python3 -u exp_conv2_learning.py \\
  --tech asap7 --vdd 0.70 --arch lenet32_224_k7 --mode both --seed 18114 \\
  --sigma-sim-mv 3.0 --stage-a-steps 140 --warmup-steps 200 --idea2-block-ch 16 \\
  --boost-base-ckpts results/w18_asap7_s2_v070.npz results/w18_asap7_s3a_res50.npz results/w18_asap7_s3b_res67.npz --boost-gamma 3.5 --boost-mix 0.60 --boost-max-ratio 40.0 --res-beta 0.75 \\
  --energy-weight 0.12 --delay-weight 0.12 {COMMON_FLAGS} --stage-c-steps 1400 \\
  --out-tag w18_asap7_s3c_res75
touch /workspace/transistor/ALL_DONE
echo "POD_COMPLETE_w18_asap7_s2s3"
""",

    "w18_ptm65_ladder": f"""#!/usr/bin/env bash
set -euo pipefail
export PATH=/usr/local/cuda/bin:/usr/local/nvidia/bin:$PATH
cd /workspace/transistor

echo "=== [W18 PTM65 TIER-0A] dense784_sp15 (~2.3k active T) @ 1.15V ==="
python3 -u exp_conv2_learning.py \\
  --tech ptm65 --vdd 1.15 --arch dense784 --ro-keep-frac 0.15 --mode both --seed 18199 \\
  --sigma-sim-mv 3.0 --stage-a-steps 0 --warmup-steps 0 \\
  --energy-weight 0.005 --delay-weight 0.005 {DENSE_FLAGS} \\
  --out-tag w18_ptm65_d784_sp15

echo "=== [W18 PTM65 TIER-0B] dense784_sp50 (~8k active T) @ 1.15V ==="
python3 -u exp_conv2_learning.py \\
  --tech ptm65 --vdd 1.15 --arch dense784 --ro-keep-frac 0.50 --mode both --seed 18200 \\
  --sigma-sim-mv 3.0 --stage-a-steps 0 --warmup-steps 0 \\
  --energy-weight 0.005 --delay-weight 0.005 {DENSE_FLAGS} \\
  --out-tag w18_ptm65_d784_sp50

for CFG in "lenet4_12_s2 0.10 0.10 l4_12_ew10 18204 4 800" "lenet8_24_s2 0.04 0.04 l8_24_ew04 18205 8 800" "lenet8_24_s2 0.30 0.30 l8_24_ew30 18206 8 800" "lenet12_32_s2 0.15 0.15 l12_32_ew15 18207 8 800" "lenet16_64 0.04 0.04 s1_ew04_dw04 18201 16 1000" "lenet16_64 0.25 0.25 s1_ew25_dw25 18202 16 1000" "lenet16_64 0.50 0.50 s1_ew50_dw50 18203 16 1000"; do
  set -- $CFG
  ARCH=$1; EW=$2; DW=$3; TAG=$4; SEED=$5; BCH=$6; SC=$7
  echo "=== [W18 PTM65 LADDER] $ARCH @ 1.15V | ew=$EW dw=$DW (stageC=$SC) ==="
  python3 -u exp_conv2_learning.py \\
    --tech ptm65 --vdd 1.15 --arch $ARCH --mode both --seed $SEED \\
    --sigma-sim-mv 3.0 --stage-a-steps 200 --warmup-steps 200 --idea2-block-ch $BCH \\
    --energy-weight $EW --delay-weight $DW {COMMON_FLAGS} --stage-c-steps $SC \\
    --out-tag w18_ptm65_${{TAG}}
done
touch /workspace/transistor/ALL_DONE
echo "POD_COMPLETE_w18_ptm65_ladder"
""",

    "w18_ptm65_s2s3": f"""#!/usr/bin/env bash
set -euo pipefail
export PATH=/usr/local/cuda/bin:/usr/local/nvidia/bin:$PATH
cd /workspace/transistor
echo "=== [W18 PTM65 S2] lenet16_96 @ 1.15V ==="
python3 -u exp_conv2_learning.py \\
  --tech ptm65 --vdd 1.15 --arch lenet16_96 --mode both --seed 18211 \\
  --sigma-sim-mv 3.0 --stage-a-steps 180 --warmup-steps 200 --idea2-block-ch 16 \\
  --energy-weight 0.18 --delay-weight 0.18 {COMMON_FLAGS} --stage-c-steps 1000 \\
  --out-tag w18_ptm65_s2_v115

echo "=== [W18 PTM65 S3A] Residual 1:1 Charge-Share lenet32_224 k5 @ 1.15V (res_beta=0.50, stageC=1400) ==="
python3 -u exp_conv2_learning.py \\
  --tech ptm65 --vdd 1.15 --arch lenet32_224 --mode both --seed 18212 \\
  --sigma-sim-mv 3.0 --stage-a-steps 140 --warmup-steps 200 --idea2-block-ch 16 \\
  --boost-base-ckpts results/w18_ptm65_s2_v115.npz --boost-gamma 3.0 --boost-mix 0.55 --boost-max-ratio 30.0 --res-beta 0.50 \\
  --energy-weight 0.14 --delay-weight 0.14 {COMMON_FLAGS} --stage-c-steps 1400 \\
  --out-tag w18_ptm65_s3a_res50

echo "=== [W18 PTM65 S3B] Residual 1:1:1 Charge-Share lenet32_224_k3 @ 1.15V (res_beta=0.67, stageC=1400) ==="
python3 -u exp_conv2_learning.py \\
  --tech ptm65 --vdd 1.15 --arch lenet32_224_k3 --mode both --seed 18213 \\
  --sigma-sim-mv 3.0 --stage-a-steps 140 --warmup-steps 200 --idea2-block-ch 16 \\
  --boost-base-ckpts results/w18_ptm65_s2_v115.npz results/w18_ptm65_s3a_res50.npz --boost-gamma 3.5 --boost-mix 0.60 --boost-max-ratio 40.0 --res-beta 0.67 \\
  --energy-weight 0.14 --delay-weight 0.14 {COMMON_FLAGS} --stage-c-steps 1400 \\
  --out-tag w18_ptm65_s3b_res67

echo "=== [W18 PTM65 S3C] Residual 1:1:1:1 Charge-Share lenet32_224_k7 @ 1.15V (res_beta=0.75, stageC=1400) ==="
python3 -u exp_conv2_learning.py \\
  --tech ptm65 --vdd 1.15 --arch lenet32_224_k7 --mode both --seed 18214 \\
  --sigma-sim-mv 3.0 --stage-a-steps 140 --warmup-steps 200 --idea2-block-ch 16 \\
  --boost-base-ckpts results/w18_ptm65_s2_v115.npz results/w18_ptm65_s3a_res50.npz results/w18_ptm65_s3b_res67.npz --boost-gamma 3.5 --boost-mix 0.60 --boost-max-ratio 40.0 --res-beta 0.75 \\
  --energy-weight 0.14 --delay-weight 0.14 {COMMON_FLAGS} --stage-c-steps 1400 \\
  --out-tag w18_ptm65_s3c_res75
touch /workspace/transistor/ALL_DONE
echo "POD_COMPLETE_w18_ptm65_s2s3"
""",

    "w18_sky130_ladder": f"""#!/usr/bin/env bash
set -euo pipefail
export PATH=/usr/local/cuda/bin:/usr/local/nvidia/bin:$PATH
cd /workspace/transistor

echo "=== [W18 SKY130 TIER-0A] dense784_sp15 (~2.3k active T) @ 1.65V ==="
python3 -u exp_conv2_learning.py \\
  --tech sky130 --vdd 1.65 --arch dense784 --ro-keep-frac 0.15 --mode both --seed 18299 \\
  --sigma-sim-mv 4.0 --stage-a-steps 0 --warmup-steps 0 \\
  --energy-weight 0.005 --delay-weight 0.005 {DENSE_FLAGS} \\
  --out-tag w18_sky130_d784_sp15

echo "=== [W18 SKY130 TIER-0B] dense784_sp50 (~8k active T) @ 1.65V ==="
python3 -u exp_conv2_learning.py \\
  --tech sky130 --vdd 1.65 --arch dense784 --ro-keep-frac 0.50 --mode both --seed 18300 \\
  --sigma-sim-mv 4.0 --stage-a-steps 0 --warmup-steps 0 \\
  --energy-weight 0.005 --delay-weight 0.005 {DENSE_FLAGS} \\
  --out-tag w18_sky130_d784_sp50

for CFG in "lenet4_12_s2 0.12 0.12 l4_12_ew12 18304 4 800" "lenet8_24_s2 0.08 0.08 l8_24_ew08 18305 8 800" "lenet8_24_s2 0.35 0.35 l8_24_ew35 18306 8 800" "lenet12_32_s2 0.18 0.18 l12_32_ew18 18307 8 800" "lenet16_64 0.10 0.10 s1_ew10_dw10 18301 16 1000" "lenet16_64 0.28 0.28 s1_ew28_dw28 18302 16 1000" "lenet16_64 0.50 0.50 s1_ew50_dw50 18303 16 1000"; do
  set -- $CFG
  ARCH=$1; EW=$2; DW=$3; TAG=$4; SEED=$5; BCH=$6; SC=$7
  echo "=== [W18 SKY130 LADDER] $ARCH @ 1.65V | ew=$EW dw=$DW (stageC=$SC) ==="
  python3 -u exp_conv2_learning.py \\
    --tech sky130 --vdd 1.65 --arch $ARCH --mode both --seed $SEED \\
    --sigma-sim-mv 4.0 --stage-a-steps 200 --warmup-steps 200 --idea2-block-ch $BCH \\
    --energy-weight $EW --delay-weight $DW {COMMON_FLAGS} --stage-c-steps $SC \\
    --out-tag w18_sky130_${{TAG}}
done
touch /workspace/transistor/ALL_DONE
echo "POD_COMPLETE_w18_sky130_ladder"
""",

    "w18_sky130_s2s3": f"""#!/usr/bin/env bash
set -euo pipefail
export PATH=/usr/local/cuda/bin:/usr/local/nvidia/bin:$PATH
cd /workspace/transistor
echo "=== [W18 SKY130 S2] lenet16_96 @ 1.65V ==="
python3 -u exp_conv2_learning.py \\
  --tech sky130 --vdd 1.65 --arch lenet16_96 --mode both --seed 18311 \\
  --sigma-sim-mv 4.0 --stage-a-steps 180 --warmup-steps 200 --idea2-block-ch 16 \\
  --energy-weight 0.20 --delay-weight 0.20 {COMMON_FLAGS} --stage-c-steps 1000 \\
  --out-tag w18_sky130_s2_v165

echo "=== [W18 SKY130 S3A] Residual 1:1 Charge-Share lenet32_224 k5 @ 1.65V (res_beta=0.50, stageC=1400) ==="
python3 -u exp_conv2_learning.py \\
  --tech sky130 --vdd 1.65 --arch lenet32_224 --mode both --seed 18312 \\
  --sigma-sim-mv 4.0 --stage-a-steps 140 --warmup-steps 200 --idea2-block-ch 16 \\
  --boost-base-ckpts results/w18_sky130_s2_v165.npz --boost-gamma 3.0 --boost-mix 0.55 --boost-max-ratio 30.0 --res-beta 0.50 \\
  --energy-weight 0.16 --delay-weight 0.16 {COMMON_FLAGS} --stage-c-steps 1400 \\
  --out-tag w18_sky130_s3a_res50

echo "=== [W18 SKY130 S3B] Residual 1:1:1 Charge-Share lenet32_224_k3 @ 1.65V (res_beta=0.67, stageC=1400) ==="
python3 -u exp_conv2_learning.py \\
  --tech sky130 --vdd 1.65 --arch lenet32_224_k3 --mode both --seed 18313 \\
  --sigma-sim-mv 4.0 --stage-a-steps 140 --warmup-steps 200 --idea2-block-ch 16 \\
  --boost-base-ckpts results/w18_sky130_s2_v165.npz results/w18_sky130_s3a_res50.npz --boost-gamma 3.5 --boost-mix 0.60 --boost-max-ratio 40.0 --res-beta 0.67 \\
  --energy-weight 0.16 --delay-weight 0.16 {COMMON_FLAGS} --stage-c-steps 1400 \\
  --out-tag w18_sky130_s3b_res67

echo "=== [W18 SKY130 S3C] Residual 1:1:1:1 Charge-Share lenet32_224_k7 @ 1.65V (res_beta=0.75, stageC=1400) ==="
python3 -u exp_conv2_learning.py \\
  --tech sky130 --vdd 1.65 --arch lenet32_224_k7 --mode both --seed 18314 \\
  --sigma-sim-mv 4.0 --stage-a-steps 140 --warmup-steps 200 --idea2-block-ch 16 \\
  --boost-base-ckpts results/w18_sky130_s2_v165.npz results/w18_sky130_s3a_res50.npz results/w18_sky130_s3b_res67.npz --boost-gamma 3.5 --boost-mix 0.60 --boost-max-ratio 40.0 --res-beta 0.75 \\
  --energy-weight 0.16 --delay-weight 0.16 {COMMON_FLAGS} --stage-c-steps 1400 \\
  --out-tag w18_sky130_s3c_res75
touch /workspace/transistor/ALL_DONE
echo "POD_COMPLETE_w18_sky130_s2s3"
""",
}

POD_NAMES = list(POD_JOBS.keys())


def gql(query: str, variables: dict | None = None) -> dict:
    api_key = os.environ["RUNPOD_API_KEY"]
    body = json.dumps({"query": query, "variables": variables or {}}).encode()
    last_err = None
    for attempt in range(4):
        try:
            req = urllib.request.Request(
                f"https://api.runpod.io/graphql?api_key={api_key}",
                data=body,
                headers={"Content-Type": "application/json", "User-Agent": "curl/8.0"},
            )
            with urllib.request.urlopen(req, timeout=45) as resp:
                res = json.loads(resp.read().decode())
            if "errors" in res:
                raise RuntimeError(f"GraphQL error: {res['errors']}")
            return res["data"]
        except Exception as e:
            last_err = e
            if attempt < 3 and ("502" in str(e) or "503" in str(e) or "504" in str(e) or "timed out" in str(e).lower()):
                time.sleep(3 * (attempt + 1))
                continue
            raise
    raise RuntimeError(f"GraphQL failed: {last_err}")


def deploy_pod(name: str, pubkey: str) -> dict:
    m = """
    mutation($input: PodFindAndDeployOnDemandInput!) {
      podFindAndDeployOnDemand(input: $input) { id name costPerHr machine { gpuDisplayName } }
    }
    """
    last_err = None
    for gpu_id, cloud_type in GPU_PRIORITY:
        try:
            inp = {
                "cloudType": cloud_type, "gpuCount": 1, "volumeInGb": 25, "containerDiskInGb": 25,
                "minVcpuCount": 4, "minMemoryInGb": 24, "gpuTypeId": gpu_id,
                "name": name, "imageName": IMAGE, "dockerArgs": "",
                "ports": "22/tcp", "volumeMountPath": "/workspace",
                "env": [{"key": "PUBLIC_KEY", "value": pubkey}],
            }
            pod = gql(m, {"input": inp})["podFindAndDeployOnDemand"]
            print(f"  [DEPLOYED] {name} -> {pod['id']} | {pod.get('machine', {}).get('gpuDisplayName', gpu_id)} ({cloud_type}) @ ${pod['costPerHr']:.2f}/hr", flush=True)
            return pod
        except Exception as e:
            last_err = e
            print(f"  [SKIP] {name} on {gpu_id} ({cloud_type}): {str(e)[:100]}", flush=True)
    raise RuntimeError(f"Could not deploy {name}: {last_err}")


def get_pod_ssh(pod_id: str) -> tuple[str, int] | None:
    q = "query($id: String!) { pod(input: { podId: $id }) { runtime { ports { ip isIpPublic privatePort publicPort } } } }"
    p = gql(q, {"id": pod_id})["pod"]
    if not p or not p.get("runtime") or not p["runtime"].get("ports"):
        return None
    for prt in p["runtime"]["ports"]:
        if prt.get("privatePort") == 22 and prt.get("isIpPublic"):
            return prt["ip"], int(prt["publicPort"])
    return None


def terminate_pod(pod_id: str) -> None:
    gql("mutation($id: String!) { podTerminate(input: { podId: $id }) }", {"id": pod_id})
    print(f"  [TERMINATED] pod_id={pod_id}", flush=True)


def ssh_cmd(ip: str, port: int, remote_cmd: str, timeout: int = 180) -> subprocess.CompletedProcess:
    return subprocess.run(
        [
            "ssh", "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
            "-o", "ConnectTimeout=15", "-o", "BatchMode=yes",
            "-i", os.path.expanduser("~/.ssh/id_ed25519"),
            "-p", str(port), f"root@{ip}", remote_cmd,
        ],
        capture_output=True, text=True, timeout=timeout,
    )


def scp_chunked(ip: str, port: int, local_tar: str, remote_tar: str) -> None:
    cdir = f"/tmp/w18_chk_{port}"
    subprocess.run(f"rm -rf {cdir} && mkdir -p {cdir} && split -b 4000k {local_tar} {cdir}/p_", shell=True, check=True)
    ssh_cmd(ip, port, "rm -rf /workspace/chunks && mkdir -p /workspace/chunks", timeout=30)
    for fn in sorted(os.listdir(cdir)):
        for attempt in range(4):
            try:
                subprocess.run(
                    [
                        "scp", "-O", "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
                        "-o", "ServerAliveInterval=15", "-i", os.path.expanduser("~/.ssh/id_ed25519"),
                        "-P", str(port), os.path.join(cdir, fn), f"root@{ip}:/workspace/chunks/{fn}",
                    ],
                    check=True, timeout=180,
                )
                break
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(2)
    r = ssh_cmd(ip, port, f"cat /workspace/chunks/p_* > {remote_tar} && rm -rf /workspace/chunks", timeout=60)
    assert r.returncode == 0, f"cat failed: {r.stderr}"


def scp_from(ip: str, port: int, remote_path: str, local_path: str, timeout: int = 300) -> None:
    for attempt in range(4):
        try:
            subprocess.run(
                [
                    "scp", "-O", "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
                    "-o", "ServerAliveInterval=15", "-i", os.path.expanduser("~/.ssh/id_ed25519"),
                    "-P", str(port), f"root@{ip}:{remote_path}", local_path,
                ],
                check=True, timeout=timeout,
            )
            return
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2)


def build_pdk_payload(pdk_bank_key: str) -> str:
    tar_path = f"/tmp/transistor_w18_{pdk_bank_key}.tar.gz"
    bank_rel = f"sim/bsim_luts/bsim_lut_v2_bank_{pdk_bank_key}.npz"
    raw_tar = f"/tmp/transistor_w18_{pdk_bank_key}.tar"
    subprocess.run(
        [
            "tar", "-C", WORKDIR,
            "--exclude=sim/lib*.so", "--exclude=__pycache__", "--exclude=*.pyc",
            "--exclude=sim/bsim_luts",
            "-cf", raw_tar,
            "sim", "evo", "tasks",
            "run_sota_mnist.py", "exp_conv2_learning.py",
        ],
        check=True,
    )
    subprocess.run(["tar", "-C", WORKDIR, "-rf", raw_tar, bank_rel], check=True)
    subprocess.run(["gzip", "-f", raw_tar], check=True)
    return tar_path


def launch_wave18(pod_names: list[str]) -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    pubkey = open(os.path.expanduser("~/.ssh/id_ed25519.pub")).read().strip()
    tars = {k: build_pdk_payload(k) for k in set(POD_PDK[n] for n in pod_names)}

    state: dict[str, dict] = {}
    if os.path.exists(STATE_PATH):
        try:
            state = json.load(open(STATE_PATH))
        except Exception:
            state = {}

    for name in pod_names:
        if name in state and state[name].get("status") in ("RUNNING", "PROVISIONING"):
            continue
        pod = deploy_pod(name, pubkey)
        state[name] = {
            "id": pod["id"],
            "gpu": pod.get("machine", {}).get("gpuDisplayName", "unknown"),
            "cost_per_hr": float(pod.get("costPerHr") or 0),
            "status": "PROVISIONING",
            "ip": None,
            "port": None,
        }
        json.dump(state, open(STATE_PATH, "w"), indent=2)

    pending = [n for n in pod_names if state[n]["status"] == "PROVISIONING"]
    t_wait = time.perf_counter()
    while pending and time.perf_counter() - t_wait < 480:
        for name in list(pending):
            info = state[name]
            addr = get_pod_ssh(info["id"])
            if not addr:
                continue
            ip, port = addr
            try:
                chk = ssh_cmd(ip, port, "nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader", timeout=20)
                if chk.returncode != 0:
                    continue
                gpu_line = chk.stdout.strip().splitlines()[0]
                print(f"\n[{name}] SSH READY @ {ip}:{port} -> {gpu_line}", flush=True)
                info["ip"], info["port"] = ip, port
                ssh_cmd(ip, port, "mkdir -p /workspace/transistor/results /workspace/transistor/data", timeout=20)
                scp_chunked(ip, port, tars[POD_PDK[name]], "/workspace/code_w18.tar.gz")
                job_local = f"/tmp/job_{name}.sh"
                open(job_local, "w").write(POD_JOBS[name])
                subprocess.run(
                    [
                        "scp", "-O", "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
                        "-i", os.path.expanduser("~/.ssh/id_ed25519"),
                        "-P", str(port), job_local, f"root@{ip}:/workspace/transistor/run_job.sh",
                    ],
                    check=True, timeout=60,
                )

                setup_cmd = (
                    "set -e; export PATH=/usr/local/cuda/bin:/usr/local/nvidia/bin:$PATH; "
                    "cd /workspace/transistor; "
                    "tar --no-same-owner --no-same-permissions -xzf /workspace/code_w18.tar.gz -C /workspace/transistor; "
                    "[ -f data/mnist.npz ] || curl -fsSL https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz -o data/mnist.npz; "
                    "CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d '.'); "
                    "gcc -O3 -fopenmp -shared -fPIC sim/c_ekv.c -o sim/libekv.so -lm; "
                    "nvcc -O3 --use_fast_math -std=c++17 -arch=sm_${CC} --compiler-options -fPIC -shared sim/cuda_conv.cu -o sim/libcuda_conv.so; "
                    "chmod +x /workspace/transistor/run_job.sh; "
                    "nohup bash /workspace/transistor/run_job.sh > /workspace/transistor/run.log 2>&1 < /dev/null & "
                    "echo LAUNCHED_PID=$!"
                )
                r = ssh_cmd(ip, port, setup_cmd, timeout=240)
                print(r.stdout.strip(), flush=True)
                if r.returncode != 0 or "LAUNCHED_PID=" not in r.stdout:
                    print(f"[{name}] SETUP FAILED! Terminating bad pod! stderr={r.stderr}", flush=True)
                    terminate_pod(info["id"])
                    info["status"] = "SETUP_FAILED_TERMINATED"
                else:
                    info["status"] = "RUNNING"
                pending.remove(name)
                json.dump(state, open(STATE_PATH, "w"), indent=2)
            except Exception as e:
                print(f"  [{name}] waiting for ssh ({ip}:{port}): {str(e)[:100]}", flush=True)
        if pending:
            time.sleep(8)


def monitor_and_collect(poll_sec: int = 180) -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    while True:
        state = json.load(open(STATE_PATH))
        active = [n for n, v in state.items() if v.get("status") == "RUNNING"]
        if not active:
            print("[WAVE18] ALL WAVE 18 PODS FINISHED AND TERMINATED!", flush=True)
            break
        print(f"\n================ [WAVE 18 MONITOR {time.strftime('%H:%M:%S')}] active={len(active)} ================", flush=True)
        for name in active:
            v = state[name]
            ip, port = v["ip"], v["port"]
            try:
                chk = ssh_cmd(
                    ip, port,
                    "DONE=0; [ -f /workspace/transistor/ALL_DONE ] && DONE=1; "
                    "ALIVE=0; pgrep -f '[r]un_job.sh|[e]xp_conv2_learning' >/dev/null && ALIVE=1; "
                    "NC=$(ls /workspace/transistor/results/w18_*.npz 2>/dev/null | wc -l); "
                    "echo \"STATE alive=$ALIVE done=$DONE ckpts=$NC\"; "
                    "tail -n 5 /workspace/transistor/run.log 2>/dev/null || true",
                    timeout=30,
                )
                out = chk.stdout.strip()
                print(f"--- {name} ({v['gpu']}, ${v['cost_per_hr']:.2f}/hr) ---\n{out}", flush=True)
                if "done=1" in out:
                    print(f"[{name}] DONE! Downloading checkpoints & terminating pod {v['id']}...", flush=True)
                    ssh_cmd(
                        ip, port,
                        "cd /workspace/transistor/results && tar -czf /workspace/pod_results.tar.gz w18_* && cp /workspace/transistor/run.log /workspace/pod_run.log",
                        timeout=180,
                    )
                    scp_from(ip, port, "/workspace/pod_results.tar.gz", os.path.join(OUT_DIR, f"{name}_results.tar.gz"))
                    scp_from(ip, port, "/workspace/pod_run.log", os.path.join(OUT_DIR, f"{name}_run.log"))
                    subprocess.run(["tar", "-xzf", os.path.join(OUT_DIR, f"{name}_results.tar.gz"), "-C", OUT_DIR], check=True)
                    terminate_pod(v["id"])
                    v["status"] = "DONE_TERMINATED"
                    json.dump(state, open(STATE_PATH, "w"), indent=2)
                elif "alive=0" in out and "done=0" in out:
                    print(f"[{name}] CRASHED/STOPPED EARLY! Downloading partial results & terminating pod {v['id']}...", flush=True)
                    try:
                        ssh_cmd(ip, port, "cd /workspace/transistor/results && tar -czf /workspace/pod_results.tar.gz w18_* 2>/dev/null || true", timeout=60)
                        scp_from(ip, port, "/workspace/transistor/run.log", os.path.join(OUT_DIR, f"{name}_crash.log"))
                        scp_from(ip, port, "/workspace/pod_results.tar.gz", os.path.join(OUT_DIR, f"{name}_partial.tar.gz"))
                    except Exception:
                        pass
                    terminate_pod(v["id"])
                    v["status"] = "CRASHED_TERMINATED"
                    json.dump(state, open(STATE_PATH, "w"), indent=2)
            except Exception as e:
                print(f"  [{name}] monitor err: {str(e)[:120]}", flush=True)
        still = [n for n, v in json.load(open(STATE_PATH)).items() if v.get("status") == "RUNNING"]
        if not still:
            print("[WAVE18] ALL WAVE 18 PODS FINISHED AND TERMINATED!", flush=True)
            break
        time.sleep(poll_sec)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["launch", "monitor"])
    ap.add_argument("--pods", nargs="+", default=POD_NAMES)
    ap.add_argument("--poll-sec", type=int, default=180)
    args = ap.parse_args()
    if args.action == "launch":
        launch_wave18(args.pods)
    else:
        monitor_and_collect(args.poll_sec)


if __name__ == "__main__":
    main()
