#!/usr/bin/env python3
"""Wave 17 Unified All-Upgrades 3-Node Suite (8x GPU on RunPod):
  Every single trunk trains natively with ALL upgrades unified:
    1. v2 High-Res (192x128) Unit-Finger 15-Corner BSIM LUT Banks ({tt,ff,ss,fs,sf} x {-40,27,125}C)
       - ASAP7  : W_unit=0.072um (1 fin),   NL=6  legal L in [20..80]nm
       - PTM65  : W_unit=0.260um (1 finger), NL=10 legal L in [65..1500]nm + vendor ICsprout 55nm metal
       - SKY130A: W_unit=0.500um (1 finger), NL=10 legal L (Ln>=0.15, Lp>=0.35) + Magic PEX
    2. Exact in-training unit-finger W quantization + exact discrete L-grid snapping (0 L-interp error!)
    3. Minimax/CVaR worst-corner loss (--cvar-weight 0.35) globally & per-class
    4. k_pvt=4 in Stage C with automotive -40C/+125C +/-3-sigma foundry corner anchors
    5. Readout Pelgrom area floor (--ro-min-w-mult 2.0) + Stage-C readout energy exemption (--ro-exempt-energy)
    6. Physical equal-cap switched-cap charge-sharing residual co-training (--res-beta 0.50 / 0.67 on S3A/S3B)

  8 Pods (22 trunks total across all 3 nodes):
    1. w17_asap7_sweep  : ASAP7 0.55V lenet16_96 3-pt EDP sweep: (0.15,0.15), (0.30,0.30), (0.50,0.50)
    2. w17_asap7_extra  : ASAP7 0.55V lenet16_96 accuracy anchor (0.04,0.04) + ultra-E (0.65,0.20)
    3. w17_asap7_s2s3   : ASAP7 0.70V S2 lenet16_96 -> S3A lenet24_160 (res=0.50) -> S3B lenet24_160_k3 (res=0.67)
    4. w17_ptm65_sweep  : PTM65 1.15V lenet16_64 3-pt EDP sweep: (0.15,0.15), (0.30,0.30), (0.50,0.50)
    5. w17_ptm65_extra  : PTM65 1.15V lenet16_64 accuracy anchor (0.04,0.04) + ultra-E (0.65,0.20)
    6. w17_ptm65_s2s3   : PTM65 1.15V S2 lenet16_96 -> S3A lenet24_160 (res=0.50) -> S3B lenet24_160_k3 (res=0.67)
    7. w17_sky130_sweep : SKY130 1.65V lenet16_64 3-pt EDP sweep: (0.10,0.10), (0.28,0.28), (0.48,0.48)
    8. w17_sky130_s2s3  : SKY130 1.65V S2 lenet16_96 -> S3A lenet24_160 (res=0.50) -> S3B lenet24_160_k3 (res=0.67)
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
import urllib.request

WORKDIR = "/home/matt/transistor"
STATE_PATH = os.path.join(WORKDIR, "results", "runpod_wave17_state.json")
OUT_DIR = os.path.join(WORKDIR, "results", "runpod_wave17")
IMAGE = "runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04"

GPU_PRIORITY = [
    ("NVIDIA GeForce RTX 5090", "SECURE"),
    ("NVIDIA GeForce RTX 5090", "COMMUNITY"),
    ("NVIDIA GeForce RTX 4090", "SECURE"),
    ("NVIDIA GeForce RTX 4090", "COMMUNITY"),
    ("NVIDIA RTX 6000 Ada Generation", "SECURE"),
    ("NVIDIA RTX 6000 Ada Generation", "COMMUNITY"),
    ("NVIDIA L40S", "SECURE"),
    ("NVIDIA L40S", "COMMUNITY"),
    ("NVIDIA RTX PRO 6000 Blackwell Server Edition", "COMMUNITY"),
    ("NVIDIA RTX PRO 6000 Blackwell Workstation Edition", "COMMUNITY"),
    ("NVIDIA A100 80GB PCIe", "COMMUNITY"),
    ("NVIDIA GeForce RTX 3090 Ti", "SECURE"),
    ("NVIDIA GeForce RTX 3090 Ti", "COMMUNITY"),
    ("NVIDIA A40", "SECURE"),
    ("NVIDIA A40", "COMMUNITY"),
]

POD_PDK = {
    "w17_asap7_sweep": "asap7_rvt",
    "w17_asap7_extra": "asap7_rvt",
    "w17_asap7_s2s3": "asap7_rvt",
    "w17_ptm65_sweep": "ptm65",
    "w17_ptm65_extra": "ptm65",
    "w17_ptm65_s2s3": "ptm65",
    "w17_sky130_sweep": "sky130_lvt",
    "w17_sky130_s2s3": "sky130_lvt",
    "w17_asap7_v070_edp": "asap7_rvt",
    "w17_asap7_s3b": "asap7_rvt",
    "w17_ptm65_s3b": "ptm65",
}

COMMON_FLAGS = (
    "--bsim-lut auto --enforce-drc "
    "--cvar-weight 0.35 --ro-min-w-mult 2.0 --ro-exempt-energy --corner-anchor-stage-c "
    "--use-fisher-lda --affine-aug --skip-baseline-probe --joint-hidden-es "
    "--idea2-sweeps 2 --idea2-block-ch 16 --idea2-steps-per-blk 14 --idea2-pairs 128 --idea2-per-class 8 "
    "--stage-c-steps 1000 --stage-c-pairs 512 --stage-c-per-class 14 --stage-c-kpvt 4 --test-corners 20"
)

POD_JOBS: dict[str, str] = {
    "w17_asap7_sweep": f"""#!/usr/bin/env bash
set -euo pipefail
export PATH=/usr/local/cuda/bin:/usr/local/nvidia/bin:$PATH
cd /workspace/transistor
for CFG in "0.15 0.15 ew15_dw15 17101" "0.30 0.30 ew30_dw30 17102" "0.50 0.50 ew50_dw50 17103"; do
  set -- $CFG
  EW=$1; DW=$2; TAG=$3; SEED=$4
  echo "=== [W17 ASAP7 SWEEP] lenet16_96 @ 0.55V | ew=$EW dw=$DW ==="
  python3 -u exp_conv2_learning.py \\
    --tech asap7 --vdd 0.55 --arch lenet16_96 --mode both --seed $SEED \\
    --sigma-sim-mv 3.0 --t-settle-mult 2.6 --stage-a-steps 200 --warmup-steps 200 \\
    --energy-weight $EW --delay-weight $DW {COMMON_FLAGS} \\
    --out-tag w17_asap7_s1_${{TAG}}
done
touch /workspace/transistor/ALL_DONE
echo "POD_COMPLETE_w17_asap7_sweep"
""",

    "w17_asap7_extra": f"""#!/usr/bin/env bash
set -euo pipefail
export PATH=/usr/local/cuda/bin:/usr/local/nvidia/bin:$PATH
cd /workspace/transistor
for CFG in "0.04 0.04 ew04_dw04 17104" "0.65 0.20 ew65_dw20 17105"; do
  set -- $CFG
  EW=$1; DW=$2; TAG=$3; SEED=$4
  echo "=== [W17 ASAP7 EXTRA] lenet16_96 @ 0.55V | ew=$EW dw=$DW ==="
  python3 -u exp_conv2_learning.py \\
    --tech asap7 --vdd 0.55 --arch lenet16_96 --mode both --seed $SEED \\
    --sigma-sim-mv 3.0 --t-settle-mult 2.6 --stage-a-steps 200 --warmup-steps 200 \\
    --energy-weight $EW --delay-weight $DW {COMMON_FLAGS} \\
    --out-tag w17_asap7_s1_${{TAG}}
done
touch /workspace/transistor/ALL_DONE
echo "POD_COMPLETE_w17_asap7_extra"
""",

    "w17_asap7_v070_edp": f"""#!/usr/bin/env bash
set -euo pipefail
export PATH=/usr/local/cuda/bin:/usr/local/nvidia/bin:$PATH
cd /workspace/transistor
for CFG in "lenet16_64 0.30 0.30 s1_v070_ew30_dw30 17121" "lenet16_64 0.50 0.50 s1_v070_ew50_dw50 17122" "lenet16_96 0.04 0.04 v070_ew04_dw04 17123"; do
  set -- $CFG
  ARCH=$1; EW=$2; DW=$3; TAG=$4; SEED=$5
  echo "=== [W17 ASAP7 0.70V EDP] $ARCH @ 0.70V | ew=$EW dw=$DW ==="
  python3 -u exp_conv2_learning.py \\
    --tech asap7 --vdd 0.70 --arch $ARCH --mode both --seed $SEED \\
    --sigma-sim-mv 3.0 --t-settle-mult 3.3 --stage-a-steps 200 --warmup-steps 200 \\
    --energy-weight $EW --delay-weight $DW {COMMON_FLAGS} \\
    --out-tag w17_asap7_${{TAG}}
done
touch /workspace/transistor/ALL_DONE
echo "POD_COMPLETE_w17_asap7_v070_edp"
""",

    "w17_asap7_s3b": f"""#!/usr/bin/env bash
set -euo pipefail
export PATH=/usr/local/cuda/bin:/usr/local/nvidia/bin:$PATH
cd /workspace/transistor
cp results/runpod_wave17/w17_asap7_s2_v070.npz results/w17_asap7_s2_v070.npz
cp results/runpod_wave17/w17_asap7_s3a_res50.npz results/w17_asap7_s3a_res50.npz
echo "=== [W17 ASAP7 S3B] Residual 1:1:1 Charge-Share lenet24_160_k3 @ 0.70V (res_beta=0.67) ==="
python3 -u exp_conv2_learning.py \\
  --tech asap7 --vdd 0.70 --arch lenet24_160_k3 --mode both --seed 17113 \\
  --sigma-sim-mv 3.0 --t-settle-mult 3.3 --stage-a-steps 160 --warmup-steps 200 \\
  --boost-base-ckpts results/w17_asap7_s2_v070.npz results/w17_asap7_s3a_res50.npz --boost-gamma 4.5 --boost-mix 0.70 --boost-max-ratio 60.0 --res-beta 0.67 \\
  --energy-weight 0.15 --delay-weight 0.15 {COMMON_FLAGS} \\
  --out-tag w17_asap7_s3b_res67
touch /workspace/transistor/ALL_DONE
echo "POD_COMPLETE_w17_asap7_s3b"
""",

    "w17_ptm65_s3b": f"""#!/usr/bin/env bash
set -euo pipefail
export PATH=/usr/local/cuda/bin:/usr/local/nvidia/bin:$PATH
cd /workspace/transistor
cp results/runpod_wave17/w17_ptm65_s2_v115.npz results/w17_ptm65_s2_v115.npz
cp results/runpod_wave17/w17_ptm65_s3a_res50.npz results/w17_ptm65_s3a_res50.npz
echo "=== [W17 PTM65 S3B] Residual 1:1:1 Charge-Share lenet24_160_k3 @ 1.15V (res_beta=0.67) ==="
python3 -u exp_conv2_learning.py \\
  --tech ptm65 --vdd 1.15 --arch lenet24_160_k3 --mode both --seed 17213 \\
  --sigma-sim-mv 3.0 --t-settle-mult 2.8 --stage-a-steps 160 --warmup-steps 200 \\
  --boost-base-ckpts results/w17_ptm65_s2_v115.npz results/w17_ptm65_s3a_res50.npz --boost-gamma 4.5 --boost-mix 0.70 --boost-max-ratio 60.0 --res-beta 0.67 \\
  --energy-weight 0.15 --delay-weight 0.15 {COMMON_FLAGS} \\
  --out-tag w17_ptm65_s3b_res67
touch /workspace/transistor/ALL_DONE
echo "POD_COMPLETE_w17_ptm65_s3b"
""",

    "w17_asap7_s2s3": f"""#!/usr/bin/env bash
set -euo pipefail
export PATH=/usr/local/cuda/bin:/usr/local/nvidia/bin:$PATH
cd /workspace/transistor
echo "=== [W17 ASAP7 S2] lenet16_96 @ 0.70V ==="
python3 -u exp_conv2_learning.py \\
  --tech asap7 --vdd 0.70 --arch lenet16_96 --mode both --seed 17111 \\
  --sigma-sim-mv 3.0 --t-settle-mult 3.3 --stage-a-steps 180 --warmup-steps 200 \\
  --energy-weight 0.18 --delay-weight 0.18 {COMMON_FLAGS} \\
  --out-tag w17_asap7_s2_v070

echo "=== [W17 ASAP7 S3A] Residual 1:1 Charge-Share lenet24_160 k5 @ 0.70V (res_beta=0.50) ==="
python3 -u exp_conv2_learning.py \\
  --tech asap7 --vdd 0.70 --arch lenet24_160 --mode both --seed 17112 \\
  --sigma-sim-mv 3.0 --t-settle-mult 3.3 --stage-a-steps 160 --warmup-steps 200 \\
  --boost-base-ckpts results/w17_asap7_s2_v070.npz --boost-gamma 4.0 --boost-mix 0.70 --boost-max-ratio 60.0 --res-beta 0.50 \\
  --energy-weight 0.15 --delay-weight 0.15 {COMMON_FLAGS} \\
  --out-tag w17_asap7_s3a_res50

echo "=== [W17 ASAP7 S3B] Residual 1:1:1 Charge-Share lenet24_160_k3 @ 0.70V (res_beta=0.67) ==="
python3 -u exp_conv2_learning.py \\
  --tech asap7 --vdd 0.70 --arch lenet24_160_k3 --mode both --seed 17113 \\
  --sigma-sim-mv 3.0 --t-settle-mult 3.3 --stage-a-steps 160 --warmup-steps 200 \\
  --boost-base-ckpts results/w17_asap7_s2_v070.npz results/w17_asap7_s3a_res50.npz --boost-gamma 4.5 --boost-mix 0.70 --boost-max-ratio 60.0 --res-beta 0.67 \\
  --energy-weight 0.15 --delay-weight 0.15 {COMMON_FLAGS} \\
  --out-tag w17_asap7_s3b_res67
touch /workspace/transistor/ALL_DONE
echo "POD_COMPLETE_w17_asap7_s2s3"
""",

    "w17_ptm65_sweep": f"""#!/usr/bin/env bash
set -euo pipefail
export PATH=/usr/local/cuda/bin:/usr/local/nvidia/bin:$PATH
cd /workspace/transistor
for CFG in "0.15 0.15 ew15_dw15 17201" "0.30 0.30 ew30_dw30 17202" "0.50 0.50 ew50_dw50 17203"; do
  set -- $CFG
  EW=$1; DW=$2; TAG=$3; SEED=$4
  echo "=== [W17 PTM65 SWEEP] lenet16_64 @ 1.15V | ew=$EW dw=$DW ==="
  python3 -u exp_conv2_learning.py \\
    --tech ptm65 --vdd 1.15 --arch lenet16_64 --mode both --seed $SEED \\
    --sigma-sim-mv 3.0 --t-settle-mult 2.8 --stage-a-steps 200 --warmup-steps 200 \\
    --energy-weight $EW --delay-weight $DW {COMMON_FLAGS} \\
    --out-tag w17_ptm65_s1_${{TAG}}
done
touch /workspace/transistor/ALL_DONE
echo "POD_COMPLETE_w17_ptm65_sweep"
""",

    "w17_ptm65_extra": f"""#!/usr/bin/env bash
set -euo pipefail
export PATH=/usr/local/cuda/bin:/usr/local/nvidia/bin:$PATH
cd /workspace/transistor
for CFG in "0.04 0.04 ew04_dw04 17204" "0.65 0.20 ew65_dw20 17205"; do
  set -- $CFG
  EW=$1; DW=$2; TAG=$3; SEED=$4
  echo "=== [W17 PTM65 EXTRA] lenet16_64 @ 1.15V | ew=$EW dw=$DW ==="
  python3 -u exp_conv2_learning.py \\
    --tech ptm65 --vdd 1.15 --arch lenet16_64 --mode both --seed $SEED \\
    --sigma-sim-mv 3.0 --t-settle-mult 2.8 --stage-a-steps 200 --warmup-steps 200 \\
    --energy-weight $EW --delay-weight $DW {COMMON_FLAGS} \\
    --out-tag w17_ptm65_s1_${{TAG}}
done
touch /workspace/transistor/ALL_DONE
echo "POD_COMPLETE_w17_ptm65_extra"
""",

    "w17_ptm65_s2s3": f"""#!/usr/bin/env bash
set -euo pipefail
export PATH=/usr/local/cuda/bin:/usr/local/nvidia/bin:$PATH
cd /workspace/transistor
echo "=== [W17 PTM65 S2] lenet16_96 @ 1.15V ==="
python3 -u exp_conv2_learning.py \\
  --tech ptm65 --vdd 1.15 --arch lenet16_96 --mode both --seed 17211 \\
  --sigma-sim-mv 3.0 --t-settle-mult 2.8 --stage-a-steps 180 --warmup-steps 200 \\
  --energy-weight 0.20 --delay-weight 0.20 {COMMON_FLAGS} \\
  --out-tag w17_ptm65_s2_v115

echo "=== [W17 PTM65 S3A] Residual 1:1 Charge-Share lenet24_160 k5 @ 1.15V (res_beta=0.50) ==="
python3 -u exp_conv2_learning.py \\
  --tech ptm65 --vdd 1.15 --arch lenet24_160 --mode both --seed 17212 \\
  --sigma-sim-mv 3.0 --t-settle-mult 2.8 --stage-a-steps 160 --warmup-steps 200 \\
  --boost-base-ckpts results/w17_ptm65_s2_v115.npz --boost-gamma 4.0 --boost-mix 0.70 --boost-max-ratio 60.0 --res-beta 0.50 \\
  --energy-weight 0.18 --delay-weight 0.18 {COMMON_FLAGS} \\
  --out-tag w17_ptm65_s3a_res50

echo "=== [W17 PTM65 S3B] Residual 1:1:1 Charge-Share lenet24_160_k3 @ 1.15V (res_beta=0.67) ==="
python3 -u exp_conv2_learning.py \\
  --tech ptm65 --vdd 1.15 --arch lenet24_160_k3 --mode both --seed 17213 \\
  --sigma-sim-mv 3.0 --t-settle-mult 2.8 --stage-a-steps 160 --warmup-steps 200 \\
  --boost-base-ckpts results/w17_ptm65_s2_v115.npz results/w17_ptm65_s3a_res50.npz --boost-gamma 4.5 --boost-mix 0.70 --boost-max-ratio 60.0 --res-beta 0.67 \\
  --energy-weight 0.18 --delay-weight 0.18 {COMMON_FLAGS} \\
  --out-tag w17_ptm65_s3b_res67
touch /workspace/transistor/ALL_DONE
echo "POD_COMPLETE_w17_ptm65_s2s3"
""",

    "w17_sky130_sweep": f"""#!/usr/bin/env bash
set -euo pipefail
export PATH=/usr/local/cuda/bin:/usr/local/nvidia/bin:$PATH
cd /workspace/transistor
for CFG in "0.10 0.10 ew10_dw10 17301" "0.28 0.28 ew28_dw28 17302" "0.48 0.48 ew48_dw48 17303"; do
  set -- $CFG
  EW=$1; DW=$2; TAG=$3; SEED=$4
  echo "=== [W17 SKY130 SWEEP] lenet16_64 @ 1.65V | ew=$EW dw=$DW ==="
  python3 -u exp_conv2_learning.py \\
    --tech sky130 --vdd 1.65 --arch lenet16_64 --mode both --seed $SEED \\
    --sigma-sim-mv 4.0 --t-settle-mult 3.4 --stage-a-steps 200 --warmup-steps 200 \\
    --energy-weight $EW --delay-weight $DW {COMMON_FLAGS} \\
    --out-tag w17_sky130_s1_${{TAG}}
done
touch /workspace/transistor/ALL_DONE
echo "POD_COMPLETE_w17_sky130_sweep"
""",

    "w17_sky130_s2s3": f"""#!/usr/bin/env bash
set -euo pipefail
export PATH=/usr/local/cuda/bin:/usr/local/nvidia/bin:$PATH
cd /workspace/transistor
echo "=== [W17 SKY130 S2] lenet16_96 @ 1.65V ==="
python3 -u exp_conv2_learning.py \\
  --tech sky130 --vdd 1.65 --arch lenet16_96 --mode both --seed 17311 \\
  --sigma-sim-mv 4.0 --t-settle-mult 3.4 --stage-a-steps 180 --warmup-steps 200 \\
  --energy-weight 0.20 --delay-weight 0.20 {COMMON_FLAGS} \\
  --out-tag w17_sky130_s2_v165

echo "=== [W17 SKY130 S3A] Residual 1:1 Charge-Share lenet24_160 k5 @ 1.65V (res_beta=0.50) ==="
python3 -u exp_conv2_learning.py \\
  --tech sky130 --vdd 1.65 --arch lenet24_160 --mode both --seed 17312 \\
  --sigma-sim-mv 4.0 --t-settle-mult 3.4 --stage-a-steps 160 --warmup-steps 200 \\
  --boost-base-ckpts results/w17_sky130_s2_v165.npz --boost-gamma 4.0 --boost-mix 0.70 --boost-max-ratio 60.0 --res-beta 0.50 \\
  --energy-weight 0.18 --delay-weight 0.18 {COMMON_FLAGS} \\
  --out-tag w17_sky130_s3a_res50

echo "=== [W17 SKY130 S3B] Residual 1:1:1 Charge-Share lenet24_160_k3 @ 1.65V (res_beta=0.67) ==="
python3 -u exp_conv2_learning.py \\
  --tech sky130 --vdd 1.65 --arch lenet24_160_k3 --mode both --seed 17313 \\
  --sigma-sim-mv 4.0 --t-settle-mult 3.4 --stage-a-steps 160 --warmup-steps 200 \\
  --boost-base-ckpts results/w17_sky130_s2_v165.npz results/w17_sky130_s3a_res50.npz --boost-gamma 4.5 --boost-mix 0.70 --boost-max-ratio 60.0 --res-beta 0.67 \\
  --energy-weight 0.18 --delay-weight 0.18 {COMMON_FLAGS} \\
  --out-tag w17_sky130_s3b_res67
touch /workspace/transistor/ALL_DONE
echo "POD_COMPLETE_w17_sky130_s2s3"
""",
}

POD_NAMES = list(POD_JOBS.keys())


def gql(query: str, variables: dict | None = None) -> dict:
    api_key = os.environ["RUNPOD_API_KEY"]
    body = json.dumps({"query": query, "variables": variables or {}}).encode()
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
    cdir = f"/tmp/w17_chk_{port}"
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
    tar_path = f"/tmp/transistor_w17_{pdk_bank_key}.tar.gz"
    bank_rel = f"sim/bsim_luts/bsim_lut_v2_bank_{pdk_bank_key}.npz"
    # Pack code without sim/bsim_luts, then append ONLY this PDK's v2 15-corner bank!
    raw_tar = f"/tmp/transistor_w17_{pdk_bank_key}.tar"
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
    pdk_short = pdk_bank_key.split("_")[0]
    for fn in [
        f"results/runpod_wave17/w17_{pdk_short}_s2_v070.npz",
        f"results/runpod_wave17/w17_{pdk_short}_s2_v115.npz",
        f"results/runpod_wave17/w17_{pdk_short}_s3a_res50.npz",
    ]:
        if os.path.exists(os.path.join(WORKDIR, fn)):
            subprocess.run(["tar", "-C", WORKDIR, "-rf", raw_tar, fn], check=True)
    subprocess.run(["gzip", "-f", raw_tar], check=True)
    return tar_path


def launch_wave17(pod_names: list[str]) -> None:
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
                scp_chunked(ip, port, tars[POD_PDK[name]], "/workspace/code_w17.tar.gz")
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
                    "tar --no-same-owner --no-same-permissions -xzf /workspace/code_w17.tar.gz -C /workspace/transistor; "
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
            print("[WAVE17] ALL WAVE 17 PODS FINISHED AND TERMINATED!", flush=True)
            break
        print(f"\n================ [WAVE 17 MONITOR {time.strftime('%H:%M:%S')}] active={len(active)} ================", flush=True)
        for name in active:
            v = state[name]
            ip, port = v["ip"], v["port"]
            try:
                chk = ssh_cmd(
                    ip, port,
                    "DONE=0; [ -f /workspace/transistor/ALL_DONE ] && DONE=1; "
                    "ALIVE=0; pgrep -f '[r]un_job.sh|[e]xp_conv2_learning' >/dev/null && ALIVE=1; "
                    "NC=$(ls /workspace/transistor/results/w17_*.npz 2>/dev/null | wc -l); "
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
                        "cd /workspace/transistor/results && tar -czf /workspace/pod_results.tar.gz w17_* && cp /workspace/transistor/run.log /workspace/pod_run.log",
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
                        ssh_cmd(ip, port, "cd /workspace/transistor/results && tar -czf /workspace/pod_results.tar.gz w17_* 2>/dev/null || true", timeout=60)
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
            print("[WAVE17] ALL WAVE 17 PODS FINISHED AND TERMINATED!", flush=True)
            break
        time.sleep(poll_sec)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["launch", "monitor"])
    ap.add_argument("--pods", nargs="+", default=POD_NAMES)
    ap.add_argument("--poll-sec", type=int, default=180)
    args = ap.parse_args()
    if args.action == "launch":
        launch_wave17(args.pods)
    else:
        monitor_and_collect(args.poll_sec)


if __name__ == "__main__":
    main()
