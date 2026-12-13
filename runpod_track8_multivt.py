#!/usr/bin/env python3
"""Track-8 Cost-Capped RunPod GPU Orchestrator: Manufacturable Discrete Multi-VT Synthesis
for SKY130A 130nm (`sky130_mlp64`) and ASAP7 7nm (`asap7_mlp64`).

Strict Hygiene:
  - Pod names strictly prefixed with `t8-` (`t8-sky130-mvt`, `t8-asap7-mvt`)
  - Hard price cap `<= $0.40/hr` (prefers RTX 4090 / RTX 3090 / RTX 4000 Ada / A5000 / A4000)
  - `containerDiskInGb: 50`, `volumeMountPath: "/workspace"`
  - ONLY terminates pods spawned by THIS script (`t8-*`) and verifies zero `t8-*` pods remain via GraphQL!
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import time
import urllib.request

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "results" / "track8_multivt"
STATE_PATH = REPO_ROOT / "results" / "track8_runpod_state.json"
IMAGE = "runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04"
MAX_COST_HR = 0.40

# Candidate GPUs to check dynamically against <= $0.40/hr cap
GPU_CANDIDATES = [
    ("NVIDIA GeForce RTX 4090", "COMMUNITY"),
    ("NVIDIA GeForce RTX 4090", "SECURE"),
    ("NVIDIA RTX 4000 Ada Generation", "COMMUNITY"),
    ("NVIDIA RTX 4000 Ada Generation", "SECURE"),
    ("NVIDIA GeForce RTX 3090", "COMMUNITY"),
    ("NVIDIA GeForce RTX 3090 Ti", "COMMUNITY"),
    ("NVIDIA RTX A5000", "COMMUNITY"),
    ("NVIDIA RTX A5000", "SECURE"),
    ("NVIDIA RTX A4000", "COMMUNITY"),
    ("NVIDIA RTX A4000", "SECURE"),
    ("NVIDIA L4", "COMMUNITY"),
    ("NVIDIA L4", "SECURE"),
]


def load_api_key() -> str:
    if os.environ.get("RUNPOD_API_KEY"):
        return os.environ["RUNPOD_API_KEY"]
    for cand in (REPO_ROOT / ".env", Path("/home/matt/transistor/.env"), Path.home() / ".env"):
        if cand.exists():
            for line in cand.read_text().splitlines():
                if line.strip().startswith("RUNPOD_API_KEY="):
                    return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError("RUNPOD_API_KEY not found in env or .env")


def gql(query: str, variables: dict | None = None) -> dict:
    api_key = load_api_key()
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
            if attempt < 3:
                time.sleep(3 * (attempt + 1))
                continue
            raise
    raise RuntimeError(f"GraphQL failed: {last_err}")


def list_my_t8_pods() -> list[dict]:
    q = "query { myself { pods { id name desiredStatus costPerHr runtime { uptimeInSeconds } } } }"
    pods = gql(q)["myself"]["pods"] or []
    return [p for p in pods if str(p.get("name", "")).startswith("t8-")]


def deploy_pod_capped(name: str, pubkey: str) -> dict:
    assert name.startswith("t8-"), f"Pod name must start with 't8-': {name}"
    # Query real-time GPU pricing first so we strictly enforce <= $0.40/hr!
    q_gpu = "query { gpuTypes { id displayName communityPrice securePrice } }"
    prices = {g["id"]: g for g in (gql(q_gpu)["gpuTypes"] or [])}

    m = """
    mutation($input: PodFindAndDeployOnDemandInput!) {
      podFindAndDeployOnDemand(input: $input) { id name costPerHr machine { gpuDisplayName } }
    }
    """
    last_err = None
    for gpu_id, cloud_type in GPU_CANDIDATES:
        info = prices.get(gpu_id, {})
        price = float(info.get("communityPrice" if cloud_type == "COMMUNITY" else "securePrice") or 99.0)
        if price > MAX_COST_HR:
            continue
        try:
            inp = {
                "cloudType": cloud_type, "gpuCount": 1,
                "volumeInGb": 20, "containerDiskInGb": 50,
                "minVcpuCount": 4, "minMemoryInGb": 16,
                "gpuTypeId": gpu_id,
                "name": name, "imageName": IMAGE, "dockerArgs": "",
                "ports": "22/tcp", "volumeMountPath": "/workspace",
                "env": [{"key": "PUBLIC_KEY", "value": pubkey}],
            }
            pod = gql(m, {"input": inp})["podFindAndDeployOnDemand"]
            actual_cost = float(pod.get("costPerHr") or price)
            if actual_cost > MAX_COST_HR + 0.01:
                gql("mutation($id: String!) { podTerminate(input: { podId: $id }) }", {"id": pod["id"]})
                print(f"  [REJECT-PRICE] {name} on {gpu_id} cost ${actual_cost:.2f}/hr > ${MAX_COST_HR:.2f}/hr — terminated immediately", flush=True)
                continue
            print(f"  [DEPLOYED] {name} -> {pod['id']} | {pod.get('machine', {}).get('gpuDisplayName', gpu_id)} ({cloud_type}) @ ${actual_cost:.2f}/hr", flush=True)
            return pod
        except Exception as e:
            last_err = e
            print(f"  [SKIP] {name} on {gpu_id} ({cloud_type}, ${price:.2f}/hr): {str(e)[:100]}", flush=True)
    raise RuntimeError(f"Could not deploy {name} <= ${MAX_COST_HR:.2f}/hr: {last_err}")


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


def scp_to(ip: str, port: int, local_path: str, remote_path: str) -> None:
    for attempt in range(4):
        try:
            subprocess.run(
                [
                    "scp", "-O", "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
                    "-o", "ServerAliveInterval=15", "-i", os.path.expanduser("~/.ssh/id_ed25519"),
                    "-P", str(port), local_path, f"root@{ip}:{remote_path}",
                ],
                check=True, timeout=300,
            )
            return
        except Exception:
            if attempt == 3:
                raise
            time.sleep(3)


def scp_from(ip: str, port: int, remote_path: str, local_path: str) -> None:
    for attempt in range(4):
        try:
            subprocess.run(
                [
                    "scp", "-O", "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
                    "-o", "ServerAliveInterval=15", "-i", os.path.expanduser("~/.ssh/id_ed25519"),
                    "-P", str(port), f"root@{ip}:{remote_path}", local_path,
                ],
                check=True, timeout=300,
            )
            return
        except Exception:
            if attempt == 3:
                raise
            time.sleep(3)


def make_sky130_job() -> str:
    b = (
        "python3 -u train_bsim_mlp_gpu.py --tech sky130 --vdd 1.65 "
        "--dims 784 64 10 --keep 0.12 0.90 --epochs 45 --affine-aug "
        "--test-corners 20 --out-dir results/track8_multivt"
    )
    return f"""#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd /workspace/t8

# 1) Single-VT Controls (LVT baseline, 100% RVT, 100% HVT-P/RVT-N)
{b} --vt-mode layer --inv-vt lvt --syn-vt-n lvt --syn-vt-p lvt --energy-weight 0.05 --delay-weight 0.05 --seed 8101 --out-tag t8_sky_s_lvt_ed05
{b} --vt-mode layer --inv-vt rvt --syn-vt-n rvt --syn-vt-p rvt --energy-weight 0.05 --delay-weight 0.05 --seed 8102 --out-tag t8_sky_s_rvt_ed05
{b} --vt-mode layer --inv-vt hvt --syn-vt-n rvt --syn-vt-p hvt --energy-weight 0.05 --delay-weight 0.05 --seed 8103 --out-tag t8_sky_s_hvt_ed05

# 2) Level-1 Manufacturable Multi-VT (Per-Layer / Per-Polarity, 0-DRC instant drop-in)
{b} --vt-mode layer --inv-vt lvt --syn-vt-n rvt --syn-vt-p rvt --energy-weight 0.05 --delay-weight 0.05 --seed 8104 --out-tag t8_sky_L1_invLVT_synRVT_ed05
{b} --vt-mode layer --inv-vt lvt --syn-vt-n rvt --syn-vt-p hvt --energy-weight 0.05 --delay-weight 0.05 --seed 8105 --out-tag t8_sky_L1_invLVT_synHVT_ed05
{b} --vt-mode layer --inv-vt lvt --syn-vt-n rvt --syn-vt-p hvt --energy-weight 0.12 --delay-weight 0.12 --seed 8106 --out-tag t8_sky_L1_invLVT_synHVT_ed12
# Hybrid Lmin=0.15um inverter (nfet_lvt@0.15u + pfet_rvt@0.15u!) + low-current RVT/HVT synapses!
{b} --vt-mode layer --inv-vt lvt:rvt --syn-vt-n rvt --syn-vt-p rvt --energy-weight 0.05 --delay-weight 0.05 --seed 8107 --out-tag t8_sky_L1_invMIX_synRVT_ed05
{b} --vt-mode layer --inv-vt lvt:rvt --syn-vt-n rvt --syn-vt-p hvt --energy-weight 0.05 --delay-weight 0.05 --seed 8108 --out-tag t8_sky_L1_invMIX_synHVT_ed05
{b} --vt-mode layer --inv-vt lvt:rvt --syn-vt-n rvt --syn-vt-p hvt --energy-weight 0.12 --delay-weight 0.12 --seed 8109 --out-tag t8_sky_L1_invMIX_synHVT_ed12
# Per-layer mixed VT: L0 HVT-P/RVT-N (low static power on 64 wide hidden rows) + L1 LVT (fast 10-class readout)
{b} --vt-mode layer --inv-vt lvt:rvt --syn-vt-n rvt,lvt --syn-vt-p hvt,rvt --energy-weight 0.08 --delay-weight 0.08 --seed 8110 --out-tag t8_sky_L1_L0hvt_L1lvt_ed08

# 3) Level-2 Manufacturable Multi-VT (Per-Neuron-Row Learnable Discrete VT via Gumbel-Softmax STE, 0-DRC!)
{b} --vt-mode neuron    --inv-vt lvt     --energy-weight 0.05 --delay-weight 0.05 --seed 8111 --out-tag t8_sky_L2_nr_invLVT_ed05
{b} --vt-mode neuron    --inv-vt lvt:rvt --energy-weight 0.05 --delay-weight 0.05 --seed 8112 --out-tag t8_sky_L2_nr_invMIX_ed05
{b} --vt-mode neuron_np --inv-vt lvt:rvt --energy-weight 0.05 --delay-weight 0.05 --seed 8113 --out-tag t8_sky_L2_np_invMIX_ed05
{b} --vt-mode neuron_np --inv-vt lvt:rvt --energy-weight 0.12 --delay-weight 0.12 --seed 8114 --out-tag t8_sky_L2_np_invMIX_ed12
{b} --vt-mode neuron_np --inv-vt lvt     --energy-weight 0.12 --delay-weight 0.12 --seed 8115 --out-tag t8_sky_L2_np_invLVT_ed12

touch /workspace/t8/ALL_DONE
echo "POD_COMPLETE_t8_sky130_mvt"
"""


def make_asap7_job() -> str:
    b = (
        "python3 -u train_bsim_mlp_gpu.py --tech asap7 --vdd 0.70 "
        "--dims 784 64 10 --keep 0.12 0.90 --epochs 45 --affine-aug "
        "--test-corners 20 --out-dir results/track8_multivt"
    )
    return f"""#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd /workspace/t8

# 1) Single-VT Controls across all 4 ASAP7 FinFET flavors
{b} --vt-mode layer --inv-vt rvt  --syn-vt-n rvt  --syn-vt-p rvt  --energy-weight 0.05 --delay-weight 0.05 --seed 8201 --out-tag t8_a7_s_rvt_ed05
{b} --vt-mode layer --inv-vt lvt  --syn-vt-n lvt  --syn-vt-p lvt  --energy-weight 0.05 --delay-weight 0.05 --seed 8202 --out-tag t8_a7_s_lvt_ed05
{b} --vt-mode layer --inv-vt slvt --syn-vt-n slvt --syn-vt-p slvt --energy-weight 0.05 --delay-weight 0.05 --seed 8203 --out-tag t8_a7_s_slvt_ed05
{b} --vt-mode layer --inv-vt sram --syn-vt-n sram --syn-vt-p sram --energy-weight 0.05 --delay-weight 0.05 --seed 8204 --out-tag t8_a7_s_sram_ed05

# 2) Level-1 Manufacturable Multi-VT (Per-Layer / Per-Polarity)
{b} --vt-mode layer --inv-vt slvt --syn-vt-n rvt  --syn-vt-p rvt  --energy-weight 0.05 --delay-weight 0.05 --seed 8205 --out-tag t8_a7_L1_invSLVT_synRVT_ed05
{b} --vt-mode layer --inv-vt lvt  --syn-vt-n rvt  --syn-vt-p rvt  --energy-weight 0.05 --delay-weight 0.05 --seed 8206 --out-tag t8_a7_L1_invLVT_synRVT_ed05
{b} --vt-mode layer --inv-vt slvt --syn-vt-n sram --syn-vt-p sram --energy-weight 0.05 --delay-weight 0.05 --seed 8207 --out-tag t8_a7_L1_invSLVT_synSRAM_ed05
{b} --vt-mode layer --inv-vt lvt  --syn-vt-n sram --syn-vt-p sram --energy-weight 0.05 --delay-weight 0.05 --seed 8208 --out-tag t8_a7_L1_invLVT_synSRAM_ed05
{b} --vt-mode layer --inv-vt lvt  --syn-vt-n sram --syn-vt-p sram --energy-weight 0.12 --delay-weight 0.12 --seed 8209 --out-tag t8_a7_L1_invLVT_synSRAM_ed12
{b} --vt-mode layer --inv-vt slvt --syn-vt-n sram,rvt --syn-vt-p sram,rvt --energy-weight 0.08 --delay-weight 0.08 --seed 8210 --out-tag t8_a7_L1_L0sram_L1rvt_ed08

# 3) Level-2 Manufacturable Multi-VT (Per-Neuron-Row Learnable Discrete VT via Gumbel-Softmax STE, 0-DRC!)
{b} --vt-mode neuron    --inv-vt slvt --energy-weight 0.05 --delay-weight 0.05 --seed 8211 --out-tag t8_a7_L2_nr_invSLVT_ed05
{b} --vt-mode neuron    --inv-vt lvt  --energy-weight 0.05 --delay-weight 0.05 --seed 8212 --out-tag t8_a7_L2_nr_invLVT_ed05
{b} --vt-mode neuron_np --inv-vt slvt --energy-weight 0.05 --delay-weight 0.05 --seed 8213 --out-tag t8_a7_L2_np_invSLVT_ed05
{b} --vt-mode neuron_np --inv-vt slvt --energy-weight 0.12 --delay-weight 0.12 --seed 8214 --out-tag t8_a7_L2_np_invSLVT_ed12
{b} --vt-mode neuron_np --inv-vt lvt  --energy-weight 0.12 --delay-weight 0.12 --seed 8215 --out-tag t8_a7_L2_np_invLVT_ed12

touch /workspace/t8/ALL_DONE
echo "POD_COMPLETE_t8_asap7_mvt"
"""


def make_proof_job() -> str:
    """Compact 10-run proof-of-concept (full 45-epoch batch_size=256 Wave-19 recipe, ~8 min total on 1 GPU <=$0.40/hr)."""
    bs = (
        "python3 -u train_bsim_mlp_gpu.py --tech sky130 --vdd 1.65 "
        "--dims 784 64 10 --keep 0.12 0.90 --epochs 45 --batch-size 256 --lr 0.015 --affine-aug "
        "--test-corners 20 --out-dir results/track8_multivt"
    )
    ba = (
        "python3 -u train_bsim_mlp_gpu.py --tech asap7 --vdd 0.70 "
        "--dims 784 64 10 --keep 0.12 0.90 --epochs 45 --batch-size 256 --lr 0.015 --affine-aug "
        "--test-corners 20 --out-dir results/track8_multivt"
    )
    return f"""#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd /workspace/t8

echo "=== [SKY130A 130nm] 45-ep Multi-VT Proof (Single-VT Control vs Level-1 vs Level-2) ==="
{bs} --vt-mode layer     --inv-vt lvt     --syn-vt-n lvt --syn-vt-p lvt --energy-weight 0.05 --delay-weight 0.05 --seed 8101 --out-tag t8p_sky_s_lvt_ed05
{bs} --vt-mode layer     --inv-vt lvt:rvt --syn-vt-n rvt --syn-vt-p rvt --energy-weight 0.05 --delay-weight 0.05 --seed 8102 --out-tag t8p_sky_L1_invMIX_synRVT_ed05
{bs} --vt-mode layer     --inv-vt lvt:rvt --syn-vt-n lvt --syn-vt-p rvt --energy-weight 0.05 --delay-weight 0.05 --seed 8103 --out-tag t8p_sky_L1_invMIX_nLVT_pRVT_ed05
{bs} --vt-mode neuron_np --inv-vt lvt:rvt                              --energy-weight 0.05 --delay-weight 0.05 --seed 8104 --out-tag t8p_sky_L2_np_invMIX_ed05
{bs} --vt-mode neuron_np --inv-vt lvt:rvt                              --energy-weight 0.12 --delay-weight 0.12 --seed 8105 --out-tag t8p_sky_L2_np_invMIX_ed12

echo "=== [ASAP7 7nm] 45-ep Multi-VT Proof (Single-VT Control vs Level-1 vs Level-2) ==="
{ba} --vt-mode layer     --inv-vt rvt  --syn-vt-n rvt  --syn-vt-p rvt  --energy-weight 0.05 --delay-weight 0.05 --seed 8201 --out-tag t8p_a7_s_rvt_ed05
{ba} --vt-mode layer     --inv-vt slvt --syn-vt-n rvt  --syn-vt-p rvt  --energy-weight 0.05 --delay-weight 0.05 --seed 8202 --out-tag t8p_a7_L1_invSLVT_synRVT_ed05
{ba} --vt-mode layer     --inv-vt slvt --syn-vt-n sram --syn-vt-p sram --energy-weight 0.05 --delay-weight 0.05 --seed 8203 --out-tag t8p_a7_L1_invSLVT_synSRAM_ed05
{ba} --vt-mode neuron_np --inv-vt slvt                                 --energy-weight 0.05 --delay-weight 0.05 --seed 8204 --out-tag t8p_a7_L2_np_invSLVT_ed05
{ba} --vt-mode neuron_np --inv-vt slvt                                 --energy-weight 0.12 --delay-weight 0.12 --seed 8205 --out-tag t8p_a7_L2_np_invSLVT_ed12

touch /workspace/t8/ALL_DONE
echo "POD_COMPLETE_t8_mvt_proof"
"""


POD_CFG = {
    "t8-mvt-proof": {
        "job": make_proof_job(),
        "luts": [
            ("sim/bsim_luts/bsim_lut_v2_bank_sky130_lvt.npz", "sim/bsim_luts/bsim_lut_v2_bank_sky130_lvt.npz"),
            ("sim/bsim_luts_multivt/bsim_lut_v2_bank_sky130_rvt.npz", "sim/bsim_luts_multivt/bsim_lut_v2_bank_sky130_rvt.npz"),
            ("sim/bsim_luts_multivt/bsim_lut_v2_bank_sky130_hvt.npz", "sim/bsim_luts_multivt/bsim_lut_v2_bank_sky130_hvt.npz"),
            ("sim/bsim_luts/bsim_lut_v2_bank_asap7_rvt.npz", "sim/bsim_luts/bsim_lut_v2_bank_asap7_rvt.npz"),
            ("sim/bsim_luts_multivt/bsim_lut_v2_bank_asap7_slvt.npz", "sim/bsim_luts_multivt/bsim_lut_v2_bank_asap7_slvt.npz"),
            ("sim/bsim_luts_multivt/bsim_lut_v2_bank_asap7_lvt.npz", "sim/bsim_luts_multivt/bsim_lut_v2_bank_asap7_lvt.npz"),
            ("sim/bsim_luts_multivt/bsim_lut_v2_bank_asap7_sram.npz", "sim/bsim_luts_multivt/bsim_lut_v2_bank_asap7_sram.npz"),
        ],
    },
    "t8-sky130-mvt": {
        "job": make_sky130_job(),
        "luts": [
            ("sim/bsim_luts/bsim_lut_v2_bank_sky130_lvt.npz", "sim/bsim_luts/bsim_lut_v2_bank_sky130_lvt.npz"),
            ("sim/bsim_luts_multivt/bsim_lut_v2_bank_sky130_rvt.npz", "sim/bsim_luts_multivt/bsim_lut_v2_bank_sky130_rvt.npz"),
            ("sim/bsim_luts_multivt/bsim_lut_v2_bank_sky130_hvt.npz", "sim/bsim_luts_multivt/bsim_lut_v2_bank_sky130_hvt.npz"),
        ],
    },
    "t8-asap7-mvt": {
        "job": make_asap7_job(),
        "luts": [
            ("sim/bsim_luts/bsim_lut_v2_bank_asap7_rvt.npz", "sim/bsim_luts/bsim_lut_v2_bank_asap7_rvt.npz"),
            ("sim/bsim_luts_multivt/bsim_lut_v2_bank_asap7_slvt.npz", "sim/bsim_luts_multivt/bsim_lut_v2_bank_asap7_slvt.npz"),
            ("sim/bsim_luts_multivt/bsim_lut_v2_bank_asap7_lvt.npz", "sim/bsim_luts_multivt/bsim_lut_v2_bank_asap7_lvt.npz"),
            ("sim/bsim_luts_multivt/bsim_lut_v2_bank_asap7_sram.npz", "sim/bsim_luts_multivt/bsim_lut_v2_bank_asap7_sram.npz"),
        ],
    },
}


def build_payload(pod_name: str) -> str:
    tar_gz = f"/tmp/payload_{pod_name}.tar.gz"
    raw_tar = f"/tmp/payload_{pod_name}.tar"
    # Stage minimal clean tree in /tmp so symlinks (data/mnist.npz, sim/bsim_luts) dereference cleanly!
    stage = Path(f"/tmp/stage_{pod_name}")
    subprocess.run(["rm", "-rf", str(stage)], check=True)
    for sub in ("sim/bsim_luts", "sim/bsim_luts_multivt", "tasks", "data"):
        (stage / sub).mkdir(parents=True, exist_ok=True)
    for rel in ("train_bsim_mlp_gpu.py", "sim/__init__.py", "sim/ekv.py", "sim/multivt_bsim.py"):
        subprocess.run(["cp", "-L", str(REPO_ROOT / rel), str(stage / rel)], check=True)
    subprocess.run(["cp", "-rL", str(REPO_ROOT / "tasks") + "/.", str(stage / "tasks") + "/"], check=True)
    subprocess.run(["cp", "-L", str(REPO_ROOT / "data/mnist.npz"), str(stage / "data/mnist.npz")], check=True)
    for src_rel, dst_rel in POD_CFG[pod_name]["luts"]:
        subprocess.run(["cp", "-L", str(REPO_ROOT / src_rel), str(stage / dst_rel)], check=True)
    (stage / "run_job.sh").write_text(POD_CFG[pod_name]["job"])
    os.chmod(stage / "run_job.sh", 0o755)
    subprocess.run(["tar", "-C", str(stage), "-cf", raw_tar, "."], check=True)
    subprocess.run(["gzip", "-f", raw_tar], check=True)
    subprocess.run(["rm", "-rf", str(stage)], check=True)
    mb = os.path.getsize(tar_gz) / (1024 * 1024)
    print(f"  [PAYLOAD] {tar_gz} ({mb:.1f} MB)", flush=True)
    return tar_gz


def run_all(pod_names: list[str]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pubkey = (Path.home() / ".ssh/id_ed25519.pub").read_text().strip()
    tars = {n: build_payload(n) for n in pod_names}
    state: dict[str, dict] = {}
    if STATE_PATH.exists():
        state = json.loads(STATE_PATH.read_text())

    try:
        for name in pod_names:
            if name in state and state[name].get("status") in ("RUNNING", "PROVISIONING"):
                continue
            pod = deploy_pod_capped(name, pubkey)
            state[name] = {
                "id": pod["id"],
                "gpu": pod.get("machine", {}).get("gpuDisplayName", "unknown"),
                "cost_per_hr": float(pod.get("costPerHr") or 0.0),
                "status": "PROVISIONING",
            }
            STATE_PATH.write_text(json.dumps(state, indent=2))

        # Wait for SSH & bootstrap each pod
        for name in pod_names:
            st = state[name]
            if st["status"] == "RUNNING":
                continue
            print(f"  [WAIT-SSH] {name} ({st['id']})...", flush=True)
            ip, port = None, None
            for _ in range(90):
                res = get_pod_ssh(st["id"])
                if res:
                    ip, port = res
                    chk = ssh_cmd(ip, port, "echo READY", timeout=20)
                    if chk.returncode == 0 and "READY" in chk.stdout:
                        break
                time.sleep(5)
            assert ip and port, f"SSH timeout for {name}"
            st["ip"], st["port"] = ip, port
            print(f"  [UPLOAD] {name} -> {ip}:{port}...", flush=True)
            ssh_cmd(ip, port, "rm -rf /workspace/t8 && mkdir -p /workspace/t8", timeout=30)
            scp_to(ip, port, tars[name], "/workspace/t8/payload.tar.gz")
            boot = ssh_cmd(
                ip, port,
                "cd /workspace/t8 && tar -xzf payload.tar.gz && rm -f payload.tar.gz && "
                "nohup bash /workspace/t8/run_job.sh > /workspace/t8/run.log 2>&1 < /dev/null & echo PID=$!",
                timeout=120,
            )
            assert boot.returncode == 0 and "PID=" in boot.stdout, f"Boot failed {name}: {boot.stderr}"
            st["status"] = "RUNNING"
            STATE_PATH.write_text(json.dumps(state, indent=2))
            print(f"  [LAUNCHED] {name} ({st['gpu']} @ ${st['cost_per_hr']:.2f}/hr) -> {boot.stdout.strip()}", flush=True)

        # Monitor until ALL_DONE on all pods
        pending = set(pod_names)
        while pending:
            time.sleep(25)
            for name in list(pending):
                st = state[name]
                ip, port = st["ip"], st["port"]
                chk = ssh_cmd(
                    ip, port,
                    "test -f /workspace/t8/ALL_DONE && echo ALL_DONE || "
                    "(pgrep -f train_bsim_mlp_gpu.py >/dev/null && echo BUSY || echo DEAD); "
                    "grep -E 'VERIFIED EXACT-2D-LUT|TRACK-8 MULTI-VT|Traceback' /workspace/t8/run.log | tail -n 3",
                    timeout=30,
                )
                out_lines = chk.stdout.strip().splitlines()
                status_tok = out_lines[0] if out_lines else "SSH_ERR"
                tail_str = " | ".join(out_lines[1:])[:220]
                print(f"  [POLL {name}] {status_tok} :: {tail_str}", flush=True)
                if status_tok in ("ALL_DONE", "DEAD"):
                    # Fetch results tar
                    ssh_cmd(ip, port, "cd /workspace/t8 && tar -czf /workspace/t8_res.tar.gz results/track8_multivt run.log", timeout=120)
                    local_res = f"/tmp/res_{name}.tar.gz"
                    scp_from(ip, port, "/workspace/t8_res.tar.gz", local_res)
                    subprocess.run(["tar", "-xzf", local_res, "-C", str(REPO_ROOT)], check=True)
                    subprocess.run(["mv", str(REPO_ROOT / "run.log"), str(OUT_DIR / f"{name}_run.log")], check=True)
                    terminate_pod(st["id"])
                    st["status"] = "DONE" if status_tok == "ALL_DONE" else "FAILED"
                    STATE_PATH.write_text(json.dumps(state, indent=2))
                    pending.remove(name)
    finally:
        # Strict billing hygiene: always terminate any remaining t8-* pods we created!
        rem = list_my_t8_pods()
        for p in rem:
            try:
                terminate_pod(p["id"])
            except Exception as e:
                print(f"  [WARN] terminate {p['id']}: {e}", flush=True)
        rem_after = list_my_t8_pods()
        print(f"  [HYGIENE CHECK] ACTIVE_T8_PODS: {len(rem_after)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pods", nargs="+", default=["t8-sky130-mvt", "t8-asap7-mvt"])
    ap.add_argument("--cleanup-only", action="store_true")
    args = ap.parse_args()
    if args.cleanup_only:
        for p in list_my_t8_pods():
            terminate_pod(p["id"])
        print(f"ACTIVE_T8_PODS: {len(list_my_t8_pods())}")
        return
    run_all(args.pods)


if __name__ == "__main__":
    main()
