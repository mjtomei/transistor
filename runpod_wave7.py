#!/usr/bin/env python3
"""Wave 7 RunPod 4-GPU SOTA 98%+ Push & SKY130/FreePDK45 Corner-Hardening Orchestrator.

Upgrades over Wave 6:
  - Strictly SECURE cloud RTX 5090 / RTX 4090 (0 broken Community CUDA drivers!)
  - Tiny ~120 KB code-only upload + fast Google CDN MNIST download inside pod
  - Mandatory live CUDA `conv > 0.99` smoke test before launching training
  - Separate state file (results/runpod_wave7_state.json) so zero race with Wave 6 monitor!
  - Auto-downloads all checkpoints/logs/JSONs and auto-terminates every pod upon completion!
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
import urllib.request

WORKDIR = "/home/matt/transistor"
STATE_PATH = os.path.join(WORKDIR, "results", "runpod_wave7_state.json")
OUT_DIR = os.path.join(WORKDIR, "results", "runpod_wave7")
IMAGE = "runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04"

# Strictly SECURE cloud high-FP32 GPUs (empirically verified 100% healthy CUDA drivers!)
GPU_PRIORITY_5090_FIRST = [
    ("NVIDIA GeForce RTX 5090", "SECURE"),
    ("NVIDIA GeForce RTX 4090", "SECURE"),
    ("NVIDIA RTX 6000 Ada Generation", "SECURE"),
    ("NVIDIA L40S", "SECURE"),
]

GPU_PRIORITY_4090_FIRST = [
    ("NVIDIA GeForce RTX 4090", "SECURE"),
    ("NVIDIA GeForce RTX 5090", "SECURE"),
    ("NVIDIA RTX 6000 Ada Generation", "SECURE"),
    ("NVIDIA L40S", "SECURE"),
]

POD_PREF: dict[str, list[tuple[str, str]]] = {
    "w7_asap7_lenet32_224": GPU_PRIORITY_5090_FIRST,
    "w7_asap7_lenet32_224_v2": GPU_PRIORITY_4090_FIRST,
    "w7_asap7_lenet32_224_v3": GPU_PRIORITY_4090_FIRST,
    "w7_sky130_hardened": GPU_PRIORITY_5090_FIRST,
    "w7_freepdk45_hardened": GPU_PRIORITY_4090_FIRST,
    "w7_asap7_lenet24_160": GPU_PRIORITY_4090_FIRST,
    "w8_sky130_lenet32_224": GPU_PRIORITY_5090_FIRST,
    "w8_asap7_lenet32_224": GPU_PRIORITY_5090_FIRST,
    "w8_freepdk45_lenet32_224": GPU_PRIORITY_4090_FIRST,
}

POD_JOBS: dict[str, str] = {
    "w7_asap7_lenet32_224": r"""#!/usr/bin/env bash
set -euo pipefail
export PATH=/usr/local/cuda/bin:/usr/local/nvidia/bin:$PATH
cd /workspace/transistor
echo "=== [WAVE 7 POD 1: ASAP7 LeNet32_224 (5,600 feat, Stage A/B/C + Hybrid + 100-die MC)] ==="
python3 -u run_sota_mnist.py \
  --pdk asap7 --arch lenet32_224 \
  --kmeans-conv --pvt-ridge-init 60000 --pvt-ridge-keep 0.78 \
  --corner-anchor-pvt \
  --harden-pvt-steps 80 --harden-pairs 32 \
  --conv-coadapt-steps 100 --coadapt-pairs 32 --prefix-per-class-batch 3 \
  --reinit-readout-after-prefix \
  --per-class-es --freeze-prefix --shift-aug 1 --k-pvt 2 \
  --steps 1600 --pairs 1024 --per-class-batch 16 \
  --lr 0.055 --lr-end 0.003 --sigma 0.09 --sigma-end 0.012 \
  --logit-start 8.5 --logit-end 12.5 \
  --trunk-ew 0.002 --trunk-dw 0.003 \
  --test-corners 20 \
  --save-prefix /workspace/transistor/results/w7_asap7_lenet32_224 \
  --seed 0 --log-every 200

python3 -u run_hybrid_compact.py \
  --ckpt /workspace/transistor/results/w7_asap7_lenet32_224_trunk.npz \
  --pairs 512 --steps 260 --k-pvt 2 --corner-anchor-pvt --ridge-reinit 20000 \
  --shift-aug 1 --logit-scale 12.5 --test-corners 20 \
  --save-prefix /workspace/transistor/results/w7_asap7_lenet32_224

python3 -u run_signoff_mc.py \
  --ckpts \
    /workspace/transistor/results/w7_asap7_lenet32_224_trunk.npz \
    /workspace/transistor/results/w7_asap7_lenet32_224_hyb_lossless_acc.npz \
    /workspace/transistor/results/w7_asap7_lenet32_224_hyb_bal_2x.npz \
    /workspace/transistor/results/w7_asap7_lenet32_224_hyb_eff_4x.npz \
  --n-mc-full 100 --n-mc-tail 500 --logit-scale 12.5 \
  --out-json /workspace/transistor/results/signoff_w7_asap7_lenet32_224.json
touch /workspace/transistor/ALL_DONE
echo "POD_COMPLETE_w7_asap7_lenet32_224"
""",
    "w7_sky130_hardened": r"""#!/usr/bin/env bash
set -euo pipefail
export PATH=/usr/local/cuda/bin:/usr/local/nvidia/bin:$PATH
cd /workspace/transistor
echo "=== [WAVE 7 POD 2: SKY130 LeNet24_160 Corner-Hardened (Stage A 220st + Stage B 160st + Stage C 1400st + Hybrid + 100-die MC)] ==="
python3 -u run_sota_mnist.py \
  --pdk sky130 --arch lenet24_160 \
  --kmeans-conv --pvt-ridge-init 60000 --pvt-ridge-keep 0.78 \
  --corner-anchor-pvt \
  --harden-pvt-steps 150 --harden-pairs 32 \
  --conv-coadapt-steps 120 --coadapt-pairs 32 --prefix-per-class-batch 3 \
  --reinit-readout-after-prefix \
  --per-class-es --freeze-prefix --shift-aug 1 --k-pvt 2 \
  --steps 1400 --pairs 1024 --per-class-batch 16 \
  --lr 0.055 --lr-end 0.003 --sigma 0.09 --sigma-end 0.012 \
  --logit-start 8.5 --logit-end 12.0 \
  --trunk-ew 0.002 --trunk-dw 0.003 \
  --test-corners 20 \
  --save-prefix /workspace/transistor/results/w7_sky130_lenet24_160 \
  --seed 0 --log-every 200

python3 -u run_hybrid_compact.py \
  --ckpt /workspace/transistor/results/w7_sky130_lenet24_160_trunk.npz \
  --pairs 512 --steps 260 --k-pvt 2 --corner-anchor-pvt --ridge-reinit 20000 \
  --shift-aug 1 --logit-scale 12.0 --test-corners 20 \
  --save-prefix /workspace/transistor/results/w7_sky130_lenet24_160

python3 -u run_signoff_mc.py \
  --ckpts \
    /workspace/transistor/results/w7_sky130_lenet24_160_trunk.npz \
    /workspace/transistor/results/w7_sky130_lenet24_160_hyb_lossless_acc.npz \
    /workspace/transistor/results/w7_sky130_lenet24_160_hyb_bal_2x.npz \
    /workspace/transistor/results/w7_sky130_lenet24_160_hyb_eff_4x.npz \
  --n-mc-full 100 --n-mc-tail 500 --logit-scale 12.0 \
  --out-json /workspace/transistor/results/signoff_w7_sky130_lenet24_160.json
touch /workspace/transistor/ALL_DONE
echo "POD_COMPLETE_w7_sky130_hardened"
""",
    "w7_freepdk45_hardened": r"""#!/usr/bin/env bash
set -euo pipefail
export PATH=/usr/local/cuda/bin:/usr/local/nvidia/bin:$PATH
cd /workspace/transistor
echo "=== [WAVE 7 POD 3: FreePDK45 LeNet24_160 Corner-Hardened (Stage A 200st + Stage B 160st + Stage C 1400st + Hybrid + 100-die MC)] ==="
python3 -u run_sota_mnist.py \
  --pdk freepdk45 --arch lenet24_160 \
  --kmeans-conv --pvt-ridge-init 60000 --pvt-ridge-keep 0.78 \
  --corner-anchor-pvt \
  --harden-pvt-steps 140 --harden-pairs 32 \
  --conv-coadapt-steps 120 --coadapt-pairs 32 --prefix-per-class-batch 3 \
  --reinit-readout-after-prefix \
  --per-class-es --freeze-prefix --shift-aug 1 --k-pvt 2 \
  --steps 1400 --pairs 1024 --per-class-batch 16 \
  --lr 0.055 --lr-end 0.003 --sigma 0.09 --sigma-end 0.012 \
  --logit-start 8.5 --logit-end 12.0 \
  --trunk-ew 0.002 --trunk-dw 0.003 \
  --test-corners 20 \
  --save-prefix /workspace/transistor/results/w7_freepdk45_lenet24_160 \
  --seed 0 --log-every 200

python3 -u run_hybrid_compact.py \
  --ckpt /workspace/transistor/results/w7_freepdk45_lenet24_160_trunk.npz \
  --pairs 512 --steps 260 --k-pvt 2 --corner-anchor-pvt --ridge-reinit 20000 \
  --shift-aug 1 --logit-scale 12.0 --test-corners 20 \
  --save-prefix /workspace/transistor/results/w7_freepdk45_lenet24_160

python3 -u run_signoff_mc.py \
  --ckpts \
    /workspace/transistor/results/w7_freepdk45_lenet24_160_trunk.npz \
    /workspace/transistor/results/w7_freepdk45_lenet24_160_hyb_lossless_acc.npz \
    /workspace/transistor/results/w7_freepdk45_lenet24_160_hyb_bal_2x.npz \
    /workspace/transistor/results/w7_freepdk45_lenet24_160_hyb_eff_4x.npz \
  --n-mc-full 100 --n-mc-tail 500 --logit-scale 12.0 \
  --out-json /workspace/transistor/results/signoff_w7_freepdk45_lenet24_160.json
touch /workspace/transistor/ALL_DONE
echo "POD_COMPLETE_w7_freepdk45_hardened"
""",
    "w7_asap7_lenet24_160": r"""#!/usr/bin/env bash
set -euo pipefail
export PATH=/usr/local/cuda/bin:/usr/local/nvidia/bin:$PATH
cd /workspace/transistor
echo "=== [WAVE 7 POD 4: ASAP7 LeNet24_160 Sweet-Spot (4,000 feat, Stage A/B/C + Hybrid + 100-die MC)] ==="
python3 -u run_sota_mnist.py \
  --pdk asap7 --arch lenet24_160 \
  --kmeans-conv --pvt-ridge-init 60000 --pvt-ridge-keep 0.78 \
  --corner-anchor-pvt \
  --harden-pvt-steps 80 --harden-pairs 32 \
  --conv-coadapt-steps 120 --coadapt-pairs 32 --prefix-per-class-batch 3 \
  --reinit-readout-after-prefix \
  --per-class-es --freeze-prefix --shift-aug 1 --k-pvt 2 \
  --steps 1600 --pairs 1024 --per-class-batch 16 \
  --lr 0.055 --lr-end 0.003 --sigma 0.09 --sigma-end 0.012 \
  --logit-start 8.5 --logit-end 12.5 \
  --trunk-ew 0.002 --trunk-dw 0.003 \
  --test-corners 20 \
  --save-prefix /workspace/transistor/results/w7_asap7_lenet24_160 \
  --seed 0 --log-every 200

python3 -u run_hybrid_compact.py \
  --ckpt /workspace/transistor/results/w7_asap7_lenet24_160_trunk.npz \
  --pairs 512 --steps 260 --k-pvt 2 --corner-anchor-pvt --ridge-reinit 20000 \
  --shift-aug 1 --logit-scale 12.5 --test-corners 20 \
  --save-prefix /workspace/transistor/results/w7_asap7_lenet24_160

python3 -u run_signoff_mc.py \
  --ckpts \
    /workspace/transistor/results/w7_asap7_lenet24_160_trunk.npz \
    /workspace/transistor/results/w7_asap7_lenet24_160_hyb_lossless_acc.npz \
    /workspace/transistor/results/w7_asap7_lenet24_160_hyb_bal_2x.npz \
    /workspace/transistor/results/w7_asap7_lenet24_160_hyb_eff_4x.npz \
  --n-mc-full 100 --n-mc-tail 500 --logit-scale 12.5 \
  --out-json /workspace/transistor/results/signoff_w7_asap7_lenet24_160.json
touch /workspace/transistor/ALL_DONE
echo "POD_COMPLETE_w7_asap7_lenet24_160"
""",
}
POD_JOBS["w7_asap7_lenet32_224_v2"] = POD_JOBS["w7_asap7_lenet32_224"].replace(
    "w7_asap7_lenet32_224", "w7_asap7_lenet32_224_v2"
)
POD_JOBS["w7_asap7_lenet32_224_v3"] = POD_JOBS["w7_asap7_lenet32_224"].replace(
    "w7_asap7_lenet32_224", "w7_asap7_lenet32_224_v3"
)

for _pdk, _hsteps, _l_end in [
    ("sky130", 160, "12.5"),
    ("asap7", 100, "13.0"),
    ("freepdk45", 150, "12.5"),
]:
    _name = f"w8_{_pdk}_lenet32_224"
    POD_JOBS[_name] = f"""#!/usr/bin/env bash
set -euo pipefail
export PATH=/usr/local/cuda/bin:/usr/local/nvidia/bin:$PATH
cd /workspace/transistor
echo "=== [WAVE 8 PEAK 98%+ PUSH: {_pdk.upper()} LeNet32_224 (5,600 feat, keep=0.96, 2400st pure full-PVT Stage C, Stage A/B hardened)] ==="
python3 -u run_sota_mnist.py \\
  --pdk {_pdk} --arch lenet32_224 \\
  --kmeans-conv --pvt-ridge-init 60000 --pvt-ridge-keep 0.96 \\
  --corner-anchor-pvt --no-anchor-stage-c \\
  --harden-pvt-steps {_hsteps} --harden-pairs 32 \\
  --conv-coadapt-steps 120 --coadapt-pairs 32 --prefix-per-class-batch 3 \\
  --reinit-readout-after-prefix \\
  --per-class-es --freeze-prefix --shift-aug 1 --k-pvt 2 \\
  --steps 2400 --pairs 1024 --per-class-batch 20 \\
  --lr 0.048 --lr-end 0.0015 --sigma 0.075 --sigma-end 0.006 \\
  --logit-start 8.5 --logit-end {_l_end} \\
  --trunk-ew 0.0005 --trunk-dw 0.0005 \\
  --test-corners 20 \\
  --save-prefix /workspace/transistor/results/{_name} \\
  --seed 7 --log-every 200

python3 -u run_signoff_mc.py \\
  --ckpts /workspace/transistor/results/{_name}_trunk.npz \\
  --n-mc-full 100 --n-mc-tail 500 --logit-scale {_l_end} \\
  --out-json /workspace/transistor/results/signoff_{_name}.json
touch /workspace/transistor/ALL_DONE
echo "POD_COMPLETE_{_name}"
"""


def gql(query: str, variables: dict | None = None) -> dict:
    key = os.environ["RUNPOD_API_KEY"]
    body = {"query": query}
    if variables is not None:
        body["variables"] = variables
    req = urllib.request.Request(
        "https://api.runpod.io/graphql",
        data=json.dumps(body).encode(),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {key}",
            "User-Agent": "Mozilla/5.0",
        },
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode())


def deploy_pod(name: str, pubkey: str) -> dict:
    mutation = """
    mutation($input: PodFindAndDeployOnDemandInput!) {
      podFindAndDeployOnDemand(input: $input) {
        id
        name
        costPerHr
        desiredStatus
        machine { gpuDisplayName }
      }
    }
    """
    for gpu_id, cloud_type in POD_PREF.get(name, GPU_PRIORITY_4090_FIRST):
        inp = {
            "cloudType": cloud_type,
            "gpuCount": 1,
            "volumeInGb": 0,
            "containerDiskInGb": 40,
            "minVcpuCount": 4,
            "minMemoryInGb": 16,
            "gpuTypeId": gpu_id,
            "name": name,
            "imageName": IMAGE,
            "ports": "22/tcp",
            "startSsh": True,
            "env": [{"key": "PUBLIC_KEY", "value": pubkey}],
        }
        try:
            res = gql(mutation, {"input": inp})
            if "errors" in res and res["errors"]:
                msg = res["errors"][0].get("message", "")
                print(f"  [{name}] {gpu_id} ({cloud_type}) unavailable: {msg[:80]}", flush=True)
                continue
            pod = res["data"]["podFindAndDeployOnDemand"]
            if pod and pod.get("id"):
                print(
                    f"  [{name}] DEPLOYED id={pod['id']} | GPU={pod.get('machine',{}).get('gpuDisplayName', gpu_id)} "
                    f"({cloud_type}) | ${pod.get('costPerHr', 0):.2f}/hr",
                    flush=True,
                )
                return pod
        except Exception as e:
            print(f"  [{name}] {gpu_id} ({cloud_type}) err: {e}", flush=True)
    raise RuntimeError(f"Could not allocate any Secure GPU for {name}")


def get_pod_ssh(pod_id: str) -> tuple[str, int] | None:
    q = """
    query($id: String!) {
      pod(input: { podId: $id }) {
        id
        desiredStatus
        runtime {
          uptimeInSeconds
          ports { ip isIpPublic privatePort publicPort type }
        }
      }
    }
    """
    res = gql(q, {"id": pod_id})
    pod = res.get("data", {}).get("pod")
    if not pod or not pod.get("runtime"):
        return None
    for port in pod["runtime"].get("ports") or []:
        if port.get("privatePort") == 22 and port.get("isIpPublic") and port.get("ip") and port.get("publicPort"):
            return str(port["ip"]), int(port["publicPort"])
    return None


def terminate_pod(pod_id: str) -> None:
    m = "mutation($input: PodTerminateInput!) { podTerminate(input: $input) }"
    try:
        gql(m, {"input": {"podId": pod_id}})
        print(f"  [TERMINATED] pod_id={pod_id}", flush=True)
    except Exception as e:
        print(f"  [WARN] terminate {pod_id} failed: {e}", flush=True)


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


def scp_to(ip: str, port: int, local_path: str, remote_path: str, timeout: int = 180) -> None:
    subprocess.run(
        [
            "scp", "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
            "-o", "ConnectTimeout=15", "-o", "BatchMode=yes",
            "-i", os.path.expanduser("~/.ssh/id_ed25519"),
            "-P", str(port), local_path, f"root@{ip}:{remote_path}",
        ],
        check=True, timeout=timeout,
    )


def scp_from(ip: str, port: int, remote_path: str, local_path: str, timeout: int = 300) -> None:
    subprocess.run(
        [
            "scp", "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
            "-o", "ConnectTimeout=15", "-o", "BatchMode=yes",
            "-i", os.path.expanduser("~/.ssh/id_ed25519"),
            "-P", str(port), f"root@{ip}:{remote_path}", local_path,
        ],
        check=True, timeout=timeout,
    )


def build_code_payload(tar_path: str) -> None:
    subprocess.run(
        [
            "tar", "-C", WORKDIR,
            "--exclude=sim/lib*.so", "--exclude=__pycache__", "--exclude=*.pyc",
            "-czf", tar_path,
            "sim", "evo", "tasks", "run_sota_mnist.py", "run_hybrid_compact.py", "run_signoff_mc.py",
        ],
        check=True,
    )


def launch_wave7(pod_names: list[str]) -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    pubkey = open(os.path.expanduser("~/.ssh/id_ed25519.pub")).read().strip()
    payload = "/tmp/transistor_wave7_code.tar.gz"
    build_code_payload(payload)
    print(f"[WAVE7] Built code-only payload {payload} ({os.path.getsize(payload)/1e3:.1f} KB)", flush=True)

    state: dict[str, dict] = {}
    if os.path.exists(STATE_PATH):
        try:
            state = json.load(open(STATE_PATH))
        except Exception:
            state = {}

    for name in pod_names:
        if name in state and state[name].get("status") in ("RUNNING", "PROVISIONING"):
            print(f"  [{name}] already in state (status={state[name]['status']}, id={state[name]['id']}), skipping deploy", flush=True)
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
    while pending and time.perf_counter() - t_wait < 420:
        for name in list(pending):
            info = state[name]
            addr = get_pod_ssh(info["id"])
            if not addr:
                continue
            ip, port = addr
            try:
                chk = ssh_cmd(ip, port, "nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv,noheader", timeout=20)
                if chk.returncode != 0:
                    continue
                gpu_line = chk.stdout.strip().splitlines()[0]
                print(f"\n[{name}] SSH READY @ {ip}:{port} -> {gpu_line}", flush=True)
                info["ip"], info["port"] = ip, port
                ssh_cmd(ip, port, "mkdir -p /workspace/transistor/results /workspace/transistor/data", timeout=20)
                scp_to(ip, port, payload, "/workspace/code_w7.tar.gz")
                job_local = f"/tmp/job_{name}.sh"
                with open(job_local, "w") as jf:
                    jf.write(POD_JOBS[name])
                scp_to(ip, port, job_local, "/workspace/transistor/run_job.sh")

                setup_cmd = (
                    "set -e; export PATH=/usr/local/cuda/bin:/usr/local/nvidia/bin:$PATH; "
                    "cd /workspace/transistor; "
                    "tar -xzf /workspace/code_w7.tar.gz -C /workspace/transistor; "
                    "if [ ! -f data/mnist.npz ]; then "
                    "  curl -fsSL https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz -o data/mnist.npz; "
                    "fi; "
                    "CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d '.'); "
                    "echo \"Compiling libekv.so + libcuda_conv.so for sm_${CC}...\"; "
                    "gcc -O3 -fopenmp -shared -fPIC sim/c_ekv.c -o sim/libekv.so -lm; "
                    "nvcc -O3 --use_fast_math -std=c++17 -arch=sm_${CC} --compiler-options -fPIC -shared sim/cuda_conv.cu -o sim/libcuda_conv.so; "
                    "python3 -u -c 'import numpy as np; from sim.cuda_conv_sim import CudaConvNet, CudaConvRunner; "
                    "from sim.ekv import get_pdk, sample_pvt; from run_sota_mnist import ARCH_ZOO; from tasks.mnist import load_mnist; "
                    "ds=load_mnist(28); t=get_pdk(\"asap7\"); n=CudaConvNet.create(\"lenet32_224\",(1,28,28),ARCH_ZOO[\"lenet32_224\"],np.random.default_rng(0),t); "
                    "r=CudaConvRunner(n); o=r.eval_batch(ds.x_test[:16],ds.y_test[:16],sample_pvt(np.random.default_rng(1),1,1,t),pvt_seed=7); "
                    "assert o[\"conv\"][0] > 0.99 and np.isfinite(o[\"ce\"][0]); print(\"WAVE7_CUDA_LIVE_SMOKE_OK conv=%.4f\" % o[\"conv\"][0])'; "
                    "chmod +x /workspace/transistor/run_job.sh; "
                    "nohup bash /workspace/transistor/run_job.sh > /workspace/transistor/run.log 2>&1 < /dev/null & "
                    "echo \"LAUNCHED_PID=$!\""
                )
                r = ssh_cmd(ip, port, setup_cmd, timeout=240)
                print(r.stdout.strip(), flush=True)
                if r.returncode != 0 or "WAVE7_CUDA_LIVE_SMOKE_OK" not in r.stdout:
                    print(f"[{name}] SETUP/SMOKE FAILED! Terminating bad pod immediately! stderr={r.stderr}", flush=True)
                    terminate_pod(info["id"])
                    info["status"] = "SMOKE_FAILED_TERMINATED"
                else:
                    info["status"] = "RUNNING"
                pending.remove(name)
                json.dump(state, open(STATE_PATH, "w"), indent=2)
            except Exception as e:
                print(f"  [{name}] waiting for ssh ({ip}:{port}): {str(e)[:80]}", flush=True)
        if pending:
            time.sleep(8)


def monitor_and_collect(poll_sec: int = 120) -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    while True:
        state = json.load(open(STATE_PATH))
        active = [n for n, v in state.items() if v.get("status") == "RUNNING"]
        if not active:
            print("[WAVE7] ALL WAVE 7 PODS FINISHED AND TERMINATED!", flush=True)
            break
        print(f"\n================ [WAVE 7 MONITOR {time.strftime('%H:%M:%S')}] active={len(active)} ================", flush=True)
        for name in active:
            v = state[name]
            ip, port = v["ip"], v["port"]
            try:
                chk = ssh_cmd(
                    ip, port,
                    "DONE=0; [ -f /workspace/transistor/ALL_DONE ] && DONE=1; "
                    "ALIVE=0; pgrep -f '[r]un_job.sh|[r]un_sota_mnist|[r]un_hybrid_compact|[r]un_signoff_mc' >/dev/null && ALIVE=1; "
                    "NC=$(ls /workspace/transistor/results 2>/dev/null | wc -l); "
                    "echo \"STATE alive=$ALIVE done=$DONE ckpts=$NC\"; "
                    "tail -n 6 /workspace/transistor/run.log 2>/dev/null || true",
                    timeout=30,
                )
                out = chk.stdout.strip()
                print(f"--- {name} ({v['gpu']}, ${v['cost_per_hr']:.2f}/hr) ---\n{out}", flush=True)
                if "done=1" in out:
                    print(f"[{name}] DONE! Downloading all results & terminating pod {v['id']}...", flush=True)
                    ssh_cmd(ip, port, "tar -czf /workspace/pod_results.tar.gz -C /workspace/transistor/results . && cp /workspace/transistor/run.log /workspace/pod_run.log", timeout=150)
                    scp_from(ip, port, "/workspace/pod_results.tar.gz", os.path.join(OUT_DIR, f"{name}_results.tar.gz"))
                    scp_from(ip, port, "/workspace/pod_run.log", os.path.join(OUT_DIR, f"{name}_run.log"))
                    subprocess.run(["tar", "-xzf", os.path.join(OUT_DIR, f"{name}_results.tar.gz"), "-C", OUT_DIR], check=True)
                    terminate_pod(v["id"])
                    v["status"] = "DONE_TERMINATED"
                    json.dump(state, open(STATE_PATH, "w"), indent=2)
                elif "STATE alive=0 done=0" in out:
                    print(f"[{name}] EXITED EARLY — downloading partial results + log & terminating {v['id']}...", flush=True)
                    ssh_cmd(ip, port, "tar -czf /workspace/pod_results.tar.gz -C /workspace/transistor/results . || true", timeout=90)
                    try:
                        scp_from(ip, port, "/workspace/pod_results.tar.gz", os.path.join(OUT_DIR, f"{name}_partial.tar.gz"))
                        scp_from(ip, port, "/workspace/transistor/run.log", os.path.join(OUT_DIR, f"{name}_run.log"))
                        subprocess.run(["tar", "-xzf", os.path.join(OUT_DIR, f"{name}_partial.tar.gz"), "-C", OUT_DIR], check=False)
                    except Exception:
                        pass
                    terminate_pod(v["id"])
                    v["status"] = "ERROR_TERMINATED"
                    json.dump(state, open(STATE_PATH, "w"), indent=2)
            except Exception as e:
                print(f"--- {name} poll error (retrying next cycle): {e}", flush=True)
        time.sleep(poll_sec)


def terminate_all() -> None:
    if not os.path.exists(STATE_PATH):
        return
    state = json.load(open(STATE_PATH))
    for name, v in state.items():
        if v.get("id") and "TERMINATED" not in v.get("status", ""):
            terminate_pod(v["id"])
            v["status"] = "FORCE_TERMINATED"
    json.dump(state, open(STATE_PATH, "w"), indent=2)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["launch", "monitor", "launch_and_monitor", "terminate_all"])
    p.add_argument("--pods", nargs="+", default=list(POD_JOBS.keys()))
    p.add_argument("--poll-sec", type=int, default=120)
    args = p.parse_args()
    if args.action == "launch":
        launch_wave7(args.pods)
    elif args.action == "monitor":
        monitor_and_collect(args.poll_sec)
    elif args.action == "launch_and_monitor":
        launch_wave7(args.pods)
        monitor_and_collect(args.poll_sec)
    elif args.action == "terminate_all":
        terminate_all()


if __name__ == "__main__":
    main()
