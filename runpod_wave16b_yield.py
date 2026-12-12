#!/usr/bin/env python3
"""Wave 16B Yield-Tuned + Physical Charge-Sharing Suite (3x GPU on RunPod, ~$2.67/hr total):
  Upgrades over Wave 16A:
    1. Exact Minimax/CVaR worst-corner loss (--cvar-weight 0.35) globally & per-class
    2. k_pvt=4 in Stage C with automotive -40C/+125C +/-3-sigma foundry corner anchors
    3. Readout Pelgrom area floor (--ro-min-w-mult 2.0) + Stage-C readout energy exemption (--ro-exempt-energy)
    4. Physical 1:1 equal-cap switched-cap charge-sharing residual co-training (--res-beta 0.50 on Stage-3A)
    5. SKY130A multi-finger calibrated sigma_sim (10.0 mV vs 8.39 mV measured!)
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
import urllib.request

WORKDIR = "/home/matt/transistor"
STATE_PATH = os.path.join(WORKDIR, "results", "runpod_wave16b_state.json")
OUT_DIR = os.path.join(WORKDIR, "results", "runpod_wave16b")
IMAGE = "runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04"

GPU_PRIORITY = [
    ("NVIDIA GeForce RTX 5090", "SECURE"),
    ("NVIDIA GeForce RTX 5090", "COMMUNITY"),
    ("NVIDIA GeForce RTX 4090", "SECURE"),
    ("NVIDIA GeForce RTX 4090", "COMMUNITY"),
    ("NVIDIA RTX 6000 Ada Generation", "SECURE"),
    ("NVIDIA L40S", "SECURE"),
]

POD_JOBS: dict[str, str] = {
    "w16b_asap7_yield": r"""#!/usr/bin/env bash
set -euo pipefail
export PATH=/usr/local/cuda/bin:/usr/local/nvidia/bin:$PATH
cd /workspace/transistor
echo "=== [W16B ASAP7 S1] lenet16_96 @ 0.55V | CVaR=0.35, k_pvt=4 (-40/+125C), ro_w=2x, ro_exempt ==="
python3 -u exp_conv2_learning.py \
  --tech asap7 --vdd 0.55 --arch lenet16_96 --mode both --seed 16701 \
  --bsim-lut auto --sigma-sim-mv 10.0 --t-settle-mult 2.6 --enforce-drc \
  --cvar-weight 0.35 --ro-min-w-mult 2.0 --ro-exempt-energy --corner-anchor-stage-c \
  --use-fisher-lda --affine-aug --skip-baseline-probe \
  --joint-hidden-es --stage-a-steps 200 --warmup-steps 200 \
  --idea2-sweeps 2 --idea2-block-ch 16 --idea2-steps-per-blk 14 --idea2-pairs 128 --idea2-per-class 8 \
  --stage-c-steps 1000 --stage-c-pairs 512 --stage-c-per-class 14 --stage-c-kpvt 4 \
  --energy-weight 0.30 --delay-weight 0.30 --test-corners 20 \
  --out-tag w16b_asap7_s1_v055

echo "=== [W16B ASAP7 S2] lenet16_96 @ 0.70V | CVaR=0.35, k_pvt=4, ro_w=2x, ro_exempt ==="
python3 -u exp_conv2_learning.py \
  --tech asap7 --vdd 0.70 --arch lenet16_96 --mode both --seed 16702 \
  --bsim-lut auto --sigma-sim-mv 10.0 --t-settle-mult 3.3 --enforce-drc \
  --cvar-weight 0.35 --ro-min-w-mult 2.0 --ro-exempt-energy --corner-anchor-stage-c \
  --use-fisher-lda --affine-aug --skip-baseline-probe \
  --joint-hidden-es --stage-a-steps 180 --warmup-steps 200 \
  --idea2-sweeps 2 --idea2-block-ch 16 --idea2-steps-per-blk 14 --idea2-pairs 128 --idea2-per-class 8 \
  --stage-c-steps 1000 --stage-c-pairs 512 --stage-c-per-class 14 --stage-c-kpvt 4 \
  --energy-weight 0.20 --delay-weight 0.20 --test-corners 20 \
  --out-tag w16b_asap7_s2_v070

echo "=== [W16B ASAP7 S3A] Residual 1:1 Charge-Share lenet24_160 k5 @ 0.70V (res_beta=0.50) ==="
python3 -u exp_conv2_learning.py \
  --tech asap7 --vdd 0.70 --arch lenet24_160 --mode both --seed 16703 \
  --bsim-lut auto --sigma-sim-mv 10.0 --t-settle-mult 3.3 --enforce-drc \
  --cvar-weight 0.35 --ro-min-w-mult 2.0 --ro-exempt-energy --corner-anchor-stage-c \
  --use-fisher-lda --affine-aug --skip-baseline-probe \
  --boost-base-ckpts results/w16b_asap7_s2_v070.npz --boost-gamma 4.0 --boost-mix 0.70 --boost-max-ratio 60.0 --res-beta 0.50 \
  --joint-hidden-es --stage-a-steps 160 --warmup-steps 200 \
  --idea2-sweeps 2 --idea2-block-ch 16 --idea2-steps-per-blk 14 --idea2-pairs 128 --idea2-per-class 8 \
  --stage-c-steps 1000 --stage-c-pairs 512 --stage-c-per-class 14 --stage-c-kpvt 4 \
  --energy-weight 0.15 --delay-weight 0.15 --test-corners 20 \
  --out-tag w16b_asap7_s3a_res50
touch /workspace/transistor/ALL_DONE
echo "POD_COMPLETE_w16b_asap7_yield"
""",

    "w16b_ptm65_yield": r"""#!/usr/bin/env bash
set -euo pipefail
export PATH=/usr/local/cuda/bin:/usr/local/nvidia/bin:$PATH
cd /workspace/transistor
echo "=== [W16B PTM65 S1] lenet16_64 @ 1.15V | CVaR=0.35, k_pvt=4 (-40/+125C), ro_w=2x, ro_exempt ==="
python3 -u exp_conv2_learning.py \
  --tech ptm65 --vdd 1.15 --arch lenet16_64 --mode both --seed 16801 \
  --bsim-lut auto --sigma-sim-mv 8.0 --t-settle-mult 2.8 --enforce-drc \
  --cvar-weight 0.35 --ro-min-w-mult 2.0 --ro-exempt-energy --corner-anchor-stage-c \
  --use-fisher-lda --affine-aug --skip-baseline-probe \
  --joint-hidden-es --stage-a-steps 200 --warmup-steps 200 \
  --idea2-sweeps 2 --idea2-block-ch 16 --idea2-steps-per-blk 14 --idea2-pairs 128 --idea2-per-class 8 \
  --stage-c-steps 1000 --stage-c-pairs 512 --stage-c-per-class 14 --stage-c-kpvt 4 \
  --energy-weight 0.30 --delay-weight 0.30 --test-corners 20 \
  --out-tag w16b_ptm65_s1_v115

echo "=== [W16B PTM65 S2] lenet16_96 @ 1.15V | CVaR=0.35, k_pvt=4, ro_w=2x, ro_exempt ==="
python3 -u exp_conv2_learning.py \
  --tech ptm65 --vdd 1.15 --arch lenet16_96 --mode both --seed 16802 \
  --bsim-lut auto --sigma-sim-mv 8.0 --t-settle-mult 2.8 --enforce-drc \
  --cvar-weight 0.35 --ro-min-w-mult 2.0 --ro-exempt-energy --corner-anchor-stage-c \
  --use-fisher-lda --affine-aug --skip-baseline-probe \
  --joint-hidden-es --stage-a-steps 180 --warmup-steps 200 \
  --idea2-sweeps 2 --idea2-block-ch 16 --idea2-steps-per-blk 14 --idea2-pairs 128 --idea2-per-class 8 \
  --stage-c-steps 1000 --stage-c-pairs 512 --stage-c-per-class 14 --stage-c-kpvt 4 \
  --energy-weight 0.22 --delay-weight 0.22 --test-corners 20 \
  --out-tag w16b_ptm65_s2_v115

echo "=== [W16B PTM65 S3A] Residual 1:1 Charge-Share lenet24_160 k5 @ 1.15V (res_beta=0.50) ==="
python3 -u exp_conv2_learning.py \
  --tech ptm65 --vdd 1.15 --arch lenet24_160 --mode both --seed 16803 \
  --bsim-lut auto --sigma-sim-mv 8.0 --t-settle-mult 2.8 --enforce-drc \
  --cvar-weight 0.35 --ro-min-w-mult 2.0 --ro-exempt-energy --corner-anchor-stage-c \
  --use-fisher-lda --affine-aug --skip-baseline-probe \
  --boost-base-ckpts results/w16b_ptm65_s2_v115.npz --boost-gamma 4.0 --boost-mix 0.70 --boost-max-ratio 60.0 --res-beta 0.50 \
  --joint-hidden-es --stage-a-steps 160 --warmup-steps 200 \
  --idea2-sweeps 2 --idea2-block-ch 16 --idea2-steps-per-blk 14 --idea2-pairs 128 --idea2-per-class 8 \
  --stage-c-steps 1000 --stage-c-pairs 512 --stage-c-per-class 14 --stage-c-kpvt 4 \
  --energy-weight 0.18 --delay-weight 0.18 --test-corners 20 \
  --out-tag w16b_ptm65_s3a_res50
touch /workspace/transistor/ALL_DONE
echo "POD_COMPLETE_w16b_ptm65_yield"
""",

    "w16b_sky130_yield": r"""#!/usr/bin/env bash
set -euo pipefail
export PATH=/usr/local/cuda/bin:/usr/local/nvidia/bin:$PATH
cd /workspace/transistor
echo "=== [W16B SKY130 S1] lenet16_64 @ 1.65V | CVaR=0.35, k_pvt=4, ro_w=2x, ro_exempt, mf sigma_sim=10mV ==="
python3 -u exp_conv2_learning.py \
  --tech sky130 --vdd 1.65 --arch lenet16_64 --mode both --seed 16901 \
  --bsim-lut auto --sigma-sim-mv 10.0 --t-settle-mult 3.4 --enforce-drc \
  --cvar-weight 0.35 --ro-min-w-mult 2.0 --ro-exempt-energy --corner-anchor-stage-c \
  --use-fisher-lda --affine-aug --skip-baseline-probe \
  --joint-hidden-es --stage-a-steps 200 --warmup-steps 200 \
  --idea2-sweeps 2 --idea2-block-ch 16 --idea2-steps-per-blk 14 --idea2-pairs 128 --idea2-per-class 8 \
  --stage-c-steps 1000 --stage-c-pairs 512 --stage-c-per-class 14 --stage-c-kpvt 4 \
  --energy-weight 0.30 --delay-weight 0.30 --test-corners 20 \
  --out-tag w16b_sky130_s1_v165

echo "=== [W16B SKY130 S2] lenet16_96 @ 1.65V | CVaR=0.35, k_pvt=4, ro_w=2x, ro_exempt ==="
python3 -u exp_conv2_learning.py \
  --tech sky130 --vdd 1.65 --arch lenet16_96 --mode both --seed 16902 \
  --bsim-lut auto --sigma-sim-mv 10.0 --t-settle-mult 3.4 --enforce-drc \
  --cvar-weight 0.35 --ro-min-w-mult 2.0 --ro-exempt-energy --corner-anchor-stage-c \
  --use-fisher-lda --affine-aug --skip-baseline-probe \
  --joint-hidden-es --stage-a-steps 180 --warmup-steps 200 \
  --idea2-sweeps 2 --idea2-block-ch 16 --idea2-steps-per-blk 14 --idea2-pairs 128 --idea2-per-class 8 \
  --stage-c-steps 1000 --stage-c-pairs 512 --stage-c-per-class 14 --stage-c-kpvt 4 \
  --energy-weight 0.22 --delay-weight 0.22 --test-corners 20 \
  --out-tag w16b_sky130_s2_v165

echo "=== [W16B SKY130 S3A] Residual 1:1 Charge-Share lenet24_160 k5 @ 1.65V (res_beta=0.50) ==="
python3 -u exp_conv2_learning.py \
  --tech sky130 --vdd 1.65 --arch lenet24_160 --mode both --seed 16903 \
  --bsim-lut auto --sigma-sim-mv 10.0 --t-settle-mult 3.4 --enforce-drc \
  --cvar-weight 0.35 --ro-min-w-mult 2.0 --ro-exempt-energy --corner-anchor-stage-c \
  --use-fisher-lda --affine-aug --skip-baseline-probe \
  --boost-base-ckpts results/w16b_sky130_s2_v165.npz --boost-gamma 4.0 --boost-mix 0.70 --boost-max-ratio 60.0 --res-beta 0.50 \
  --joint-hidden-es --stage-a-steps 160 --warmup-steps 200 \
  --idea2-sweeps 2 --idea2-block-ch 16 --idea2-steps-per-blk 14 --idea2-pairs 128 --idea2-per-class 8 \
  --stage-c-steps 1000 --stage-c-pairs 512 --stage-c-per-class 14 --stage-c-kpvt 4 \
  --energy-weight 0.18 --delay-weight 0.18 --test-corners 20 \
  --out-tag w16b_sky130_s3a_res50
touch /workspace/transistor/ALL_DONE
echo "POD_COMPLETE_w16b_sky130_yield"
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
    cdir = f"/tmp/w16b_chk_{port}"
    subprocess.run(f"rm -rf {cdir} && mkdir -p {cdir} && split -b 1500k {local_tar} {cdir}/p_", shell=True, check=True)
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


def build_shared_payload() -> str:
    tar_path = "/tmp/transistor_w16b_shared.tar.gz"
    subprocess.run(
        [
            "tar", "-C", WORKDIR,
            "--exclude=sim/lib*.so", "--exclude=__pycache__", "--exclude=*.pyc",
            "--exclude=sim/bsim_luts/bsim_lut_asap7_*",
            "--exclude=sim/bsim_luts/bsim_lut_ptm65_*",
            "--exclude=sim/bsim_luts/bsim_lut_sky130_*",
            "-czf", tar_path,
            "sim", "evo", "tasks",
            "run_sota_mnist.py", "exp_conv2_learning.py",
        ],
        check=True,
    )
    return tar_path


def launch_wave16b(pod_names: list[str]) -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    pubkey = open(os.path.expanduser("~/.ssh/id_ed25519.pub")).read().strip()
    tar_local = build_shared_payload()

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
                scp_chunked(ip, port, tar_local, "/workspace/code_w16b.tar.gz")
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
                    "tar --no-same-owner --no-same-permissions -xzf /workspace/code_w16b.tar.gz -C /workspace/transistor; "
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
            print("[WAVE16B] ALL WAVE 16B PODS FINISHED AND TERMINATED!", flush=True)
            break
        print(f"\n================ [WAVE 16B MONITOR {time.strftime('%H:%M:%S')}] active={len(active)} ================", flush=True)
        for name in active:
            v = state[name]
            ip, port = v["ip"], v["port"]
            try:
                chk = ssh_cmd(
                    ip, port,
                    "DONE=0; [ -f /workspace/transistor/ALL_DONE ] && DONE=1; "
                    "ALIVE=0; pgrep -f '[r]un_job.sh|[e]xp_conv2_learning' >/dev/null && ALIVE=1; "
                    "NC=$(ls /workspace/transistor/results/w16b_*.npz 2>/dev/null | wc -l); "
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
                        "cd /workspace/transistor/results && tar -czf /workspace/pod_results.tar.gz w16b_* && cp /workspace/transistor/run.log /workspace/pod_run.log",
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
                        ssh_cmd(ip, port, "cd /workspace/transistor/results && tar -czf /workspace/pod_results.tar.gz w16b_* 2>/dev/null || true", timeout=60)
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
            print("[WAVE16B] ALL WAVE 16B PODS FINISHED AND TERMINATED!", flush=True)
            break
        time.sleep(poll_sec)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["launch", "monitor"])
    ap.add_argument("--pods", nargs="+", default=POD_NAMES)
    ap.add_argument("--poll-sec", type=int, default=180)
    args = ap.parse_args()
    if args.action == "launch":
        launch_wave16b(args.pods)
    else:
        monitor_and_collect(args.poll_sec)


if __name__ == "__main__":
    main()
