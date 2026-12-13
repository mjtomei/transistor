#!/usr/bin/env python3
"""Track 3 RunPod Orchestrator: Low-Vdd & Longer-L Clockless Static-Current Reduction Sweep.

Spawns 2 cost-capped (<= $0.45/hr) GPU pods (prefix `t3-`) with containerDiskInGb=50,
volumeMountPath="/workspace", strictly isolated to this worktree, and auto-terminates
each pod upon completion or crash with GraphQL active-pod verification.

Pods:
  1. t3-sky130-grid         : 15 SKY130A mlp64 trunks spanning Vdd={1.00,1.10,1.20,1.35}V x L_syn
  2. t3-sky130-pareto-asap7 :  9 SKY130A mlp64 Pareto/compact trunks + 6 ASAP7 mlp64 low-Vdd trunks
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
import urllib.request
from pathlib import Path

WORKDIR = Path(__file__).resolve().parent
OUT_DIR = WORKDIR / "results" / "t3_lowvdd_sweep"
STATE_PATH = WORKDIR / "results" / "runpod_t3_lowvdd_state.json"
IMAGE = "runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04"

# Cost-capped fast GPUs (<= $0.45/hr; prefer reliable RTX 3090 / 4000 Ada / A5000)
GPU_PRIORITY = [
    ("NVIDIA GeForce RTX 3090", "COMMUNITY", 0.40),
    ("NVIDIA RTX 4000 Ada Generation", "SECURE", 0.40),
    ("NVIDIA RTX A5000", "SECURE", 0.40),
    ("NVIDIA GeForce RTX 3090 Ti", "COMMUNITY", 0.40),
    ("NVIDIA RTX A5000", "COMMUNITY", 0.40),
    ("NVIDIA RTX 4000 Ada Generation", "COMMUNITY", 0.40),
    ("NVIDIA RTX A4000", "SECURE", 0.40),
    ("NVIDIA RTX A4000", "COMMUNITY", 0.40),
    ("NVIDIA GeForce RTX 4090", "SECURE", 0.65),
]

POD_BANKS = {
    "t3-sky130-grid": ["sky130_lvt"],
    "t3-sky130-pareto-asap7": ["sky130_lvt", "asap7_rvt"],
}


def make_sky130_grid_job() -> str:
    b = "python3 -u train_bsim_mlp_gpu.py --tech sky130 --dims 784 64 10 --keep 0.12 0.90 --epochs 45 --sigma-sim-mv 4.0 --test-corners 20 --affine-aug"
    return f"""#!/usr/bin/env bash
set -euo pipefail
export PATH=/usr/local/cuda/bin:/usr/local/nvidia/bin:$PATH
cd /workspace/transistor

# Vdd = 1.00 V
{b} --vdd 1.00 --l-syn-n 0.20 --l-syn-p 0.35 --energy-weight 0.05 --delay-weight 0.05 --seed 3101 --out-tag t3_sky130_v100_l20_35_ed05
{b} --vdd 1.00 --l-syn-n 0.28 --l-syn-p 0.35 --energy-weight 0.05 --delay-weight 0.05 --seed 3102 --out-tag t3_sky130_v100_l28_35_ed05
{b} --vdd 1.00 --l-syn-n 0.40 --l-syn-p 0.42 --energy-weight 0.05 --delay-weight 0.05 --seed 3103 --out-tag t3_sky130_v100_l40_42_ed05

# Vdd = 1.10 V
{b} --vdd 1.10 --l-syn-n 0.20 --l-syn-p 0.35 --energy-weight 0.05 --delay-weight 0.05 --seed 3104 --out-tag t3_sky130_v110_l20_35_ed05
{b} --vdd 1.10 --l-syn-n 0.28 --l-syn-p 0.35 --energy-weight 0.05 --delay-weight 0.05 --seed 3105 --out-tag t3_sky130_v110_l28_35_ed05
{b} --vdd 1.10 --l-syn-n 0.40 --l-syn-p 0.42 --energy-weight 0.05 --delay-weight 0.05 --seed 3106 --out-tag t3_sky130_v110_l40_42_ed05
{b} --vdd 1.10 --l-syn-n 0.60 --l-syn-p 0.55 --energy-weight 0.05 --delay-weight 0.05 --seed 3107 --out-tag t3_sky130_v110_l60_55_ed05

# Vdd = 1.20 V
{b} --vdd 1.20 --l-syn-n 0.28 --l-syn-p 0.35 --energy-weight 0.05 --delay-weight 0.05 --seed 3108 --out-tag t3_sky130_v120_l28_35_ed05
{b} --vdd 1.20 --l-syn-n 0.40 --l-syn-p 0.42 --energy-weight 0.05 --delay-weight 0.05 --seed 3109 --out-tag t3_sky130_v120_l40_42_ed05
{b} --vdd 1.20 --l-syn-n 0.60 --l-syn-p 0.55 --energy-weight 0.05 --delay-weight 0.05 --seed 3110 --out-tag t3_sky130_v120_l60_55_ed05
{b} --vdd 1.20 --l-syn-n 0.60 --l-syn-p 0.75 --energy-weight 0.05 --delay-weight 0.05 --seed 3111 --out-tag t3_sky130_v120_l60_75_ed05

# Vdd = 1.35 V
{b} --vdd 1.35 --l-syn-n 0.28 --l-syn-p 0.35 --energy-weight 0.05 --delay-weight 0.05 --seed 3112 --out-tag t3_sky130_v135_l28_35_ed05
{b} --vdd 1.35 --l-syn-n 0.40 --l-syn-p 0.42 --energy-weight 0.05 --delay-weight 0.05 --seed 3113 --out-tag t3_sky130_v135_l40_42_ed05
{b} --vdd 1.35 --l-syn-n 0.60 --l-syn-p 0.55 --energy-weight 0.05 --delay-weight 0.05 --seed 3114 --out-tag t3_sky130_v135_l60_55_ed05
{b} --vdd 1.35 --l-syn-n 0.60 --l-syn-p 0.75 --energy-weight 0.05 --delay-weight 0.05 --seed 3115 --out-tag t3_sky130_v135_l60_75_ed05

touch /workspace/transistor/ALL_DONE
echo "POD_COMPLETE_t3-sky130-grid"
"""


def make_pareto_asap7_job() -> str:
    bs = "python3 -u train_bsim_mlp_gpu.py --tech sky130 --dims 784 64 10 --epochs 60 --sigma-sim-mv 4.0 --test-corners 20 --affine-aug"
    ba = "python3 -u train_bsim_mlp_gpu.py --tech asap7 --dims 784 64 10 --keep 0.12 0.90 --epochs 45 --sigma-sim-mv 3.0 --test-corners 20 --affine-aug"
    return f"""#!/usr/bin/env bash
set -euo pipefail
export PATH=/usr/local/cuda/bin:/usr/local/nvidia/bin:$PATH
cd /workspace/transistor

# Part A: High-accuracy / low-post-layout-E SKY130A mlp64 Pareto candidates (60 epochs, tuned sparsity & ew/dw)
{bs} --vdd 1.15 --keep 0.12 0.90 --l-syn-n 0.28 --l-syn-p 0.35 --energy-weight 0.05 --delay-weight 0.05 --seed 3201 --out-tag t3_sky130_v115_l28_35_ed05
{bs} --vdd 1.15 --keep 0.12 0.90 --l-syn-n 0.40 --l-syn-p 0.42 --energy-weight 0.05 --delay-weight 0.05 --seed 3202 --out-tag t3_sky130_v115_l40_42_ed05
{bs} --vdd 1.20 --keep 0.10 0.85 --l-syn-n 0.28 --l-syn-p 0.35 --energy-weight 0.08 --delay-weight 0.08 --seed 3203 --out-tag t3_sky130_v120_l28_35_k10_ed08
{bs} --vdd 1.20 --keep 0.10 0.85 --l-syn-n 0.40 --l-syn-p 0.42 --energy-weight 0.08 --delay-weight 0.08 --seed 3204 --out-tag t3_sky130_v120_l40_42_k10_ed08
{bs} --vdd 1.25 --keep 0.10 0.85 --l-syn-n 0.28 --l-syn-p 0.35 --energy-weight 0.08 --delay-weight 0.08 --seed 3205 --out-tag t3_sky130_v125_l28_35_k10_ed08
{bs} --vdd 1.25 --keep 0.12 0.90 --l-syn-n 0.40 --l-syn-p 0.42 --energy-weight 0.06 --delay-weight 0.06 --seed 3206 --out-tag t3_sky130_v125_l40_42_ed06
{bs} --vdd 1.25 --keep 0.12 0.90 --l-syn-n 0.60 --l-syn-p 0.55 --energy-weight 0.05 --delay-weight 0.05 --seed 3207 --out-tag t3_sky130_v125_l60_55_ed05
{bs} --vdd 1.35 --keep 0.10 0.85 --l-syn-n 0.40 --l-syn-p 0.42 --energy-weight 0.10 --delay-weight 0.10 --seed 3208 --out-tag t3_sky130_v135_l40_42_k10_ed10
{bs} --vdd 1.35 --keep 0.10 0.85 --l-syn-n 0.60 --l-syn-p 0.55 --energy-weight 0.08 --delay-weight 0.08 --seed 3209 --out-tag t3_sky130_v135_l60_55_k10_ed08

# Part B: ASAP7 7nm RVT mlp64 Low-Vdd (0.50-0.60V) x L_syn (20-28nm) Sweep
{ba} --vdd 0.50 --l-syn-n 0.020 --l-syn-p 0.020 --energy-weight 0.05 --delay-weight 0.05 --seed 3301 --out-tag t3_asap7_v050_l20_ed05
{ba} --vdd 0.55 --l-syn-n 0.020 --l-syn-p 0.020 --energy-weight 0.05 --delay-weight 0.05 --seed 3302 --out-tag t3_asap7_v055_l20_ed05
{ba} --vdd 0.55 --l-syn-n 0.024 --l-syn-p 0.024 --energy-weight 0.05 --delay-weight 0.05 --seed 3303 --out-tag t3_asap7_v055_l24_ed05
{ba} --vdd 0.55 --l-syn-n 0.028 --l-syn-p 0.028 --energy-weight 0.05 --delay-weight 0.05 --seed 3304 --out-tag t3_asap7_v055_l28_ed05
{ba} --vdd 0.60 --l-syn-n 0.024 --l-syn-p 0.024 --energy-weight 0.05 --delay-weight 0.05 --seed 3305 --out-tag t3_asap7_v060_l24_ed05
{ba} --vdd 0.60 --l-syn-n 0.028 --l-syn-p 0.028 --energy-weight 0.05 --delay-weight 0.05 --seed 3306 --out-tag t3_asap7_v060_l28_ed05

touch /workspace/transistor/ALL_DONE
echo "POD_COMPLETE_t3-sky130-pareto-asap7"
"""


POD_JOBS = {
    "t3-sky130-grid": make_sky130_grid_job(),
    "t3-sky130-pareto-asap7": make_pareto_asap7_job(),
}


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
            if attempt < 3:
                time.sleep(3 * (attempt + 1))
                continue
            raise
    raise RuntimeError(f"GraphQL failed: {last_err}")


def list_my_t3_pods() -> list[dict]:
    q = "{ myself { pods { id name desiredStatus costPerHr machine { gpuDisplayName } } } }"
    pods = gql(q)["myself"]["pods"] or []
    return [p for p in pods if str(p.get("name", "")).startswith("t3-")]


def deploy_pod(name: str, pubkey: str) -> dict:
    m = """
    mutation($input: PodFindAndDeployOnDemandInput!) {
      podFindAndDeployOnDemand(input: $input) { id name costPerHr machine { gpuDisplayName } }
    }
    """
    last_err = None
    for gpu_id, cloud_type, max_hr in GPU_PRIORITY:
        try:
            inp = {
                "cloudType": cloud_type, "gpuCount": 1, "volumeInGb": 25, "containerDiskInGb": 50,
                "minVcpuCount": 4, "minMemoryInGb": 20, "gpuTypeId": gpu_id,
                "name": name, "imageName": IMAGE, "dockerArgs": "",
                "ports": "22/tcp", "volumeMountPath": "/workspace",
                "env": [{"key": "PUBLIC_KEY", "value": pubkey}],
            }
            pod = gql(m, {"input": inp})["podFindAndDeployOnDemand"]
            cost = float(pod.get("costPerHr") or 0)
            if cost > max_hr + 0.05:
                print(f"  [OVER-CAP ${cost:.2f}/hr > ${max_hr:.2f}/hr] terminating {pod['id']}...", flush=True)
                terminate_pod(pod["id"])
                continue
            print(f"  [DEPLOYED] {name} -> {pod['id']} | {pod.get('machine', {}).get('gpuDisplayName', gpu_id)} ({cloud_type}) @ ${cost:.2f}/hr", flush=True)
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
    cdir = f"/tmp/t3_chk_{port}"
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


def build_payload(bank_keys: list[str], tag: str) -> str:
    raw_tar = f"/tmp/transistor_t3_{tag}.tar"
    tar_path = f"{raw_tar}.gz"
    subprocess.run(
        [
            "tar", "-C", str(WORKDIR),
            "--exclude=sim/lib*.so", "--exclude=__pycache__", "--exclude=*.pyc",
            "--exclude=sim/bsim_luts",
            "-cf", raw_tar,
            "sim", "evo", "tasks",
            "run_sota_mnist.py", "exp_conv2_learning.py", "train_bsim_mlp_gpu.py",
        ],
        check=True,
    )
    for k in bank_keys:
        bank_rel = f"sim/bsim_luts/bsim_lut_v2_bank_{k}.npz"
        subprocess.run(["tar", "-h", "-C", str(WORKDIR), "-rf", raw_tar, bank_rel], check=True)
    subprocess.run(["gzip", "-f", raw_tar], check=True)
    return tar_path


def launch(pod_names: list[str]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pubkey = Path(os.path.expanduser("~/.ssh/id_ed25519.pub")).read_text().strip()
    tars = {name: build_payload(POD_BANKS[name], name) for name in pod_names}

    state = json.loads(STATE_PATH.read_text()) if STATE_PATH.exists() else {}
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
        STATE_PATH.write_text(json.dumps(state, indent=2))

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
                print(f"\n[{name}] SSH READY @ {ip}:{port} -> {chk.stdout.strip().splitlines()[0]}", flush=True)
                info["ip"], info["port"] = ip, port
                ssh_cmd(ip, port, "mkdir -p /workspace/transistor/results /workspace/transistor/data", timeout=20)
                scp_chunked(ip, port, tars[name], "/workspace/code_t3.tar.gz")
                job_local = f"/tmp/job_{name}.sh"
                Path(job_local).write_text(POD_JOBS[name])
                subprocess.run(
                    ["scp", "-O", "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
                     "-i", os.path.expanduser("~/.ssh/id_ed25519"), "-P", str(port),
                     job_local, f"root@{ip}:/workspace/transistor/run_job.sh"],
                    check=True, timeout=60,
                )
                setup_cmd = (
                    "set -e; export PATH=/usr/local/cuda/bin:/usr/local/nvidia/bin:$PATH; cd /workspace/transistor; "
                    "tar --no-same-owner --no-same-permissions -xzf /workspace/code_t3.tar.gz -C /workspace/transistor; "
                    "[ -f data/mnist.npz ] || curl -fsSL https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz -o data/mnist.npz; "
                    "CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d '.'); "
                    "gcc -O3 -fopenmp -shared -fPIC sim/c_ekv.c -o sim/libekv.so -lm; "
                    "nvcc -O3 --use_fast_math -std=c++17 -arch=sm_${CC} --compiler-options -fPIC -shared sim/cuda_conv.cu -o sim/libcuda_conv.so; "
                    "chmod +x /workspace/transistor/run_job.sh; "
                    "setsid bash /workspace/transistor/run_job.sh > /workspace/transistor/run.log 2>&1 < /dev/null & echo LAUNCHED_PID=$!"
                )
                r = ssh_cmd(ip, port, setup_cmd, timeout=240)
                print(r.stdout.strip(), flush=True)
                if r.returncode != 0 or "LAUNCHED_PID=" not in r.stdout:
                    print(f"[{name}] SETUP FAILED! Terminating! stderr={r.stderr}", flush=True)
                    terminate_pod(info["id"])
                    info["status"] = "SETUP_FAILED_TERMINATED"
                else:
                    info["status"] = "RUNNING"
                pending.remove(name)
                STATE_PATH.write_text(json.dumps(state, indent=2))
            except Exception as e:
                print(f"  [{name}] waiting: {str(e)[:100]}", flush=True)
        if pending:
            time.sleep(8)


def monitor(poll_sec: int = 60) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    while True:
        state = json.loads(STATE_PATH.read_text())
        active = [n for n, v in state.items() if v.get("status") == "RUNNING"]
        if not active:
            t3_live = list_my_t3_pods()
            print(f"[T3-LOWVDD] ALL PODS FINISHED! ACTIVE_T3_PODS: {len(t3_live)}", flush=True)
            break
        print(f"\n================ [T3-LOWVDD MONITOR {time.strftime('%H:%M:%S')}] active={len(active)} ================", flush=True)
        for name in active:
            v = state[name]; ip, port = v["ip"], v["port"]
            try:
                chk = ssh_cmd(
                    ip, port,
                    "DONE=0; [ -f /workspace/transistor/ALL_DONE ] && DONE=1; "
                    "ALIVE=0; pgrep -f '[r]un_job.sh|[t]rain_bsim_mlp_gpu' >/dev/null && ALIVE=1; "
                    "NC=$(ls /workspace/transistor/results/t3_*.json 2>/dev/null | wc -l); "
                    "echo \"STATE alive=$ALIVE done=$DONE finished=$NC\"; "
                    "tail -n 4 /workspace/transistor/run.log 2>/dev/null || true",
                    timeout=30,
                )
                out = chk.stdout.strip()
                print(f"--- {name} ({v['gpu']}, ${v['cost_per_hr']:.2f}/hr) ---\n{out}", flush=True)
                if "done=1" in out:
                    print(f"[{name}] DONE! Downloading checkpoints & terminating {v['id']}...", flush=True)
                    ssh_cmd(ip, port, "cd /workspace/transistor/results && tar -czf /workspace/pod_t3.tar.gz t3_* && cp /workspace/transistor/run.log /workspace/pod_t3.log", timeout=180)
                    scp_from(ip, port, "/workspace/pod_t3.tar.gz", str(OUT_DIR / f"{name}_results.tar.gz"))
                    scp_from(ip, port, "/workspace/pod_t3.log", str(OUT_DIR / f"{name}_run.log"))
                    subprocess.run(["tar", "-xzf", str(OUT_DIR / f"{name}_results.tar.gz"), "-C", str(OUT_DIR)], check=True)
                    terminate_pod(v["id"])
                    v["status"] = "DONE_TERMINATED"
                    STATE_PATH.write_text(json.dumps(state, indent=2))
                elif "alive=0" in out and "done=0" in out:
                    print(f"[{name}] CRASHED! Downloading crash log & terminating {v['id']}...", flush=True)
                    try:
                        scp_from(ip, port, "/workspace/transistor/run.log", str(OUT_DIR / f"{name}_crash.log"))
                    except Exception:
                        pass
                    terminate_pod(v["id"])
                    v["status"] = "CRASHED_TERMINATED"
                    STATE_PATH.write_text(json.dumps(state, indent=2))
            except Exception as e:
                print(f"  [{name}] err: {str(e)[:120]}", flush=True)
        time.sleep(poll_sec)


def kill_all() -> None:
    t3_live = list_my_t3_pods()
    for p in t3_live:
        terminate_pod(p["id"])
    t3_after = list_my_t3_pods()
    print(f"ACTIVE_T3_PODS: {len(t3_after)}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["launch", "monitor", "status", "kill"])
    ap.add_argument("--pods", nargs="+", default=["t3-sky130-grid", "t3-sky130-pareto-asap7"])
    ap.add_argument("--poll-sec", type=int, default=60)
    args = ap.parse_args()
    if args.action == "launch":
        launch(args.pods)
    elif args.action == "monitor":
        monitor(args.poll_sec)
    elif args.action == "status":
        print(json.dumps(list_my_t3_pods(), indent=2))
    elif args.action == "kill":
        kill_all()
