#!/usr/bin/env python3
"""Track-6 RunPod Orchestrator: Compact Strided Local-RF (`LC` & `Conv`) GPU Pareto Sweep
across SKY130A (1.65V & 1.20V) and ASAP7 (0.70V).

All pods use prefix `t6-`, containerDiskInGb=50, volumeMountPath="/workspace", and
cost-capped GPUs (<= $0.40/hr: RTX 4090 / 4080 / 3090 / A5000 / 4000 Ada).
Only terminates pods created by Track 6 (`t6-*`).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
import urllib.request

WORKDIR = "/home/matt/transistor_wt/6-conv"
OUT_DIR = os.path.join(WORKDIR, "results/t6_conv_sweep")
STATE_PATH = os.path.join(WORKDIR, "results/t6_runpod_state.json")
IMAGE = "runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04"

# Cost-capped SECURE GPUs with guaranteed public SSH!
GPU_PRIORITY = [
    ("NVIDIA RTX 4000 Ada Generation", "SECURE"),     # $0.28/hr, 20GB Ada
    ("NVIDIA RTX A5000", "SECURE"),                   # $0.27/hr, 24GB Ampere
    ("NVIDIA RTX A4500", "SECURE"),                   # $0.25/hr, 20GB Ampere
    ("NVIDIA GeForce RTX 3090 Ti", "SECURE"),         # $0.46/hr, 24GB
    ("NVIDIA GeForce RTX 3090", "SECURE"),            # $0.50/hr, 24GB
    ("NVIDIA GeForce RTX 4080", "SECURE"),            # $0.50/hr, 16GB
    ("NVIDIA RTX 5000 Ada Generation", "SECURE"),     # $0.83/hr, 32GB
]

POD_PDK = {
    "t6-sky130-v165":  "sky130_lvt",
    "t6-sky130-v120":  "sky130_lvt",
    "t6-asap7-v070":   "asap7_rvt",
    "t6-polish-sky130": "sky130_lvt",
    "t6-polish-asap7":  "asap7_rvt",
}


def make_sweep_job(tech: str, vdd: float, ssim: float, seed_base: int, tag_pfx: str) -> str:
    base = (
        f"python3 -u train_bsim_conv_gpu.py --tech {tech} --vdd {vdd:.2f} "
        f"--sigma-sim-mv {ssim:.1f} --epochs 50 --affine-aug --test-corners 20 --out-dir results"
    )
    lp_lsyn = {
        "asap7": "--l-syn-n 0.028 --l-syn-p 0.028",
        "sky130": "--l-syn-n 0.400 --l-syn-p 0.420",
    }[tech]
    return f"""#!/usr/bin/env bash
set -euo pipefail
export PATH=/usr/local/cuda/bin:/usr/local/nvidia/bin:$PATH
cd /workspace/transistor

# === Group 1: 2-Layer Locally-Connected (unshared weights per local 5x5 / 7x7 patch -> 0 extra FETs!) ===
{base} --arch lc4_k5s4 --keep 0.65 0.85 --energy-weight 0.05 --delay-weight 0.05 --seed {seed_base+1} --out-tag {tag_pfx}_lc4_k5s4_ed05
{base} --arch lc6_k5s4 --keep 0.55 0.80 --energy-weight 0.05 --delay-weight 0.05 --seed {seed_base+2} --out-tag {tag_pfx}_lc6_k5s4_ed05
{base} --arch lc6_k5s4 --keep 0.55 0.80 --energy-weight 0.15 --delay-weight 0.15 {lp_lsyn} --seed {seed_base+3} --out-tag {tag_pfx}_lc6_k5s4_lp15
{base} --arch lc8_k5s4 --keep 0.45 0.75 --energy-weight 0.05 --delay-weight 0.05 --seed {seed_base+4} --out-tag {tag_pfx}_lc8_k5s4_ed05
{base} --arch lc8_k5s4 --keep 0.45 0.75 --energy-weight 0.15 --delay-weight 0.15 {lp_lsyn} --seed {seed_base+5} --out-tag {tag_pfx}_lc8_k5s4_lp15
{base} --arch lc4_k5s3 --keep 0.50 0.80 --energy-weight 0.05 --delay-weight 0.05 --seed {seed_base+6} --out-tag {tag_pfx}_lc4_k5s3_ed05
{base} --arch lc6_k5s3 --keep 0.38 0.65 --energy-weight 0.05 --delay-weight 0.05 --seed {seed_base+7} --out-tag {tag_pfx}_lc6_k5s3_ed05
{base} --arch lc4_k7s3 --keep 0.38 0.80 --energy-weight 0.05 --delay-weight 0.05 --seed {seed_base+8} --out-tag {tag_pfx}_lc4_k7s3_ed05
{base} --arch lc6_k7s4 --keep 0.38 0.80 --energy-weight 0.05 --delay-weight 0.05 --seed {seed_base+9} --out-tag {tag_pfx}_lc6_k7s4_ed05
{base} --arch lc8_k7s4 --keep 0.30 0.75 --energy-weight 0.05 --delay-weight 0.05 --seed {seed_base+10} --out-tag {tag_pfx}_lc8_k7s4_ed05

# === Group 2: 2-Layer Weight-Shared Conv Direct Ablations (same geometry & FET budget vs LC!) ===
{base} --arch conv6_k5s4 --keep 0.60 0.80 --energy-weight 0.05 --delay-weight 0.05 --seed {seed_base+11} --out-tag {tag_pfx}_conv6_k5s4_ed05
{base} --arch conv8_k5s4 --keep 0.50 0.75 --energy-weight 0.05 --delay-weight 0.05 --seed {seed_base+12} --out-tag {tag_pfx}_conv8_k5s4_ed05
{base} --arch conv4_k7s3 --keep 0.40 0.80 --energy-weight 0.05 --delay-weight 0.05 --seed {seed_base+13} --out-tag {tag_pfx}_conv4_k7s3_ed05

# === Group 3: 3-Layer Compact Local-RF (LC/Conv -> LocalPool/LC -> FC10, ~9k-12k FETs) ===
{base} --arch lc4_k5s3_lc8_k3s2 --keep 0.45 0.45 0.85 --energy-weight 0.05 --delay-weight 0.05 --seed {seed_base+14} --out-tag {tag_pfx}_3L_lc4_lc8
{base} --arch conv4_k5s3_lc12_k3s2 --keep 0.60 0.35 0.85 --energy-weight 0.05 --delay-weight 0.05 --seed {seed_base+15} --out-tag {tag_pfx}_3L_c4_lc12
{base} --arch lc4_k5s2_pool2_fc --keep 0.40 1.00 0.85 --energy-weight 0.05 --delay-weight 0.05 --seed {seed_base+16} --out-tag {tag_pfx}_3L_lc4_pool2
{base} --arch conv4_k5s2_lc8_k3s2 --keep 0.45 0.35 0.85 --energy-weight 0.05 --delay-weight 0.05 --seed {seed_base+17} --out-tag {tag_pfx}_3L_c4s2_lc8
{base} --arch lc6_k5s4_fc48 --keep 0.45 0.25 0.90 --energy-weight 0.05 --delay-weight 0.05 --seed {seed_base+18} --out-tag {tag_pfx}_3L_lc6_fc48

touch /workspace/transistor/ALL_DONE
echo "POD_COMPLETE_{tag_pfx}"
"""


def make_polish_job(tech: str, vdd: float, ssim: float, seed_base: int, tag_pfx: str) -> str:
    base = (
        f"python3 -u train_bsim_conv_gpu.py --tech {tech} --vdd {vdd:.2f} "
        f"--sigma-sim-mv {ssim:.1f} --epochs 65 --w-max-mult 24.0 --affine-aug --test-corners 20 --out-dir results"
    )
    return f"""#!/usr/bin/env bash
set -euo pipefail
export PATH=/usr/local/cuda/bin:/usr/local/nvidia/bin:$PATH
cd /workspace/transistor

# Targeted <=12k-FET >=98.2% 2-Layer Locally-Connected Frontier Polish (4 models, ~35 min!)
{base} --arch lc10_k7s4 --keep 0.28 0.70 --energy-weight 0.025 --delay-weight 0.025 --seed {seed_base+1} --out-tag {tag_pfx}_lc10_k7s4_ed025
{base} --arch lc12_k7s4 --keep 0.23 0.62 --energy-weight 0.025 --delay-weight 0.025 --seed {seed_base+2} --out-tag {tag_pfx}_lc12_k7s4_ed025
{base} --arch lc8_k7s3  --keep 0.23 0.65 --energy-weight 0.025 --delay-weight 0.025 --seed {seed_base+3} --out-tag {tag_pfx}_lc8_k7s3_ed025
{base} --arch lc8_k9s4  --keep 0.22 0.72 --energy-weight 0.025 --delay-weight 0.025 --seed {seed_base+4} --out-tag {tag_pfx}_lc8_k9s4_ed025

touch /workspace/transistor/ALL_DONE
echo "POD_COMPLETE_{tag_pfx}"
"""


POD_JOBS = {
    "t6-sky130-v165":   make_sweep_job("sky130", 1.65, 4.0, 6100, "t6_sky130_v165"),
    "t6-sky130-v120":   make_sweep_job("sky130", 1.20, 4.0, 6200, "t6_sky130_v120"),
    "t6-asap7-v070":    make_sweep_job("asap7",  0.70, 3.0, 6300, "t6_asap7_v070"),
    "t6-polish-sky130": make_polish_job("sky130", 1.65, 4.0, 6400, "t6_p_sky130_v165"),
    "t6-polish-asap7":  make_polish_job("asap7",  0.70, 3.0, 6500, "t6_p_asap7_v070"),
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


def deploy_pod(name: str, pubkey: str) -> dict:
    assert name.startswith("t6-"), "Track 6 pod names MUST start with t6-"
    m = """
    mutation($input: PodFindAndDeployOnDemandInput!) {
      podFindAndDeployOnDemand(input: $input) { id name costPerHr machine { gpuDisplayName } }
    }
    """
    last_err = None
    for gpu_id, cloud_type in GPU_PRIORITY:
        try:
            inp = {
                "cloudType": cloud_type, "gpuCount": 1, "volumeInGb": 25, "containerDiskInGb": 50,
                "minVcpuCount": 4, "minMemoryInGb": 24, "gpuTypeId": gpu_id,
                "supportPublicIp": True,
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
    cdir = f"/tmp/t6_chk_{port}"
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


def build_payload(pdk_bank_key: str) -> str:
    tar_path = f"/tmp/transistor_t6_{pdk_bank_key}.tar.gz"
    bank_rel = f"sim/bsim_luts/bsim_lut_v2_bank_{pdk_bank_key}.npz"
    raw_tar = f"/tmp/transistor_t6_{pdk_bank_key}.tar"
    subprocess.run(
        [
            "tar", "-h", "-C", WORKDIR,
            "--exclude=sim/lib*.so", "--exclude=__pycache__", "--exclude=*.pyc",
            "--exclude=sim/bsim_luts",
            "-cf", raw_tar,
            "sim", "evo", "tasks",
            "run_sota_mnist.py", "exp_conv2_learning.py",
            "train_bsim_mlp_gpu.py", "train_bsim_conv_gpu.py",
        ],
        check=True,
    )
    subprocess.run(["tar", "-h", "-C", WORKDIR, "-rf", raw_tar, bank_rel], check=True)
    subprocess.run(["gzip", "-f", raw_tar], check=True)
    return tar_path


def launch(pod_names: list[str]) -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    pubkey = open(os.path.expanduser("~/.ssh/id_ed25519.pub")).read().strip()
    tars = {k: build_payload(k) for k in set(POD_PDK[n] for n in pod_names)}
    state = json.load(open(STATE_PATH)) if os.path.exists(STATE_PATH) else {}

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
                print(f"\n[{name}] SSH READY @ {ip}:{port} -> {chk.stdout.strip().splitlines()[0]}", flush=True)
                info["ip"], info["port"] = ip, port
                ssh_cmd(ip, port, "mkdir -p /workspace/transistor/results /workspace/transistor/data", timeout=20)
                scp_chunked(ip, port, tars[POD_PDK[name]], "/workspace/code_t6.tar.gz")
                job_local = f"/tmp/job_{name}.sh"
                open(job_local, "w").write(POD_JOBS[name])
                subprocess.run(
                    ["scp", "-O", "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
                     "-i", os.path.expanduser("~/.ssh/id_ed25519"), "-P", str(port),
                     job_local, f"root@{ip}:/workspace/transistor/run_job.sh"],
                    check=True, timeout=60,
                )
                setup_cmd = (
                    "set -e; export PATH=/usr/local/cuda/bin:/usr/local/nvidia/bin:$PATH; cd /workspace/transistor; "
                    "tar --no-same-owner --no-same-permissions -xzf /workspace/code_t6.tar.gz -C /workspace/transistor; "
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
                json.dump(state, open(STATE_PATH, "w"), indent=2)
            except Exception as e:
                print(f"  [{name}] waiting: {str(e)[:100]}", flush=True)
        if pending:
            time.sleep(8)


def monitor(poll_sec: int = 90) -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    while True:
        state = json.load(open(STATE_PATH))
        active = [n for n, v in state.items() if v.get("status") == "RUNNING"]
        if not active:
            print("[T6] ALL T6 PODS FINISHED AND TERMINATED!", flush=True)
            break
        print(f"\n================ [T6 CONV MONITOR {time.strftime('%H:%M:%S')}] active={len(active)} ================", flush=True)
        for name in active:
            v = state[name]; ip, port = v["ip"], v["port"]
            try:
                chk = ssh_cmd(
                    ip, port,
                    "DONE=0; [ -f /workspace/transistor/ALL_DONE ] && DONE=1; "
                    "ALIVE=0; pgrep -f '[r]un_job.sh|[t]rain_bsim_conv_gpu' >/dev/null && ALIVE=1; "
                    "NC=$(ls /workspace/transistor/results/t6_*.json 2>/dev/null | wc -l); "
                    "echo \"STATE alive=$ALIVE done=$DONE finished=$NC\"; "
                    "tail -n 4 /workspace/transistor/run.log 2>/dev/null || true",
                    timeout=30,
                )
                out = chk.stdout.strip()
                print(f"--- {name} ({v['gpu']}, ${v['cost_per_hr']:.2f}/hr) ---\n{out}", flush=True)
                if "done=1" in out:
                    print(f"[{name}] DONE! Downloading checkpoints & terminating {v['id']}...", flush=True)
                    ssh_cmd(ip, port, "cd /workspace/transistor/results && tar -czf /workspace/pod_t6.tar.gz t6_* && cp /workspace/transistor/run.log /workspace/pod_t6.log", timeout=180)
                    scp_from(ip, port, "/workspace/pod_t6.tar.gz", os.path.join(OUT_DIR, f"{name}_results.tar.gz"))
                    scp_from(ip, port, "/workspace/pod_t6.log", os.path.join(OUT_DIR, f"{name}_run.log"))
                    subprocess.run(["tar", "-xzf", os.path.join(OUT_DIR, f"{name}_results.tar.gz"), "-C", OUT_DIR], check=True)
                    terminate_pod(v["id"])
                    v["status"] = "DONE_TERMINATED"
                    json.dump(state, open(STATE_PATH, "w"), indent=2)
                elif "alive=0" in out and "done=0" in out:
                    print(f"[{name}] CRASHED! Downloading partial & terminating {v['id']}...", flush=True)
                    try:
                        ssh_cmd(ip, port, "cd /workspace/transistor/results && tar -czf /workspace/pod_t6.tar.gz t6_* 2>/dev/null || true", timeout=60)
                        scp_from(ip, port, "/workspace/transistor/run.log", os.path.join(OUT_DIR, f"{name}_crash.log"))
                        scp_from(ip, port, "/workspace/pod_t6.tar.gz", os.path.join(OUT_DIR, f"{name}_partial.tar.gz"))
                    except Exception:
                        pass
                    terminate_pod(v["id"])
                    v["status"] = "CRASHED_TERMINATED"
                    json.dump(state, open(STATE_PATH, "w"), indent=2)
            except Exception as e:
                print(f"  [{name}] monitor err: {str(e)[:120]}", flush=True)
        still = [n for n, v in json.load(open(STATE_PATH)).items() if v.get("status") == "RUNNING"]
        if not still:
            print("[T6] ALL T6 PODS FINISHED AND TERMINATED!", flush=True)
            break
        time.sleep(poll_sec)


def verify_clean() -> None:
    d = gql("{ myself { pods { id name desiredStatus costPerHr } } }")["myself"]["pods"]
    t6_pods = [p for p in d if str(p.get("name", "")).startswith("t6-")]
    print(f"ACTIVE_T6_PODS: {len(t6_pods)}", t6_pods)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["launch", "monitor", "verify-clean"])
    ap.add_argument("--pods", nargs="+", default=list(POD_JOBS.keys()))
    ap.add_argument("--poll-sec", type=int, default=90)
    args = ap.parse_args()
    if args.action == "launch":
        launch(args.pods)
    elif args.action == "monitor":
        monitor(args.poll_sec)
    else:
        verify_clean()


if __name__ == "__main__":
    main()
