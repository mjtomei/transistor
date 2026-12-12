#!/usr/bin/env python3
"""Wave 19 RunPod Orchestrator: 3-PDK GPU Exact-BSIM-LUT PVT-Aware Implicit-Diff Backprop
Dense Analog CMOS MLP Ladder + Passive 1:1 / 1:1:1 / 1:1:1:1 Switched-Cap Ensembles!

3 SECURE RTX 4090 Pods (18 trunks/PDK = 54 trunks total, ~30-40 min wall-clock, ~$1.80 total!):
  - w19_asap7_mlp  (ASAP7 7 nm @ 0.70V, sigma_sim=3mV)
  - w19_ptm65_mlp  (PTM65 65 nm @ 1.15V + 55nm metal, sigma_sim=3mV)
  - w19_sky130_mlp (SKY130A 130 nm LVT @ 1.65V, sigma_sim=4mV)
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time

import runpod_wave18 as rw

WORKDIR = "/home/matt/transistor"
OUT_DIR = os.path.join(WORKDIR, "results/runpod_wave19_mlp")
STATE_PATH = os.path.join(WORKDIR, "results/runpod_wave19_mlp_state.json")

POD_PDK = {
    "w19_asap7_mlp": "asap7_rvt",
    "w19_ptm65_mlp": "ptm65",
    "w19_sky130_mlp": "sky130_lvt",
}

def make_pdk_job(tech: str, vdd: float, ssim: float, seed_base: int) -> str:
    pfx = f"w19_{tech}"
    base_cmd = f"python3 -u train_bsim_mlp_gpu.py --tech {tech} --vdd {vdd:.2f} --sigma-sim-mv {ssim:.1f} --test-corners 20"
    # Optional longer Matched-L ultra-low-power point per PDK
    lp_lsyn = {"asap7": "--l-syn-n 0.028 --l-syn-p 0.028", "ptm65": "--l-syn-n 0.180 --l-syn-p 0.180", "sky130": "--l-syn-n 0.400 --l-syn-p 0.420"}[tech]
    return f"""#!/usr/bin/env bash
set -euo pipefail
export PATH=/usr/local/cuda/bin:/usr/local/nvidia/bin:$PATH
cd /workspace/transistor

# Tier 0.5: Ultra-tiny 2-layer Stage-1 early-exit replacements (Matched-L + STE QAT, tuned ew=dw=0.05!)
{base_cmd} --dims 784 32 10 --keep 0.15 0.90 --epochs 45 --energy-weight 0.05 --delay-weight 0.05 --affine-aug --seed {seed_base+1} --out-tag {pfx}_mlp32_ed05
{base_cmd} --dims 784 32 10 --keep 0.15 0.90 --epochs 45 --energy-weight 0.15 --delay-weight 0.15 {lp_lsyn} --affine-aug --seed {seed_base+20} --out-tag {pfx}_mlp32_lp_ed15
{base_cmd} --dims 784 64 10 --keep 0.12 0.90 --epochs 45 --energy-weight 0.05 --delay-weight 0.05 --affine-aug --seed {seed_base+2} --out-tag {pfx}_mlp64_ed05
{base_cmd} --dims 784 64 10 --keep 0.12 0.90 --epochs 45 --energy-weight 0.15 --delay-weight 0.15 {lp_lsyn} --affine-aug --seed {seed_base+3} --out-tag {pfx}_mlp64_lp_ed15

# Tier 1: Compact 2-layer (128 hidden, ~15-20k FETs — ideal fast full-chip ngspice MC + Stage-1.5!)
{base_cmd} --dims 784 128 10 --keep 0.10 0.90 --epochs 45 --energy-weight 0.05 --delay-weight 0.05 --affine-aug --seed {seed_base+4} --out-tag {pfx}_mlp128_k10_ed05
{base_cmd} --dims 784 128 10 --keep 0.18 0.90 --epochs 45 --energy-weight 0.04 --delay-weight 0.04 --affine-aug --seed {seed_base+5} --out-tag {pfx}_mlp128_k18_ed04

# Tier 2: Sweet-spot 2-layer (ew, dw, sparsity) Pareto sweep (256 hidden, ~20-41k FETs)
{base_cmd} --dims 784 256 10 --keep 0.08 0.90 --epochs 45 --energy-weight 0.05 --delay-weight 0.05 --affine-aug --seed {seed_base+6} --out-tag {pfx}_mlp256_k08_ed05
{base_cmd} --dims 784 256 10 --keep 0.18 0.90 --epochs 45 --energy-weight 0.00 --delay-weight 0.00 --affine-aug --seed {seed_base+7} --out-tag {pfx}_mlp256_k18_ed00
{base_cmd} --dims 784 256 10 --keep 0.18 0.90 --epochs 45 --energy-weight 0.05 --delay-weight 0.05 --affine-aug --seed {seed_base+8} --out-tag {pfx}_mlp256_k18_ed05
{base_cmd} --dims 784 256 10 --keep 0.18 0.90 --epochs 45 --energy-weight 0.15 --delay-weight 0.15 {lp_lsyn} --affine-aug --seed {seed_base+9} --out-tag {pfx}_mlp256_k18_lp_ed15

# Tier 3: Wide 2-layer, 3-layer & 4-layer high-accuracy trunks (~50k-140k FETs)
{base_cmd} --dims 784 512 10 --keep 0.15 0.85 --epochs 50 --energy-weight 0.04 --delay-weight 0.04 --affine-aug --seed {seed_base+10} --out-tag {pfx}_mlp512_k15_ed04
{base_cmd} --dims 784 512 10 --keep 0.15 0.85 --epochs 50 --energy-weight 0.15 --delay-weight 0.15 {lp_lsyn} --affine-aug --seed {seed_base+11} --out-tag {pfx}_mlp512_k15_lp_ed15
{base_cmd} --dims 784 768 10 --keep 0.14 0.85 --epochs 50 --energy-weight 0.04 --delay-weight 0.04 --affine-aug --seed {seed_base+12} --out-tag {pfx}_mlp768_k14_ed04
{base_cmd} --dims 784 1024 10 --keep 0.12 0.85 --epochs 50 --energy-weight 0.04 --delay-weight 0.04 --affine-aug --seed {seed_base+13} --out-tag {pfx}_mlp1024_k12_ed04
{base_cmd} --dims 784 512 256 10 --keep 0.15 0.20 0.90 --epochs 50 --energy-weight 0.04 --delay-weight 0.04 --affine-aug --seed {seed_base+14} --out-tag {pfx}_mlp512_256
{base_cmd} --dims 784 512 256 128 10 --keep 0.15 0.20 0.25 0.90 --epochs 50 --energy-weight 0.04 --delay-weight 0.04 --affine-aug --seed {seed_base+15} --out-tag {pfx}_mlp512_256_128

# Tier 4: AdaBoost + Passive Switched-Cap 1:1 / 1:1:1 / 1:1:1:1 Residual Charge-Sharing Ensemble on mlp512_k15_ed04!
{base_cmd} --dims 784 768 10 --keep 0.14 0.85 --epochs 50 --energy-weight 0.04 --delay-weight 0.04 --affine-aug \\
  --boost-base-ckpts results/{pfx}_mlp512_k15_ed04.npz --res-beta 0.50 --boost-gamma 3.0 --boost-mix 0.55 --seed {seed_base+16} --out-tag {pfx}_ens_s3a_k768

{base_cmd} --dims 784 1024 10 --keep 0.12 0.85 --epochs 50 --energy-weight 0.04 --delay-weight 0.04 --affine-aug \\
  --boost-base-ckpts results/{pfx}_mlp512_k15_ed04.npz results/{pfx}_ens_s3a_k768.npz --res-beta 0.67 --boost-gamma 3.5 --boost-mix 0.60 --seed {seed_base+17} --out-tag {pfx}_ens_s3b_k1024

{base_cmd} --dims 784 512 256 10 --keep 0.15 0.20 0.90 --epochs 50 --energy-weight 0.04 --delay-weight 0.04 --affine-aug \\
  --boost-base-ckpts results/{pfx}_mlp512_k15_ed04.npz results/{pfx}_ens_s3a_k768.npz results/{pfx}_ens_s3b_k1024.npz --res-beta 0.75 --boost-gamma 3.5 --boost-mix 0.60 --seed {seed_base+18} --out-tag {pfx}_ens_s3c_3L

touch /workspace/transistor/ALL_DONE
echo "POD_COMPLETE_{pfx}_mlp"
"""

def make_tier05_sweep_job(tech: str, vdd: float, ssim: float, seed_base: int) -> str:
    pfx = f"w19t05_{tech}"
    base_cmd = f"python3 -u train_bsim_mlp_gpu.py --tech {tech} --vdd {vdd:.2f} --sigma-sim-mv {ssim:.1f} --test-corners 20 --epochs 45 --affine-aug"
    return f"""#!/usr/bin/env bash
set -euo pipefail
export PATH=/usr/local/cuda/bin:/usr/local/nvidia/bin:$PATH
cd /workspace/transistor

# Tier-0.5 PPA Hyperparameter Sweep (10 tiny trunks/PDK -> ~6 min on RTX 4090!)
# 1) mlp32 (784->32->10): sweep (ew,dw) in {{0.00, 0.05, 0.15, 0.35}} + ultra-sparse k=0.08
{base_cmd} --dims 784 32 10 --keep 0.15 0.90 --energy-weight 0.00 --delay-weight 0.00 --seed {seed_base+1} --out-tag {pfx}_mlp32_k15_ed00
{base_cmd} --dims 784 32 10 --keep 0.15 0.90 --energy-weight 0.05 --delay-weight 0.05 --seed {seed_base+2} --out-tag {pfx}_mlp32_k15_ed05
{base_cmd} --dims 784 32 10 --keep 0.15 0.90 --energy-weight 0.15 --delay-weight 0.15 --seed {seed_base+3} --out-tag {pfx}_mlp32_k15_ed15
{base_cmd} --dims 784 32 10 --keep 0.15 0.90 --energy-weight 0.35 --delay-weight 0.35 --seed {seed_base+4} --out-tag {pfx}_mlp32_k15_ed35
{base_cmd} --dims 784 32 10 --keep 0.08 0.90 --energy-weight 0.10 --delay-weight 0.10 --seed {seed_base+5} --out-tag {pfx}_mlp32_k08_ed10

# 2) mlp64 (784->64->10): sweep (ew,dw) in {{0.00, 0.05, 0.15, 0.35}} + wider k=0.20
{base_cmd} --dims 784 64 10 --keep 0.12 0.90 --energy-weight 0.00 --delay-weight 0.00 --seed {seed_base+6} --out-tag {pfx}_mlp64_k12_ed00
{base_cmd} --dims 784 64 10 --keep 0.12 0.90 --energy-weight 0.05 --delay-weight 0.05 --seed {seed_base+7} --out-tag {pfx}_mlp64_k12_ed05
{base_cmd} --dims 784 64 10 --keep 0.12 0.90 --energy-weight 0.15 --delay-weight 0.15 --seed {seed_base+8} --out-tag {pfx}_mlp64_k12_ed15
{base_cmd} --dims 784 64 10 --keep 0.12 0.90 --energy-weight 0.35 --delay-weight 0.35 --seed {seed_base+9} --out-tag {pfx}_mlp64_k12_ed35
{base_cmd} --dims 784 64 10 --keep 0.20 0.90 --energy-weight 0.05 --delay-weight 0.05 --seed {seed_base+10} --out-tag {pfx}_mlp64_k20_ed05

touch /workspace/transistor/ALL_DONE
echo "POD_COMPLETE_{pfx}_sweep"
"""

TIER05_JOBS = {
    "w19t05_asap7":  make_tier05_sweep_job("asap7",  0.70, 3.0, 19500),
    "w19t05_ptm65":  make_tier05_sweep_job("ptm65",  1.15, 3.0, 19600),
    "w19t05_sky130": make_tier05_sweep_job("sky130", 1.65, 4.0, 19700),
}
POD_PDK.update({
    "w19t05_asap7":  "asap7_rvt",
    "w19t05_ptm65":  "ptm65",
    "w19t05_sky130": "sky130_lvt",
})

POD_JOBS = {
    "w19_asap7_mlp":  make_pdk_job("asap7",  0.70, 3.0, 19100),
    "w19_ptm65_mlp":  make_pdk_job("ptm65",  1.15, 3.0, 19200),
    "w19_sky130_mlp": make_pdk_job("sky130", 1.65, 4.0, 19300),
    **TIER05_JOBS,
}


def build_payload(pdk_bank_key: str) -> str:
    tar_path = f"/tmp/transistor_w19_{pdk_bank_key}.tar.gz"
    bank_rel = f"sim/bsim_luts/bsim_lut_v2_bank_{pdk_bank_key}.npz"
    raw_tar = f"/tmp/transistor_w19_{pdk_bank_key}.tar"
    subprocess.run(
        [
            "tar", "-C", WORKDIR,
            "--exclude=sim/lib*.so", "--exclude=__pycache__", "--exclude=*.pyc",
            "--exclude=sim/bsim_luts",
            "-cf", raw_tar,
            "sim", "evo", "tasks",
            "run_sota_mnist.py", "exp_conv2_learning.py", "train_bsim_mlp_gpu.py",
        ],
        check=True,
    )
    subprocess.run(["tar", "-C", WORKDIR, "-rf", raw_tar, bank_rel], check=True)
    subprocess.run(["gzip", "-f", raw_tar], check=True)
    return tar_path


def launch(pod_names: list[str]) -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    pubkey = open(os.path.expanduser("~/.ssh/id_ed25519.pub")).read().strip()
    tars = {k: build_payload(k) for k in set(POD_PDK[n] for n in pod_names)}
    # Use SECURE GPUs only (guaranteed public SSH + CUDA 12.8 driver, skip stuck 5090 SECURE)
    rw.GPU_PRIORITY = [g for g in rw.GPU_PRIORITY if g[1] == "SECURE" and g[0] != "NVIDIA GeForce RTX 5090"]

    state = json.load(open(STATE_PATH)) if os.path.exists(STATE_PATH) else {}
    for name in pod_names:
        if name in state and state[name].get("status") in ("RUNNING", "PROVISIONING"):
            continue
        pod = rw.deploy_pod(name, pubkey)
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
            addr = rw.get_pod_ssh(info["id"])
            if not addr:
                continue
            ip, port = addr
            try:
                chk = rw.ssh_cmd(ip, port, "nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader", timeout=20)
                if chk.returncode != 0:
                    continue
                print(f"\n[{name}] SSH READY @ {ip}:{port} -> {chk.stdout.strip().splitlines()[0]}", flush=True)
                info["ip"], info["port"] = ip, port
                rw.ssh_cmd(ip, port, "mkdir -p /workspace/transistor/results /workspace/transistor/data", timeout=20)
                rw.scp_chunked(ip, port, tars[POD_PDK[name]], "/workspace/code_w19.tar.gz")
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
                    "tar --no-same-owner --no-same-permissions -xzf /workspace/code_w19.tar.gz -C /workspace/transistor; "
                    "[ -f data/mnist.npz ] || curl -fsSL https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz -o data/mnist.npz; "
                    "CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d '.'); "
                    "gcc -O3 -fopenmp -shared -fPIC sim/c_ekv.c -o sim/libekv.so -lm; "
                    "nvcc -O3 --use_fast_math -std=c++17 -arch=sm_${CC} --compiler-options -fPIC -shared sim/cuda_conv.cu -o sim/libcuda_conv.so; "
                    "chmod +x /workspace/transistor/run_job.sh; "
                    "setsid bash /workspace/transistor/run_job.sh > /workspace/transistor/run.log 2>&1 < /dev/null & echo LAUNCHED_PID=$!"
                )
                r = rw.ssh_cmd(ip, port, setup_cmd, timeout=240)
                print(r.stdout.strip(), flush=True)
                if r.returncode != 0 or "LAUNCHED_PID=" not in r.stdout:
                    print(f"[{name}] SETUP FAILED! Terminating! stderr={r.stderr}", flush=True)
                    rw.terminate_pod(info["id"])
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
            print("[WAVE19] ALL WAVE 19 MLP PODS FINISHED AND TERMINATED!", flush=True)
            break
        print(f"\n================ [WAVE 19 MLP MONITOR {time.strftime('%H:%M:%S')}] active={len(active)} ================", flush=True)
        for name in active:
            v = state[name]; ip, port = v["ip"], v["port"]
            try:
                chk = rw.ssh_cmd(
                    ip, port,
                    "DONE=0; [ -f /workspace/transistor/ALL_DONE ] && DONE=1; "
                    "ALIVE=0; pgrep -f '[r]un_job.sh|[t]rain_bsim_mlp_gpu' >/dev/null && ALIVE=1; "
                    "NC=$(ls /workspace/transistor/results/w19*.json 2>/dev/null | wc -l); "
                    "echo \"STATE alive=$ALIVE done=$DONE finished=$NC\"; "
                    "tail -n 4 /workspace/transistor/run.log 2>/dev/null || true",
                    timeout=30,
                )
                out = chk.stdout.strip()
                print(f"--- {name} ({v['gpu']}, ${v['cost_per_hr']:.2f}/hr) ---\n{out}", flush=True)
                if "done=1" in out:
                    print(f"[{name}] DONE! Downloading checkpoints & terminating {v['id']}...", flush=True)
                    rw.ssh_cmd(ip, port, "cd /workspace/transistor/results && tar -czf /workspace/pod_w19.tar.gz w19* && cp /workspace/transistor/run.log /workspace/pod_w19.log", timeout=180)
                    rw.scp_from(ip, port, "/workspace/pod_w19.tar.gz", os.path.join(OUT_DIR, f"{name}_results.tar.gz"))
                    rw.scp_from(ip, port, "/workspace/pod_w19.log", os.path.join(OUT_DIR, f"{name}_run.log"))
                    subprocess.run(["tar", "-xzf", os.path.join(OUT_DIR, f"{name}_results.tar.gz"), "-C", OUT_DIR], check=True)
                    rw.terminate_pod(v["id"])
                    v["status"] = "DONE_TERMINATED"
                    json.dump(state, open(STATE_PATH, "w"), indent=2)
                elif "alive=0" in out and "done=0" in out:
                    print(f"[{name}] CRASHED! Downloading crash log & terminating {v['id']}...", flush=True)
                    try:
                        rw.scp_from(ip, port, "/workspace/transistor/run.log", os.path.join(OUT_DIR, f"{name}_crash.log"))
                    except Exception:
                        pass
                    rw.terminate_pod(v["id"])
                    v["status"] = "CRASHED_TERMINATED"
                    json.dump(state, open(STATE_PATH, "w"), indent=2)
            except Exception as e:
                print(f"  [{name}] err: {str(e)[:120]}", flush=True)
        time.sleep(poll_sec)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["launch", "monitor"])
    ap.add_argument("--pods", nargs="+", default=["w19_asap7_mlp", "w19_ptm65_mlp", "w19_sky130_mlp"])
    ap.add_argument("--poll-sec", type=int, default=60)
    args = ap.parse_args()
    if args.action == "launch":
        launch(args.pods)
    else:
        monitor(args.poll_sec)
