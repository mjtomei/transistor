#!/usr/bin/env python3
"""Wave 10 RunPod 2x RTX 5090 — Mask-Level Analog CMOS AdaBoost Round 1 on ASAP7 (7nm FinFET).

Zero backprop, zero inter-layer ADCs, zero clock, full 2D wire R/C + Elmore delay + PVT + Pelgrom mismatch!
Bundles our 5-trunk ASAP7 base ensemble into each pod so it computes exact 60,000-image real-EKV analog
output margins strictly on the MNIST training set (zero test leakage!), then trains two complementary
multi-scale boosted specialist trunks:
  1. w10_asap7_boost1_k5 : 5x5 -> 3x3 (seed=505, Shift Aug, gamma=7.0, mix=0.75, max_ratio=25.0)
  2. w10_asap7_boost1_k3 : 3x3 -> 3x3 (seed=606, Affine Aug, gamma=9.0, mix=0.80, max_ratio=30.0, ~16-18 ns!)

Auto-downloads all checkpoints/JSONs/logs and auto-terminates every pod upon completion!
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
import urllib.request

WORKDIR = "/home/matt/transistor"
STATE_PATH = os.path.join(WORKDIR, "results", "runpod_wave10_state.json")
OUT_DIR = os.path.join(WORKDIR, "results", "runpod_wave10")
IMAGE = "runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04"

BASE_CKPTS_REL = [
    "results/runpod_wave9/w9_asap7_k5_s101.npz",
    "results/runpod_wave9/w9_asap7_k3_s404.npz",
    "results/runpod_wave9/w9_asap7_k5_aff_s202.npz",
    "results/runpod_wave9/w9_asap7_k7_s303.npz",
    "results/runpod_wave7/w8_asap7_lenet32_224_trunk.npz",
    "results/runpod_wave10/w10_asap7_boost1_k5.npz",
    "results/runpod_wave10/w10_asap7_boost1_k3.npz",
]

R2_BASE_CKPTS_REL = [
    "results/runpod_wave10/w10_asap7_boost1_k5.npz",
    "results/runpod_wave10/w10_asap7_boost1_k3.npz",
    "results/runpod_wave9/w9_asap7_k5_aff_s202.npz",
]

GPU_PRIORITY_5090_FIRST = [
    ("NVIDIA GeForce RTX 5090", "SECURE"),
    ("NVIDIA GeForce RTX 4090", "SECURE"),
    ("NVIDIA RTX 6000 Ada Generation", "SECURE"),
    ("NVIDIA L40S", "SECURE"),
]

POD_PREF: dict[str, list[tuple[str, str]]] = {
    "w10_asap7_boost1_k5": GPU_PRIORITY_5090_FIRST,
    "w10_asap7_boost1_k3": GPU_PRIORITY_5090_FIRST,
    "w10_asap7_boost2_k7": GPU_PRIORITY_5090_FIRST,
}


def _make_job(
    name: str,
    arch: str,
    seed: int,
    gamma: float,
    boost_mix: float,
    max_ratio: float,
    extra_flags: str = "",
    base_ckpts: list[str] | None = None,
    base_weights: str = "",
    warmup_steps: int = 250,
    stage_c_steps: int = 1300,
) -> str:
    base_str = " ".join(base_ckpts if base_ckpts is not None else BASE_CKPTS_REL[:5])
    bw_flag = f"--boost-base-weights {base_weights}" if base_weights else ""
    return rf"""#!/usr/bin/env bash
set -euo pipefail
export PATH=/usr/local/cuda/bin:/usr/local/nvidia/bin:$PATH
cd /workspace/transistor
echo "=== [WAVE 10 ANALOG ADABOOST: {name} | ASAP7 / {arch} | seed={seed} | gamma={gamma} mix={boost_mix} maxR={max_ratio}] ==="
python3 -u exp_conv2_learning.py \
  --tech asap7 --arch {arch} --mode both \
  --use-fisher-lda --skip-baseline-probe \
  --boost-base-ckpts {base_str} {bw_flag} \
  --boost-gamma {gamma} --boost-mix {boost_mix} --boost-max-ratio {max_ratio} \
  --seed {seed} --pool-mult 10 \
  --stage-a-steps 90 \
  --warmup-steps {warmup_steps} \
  --idea2-sweeps 2 --idea2-block-ch 16 --idea2-steps-per-blk 14 --idea2-pairs 128 --idea2-per-class 8 \
  --stage-c-steps {stage_c_steps} --stage-c-pairs 1024 --stage-c-per-class 20 \
  --stage-c-lr 0.055 --stage-c-sigma 0.085 --stage-c-kpvt 2 \
  --test-corners 20 \
  {extra_flags} \
  --out-tag {name}

touch /workspace/transistor/ALL_DONE
echo "POD_COMPLETE_{name}"
"""


POD_JOBS: dict[str, str] = {
    "w10_asap7_boost1_k5": _make_job("w10_asap7_boost1_k5", "lenet32_224", 505, 4.0, 0.75, 60.0, ""),
    "w10_asap7_boost1_k3": _make_job("w10_asap7_boost1_k3", "lenet32_224_k3", 606, 5.0, 0.80, 100.0, "--affine-aug"),
    "w10_asap7_boost2_k7": _make_job(
        "w10_asap7_boost2_k7", "lenet32_224_k7", 808, 4.0, 0.75, 60.0, "",
        base_ckpts=R2_BASE_CKPTS_REL, base_weights="1.0 1.0 0.5",
        warmup_steps=200, stage_c_steps=900,
    ),
}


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
    mutation = """
    mutation($input: PodFindAndDeployOnDemandInput!) {
      podFindAndDeployOnDemand(input: $input) {
        id name costPerHr machine { gpuDisplayName }
      }
    }
    """
    last_err = None
    for gpu_id, cloud_type in POD_PREF[name]:
        try:
            inp = {
                "cloudType": cloud_type,
                "gpuCount": 1,
                "volumeInGb": 25,
                "containerDiskInGb": 25,
                "minVcpuCount": 4,
                "minMemoryInGb": 24,
                "gpuTypeId": gpu_id,
                "name": name,
                "imageName": IMAGE,
                "dockerArgs": "",
                "ports": "22/tcp",
                "volumeMountPath": "/workspace",
                "env": [{"key": "PUBLIC_KEY", "value": pubkey}],
            }
            data = gql(mutation, {"input": inp})
            pod = data["podFindAndDeployOnDemand"]
            print(
                f"  [DEPLOYED] {name} -> {pod['id']} | {pod.get('machine', {}).get('gpuDisplayName', gpu_id)} ({cloud_type}) @ ${pod['costPerHr']:.2f}/hr",
                flush=True,
            )
            return pod
        except Exception as e:
            last_err = e
            print(f"  [SKIP] {name} on {gpu_id} ({cloud_type}): {str(e)[:120]}", flush=True)
    raise RuntimeError(f"Could not deploy {name}: {last_err}")


def get_pod_ssh(pod_id: str) -> tuple[str, int] | None:
    q = """
    query($id: String!) {
      pod(input: { podId: $id }) {
        id desiredStatus
        runtime { ports { ip isIpPublic privatePort publicPort type } }
      }
    }
    """
    p = gql(q, {"id": pod_id})["pod"]
    if not p or not p.get("runtime") or not p["runtime"].get("ports"):
        return None
    for prt in p["runtime"]["ports"]:
        if prt.get("privatePort") == 22 and prt.get("isIpPublic"):
            return prt["ip"], int(prt["publicPort"])
    return None


def terminate_pod(pod_id: str) -> None:
    m = "mutation($id: String!) { podTerminate(input: { podId: $id }) }"
    gql(m, {"id": pod_id})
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


def scp_to(ip: str, port: int, local_path: str, remote_path: str, timeout: int = 180) -> None:
    subprocess.run(
        [
            "scp", "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
            "-i", os.path.expanduser("~/.ssh/id_ed25519"),
            "-P", str(port), local_path, f"root@{ip}:{remote_path}",
        ],
        check=True, timeout=timeout,
    )


def scp_from(ip: str, port: int, remote_path: str, local_path: str, timeout: int = 300) -> None:
    subprocess.run(
        [
            "scp", "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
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
            "sim", "evo", "tasks",
            "run_sota_mnist.py", "run_hybrid_compact.py", "run_signoff_mc.py",
            "exp_conv2_learning.py", "eval_sum_ensemble.py",
            *BASE_CKPTS_REL,
        ],
        check=True,
    )


def launch_wave10(pod_names: list[str]) -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    pubkey = open(os.path.expanduser("~/.ssh/id_ed25519.pub")).read().strip()
    payload = "/tmp/transistor_wave10_code.tar.gz"
    build_code_payload(payload)
    print(f"[WAVE10] Built payload {payload} ({os.path.getsize(payload)/1e6:.2f} MB, incl. 5 ASAP7 base ckpts)", flush=True)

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
                scp_to(ip, port, payload, "/workspace/code_w10.tar.gz")
                job_local = f"/tmp/job_{name}.sh"
                with open(job_local, "w") as jf:
                    jf.write(POD_JOBS[name])
                scp_to(ip, port, job_local, "/workspace/transistor/run_job.sh")

                setup_cmd = (
                    "set -e; export PATH=/usr/local/cuda/bin:/usr/local/nvidia/bin:$PATH; "
                    "cd /workspace/transistor; "
                    "tar --no-same-owner --no-same-permissions -xzf /workspace/code_w10.tar.gz -C /workspace/transistor; "
                    "if [ ! -f data/mnist.npz ]; then "
                    "  curl -fsSL https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz -o data/mnist.npz; "
                    "fi; "
                    "CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d '.'); "
                    "echo \"Compiling libekv.so + libcuda_conv.so for sm_${CC}...\"; "
                    "gcc -O3 -fopenmp -shared -fPIC sim/c_ekv.c -o sim/libekv.so -lm; "
                    "nvcc -O3 --use_fast_math -std=c++17 -arch=sm_${CC} --compiler-options -fPIC -shared sim/cuda_conv.cu -o sim/libcuda_conv.so; "
                    "python3 -u -c 'import numpy as np; from sim.cuda_conv_sim import CudaConvNet, CudaConvRunner; "
                    "from sim.ekv import get_pdk, sample_pvt; from run_sota_mnist import ARCH_ZOO; from tasks.mnist import load_mnist; "
                    "ds=load_mnist(28); t=get_pdk(\"asap7\"); n=CudaConvNet.create(\"lenet32_224_k3\",(1,28,28),ARCH_ZOO[\"lenet32_224_k3\"],np.random.default_rng(0),t); "
                    "r=CudaConvRunner(n); o=r.eval_batch(ds.x_test[:16],ds.y_test[:16],sample_pvt(np.random.default_rng(1),1,1,t),pvt_seed=7); "
                    "assert o[\"conv\"][0] > 0.99 and np.isfinite(o[\"ce\"][0]); print(\"WAVE10_CUDA_LIVE_SMOKE_OK conv=%.4f\" % o[\"conv\"][0])'; "
                    "chmod +x /workspace/transistor/run_job.sh; "
                    "nohup bash /workspace/transistor/run_job.sh > /workspace/transistor/run.log 2>&1 < /dev/null & "
                    "echo \"LAUNCHED_PID=$!\""
                )
                r = ssh_cmd(ip, port, setup_cmd, timeout=240)
                print(r.stdout.strip(), flush=True)
                if r.returncode != 0 or "WAVE10_CUDA_LIVE_SMOKE_OK" not in r.stdout:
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
            print("[WAVE10] ALL WAVE 10 PODS FINISHED AND TERMINATED!", flush=True)
            break
        print(f"\n================ [WAVE 10 MONITOR {time.strftime('%H:%M:%S')}] active={len(active)} ================", flush=True)
        for name in active:
            v = state[name]
            ip, port = v["ip"], v["port"]
            try:
                chk = ssh_cmd(
                    ip, port,
                    "DONE=0; [ -f /workspace/transistor/ALL_DONE ] && DONE=1; "
                    "ALIVE=0; pgrep -f '[r]un_job.sh|[e]xp_conv2_learning|[r]un_sota_mnist|[r]un_signoff_mc' >/dev/null && ALIVE=1; "
                    "NC=$(ls /workspace/transistor/results/w10_* 2>/dev/null | wc -l); "
                    "echo \"STATE alive=$ALIVE done=$DONE ckpts=$NC\"; "
                    "tail -n 6 /workspace/transistor/run.log 2>/dev/null || true",
                    timeout=30,
                )
                out = chk.stdout.strip()
                print(f"--- {name} ({v['gpu']}, ${v['cost_per_hr']:.2f}/hr) ---\n{out}", flush=True)
                if "done=1" in out:
                    print(f"[{name}] DONE! Downloading all w10 results & terminating pod {v['id']}...", flush=True)
                    ssh_cmd(
                        ip, port,
                        "tar -czf /workspace/pod_results.tar.gz -C /workspace/transistor/results $(cd /workspace/transistor/results && ls w10_*) && "
                        "cp /workspace/transistor/run.log /workspace/pod_run.log",
                        timeout=150,
                    )
                    scp_from(ip, port, "/workspace/pod_results.tar.gz", os.path.join(OUT_DIR, f"{name}_results.tar.gz"))
                    scp_from(ip, port, "/workspace/pod_run.log", os.path.join(OUT_DIR, f"{name}_run.log"))
                    subprocess.run(["tar", "-xzf", os.path.join(OUT_DIR, f"{name}_results.tar.gz"), "-C", OUT_DIR], check=True)
                    terminate_pod(v["id"])
                    v["status"] = "DONE_TERMINATED"
                    json.dump(state, open(STATE_PATH, "w"), indent=2)
                elif "alive=0" in out and "done=0" in out:
                    print(f"[{name}] CRASHED/STOPPED EARLY! Downloading logs & terminating pod {v['id']}...", flush=True)
                    try:
                        scp_from(ip, port, "/workspace/transistor/run.log", os.path.join(OUT_DIR, f"{name}_crash.log"))
                    except Exception:
                        pass
                    terminate_pod(v["id"])
                    v["status"] = "CRASHED_TERMINATED"
                    json.dump(state, open(STATE_PATH, "w"), indent=2)
            except Exception as e:
                print(f"  [{name}] monitor err: {str(e)[:120]}", flush=True)
        still = [n for n, v in json.load(open(STATE_PATH)).items() if v.get("status") == "RUNNING"]
        if not still:
            print("[WAVE10] ALL WAVE 10 PODS FINISHED AND TERMINATED!", flush=True)
            break
        time.sleep(poll_sec)


def print_status() -> None:
    d = gql("query { myself { clientBalance currentSpendPerHr pods { id name desiredStatus costPerHr } } }")["myself"]
    print(f"RunPod Balance: ${d['clientBalance']:.2f} | Current Burn: ${d['currentSpendPerHr']:.2f}/hr | Active pods: {len(d['pods'])}")
    for p in d["pods"]:
        print(f"  - {p['name']} ({p['id']}): {p['desiredStatus']} @ ${p['costPerHr']:.2f}/hr")


def kill_all() -> None:
    if not os.path.exists(STATE_PATH):
        print("No wave10 state file.")
        return
    state = json.load(open(STATE_PATH))
    for name, v in state.items():
        if v.get("status") in ("RUNNING", "PROVISIONING"):
            try:
                terminate_pod(v["id"])
            except Exception as e:
                print(f"  [{name}] terminate err: {e}")
            v["status"] = "KILLED"
    json.dump(state, open(STATE_PATH, "w"), indent=2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["launch", "monitor", "status", "kill-all"])
    ap.add_argument("--pods", nargs="*", default=list(POD_JOBS.keys()))
    ap.add_argument("--poll-sec", type=int, default=120)
    args = ap.parse_args()
    if args.cmd == "launch":
        launch_wave10(args.pods)
    elif args.cmd == "monitor":
        monitor_and_collect(args.poll_sec)
    elif args.cmd == "status":
        print_status()
    elif args.cmd == "kill-all":
        kill_all()


if __name__ == "__main__":
    main()
