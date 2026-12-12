#!/usr/bin/env python3
"""Wave 15 EDP Push (3x GPU, ~$6-7 total from existing $12.43 RunPod balance):
  1. edp_ptm65_boost1_k3_v115 : Native 65nm PTM65 Stage-2 AdaBoost (lenet32_224_k3 @ 1.15V, w_e=0.22, w_d=0.12)
  2. edp_asap7_boost1_k3_v055 : 7nm ASAP7 Stage-2 AdaBoost (lenet32_224_k3 @ 0.55V, w_e=0.25, w_d=0.12)
  3. edp_ptm65_lenet16_64_v115: Native 65nm compact Stage-1 Gate (lenet16_64 @ 1.15V, w_e=0.30, w_d=0.15)
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
import urllib.request

WORKDIR = "/home/matt/transistor"
STATE_PATH = os.path.join(WORKDIR, "results", "runpod_wave15_edp_state.json")
OUT_DIR = os.path.join(WORKDIR, "results", "runpod_wave15_edp")
IMAGE = "runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04"

POD_CKPTS: dict[str, list[str]] = {
    "edp_ptm65_boost1_k3_v115": ["results/runpod_wave11/w11_ptm65_base_k5.npz"],
    "edp_asap7_boost1_k3_v055": ["results/runpod_wave9/w9_asap7_k5_s101.npz"],
    "edp_ptm65_lenet16_64_v115": [],
}

GPU_PRIORITY = [
    ("NVIDIA GeForce RTX 5090", "SECURE"),
    ("NVIDIA GeForce RTX 5090", "COMMUNITY"),
    ("NVIDIA GeForce RTX 4090", "SECURE"),
    ("NVIDIA GeForce RTX 4090", "COMMUNITY"),
    ("NVIDIA GeForce RTX 5080", "COMMUNITY"),
    ("NVIDIA RTX 6000 Ada Generation", "SECURE"),
    ("NVIDIA L40S", "SECURE"),
    ("NVIDIA L40S", "COMMUNITY"),
    ("NVIDIA L40", "SECURE"),
    ("NVIDIA RTX PRO 5000 Blackwell", "SECURE"),
    ("NVIDIA RTX PRO 4500 Blackwell", "SECURE"),
]

POD_NAMES = list(POD_CKPTS.keys())

POD_JOBS: dict[str, str] = {
    "edp_ptm65_boost1_k3_v115": r"""#!/usr/bin/env bash
set -euo pipefail
export PATH=/usr/local/cuda/bin:/usr/local/nvidia/bin:$PATH
cd /workspace/transistor
echo "=== [WAVE 15 EDP POD 1: Native 65nm PTM65 Stage-2 Boost1 k3 @ 1.15V (w_e=0.22, w_d=0.12)] ==="
python3 -u exp_conv2_learning.py \
  --tech ptm65 --vdd 1.15 --arch lenet32_224_k3 --mode both \
  --use-fisher-lda --affine-aug --skip-baseline-probe \
  --boost-base-ckpts results/runpod_wave11/w11_ptm65_base_k5.npz \
  --boost-gamma 4.0 --boost-mix 0.75 --boost-max-ratio 60.0 \
  --joint-hidden-es --energy-weight 0.22 --delay-weight 0.12 \
  --seed 15065 --pool-mult 10 \
  --stage-a-steps 120 --warmup-steps 200 \
  --idea2-sweeps 2 --idea2-block-ch 16 --idea2-steps-per-blk 14 --idea2-pairs 128 --idea2-per-class 8 \
  --stage-c-steps 1100 --stage-c-pairs 1024 --stage-c-per-class 20 \
  --stage-c-lr 0.055 --stage-c-sigma 0.085 --stage-c-kpvt 2 \
  --test-corners 10 \
  --out-tag edp_ptm65_boost1_k3_v115
touch /workspace/transistor/ALL_DONE
echo "POD_COMPLETE_edp_ptm65_boost1_k3_v115"
""",

    "edp_asap7_boost1_k3_v055": r"""#!/usr/bin/env bash
set -euo pipefail
export PATH=/usr/local/cuda/bin:/usr/local/nvidia/bin:$PATH
cd /workspace/transistor
echo "=== [WAVE 15 EDP POD 2: 7nm ASAP7 Stage-2 Boost1 k3 @ 0.55V (w_e=0.25, w_d=0.12)] ==="
python3 -u exp_conv2_learning.py \
  --tech asap7 --vdd 0.55 --arch lenet32_224_k3 --mode both \
  --use-fisher-lda --affine-aug --skip-baseline-probe \
  --boost-base-ckpts results/runpod_wave9/w9_asap7_k5_s101.npz \
  --boost-gamma 4.0 --boost-mix 0.75 --boost-max-ratio 60.0 \
  --joint-hidden-es --energy-weight 0.25 --delay-weight 0.12 \
  --seed 15055 --pool-mult 10 \
  --stage-a-steps 120 --warmup-steps 200 \
  --idea2-sweeps 2 --idea2-block-ch 16 --idea2-steps-per-blk 14 --idea2-pairs 128 --idea2-per-class 8 \
  --stage-c-steps 1100 --stage-c-pairs 1024 --stage-c-per-class 20 \
  --stage-c-lr 0.055 --stage-c-sigma 0.085 --stage-c-kpvt 2 \
  --test-corners 10 \
  --out-tag edp_asap7_boost1_k3_v055
touch /workspace/transistor/ALL_DONE
echo "POD_COMPLETE_edp_asap7_boost1_k3_v055"
""",

    "edp_ptm65_lenet16_64_v115": r"""#!/usr/bin/env bash
set -euo pipefail
export PATH=/usr/local/cuda/bin:/usr/local/nvidia/bin:$PATH
cd /workspace/transistor
echo "=== [WAVE 15 EDP POD 3: Native 65nm PTM65 Compact Stage-1 Gate lenet16_64 @ 1.15V (w_e=0.30, w_d=0.15)] ==="
python3 -u exp_conv2_learning.py \
  --tech ptm65 --vdd 1.15 --arch lenet16_64 --mode both \
  --use-fisher-lda --affine-aug --skip-baseline-probe \
  --joint-hidden-es --energy-weight 0.30 --delay-weight 0.15 \
  --seed 15064 --pool-mult 10 \
  --stage-a-steps 160 --warmup-steps 160 \
  --idea2-sweeps 2 --idea2-block-ch 16 --idea2-steps-per-blk 14 --idea2-pairs 128 --idea2-per-class 8 \
  --stage-c-steps 1000 --stage-c-pairs 512 --stage-c-per-class 16 \
  --stage-c-lr 0.055 --stage-c-sigma 0.085 --stage-c-kpvt 2 \
  --test-corners 10 \
  --out-tag edp_ptm65_lenet16_64_v115
touch /workspace/transistor/ALL_DONE
echo "POD_COMPLETE_edp_ptm65_lenet16_64_v115"
""",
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
    cdir = f"/tmp/w15_chk_{port}"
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


def build_pod_payload(name: str) -> str:
    tar_path = f"/tmp/transistor_w15_{name}.tar.gz"
    subprocess.run(
        [
            "tar", "-C", WORKDIR,
            "--exclude=sim/lib*.so", "--exclude=__pycache__", "--exclude=*.pyc",
            "-czf", tar_path,
            "sim", "evo", "tasks",
            "run_sota_mnist.py", "exp_conv2_learning.py", "eval_single_trunk_cache.py",
            *POD_CKPTS[name],
        ],
        check=True,
    )
    return tar_path


def launch_wave15(pod_names: list[str]) -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    pubkey = open(os.path.expanduser("~/.ssh/id_ed25519.pub")).read().strip()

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
                tar_local = build_pod_payload(name)
                scp_chunked(ip, port, tar_local, "/workspace/code_w15.tar.gz")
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
                    "tar --no-same-owner --no-same-permissions -xzf /workspace/code_w15.tar.gz -C /workspace/transistor; "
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
            print("[WAVE15_EDP] ALL WAVE 15 EDP PODS FINISHED AND TERMINATED!", flush=True)
            break
        print(f"\n================ [WAVE 15 EDP MONITOR {time.strftime('%H:%M:%S')}] active={len(active)} ================", flush=True)
        for name in active:
            v = state[name]
            ip, port = v["ip"], v["port"]
            try:
                chk = ssh_cmd(
                    ip, port,
                    "DONE=0; [ -f /workspace/transistor/ALL_DONE ] && DONE=1; "
                    "ALIVE=0; pgrep -f '[r]un_job.sh|[e]xp_conv2_learning' >/dev/null && ALIVE=1; "
                    "NC=$(ls /workspace/transistor/results/edp_* 2>/dev/null | wc -l); "
                    "echo \"STATE alive=$ALIVE done=$DONE ckpts=$NC\"; "
                    "tail -n 6 /workspace/transistor/run.log 2>/dev/null || true",
                    timeout=30,
                )
                out = chk.stdout.strip()
                print(f"--- {name} ({v['gpu']}, ${v['cost_per_hr']:.2f}/hr) ---\n{out}", flush=True)
                if "done=1" in out:
                    print(f"[{name}] DONE! Running exact TT+10-PVT cache eval, downloading & terminating pod {v['id']}...", flush=True)
                    ev = ssh_cmd(
                        ip, port,
                        f"cd /workspace/transistor && python3 -u eval_single_trunk_cache.py results/{name}.npz --out results/eval_cache_{name}.npz --n-pvt 10 && "
                        "tar -czf /workspace/pod_results.tar.gz -C /workspace/transistor/results $(cd /workspace/transistor/results && ls edp_* eval_cache_*) && "
                        "cp /workspace/transistor/run.log /workspace/pod_run.log",
                        timeout=300,
                    )
                    print(ev.stdout.strip(), flush=True)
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
            print("[WAVE15_EDP] ALL WAVE 15 EDP PODS FINISHED AND TERMINATED!", flush=True)
            break
        time.sleep(poll_sec)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["launch", "monitor"])
    ap.add_argument("--pods", nargs="+", default=POD_NAMES)
    ap.add_argument("--poll-sec", type=int, default=180)
    args = ap.parse_args()
    if args.action == "launch":
        launch_wave15(args.pods)
    else:
        monitor_and_collect(args.poll_sec)


if __name__ == "__main__":
    main()
