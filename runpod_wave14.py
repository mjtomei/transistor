#!/usr/bin/env python3
"""Wave 14 RunPod 4x GPU — Break 99.0% on ASAP7 (7nm) & Push Native 65nm PTM65 Past 98.75%!

Zero backprop, zero inter-layer ADCs, zero clock, zero calibration, full 2D wires + Pelgrom mismatch!
Combines our 3 strongest verified discoveries (Direct Residual-KCL ES + Affine Aug + Multi-Scale High-Res):
  1. w14_asap7_res2_k3_6x6 : NEW lenet32_224_k3_6x6 (8,064 Pool2, ZERO dropped borders!), Affine, res_beta=0.65 on 98.78% bus
  2. w14_asap7_res2_c2k4   : NEW lenet16_224_c2k4 (WIDE 4x4 Conv2 stroke junctions, fan_in=256!), Affine, res_beta=0.65 on 98.78% bus
  3. w14_asap7_res2_k5_aff : lenet32_224 (5x5 Conv1 + Affine Aug), surgical res_beta=0.70 error-canceller on 98.78% bus
  4. w14_ptm65_res_k3      : Native 65nm PTM65 3x3 Affine Direct Residual-KCL (res_beta=0.60) on 98.61% 65nm bus!
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
import urllib.request

WORKDIR = "/home/matt/transistor"
STATE_PATH = os.path.join(WORKDIR, "results", "runpod_wave14_state.json")
OUT_DIR = os.path.join(WORKDIR, "results", "runpod_wave14")
IMAGE = "runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04"

ASAP7_BASE_4 = [
    "results/runpod_wave10/w10_asap7_boost1_k3.npz",
    "results/runpod_wave10/w10_asap7_boost1_k5.npz",
    "results/runpod_wave13/w13_asap7_res_k3.npz",
    "results/runpod_wave10/w10_asap7_boost2_k7.npz",
]
ASAP7_W4 = "1.00 0.77 0.70 0.50"

PTM65_BASE_4 = [
    "results/runpod_wave11/w11_ptm65_boost1_k5.npz",
    "results/runpod_wave13/w13_ptm65_res_k5.npz",
    "results/runpod_wave12/w12_ptm65_boost2_k5_aff.npz",
    "results/runpod_wave12/w12_ptm65_boost1_k3.npz",
]
PTM65_W4 = "1.00 0.61 0.37 0.25"

POD_CKPTS: dict[str, list[str]] = {
    "w14_asap7_res2_k3_6x6": ASAP7_BASE_4,
    "w14_asap7_res2_c2k4": ASAP7_BASE_4,
    "w14_asap7_res2_k5_aff": ASAP7_BASE_4,
    "w14_ptm65_res_k3": PTM65_BASE_4,
}

GPU_PRIORITY = [
    ("NVIDIA GeForce RTX 5090", "SECURE"),
    ("NVIDIA GeForce RTX 4090", "SECURE"),
    ("NVIDIA GeForce RTX 4090", "COMMUNITY"),
    ("NVIDIA RTX PRO 6000 Blackwell Server Edition", "COMMUNITY"),
    ("NVIDIA RTX PRO 4500 Blackwell", "SECURE"),
    ("NVIDIA L40S", "SECURE"),
]

POD_NAMES = list(POD_CKPTS.keys())

_A7_STR = " ".join(ASAP7_BASE_4)
_P65_STR = " ".join(PTM65_BASE_4)

POD_JOBS: dict[str, str] = {
    "w14_asap7_res2_k3_6x6": rf"""#!/usr/bin/env bash
set -euo pipefail
export PATH=/usr/local/cuda/bin:/usr/local/nvidia/bin:$PATH
cd /workspace/transistor
echo "=== [WAVE 14 POD 1: ASAP7 7nm lenet32_224_k3_6x6 (8064 Pool2!) Affine Direct Residual-KCL beta=0.65] ==="
python3 -u exp_conv2_learning.py \
  --tech asap7 --arch lenet32_224_k3_6x6 --mode both \
  --use-fisher-lda --affine-aug --skip-baseline-probe \
  --boost-base-ckpts {_A7_STR} --boost-base-weights {ASAP7_W4} \
  --boost-gamma 4.5 --boost-mix 0.80 --boost-max-ratio 80.0 \
  --res-beta 0.65 \
  --seed 14036 --pool-mult 10 \
  --stage-a-steps 90 --warmup-steps 220 \
  --idea2-sweeps 2 --idea2-block-ch 16 --idea2-steps-per-blk 14 --idea2-pairs 128 --idea2-per-class 8 \
  --stage-c-steps 1300 --stage-c-pairs 1024 --stage-c-per-class 20 \
  --stage-c-lr 0.055 --stage-c-sigma 0.085 --stage-c-kpvt 2 \
  --test-corners 20 \
  --out-tag w14_asap7_res2_k3_6x6

touch /workspace/transistor/ALL_DONE
echo "POD_COMPLETE_w14_asap7_res2_k3_6x6"
""",

    "w14_asap7_res2_c2k4": rf"""#!/usr/bin/env bash
set -euo pipefail
export PATH=/usr/local/cuda/bin:/usr/local/nvidia/bin:$PATH
cd /workspace/transistor
echo "=== [WAVE 14 POD 2: ASAP7 7nm lenet16_224_c2k4 (WIDE 4x4 Conv2!) Affine Direct Residual-KCL beta=0.65] ==="
python3 -u exp_conv2_learning.py \
  --tech asap7 --arch lenet16_224_c2k4 --mode both \
  --use-fisher-lda --affine-aug --skip-baseline-probe \
  --boost-base-ckpts {_A7_STR} --boost-base-weights {ASAP7_W4} \
  --boost-gamma 4.5 --boost-mix 0.80 --boost-max-ratio 80.0 \
  --res-beta 0.65 \
  --seed 14044 --pool-mult 10 \
  --stage-a-steps 90 --warmup-steps 220 \
  --idea2-sweeps 2 --idea2-block-ch 16 --idea2-steps-per-blk 14 --idea2-pairs 128 --idea2-per-class 8 \
  --stage-c-steps 1300 --stage-c-pairs 1024 --stage-c-per-class 20 \
  --stage-c-lr 0.055 --stage-c-sigma 0.085 --stage-c-kpvt 2 \
  --test-corners 20 \
  --out-tag w14_asap7_res2_c2k4

touch /workspace/transistor/ALL_DONE
echo "POD_COMPLETE_w14_asap7_res2_c2k4"
""",

    "w14_asap7_res2_k5_aff": rf"""#!/usr/bin/env bash
set -euo pipefail
export PATH=/usr/local/cuda/bin:/usr/local/nvidia/bin:$PATH
cd /workspace/transistor
echo "=== [WAVE 14 POD 3: ASAP7 7nm lenet32_224 (5x5 Affine) Surgical Direct Residual-KCL beta=0.70] ==="
python3 -u exp_conv2_learning.py \
  --tech asap7 --arch lenet32_224 --mode both \
  --use-fisher-lda --affine-aug --skip-baseline-probe \
  --boost-base-ckpts {_A7_STR} --boost-base-weights {ASAP7_W4} \
  --boost-gamma 5.0 --boost-mix 0.80 --boost-max-ratio 90.0 \
  --res-beta 0.70 \
  --seed 14055 --pool-mult 10 \
  --stage-a-steps 90 --warmup-steps 220 \
  --idea2-sweeps 2 --idea2-block-ch 16 --idea2-steps-per-blk 14 --idea2-pairs 128 --idea2-per-class 8 \
  --stage-c-steps 1300 --stage-c-pairs 1024 --stage-c-per-class 20 \
  --stage-c-lr 0.055 --stage-c-sigma 0.085 --stage-c-kpvt 2 \
  --test-corners 20 \
  --out-tag w14_asap7_res2_k5_aff

touch /workspace/transistor/ALL_DONE
echo "POD_COMPLETE_w14_asap7_res2_k5_aff"
""",

    "w14_ptm65_res_k3": rf"""#!/usr/bin/env bash
set -euo pipefail
export PATH=/usr/local/cuda/bin:/usr/local/nvidia/bin:$PATH
cd /workspace/transistor
echo "=== [WAVE 14 POD 4: Native 65nm PTM65 lenet32_224_k3 Affine Direct Residual-KCL beta=0.60] ==="
python3 -u exp_conv2_learning.py \
  --tech ptm65 --arch lenet32_224_k3 --mode both \
  --use-fisher-lda --affine-aug --skip-baseline-probe \
  --boost-base-ckpts {_P65_STR} --boost-base-weights {PTM65_W4} \
  --boost-gamma 4.5 --boost-mix 0.80 --boost-max-ratio 80.0 \
  --res-beta 0.60 \
  --seed 14065 --pool-mult 10 \
  --stage-a-steps 90 --warmup-steps 220 \
  --idea2-sweeps 2 --idea2-block-ch 16 --idea2-steps-per-blk 14 --idea2-pairs 128 --idea2-per-class 8 \
  --stage-c-steps 1300 --stage-c-pairs 1024 --stage-c-per-class 20 \
  --stage-c-lr 0.055 --stage-c-sigma 0.085 --stage-c-kpvt 2 \
  --test-corners 20 \
  --out-tag w14_ptm65_res_k3

touch /workspace/transistor/ALL_DONE
echo "POD_COMPLETE_w14_ptm65_res_k3"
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
    cdir = f"/tmp/w14_chk_{port}"
    subprocess.run(f"rm -rf {cdir} && mkdir -p {cdir} && split -b 1500k {local_tar} {cdir}/p_", shell=True, check=True)
    ssh_cmd(ip, port, "rm -rf /workspace/chunks && mkdir -p /workspace/chunks", timeout=30)
    for fn in sorted(os.listdir(cdir)):
        subprocess.run(
            [
                "scp", "-O", "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
                "-o", "ServerAliveInterval=15", "-i", os.path.expanduser("~/.ssh/id_ed25519"),
                "-P", str(port), os.path.join(cdir, fn), f"root@{ip}:/workspace/chunks/{fn}",
            ],
            check=True, timeout=180,
        )
    r = ssh_cmd(ip, port, f"cat /workspace/chunks/p_* > {remote_tar} && rm -rf /workspace/chunks", timeout=60)
    assert r.returncode == 0, f"cat failed: {r.stderr}"


def scp_from(ip: str, port: int, remote_path: str, local_path: str, timeout: int = 300) -> None:
    subprocess.run(
        [
            "scp", "-O", "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
            "-o", "ServerAliveInterval=15", "-i", os.path.expanduser("~/.ssh/id_ed25519"),
            "-P", str(port), f"root@{ip}:{remote_path}", local_path,
        ],
        check=True, timeout=timeout,
    )


def build_pod_payload(name: str) -> str:
    tar_path = f"/tmp/transistor_w14_{name}.tar.gz"
    subprocess.run(
        [
            "tar", "-C", WORKDIR,
            "--exclude=sim/lib*.so", "--exclude=__pycache__", "--exclude=*.pyc",
            "-czf", tar_path,
            "sim", "evo", "tasks",
            "run_sota_mnist.py", "exp_conv2_learning.py",
            *POD_CKPTS[name],
        ],
        check=True,
    )
    return tar_path


def launch_wave14(pod_names: list[str]) -> None:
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
                scp_chunked(ip, port, tar_local, "/workspace/code_w14.tar.gz")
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
                    "tar --no-same-owner --no-same-permissions -xzf /workspace/code_w14.tar.gz -C /workspace/transistor; "
                    "[ -f data/mnist.npz ] || curl -fsSL https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz -o data/mnist.npz; "
                    "CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d '.'); "
                    "gcc -O3 -fopenmp -shared -fPIC sim/c_ekv.c -o sim/libekv.so -lm; "
                    "nvcc -O3 --use_fast_math -std=c++17 -arch=sm_${CC} --compiler-options -fPIC -shared sim/cuda_conv.cu -o sim/libcuda_conv.so; "
                    "python3 -u - << 'PY'\n"
                    "import numpy as np\n"
                    "from sim.cuda_conv_sim import CudaConvNet, CudaConvRunner\n"
                    "from sim.ekv import get_pdk, sample_pvt\n"
                    "from run_sota_mnist import ARCH_ZOO\n"
                    "from tasks.mnist import load_mnist\n"
                    "ds = load_mnist(28); t = get_pdk('asap7')\n"
                    "for arch in ('lenet32_224_k3_6x6', 'lenet16_224_c2k4'):\n"
                    "    n = CudaConvNet.create(arch, (1, 28, 28), ARCH_ZOO[arch], np.random.default_rng(0), t)\n"
                    "    r = CudaConvRunner(n)\n"
                    "    o = r.eval_batch(ds.x_test[:16], ds.y_test[:16], sample_pvt(np.random.default_rng(1), 1, 1, t), pvt_seed=7)\n"
                    "    assert o['conv'][0] > 0.99 and np.isfinite(o['ce'][0])\n"
                    "    r.close()\n"
                    "print('WAVE14_ARCH_SMOKE_OK')\n"
                    "PY\n"
                    "chmod +x /workspace/transistor/run_job.sh; "
                    "nohup bash /workspace/transistor/run_job.sh > /workspace/transistor/run.log 2>&1 < /dev/null & "
                    "echo LAUNCHED_PID=$!"
                )
                r = ssh_cmd(ip, port, setup_cmd, timeout=240)
                print(r.stdout.strip(), flush=True)
                if r.returncode != 0 or "WAVE14_ARCH_SMOKE_OK" not in r.stdout:
                    print(f"[{name}] SETUP/SMOKE FAILED! Terminating bad pod! stderr={r.stderr}", flush=True)
                    terminate_pod(info["id"])
                    info["status"] = "SMOKE_FAILED_TERMINATED"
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
            print("[WAVE14] ALL WAVE 14 PODS FINISHED AND TERMINATED!", flush=True)
            break
        print(f"\n================ [WAVE 14 MONITOR {time.strftime('%H:%M:%S')}] active={len(active)} ================", flush=True)
        for name in active:
            v = state[name]
            ip, port = v["ip"], v["port"]
            try:
                chk = ssh_cmd(
                    ip, port,
                    "DONE=0; [ -f /workspace/transistor/ALL_DONE ] && DONE=1; "
                    "ALIVE=0; pgrep -f '[r]un_job.sh|[e]xp_conv2_learning' >/dev/null && ALIVE=1; "
                    "NC=$(ls /workspace/transistor/results/w14_* 2>/dev/null | wc -l); "
                    "echo \"STATE alive=$ALIVE done=$DONE ckpts=$NC\"; "
                    "tail -n 6 /workspace/transistor/run.log 2>/dev/null || true",
                    timeout=30,
                )
                out = chk.stdout.strip()
                print(f"--- {name} ({v['gpu']}, ${v['cost_per_hr']:.2f}/hr) ---\n{out}", flush=True)
                if "done=1" in out:
                    print(f"[{name}] DONE! Downloading all w14 results & terminating pod {v['id']}...", flush=True)
                    ssh_cmd(
                        ip, port,
                        "tar -czf /workspace/pod_results.tar.gz -C /workspace/transistor/results $(cd /workspace/transistor/results && ls w14_*) && "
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
            print("[WAVE14] ALL WAVE 14 PODS FINISHED AND TERMINATED!", flush=True)
            break
        time.sleep(poll_sec)


def print_status() -> None:
    d = gql("query { myself { clientBalance currentSpendPerHr pods { id name desiredStatus costPerHr } } }")["myself"]
    print(f"RunPod Balance: ${d['clientBalance']:.2f} | Current Burn: ${d['currentSpendPerHr']:.2f}/hr | Active pods: {len(d['pods'])}")
    for p in d["pods"]:
        print(f"  - {p['name']} ({p['id']}): {p['desiredStatus']} @ ${p['costPerHr']:.2f}/hr")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["launch", "monitor", "status"])
    ap.add_argument("--pods", nargs="*", default=POD_NAMES)
    ap.add_argument("--poll-sec", type=int, default=180)
    args = ap.parse_args()
    if args.cmd == "launch":
        launch_wave14(args.pods)
    elif args.cmd == "monitor":
        monitor_and_collect(args.poll_sec)
    elif args.cmd == "status":
        print_status()


if __name__ == "__main__":
    main()
