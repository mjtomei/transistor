#!/usr/bin/env python3
"""RunPod 5-GPU Fleet Orchestrator for SOTA Analog CMOS MNIST (LeNet16_96, LeNet24_128, Hybrid, Sub-Vt, 100-Die MC)."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request

WORKDIR = "/home/matt/transistor"
STATE_PATH = os.path.join(WORKDIR, "results", "runpod_fleet_state.json")
OUT_DIR = os.path.join(WORKDIR, "results", "runpod")
IMAGE = "runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04"

# Priority order by scalar FP32 TFLOPS per dollar/hr (all >= 82 TFLOPS FP32!)
GPU_PRIORITY = [
    ("NVIDIA GeForce RTX 5090", "COMMUNITY"),
    ("NVIDIA GeForce RTX 4090", "COMMUNITY"),
    ("NVIDIA RTX 6000 Ada Generation", "COMMUNITY"),
    ("NVIDIA L40S", "COMMUNITY"),
    ("NVIDIA GeForce RTX 4090", "SECURE"),
    ("NVIDIA GeForce RTX 5090", "SECURE"),
    ("NVIDIA RTX PRO 6000 Blackwell Server Edition", "COMMUNITY"),
    ("NVIDIA RTX 6000 Ada Generation", "SECURE"),
    ("NVIDIA L40S", "SECURE"),
]

POD_JOBS: dict[str, str] = {
    "rp_sky130": r"""#!/usr/bin/env bash
set -euo pipefail
cd /workspace/transistor
echo "=== [POD 1: SKY130 LeNet16_96 (pairs=1024, k_pvt=2, shift-aug) + Hybrid + 100-die MC] ==="
python3 -u run_sota_mnist.py \
  --pdk sky130 --arch lenet16_96 \
  --kmeans-conv --pvt-ridge-init 60000 --pvt-ridge-keep 0.75 \
  --per-class-es --freeze-prefix --shift-aug 1 --k-pvt 2 \
  --steps 1200 --pairs 1024 --per-class-batch 16 \
  --lr 0.06 --sigma 0.10 \
  --logit-start 8.0 --logit-end 11.5 \
  --trunk-ew 0.003 --trunk-dw 0.004 \
  --fork-children --vdd-children --vdd-reinit \
  --child-steps 220 \
  --test-corners 20 \
  --save-prefix /workspace/transistor/results/rp_sky130_lenet16_96 \
  --seed 0 --log-every 200

python3 -u run_hybrid_compact.py \
  --ckpt /workspace/transistor/results/rp_sky130_lenet16_96_trunk.npz \
  --pairs 512 --steps 260 --shift-aug 1 --logit-scale 11.5 --test-corners 20 \
  --save-prefix /workspace/transistor/results/rp_sky130_lenet16_96

python3 -u run_signoff_mc.py \
  --ckpts \
    /workspace/transistor/results/rp_sky130_lenet16_96_trunk.npz \
    /workspace/transistor/results/rp_sky130_lenet16_96_hyb_lossless_acc.npz \
    /workspace/transistor/results/rp_sky130_lenet16_96_hyb_bal_2x.npz \
    /workspace/transistor/results/rp_sky130_lenet16_96_hyb_eff_4x.npz \
  --n-mc-full 100 --n-mc-tail 500 --logit-scale 11.5 \
  --out-json /workspace/transistor/results/signoff_sky130_lenet16_96.json
touch /workspace/transistor/ALL_DONE
echo "POD_COMPLETE_rp_sky130"
""",
    "rp_freepdk45": r"""#!/usr/bin/env bash
set -euo pipefail
cd /workspace/transistor
echo "=== [POD 2: FreePDK45 LeNet16_96 (pairs=1024, k_pvt=2, shift-aug) + Hybrid + 100-die MC] ==="
python3 -u run_sota_mnist.py \
  --pdk freepdk45 --arch lenet16_96 \
  --kmeans-conv --pvt-ridge-init 60000 --pvt-ridge-keep 0.75 \
  --per-class-es --freeze-prefix --shift-aug 1 --k-pvt 2 \
  --steps 1200 --pairs 1024 --per-class-batch 16 \
  --lr 0.06 --sigma 0.10 \
  --logit-start 8.0 --logit-end 11.5 \
  --trunk-ew 0.003 --trunk-dw 0.004 \
  --fork-children --vdd-children --vdd-reinit \
  --child-steps 220 \
  --test-corners 20 \
  --save-prefix /workspace/transistor/results/rp_freepdk45_lenet16_96 \
  --seed 0 --log-every 200

python3 -u run_hybrid_compact.py \
  --ckpt /workspace/transistor/results/rp_freepdk45_lenet16_96_trunk.npz \
  --pairs 512 --steps 260 --shift-aug 1 --logit-scale 11.5 --test-corners 20 \
  --save-prefix /workspace/transistor/results/rp_freepdk45_lenet16_96

python3 -u run_signoff_mc.py \
  --ckpts \
    /workspace/transistor/results/rp_freepdk45_lenet16_96_trunk.npz \
    /workspace/transistor/results/rp_freepdk45_lenet16_96_hyb_lossless_acc.npz \
    /workspace/transistor/results/rp_freepdk45_lenet16_96_hyb_bal_2x.npz \
    /workspace/transistor/results/rp_freepdk45_lenet16_96_hyb_eff_4x.npz \
  --n-mc-full 100 --n-mc-tail 500 --logit-scale 11.5 \
  --out-json /workspace/transistor/results/signoff_freepdk45_lenet16_96.json
touch /workspace/transistor/ALL_DONE
echo "POD_COMPLETE_rp_freepdk45"
""",
    "rp_asap7": r"""#!/usr/bin/env bash
set -euo pipefail
cd /workspace/transistor
echo "=== [POD 3: ASAP7 LeNet16_96 (pairs=1024, k_pvt=2, shift-aug) + Hybrid + 100-die MC] ==="
python3 -u run_sota_mnist.py \
  --pdk asap7 --arch lenet16_96 \
  --kmeans-conv --pvt-ridge-init 60000 --pvt-ridge-keep 0.75 \
  --per-class-es --freeze-prefix --shift-aug 1 --k-pvt 2 \
  --steps 1200 --pairs 1024 --per-class-batch 16 \
  --lr 0.06 --sigma 0.10 \
  --logit-start 8.0 --logit-end 11.5 \
  --trunk-ew 0.003 --trunk-dw 0.004 \
  --fork-children --vdd-children --vdd-reinit \
  --child-steps 220 \
  --test-corners 20 \
  --save-prefix /workspace/transistor/results/rp_asap7_lenet16_96 \
  --seed 0 --log-every 200

python3 -u run_hybrid_compact.py \
  --ckpt /workspace/transistor/results/rp_asap7_lenet16_96_trunk.npz \
  --pairs 512 --steps 260 --shift-aug 1 --logit-scale 11.5 --test-corners 20 \
  --save-prefix /workspace/transistor/results/rp_asap7_lenet16_96

python3 -u run_signoff_mc.py \
  --ckpts \
    /workspace/transistor/results/rp_asap7_lenet16_96_trunk.npz \
    /workspace/transistor/results/rp_asap7_lenet16_96_hyb_lossless_acc.npz \
    /workspace/transistor/results/rp_asap7_lenet16_96_hyb_bal_2x.npz \
    /workspace/transistor/results/rp_asap7_lenet16_96_hyb_eff_4x.npz \
    /workspace/transistor/results/rp_asap7_lenet16_96_hyb_ultracompact.npz \
  --n-mc-full 100 --n-mc-tail 500 --logit-scale 11.5 \
  --out-json /workspace/transistor/results/signoff_asap7_lenet16_96.json
touch /workspace/transistor/ALL_DONE
echo "POD_COMPLETE_rp_asap7"
""",
    "rp_sota_lenet24": r"""#!/usr/bin/env bash
set -euo pipefail
cd /workspace/transistor
echo "=== [POD 4: GPU-SOTA PEAK ACCURACY PUSH — ASAP7 & SKY130 LeNet24_128 (3,200 feat, pairs=1024, k_pvt=2)] ==="
for PDK in asap7 sky130; do
  python3 -u run_sota_mnist.py \
    --pdk "$PDK" --arch lenet24_128 \
    --kmeans-conv --pvt-ridge-init 60000 --pvt-ridge-keep 0.78 \
    --per-class-es --freeze-prefix --shift-aug 1 --k-pvt 2 \
    --steps 1200 --pairs 1024 --per-class-batch 16 \
    --lr 0.06 --sigma 0.10 \
    --logit-start 8.0 --logit-end 12.0 \
    --trunk-ew 0.002 --trunk-dw 0.003 \
    --test-corners 20 \
    --save-prefix "/workspace/transistor/results/rp_${PDK}_lenet24_128" \
    --seed 0 --log-every 200

  python3 -u run_hybrid_compact.py \
    --ckpt "/workspace/transistor/results/rp_${PDK}_lenet24_128_trunk.npz" \
    --pairs 512 --steps 260 --shift-aug 1 --logit-scale 12.0 --test-corners 20 \
    --save-prefix "/workspace/transistor/results/rp_${PDK}_lenet24_128"
done

python3 -u run_signoff_mc.py \
  --ckpts \
    /workspace/transistor/results/rp_asap7_lenet24_128_trunk.npz \
    /workspace/transistor/results/rp_asap7_lenet24_128_hyb_lossless_acc.npz \
    /workspace/transistor/results/rp_asap7_lenet24_128_hyb_bal_2x.npz \
    /workspace/transistor/results/rp_sky130_lenet24_128_trunk.npz \
    /workspace/transistor/results/rp_sky130_lenet24_128_hyb_lossless_acc.npz \
  --n-mc-full 100 --n-mc-tail 500 --logit-scale 12.0 \
  --out-json /workspace/transistor/results/signoff_lenet24_128.json
touch /workspace/transistor/ALL_DONE
echo "POD_COMPLETE_rp_sota_lenet24"
""",
    "rp_subvt_hybrid": r"""#!/usr/bin/env bash
set -euo pipefail
cd /workspace/transistor
echo "=== [POD 5: DIRECT LOW-VDD / SUBTHRESHOLD MULTI-LAYER SWEEP + EXISTING TRUNK HYBRID + SIGN-OFF] ==="
# 1. Direct target-Vdd multi-layer training (K-Means + 60k PVT-Ridge + pairs=512 Per-Class ES + Hybrid!)
for SPEC in \
  "asap7:convpool48_s2:0.45:sub045" \
  "asap7:convpool48_s2:0.35:sub035" \
  "asap7:convpool48_s2:0.25:sub025" \
  "asap7:lenet16_64:0.45:lsub045" \
  "freepdk45:convpool48_s2:0.65:sub065" \
  "freepdk45:convpool48_s2:0.45:sub045" \
  "sky130:convpool48_s2:1.00:sub100" \
  "sky130:convpool48_s2:0.75:sub075"; do
  IFS=':' read -r PDK ARCH VDD TAG <<< "$SPEC"
  echo "--- Direct Low-Vdd Multi-Layer: $PDK / $ARCH @ Vdd=${VDD}V ($TAG) ---"
  python3 -u run_sota_mnist.py \
    --pdk "$PDK" --arch "$ARCH" --vdd-nom "$VDD" \
    --kmeans-conv --pvt-ridge-init 60000 --pvt-ridge-keep 0.70 \
    --per-class-es --freeze-prefix --shift-aug 1 --k-pvt 2 \
    --steps 900 --pairs 512 --per-class-batch 16 \
    --lr 0.06 --sigma 0.10 \
    --logit-start 8.0 --logit-end 11.0 \
    --trunk-ew 0.008 --trunk-dw 0.008 \
    --test-corners 20 \
    --save-prefix "/workspace/transistor/results/rp_${PDK}_${ARCH}_${TAG}" \
    --seed 0 --log-every 300

  python3 -u run_hybrid_compact.py \
    --ckpt "/workspace/transistor/results/rp_${PDK}_${ARCH}_${TAG}_trunk.npz" \
    --pairs 512 --steps 200 --shift-aug 1 --logit-scale 11.0 --test-corners 20 \
    --save-prefix "/workspace/transistor/results/rp_${PDK}_${ARCH}_${TAG}"
done

# 2. Sign-off MC on best subthreshold multi-layer + dense784 champions
python3 -u run_signoff_mc.py \
  --ckpts \
    /workspace/transistor/results/rp_asap7_convpool48_s2_sub045_trunk.npz \
    /workspace/transistor/results/rp_asap7_convpool48_s2_sub045_hyb_bal_2x.npz \
    /workspace/transistor/results/rp_asap7_convpool48_s2_sub035_trunk.npz \
    /workspace/transistor/results/rp_asap7_convpool48_s2_sub035_hyb_bal_2x.npz \
    /workspace/transistor/results/rp_asap7_convpool48_s2_sub025_trunk.npz \
    /workspace/transistor/results/rp_asap7_lenet16_64_lsub045_hyb_bal_2x.npz \
    /workspace/transistor/results/rp_freepdk45_convpool48_s2_sub065_hyb_bal_2x.npz \
    /workspace/transistor/results/rp_sky130_convpool48_s2_sub100_hyb_bal_2x.npz \
  --n-mc-full 100 --n-mc-tail 500 --logit-scale 11.0 \
  --out-json /workspace/transistor/results/signoff_subvt_multilayer.json
touch /workspace/transistor/ALL_DONE
echo "POD_COMPLETE_rp_subvt_hybrid"
""",
}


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
    for gpu_id, cloud_type in GPU_PRIORITY:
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
    raise RuntimeError(f"Could not allocate any GPU for {name}")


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


def ssh_cmd(ip: str, port: int, remote_cmd: str, timeout: int = 120) -> subprocess.CompletedProcess:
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


def scp_from(ip: str, port: int, remote_path: str, local_path: str, timeout: int = 240) -> None:
    subprocess.run(
        [
            "scp", "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
            "-o", "ConnectTimeout=15", "-o", "BatchMode=yes",
            "-i", os.path.expanduser("~/.ssh/id_ed25519"),
            "-P", str(port), f"root@{ip}:{remote_path}", local_path,
        ],
        check=True, timeout=timeout,
    )


def build_payload(tar_path: str) -> None:
    subprocess.run(
        [
            "tar", "-C", WORKDIR,
            "--exclude=sim/lib*.so", "--exclude=__pycache__", "--exclude=*.pyc", "--exclude=results/*",
            "-czf", tar_path,
            "sim", "evo", "tasks", "run_sota_mnist.py", "run_hybrid_compact.py", "run_signoff_mc.py", "data/mnist.npz",
        ],
        check=True,
    )


def launch_fleet(pod_names: list[str]) -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    pubkey = open(os.path.expanduser("~/.ssh/id_ed25519.pub")).read().strip()
    payload = "/tmp/transistor_runpod_payload.tar.gz"
    build_payload(payload)
    print(f"[FLEET] Built payload {payload} ({os.path.getsize(payload)/1e6:.1f} MB)", flush=True)

    state: dict[str, dict] = {}
    if os.path.exists(STATE_PATH):
        try:
            state = json.load(open(STATE_PATH))
        except Exception:
            state = {}

    # 1. Deploy all requested pods
    for name in pod_names:
        if name in state and state[name].get("status") == "RUNNING":
            print(f"  [{name}] already in state (id={state[name]['id']}), skipping deploy", flush=True)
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

    tot_rate = sum(v["cost_per_hr"] for v in state.values() if v["status"] != "TERMINATED")
    print(f"\n[FLEET] Total active spend rate: ${tot_rate:.2f}/hr across {len(pod_names)} pods.", flush=True)

    # 2. Wait for SSH on all pods, upload payload, compile libekv + libcuda_conv, launch nohup job!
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
                ssh_cmd(ip, port, "mkdir -p /workspace/transistor/results", timeout=20)
                scp_to(ip, port, payload, "/workspace/payload.tar.gz")
                job_local = f"/tmp/job_{name}.sh"
                with open(job_local, "w") as jf:
                    jf.write(POD_JOBS[name])
                scp_to(ip, port, job_local, "/workspace/transistor/run_job.sh")

                setup_cmd = (
                    "set -e; cd /workspace/transistor; "
                    "tar -xzf /workspace/payload.tar.gz -C /workspace/transistor; "
                    "CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d '.'); "
                    "echo \"Compiling libekv.so + libcuda_conv.so for sm_${CC}...\"; "
                    "gcc -O3 -fopenmp -shared -fPIC sim/c_ekv.c -o sim/libekv.so -lm; "
                    "nvcc -O3 -std=c++17 -arch=sm_${CC} --compiler-options -fPIC -shared sim/cuda_conv.cu -o sim/libcuda_conv.so; "
                    "python3 -u -c 'import run_sota_mnist, run_hybrid_compact, run_signoff_mc; from sim.cuda_conv_sim import _get_lib; _get_lib(); print(\"RUNPOD_SMOKE_OK\")'; "
                    "chmod +x /workspace/transistor/run_job.sh; "
                    "nohup bash /workspace/transistor/run_job.sh > /workspace/transistor/run.log 2>&1 < /dev/null & "
                    "echo \"LAUNCHED_PID=$!\""
                )
                r = ssh_cmd(ip, port, setup_cmd, timeout=180)
                print(r.stdout.strip(), flush=True)
                if r.returncode != 0:
                    print(f"[{name}] SETUP ERROR: {r.stderr}", flush=True)
                    info["status"] = "SETUP_FAILED"
                else:
                    info["status"] = "RUNNING"
                pending.remove(name)
                json.dump(state, open(STATE_PATH, "w"), indent=2)
            except Exception as e:
                print(f"  [{name}] waiting for ssh ({ip}:{port}): {str(e)[:80]}", flush=True)
        if pending:
            time.sleep(8)

    if pending:
        print(f"[WARN] Timed out waiting for SSH on: {pending}", flush=True)


def monitor_and_collect(poll_sec: int = 90) -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    while True:
        state = json.load(open(STATE_PATH))
        active = [n for n, v in state.items() if v.get("status") == "RUNNING"]
        if not active:
            print("[FLEET] ALL PODS FINISHED AND TERMINATED!", flush=True)
            break
        print(f"\n================ [RUNPOD FLEET MONITOR {time.strftime('%H:%M:%S')}] active={len(active)} ================", flush=True)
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
                    ssh_cmd(ip, port, "tar -czf /workspace/pod_results.tar.gz -C /workspace/transistor/results . && cp /workspace/transistor/run.log /workspace/pod_run.log", timeout=120)
                    scp_from(ip, port, "/workspace/pod_results.tar.gz", os.path.join(OUT_DIR, f"{name}_results.tar.gz"))
                    scp_from(ip, port, "/workspace/pod_run.log", os.path.join(OUT_DIR, f"{name}_run.log"))
                    subprocess.run(["tar", "-xzf", os.path.join(OUT_DIR, f"{name}_results.tar.gz"), "-C", OUT_DIR], check=True)
                    terminate_pod(v["id"])
                    v["status"] = "DONE_TERMINATED"
                    json.dump(state, open(STATE_PATH, "w"), indent=2)
                elif "STATE alive=0 done=0" in out:
                    print(f"[{name}] EXITED EARLY — downloading log + partial checkpoints & terminating pod {v['id']}...", flush=True)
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
    p.add_argument("--poll-sec", type=int, default=90)
    args = p.parse_args()
    if args.action == "launch":
        launch_fleet(args.pods)
    elif args.action == "monitor":
        monitor_and_collect(args.poll_sec)
    elif args.action == "launch_and_monitor":
        launch_fleet(args.pods)
        monitor_and_collect(args.poll_sec)
    elif args.action == "terminate_all":
        terminate_all()


if __name__ == "__main__":
    main()
