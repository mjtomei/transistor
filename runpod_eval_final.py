#!/usr/bin/env python3
"""Fast (~25 min, ~$0.50) RunPod GPU sign-off pod running eval_all_pdks_final.py across
PTM65 (65nm), SKY130 (130nm), and ASAP7 (7nm) — TT@27C + 10-PVT + 45-corner +/-3-sigma + Analog Confidence Gating!
Auto-downloads results/final_all_pdks_signoff.json and auto-terminates pod immediately on finish!
"""
from __future__ import annotations

import json
import os
import subprocess
import time
import urllib.request

WORKDIR = "/home/matt/transistor"
OUT_JSON = os.path.join(WORKDIR, "results", "final_all_pdks_signoff_w14.json")
OUT_LOG = os.path.join(WORKDIR, "results", "final_all_pdks_signoff_w14.log")
IMAGE = "runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04"

CKPTS_REL = [
    # PTM65 (7 trunks)
    "results/runpod_wave11/w11_ptm65_lenet16_96.npz",
    "results/runpod_wave11/w11_ptm65_lenet24_128.npz",
    "results/runpod_wave11/w11_ptm65_base_k5.npz",
    "results/runpod_wave11/w11_ptm65_boost1_k5.npz",
    "results/runpod_wave12/w12_ptm65_boost1_k3.npz",
    "results/runpod_wave12/w12_ptm65_boost2_k5_aff.npz",
    "results/runpod_wave13/w13_ptm65_res_k5.npz",
    "results/runpod_wave14/w14_ptm65_res_k3.npz",
    # SKY130 (7 trunks)
    "results/runpod_wave11/w11_sky130_lenet16_96.npz",
    "results/runpod_wave7/w7_sky130_lenet24_160_trunk.npz",
    "results/runpod_wave7/w8_sky130_lenet32_224_trunk.npz",
    "results/runpod_wave11/w11_sky130_boost1_k5.npz",
    "results/runpod_wave11/w11_sky130_boost1_k3.npz",
    "results/runpod_wave12/w12_sky130_boost2_k5_aff.npz",
    "results/runpod_wave13/w13_sky130_res_k5.npz",
    # ASAP7 (12 trunks)
    "results/runpod_wave13/w13_asap7_lenet16_96.npz",
    "results/runpod_wave9/w9_asap7_k5_s101.npz",
    "results/runpod_wave9/w9_asap7_k3_s404.npz",
    "results/runpod_wave9/w9_asap7_k5_aff_s202.npz",
    "results/runpod_wave9/w9_asap7_k7_s303.npz",
    "results/runpod_wave10/w10_asap7_boost1_k5.npz",
    "results/runpod_wave10/w10_asap7_boost1_k3.npz",
    "results/runpod_wave10/w10_asap7_boost2_k7.npz",
    "results/runpod_wave10/w10_asap7_boost2_k5_aff.npz",
    "results/runpod_wave12/w12_asap7_boost2_32_288.npz",
    "results/runpod_wave13/w13_asap7_res_k5.npz",
    "results/runpod_wave13/w13_asap7_res_k3.npz",
    "results/runpod_wave14/w14_asap7_res2_k3_6x6.npz",
    "results/runpod_wave14/w14_asap7_res2_c2k4.npz",
    "results/runpod_wave14/w14_asap7_res2_k5_aff.npz",
]

GPU_PRIORITY = [
    ("NVIDIA GeForce RTX 5090", "SECURE"),
    ("NVIDIA GeForce RTX 5090", "COMMUNITY"),
    ("NVIDIA GeForce RTX 4090", "SECURE"),
    ("NVIDIA GeForce RTX 4090", "COMMUNITY"),
    ("NVIDIA GeForce RTX 5080", "COMMUNITY"),
    ("NVIDIA RTX 6000 Ada Generation", "SECURE"),
    ("NVIDIA RTX 6000 Ada Generation", "COMMUNITY"),
    ("NVIDIA L40S", "SECURE"),
    ("NVIDIA L40S", "COMMUNITY"),
    ("NVIDIA L40", "SECURE"),
    ("NVIDIA L40", "COMMUNITY"),
    ("NVIDIA RTX PRO 5000 Blackwell", "SECURE"),
    ("NVIDIA RTX PRO 4500 Blackwell", "SECURE"),
    ("NVIDIA RTX A6000", "SECURE"),
    ("NVIDIA RTX A6000", "COMMUNITY"),
]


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


def deploy_pod(pubkey: str) -> dict:
    m = """
    mutation($input: PodFindAndDeployOnDemandInput!) {
      podFindAndDeployOnDemand(input: $input) { id name costPerHr machine { gpuDisplayName } }
    }
    """
    for gpu_id, cloud in GPU_PRIORITY:
        try:
            inp = {
                "cloudType": cloud, "gpuCount": 1, "volumeInGb": 25, "containerDiskInGb": 25,
                "minVcpuCount": 4, "minMemoryInGb": 24, "gpuTypeId": gpu_id,
                "name": "eval_all_pdks_final", "imageName": IMAGE, "dockerArgs": "",
                "ports": "22/tcp", "volumeMountPath": "/workspace",
                "env": [{"key": "PUBLIC_KEY", "value": pubkey}],
            }
            pod = gql(m, {"input": inp})["podFindAndDeployOnDemand"]
            print(f"[DEPLOYED] {pod['id']} | {pod.get('machine', {}).get('gpuDisplayName', gpu_id)} ({cloud}) @ ${pod['costPerHr']:.2f}/hr", flush=True)
            return pod
        except Exception as e:
            print(f"[SKIP] {gpu_id} ({cloud}): {str(e)[:100]}", flush=True)
    raise RuntimeError("No GPU available")


def get_ssh(pod_id: str):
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
    print(f"[TERMINATED] pod_id={pod_id}", flush=True)


def ssh_cmd(ip: str, port: int, cmd: str, timeout: int = 300) -> subprocess.CompletedProcess:
    return subprocess.run(
        [
            "ssh", "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
            "-o", "ConnectTimeout=15", "-o", "BatchMode=yes",
            "-i", os.path.expanduser("~/.ssh/id_ed25519"),
            "-p", str(port), f"root@{ip}", cmd,
        ],
        capture_output=True, text=True, timeout=timeout,
    )


def main() -> None:
    pubkey = open(os.path.expanduser("~/.ssh/id_ed25519.pub")).read().strip()
    avail_ckpts = [c for c in CKPTS_REL if os.path.exists(os.path.join(WORKDIR, c))]
    payload = "/tmp/eval_final_payload.tar.gz"
    subprocess.run(
        [
            "tar", "-C", WORKDIR,
            "--exclude=sim/lib*.so", "--exclude=__pycache__", "--exclude=*.pyc",
            "-czf", payload,
            "sim", "evo", "tasks",
            "run_sota_mnist.py", "exp_conv2_learning.py", "eval_all_pdks_final.py",
            *avail_ckpts,
        ],
        check=True,
    )
    print(f"[EVAL] Built payload {payload} ({os.path.getsize(payload)/1e6:.2f} MB, {len(avail_ckpts)} ckpts)", flush=True)

    pod = deploy_pod(pubkey)
    pod_id = pod["id"]
    try:
        ip = port = None
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 300:
            addr = get_ssh(pod_id)
            if addr:
                r = ssh_cmd(addr[0], addr[1], "nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader", timeout=20)
                if r.returncode == 0:
                    ip, port = addr
                    print(f"[SSH READY] {ip}:{port} -> {r.stdout.strip()}", flush=True)
                    break
            time.sleep(6)
        assert ip is not None, "SSH timeout"

        ssh_cmd(ip, port, "mkdir -p /workspace/transistor/results /workspace/transistor/data /workspace/chunks", timeout=30)
        # Split into 1500KB chunks with retry to avoid RunPod NAT hiccups on large scp!
        subprocess.run("rm -rf /tmp/ev_chunks && mkdir -p /tmp/ev_chunks && split -b 1500k /tmp/eval_final_payload.tar.gz /tmp/ev_chunks/p_", shell=True, check=True)
        for fn in sorted(os.listdir("/tmp/ev_chunks")):
            fp = os.path.join("/tmp/ev_chunks", fn)
            for attempt in range(4):
                try:
                    subprocess.run(
                        [
                            "scp", "-O", "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
                            "-o", "ServerAliveInterval=15", "-i", os.path.expanduser("~/.ssh/id_ed25519"),
                            "-P", str(port), fp, f"root@{ip}:/workspace/chunks/{fn}",
                        ],
                        check=True, timeout=180,
                    )
                    break
                except Exception as se:
                    if attempt == 3:
                        raise
                    print(f"[RETRY {attempt+1}/3] chunk {fn}: {str(se)[:80]}", flush=True)
                    time.sleep(2)
        setup = (
            "set -e; export PATH=/usr/local/cuda/bin:/usr/local/nvidia/bin:$PATH; "
            "cat /workspace/chunks/p_* > /workspace/payload.tar.gz; "
            "cd /workspace/transistor; "
            "tar --no-same-owner --no-same-permissions -xzf /workspace/payload.tar.gz -C /workspace/transistor; "
            "[ -f data/mnist.npz ] || curl -fsSL https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz -o data/mnist.npz; "
            "CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d '.'); "
            "gcc -O3 -fopenmp -shared -fPIC sim/c_ekv.c -o sim/libekv.so -lm; "
            "nvcc -O3 --use_fast_math -std=c++17 -arch=sm_${CC} --compiler-options -fPIC -shared sim/cuda_conv.cu -o sim/libcuda_conv.so; "
            "nohup bash -lc 'cd /workspace/transistor && python3 -u eval_all_pdks_final.py --pdks ptm65 sky130 asap7 --n-pvt 10 && touch /workspace/transistor/EVAL_DONE' > /workspace/transistor/eval.log 2>&1 < /dev/null & "
            "echo LAUNCHED_EVAL=$!"
        )
        r = ssh_cmd(ip, port, setup, timeout=240)
        print(r.stdout.strip(), flush=True)
        assert r.returncode == 0 and "LAUNCHED_EVAL=" in r.stdout, f"Setup failed: {r.stderr}"

        while True:
            time.sleep(60)
            chk = ssh_cmd(
                ip, port,
                "D=0; [ -f /workspace/transistor/EVAL_DONE ] && D=1; "
                "A=0; pgrep -f '[e]val_all_pdks_final' >/dev/null && A=1; "
                "echo \"EVAL alive=$A done=$D\"; tail -n 10 /workspace/transistor/eval.log 2>/dev/null || true",
                timeout=30,
            )
            print(f"\n--- [{time.strftime('%H:%M:%S')}] ---\n{chk.stdout.strip()}", flush=True)
            if "done=1" in chk.stdout:
                subprocess.run(
                    [
                        "scp", "-O", "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
                        "-i", os.path.expanduser("~/.ssh/id_ed25519"),
                        "-P", str(port), f"root@{ip}:/workspace/transistor/results/final_all_pdks_signoff.json", OUT_JSON,
                    ],
                    check=True, timeout=180,
                )
                subprocess.run(
                    [
                        "scp", "-O", "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
                        "-i", os.path.expanduser("~/.ssh/id_ed25519"),
                        "-P", str(port), f"root@{ip}:/workspace/transistor/eval.log", OUT_LOG,
                    ],
                    check=True, timeout=180,
                )
                for pdk_k in ("ptm65", "sky130", "asap7"):
                    try:
                        subprocess.run(
                            [
                                "scp", "-O", "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
                                "-i", os.path.expanduser("~/.ssh/id_ed25519"),
                                "-P", str(port), f"root@{ip}:/workspace/transistor/results/eval_cache_{pdk_k}.npz",
                                os.path.join(WORKDIR, "results", f"eval_cache_{pdk_k}_w14.npz"),
                            ],
                            check=True, timeout=240,
                        )
                    except Exception as ce:
                        print(f"[WARN] cache download {pdk_k}: {ce}", flush=True)
                print(f"[SAVED] {OUT_JSON} & {OUT_LOG}", flush=True)
                break
            if "alive=0" in chk.stdout and "done=0" in chk.stdout:
                print("[ERROR] Eval stopped early!", flush=True)
                break
    finally:
        terminate_pod(pod_id)


if __name__ == "__main__":
    main()
