#!/usr/bin/env python3
import json, os, subprocess
from concurrent.futures import ThreadPoolExecutor

state = json.load(open("/home/matt/transistor/results/runpod_wave17_state.json"))
key = os.path.expanduser("~/.ssh/id_ed25519")


def launch_one(name: str, v: dict) -> None:
    ip, port = v["ip"], v["port"]
    cc = "120" if "5090" in v["gpu"] else "89"
    ssh_base = [
        "ssh", "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
        "-o", "BatchMode=yes", "-i", key, "-p", str(port), f"root@{ip}",
    ]
    subprocess.run(ssh_base + ["pkill -f '[e]xp_conv2_learning' || true; pkill -f '[r]un_job.sh' || true; rm -f /workspace/transistor/ALL_DONE /workspace/transistor/results/w17_*"], check=True, timeout=30)
    cmd = (
        "set -e; export PATH=/usr/local/cuda/bin:/usr/local/nvidia/bin:$PATH; cd /workspace/transistor; "
        f"nvcc -O3 --use_fast_math -std=c++17 -arch=sm_{cc} --compiler-options -fPIC -shared sim/cuda_conv.cu -o sim/libcuda_conv.so; "
        "nohup bash /workspace/transistor/run_job.sh > /workspace/transistor/run.log 2>&1 < /dev/null & "
        "echo PATCHED_OK_PID=$!"
    )
    r = subprocess.run(ssh_base + [cmd], capture_output=True, text=True, timeout=180)
    assert r.returncode == 0 and "PATCHED_OK_PID=" in r.stdout, f"{name} rc={r.returncode} out={r.stdout} err={r.stderr}"
    print(f"  [HOT-PATCHED OK] {name:18s} ({v['gpu']}, sm_{cc}) -> {r.stdout.strip().splitlines()[-1]}", flush=True)


with ThreadPoolExecutor(max_workers=8) as ex:
    futs = [ex.submit(launch_one, n, v) for n, v in state.items() if v.get("status") == "RUNNING"]
    for f in futs:
        f.result()
print("ALL 8 WAVE-17 PODS RECOMPILED & RELAUNCHED CLEANLY!", flush=True)
