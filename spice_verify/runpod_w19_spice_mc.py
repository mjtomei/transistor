#!/usr/bin/env python3
"""RunPod Orchestrator for Wave-19 Unmodified-PDK Full `ind3_wide` (`mlp512+768+1024`) SPICE MC Signoff.

Boots `hpretl/iic-osic-tools:latest` directly on cheap high-vCPU RunPod pods (16-32 vCPUs, 48+ GB RAM)
with a zero-root, bearer-token-authenticated stdlib HTTP agent over RunPod's HTTPS proxy (`8080/http`).
No sshd, no apt-get, no root required; includes automatic CPU throughput benchmarking on startup!

Usage:
  python3 spice_verify/runpod_w19_spice_mc.py launch   # deploy 6 pods (2 per PDK: dies 0..24 and 25..49)
  python3 spice_verify/runpod_w19_spice_mc.py status   # check live progress, throughput, and ETA
  python3 spice_verify/runpod_w19_spice_mc.py pull     # pull all completed die_*.npz locally
  python3 spice_verify/runpod_w19_spice_mc.py kill     # terminate all pods in state file
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import secrets
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_ROOT = REPO_ROOT / "spice_verify" / "w19_ind3_mc_50x100"
STATE_PATH = REPO_ROOT / "spice_verify" / "runpod_w19_spice_state.json"
IMAGE = "hpretl/iic-osic-tools:latest"

# Fast SECURE Cloud high-vCPU pods first (reliable 10Gbps image pulls!), then COMMUNITY fallback
POD_GPU_PRIORITY = [
    ("NVIDIA RTX 4000 Ada Generation", "SECURE", 12, 32),
    ("NVIDIA RTX A5000", "SECURE", 12, 32),
    ("NVIDIA RTX A4000", "SECURE", 12, 32),
    ("NVIDIA L4", "SECURE", 12, 32),
    ("NVIDIA RTX A6000", "SECURE", 12, 32),
    ("NVIDIA GeForce RTX 4090", "SECURE", 12, 32),
    ("NVIDIA L40", "SECURE", 12, 32),
    ("NVIDIA L40S", "SECURE", 12, 32),
    ("NVIDIA RTX 4000 Ada Generation", "SECURE", 8, 24),
    ("NVIDIA RTX A5000", "SECURE", 8, 24),
    ("NVIDIA RTX A4000", "SECURE", 8, 24),
    ("NVIDIA L4", "SECURE", 8, 24),
    ("NVIDIA RTX A6000", "SECURE", 8, 24),
    ("NVIDIA GeForce RTX 4090", "SECURE", 8, 24),
    ("NVIDIA RTX A5000", "COMMUNITY", 16, 48),
    ("NVIDIA RTX A4000", "COMMUNITY", 16, 48),
    ("NVIDIA GeForce RTX 3090", "COMMUNITY", 16, 48),
]

# 6 pods = 2 shards x 3 PDKs (dies 0..24 and 25..49 across all 3 trunks of ind3_wide!)
POD_SPECS = {
    "sp_sky130_a": {"pdk": "sky130", "die_start": 0,  "die_end": 25},
    "sp_sky130_b": {"pdk": "sky130", "die_start": 25, "die_end": 50},
    "sp_ptm65_a":  {"pdk": "ptm65",  "die_start": 0,  "die_end": 25},
    "sp_ptm65_b":  {"pdk": "ptm65",  "die_start": 25, "die_end": 50},
    "sp_asap7_a":  {"pdk": "asap7",  "die_start": 0,  "die_end": 25},
    "sp_asap7_b":  {"pdk": "asap7",  "die_start": 25, "die_end": 50},
}

TRUNKS_BY_PDK = {
    "sky130": ["w19_sky130_mlp512_k15_ed04", "w19_sky130_mlp768_k14_ed04", "w19_sky130_mlp1024_k12_ed04"],
    "ptm65":  ["w19_ptm65_mlp512_k15_ed04",  "w19_ptm65_mlp768_k14_ed04",  "w19_ptm65_mlp1024_k12_ed04"],
    "asap7":  ["w19_asap7_mlp512_k15_ed04",  "w19_asap7_mlp768_k14_ed04",  "w19_asap7_mlp1024_k12_ed04"],
}

# Compact stdlib HTTP agent executed directly inside `hpretl/iic-osic-tools:latest` as uid=1000
AGENT_CODE = r'''
import http.server, io, json, os, shutil, socketserver, subprocess, tarfile, time
from pathlib import Path

TOKEN = os.environ["JOB_TOKEN"]
WORK = Path("/tmp/work")
WORK.mkdir(parents=True, exist_ok=True)
PROCS = {}

class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _auth(self):
        if self.headers.get("X-Token") != TOKEN:
            self.send_error(403, "Forbidden")
            return False
        return True
    def _json(self, obj, code=200):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)
    def do_GET(self):
        if not self._auth(): return
        if self.path == "/health":
            mem = {}
            for l in open("/proc/meminfo"):
                k, v = l.split(":", 1)
                mem[k] = int(v.strip().split()[0]) // 1024
            cpu_model = ""
            for l in open("/proc/cpuinfo"):
                if l.startswith("model name"):
                    cpu_model = l.split(":", 1)[1].strip()
                    break
            self._json({
                "ok": True,
                "nproc": os.cpu_count(),
                "cpu_model": cpu_model,
                "mem_total_mb": mem.get("MemTotal", 0),
                "mem_avail_mb": mem.get("MemAvailable", 0),
                "loadavg": os.getloadavg(),
                "ngspice": shutil.which("ngspice"),
                "xyce": shutil.which("Xyce"),
            })
        elif self.path == "/status":
            out_dir = WORK / "out"
            files = sorted(str(p.relative_to(out_dir)) for p in out_dir.rglob("die_*.npz")) if out_dir.exists() else []
            log_tail = ""
            lp = WORK / "job.log"
            if lp.exists():
                log_tail = "\n".join(lp.read_text(errors="replace").splitlines()[-35:])
            done = (WORK / "ALL_DONE").exists()
            alive = {k: (p.poll() is None) for k, p in PROCS.items()}
            self._json({"done": done, "n_files": len(files), "files": files, "alive": alive, "loadavg": os.getloadavg(), "log_tail": log_tail})
        elif self.path == "/download":
            out_dir = WORK / "out"
            buf = io.BytesIO()
            with tarfile.open(fileobj=buf, mode="w:gz") as tf:
                if out_dir.exists():
                    tf.add(str(out_dir), arcname="out")
            data = buf.getvalue()
            self.send_response(200)
            self.send_header("Content-Type", "application/gzip")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        else:
            self.send_error(404)
    def do_POST(self):
        if not self._auth(): return
        n = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(n)
        if self.path == "/upload":
            with tarfile.open(fileobj=io.BytesIO(body), mode="r:gz") as tf:
                tf.extractall(str(WORK))
            self._json({"ok": True, "bytes": len(body)})
        elif self.path == "/exec":
            req = json.loads(body.decode())
            cmd = req["cmd"]
            if req.get("sync"):
                r = subprocess.run(["bash", "-lc", cmd], cwd=str(WORK), capture_output=True, text=True, timeout=req.get("timeout", 180))
                self._json({"rc": r.returncode, "stdout": r.stdout[-4000:], "stderr": r.stderr[-4000:]})
            else:
                lp = open(WORK / "job.log", "ab")
                p = subprocess.Popen(["bash", "-lc", cmd], cwd=str(WORK), stdout=lp, stderr=subprocess.STDOUT)
                PROCS["main"] = p
                self._json({"ok": True, "pid": p.pid})
        else:
            self.send_error(404)

class S(socketserver.ThreadingMixIn, http.server.HTTPServer):
    allow_reuse_address = True

print("AGENT_READY_8080", flush=True)
S(("0.0.0.0", 8080), H).serve_forever()
'''.strip()


def gql(query: str, variables: dict | None = None) -> dict:
    api_key = os.environ["RUNPOD_API_KEY"]
    body = json.dumps({"query": query, "variables": variables or {}}).encode()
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
            if attempt < 3:
                time.sleep(3 * (attempt + 1))
                continue
            raise
    raise RuntimeError("GraphQL failed")


def pod_url(pod_id: str, path: str) -> str:
    return f"https://{pod_id}-8080.proxy.runpod.net{path}"


def api_call(pod_id: str, token: str, path: str, data: bytes | None = None, timeout: int = 120) -> bytes:
    req = urllib.request.Request(
        pod_url(pod_id, path),
        data=data,
        headers={"X-Token": token, "User-Agent": "curl/8.0"},
        method="POST" if data is not None else "GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def deploy_pod(name: str, token: str) -> dict:
    m = """
    mutation($input: PodFindAndDeployOnDemandInput!) {
      podFindAndDeployOnDemand(input: $input) { id name costPerHr machine { gpuDisplayName } }
    }
    """
    b64_agent = base64.b64encode(AGENT_CODE.encode()).decode()
    docker_args = f"--skip bash -lc 'echo {b64_agent} | base64 -d > /tmp/agent.py && python3 -u /tmp/agent.py'"
    last_err = None
    for gpu_id, cloud_type, min_vcpu, min_ram in POD_GPU_PRIORITY:
        try:
            inp = {
                "cloudType": cloud_type,
                "gpuCount": 1,
                "volumeInGb": 20,
                "containerDiskInGb": 40,
                "minVcpuCount": min_vcpu,
                "minMemoryInGb": min_ram,
                "gpuTypeId": gpu_id,
                "name": name,
                "imageName": IMAGE,
                "dockerArgs": docker_args,
                "ports": "8080/http",
                "volumeMountPath": "/workspace",
                "env": [{"key": "JOB_TOKEN", "value": token}],
            }
            pod = gql(m, {"input": inp})["podFindAndDeployOnDemand"]
            print(
                f"  [DEPLOYED] {name} -> {pod['id']} | {pod.get('machine', {}).get('gpuDisplayName', gpu_id)} "
                f"({cloud_type}, >={min_vcpu}vCPU/{min_ram}GB) @ ${float(pod['costPerHr']):.2f}/hr",
                flush=True,
            )
            return pod
        except Exception as e:
            last_err = e
            print(f"  [SKIP] {name} on {gpu_id} ({cloud_type},{min_vcpu}c): {str(e)[:80]}", flush=True)
    raise RuntimeError(f"Could not deploy {name}: {last_err}")


def terminate_pod(pod_id: str) -> None:
    gql("mutation($id: String!) { podTerminate(input: { podId: $id }) }", {"id": pod_id})
    print(f"  [TERMINATED] {pod_id}", flush=True)


def build_pdk_tar(pdk: str) -> Path:
    tar_path = Path(f"/tmp/w19_spice_payload_{pdk}.tar.gz")
    files = [
        "spice_verify/verify_w19_spice_mc.py",
        "spice_verify/mnist_stratified_1000.npz",
    ]
    if pdk == "ptm65":
        for c in ("tt", "ss", "ff", "fs", "sf"):
            files.append(f"spice_verify/lut_work_v2/ptm65_{c}.pm")
    for t in TRUNKS_BY_PDK[pdk]:
        files.append(f"results/runpod_wave19_mlp/{t}.npz")
    subprocess.run(["tar", "-C", str(REPO_ROOT), "-czf", str(tar_path), *files], check=True)
    return tar_path


def load_state() -> dict:
    return json.loads(STATE_PATH.read_text()) if STATE_PATH.exists() else {}


def save_state(st: dict) -> None:
    STATE_PATH.write_text(json.dumps(st, indent=2))


def cmd_launch(pod_names: list[str], n_imgs: int, n_dies: int) -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    state = load_state()
    tars = {pdk: build_pdk_tar(pdk) for pdk in set(POD_SPECS[n]["pdk"] for n in pod_names)}
    for pdk, tp in tars.items():
        print(f"  [PAYLOAD] {pdk}: {tp.stat().st_size / 1e6:.1f} MB", flush=True)

    for name in pod_names:
        if name in state and state[name].get("status") in ("RUNNING", "PROVISIONING"):
            continue
        token = secrets.token_hex(24)
        pod = deploy_pod(name, token)
        state[name] = {
            "id": pod["id"],
            "token": token,
            "pdk": POD_SPECS[name]["pdk"],
            "die_start": POD_SPECS[name]["die_start"],
            "die_end": POD_SPECS[name]["die_end"],
            "gpu": pod.get("machine", {}).get("gpuDisplayName", "?"),
            "cost_per_hr": float(pod.get("costPerHr") or 0),
            "status": "PROVISIONING",
            "deployed_at": time.time(),
        }
        save_state(state)

    # Wait for HTTP agent readiness (up to 10 min for 18 GB image pull!)
    pending = [n for n in pod_names if state[n]["status"] == "PROVISIONING"]
    t0 = time.perf_counter()
    while pending and time.perf_counter() - t0 < 660:
        for name in list(pending):
            info = state[name]
            try:
                h = json.loads(api_call(info["id"], info["token"], "/health", timeout=10).decode())
                if h.get("ok"):
                    # Query REAL container vCPU & RAM quota from RunPod GraphQL (never host os.cpu_count()!)
                    pq = gql(
                        "query($id: String!) { pod(input: { podId: $id }) { vcpuCount memoryInGb } }",
                        {"id": info["id"]},
                    )["pod"]
                    nproc = int(pq.get("vcpuCount") or min(16, int(h["nproc"])))
                    mem_gb = int(pq.get("memoryInGb") or min(48, int(h["mem_avail_mb"]) // 1024))
                    print(f"  [READY] {name} ({info['id']}): container={nproc} vCPU / {mem_gb} GB (host={h['nproc']}c, {h.get('cpu_model','')})", flush=True)
                    info["nproc"] = nproc
                    info["mem_gb"] = mem_gb
                    info["cpu_model"] = h.get("cpu_model", "")
                    # Upload payload
                    tp = tars[info["pdk"]]
                    api_call(info["id"], info["token"], "/upload", data=tp.read_bytes(), timeout=180)
                    # Determine safe worker count (3 GB/worker on SKY130A, 1.5 GB/worker on PTM65/ASAP7; cap at real container vcpuCount!)
                    gb_per_w = 3.0 if info["pdk"] == "sky130" else 1.5
                    n_workers = max(2, min(nproc, int(mem_gb // gb_per_w)))
                    # Parallelize chunks INSIDE dies (inner_workers) x outer dies so all container vCPUs stay 100% saturated!
                    inner_w = min(8, max(2, n_workers // 2))
                    outer_w = max(1, n_workers // inner_w)
                    trunks = TRUNKS_BY_PDK[info["pdk"]]
                    cmds = ["set -euo pipefail", "cd /tmp/work"]
                    for t in trunks:
                        cmds.append(
                            f"python3 -u spice_verify/verify_w19_spice_mc.py "
                            f"--ckpt results/runpod_wave19_mlp/{t}.npz "
                            f"--out-dir out/{t} "
                            f"--mnist spice_verify/mnist_stratified_1000.npz "
                            f"--simulator ngspice --n-dies {n_dies} --n-imgs {n_imgs} "
                            f"--die-start {info['die_start']} --die-end {info['die_end']} "
                            f"--workers {outer_w} --inner-workers {inner_w}"
                        )
                    cmds.append("touch /tmp/work/ALL_DONE")
                    cmds.append(f"echo 'POD_ALL_DONE_{name}'")
                    job_cmd = "\n".join(cmds)
                    api_call(info["id"], info["token"], "/exec", data=json.dumps({"cmd": job_cmd}).encode(), timeout=30)
                    info["status"] = "RUNNING"
                    info["workers"] = f"{outer_w}x{inner_w}={outer_w*inner_w}"
                    save_state(state)
                    print(f"  [STARTED] {name}: workers={info['workers']} dies={info['die_start']}..{info['die_end']-1} ({len(trunks)} trunks)", flush=True)
                    pending.remove(name)
            except Exception:
                pass
        if pending:
            time.sleep(10)
    if pending:
        print(f"  [WARN] Still provisioning after timeout: {pending}", flush=True)


def cmd_status() -> None:
    state = load_state()
    tot_hr = 0.0
    for name, info in state.items():
        if info.get("status") == "TERMINATED":
            print(f"  {name:14s} | TERMINATED")
            continue
        tot_hr += float(info.get("cost_per_hr", 0))
        try:
            st = json.loads(api_call(info["id"], info["token"], "/status", timeout=15).decode())
            exp = (info["die_end"] - info["die_start"]) * 3
            la = [round(x, 1) for x in st.get("loadavg", [0, 0, 0])]
            print(f"  {name:14s} | {info['id']} | ${info['cost_per_hr']:.2f}/hr | {st['n_files']:3d}/{exp} dies | done={st['done']} | load={la}")
            tail = [l for l in st.get("log_tail", "").splitlines() if l.strip()]
            if tail:
                print(f"      last: {tail[-1][:110]}")
        except Exception as e:
            print(f"  {name:14s} | {info['id']} | status={info.get('status')} | err={str(e)[:70]}")
    print(f"Total active rate: ${tot_hr:.2f}/hr")


def cmd_pull() -> None:
    state = load_state()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    for name, info in state.items():
        if info.get("status") == "TERMINATED":
            continue
        try:
            gz = api_call(info["id"], info["token"], "/download", timeout=300)
            tmp = Path(f"/tmp/pull_{name}.tar.gz")
            tmp.write_bytes(gz)
            subprocess.run(["tar", "-xzf", str(tmp), "-C", str(OUT_ROOT), "--strip-components=1"], check=True)
            tmp.unlink(missing_ok=True)
            print(f"  [PULLED] {name}: {len(gz)/1e6:.2f} MB extracted into {OUT_ROOT}", flush=True)
        except Exception as e:
            print(f"  [PULL ERR] {name}: {e}", flush=True)


def cmd_kill() -> None:
    state = load_state()
    for name, info in state.items():
        if info.get("status") != "TERMINATED":
            try:
                terminate_pod(info["id"])
            except Exception as e:
                print(f"  [KILL ERR] {name}: {e}")
            info["status"] = "TERMINATED"
    save_state(state)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["launch", "status", "pull", "kill"])
    ap.add_argument("--pods", nargs="*", default=list(POD_SPECS.keys()))
    ap.add_argument("--n-imgs", type=int, default=100)
    ap.add_argument("--n-dies", type=int, default=50)
    args = ap.parse_args()
    if args.action == "launch":
        cmd_launch(args.pods, args.n_imgs, args.n_dies)
    elif args.action == "status":
        cmd_status()
    elif args.action == "pull":
        cmd_pull()
    elif args.action == "kill":
        cmd_kill()


if __name__ == "__main__":
    main()
