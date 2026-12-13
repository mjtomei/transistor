#!/usr/bin/env python3
"""Track-6 RunPod CPU-SPICE Orchestrator (`hpretl/iic-osic-tools:latest` native ngspice-47).

Launches cost-capped (`<= $0.40/hr`) SECURE pods (`t6-spice-*`) with `containerDiskInGb=50`,
`volumeMountPath="/workspace"`, respects `/sys/fs/cgroup/cpu.max`, runs 50-die x 100-img
unmodified foundry MC + 20-sample monolithic transient on winning Track-6 checkpoints, downloads
all results, terminates every `t6-spice-*` pod, and verifies `ACTIVE_T6_SPICE_PODS: 0`.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import secrets
import tarfile
import time
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
STATE_PATH = REPO_ROOT / "results" / "t6_spice_runpod_state.json"
IMAGE = "hpretl/iic-osic-tools:latest"

# Cost-capped <= $0.40/hr SECURE pods with >= 8 vCPUs for fast parallel ngspice-47!
POD_GPU_PRIORITY = [
    ("NVIDIA RTX 4000 Ada Generation", "SECURE", 12, 32),  # $0.28/hr
    ("NVIDIA RTX A5000", "SECURE", 12, 32),                # $0.27/hr
    ("NVIDIA RTX A4500", "SECURE", 12, 32),                # $0.25/hr
    ("NVIDIA RTX A4000", "SECURE", 12, 32),                # $0.25/hr
    ("NVIDIA RTX 4000 Ada Generation", "SECURE", 8, 24),
    ("NVIDIA RTX A5000", "SECURE", 8, 24),
    ("NVIDIA RTX A4500", "SECURE", 8, 24),
    ("NVIDIA RTX A4000", "SECURE", 8, 24),
]

AGENT_CODE = r'''
import http.server, io, json, math, os, shutil, socketserver, subprocess, tarfile
from pathlib import Path

TOKEN = os.environ["JOB_TOKEN"]
WORK = Path("/workspace/t6_spice")
WORK.mkdir(parents=True, exist_ok=True)
PROCS = {}

def cgroup_cpus() -> int:
    try:
        txt = Path("/sys/fs/cgroup/cpu.max").read_text().strip().split()
        if txt[0] != "max":
            return max(1, int(math.floor(int(txt[0]) / int(txt[1]))))
    except Exception:
        pass
    return max(1, os.cpu_count() or 4)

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
            self._json({
                "ok": True, "nproc": os.cpu_count(), "cgroup_cpus": cgroup_cpus(),
                "ngspice": shutil.which("ngspice"), "magic": shutil.which("magic"),
            })
        elif self.path == "/status":
            lp = WORK / "job.log"
            tail = "\n".join(lp.read_text(errors="replace").splitlines()[-25:]) if lp.exists() else ""
            done = (WORK / "ALL_DONE").exists()
            alive = {k: (p.poll() is None) for k, p in PROCS.items()}
            self._json({"done": done, "alive": alive, "loadavg": os.getloadavg(), "log_tail": tail})
        elif self.path == "/download":
            out_dir = WORK / "out"
            buf = io.BytesIO()
            with tarfile.open(fileobj=buf, mode="w:gz") as tf:
                if out_dir.exists():
                    tf.add(str(out_dir), arcname="out")
                if (WORK / "job.log").exists():
                    tf.add(str(WORK / "job.log"), arcname="job.log")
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
        body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
        if self.path == "/upload":
            with tarfile.open(fileobj=io.BytesIO(body), mode="r:gz") as tf:
                tf.extractall(str(WORK))
            self._json({"ok": True, "bytes": len(body)})
        elif self.path == "/exec":
            req = json.loads(body.decode())
            lp = open(WORK / "job.log", "ab")
            p = subprocess.Popen(["bash", "-lc", req["cmd"]], cwd=str(WORK), stdout=lp, stderr=subprocess.STDOUT)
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
        except Exception:
            if attempt < 3:
                time.sleep(3 * (attempt + 1))
                continue
            raise
    raise RuntimeError("GraphQL failed")


def api_call(pod_id: str, token: str, path: str, data: bytes | None = None, timeout: int = 180) -> bytes:
    req = urllib.request.Request(
        f"https://{pod_id}-8080.proxy.runpod.net{path}",
        data=data,
        headers={"X-Token": token, "User-Agent": "curl/8.0"},
        method="POST" if data is not None else "GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def deploy_pod(name: str, token: str) -> dict:
    assert name.startswith("t6-spice-"), "SPICE pod name must start with t6-spice-"
    m = "mutation($input: PodFindAndDeployOnDemandInput!) { podFindAndDeployOnDemand(input: $input) { id name costPerHr machine { gpuDisplayName } } }"
    b64_agent = base64.b64encode(AGENT_CODE.encode()).decode()
    docker_args = f"--skip bash -lc 'echo {b64_agent} | base64 -d > /tmp/agent.py && python3 -u /tmp/agent.py'"
    last_err = None
    for gpu_id, cloud_type, min_vcpu, min_ram in POD_GPU_PRIORITY:
        try:
            inp = {
                "cloudType": cloud_type, "gpuCount": 1, "volumeInGb": 20, "containerDiskInGb": 50,
                "minVcpuCount": min_vcpu, "minMemoryInGb": min_ram, "gpuTypeId": gpu_id,
                "name": name, "imageName": IMAGE, "dockerArgs": docker_args,
                "ports": "8080/http", "volumeMountPath": "/workspace",
                "env": [{"key": "JOB_TOKEN", "value": token}],
            }
            pod = gql(m, {"input": inp})["podFindAndDeployOnDemand"]
            print(f"  [DEPLOYED] {name} -> {pod['id']} | {pod.get('machine', {}).get('gpuDisplayName', gpu_id)} @ ${float(pod['costPerHr']):.2f}/hr", flush=True)
            return pod
        except Exception as e:
            last_err = e
            print(f"  [SKIP] {name} on {gpu_id}: {str(e)[:80]}", flush=True)
    raise RuntimeError(f"Could not deploy {name}: {last_err}")


def terminate_pod(pod_id: str) -> None:
    gql("mutation($id: String!) { podTerminate(input: { podId: $id }) }", {"id": pod_id})
    print(f"  [TERMINATED] {pod_id}", flush=True)


def run_remote_spice(name: str, ckpt_paths: list[str], n_dies: int, n_imgs: int, n_tran: int, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    token = secrets.token_hex(16)
    pod = deploy_pod(name, token)
    pod_id = pod["id"]
    state = json.loads(STATE_PATH.read_text()) if STATE_PATH.exists() else {}
    state[name] = {"id": pod_id, "token": token, "status": "PROVISIONING", "cost_per_hr": float(pod.get("costPerHr") or 0)}
    STATE_PATH.write_text(json.dumps(state, indent=2))

    try:
        # Wait for HTTP agent health
        t0 = time.perf_counter()
        cg_cpus = 4
        while time.perf_counter() - t0 < 480:
            try:
                h = json.loads(api_call(pod_id, token, "/health", timeout=15).decode())
                if h.get("ok"):
                    cg_cpus = int(h.get("cgroup_cpus", 4))
                    print(f"[{name}] READY: {h}", flush=True)
                    break
            except Exception:
                pass
            time.sleep(8)
        else:
            raise RuntimeError(f"{name} timed out waiting for /health")

        # Upload payload
        tar_p = Path(f"/tmp/{name}_payload.tar.gz")
        with tarfile.open(tar_p, "w:gz") as tf:
            tf.add(REPO_ROOT / "spice_verify" / "verify_t6_conv_spice.py", arcname="spice_verify/verify_t6_conv_spice.py")
            tf.add(REPO_ROOT / "spice_verify" / "mnist_stratified_1000.npz", arcname="spice_verify/mnist_stratified_1000.npz")
            for cp in ckpt_paths:
                p = Path(cp)
                tf.add(p, arcname=f"ckpts/{p.name}")
        api_call(pod_id, token, "/upload", data=tar_p.read_bytes(), timeout=180)
        print(f"[{name}] Uploaded payload ({tar_p.stat().st_size//1024} KB), launching with workers={cg_cpus}...", flush=True)

        # Build bash job
        cmds = ["set -euo pipefail"]
        for cp in ckpt_paths:
            bn = Path(cp).name
            stem = Path(cp).stem
            cmds.append(
                f"python3 -u spice_verify/verify_t6_conv_spice.py --ckpt ckpts/{bn} "
                f"--mode both --n-dies {n_dies} --n-imgs {n_imgs} --n-tran {n_tran} "
                f"--workers {cg_cpus} --mnist-npz spice_verify/mnist_stratified_1000.npz "
                f"--out-dir out/{stem}"
            )
        cmds.append("touch ALL_DONE")
        api_call(pod_id, token, "/exec", data=json.dumps({"cmd": "\n".join(cmds)}).encode(), timeout=30)
        state[name]["status"] = "RUNNING"
        STATE_PATH.write_text(json.dumps(state, indent=2))

        # Poll until ALL_DONE or process stops
        while True:
            time.sleep(60)
            st = json.loads(api_call(pod_id, token, "/status", timeout=30).decode())
            print(f"\n[{name} {time.strftime('%H:%M:%S')}] done={st['done']} alive={st['alive']} load={st['loadavg']}\n{st['log_tail'][-600:]}", flush=True)
            if st["done"] or not st["alive"].get("main", False):
                raw_tar = api_call(pod_id, token, "/download", timeout=300)
                dl_p = out_dir / f"{name}_out.tar.gz"
                dl_p.write_bytes(raw_tar)
                with tarfile.open(dl_p, "r:gz") as tf:
                    tf.extractall(out_dir)
                print(f"[{name}] Downloaded results to {out_dir}", flush=True)
                break
    finally:
        terminate_pod(pod_id)
        state[name]["status"] = "TERMINATED"
        STATE_PATH.write_text(json.dumps(state, indent=2))
        d = gql("{ myself { pods { id name desiredStatus } } }")["myself"]["pods"]
        left = [p for p in d if str(p.get("name", "")).startswith("t6-spice-")]
        print(f"ACTIVE_T6_SPICE_PODS: {len(left)} {left}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", type=str, required=True)
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--n-dies", type=int, default=50)
    ap.add_argument("--n-imgs", type=int, default=100)
    ap.add_argument("--n-tran", type=int, default=16)
    ap.add_argument("--out-dir", type=str, required=True)
    args = ap.parse_args()
    run_remote_spice(args.name, args.ckpts, args.n_dies, args.n_imgs, args.n_tran, Path(args.out_dir))


if __name__ == "__main__":
    main()
