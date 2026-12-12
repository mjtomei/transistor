#!/usr/bin/env python3
"""RunPod Orchestrator for True Post-RC-PEX Native Foundry Monte Carlo (Xyce .sampling).

Runs 100% unmodified official foundry PDK models:
  - SKY130A: /foss/pdks/sky130A/libs.tech/ngspice/sky130.lib.spice {tt,ff,ss,fs,sf}_mm
  - ASAP7:   /foss/pdks/asap7/libs.tech/xyce/models/asap7.lib {tt,ff,ss} (with mm=1)
inside `hpretl/iic-osic-tools:latest` using Xyce `.sampling useExpr=true` + `.dc Vidx`
TABLE sweep + `-randseed`, verified 20x faster than ngspice alter-loop!

Usage:
  python3 spice_verify/runpod_rc_pex_mc.py launch --pods rc_sky130_m32 rc_sky130_m64_a rc_sky130_m64_b
  python3 spice_verify/runpod_rc_pex_mc.py status
  python3 spice_verify/runpod_rc_pex_mc.py pull
  python3 spice_verify/runpod_rc_pex_mc.py summarize
  python3 spice_verify/runpod_rc_pex_mc.py kill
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

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_ROOT = REPO_ROOT / "spice_verify" / "rc_pex_mc_50x100"
STATE_PATH = REPO_ROOT / "spice_verify" / "runpod_rc_pex_mc_state.json"
IMAGE = "hpretl/iic-osic-tools:latest"

# Fast SECURE Cloud high-vCPU pods first (reliable fast image pulls & dedicated vCPUs!)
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
]

# Pre-registered RC-PEX targets (each references its extracted true R+C(+Cc) PEX SPICE)
MODELS = {
    "sky130_mlp32": {
        "pdk": "sky130",
        "vdd_nom": 1.65,
        "pex_spice": "spice_verify/fullchip_sky130_rc_mlp32/sky130_mlp32_rcchip_rc_pex.spice",
        "prep_dir": "spice_verify/fullchip_sky130_rc_mlp32/rc_tran_1v65",
    },
    "sky130_mlp64": {
        "pdk": "sky130",
        "vdd_nom": 1.65,
        "pex_spice": "spice_verify/fullchip_sky130_rc_mlp64/sky130_mlp64_rcchip_rc_pex.spice",
        "prep_dir": "spice_verify/fullchip_sky130_rc_mlp64/rc_tran_1v65",
    },
    "asap7_mlp32": {
        "pdk": "asap7",
        "vdd_nom": 0.70,
        "pex_spice": "spice_verify/fullchip_asap7_rc_mlp32_pdn2/asap7_mlp32_pdn2_rc_pex.spice",
        "prep_dir": "spice_verify/fullchip_asap7_rc_mlp32_pdn2/rc_signoff",
    },
    "asap7_mlp64": {
        "pdk": "asap7",
        "vdd_nom": 0.70,
        "pex_spice": "spice_verify/fullchip_asap7_rc_mlp64_pdn2/asap7_mlp64_pdn2_rc_pex.spice",
        "prep_dir": "spice_verify/fullchip_asap7_rc_mlp64_pdn2/rc_signoff",
    },
}

POD_SPECS = {
    "rc_sky130_m32":   {"model": "sky130_mlp32", "die_start": 0,  "die_end": 50},
    "rc_sky130_m64_a": {"model": "sky130_mlp64", "die_start": 0,  "die_end": 25},
    "rc_sky130_m64_b": {"model": "sky130_mlp64", "die_start": 25, "die_end": 50},
    "rc_asap7_m32":    {"model": "asap7_mlp32",  "die_start": 0,  "die_end": 50},
    "rc_asap7_m64_a":  {"model": "asap7_mlp64",  "die_start": 0,  "die_end": 25},
    "rc_asap7_m64_b":  {"model": "asap7_mlp64",  "die_start": 25, "die_end": 50},
}

# Remote worker script executed inside /tmp/work on the RunPod container
WORKER_CODE = r'''
#!/usr/bin/env python3
import argparse, json, os, subprocess, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import numpy as np

def lib_card(pdk, corner):
    if pdk == "sky130":
        return f".lib /foss/pdks/sky130A/libs.tech/ngspice/sky130.lib.spice {corner}_mm"
    return f".lib /foss/pdks/asap7/libs.tech/xyce/models/asap7.lib {corner}"

def run_die(job_id, info, X, Y, out_dir, corner, temp_c, vdd, seed):
    out_json = out_dir / f"die_{job_id:03d}.json"
    if out_json.exists():
        return json.loads(out_json.read_text())
    pdk = info["pdk"]
    n_imgs = len(Y)
    in_ports = info["in_ports"]
    out_ports = info["out_ports"]
    vp = info.get("vdd_probe_nodes", [])[:12]
    vs = info.get("vss_probe_nodes", [])[:12]
    run_sub = out_dir / f"_d{job_id:03d}"
    run_sub.mkdir(parents=True, exist_ok=True)

    esrcs = ["Vidx idx 0 DC 0"]
    for p in in_ports:
        f = int(p[1:])
        tbl = " ".join(f"({k},{float(X[k, f]) * vdd:.5f})" for k in range(n_imgs))
        esrcs.append(f"E_{p} {p} 0 TABLE {{V(idx)}} = {tbl}")

    pnodes = ["V(idx)"] + [f"V({p})" for p in out_ports] + ["I(Vvdd)"] + [f"V({n})" for n in vp] + [f"V({n})" for n in vs]
    cir = [
        f"* Post-RC-PEX Native MC Die {job_id} ({pdk} {corner} T={temp_c:.1f}C Vdd={vdd:.4f}V seed={seed})",
        lib_card(pdk, corner),
        f".options device temp={temp_c:.2f}",
        ".options linsol type=klu tr_partition=0",
        ".options samples numsamples=1 sample_type=mc",
        ".sampling useExpr=true",
        f"Vvdd vdd 0 DC {vdd:.5f}",
        ".include /tmp/work/pex_flat_mc_dc.inc",
        *esrcs,
        f".dc Vidx 0 {n_imgs - 1} 1",
        ".print dc format=csv file=mc.csv " + " ".join(pnodes),
        ".end",
    ]
    (run_sub / "mc.cir").write_text("\n".join(cir) + "\n")
    t0 = time.perf_counter()
    env = dict(os.environ, HOME="/tmp")
    r = subprocess.run(["Xyce", "-randseed", str(seed), "-l", "mc.log", "mc.cir"], cwd=run_sub, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, timeout=5400)
    dt = time.perf_counter() - t0
    csv_p = run_sub / "mc.csv"
    if r.returncode != 0 or not csv_p.exists():
        tail = (run_sub / "mc.log").read_text()[-1200:] if (run_sub / "mc.log").exists() else r.stderr[-800:]
        raise RuntimeError(f"Die {job_id} failed: {tail}")

    lines = [l.strip() for l in csv_p.read_text().splitlines() if l.strip()]
    hdr = [h.strip() for h in lines[0].split(",")]
    arr = np.loadtxt(lines[1:], delimiter=",")
    if arr.ndim == 1: arr = arr[None, :]
    if arr.shape[0] != n_imgs:
        raise RuntimeError(f"Die {job_id}: expected {n_imgs} rows, got {arr.shape[0]}")
    vo = arr[:, 1:1+len(out_ports)]
    ivdd = np.abs(arr[:, 1+len(out_ports)])
    p_mw = float(np.mean(ivdd) * vdd * 1e3)
    vdd_cols = [i for i, h in enumerate(hdr) if h.upper().startswith("V(VDD.")]
    vss_cols = [i for i, h in enumerate(hdr) if h.upper().startswith("V(VSS.")]
    vdd_drop = float((vdd - arr[:, vdd_cols].min()) * 1e3) if vdd_cols else 0.0
    vss_bnc = float(arr[:, vss_cols].max() * 1e3) if vss_cols else 0.0
    preds = np.argmax(vo, axis=1)
    acc = float(np.mean(preds == Y) * 100.0)
    sv = np.sort(vo, axis=1)
    margin_mv = float(np.median((sv[:, -1] - sv[:, -2]) * 1e3))

    res = {
        "job_id": job_id, "corner": corner, "temp_c": round(temp_c, 2), "vdd": round(vdd, 5),
        "seed": seed, "n_imgs": n_imgs, "acc_pct": round(acc, 2), "p_mw": round(p_mw, 4),
        "margin_med_mv": round(margin_mv, 1),
        "vdd_drop_mv": round(vdd_drop, 2), "vss_bounce_mv": round(vss_bnc, 2),
        "ir_drop_mv": round(vdd_drop + vss_bnc, 2), "wall_s": round(dt, 2),
        "preds": [int(x) for x in preds],
    }
    out_json.write_text(json.dumps(res, indent=2))
    # Cleanup large scratch dir to keep container disk lean
    for fn in ("mc.csv", "mc.log", "mc.cir"):
        (run_sub / fn).unlink(missing_ok=True)
    return res

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--n-dies", type=int, default=50)
    ap.add_argument("--n-imgs", type=int, default=100)
    ap.add_argument("--die-start", type=int, default=0)
    ap.add_argument("--die-end", type=int, default=50)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    info = json.loads(Path("/tmp/work/pex_info.json").read_text())
    ds = np.load("/tmp/work/mnist_stratified_1000.npz")
    X, Y = ds["x"][:args.n_imgs], ds["y"][:args.n_imgs]
    pdk = info["pdk"]
    vdd_nom = float(info["vdd_nom"])

    rng = np.random.default_rng(20261211)
    c_choices = ["tt", "tt", "tt", "ff", "ss", "fs", "sf"] if pdk == "sky130" else ["tt", "tt", "ff", "ss"]
    t_lo, t_hi = (-40.0, 125.0) if pdk == "sky130" else (0.0, 100.0)
    all_jobs = []
    for j in range(args.n_dies):
        c = c_choices[j % len(c_choices)]
        tc = float(rng.uniform(t_lo, t_hi))
        vv = float(vdd_nom * rng.uniform(0.95, 1.05))
        seed = 20000 + j * 37
        all_jobs.append((j, c, tc, vv, seed))

    my_jobs = [jb for jb in all_jobs if args.die_start <= jb[0] < args.die_end]
    out_dir = Path("/tmp/work/out") / args.model
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[START] model={args.model} pdk={pdk} vdd_nom={vdd_nom} dies={args.die_start}..{args.die_end-1} ({len(my_jobs)} dies x {args.n_imgs} imgs) workers={args.workers}", flush=True)
    t0 = time.perf_counter()
    done = 0
    accs = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_die, j, info, X, Y, out_dir, c, tc, vv, seed) for (j, c, tc, vv, seed) in my_jobs]
        for fut in as_completed(futs):
            res = fut.result()
            done += 1
            accs.append(res["acc_pct"])
            print(f"  [{done:2d}/{len(my_jobs)}] die={res['job_id']:02d} ({res['corner']} T={res['temp_c']:5.1f}C V={res['vdd']:.3f}V) acc={res['acc_pct']:5.1f}% P={res['p_mw']:6.2f}mW IR={res['ir_drop_mv']:5.1f}mV mgn={res['margin_med_mv']:5.1f}mV ({res['wall_s']:.0f}s) | run_mean={np.mean(accs):.2f}%", flush=True)
    print(f"[DONE] {args.model}: {done} dies in {time.perf_counter()-t0:.1f}s | mean={np.mean(accs):.2f}% min={np.min(accs):.1f}%", flush=True)

if __name__ == "__main__":
    main()
'''.strip()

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
                "xyce": shutil.which("Xyce"),
            })
        elif self.path == "/status":
            out_dir = WORK / "out"
            files = sorted(str(p.relative_to(out_dir)) for p in out_dir.rglob("die_*.json")) if out_dir.exists() else []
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
                    for p in out_dir.rglob("die_*.json"):
                        tf.add(str(p), arcname=str(Path("out") / p.relative_to(out_dir)))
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
        except Exception:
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


def build_model_tar(model_name: str) -> Path:
    sys.path.insert(0, str(REPO_ROOT))
    from spice_verify.signoff_rc_pex_mc import prepare_rc_pex_netlists

    spec = MODELS[model_name]
    pex_p = REPO_ROOT / spec["pex_spice"]
    stage = Path(f"/tmp/rc_mc_stage_{model_name}")
    stage.mkdir(parents=True, exist_ok=True)
    info = prepare_rc_pex_netlists(pex_p, stage, spec["pdk"])
    assert info["n_resistors_raw"] > 0 and info["n_resistors_dc"] > 0, f"Zero-R audit failed for {model_name}!"
    info["vdd_nom"] = spec["vdd_nom"]
    (stage / "pex_info.json").write_text(json.dumps(info, indent=2))
    (stage / "worker.py").write_text(WORKER_CODE + "\n")
    mnist_src = REPO_ROOT / "spice_verify" / "mnist_stratified_1000.npz"
    (stage / "mnist_stratified_1000.npz").write_bytes(mnist_src.read_bytes())

    tar_path = Path(f"/tmp/rc_mc_payload_{model_name}.tar.gz")
    subprocess.run(
        ["tar", "-C", str(stage), "-czf", str(tar_path), "pex_flat_mc_dc.inc", "pex_info.json", "worker.py", "mnist_stratified_1000.npz"],
        check=True,
    )
    print(
        f"  [PAYLOAD] {model_name}: {tar_path.stat().st_size/1e6:.2f} MB | "
        f"FETs={info['n_fets']} R_raw={info['n_resistors_raw']} -> R_dc={info['n_resistors_dc']} C_pF={info['raw_tot_pF']}",
        flush=True,
    )
    return tar_path


def load_state() -> dict:
    return json.loads(STATE_PATH.read_text()) if STATE_PATH.exists() else {}


def save_state(st: dict) -> None:
    STATE_PATH.write_text(json.dumps(st, indent=2))


def cmd_launch(pod_names: list[str], n_imgs: int, n_dies: int) -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    state = load_state()
    models_needed = sorted({POD_SPECS[n]["model"] for n in pod_names})
    tars = {m: build_model_tar(m) for m in models_needed}

    for name in pod_names:
        if name in state and state[name].get("status") in ("RUNNING", "PROVISIONING"):
            continue
        token = secrets.token_hex(24)
        pod = deploy_pod(name, token)
        sp = POD_SPECS[name]
        state[name] = {
            "id": pod["id"],
            "token": token,
            "model": sp["model"],
            "pdk": MODELS[sp["model"]]["pdk"],
            "die_start": sp["die_start"],
            "die_end": sp["die_end"],
            "gpu": pod.get("machine", {}).get("gpuDisplayName", "?"),
            "cost_per_hr": float(pod.get("costPerHr") or 0),
            "status": "PROVISIONING",
            "deployed_at": time.time(),
        }
        save_state(state)

    pending = [n for n in pod_names if state[n]["status"] == "PROVISIONING"]
    t0 = time.perf_counter()
    while pending and time.perf_counter() - t0 < 660:
        for name in list(pending):
            info = state[name]
            try:
                h = json.loads(api_call(info["id"], info["token"], "/health", timeout=10).decode())
                if h.get("ok"):
                    pq = gql(
                        "query($id: String!) { pod(input: { podId: $id }) { vcpuCount memoryInGb } }",
                        {"id": info["id"]},
                    )["pod"]
                    nproc = int(pq.get("vcpuCount") or min(12, int(h["nproc"])))
                    mem_gb = int(pq.get("memoryInGb") or min(32, int(h["mem_avail_mb"]) // 1024))
                    print(f"  [READY] {name} ({info['id']}): container={nproc} vCPU / {mem_gb} GB (host={h['nproc']}c, {h.get('cpu_model','')})", flush=True)
                    info["nproc"] = nproc
                    info["mem_gb"] = mem_gb
                    api_call(info["id"], info["token"], "/upload", data=tars[info["model"]].read_bytes(), timeout=180)
                    # Xyce KLU uses ~0.8-1.5 GB RAM per worker; saturate container vCPUs safely!
                    gb_per_w = 2.0
                    n_workers = max(2, min(nproc, int(mem_gb // gb_per_w)))
                    job_cmd = (
                        f"set -euo pipefail\n"
                        f"cd /tmp/work\n"
                        f"python3 -u worker.py --model {info['model']} --n-dies {n_dies} --n-imgs {n_imgs} "
                        f"--die-start {info['die_start']} --die-end {info['die_end']} --workers {n_workers}\n"
                        f"touch /tmp/work/ALL_DONE\n"
                    )
                    api_call(info["id"], info["token"], "/exec", data=json.dumps({"cmd": job_cmd}).encode(), timeout=30)
                    info["status"] = "RUNNING"
                    info["workers"] = n_workers
                    save_state(state)
                    print(f"  [STARTED] {name}: workers={n_workers} model={info['model']} dies={info['die_start']}..{info['die_end']-1}", flush=True)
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
            print(f"  {name:18s} | TERMINATED")
            continue
        tot_hr += float(info.get("cost_per_hr", 0))
        try:
            st = json.loads(api_call(info["id"], info["token"], "/status", timeout=15).decode())
            exp = info["die_end"] - info["die_start"]
            la = [round(x, 1) for x in st.get("loadavg", [0, 0, 0])]
            print(f"  {name:18s} | {info['id']} | ${info['cost_per_hr']:.2f}/hr | {st['n_files']:2d}/{exp} dies | done={st['done']} | load={la}")
            tail = [l for l in st.get("log_tail", "").splitlines() if l.strip()]
            if tail:
                print(f"      last: {tail[-1][:120]}")
        except Exception as e:
            print(f"  {name:18s} | {info['id']} | status={info.get('status')} | err={str(e)[:70]}")
    print(f"Total active rate: ${tot_hr:.2f}/hr")


def cmd_pull() -> None:
    state = load_state()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    for name, info in state.items():
        if info.get("status") == "TERMINATED":
            continue
        try:
            gz = api_call(info["id"], info["token"], "/download", timeout=300)
            tmp = Path(f"/tmp/pull_rc_{name}.tar.gz")
            tmp.write_bytes(gz)
            subprocess.run(["tar", "-xzf", str(tmp), "-C", str(OUT_ROOT), "--strip-components=1"], check=True)
            tmp.unlink(missing_ok=True)
            print(f"  [PULLED] {name}: {len(gz)/1e6:.2f} MB extracted into {OUT_ROOT}", flush=True)
        except Exception as e:
            print(f"  [PULL ERR] {name}: {e}", flush=True)


def cmd_summarize() -> None:
    if not OUT_ROOT.exists():
        print("No output directory yet.")
        return
    for mdir in sorted(OUT_ROOT.iterdir()):
        if not mdir.is_dir():
            continue
        dies = [json.loads(p.read_text()) for p in sorted(mdir.glob("die_*.json"))]
        if not dies:
            continue
        accs = np.array([d["acc_pct"] for d in dies])
        ps = np.array([d["p_mw"] for d in dies])
        irs = np.array([d["ir_drop_mv"] for d in dies])
        mgns = np.array([d["margin_med_mv"] for d in dies])
        uniq_p = len({round(x, 3) for x in ps})
        print(f"=== {mdir.name} ({len(dies)} dies x {dies[0]['n_imgs']} imgs, unique_P={uniq_p}/{len(dies)}) ===")
        print(f"  Acc: mean={accs.mean():.2f}% std={accs.std():.2f}% | min={accs.min():.1f}% p05={np.percentile(accs,5):.1f}% p50={np.median(accs):.1f}% max={accs.max():.1f}%")
        print(f"  Yield: >=95%:{(accs>=95).mean()*100:.1f}% | >=96%:{(accs>=96).mean()*100:.1f}% | >=97%:{(accs>=97).mean()*100:.1f}% | >=98%:{(accs>=98).mean()*100:.1f}% | >=99%:{(accs>=99).mean()*100:.1f}%")
        print(f"  Power: mean={ps.mean():.2f} +/- {ps.std():.2f} mW (min={ps.min():.1f}, max={ps.max():.1f}) | IR_drop: med={np.median(irs):.1f}mV max={irs.max():.1f}mV | Med margin={np.median(mgns):.1f}mV")
        by_c = {}
        for d in dies:
            by_c.setdefault(d["corner"], []).append(d["acc_pct"])
        print("  By corner:", {k: f"{np.mean(v):.1f}% (min {np.min(v):.0f}%, n={len(v)})" for k, v in sorted(by_c.items())})


def cmd_kill(pod_names: list[str] | None = None) -> None:
    state = load_state()
    targets = pod_names if pod_names else list(state.keys())
    for name in targets:
        if name not in state:
            continue
        info = state[name]
        if info.get("status") != "TERMINATED":
            try:
                terminate_pod(info["id"])
            except Exception as e:
                print(f"  [KILL ERR] {name}: {e}")
            info["status"] = "TERMINATED"
    save_state(state)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["launch", "status", "pull", "summarize", "kill"])
    ap.add_argument("--pods", nargs="*", default=None)
    ap.add_argument("--n-imgs", type=int, default=100)
    ap.add_argument("--n-dies", type=int, default=50)
    args = ap.parse_args()
    if args.action == "launch":
        cmd_launch(args.pods or ["rc_sky130_m32", "rc_sky130_m64_a", "rc_sky130_m64_b"], args.n_imgs, args.n_dies)
    elif args.action == "status":
        cmd_status()
    elif args.action == "pull":
        cmd_pull()
    elif args.action == "summarize":
        cmd_summarize()
    elif args.action == "kill":
        cmd_kill(args.pods)


if __name__ == "__main__":
    main()
