#!/usr/bin/env python3
"""RunPod Orchestrator for Direct +-3sigma All-Corner x 200-Unseen-Image Closed-Layout Xyce Signoff.

Evaluates the hero SKY130 1.20 V (V_Emin) monolithic K = 3 lc8_k7s3 closed layout:
  - 100% UNREDUCED exact DC post-R+C+Cc PEX netlist (48,764 fingers, 189,809 exact DC resistors,
    full 2D VDD/VSS PDN mesh + M5 passive output shorting bus, 0 DRC / 100% LVS)
  - 100% UNMODIFIED foundry SKY130A models:
      /foss/pdks/sky130A/libs.tech/ngspice/sky130.lib.spice {tt,ss,ff,fs,sf}_mm
    with native AGAUSS Pelgrom local mismatch (.sampling useExpr=true, 195,056 random params)
  - 5 foundry +-3sigma PVT corners x 200 unbiased random stratified unseen MNIST images (seed=20261215):
      tt_27C  (tt_mm,  27 C, 1.20 V, seed=40001)
      ss_125C (ss_mm, 125 C, 1.08 V, seed=40002)
      ff_-40C (ff_mm, -40 C, 1.32 V, seed=40003)
      fs_-40C (fs_mm, -40 C, 1.20 V, seed=40004)
      sf_125C (sf_mm, 125 C, 1.20 V, seed=40005)
  - Each corner's 200 images are split into 20 chunks of 10 images with the EXACT SAME
    -randseed so all 200 images of each corner evaluate the identical physical 48,764-FET die.
  - Strict RunPod hygiene: only touches `v2k3-xyce-*` pods, auto-terminates each pod the moment
    its 20/20 chunks complete, and verifies ACTIVE_V2K3_PODS == 0 via GraphQL.

Usage:
  python3 spice_verify/runpod_sky130_v120_k3_3sigma.py run-all
  python3 spice_verify/runpod_sky130_v120_k3_3sigma.py launch
  python3 spice_verify/runpod_sky130_v120_k3_3sigma.py status
  python3 spice_verify/runpod_sky130_v120_k3_3sigma.py pull
  python3 spice_verify/runpod_sky130_v120_k3_3sigma.py summarize
  python3 spice_verify/runpod_sky130_v120_k3_3sigma.py kill
  python3 spice_verify/runpod_sky130_v120_k3_3sigma.py verify-clean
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
MODEL_DIR = REPO_ROOT / "spice_verify" / "fullchip_v2k3_sky130_v120_lc8_k7s3_k3"
PEX_DC_INC = MODEL_DIR / "rc_signoff_dc5c" / "pex_flat_mc_dc.inc"
REF_CIR = MODEL_DIR / "rc_signoff_dc5c" / "_mc_d000" / "mc.cir"
MNIST_200 = MODEL_DIR / "mnist_unseen_200_seed20261215.npz"
GPU_REF_JSON = MODEL_DIR / "sky130_v120_k3_gpu_ref200.json"
OUT_ROOT = MODEL_DIR / "rc_signoff_3sigma_200img_chunks"
SUMMARY_JSON = MODEL_DIR / "rc_signoff_3sigma_200img.json"
STATE_PATH = REPO_ROOT / "spice_verify" / "runpod_sky130_v120_k3_3sigma_state.json"

IMAGE = "hpretl/iic-osic-tools:latest"
POD_PREFIX = "v2k3-xyce-"

# 5 foundry +-3sigma PVT corners, 1 dedicated pod per corner, 20 chunks x 10 imgs = 200 imgs each
CORNER_SPECS = {
    "v2k3-xyce-tt": {"cname": "tt_27C",  "corner": "tt", "temp_c":  27.0, "vdd": 1.20, "seed": 40001},
    "v2k3-xyce-ss": {"cname": "ss_125C", "corner": "ss", "temp_c": 125.0, "vdd": 1.08, "seed": 40002},
    "v2k3-xyce-ff": {"cname": "ff_-40C", "corner": "ff", "temp_c": -40.0, "vdd": 1.32, "seed": 40003},
    "v2k3-xyce-fs": {"cname": "fs_-40C", "corner": "fs", "temp_c": -40.0, "vdd": 1.20, "seed": 40004},
    "v2k3-xyce-sf": {"cname": "sf_125C", "corner": "sf", "temp_c": 125.0, "vdd": 1.20, "seed": 40005},
}

# Prefer high-RAM/vCPU CPU instances first (~$0.35-0.65/hr, 16-32 vCPU, 64-128 GB RAM),
# then fall back to SECURE high-RAM GPU pods if CPU flavors are out of stock.
CPU_INSTANCE_PRIORITY = [
    "cpu5g-16-64",
    "cpu3g-16-64",
    "cpu5g-32-128",
    "cpu3g-32-128",
    "cpu5m-16-128",
    "cpu3m-16-128",
    "cpu5c-16-32",
    "cpu3c-16-32",
]

GPU_FALLBACK_PRIORITY = [
    ("NVIDIA RTX A4500", "SECURE", 12, 48),
    ("NVIDIA RTX A5000", "SECURE", 12, 48),
    ("NVIDIA RTX 4000 Ada Generation", "SECURE", 12, 48),
    ("NVIDIA A40", "SECURE", 9, 48),
    ("NVIDIA RTX PRO 4000 Blackwell", "SECURE", 8, 48),
    ("NVIDIA L4", "SECURE", 8, 48),
    ("NVIDIA RTX A6000", "SECURE", 8, 48),
    ("NVIDIA RTX A4500", "SECURE", 8, 24),
    ("NVIDIA RTX A4000", "SECURE", 8, 24),
    ("NVIDIA RTX 4000 Ada Generation", "SECURE", 8, 24),
    ("NVIDIA RTX A5000", "SECURE", 8, 24),
    ("NVIDIA RTX A4500", "COMMUNITY", 8, 32),
    ("NVIDIA RTX A5000", "COMMUNITY", 8, 32),
]

WORKER_CODE = r'''
#!/usr/bin/env python3
import argparse, json, os, subprocess, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import numpy as np

def run_chunk(chunk_idx, img_start, img_end, info, X, Y, out_dir, cname, corner, temp_c, vdd, seed):
    out_json = out_dir / f"chunk_{chunk_idx:02d}.json"
    if out_json.exists():
        return json.loads(out_json.read_text())
    X_sub = X[img_start:img_end]
    Y_sub = Y[img_start:img_end]
    n_imgs = len(Y_sub)
    in_ports = info["in_ports"]
    out_ports = info["out_ports"]
    vp = info.get("vdd_probe_nodes", [])[:12]
    vs = info.get("vss_probe_nodes", [])[:12]

    run_sub = out_dir / f"_c{chunk_idx:02d}"
    run_sub.mkdir(parents=True, exist_ok=True)

    esrcs = ["Vidx idx 0 DC 0"]
    for p in in_ports:
        f = int(p[1:])
        tbl = " ".join(f"({k},{float(X_sub[k, f]) * vdd:.5f})" for k in range(n_imgs))
        esrcs.append(f"E_{p} {p} 0 TABLE {{V(idx)}} = {tbl}")

    pnodes = (
        ["V(idx)"]
        + [f"V({p})" for p in out_ports]
        + ["I(Vvdd)"]
        + [f"V({n})" for n in vp]
        + [f"V({n})" for n in vs]
    )
    cir = [
        f"* Monolithic K=3 SKY130 1.20V Unreduced Post-RC-PEX MC ({cname} {corner}_mm T={temp_c:.1f}C Vdd={vdd:.4f}V seed={seed} imgs={img_start}..{img_end-1})",
        f".lib /foss/pdks/sky130A/libs.tech/ngspice/sky130.lib.spice {corner}_mm",
        f".options device temp={temp_c:.2f}",
        ".options linsol type=klu tr_partition=0",
        ".options nonlin maxstep=60 continuation=gmin",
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
    r = subprocess.run(
        ["Xyce", "-randseed", str(seed), "-l", "mc.log", "mc.cir"],
        cwd=run_sub, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, timeout=7200,
    )
    dt = time.perf_counter() - t0
    csv_p = run_sub / "mc.csv"
    if r.returncode != 0 or not csv_p.exists():
        tail = (run_sub / "mc.log").read_text(errors="replace")[-1200:] if (run_sub / "mc.log").exists() else r.stderr[-800:]
        raise RuntimeError(f"Chunk {chunk_idx} ({cname}) failed (rc={r.returncode}): {tail}")

    lines = [l.strip() for l in csv_p.read_text().splitlines() if l.strip()]
    hdr = [h.strip() for h in lines[0].split(",")]
    arr = np.loadtxt(lines[1:], delimiter=",")
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.shape[0] != n_imgs:
        raise RuntimeError(f"Chunk {chunk_idx} ({cname}): expected {n_imgs} rows, got {arr.shape[0]}")

    vo = arr[:, 1:1 + len(out_ports)]
    ivdd = np.abs(arr[:, 1 + len(out_ports)])
    p_mw_imgs = ivdd * vdd * 1e3
    vdd_cols = [i for i, h in enumerate(hdr) if h.upper().startswith("V(VDD.")]
    vss_cols = [i for i, h in enumerate(hdr) if h.upper().startswith("V(VSS.")]
    vdd_drop = float((vdd - arr[:, vdd_cols].min()) * 1e3) if vdd_cols else 0.0
    vss_bnc = float(arr[:, vss_cols].max() * 1e3) if vss_cols else 0.0
    preds = np.argmax(vo, axis=1)
    correct = int((preds == Y_sub).sum())
    sv = np.sort(vo, axis=1)
    margins_mv = (sv[:, -1] - sv[:, -2]) * 1e3

    res = {
        "chunk_idx": chunk_idx,
        "img_start": img_start,
        "img_end": img_end,
        "cname": cname,
        "corner": corner,
        "temp_c": round(temp_c, 2),
        "vdd": round(vdd, 5),
        "seed": seed,
        "n_imgs": n_imgs,
        "correct": correct,
        "acc_pct": round(float(correct / n_imgs * 100.0), 2),
        "p_mw_mean": round(float(np.mean(p_mw_imgs)), 4),
        "p_mw_imgs": [round(float(x), 3) for x in p_mw_imgs],
        "margin_med_mv": round(float(np.median(margins_mv)), 1),
        "margins_mv": [round(float(x), 2) for x in margins_mv],
        "vdd_drop_mv": round(vdd_drop, 2),
        "vss_bounce_mv": round(vss_bnc, 2),
        "ir_drop_mv": round(vdd_drop + vss_bnc, 2),
        "wall_s": round(dt, 2),
        "y_true": [int(x) for x in Y_sub],
        "preds": [int(x) for x in preds],
        "vo_v": np.round(vo, 5).tolist(),
    }
    out_json.write_text(json.dumps(res, indent=2))
    for fn in ("mc.csv", "mc.log", "mc.cir", "mc.cir.res"):
        (run_sub / fn).unlink(missing_ok=True)
    return res

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cname", required=True)
    ap.add_argument("--corner", required=True)
    ap.add_argument("--temp-c", type=float, required=True)
    ap.add_argument("--vdd", type=float, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--chunk-size", type=int, default=10)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    info = json.loads(Path("/tmp/work/pex_info.json").read_text())
    ds = np.load("/tmp/work/mnist_unseen_200.npz")
    X, Y = ds["x"], ds["y"]
    n_tot = len(Y)
    chunks = []
    for ci, s in enumerate(range(0, n_tot, args.chunk_size)):
        chunks.append((ci, s, min(s + args.chunk_size, n_tot)))

    out_dir = Path("/tmp/work/out") / args.cname
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[START] {args.cname} ({args.corner}_mm T={args.temp_c}C V={args.vdd}V seed={args.seed}) | {len(chunks)} chunks x {args.chunk_size} imgs | workers={args.workers}", flush=True)
    t0 = time.perf_counter()
    done = 0
    tot_corr = 0
    tot_imgs = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [
            ex.submit(run_chunk, ci, s, e, info, X, Y, out_dir, args.cname, args.corner, args.temp_c, args.vdd, args.seed)
            for (ci, s, e) in chunks
        ]
        for fut in as_completed(futs):
            res = fut.result()
            done += 1
            tot_corr += res["correct"]
            tot_imgs += res["n_imgs"]
            print(
                f"  [{done:2d}/{len(chunks)}] chunk={res['chunk_idx']:02d} ({res['img_start']:3d}..{res['img_end']-1:3d}) "
                f"{res['correct']}/{res['n_imgs']} P={res['p_mw_mean']:.1f}mW IR={res['ir_drop_mv']:.1f}mV "
                f"mgn={res['margin_med_mv']:.1f}mV ({res['wall_s']:.0f}s) | cum={tot_corr}/{tot_imgs} ({tot_corr/tot_imgs*100:.2f}%)",
                flush=True,
            )
    print(f"[DONE] {args.cname}: {tot_corr}/{tot_imgs} ({tot_corr/tot_imgs*100:.2f}%) in {time.perf_counter()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()
'''.strip()

AGENT_CODE = r'''
import http.server, io, json, os, shutil, socketserver, subprocess, tarfile
from pathlib import Path

TOKEN = os.environ["JOB_TOKEN"]
WORK = Path("/tmp/work")
WORK.mkdir(parents=True, exist_ok=True)
PROCS = {}

def get_cgroup_vcpus():
    try:
        p = Path("/sys/fs/cgroup/cpu.max")
        if p.exists():
            parts = p.read_text().strip().split()
            if parts[0] != "max":
                return max(1, int(round(int(parts[0]) / int(parts[1]))))
    except Exception:
        pass
    try:
        q = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read_text().strip())
        per = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text().strip())
        if q > 0 and per > 0:
            return max(1, int(round(q / per)))
    except Exception:
        pass
    return os.cpu_count() or 4

def get_cgroup_mem_mb():
    for path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            p = Path(path)
            if p.exists():
                v = p.read_text().strip()
                if v != "max":
                    iv = int(v)
                    if iv < (1 << 50):
                        return iv // (1024 * 1024)
        except Exception:
            pass
    return 0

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
            cg_mem = get_cgroup_mem_mb()
            eff_mem = min(cg_mem, mem.get("MemAvailable", 0)) if cg_mem > 0 else mem.get("MemAvailable", 0)
            self._json({
                "ok": True,
                "nproc_host": os.cpu_count(),
                "nproc_cg": get_cgroup_vcpus(),
                "cpu_model": cpu_model,
                "mem_total_mb": mem.get("MemTotal", 0),
                "mem_avail_mb": mem.get("MemAvailable", 0),
                "mem_cg_mb": cg_mem,
                "mem_eff_mb": eff_mem,
                "loadavg": os.getloadavg(),
                "xyce": shutil.which("Xyce"),
            })
        elif self.path == "/status":
            out_dir = WORK / "out"
            files = sorted(str(p.relative_to(out_dir)) for p in out_dir.rglob("chunk_*.json")) if out_dir.exists() else []
            log_tail = ""
            lp = WORK / "job.log"
            if lp.exists():
                log_tail = "\n".join(lp.read_text(errors="replace").splitlines()[-30:])
            done = (WORK / "ALL_DONE").exists()
            alive = {k: (p.poll() is None) for k, p in PROCS.items()}
            self._json({"done": done, "n_files": len(files), "files": files, "alive": alive, "loadavg": os.getloadavg(), "log_tail": log_tail})
        elif self.path == "/download":
            out_dir = WORK / "out"
            buf = io.BytesIO()
            with tarfile.open(fileobj=buf, mode="w:gz") as tf:
                if out_dir.exists():
                    for p in out_dir.rglob("chunk_*.json"):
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
    assert name.startswith(POD_PREFIX), f"Pod name must start with {POD_PREFIX}"
    b64_agent = base64.b64encode(AGENT_CODE.encode()).decode()
    docker_args = f"--skip bash -lc 'echo {b64_agent} | base64 -d > /tmp/agent.py && python3 -u /tmp/agent.py'"
    last_err = None

    # 1) Try cheap high-RAM CPU pods first
    m_cpu = """
    mutation($input: deployCpuPodInput!) {
      deployCpuPod(input: $input) { id name costPerHr vcpuCount memoryInGb }
    }
    """
    for inst_id in CPU_INSTANCE_PRIORITY:
        try:
            inp = {
                "cloudType": "SECURE",
                "containerDiskInGb": 40,
                "instanceId": inst_id,
                "name": name,
                "imageName": IMAGE,
                "dockerArgs": docker_args,
                "ports": "8080/http",
                "env": [{"key": "JOB_TOKEN", "value": token}],
            }
            pod = gql(m_cpu, {"input": inp})["deployCpuPod"]
            print(
                f"  [DEPLOYED-CPU] {name} -> {pod['id']} | {inst_id} "
                f"({pod.get('vcpuCount')}vCPU/{pod.get('memoryInGb')}GB) @ ${float(pod.get('costPerHr') or 0):.2f}/hr",
                flush=True,
            )
            return pod
        except Exception as e:
            last_err = e
            print(f"  [SKIP-CPU] {name} on {inst_id}: {str(e)[:90]}", flush=True)

    # 2) Fallback to SECURE/COMMUNITY GPU pods
    m_gpu = """
    mutation($input: PodFindAndDeployOnDemandInput!) {
      podFindAndDeployOnDemand(input: $input) { id name costPerHr vcpuCount memoryInGb machine { gpuDisplayName } }
    }
    """
    for gpu_id, cloud_type, min_vcpu, min_ram in GPU_FALLBACK_PRIORITY:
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
            pod = gql(m_gpu, {"input": inp})["podFindAndDeployOnDemand"]
            print(
                f"  [DEPLOYED-GPU] {name} -> {pod['id']} | {pod.get('machine', {}).get('gpuDisplayName', gpu_id)} "
                f"({cloud_type}, {pod.get('vcpuCount')}vCPU/{pod.get('memoryInGb')}GB) @ ${float(pod.get('costPerHr') or 0):.2f}/hr",
                flush=True,
            )
            return pod
        except Exception as e:
            last_err = e
            print(f"  [SKIP-GPU] {name} on {gpu_id} ({cloud_type},{min_vcpu}c/{min_ram}G): {str(e)[:90]}", flush=True)

    raise RuntimeError(f"Could not deploy {name}: {last_err}")


def terminate_pod(pod_id: str) -> None:
    gql("mutation($id: String!) { podTerminate(input: { podId: $id }) }", {"id": pod_id})
    print(f"  [TERMINATED] {pod_id}", flush=True)


def build_payload_tar() -> Path:
    assert PEX_DC_INC.exists(), f"Missing {PEX_DC_INC}"
    assert REF_CIR.exists(), f"Missing {REF_CIR}"
    assert MNIST_200.exists(), f"Missing {MNIST_200}"

    cir_lines = REF_CIR.read_text().splitlines()
    in_ports = [l.split()[1] for l in cir_lines if l.startswith("E_x")]
    print_line = [l for l in cir_lines if l.startswith(".print dc")][0]
    toks = print_line.split()
    out_ports = [t[2:-1] for t in toks if t.startswith("V(vo")]
    vdd_probes = [t[2:-1] for t in toks if t.startswith("V(vdd.")]
    vss_probes = [t[2:-1] for t in toks if t.startswith("V(vss.")]
    assert len(in_ports) == 644 and len(out_ports) == 10

    info = {
        "pdk": "sky130",
        "cell": "v2k3_sky130_v120_lc8_k7s3_k3",
        "n_fets": 48764,
        "n_resistors_dc": 189809,
        "in_ports": in_ports,
        "out_ports": out_ports,
        "vdd_probe_nodes": vdd_probes,
        "vss_probe_nodes": vss_probes,
    }

    stage = Path("/tmp/v2k3_sky130_v120_k3_stage")
    stage.mkdir(parents=True, exist_ok=True)
    (stage / "pex_flat_mc_dc.inc").write_bytes(PEX_DC_INC.read_bytes())
    (stage / "pex_info.json").write_text(json.dumps(info, indent=2))
    (stage / "worker.py").write_text(WORKER_CODE + "\n")
    (stage / "mnist_unseen_200.npz").write_bytes(MNIST_200.read_bytes())

    tar_path = Path("/tmp/v2k3_sky130_v120_k3_payload.tar.gz")
    subprocess.run(
        ["tar", "-C", str(stage), "-czf", str(tar_path),
         "pex_flat_mc_dc.inc", "pex_info.json", "worker.py", "mnist_unseen_200.npz"],
        check=True,
    )
    print(f"  [PAYLOAD] {tar_path} ({tar_path.stat().st_size/1e6:.2f} MB) | 48,764 FETs, 189,809 exact DC R, 200 unseen imgs", flush=True)
    return tar_path


def load_state() -> dict:
    return json.loads(STATE_PATH.read_text()) if STATE_PATH.exists() else {}


def save_state(st: dict) -> None:
    STATE_PATH.write_text(json.dumps(st, indent=2))


def cmd_launch(pod_names: list[str], chunk_size: int = 10) -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    state = load_state()
    tar_path = build_payload_tar()
    tar_bytes = tar_path.read_bytes()

    for name in pod_names:
        if name in state and state[name].get("status") in ("RUNNING", "PROVISIONING", "DONE"):
            continue
        token = secrets.token_hex(24)
        pod = deploy_pod(name, token)
        sp = CORNER_SPECS[name]
        state[name] = {
            "id": pod["id"],
            "token": token,
            "cname": sp["cname"],
            "corner": sp["corner"],
            "temp_c": sp["temp_c"],
            "vdd": sp["vdd"],
            "seed": sp["seed"],
            "cost_per_hr": float(pod.get("costPerHr") or 0),
            "vcpu_rp": pod.get("vcpuCount"),
            "mem_rp": pod.get("memoryInGb"),
            "status": "PROVISIONING",
            "deployed_at": time.time(),
        }
        save_state(state)

    pending = [n for n in pod_names if state[n]["status"] == "PROVISIONING"]
    t0 = time.perf_counter()
    while pending and time.perf_counter() - t0 < 720:
        for name in list(pending):
            info = state[name]
            try:
                h = json.loads(api_call(info["id"], info["token"], "/health", timeout=10).decode())
                if h.get("ok"):
                    pq = gql(
                        "query($id: String!) { pod(input: { podId: $id }) { vcpuCount memoryInGb } }",
                        {"id": info["id"]},
                    )["pod"] or {}
                    nproc_rp = int(pq.get("vcpuCount") or info.get("vcpu_rp") or 8)
                    mem_rp = int(pq.get("memoryInGb") or info.get("mem_rp") or 32)
                    nproc = min(nproc_rp, int(h.get("nproc_cg") or nproc_rp))
                    mem_eff_gb = min(mem_rp, max(8, int(h.get("mem_eff_mb") or mem_rp * 1024) // 1024))
                    # Unreduced 48,764-FET / 281,982-unknown KLU uses ~6.0 GB RAM per Xyce worker.
                    # Budget 8.0 GB/worker so we NEVER hit container cgroup OOM!
                    n_workers = max(2, min(nproc, int(mem_eff_gb // 8.0), 20))
                    print(
                        f"  [READY] {name} ({info['id']}): vCPU={nproc} (rp={nproc_rp}, host={h.get('nproc_host')}) "
                        f"RAM={mem_eff_gb}GB (rp={mem_rp}GB) {h.get('cpu_model','')} -> workers={n_workers}",
                        flush=True,
                    )
                    info["nproc"] = nproc
                    info["mem_gb"] = mem_eff_gb
                    info["workers"] = n_workers
                    api_call(info["id"], info["token"], "/upload", data=tar_bytes, timeout=240)
                    job_cmd = (
                        f"set -euo pipefail\n"
                        f"cd /tmp/work\n"
                        f"python3 -u worker.py --cname {info['cname']} --corner {info['corner']} "
                        f"--temp-c {info['temp_c']} --vdd {info['vdd']} --seed {info['seed']} "
                        f"--chunk-size {chunk_size} --workers {n_workers}\n"
                        f"touch /tmp/work/ALL_DONE\n"
                    )
                    api_call(info["id"], info["token"], "/exec", data=json.dumps({"cmd": job_cmd}).encode(), timeout=30)
                    info["status"] = "RUNNING"
                    save_state(state)
                    print(f"  [STARTED] {name} ({info['cname']} {info['corner']}_mm T={info['temp_c']}C V={info['vdd']}V): workers={n_workers}", flush=True)
                    pending.remove(name)
            except Exception:
                pass
        if pending:
            time.sleep(10)
    if pending:
        print(f"  [WARN] Still provisioning after timeout: {pending}", flush=True)


def pull_one(name: str, info: dict) -> int:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    gz = api_call(info["id"], info["token"], "/download", timeout=300)
    tmp = Path(f"/tmp/pull_k3_{name}.tar.gz")
    tmp.write_bytes(gz)
    subprocess.run(["tar", "-xzf", str(tmp), "-C", str(OUT_ROOT), "--strip-components=1"], check=True)
    tmp.unlink(missing_ok=True)
    cdir = OUT_ROOT / info["cname"]
    n_c = len(list(cdir.glob("chunk_*.json"))) if cdir.exists() else 0
    print(f"  [PULLED] {name} ({info['cname']}): {len(gz)/1e3:.1f} KB -> {n_c} chunks on disk", flush=True)
    return n_c


def cmd_status() -> dict:
    state = load_state()
    tot_hr = 0.0
    statuses = {}
    for name, info in state.items():
        if info.get("status") in ("TERMINATED", "DONE"):
            cdir = OUT_ROOT / info["cname"]
            n_c = len(list(cdir.glob("chunk_*.json"))) if cdir.exists() else 0
            print(f"  {name:16s} ({info['cname']:7s}) | {info['status']:10s} | local={n_c:2d}/20 chunks")
            statuses[name] = {"status": info["status"], "done": True, "n_files": n_c}
            continue
        tot_hr += float(info.get("cost_per_hr", 0))
        try:
            st = json.loads(api_call(info["id"], info["token"], "/status", timeout=20).decode())
            la = [round(x, 1) for x in st.get("loadavg", [0, 0, 0])]
            alive = st.get("alive", {}).get("main", False)
            print(
                f"  {name:16s} ({info['cname']:7s}) | {info['id']} | ${info['cost_per_hr']:.2f}/hr | "
                f"{st['n_files']:2d}/20 chunks | done={st['done']} alive={alive} | load={la}"
            )
            tail = [l for l in st.get("log_tail", "").splitlines() if l.strip()]
            if tail:
                print(f"      last: {tail[-1][:130]}")
            statuses[name] = st
        except Exception as e:
            print(f"  {name:16s} ({info['cname']:7s}) | {info['id']} | status={info.get('status')} | err={str(e)[:70]}")
            statuses[name] = {"done": False, "err": str(e)}
    print(f"Total active rate: ${tot_hr:.2f}/hr", flush=True)
    return statuses


def cmd_pull() -> None:
    state = load_state()
    for name, info in state.items():
        if info.get("status") in ("TERMINATED", "DONE"):
            continue
        try:
            pull_one(name, info)
        except Exception as e:
            print(f"  [PULL ERR] {name}: {e}", flush=True)


def cmd_kill(pod_names: list[str] | None = None) -> None:
    state = load_state()
    targets = pod_names if pod_names else list(state.keys())
    for name in targets:
        if name not in state:
            continue
        info = state[name]
        if info.get("status") not in ("TERMINATED", "DONE"):
            try:
                terminate_pod(info["id"])
            except Exception as e:
                print(f"  [KILL ERR] {name}: {e}", flush=True)
            info["status"] = "TERMINATED"
    save_state(state)


def cmd_verify_clean() -> int:
    pods = gql("query { myself { pods { id name desiredStatus costPerHr } } }")["myself"]["pods"]
    ours = [p for p in pods if (p.get("name") or "").startswith(POD_PREFIX)]
    print(f"ACTIVE_V2K3_PODS = {len(ours)} (total account pods = {len(pods)})", flush=True)
    for p in ours:
        print(f"  [LEAK] {p['name']} ({p['id']}) status={p['desiredStatus']} ${p['costPerHr']}/hr", flush=True)
    return len(ours)


def cmd_summarize() -> dict:
    gpu_ref = json.loads(GPU_REF_JSON.read_text()) if GPU_REF_JSON.exists() else None
    summary = {
        "cell": "v2k3_sky130_v120_lc8_k7s3_k3",
        "pdk": "sky130A_unmodified_mm",
        "netlist": "unreduced_189809R_48764FET_post_RC_PEX",
        "seed_dataset": 20261215,
        "n_imgs_target": 200,
        "corners": {},
    }
    tot_evals = 0
    tot_match_gpu = 0
    all_dv_sq = []

    for sp in CORNER_SPECS.values():
        cname = sp["cname"]
        cdir = OUT_ROOT / cname
        if not cdir.exists():
            continue
        chunks = sorted(
            (json.loads(p.read_text()) for p in cdir.glob("chunk_*.json")),
            key=lambda d: d["img_start"],
        )
        if not chunks:
            continue
        y_true = np.array([y for c in chunks for y in c["y_true"]], dtype=np.int64)
        preds = np.array([p for c in chunks for p in c["preds"]], dtype=np.int64)
        vo = np.array([v for c in chunks for v in c["vo_v"]], dtype=np.float64)
        p_mw_imgs = np.array([x for c in chunks for x in c["p_mw_imgs"]], dtype=np.float64)
        margins = np.array([x for c in chunks for x in c["margins_mv"]], dtype=np.float64)
        n = len(y_true)
        correct = int((preds == y_true).sum())
        acc_pct = float(correct / n * 100.0)
        vdd_drop_max = max(c["vdd_drop_mv"] for c in chunks)
        vss_bnc_max = max(c["vss_bounce_mv"] for c in chunks)
        ir_max = max(c["ir_drop_mv"] for c in chunks)
        wall_sum = sum(c["wall_s"] for c in chunks)

        c_entry = {
            "corner": f"{sp['corner']}_mm",
            "temp_c": sp["temp_c"],
            "vdd": sp["vdd"],
            "seed": sp["seed"],
            "n_chunks": len(chunks),
            "n_imgs": n,
            "correct": correct,
            "acc_pct": round(acc_pct, 2),
            "p_dc_mw_mean": round(float(p_mw_imgs.mean()), 2),
            "p_dc_mw_std": round(float(p_mw_imgs.std()), 2),
            "margin_med_mv": round(float(np.median(margins)), 1),
            "margin_p10_mv": round(float(np.percentile(margins, 10)), 1),
            "vdd_drop_max_mv": round(vdd_drop_max, 2),
            "vss_bounce_max_mv": round(vss_bnc_max, 2),
            "ir_drop_max_mv": round(ir_max, 2),
            "cpu_wall_s_sum": round(wall_sum, 1),
        }

        if gpu_ref and cname in gpu_ref["corners"] and n == 200:
            gr = gpu_ref["corners"][cname]
            g_preds = np.array(gr["preds_200"], dtype=np.int64)
            g_vo = np.array(gr["vo_200_v"], dtype=np.float64)
            match = int((preds == g_preds).sum())
            dv_mv = (vo - g_vo) * 1e3
            dv_rms = float(np.sqrt(np.mean(dv_mv ** 2)))
            c_entry["gpu_acc_10k_pct"] = gr["acc_10k_pct"]
            c_entry["gpu_acc_200_pct"] = gr["acc_200_pct"]
            c_entry["gpu_xyce_class_match"] = match
            c_entry["gpu_xyce_class_match_pct"] = round(float(match / n * 100.0), 2)
            c_entry["gpu_xyce_v_rms_mv"] = round(dv_rms, 2)
            tot_evals += n
            tot_match_gpu += match
            all_dv_sq.append(dv_mv ** 2)

        summary["corners"][cname] = c_entry
        parity_str = (
            f" | GPU_200={c_entry['gpu_acc_200_pct']:.2f}% match={c_entry['gpu_xyce_class_match']}/200 "
            f"({c_entry['gpu_xyce_class_match_pct']:.2f}%) V_rms={c_entry['gpu_xyce_v_rms_mv']:.1f}mV"
            if "gpu_xyce_class_match" in c_entry else ""
        )
        print(
            f"  {cname:8s} ({c_entry['corner']:5s} T={sp['temp_c']:5.1f}C V={sp['vdd']:.2f}V): "
            f"{correct:3d}/{n:3d} ({acc_pct:6.2f}%) | P={c_entry['p_dc_mw_mean']:6.1f}mW | "
            f"mgn={c_entry['margin_med_mv']:5.1f}mV | IR={ir_max:4.1f}mV{parity_str}",
            flush=True,
        )

    if tot_evals > 0:
        summary["overall"] = {
            "total_evals": tot_evals,
            "min_corner_acc_pct": min(v["acc_pct"] for v in summary["corners"].values()),
            "mean_corner_acc_pct": round(float(np.mean([v["acc_pct"] for v in summary["corners"].values()])), 2),
            "gpu_xyce_match_total": tot_match_gpu,
            "gpu_xyce_match_pct": round(float(tot_match_gpu / tot_evals * 100.0), 2),
            "gpu_xyce_v_rms_mv": round(float(np.sqrt(np.mean(np.concatenate(all_dv_sq)))), 2),
        }
        ov = summary["overall"]
        print(
            f"\nOVERALL ({tot_evals} closed-layout K=3 Xyce evals): "
            f"min_corner={ov['min_corner_acc_pct']:.2f}%, mean_corner={ov['mean_corner_acc_pct']:.2f}% | "
            f"GPU==Xyce exact class match={ov['gpu_xyce_match_total']}/{tot_evals} ({ov['gpu_xyce_match_pct']:.2f}%), "
            f"V_rms={ov['gpu_xyce_v_rms_mv']:.2f} mV",
            flush=True,
        )

    SUMMARY_JSON.write_text(json.dumps(summary, indent=2))
    print(f"Saved {SUMMARY_JSON}", flush=True)
    return summary


def cmd_run_all(pod_names: list[str], chunk_size: int = 10, poll_s: int = 60, max_wait_s: int = 10800) -> None:
    try:
        cmd_launch(pod_names, chunk_size=chunk_size)
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < max_wait_s:
            state = load_state()
            active = [n for n in pod_names if state.get(n, {}).get("status") not in ("TERMINATED", "DONE")]
            if not active:
                break
            print(f"\n--- Poll @ {(time.perf_counter()-t0)/60:.1f} min (active={len(active)}) ---", flush=True)
            statuses = cmd_status()
            for name in active:
                st = statuses.get(name, {})
                info = state[name]
                if st.get("done") or st.get("n_files", 0) >= 20:
                    n_c = pull_one(name, info)
                    if n_c >= 20:
                        terminate_pod(info["id"])
                        info["status"] = "DONE"
                        save_state(state)
                        print(f"  [FINISHED & TERMINATED] {name} ({info['cname']}): 20/20 chunks saved!", flush=True)
                elif st.get("n_files", 0) > 0:
                    # Periodically checkpoint partial chunks locally so progress is never lost
                    try:
                        pull_one(name, info)
                    except Exception:
                        pass
            remaining = [n for n in pod_names if load_state().get(n, {}).get("status") not in ("TERMINATED", "DONE")]
            if not remaining:
                break
            time.sleep(poll_s)
    finally:
        # Always clean up any remaining v2k3-xyce-* pods on exit or error!
        state = load_state()
        for name, info in state.items():
            if info.get("status") not in ("TERMINATED", "DONE"):
                try:
                    pull_one(name, info)
                except Exception:
                    pass
                try:
                    terminate_pod(info["id"])
                except Exception as e:
                    print(f"  [FINAL KILL ERR] {name}: {e}", flush=True)
                info["status"] = "TERMINATED"
        save_state(state)
        cmd_verify_clean()
    cmd_summarize()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["run-all", "launch", "status", "pull", "summarize", "kill", "verify-clean"])
    ap.add_argument("--pods", nargs="*", default=None)
    ap.add_argument("--chunk-size", type=int, default=10)
    ap.add_argument("--poll-s", type=int, default=60)
    args = ap.parse_args()
    pods = args.pods or list(CORNER_SPECS.keys())

    if args.action == "run-all":
        cmd_run_all(pods, chunk_size=args.chunk_size, poll_s=args.poll_s)
    elif args.action == "launch":
        cmd_launch(pods, chunk_size=args.chunk_size)
    elif args.action == "status":
        cmd_status()
    elif args.action == "pull":
        cmd_pull()
    elif args.action == "summarize":
        cmd_summarize()
    elif args.action == "kill":
        cmd_kill(args.pods)
    elif args.action == "verify-clean":
        cmd_verify_clean()


if __name__ == "__main__":
    main()
