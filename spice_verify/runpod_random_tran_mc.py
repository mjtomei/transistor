#!/usr/bin/env python3
"""RunPod Orchestrator for Random (Die, img_A -> img_B) True Post-R+C+Cc Transient MC.

Runs 100% unmodified official SkyWater SKY130A foundry mismatch models
(`/foss/pdks/sky130A/libs.tech/ngspice/sky130.lib.spice {tt,ff,ss,fs,sf}_mm`)
with Xyce 7.10 `.sampling useExpr=true -randseed <seed>` + `.tran` on the full
extracted `R+C+Cc` netlist (`pex_flat_nom.inc`).

Sample design (default N=100 independent transitions on full 10,000-img MNIST test set):
  - Samples 0..79: Random PVT+mismatch die (44% TT, 14% each FF/SS/FS/SF,
    T in [-40, 125]C, Vdd in 1.65V +- 5%) x random unseen (img_A -> img_B) pair
  - Samples 80..99: Dedicated worst-corner SS @ 125C / 1.5675V (-5%) + random Pelgrom
    mismatch x random unseen (img_A -> img_B) pair for tight worst-case STA-comparable latency.

Usage:
  python3 spice_verify/runpod_random_tran_mc.py launch --model sky130_mlp64 --n-pods 4 --n-samples 100
  python3 spice_verify/runpod_random_tran_mc.py status
  python3 spice_verify/runpod_random_tran_mc.py pull
  python3 spice_verify/runpod_random_tran_mc.py summarize
  python3 spice_verify/runpod_random_tran_mc.py kill
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import secrets
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
MNIST_10K = REPO_ROOT / "data" / "mnist.npz"
OUT_ROOT = REPO_ROOT / "spice_verify" / "rc_tran_random_mc"
STATE_PATH = REPO_ROOT / "spice_verify" / "runpod_random_tran_mc_state.json"
IMAGE = "hpretl/iic-osic-tools:latest"

# Strictly cost-capped (<= $0.40/hr) high-vCPU pods!
POD_GPU_PRIORITY = [
    ("NVIDIA RTX 4000 Ada Generation", "SECURE", 12, 32, 0.35),
    ("NVIDIA RTX A5000", "SECURE", 8, 24, 0.35),
    ("NVIDIA RTX A4000", "SECURE", 8, 24, 0.35),
    ("NVIDIA RTX 2000 Ada Generation", "SECURE", 8, 24, 0.35),
    ("NVIDIA GeForce RTX 3090", "COMMUNITY", 12, 32, 0.35),
    ("NVIDIA GeForce RTX 4090", "COMMUNITY", 12, 32, 0.40),
    ("NVIDIA RTX A5000", "COMMUNITY", 12, 32, 0.35),
    ("NVIDIA RTX A4000", "COMMUNITY", 12, 32, 0.35),
    ("NVIDIA GeForce RTX 3090", "COMMUNITY", 8, 24, 0.35),
    ("NVIDIA GeForce RTX 4090", "COMMUNITY", 8, 24, 0.40),
    ("NVIDIA RTX 4000 Ada Generation", "COMMUNITY", 8, 24, 0.35),
]

MODELS = {
    "sky130_mlp64": {
        "pex_nom": REPO_ROOT / "spice_verify" / "fullchip_sky130_rc_mlp64" / "rc_tran_1v65" / "pex_flat_nom.inc",
        "vdd_nom": 1.65,
        "t_win_ns": 25.0,
    },
    "sky130_mlp32": {
        "pex_nom": REPO_ROOT / "spice_verify" / "fullchip_sky130_rc_mlp32" / "rc_tran_1v65" / "pex_flat_nom.inc",
        "vdd_nom": 1.65,
        "t_win_ns": 20.0,
    },
}

WORKER_CODE = r'''
#!/usr/bin/env python3
import argparse, json, os, re, subprocess, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import numpy as np


def detect_cgroup_cpus() -> int:
    # Respect container CPU quota (never spawn 128 threads on a 12-vCPU pod!)
    try:
        p = Path("/sys/fs/cgroup/cpu.max")
        if p.exists():
            parts = p.read_text().strip().split()
            if parts[0] != "max":
                quota = int(parts[0])
                period = int(parts[1])
                return max(1, int(round(quota / period)))
    except Exception:
        pass
    try:
        q = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read_text().strip())
        per = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text().strip())
        if q > 0 and per > 0:
            return max(1, int(round(q / per)))
    except Exception:
        pass
    return max(1, min(os.cpu_count() or 8, 16))


def parse_ports(pex_inc: Path):
    in_set, out_set, vdd_set, vss_set = set(), set(), set(), set()
    with pex_inc.open() as f:
        for ln in f:
            toks = ln.strip().split()
            if len(toks) < 3:
                continue
            h = toks[0][0].lower()
            nodes = toks[1:5] if h in ("x", "m") else toks[1:3]
            for n in nodes:
                nl = n.lower()
                if nl.startswith("x") and nl[1:].isdigit():
                    in_set.add(nl)
                elif nl.startswith("vo") and nl[2:].isdigit():
                    out_set.add(nl)
                elif nl.startswith("vdd."):
                    vdd_set.add(nl)
                elif nl.startswith("vss."):
                    vss_set.add(nl)
    in_ports = sorted(in_set, key=lambda s: int(s[1:]))
    out_ports = sorted(out_set, key=lambda s: int(s[2:]))

    def sample(ns, k=16):
        if len(ns) <= k:
            return ns
        idx = np.linspace(0, len(ns) - 1, k, dtype=int)
        return [ns[i] for i in idx]

    return in_ports, out_ports, sample(sorted(vdd_set), 16), sample(sorted(vss_set), 16)


def run_one(job: dict, pex_inc: Path, X_sub: np.ndarray, ports_info, out_dir: Path, timeout_s: int = 10800):
    sid = int(job["sample_id"])
    out_json = out_dir / f"sample_{sid:03d}.json"
    if out_json.exists():
        return json.loads(out_json.read_text())

    in_ports, out_ports, vdd_probes, vss_probes = ports_info
    corner = job["corner"]
    temp_c = float(job["temp_c"])
    vdd = float(job["vdd"])
    seed = int(job["seed"])
    ia_loc = int(job["idx_a_local"])
    ib_loc = int(job["idx_b_local"])
    la = int(job["label_a"])
    lb = int(job["label_b"])
    t_init = 0.50
    t_rise = 0.25
    t_win = float(job["t_win_ns"])
    t_total = t_init + t_win

    run_sub = out_dir / f"_s{sid:03d}"
    run_sub.mkdir(parents=True, exist_ok=True)

    xa = X_sub[ia_loc]
    xb = X_sub[ib_loc]
    pwl_lines = []
    for p in in_ports:
        fidx = int(p[1:])
        va = float(xa[fidx]) * vdd
        vb = float(xb[fidx]) * vdd
        pwl_lines.append(
            f"V_{p} {p} 0 PWL(0 {va:.5f} {t_init:.3f}n {va:.5f} {t_init + t_rise:.3f}n {vb:.5f} {t_total:.3f}n {vb:.5f})"
        )

    load_lines = [f"Cload_{p} {p} 0 10.0f" for p in out_ports]
    vec_list = " ".join(
        [f"V({p})" for p in out_ports]
        + ["I(Vvdd)"]
        + [f"V({n})" for n in vdd_probes]
        + [f"V({n})" for n in vss_probes]
    )

    cir = [
        f"* Random Post-R+C+Cc Transient MC Sample {sid} ({corner}_mm T={temp_c:.1f}C Vdd={vdd:.4f}V seed={seed})",
        f".lib /foss/pdks/sky130A/libs.tech/ngspice/sky130.lib.spice {corner}_mm",
        f".options device temp={temp_c:.2f}",
        ".options linsol type=klu tr_partition=0",
        ".options timeint reltol=2e-3 abstol=1e-10 method=gear",
        ".options samples numsamples=1 sample_type=mc",
        ".sampling useExpr=true",
        f"Vvdd vdd 0 DC {vdd:.5f}",
        f".include {pex_inc}",
        *pwl_lines,
        *load_lines,
        f".tran 0.10n {t_total:.2f}n",
        f".print tran format=csv file=tran_out.csv {vec_list}",
        ".end",
    ]
    (run_sub / "sim.cir").write_text("\n".join(cir) + "\n")

    t0 = time.perf_counter()
    print(f"[START] s={sid:03d} ({job['group']}) {corner}_mm T={temp_c:5.1f}C V={vdd:.3f}V {la}->{lb}", flush=True)
    r = subprocess.run(
        ["Xyce", "-randseed", str(seed), "-l", "sim.log", "sim.cir"],
        cwd=str(run_sub),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout_s,
    )
    elapsed = time.perf_counter() - t0
    csv_path = run_sub / "tran_out.csv"
    if r.returncode != 0 or not csv_path.exists():
        tail = (run_sub / "sim.log").read_text(errors="replace")[-800:] if (run_sub / "sim.log").exists() else r.stderr[-600:]
        print(f"[FAIL] s={sid:03d} rc={r.returncode} ({elapsed:.0f}s): {tail}", flush=True)
        return {"sample_id": sid, "ok": False, "rc": r.returncode, "elapsed_s": round(elapsed, 1), "tail": tail}

    raw_lines = [ln.strip() for ln in csv_path.read_text().splitlines() if ln.strip()]
    hdr = [h.strip() for h in raw_lines[0].split(",")]
    mat = np.loadtxt(raw_lines[1:], delimiter=",")
    t_ns = mat[:, 0] * 1e9
    vo = mat[:, 1 : 1 + len(out_ports)]
    ivdd = np.abs(mat[:, 1 + len(out_ports)])
    vdd_cols = [i for i, h in enumerate(hdr) if h.upper().startswith("V(VDD.")]
    vss_cols = [i for i, h in enumerate(hdr) if h.upper().startswith("V(VSS.")]

    # State A (DCOP t=0)
    va_out = vo[0]
    pred_a = int(np.argmax(va_out))
    sva = np.sort(va_out)
    margin_a_mv = float((sva[-1] - sva[-2]) * 1e3)
    p_dc_a_mw = float(ivdd[0] * vdd * 1e3)
    vdd_drop_a = float((vdd - mat[0, vdd_cols].min()) * 1e3) if vdd_cols else 0.0
    vss_bnc_a = float(mat[0, vss_cols].max() * 1e3) if vss_cols else 0.0

    # Transition window [t_init, t_total]
    mask = t_ns >= (t_init - 1e-6)
    tk = t_ns[mask] - t_init
    vk = vo[mask]
    ik = ivdd[mask]
    v_start = vk[0]
    v_end = vk[-1]
    pred_b = int(np.argmax(v_end))
    svb = np.sort(v_end)
    margin_b_mv = float((svb[-1] - svb[-2]) * 1e3)
    p_dc_b_mw = float(ik[-1] * vdd * 1e3)
    vdd_drop_b = float((vdd - mat[mask][-1, vdd_cols].min()) * 1e3) if vdd_cols else 0.0
    vss_bnc_b = float(mat[mask][-1, vss_cols].max() * 1e3) if vss_cols else 0.0

    dv = np.abs(v_end - v_start)
    err = np.abs(vk - v_end[None, :])
    sig = dv >= 0.02
    if np.any(sig):
        rel = np.max(err[:, sig] / dv[None, sig], axis=1)
        uns = np.where(rel > 0.05)[0]
        t95 = float(tk[uns[-1]]) if len(uns) else float(tk[0])
        # Also compute 90% settling for diagnostic insight
        uns90 = np.where(rel > 0.10)[0]
        t90 = float(tk[uns90[-1]]) if len(uns90) else float(tk[0])
    else:
        t95, t90 = 0.0, 0.0

    last2 = tk >= (t_win - 2.0)
    drift_last2_mv = float(np.max(np.abs(vk[last2] - v_end[None, :])) * 1e3) if np.any(last2) else 0.0

    step_preds = np.argmax(vk, axis=1)
    wrong = np.where(step_preds != pred_b)[0]
    t_arg = float(tk[wrong[-1] + 1]) if (len(wrong) and wrong[-1] + 1 < len(tk)) else (float(tk[-1]) if len(wrong) else 0.0)

    em95 = tk <= max(t95, 0.2)
    e95_pj = float(np.trapezoid(ik[em95] * vdd, tk[em95] * 1e-9) * 1e12) if np.sum(em95) >= 2 else float(ik[-1] * vdd * max(t95, 0.2) * 1e-9 * 1e12)
    ema = tk <= max(t_arg, 0.2)
    earg_pj = float(np.trapezoid(ik[ema] * vdd, tk[ema] * 1e-9) * 1e12) if np.sum(ema) >= 2 else float(ik[-1] * vdd * max(t_arg, 0.2) * 1e-9 * 1e12)
    p_avg_t95_mw = float(np.trapezoid(ik[em95] * vdd, tk[em95]) / max(tk[em95][-1], 1e-6) * 1e3) if np.sum(em95) >= 2 else p_dc_b_mw

    # Clean up bulky files after extracting metrics
    csv_path.unlink(missing_ok=True)
    (run_sub / "sim.cir").unlink(missing_ok=True)
    (run_sub / "sim.log").unlink(missing_ok=True)

    res = {
        "sample_id": sid,
        "ok": True,
        "group": job["group"],
        "corner": corner,
        "temp_c": round(temp_c, 2),
        "vdd": round(vdd, 5),
        "seed": seed,
        "mnist_idx_a": int(job["mnist_idx_a"]),
        "mnist_idx_b": int(job["mnist_idx_b"]),
        "label_a": la,
        "label_b": lb,
        "pred_a": pred_a,
        "pred_b": pred_b,
        "correct_a": bool(pred_a == la),
        "correct_b": bool(pred_b == lb),
        "t_arg_ns": round(t_arg, 3),
        "t90_ns": round(t90, 3),
        "t95_ns": round(t95, 3),
        "e_t95_pj": round(e95_pj, 2),
        "e_targ_pj": round(earg_pj, 2),
        "p_dc_a_mw": round(p_dc_a_mw, 6),
        "p_dc_b_mw": round(p_dc_b_mw, 6),
        "p_avg_t95_mw": round(p_avg_t95_mw, 3),
        "margin_a_mv": round(margin_a_mv, 1),
        "margin_b_mv": round(margin_b_mv, 1),
        "ir_a_mv": round(vdd_drop_a + vss_bnc_a, 2),
        "ir_b_mv": round(vdd_drop_b + vss_bnc_b, 2),
        "drift_last2ns_mv": round(drift_last2_mv, 2),
        "elapsed_s": round(elapsed, 1),
    }
    out_json.write_text(json.dumps(res, indent=2))
    print(
        f"[DONE] s={sid:03d} ({job['group']} {corner}@{temp_c:.0f}C) {la}->{lb} ok=({int(res['correct_a'])},{int(res['correct_b'])}) | "
        f"t_arg={t_arg:.2f}ns t95={t95:.2f}ns E={e95_pj:.1f}pJ P={p_avg_t95_mw:.1f}mW IR={res['ir_b_mv']:.1f}mV drift={drift_last2_mv:.1f}mV ({elapsed:.0f}s)",
        flush=True,
    )
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--pex", type=Path, required=True)
    ap.add_argument("--x-npz", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=0)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    jobs = json.loads(args.manifest.read_text())
    X_sub = np.load(args.x_npz)["x"]
    ports_info = parse_ports(args.pex)
    n_workers = args.workers if args.workers > 0 else detect_cgroup_cpus()
    print(f"[WORKER] {len(jobs)} jobs | cgroup_cpus={detect_cgroup_cpus()} | using workers={n_workers}", flush=True)

    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        futs = [ex.submit(run_one, j, args.pex, X_sub, ports_info, args.out_dir) for j in jobs]
        for fut in as_completed(futs):
            try:
                fut.result()
            except Exception as e:
                print(f"[ERROR] {e}", flush=True)

    (args.out_dir.parent / "ALL_DONE").write_text("done\n")
    print("[WORKER] ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
'''.strip()


AGENT_CODE = r'''
import http.server, io, json, os, shutil, socketserver, subprocess, tarfile
from pathlib import Path

WORK = Path("/tmp/work")
WORK.mkdir(parents=True, exist_ok=True)
TOKEN = os.environ["AGENT_TOKEN"]
PROCS = {}


def detect_cgroup_cpus():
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
    return os.cpu_count() or 8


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
                "cgroup_cpus": detect_cgroup_cpus(),
                "host_cpus": os.cpu_count(),
                "cpu_model": cpu_model,
                "mem_total_mb": mem.get("MemTotal", 0),
                "mem_avail_mb": mem.get("MemAvailable", 0),
                "loadavg": os.getloadavg(),
                "xyce": shutil.which("Xyce"),
            })
        elif self.path == "/status":
            out_dir = WORK / "out"
            files = sorted(str(p.relative_to(out_dir)) for p in out_dir.rglob("sample_*.json")) if out_dir.exists() else []
            lp = WORK / "job.log"
            log_tail = "\n".join(lp.read_text(errors="replace").splitlines()[-30:]) if lp.exists() else ""
            done = (WORK / "ALL_DONE").exists()
            alive = {k: (p.poll() is None) for k, p in PROCS.items()}
            self._json({"done": done, "n_files": len(files), "files": files, "alive": alive, "loadavg": os.getloadavg(), "log_tail": log_tail})
        elif self.path == "/download":
            out_dir = WORK / "out"
            buf = io.BytesIO()
            with tarfile.open(fileobj=buf, mode="w:gz") as tf:
                if out_dir.exists():
                    for p in out_dir.rglob("sample_*.json"):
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


def api_call(pod_id: str, token: str, path: str, data: bytes | None = None, timeout: int = 120) -> bytes:
    last_err = None
    for attempt in range(6):
        try:
            req = urllib.request.Request(
                f"https://{pod_id}-8080.proxy.runpod.net{path}",
                data=data,
                headers={"X-Token": token, "User-Agent": "curl/8.0"},
                method="POST" if data is not None else "GET",
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except Exception as e:
            last_err = e
            if attempt < 5:
                time.sleep(3 * (attempt + 1))
                continue
    raise last_err


def deploy_pod(name: str, token: str) -> dict:
    m = """
    mutation($input: PodFindAndDeployOnDemandInput!) {
      podFindAndDeployOnDemand(input: $input) { id name costPerHr machine { gpuDisplayName } }
    }
    """
    b64_agent = base64.b64encode(AGENT_CODE.encode()).decode()
    docker_args = f"--skip bash -lc 'echo {b64_agent} | base64 -d > /tmp/agent.py && python3 -u /tmp/agent.py'"
    last_err = None
    for gpu_id, cloud_type, min_vcpu, min_ram, max_price in POD_GPU_PRIORITY:
        try:
            inp = {
                "cloudType": cloud_type,
                "gpuCount": 1,
                "volumeInGb": 20,
                "containerDiskInGb": 50,
                "minVcpuCount": min_vcpu,
                "minMemoryInGb": min_ram,
                "gpuTypeId": gpu_id,
                "name": name,
                "imageName": IMAGE,
                "dockerArgs": docker_args,
                "ports": "8080/http",
                "volumeMountPath": "/workspace",
                "env": [{"key": "AGENT_TOKEN", "value": token}],
            }
            pod = gql(m, {"input": inp})["podFindAndDeployOnDemand"]
            if float(pod["costPerHr"]) > max_price + 0.05:
                # Terminate immediately if price exceeded cap
                gql("mutation($i: PodTerminateInput!) { podTerminate(input: $i) }", {"i": {"podId": pod["id"]}})
                raise RuntimeError(f"Exceeded price cap: ${pod['costPerHr']}/hr > ${max_price}/hr")
            print(f"  Deployed {name}: id={pod['id']} ({pod['machine']['gpuDisplayName']} {cloud_type} ${pod['costPerHr']}/hr)", flush=True)
            return pod
        except Exception as e:
            last_err = e
            print(f"    skip {gpu_id} ({cloud_type}): {str(e)[:90]}", flush=True)
    raise RuntimeError(f"All cost-capped GPU types failed for {name}: {last_err}")


def wait_for_agent(pod_id: str, token: str, timeout_s: int = 900) -> dict:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            res = json.loads(api_call(pod_id, token, "/health", timeout=15).decode())
            if res.get("ok"):
                return res
        except Exception:
            pass
        time.sleep(8)
    raise TimeoutError(f"Pod {pod_id} agent did not come up in {timeout_s}s")


def build_random_manifest(model: str, n_samples: int, n_ss_tail: int, seed_base: int = 202612) -> tuple[list[dict], np.ndarray]:
    ds = np.load(MNIST_10K)
    x_test = ds["x_test"].reshape(-1, 784).astype(np.float32) / 255.0
    y_test = ds["y_test"].astype(np.int64)
    n_test = len(y_test)

    rng = np.random.default_rng(seed_base)
    cfg = MODELS[model]
    vdd_nom = cfg["vdd_nom"]
    t_win = cfg["t_win_ns"]

    n_pvt = n_samples - n_ss_tail
    # Exact 44% TT, 14% each FF/SS/FS/SF corner mix for PVT group
    corners_pvt = (
        ["tt"] * int(round(n_pvt * 0.44))
        + ["ff"] * int(round(n_pvt * 0.14))
        + ["ss"] * int(round(n_pvt * 0.14))
        + ["fs"] * int(round(n_pvt * 0.14))
        + ["sf"] * int(round(n_pvt * 0.14))
    )
    while len(corners_pvt) < n_pvt:
        corners_pvt.append("tt")
    corners_pvt = corners_pvt[:n_pvt]
    rng.shuffle(corners_pvt)

    # Pick distinct random (img_A, img_B) with label_A != label_B from full 10k MNIST
    used_indices = []
    idx_to_local: dict[int, int] = {}

    def reg_idx(gi: int) -> int:
        if gi not in idx_to_local:
            idx_to_local[gi] = len(used_indices)
            used_indices.append(gi)
        return idx_to_local[gi]

    jobs = []
    for sid in range(n_samples):
        ia = int(rng.integers(0, n_test))
        while True:
            ib = int(rng.integers(0, n_test))
            if y_test[ib] != y_test[ia]:
                break
        ia_loc = reg_idx(ia)
        ib_loc = reg_idx(ib)
        if sid < n_pvt:
            group = "pvt_mc"
            corner = corners_pvt[sid]
            temp_c = float(rng.uniform(-40.0, 125.0))
            vdd = float(vdd_nom * rng.uniform(0.95, 1.05))
        else:
            group = "ss_worst"
            corner = "ss"
            temp_c = 125.0
            vdd = float(vdd_nom * 0.95)  # 1.5675V (-5% worst-case low Vdd)
        jobs.append({
            "sample_id": sid,
            "group": group,
            "corner": corner,
            "temp_c": round(temp_c, 2),
            "vdd": round(vdd, 5),
            "seed": seed_base + 1000 + sid * 37,
            "mnist_idx_a": ia,
            "mnist_idx_b": ib,
            "idx_a_local": ia_loc,
            "idx_b_local": ib_loc,
            "label_a": int(y_test[ia]),
            "label_b": int(y_test[ib]),
            "t_win_ns": t_win,
        })

    X_sub = x_test[used_indices]
    return jobs, X_sub


def cmd_launch(args) -> None:
    model = args.model
    out_model = OUT_ROOT / model
    out_model.mkdir(parents=True, exist_ok=True)
    jobs, X_sub = build_random_manifest(model, args.n_samples, args.n_ss_tail)
    (out_model / "manifest.json").write_text(json.dumps(jobs, indent=2))
    x_npz_path = out_model / "x_subset.npz"
    np.savez_compressed(x_npz_path, x=X_sub)
    print(f"Built manifest: {len(jobs)} random (die, img_A->img_B) transitions ({len(X_sub)} unique 10k-MNIST digits)", flush=True)

    # Filter out any already completed locally
    todo = [j for j in jobs if not (out_model / f"sample_{j['sample_id']:03d}.json").exists()]
    print(f"Remaining to run: {len(todo)}/{len(jobs)}", flush=True)

    # Deploy pods
    state = {"model": model, "n_samples": len(jobs), "pods": {}}
    pod_infos = []
    for i in range(args.n_pods):
        pname = f"rtmc-{model.split('_')[-1]}-{i}"
        tok = secrets.token_hex(16)
        pod = deploy_pod(pname, tok)
        state["pods"][pname] = {"pod_id": pod["id"], "token": tok, "costPerHr": pod["costPerHr"], "gpu": pod["machine"]["gpuDisplayName"]}
        pod_infos.append((pname, pod["id"], tok))
        STATE_PATH.write_text(json.dumps(state, indent=2))

    # Wait for all agents and read true cgroup_cpus for proportional sharding!
    weights = []
    for pname, pid, tok in pod_infos:
        print(f"Waiting for agent on {pname} ({pid})...", flush=True)
        h = wait_for_agent(pid, tok)
        cpus = max(1, int(h.get("cgroup_cpus", 8)))
        state["pods"][pname]["cgroup_cpus"] = cpus
        state["pods"][pname]["cpu_model"] = h.get("cpu_model", "")
        weights.append(cpus)
        print(f"  READY {pname}: cgroup_cpus={cpus} (host={h.get('host_cpus')}) mem={h.get('mem_avail_mb')}MB cpu={h.get('cpu_model')}", flush=True)
    STATE_PATH.write_text(json.dumps(state, indent=2))

    # Assign jobs proportionally to cgroup_cpus (interleaving pvt_mc and ss_worst evenly!)
    tot_w = sum(weights)
    shards = [[] for _ in pod_infos]
    # Weighted round-robin assignment
    rem = list(weights)
    pi = 0
    for j in todo:
        while rem[pi] <= 0:
            pi = (pi + 1) % len(pod_infos)
            if all(r <= 0 for r in rem):
                rem = list(weights)
        shards[pi].append(j)
        rem[pi] -= 1
        pi = (pi + 1) % len(pod_infos)

    pex_path = MODELS[model]["pex_nom"]
    for (pname, pid, tok), shard in zip(pod_infos, shards):
        state["pods"][pname]["n_assigned"] = len(shard)
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tf:
            tf.add(str(pex_path), arcname="pex_flat_nom.inc")
            tf.add(str(x_npz_path), arcname="x_subset.npz")
            wb = WORKER_CODE.encode()
            ti = tarfile.TarInfo("worker.py")
            ti.size = len(wb)
            tf.addfile(ti, io.BytesIO(wb))
            mb = json.dumps(shard).encode()
            ti2 = tarfile.TarInfo("manifest.json")
            ti2.size = len(mb)
            tf.addfile(ti2, io.BytesIO(mb))
        up = json.loads(api_call(pid, tok, "/upload", buf.getvalue(), timeout=180).decode())
        cmd = "python3 -u /tmp/work/worker.py --manifest /tmp/work/manifest.json --pex /tmp/work/pex_flat_nom.inc --x-npz /tmp/work/x_subset.npz --out-dir /tmp/work/out"
        ex = json.loads(api_call(pid, tok, "/exec", json.dumps({"cmd": cmd}).encode()).decode())
        print(f"  LAUNCHED {pname}: {len(shard)} jobs (upload={up['bytes']/1e6:.2f}MB, pid={ex['pid']})", flush=True)
    STATE_PATH.write_text(json.dumps(state, indent=2))
    print(f"\nFleet active: {len(pod_infos)} pods, {tot_w} total cgroup vCPUs, ${sum(float(v['costPerHr']) for v in state['pods'].values()):.2f}/hr", flush=True)


def cmd_status(args) -> None:
    state = json.loads(STATE_PATH.read_text())
    tot_done = 0
    tot_assigned = 0
    for pname, info in state["pods"].items():
        try:
            st = json.loads(api_call(info["pod_id"], info["token"], "/status", timeout=20).decode())
            n = st["n_files"]
            na = info.get("n_assigned", 0)
            tot_done += n
            tot_assigned += na
            print(f"\n=== {pname} ({info['pod_id']}, {info.get('cgroup_cpus')} vCPU, ${info['costPerHr']}/hr) ===")
            print(f"  progress={n}/{na} | done={st['done']} | alive={st['alive']} | load={st['loadavg']}")
            for ln in st["log_tail"].splitlines()[-8:]:
                print("   ", ln)
        except Exception as e:
            print(f"\n=== {pname} ({info['pod_id']}) ERROR: {e} ===")
    print(f"\nTOTAL FLEET PROGRESS: {tot_done}/{tot_assigned}")


def cmd_pull(args) -> None:
    state = json.loads(STATE_PATH.read_text())
    out_model = OUT_ROOT / state["model"]
    out_model.mkdir(parents=True, exist_ok=True)
    pulled = 0
    for pname, info in state["pods"].items():
        try:
            data = api_call(info["pod_id"], info["token"], "/download", timeout=120)
            with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tf:
                for m in tf.getmembers():
                    if m.isfile() and m.name.endswith(".json"):
                        bn = Path(m.name).name
                        (out_model / bn).write_bytes(tf.extractfile(m).read())
                        pulled += 1
            print(f"  Pulled from {pname}: OK", flush=True)
        except Exception as e:
            print(f"  Pull {pname} failed: {e}", flush=True)
    have = len(list(out_model.glob("sample_*.json")))
    print(f"Total unique samples saved in {out_model}: {have}/{state['n_samples']}", flush=True)


def cmd_summarize(args) -> None:
    model = args.model or json.loads(STATE_PATH.read_text())["model"]
    out_model = OUT_ROOT / model
    rows = [json.loads(p.read_text()) for p in sorted(out_model.glob("sample_*.json"))]
    rows = [r for r in rows if r.get("ok")]
    if not rows:
        print("No completed samples yet.")
        return

    def stats(sub, label):
        if not sub:
            return {}
        t95 = np.array([r["t95_ns"] for r in sub])
        t90 = np.array([r["t90_ns"] for r in sub])
        targ = np.array([r["t_arg_ns"] for r in sub])
        e95 = np.array([r["e_t95_pj"] for r in sub])
        earg = np.array([r["e_targ_pj"] for r in sub])
        pavg = np.array([r["p_avg_t95_mw"] for r in sub])
        irb = np.array([r["ir_b_mv"] for r in sub])
        drift = np.array([r["drift_last2ns_mv"] for r in sub])
        acc_b = np.mean([r["correct_b"] for r in sub]) * 100.0
        acc_all = np.mean([r["correct_a"] for r in sub] + [r["correct_b"] for r in sub]) * 100.0
        uniq_p = len({round(r["p_dc_a_mw"], 5) for r in sub})
        s = {
            "n": len(sub),
            "unique_P": uniq_p,
            "acc_b_pct": round(float(acc_b), 2),
            "acc_ab_pct": round(float(acc_all), 2),
            "t_arg_ns": {"mean": round(float(targ.mean()), 2), "p50": round(float(np.median(targ)), 2), "p95": round(float(np.percentile(targ, 95)), 2), "max": round(float(targ.max()), 2)},
            "t90_ns": {"mean": round(float(t90.mean()), 2), "p50": round(float(np.median(t90)), 2), "p95": round(float(np.percentile(t90, 95)), 2), "max": round(float(t90.max()), 2)},
            "t95_ns": {"mean": round(float(t95.mean()), 2), "p50": round(float(np.median(t95)), 2), "p95": round(float(np.percentile(t95, 95)), 2), "max": round(float(t95.max()), 2)},
            "e_t95_pj": {"mean": round(float(e95.mean()), 1), "p50": round(float(np.median(e95)), 1), "p95": round(float(np.percentile(e95, 95)), 1), "max": round(float(e95.max()), 1)},
            "e_targ_pj": {"mean": round(float(earg.mean()), 1), "p50": round(float(np.median(earg)), 1)},
            "p_avg_mw": {"mean": round(float(pavg.mean()), 1), "p50": round(float(np.median(pavg)), 1), "max": round(float(pavg.max()), 1)},
            "ir_b_mv": {"med": round(float(np.median(irb)), 1), "p95": round(float(np.percentile(irb, 95)), 1), "max": round(float(irb.max()), 1)},
            "drift_last2ns_max_mv": round(float(drift.max()), 2),
        }
        print(f"\n=== {label} (n={s['n']}, uniqP={uniq_p}/{s['n']}) ===")
        print(f"  10k-MNIST Acc: B={s['acc_b_pct']:.2f}% | A+B={s['acc_ab_pct']:.2f}% ({2*s['n']} unseen digits)")
        print(f"  t_arg (ns):    mean={s['t_arg_ns']['mean']:.2f} | p50={s['t_arg_ns']['p50']:.2f} | p95={s['t_arg_ns']['p95']:.2f} | max={s['t_arg_ns']['max']:.2f}")
        print(f"  t95   (ns):    mean={s['t95_ns']['mean']:.2f} | p50={s['t95_ns']['p50']:.2f} | p95={s['t95_ns']['p95']:.2f} | max={s['t95_ns']['max']:.2f}")
        print(f"  E(t95)(pJ):    mean={s['e_t95_pj']['mean']:.1f} | p50={s['e_t95_pj']['p50']:.1f} | p95={s['e_t95_pj']['p95']:.1f} | max={s['e_t95_pj']['max']:.1f}")
        print(f"  E(targ)(pJ):   mean={s['e_targ_pj']['mean']:.1f} | P_avg={s['p_avg_mw']['mean']:.1f}mW (max {s['p_avg_mw']['max']:.1f}mW)")
        print(f"  IR drop (mV):  med={s['ir_b_mv']['med']:.1f} | p95={s['ir_b_mv']['p95']:.1f} | max={s['ir_b_mv']['max']:.1f} | max_drift2ns={s['drift_last2ns_max_mv']:.2f}mV")
        return s

    summary = {
        "model": model,
        "pvt_mc": stats([r for r in rows if r["group"] == "pvt_mc"], f"{model} RANDOM PVT+MISMATCH MC"),
        "ss_worst": stats([r for r in rows if r["group"] == "ss_worst"], f"{model} WORST-CORNER SS@125C/1.5675V"),
        "tt_only": stats([r for r in rows if r["corner"] == "tt"], f"{model} TT SUBSET"),
        "all": stats(rows, f"{model} ALL COMBINED"),
    }
    (out_model / "summary.json").write_text(json.dumps(summary, indent=2))


def cmd_kill(args) -> None:
    state = json.loads(STATE_PATH.read_text()) if STATE_PATH.exists() else {"pods": {}}
    for pname, info in state.get("pods", {}).items():
        try:
            gql("mutation($i: PodTerminateInput!) { podTerminate(input: $i) }", {"i": {"podId": info["pod_id"]}})
            print(f"  Terminated {pname} ({info['pod_id']})", flush=True)
        except Exception as e:
            print(f"  Terminate {pname} err: {e}", flush=True)
    # Verify ACTIVE_PODS == 0 via GraphQL
    me = gql("{ myself { clientBalance pods { id name desiredStatus costPerHr } } }")["myself"]
    print(f"ACTIVE_PODS: {len(me['pods'])} -> {me['pods']} | Balance: ${me['clientBalance']:.2f}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_l = sub.add_parser("launch")
    p_l.add_argument("--model", default="sky130_mlp64", choices=list(MODELS.keys()))
    p_l.add_argument("--n-pods", type=int, default=4)
    p_l.add_argument("--n-samples", type=int, default=100)
    p_l.add_argument("--n-ss-tail", type=int, default=20)
    sub.add_parser("status")
    sub.add_parser("pull")
    p_s = sub.add_parser("summarize")
    p_s.add_argument("--model", default="")
    sub.add_parser("kill")
    args = ap.parse_args()
    {"launch": cmd_launch, "status": cmd_status, "pull": cmd_pull, "summarize": cmd_summarize, "kill": cmd_kill}[args.cmd](args)


if __name__ == "__main__":
    main()
