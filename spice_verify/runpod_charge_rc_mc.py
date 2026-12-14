#!/usr/bin/env python3
"""RunPod Orchestrator for Closed Post-R+C+Cc Parametric Yield MC on Zero-DC Charge-Domain
`sky130_charge_mlp128` (`784 -> 128 -> 10`, 14,438 foundry `cap_vpp_02p4x04p6` + 2,506 RVT FETs).

Runs 100% unmodified official SkyWater SKY130A foundry mismatch models:
  - `.lib /foss/pdks/sky130A/libs.tech/ngspice/sky130.lib.spice {tt,ff,ss,fs,sf}_mm`
  - `.include /foss/pdks/sky130A/libs.ref/sky130_fd_pr/spice/sky130_fd_pr__cap_vpp_02p4x04p6_m1m2_noshield.model.spice`
  - Xyce 7.10 `.sampling useExpr=true -randseed <seed>` on the full Magic `extresist` R+C+Cc netlist!

Each independent physical die runs `K` consecutive unseen 10k-MNIST inferences (`reset -> eval -> SA latch -> hold`),
measuring:
  - True post-R+C+Cc classification accuracy & output differential margin
  - 100% honest total energy per inference `E_tot = E_vdd (SA + clk trees) + E_in (all 690 input drivers)`
  - Standby hold power `P_hold` (uW), peak dynamic VDD IR drop (mV), VSS bounce (mV), and EDP (`fJ*s`)

STRICT RUNPOD HYGIENE:
  - All pods strictly tagged `t5-chrg-*` and cost-capped `<= $0.40/hr`
  - `kill` terminates ONLY pods recorded in `runpod_charge_rc_mc_state.json` and verifies `0` `t5-*` pods active!

Usage:
  python3 spice_verify/runpod_charge_rc_mc.py launch --n-pods 4 --n-pvt-dies 50 --n-ss-dies 10 --n-digits 4
  python3 spice_verify/runpod_charge_rc_mc.py status
  python3 spice_verify/runpod_charge_rc_mc.py pull
  python3 spice_verify/runpod_charge_rc_mc.py summarize
  python3 spice_verify/runpod_charge_rc_mc.py kill
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import secrets
import tarfile
import time
import urllib.request
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
MNIST_10K = REPO_ROOT / "data" / "mnist.npz"
DEFAULT_PEX = REPO_ROOT / "spice_verify" / "fullchip_sky130_charge_rc" / "sky130_charge_mlp128_rc_pex.spice"
OUT_ROOT = REPO_ROOT / "spice_verify" / "rc_charge_mc"
STATE_PATH = REPO_ROOT / "spice_verify" / "runpod_charge_rc_mc_state.json"
SUMMARY_JSON = REPO_ROOT / "results" / "charge_domain" / "post_rc_mc_sky130_mlp128.json"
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

WORKER_CODE = r'''
#!/usr/bin/env python3
import argparse, json, os, subprocess, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import numpy as np

VPP_MODEL = "/foss/pdks/sky130A/libs.ref/sky130_fd_pr/spice/sky130_fd_pr__cap_vpp_02p4x04p6_m1m2_noshield.model.spice"


def detect_cgroup_cpus() -> int:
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
    return max(1, min(os.cpu_count() or 8, 16))


def parse_pex_meta(pex_path: Path, cell_name: str):
    joined_hdr = ""
    in_hdr = False
    cur_sub = ""
    vdd_by_sub, vss_by_sub = {}, {}
    top_children = []
    with pex_path.open() as f:
        for ln in f:
            s = ln.strip()
            lo = s.lower()
            if lo.startswith(".subckt "):
                toks = s.split()
                cur_sub = toks[1].lower()
                vdd_by_sub.setdefault(cur_sub, set())
                vss_by_sub.setdefault(cur_sub, set())
                if cur_sub == cell_name.lower():
                    joined_hdr = s
                    in_hdr = True
                else:
                    in_hdr = False
            elif in_hdr:
                if s.startswith("+"):
                    joined_hdr += " " + s[1:].strip()
                else:
                    in_hdr = False
            elif lo.startswith(".ends"):
                cur_sub = ""
                in_hdr = False
            if cur_sub and not in_hdr and s:
                if cur_sub == cell_name.lower() and s[0] in ("X", "x"):
                    toks = s.split()
                    if len(toks) >= 2:
                        top_children.append((toks[0], toks[-1].lower()))
                elif s[0] in ("R", "r", "C", "c"):
                    toks = s.split()
                    if len(toks) >= 3:
                        for n in (toks[1], toks[2]):
                            nl = n.lower()
                            if nl.startswith("vdd."):
                                vdd_by_sub[cur_sub].add(n)
                            elif nl.startswith("vss."):
                                vss_by_sub[cur_sub].add(n)
    ports = joined_hdr.split()[2:]
    assert ports, f"Could not find .subckt {cell_name} in {pex_path}"
    in_ports = [p for p in ports if p.lower().startswith("x") and p[1:].isdigit()]

    def pick(s_set, k=8):
        arr = sorted(s_set)
        if len(arr) <= k:
            return arr
        idx = np.linspace(0, len(arr) - 1, k, dtype=int)
        return [arr[i] for i in idx]

    vdd_probes = pick(vdd_by_sub.get(cell_name.lower(), set()), 8)
    vss_probes = pick(vss_by_sub.get(cell_name.lower(), set()), 8)
    if not vdd_probes and top_children:
        k_each = max(1, 8 // len(top_children))
        for inst, sub in top_children:
            for n in pick(vdd_by_sub.get(sub, set()), k_each):
                vdd_probes.append(f"{inst}:{n}")
            for n in pick(vss_by_sub.get(sub, set()), k_each):
                vss_probes.append(f"{inst}:{n}")

    return ports, in_ports, vdd_probes, vss_probes


def pwl_xyce(pts) -> str:
    clean = [pts[0]]
    for t, v in pts[1:]:
        if t > clean[-1][0] + 1e-6:
            clean.append((t, v))
    return "PWL(" + " ".join(f"{t:.4f}n {v:.5f}" for t, v in clean) + ")"


def run_one(job: dict, pex_path: Path, cell_name: str, X_sub: np.ndarray, meta, out_dir: Path, timeout_s: int = 3600):
    did = int(job["die_id"])
    out_json = out_dir / f"die_{did:03d}.json"
    if out_json.exists():
        return json.loads(out_json.read_text())

    ports, in_ports, vdd_probes, vss_probes = meta
    corner = job["corner"]
    temp_c = float(job["temp_c"])
    vdd = float(job["vdd"])
    seed = int(job["seed"])
    loc_idxs = [int(x) for x in job["idx_locals"]]
    y_true = np.array(job["labels"], dtype=np.int64)
    n_digits = len(loc_idxs)
    t_cyc = float(job["t_cyc_ns"])
    t_rst_dn = float(job["t_rst_dn_ns"])
    t_ev1 = float(job["t_ev1_ns"])
    t_sa = float(job["t_sa_ns"])
    t_edge = 0.06
    t_end = n_digits * t_cyc

    run_sub = out_dir / f"_d{did:03d}"
    run_sub.mkdir(parents=True, exist_ok=True)

    xs = X_sub[loc_idxs].astype(np.float64)
    srcs = [f"Vvdd vdd 0 DC {vdd:.5f}"]
    for p in in_ports:
        fidx = int(p[1:])
        pts = [(0.0, 0.0)]
        for c in range(n_digits):
            t0 = c * t_cyc
            v = float(xs[c, fidx]) * vdd
            t_on = t0 + t_ev1
            t_off = (c + 1) * t_cyc - 0.20
            pts += [(t_on, 0.0), (t_on + t_edge, v), (t_off, v), (t_off + t_edge, 0.0)]
        pts.append((t_end + t_edge, 0.0))
        srcs.append(f"V_{p} {p} 0 {pwl_xyce(pts)}")

    pts_rst, pts_b1, pts_sab, pts_b2 = [(0.0, vdd)], [(0.0, 0.0)], [(0.0, vdd)], [(0.0, 0.0)]
    sample_ts = []
    for c in range(n_digits):
        t0 = c * t_cyc
        t_rel = t0 + t_rst_dn
        t_on1 = t0 + t_ev1
        t_sa_c = t0 + t_sa
        t_dn = (c + 1) * t_cyc - 0.20
        pts_rst += [(t_rel, vdd), (t_rel + t_edge, 0.0), (t_dn, 0.0), (t_dn + t_edge, vdd)]
        pts_b1 += [(t_on1, 0.0), (t_on1 + t_edge, vdd), (t_dn, vdd), (t_dn + t_edge, 0.0)]
        pts_sab += [(t_sa_c, vdd), (t_sa_c + t_edge, 0.0), (t_dn, 0.0), (t_dn + t_edge, vdd)]
        pts_b2 += [(t_sa_c, 0.0), (t_sa_c + t_edge, vdd), (t_dn, vdd), (t_dn + t_edge, 0.0)]
        sample_ts.append(t_dn - 0.15)
    pts_rst.append((t_end + t_edge, vdd))
    pts_b1.append((t_end + t_edge, 0.0))
    pts_sab.append((t_end + t_edge, vdd))
    pts_b2.append((t_end + t_edge, 0.0))

    srcs += [
        f"Vrst_raw rst_raw 0 {pwl_xyce(pts_rst)}",
        f"Vb1_raw  b1_raw  0 {pwl_xyce(pts_b1)}",
        f"Vsab_raw sab_raw 0 {pwl_xyce(pts_sab)}",
        f"Vb2_raw  b2_raw  0 {pwl_xyce(pts_b2)}",
    ]
    inst_ports = ["0" if p.lower() == "vss" else p for p in ports]
    loads = [f"Clp_{k} o2p_{k} 0 10f" for k in range(10)] + [f"Clm_{k} o2m_{k} 0 10f" for k in range(10)]

    out_cols = " ".join(
        [f"V(o2p_{k}) V(o2m_{k})" for k in range(10)]
        + ["I(Vvdd)"]
        + [f"V(Xdut:{n})" for n in vdd_probes]
        + [f"V(Xdut:{n})" for n in vss_probes]
    )
    in_p_exprs = []
    for ci in range(0, len(in_ports), 25):
        grp = in_ports[ci : ci + 25]
        expr = "+".join(f"max(0,-V({p})*I(V_{p}))" for p in grp)
        in_p_exprs.append("{" + expr + "}")

    cir = [
        f"* Post-R+C+Cc Charge MC Die {did} ({corner}_mm T={temp_c:.1f}C Vdd={vdd:.4f}V seed={seed})",
        f".lib /foss/pdks/sky130A/libs.tech/ngspice/sky130.lib.spice {corner}_mm",
        f".include {VPP_MODEL}",
        f".options device temp={temp_c:.2f}",
        ".options linsol type=klu tr_partition=0",
        ".options timeint reltol=2e-3 abstol=1e-10 method=gear",
        ".options samples numsamples=1 sample_type=mc",
        ".sampling useExpr=true",
        f".include {pex_path}",
        f"Xdut {' '.join(inst_ports)} {cell_name}",
        *srcs,
        *loads,
        f".tran 0.05n {t_end:.2f}n",
        f".print tran format=csv file=out.csv {out_cols}",
        f".print tran format=csv file=pin.csv {' '.join(in_p_exprs)}",
        ".end",
    ]
    (run_sub / "sim.cir").write_text("\n".join(cir) + "\n")

    t0 = time.perf_counter()
    print(f"[START] d={did:03d} ({job['group']}) {corner}_mm T={temp_c:5.1f}C V={vdd:.4f}V n={n_digits}", flush=True)
    r = subprocess.run(
        ["Xyce", "-randseed", str(seed), "-l", "sim.log", "sim.cir"],
        cwd=str(run_sub), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=timeout_s,
    )
    elapsed = time.perf_counter() - t0
    if r.returncode != 0 or not (run_sub / "out.csv").exists():
        tail = (run_sub / "sim.log").read_text(errors="replace")[-800:] if (run_sub / "sim.log").exists() else r.stderr[-600:]
        print(f"[FAIL] d={did:03d} rc={r.returncode} ({elapsed:.0f}s): {tail}", flush=True)
        return {"die_id": did, "ok": False, "rc": r.returncode, "elapsed_s": round(elapsed, 1), "tail": tail}

    mat = np.loadtxt(run_sub / "out.csv", delimiter=",", skiprows=1)
    pmat = np.loadtxt(run_sub / "pin.csv", delimiter=",", skiprows=1)
    t_s = mat[:, 0]
    t_ns = t_s * 1e9
    o2p = mat[:, 1:21:2]
    o2m = mat[:, 2:21:2]
    p_vdd = -vdd * mat[:, 21]
    p_in = np.sum(pmat[:, 1:], axis=1) if pmat.ndim == 2 else np.zeros_like(t_s)

    e_vdd_pj = float(np.trapezoid(p_vdd, t_s)) * 1e12 / n_digits
    e_in_pj = float(np.trapezoid(p_in, t_s)) * 1e12 / n_digits
    e_tot_pj = e_vdd_pj + e_in_pj

    n_vp = len(vdd_probes)
    n_vs = len(vss_probes)
    vdd_drop_mv = float((vdd - np.min(mat[:, 22 : 22 + n_vp])) * 1e3) if n_vp > 0 else 0.0
    vss_bnc_mv = float(np.max(mat[:, 22 + n_vp : 22 + n_vp + n_vs]) * 1e3) if n_vs > 0 else 0.0

    preds, margins_mv, p_holds_uw = [], [], []
    for c, ts in enumerate(sample_ts):
        idx = int(np.argmin(np.abs(t_ns - ts)))
        dv = o2p[idx] - o2m[idx]
        preds.append(int(np.argmax(dv)))
        sdv = np.sort(dv)
        margins_mv.append(round(float((sdv[-1] - sdv[-2]) * 1e3), 2))
        p_holds_uw.append(float(p_vdd[idx]) * 1e6)

    n_ok = int(np.sum(np.array(preds) == y_true))
    res = {
        "die_id": did, "ok": True, "group": job["group"],
        "corner": corner, "temp_c": temp_c, "vdd": vdd, "seed": seed,
        "n_digits": n_digits, "n_correct": n_ok, "acc_pct": round(100.0 * n_ok / n_digits, 2),
        "preds": preds, "y_true": [int(x) for x in y_true],
        "mnist_idxs": job["mnist_idxs"], "margins_mv": margins_mv,
        "t_cyc_ns": t_cyc,
        "e_tot_pJ": round(e_tot_pj, 3), "e_vdd_pJ": round(e_vdd_pj, 3), "e_in_pJ": round(e_in_pj, 3),
        "edp_fJs": round(e_tot_pj * t_cyc * 1e-6, 6),
        "p_hold_uW": round(float(np.median(p_holds_uw)), 3),
        "vdd_drop_peak_mV": round(vdd_drop_mv, 2),
        "vss_bnc_peak_mV": round(vss_bnc_mv, 2),
        "elapsed_s": round(elapsed, 1),
    }
    out_json.write_text(json.dumps(res, indent=2))
    # Cleanup large raw CSVs after extracting exact metrics
    for fn in ("out.csv", "pin.csv", "sim.cir", "sim.log"):
        p = run_sub / fn
        if p.exists():
            p.unlink()
    print(
        f"[DONE] d={did:03d} ({elapsed:5.1f}s) {corner}_mm {temp_c:5.1f}C {vdd:.3f}V | "
        f"acc={n_ok}/{n_digits} | E={e_tot_pj:6.2f}pJ (vdd={e_vdd_pj:5.2f} in={e_in_pj:5.2f}) | "
        f"P_hold={res['p_hold_uW']:5.2f}uW | IR={vdd_drop_mv:4.1f}mV",
        flush=True,
    )
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--pex", required=True)
    ap.add_argument("--cell-name", default="sky130_charge_mlp128")
    ap.add_argument("--x-npz", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workers", type=int, default=0)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = json.loads(Path(args.manifest).read_text())
    X_sub = np.load(args.x_npz)["x"]
    pex_path = Path(args.pex).resolve()
    meta = parse_pex_meta(pex_path, args.cell_name)
    n_workers = args.workers if args.workers > 0 else max(1, detect_cgroup_cpus())
    print(f"Worker start: {len(jobs)} dies, {n_workers} workers (cgroup={detect_cgroup_cpus()}), {len(meta[1])} in_ports", flush=True)
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        futs = [ex.submit(run_one, j, pex_path, args.cell_name, X_sub, meta, out_dir) for j in jobs]
        for fut in as_completed(futs):
            fut.result()
    (Path(args.out_dir).parent / "ALL_DONE").write_text("done\n")
    print("ALL_DONE", flush=True)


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
                "ok": True, "cgroup_cpus": detect_cgroup_cpus(), "host_cpus": os.cpu_count(),
                "cpu_model": cpu_model, "mem_avail_mb": mem.get("MemAvailable", 0),
                "loadavg": os.getloadavg(), "xyce": shutil.which("Xyce"),
            })
        elif self.path == "/status":
            out_dir = WORK / "out"
            files = sorted(str(p.relative_to(out_dir)) for p in out_dir.rglob("die_*.json")) if out_dir.exists() else []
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
    assert name.startswith("t5-"), f"Pod name must have t5- prefix: {name}"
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
                "cloudType": cloud_type, "gpuCount": 1, "volumeInGb": 20, "containerDiskInGb": 50,
                "minVcpuCount": min_vcpu, "minMemoryInGb": min_ram, "gpuTypeId": gpu_id,
                "name": name, "imageName": IMAGE, "dockerArgs": docker_args,
                "ports": "8080/http", "volumeMountPath": "/workspace",
                "env": [{"key": "AGENT_TOKEN", "value": token}],
            }
            pod = gql(m, {"input": inp})["podFindAndDeployOnDemand"]
            if float(pod["costPerHr"]) > 0.405:
                gql("mutation($i: PodTerminateInput!) { podTerminate(input: $i) }", {"i": {"podId": pod["id"]}})
                raise RuntimeError(f"Exceeded $0.40/hr cap: ${pod['costPerHr']}/hr")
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


def build_manifest(
    n_pvt: int, n_ss: int, n_digits: int, vdd_nom: float, t_cyc: float, t_rst_dn: float, t_ev1: float, t_sa: float,
    n_ss_cold: int = 0, seed_base: int = 202655,
) -> tuple[list[dict], np.ndarray]:
    ds = np.load(MNIST_10K)
    x_test = ds["x_test"].reshape(-1, 784).astype(np.float32) / 255.0
    y_test = ds["y_test"].astype(np.int64)
    n_test = len(y_test)
    rng = np.random.default_rng(seed_base)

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

    used_indices: list[int] = []
    idx_to_local: dict[int, int] = {}

    def reg(gi: int) -> int:
        if gi not in idx_to_local:
            idx_to_local[gi] = len(used_indices)
            used_indices.append(gi)
        return idx_to_local[gi]

    jobs = []
    for did in range(n_pvt + n_ss + n_ss_cold):
        # Pick `n_digits` distinct random digits from full 10k MNIST with distinct consecutive labels!
        g_idxs = []
        while len(g_idxs) < n_digits:
            cand = int(rng.integers(0, n_test))
            if cand in g_idxs:
                continue
            if g_idxs and y_test[cand] == y_test[g_idxs[-1]]:
                continue
            g_idxs.append(cand)
        loc_idxs = [reg(g) for g in g_idxs]
        labels = [int(y_test[g]) for g in g_idxs]
        if did < n_pvt:
            group = "pvt_mc"
            corner = corners_pvt[did]
            temp_c = float(rng.uniform(-40.0, 125.0))
            vdd = float(vdd_nom * rng.uniform(0.95, 1.05))
        elif did < n_pvt + n_ss:
            group = "ss_worst"
            corner = "ss"
            temp_c = 125.0
            vdd = float(vdd_nom * 0.95)
        else:
            group = "ss_cold"
            corner = "ss"
            temp_c = -40.0
            vdd = float(vdd_nom * 0.95)
        jobs.append({
            "die_id": did, "group": group, "corner": corner,
            "temp_c": round(temp_c, 2), "vdd": round(vdd, 5),
            "seed": seed_base + 1000 + did * 41,
            "mnist_idxs": g_idxs, "idx_locals": loc_idxs, "labels": labels,
            "t_cyc_ns": t_cyc, "t_rst_dn_ns": t_rst_dn, "t_ev1_ns": t_ev1, "t_sa_ns": t_sa,
        })
    return jobs, x_test[used_indices]


def cmd_launch(args) -> None:
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    pex_path = Path(args.pex).resolve()
    assert pex_path.exists(), f"Missing PEX netlist: {pex_path}"
    jobs, X_sub = build_manifest(
        args.n_pvt_dies, args.n_ss_dies, args.n_digits, args.vdd_nom, args.t_cyc, args.t_rst_dn, args.t_ev1, args.t_sa,
        n_ss_cold=args.n_ss_cold_dies,
    )
    (out_root / "manifest.json").write_text(json.dumps(jobs, indent=2))
    x_npz = out_root / "x_subset.npz"
    np.savez_compressed(x_npz, x=X_sub)
    todo = [j for j in jobs if not (out_root / f"die_{j['die_id']:03d}.json").exists()]
    print(f"Manifest: {len(jobs)} unique dies x {args.n_digits} digits = {len(jobs)*args.n_digits} unseen 10k-MNIST inferences ({len(todo)} remaining)", flush=True)

    state = {"cell_name": args.cell_name, "n_dies": len(jobs), "n_digits": args.n_digits, "pods": {}}
    pod_infos = []
    for i in range(args.n_pods):
        pname = f"t5-chrg-{i}"
        tok = secrets.token_hex(16)
        pod = deploy_pod(pname, tok)
        state["pods"][pname] = {"pod_id": pod["id"], "token": tok, "costPerHr": pod["costPerHr"], "gpu": pod["machine"]["gpuDisplayName"]}
        pod_infos.append((pname, pod["id"], tok))
        STATE_PATH.write_text(json.dumps(state, indent=2))

    weights = []
    for pname, pid, tok in pod_infos:
        print(f"Waiting for agent on {pname} ({pid})...", flush=True)
        h = wait_for_agent(pid, tok)
        cpus = max(1, int(h.get("cgroup_cpus", 8)))
        state["pods"][pname]["cgroup_cpus"] = cpus
        state["pods"][pname]["cpu_model"] = h.get("cpu_model", "")
        weights.append(cpus)
        print(f"  READY {pname}: cgroup_cpus={cpus} mem={h.get('mem_avail_mb')}MB cpu={h.get('cpu_model')}", flush=True)
    STATE_PATH.write_text(json.dumps(state, indent=2))

    shards = [[] for _ in pod_infos]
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

    for (pname, pid, tok), shard in zip(pod_infos, shards):
        state["pods"][pname]["n_assigned"] = len(shard)
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tf:
            tf.add(str(pex_path), arcname="pex.spice")
            tf.add(str(x_npz), arcname="x_subset.npz")
            wb = WORKER_CODE.encode()
            ti = tarfile.TarInfo("worker.py"); ti.size = len(wb); tf.addfile(ti, io.BytesIO(wb))
            mb = json.dumps(shard).encode()
            ti2 = tarfile.TarInfo("manifest.json"); ti2.size = len(mb); tf.addfile(ti2, io.BytesIO(mb))
        up = json.loads(api_call(pid, tok, "/upload", buf.getvalue(), timeout=180).decode())
        cmd = f"python3 -u /tmp/work/worker.py --manifest /tmp/work/manifest.json --pex /tmp/work/pex.spice --cell-name {args.cell_name} --x-npz /tmp/work/x_subset.npz --out-dir /tmp/work/out"
        ex = json.loads(api_call(pid, tok, "/exec", json.dumps({"cmd": cmd}).encode()).decode())
        print(f"  LAUNCHED {pname}: {len(shard)} dies (upload={up['bytes']/1e6:.2f}MB, pid={ex['pid']})", flush=True)
    STATE_PATH.write_text(json.dumps(state, indent=2))
    print(f"\nFleet active: {len(pod_infos)} pods, {sum(weights)} vCPUs, ${sum(float(v['costPerHr']) for v in state['pods'].values()):.2f}/hr", flush=True)


def cmd_status(_args) -> None:
    state = json.loads(STATE_PATH.read_text())
    tot_done = tot_ass = 0
    for pname, info in state["pods"].items():
        try:
            st = json.loads(api_call(info["pod_id"], info["token"], "/status", timeout=20).decode())
            n, na = st["n_files"], info.get("n_assigned", 0)
            tot_done += n; tot_ass += na
            print(f"\n=== {pname} ({info['pod_id']}, {info.get('cgroup_cpus')} vCPU, ${info['costPerHr']}/hr) ===")
            print(f"  progress={n}/{na} | done={st['done']} | alive={st['alive']} | load={st['loadavg']}")
            for ln in st["log_tail"].splitlines()[-6:]:
                print("   ", ln)
        except Exception as e:
            print(f"\n=== {pname} ({info['pod_id']}) ERROR: {e} ===")
    print(f"\nTOTAL PROGRESS: {tot_done}/{tot_ass}")


def cmd_pull(args) -> None:
    state = json.loads(STATE_PATH.read_text())
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    n_pulled = 0
    for pname, info in state["pods"].items():
        try:
            data = api_call(info["pod_id"], info["token"], "/download", timeout=120)
            with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tf:
                for m in tf.getmembers():
                    if m.isfile() and m.name.endswith(".json"):
                        bn = Path(m.name).name
                        (out_root / bn).write_bytes(tf.extractfile(m).read())
                        n_pulled += 1
            print(f"  Pulled {pname} ({len(data)/1e3:.1f} KB)")
        except Exception as e:
            print(f"  Pull failed {pname}: {e}")
    n_local = len(list(out_root.glob("die_*.json")))
    print(f"Pulled {n_pulled} files; total local die JSONs = {n_local}/{state['n_dies']}")


def cmd_summarize(args) -> None:
    out_root = Path(args.out_dir)
    sum_json = Path(args.summary_json)
    files = sorted(out_root.glob("die_*.json"))
    rows = [json.loads(p.read_text()) for p in files]
    ok_rows = [r for r in rows if r.get("ok")]

    def agg(sub: list[dict]) -> dict:
        if not sub:
            return {"n_dies": 0}
        n_dig = sum(r["n_digits"] for r in sub)
        n_cor = sum(r["n_correct"] for r in sub)
        e_tot = [r["e_tot_pJ"] for r in sub]
        e_vdd = [r["e_vdd_pJ"] for r in sub]
        e_in = [r["e_in_pJ"] for r in sub]
        edp = [r["edp_fJs"] for r in sub]
        ph = [r["p_hold_uW"] for r in sub]
        ir = [r["vdd_drop_peak_mV"] for r in sub]
        bnc = [r["vss_bnc_peak_mV"] for r in sub]
        margs = [m for r in sub for m in r["margins_mv"]]
        return {
            "n_dies": len(sub), "n_inferences": n_dig, "n_correct": n_cor,
            "accuracy_pct": round(100.0 * n_cor / max(1, n_dig), 2),
            "t_cyc_ns": sub[0]["t_cyc_ns"],
            "e_tot_pJ_mean": round(float(np.mean(e_tot)), 2),
            "e_tot_pJ_p50": round(float(np.median(e_tot)), 2),
            "e_tot_pJ_p95": round(float(np.percentile(e_tot, 95)), 2),
            "e_tot_pJ_max": round(float(np.max(e_tot)), 2),
            "e_vdd_pJ_mean": round(float(np.mean(e_vdd)), 2),
            "e_in_pJ_mean": round(float(np.mean(e_in)), 2),
            "edp_fJs_mean": round(float(np.mean(edp)), 6),
            "p_hold_uW_p50": round(float(np.median(ph)), 2),
            "p_hold_uW_max": round(float(np.max(ph)), 2),
            "vdd_drop_peak_mV_p50": round(float(np.median(ir)), 2),
            "vdd_drop_peak_mV_max": round(float(np.max(ir)), 2),
            "vss_bnc_peak_mV_p50": round(float(np.median(bnc)), 2),
            "margin_mV_p50": round(float(np.median(margs)), 2),
        }

    pvt = [r for r in ok_rows if r["group"] == "pvt_mc"]
    ssw = [r for r in ok_rows if r["group"] == "ss_worst"]
    ssc = [r for r in ok_rows if r["group"] == "ss_cold"]
    summary = {
        "model": args.model_name,
        "n_total_dies_ok": len(ok_rows),
        "n_failed": len(rows) - len(ok_rows),
        "pvt_mc": agg(pvt),
        "ss_worst": agg(ssw),
        **({"ss_cold": agg(ssc)} if ssc else {}),
        "all_combined": agg(ok_rows),
    }
    sum_json.parent.mkdir(parents=True, exist_ok=True)
    sum_json.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"\n[SAVED] {sum_json}")


def cmd_kill(_args) -> None:
    if STATE_PATH.exists():
        state = json.loads(STATE_PATH.read_text())
        for pname, info in state.get("pods", {}).items():
            assert pname.startswith("t5-"), f"Refusing to terminate non-t5 pod: {pname}"
            pid = info["pod_id"]
            try:
                gql("mutation($i: PodTerminateInput!) { podTerminate(input: $i) }", {"i": {"podId": pid}})
                print(f"  Terminated {pname} ({pid})")
            except Exception as e:
                print(f"  Terminate {pname} ({pid}): {e}")
    # Verify ZERO t5-* pods remain active via RunPod GraphQL!
    pods = gql("query { myself { pods { id name desiredStatus costPerHr } } }")["myself"]["pods"]
    t5_active = [p for p in pods if p["name"].startswith("t5-")]
    print(f"ACTIVE_T5_PODS: {len(t5_active)} (total account pods: {len(pods)})")
    for p in t5_active:
        print("  STILL ACTIVE:", p)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_l = sub.add_parser("launch")
    p_l.add_argument("--pex", type=str, default=str(DEFAULT_PEX))
    p_l.add_argument("--cell-name", type=str, default="sky130_charge_mlp128")
    p_l.add_argument("--n-pods", type=int, default=4)
    p_l.add_argument("--n-pvt-dies", type=int, default=50)
    p_l.add_argument("--n-ss-dies", type=int, default=10)
    p_l.add_argument("--n-ss-cold-dies", type=int, default=0)
    p_l.add_argument("--n-digits", type=int, default=4)
    p_l.add_argument("--vdd-nom", type=float, default=1.65)
    p_l.add_argument("--t-cyc", type=float, default=13.00)
    p_l.add_argument("--t-rst-dn", type=float, default=2.00)
    p_l.add_argument("--t-ev1", type=float, default=4.00)
    p_l.add_argument("--t-sa", type=float, default=7.20)
    p_l.add_argument("--out-dir", type=str, default=str(OUT_ROOT))
    sub.add_parser("status")
    p_p = sub.add_parser("pull")
    p_p.add_argument("--out-dir", type=str, default=str(OUT_ROOT))
    p_s = sub.add_parser("summarize")
    p_s.add_argument("--out-dir", type=str, default=str(OUT_ROOT))
    p_s.add_argument("--summary-json", type=str, default=str(SUMMARY_JSON))
    p_s.add_argument("--model-name", type=str, default="sky130_charge_mlp128")
    sub.add_parser("kill")
    args = ap.parse_args()
    {"launch": cmd_launch, "status": cmd_status, "pull": cmd_pull, "summarize": cmd_summarize, "kill": cmd_kill}[args.cmd](args)


if __name__ == "__main__":
    main()
