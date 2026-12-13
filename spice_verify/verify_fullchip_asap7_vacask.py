#!/usr/bin/env python3
"""FULL-CHIP Unmodified-PDK ASAP7 7 nm VACASK (OpenVAF BSIM-CMG) Transient Verification
for Zero-DC Charge-Domain Analog CMOS MLP (`charge_asap7_mlp128`: 784 -> 128 -> 10).

Uses unmodified official `/foss/pdks/asap7/libs.tech/vacask/models/asap7.lib` (`pmos_rvt`, `nmos_rvt`,
`cmom_m2m4`, native Pelgrom `mm=1` mismatch) across 10 unseen MNIST test digits (0..9) in ONE
continuous 10-cycle transient across TT@27C, FF@-40C/+5%, SS@125C/-5%, and native TT+MM (`mm=1`)!
Counts 100% of full-chip energy: E(Vdd_core) + E(Vdd_clk) + E(all active Vx_i input drivers)!
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np

from tasks.mnist import load_mnist
from spice_verify.verify_fullchip_charge_mlp import select_10_digits, gpu_reference

REPO = Path(__file__).resolve().parent.parent
WORK = REPO / "spice_verify" / "fullchip_charge_vacask"
WORK.mkdir(parents=True, exist_ok=True)


def wave_str(pts: list[tuple[float, float]]) -> str:
    clean = [pts[0]]
    for t, v in pts[1:]:
        if t > clean[-1][0] + 1e-6:
            clean.append((t, v))
    return "[" + ", ".join(f"{t:.4f}n, {v:.5f}" for t, v in clean) + "]"


class VacaskAsap7Emitter:
    def __init__(self, mm: bool = False):
        self.mm = mm
        self.n_fets = 0
        self.n_caps = 0

    def fet(self, name: str, d: str, g: str, s: str, b: str, pol: str,
            nfin: float = 1.0, l_nm: int = 20, m: int = 1) -> str:
        self.n_fets += 1
        mod = "pmos_rvt" if pol == "p" else "nmos_rvt"
        nf = max(1, int(round(nfin)))
        mm_i = 1 if self.mm else 0
        return f"x_{name} ({d} {g} {s} {b}) {mod} l={l_nm}n nfin={nf} m={m} mm={mm_i}"

    def cap(self, name: str, n1: str, n2: str, mult: int) -> str:
        self.n_caps += 1
        return f"xc_{name} ({n1} {n2}) cmom_m2m4 w=0.32u l=0.32u m={mult}"

    def clk_tree(self, name: str, inp: str, out: str, vdd_n: str, final_scale: float) -> list[str]:
        s3 = max(2.0, final_scale)
        s2 = max(1.5, s3 / 3.5)
        m1 = f"{name}_m1"
        return [
            self.fet(f"{name}_p1", m1, inp, vdd_n, vdd_n, "p", s2 * 1.25),
            self.fet(f"{name}_n1", m1, inp, "0", "0", "n", s2),
            self.fet(f"{name}_p2", out, m1, vdd_n, vdd_n, "p", s3 * 1.25),
            self.fet(f"{name}_n2", out, m1, "0", "0", "n", s3),
        ]

    def strongarm_pmos(self, pfx: str, inp: str, inm: str, clkb: str,
                       vdd_n: str, outp: str, scale: float = 2.0) -> list[str]:
        s = scale
        tail, dp, dm = f"{pfx}_t", f"{pfx}_dp", f"{pfx}_dm"
        qr, qbr = f"{pfx}_qr", f"{pfx}_qbr"
        qpi, qmi = f"{pfx}_qpi", f"{pfx}_qmi"
        return [
            self.fet(f"{pfx}_mt", tail, clkb, vdd_n, vdd_n, "p", 4.0 * s),
            self.fet(f"{pfx}_mp", dp, inm, tail, vdd_n, "p", 4.0 * s),
            self.fet(f"{pfx}_mm", dm, inp, tail, vdd_n, "p", 4.0 * s),
            self.fet(f"{pfx}_lp", qr, qbr, dp, vdd_n, "p", 2.5 * s),
            self.fet(f"{pfx}_lm", qbr, qr, dm, vdd_n, "p", 2.5 * s),
            self.fet(f"{pfx}_lnp", qr, qbr, "0", "0", "n", 2.0 * s),
            self.fet(f"{pfx}_lnm", qbr, qr, "0", "0", "n", 2.0 * s),
            self.fet(f"{pfx}_rdp", dp, clkb, "0", "0", "n", 1.5 * s),
            self.fet(f"{pfx}_rdm", dm, clkb, "0", "0", "n", 1.5 * s),
            self.fet(f"{pfx}_rop", qr, clkb, "0", "0", "n", 1.5 * s),
            self.fet(f"{pfx}_rom", qbr, clkb, "0", "0", "n", 1.5 * s),
            # Symmetric isolation inverters -> 0 systematic StrongARM offset!
            self.fet(f"{pfx}_bp1", qpi, qr, vdd_n, vdd_n, "p", 1.5),
            self.fet(f"{pfx}_bn1", qpi, qr, "0", "0", "n", 1.2),
            self.fet(f"{pfx}_dp1", qmi, qbr, vdd_n, vdd_n, "p", 1.5),
            self.fet(f"{pfx}_dn1", qmi, qbr, "0", "0", "n", 1.2),
            # Layer-2 driver stage (q=0 during reset, Vdd when active!)
            self.fet(f"{pfx}_bp2", outp, qpi, vdd_n, vdd_n, "p", 2.5),
            self.fet(f"{pfx}_bn2", outp, qpi, "0", "0", "n", 2.0),
        ]


def build_vacask_netlist(ck: dict, xs: np.ndarray, corner: str, temp_c: float,
                         vdd: float, mm: bool, tag: str) -> dict:
    W1 = ck["W1_int"].astype(np.int32)
    b1 = ck["b1_int"].astype(np.int32)
    W2 = ck["W2_int"].astype(np.int32)
    b2 = ck["b2_int"].astype(np.int32)
    pad1_p = ck["pad1_p"].astype(np.int32)
    pad1_m = ck["pad1_m"].astype(np.int32)
    pad2_p = ck["pad2_p"].astype(np.int32)
    pad2_m = ck["pad2_m"].astype(np.int32)
    c_par1_ff = float(ck["c_par1_ff"])
    c_par2_ff = float(ck["c_par2_ff"])
    H = int(ck["hidden"])
    n_cyc = xs.shape[0]

    t_cyc = 0.85
    t_pre = 0.20
    t_s1 = 0.16
    t_edge = 0.025
    t_end = n_cyc * t_cyc

    em = VacaskAsap7Emitter(mm=mm)
    sub = WORK / tag
    sub.mkdir(parents=True, exist_ok=True)

    lines = [
        f"ASAP7 7nm Full-Chip Zero-DC Charge-Domain MLP ({tag} {corner}@{temp_c}C {vdd}V mm={mm})",
        "ground 0",
        f'include "/foss/pdks/asap7/libs.tech/vacask/models/asap7.lib" section={corner}',
        "model vsource vsource",
        'load "capacitor.osdi"',
        "model cap capacitor",
        f"vvdd_core (vdd_core 0) vsource dc={vdd:.5f}",
        f"vvdd_clk  (vdd_clk  0) vsource dc={vdd:.5f}",
    ]

    used_x = sorted(set(np.where(np.any(W1 != 0, axis=1))[0].tolist()))
    for i in used_x:
        pts = [(0.0, 0.0)]
        for c in range(n_cyc):
            t0 = c * t_cyc
            v = float(xs[c, i]) * vdd
            t_on = t0 + t_pre
            t_off = (c + 1) * t_cyc - 2.0 * t_edge
            pts += [(t_on, 0.0), (t_on + t_edge, v), (t_off, v), (t_off + t_edge, 0.0)]
        pts.append((t_end + t_edge, 0.0))
        lines.append(f'vx_{i} (x_{i} 0) vsource type="pwl" wave={wave_str(pts)}')

    pts_rst, pts_b1, pts_sakb, pts_b2 = [(0.0, vdd)], [(0.0, 0.0)], [(0.0, vdd)], [(0.0, 0.0)]
    pre_sa_times, out_sample_times = [], []
    for c in range(n_cyc):
        t0 = c * t_cyc
        t_rel = t0 + t_pre - 1.5 * t_edge
        t_ev1 = t0 + t_pre
        t_sa = t0 + t_pre + t_s1
        t_dn = (c + 1) * t_cyc - 2.0 * t_edge
        pts_rst += [(t_rel, vdd), (t_rel + t_edge, 0.0), (t_dn, 0.0), (t_dn + t_edge, vdd)]
        pts_b1 += [(t_ev1, 0.0), (t_ev1 + t_edge, vdd), (t_dn, vdd), (t_dn + t_edge, 0.0)]
        pts_sakb += [(t_sa, vdd), (t_sa + t_edge, 0.0), (t_dn, 0.0), (t_dn + t_edge, vdd)]
        pts_b2 += [(t_sa, 0.0), (t_sa + t_edge, vdd), (t_dn, vdd), (t_dn + t_edge, 0.0)]
        pre_sa_times.append(t_sa - t_edge)
        out_sample_times.append(t_dn - 0.08 * t_cyc)
    pts_rst.append((t_end + t_edge, vdd))
    pts_b1.append((t_end + t_edge, 0.0))
    pts_sakb.append((t_end + t_edge, vdd))
    pts_b2.append((t_end + t_edge, 0.0))

    lines.append(f'vrst_raw (rst_raw 0) vsource type="pwl" wave={wave_str(pts_rst)}')
    lines.append(f'vb1_raw  (b1_raw  0) vsource type="pwl" wave={wave_str(pts_b1)}')
    lines.append(f'vsab_raw (sab_raw 0) vsource type="pwl" wave={wave_str(pts_sakb)}')
    lines.append(f'vb2_raw  (b2_raw  0) vsource type="pwl" wave={wave_str(pts_b2)}')

    lines.extend(em.clk_tree("ct_rst", "rst_raw", "rst", "vdd_clk", final_scale=max(8.0, H * 0.25)))
    lines.extend(em.clk_tree("ct_b1", "b1_raw", "bstep1", "vdd_clk", final_scale=max(6.0, H * 0.15)))
    lines.extend(em.clk_tree("ct_sab", "sab_raw", "sa_clkb", "vdd_clk", final_scale=max(16.0, H * 0.60)))
    lines.extend(em.clk_tree("ct_b2", "b2_raw", "bstep2", "vdd_clk", final_scale=6.0))

    # Layer 1: 784 -> H
    for j in range(H):
        hp, hm = f"h1p_{j}", f"h1m_{j}"
        lines.append(em.fet(f"r1p_{j}", hp, "rst", "0", "0", "n", 1.5, l_nm=24))
        lines.append(em.fet(f"r1m_{j}", hm, "rst", "0", "0", "n", 1.5, l_nm=24))
        for i in np.where(W1[:, j] != 0)[0]:
            wij = int(W1[i, j])
            lines.append(em.cap(f"c1_{i}_{j}", f"x_{i}", hp if wij > 0 else hm, abs(wij)))
        if b1[j] != 0:
            lines.append(em.cap(f"b1_{j}", "bstep1", hp if b1[j] > 0 else hm, abs(int(b1[j]))))
        if pad1_p[j] > 0:
            lines.append(em.cap(f"p1p_{j}", "0", hp, int(pad1_p[j])))
        if pad1_m[j] > 0:
            lines.append(em.cap(f"p1m_{j}", "0", hm, int(pad1_m[j])))
        lines.append(f"cpar1p_{j} ({hp} 0) cap c={c_par1_ff:.2f}f")
        lines.append(f"cpar1m_{j} ({hm} 0) cap c={c_par1_ff:.2f}f")
        lines.extend(em.strongarm_pmos(f"sa_{j}", hp, hm, "sa_clkb", "vdd_core", f"q_{j}", scale=2.0))

    # Layer 2: H -> 10
    for k in range(10):
        op, om = f"o2p_{k}", f"o2m_{k}"
        lines.append(em.fet(f"r2p_{k}", op, "rst", "0", "0", "n", 1.5, l_nm=24))
        lines.append(em.fet(f"r2m_{k}", om, "rst", "0", "0", "n", 1.5, l_nm=24))
        for j in np.where(W2[:, k] != 0)[0]:
            wjk = int(W2[j, k])
            lines.append(em.cap(f"c2_{j}_{k}", f"q_{j}", op if wjk > 0 else om, abs(wjk)))
        if b2[k] != 0:
            lines.append(em.cap(f"b2_{k}", "bstep2", op if b2[k] > 0 else om, abs(int(b2[k]))))
        if pad2_p[k] > 0:
            lines.append(em.cap(f"p2p_{k}", "0", op, int(pad2_p[k])))
        if pad2_m[k] > 0:
            lines.append(em.cap(f"p2m_{k}", "0", om, int(pad2_m[k])))
        lines.append(f"cpar2p_{k} ({op} 0) cap c={c_par2_ff:.2f}f")
        lines.append(f"cpar2m_{k} ({om} 0) cap c={c_par2_ff:.2f}f")

    lines.extend([
        "control",
        f"  options temp={temp_c:.2f} reltol=2e-3 abstol=1e-10",
        f"  analysis tr1 tran step=0.015n stop={t_end:.3f}n",
        "endc",
    ])
    (sub / "sim.sim").write_text("\n".join(lines) + "\n")
    return {
        "tag": tag, "sub": str(sub), "corner": corner, "temp_c": temp_c, "vdd": vdd, "mm": mm,
        "t_cyc": t_cyc, "n_cyc": n_cyc, "n_fets": em.n_fets, "n_caps": em.n_caps,
        "used_x": used_x, "H": H, "pre_sa_times": pre_sa_times, "out_sample_times": out_sample_times,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--n-digits", type=int, default=10)
    ap.add_argument("--out-json", type=str, required=True)
    args = ap.parse_args()

    ck_raw = np.load(args.ckpt, allow_pickle=True)
    ck = {k: ck_raw[k] for k in ck_raw.files}
    vdd_nom = float(ck["vdd_nom"])

    ds = load_mnist(28)
    idxs = select_10_digits(ds.x_test, ds.y_test)[: args.n_digits]
    xs = ds.x_test[idxs].astype(np.float64)
    y_true = ds.y_test[idxs].astype(np.int64)

    cases = [
        ("tt", 27.0, vdd_nom, False),
        ("ff", -40.0, vdd_nom * 1.05, False),
        ("ss", 125.0, vdd_nom * 0.95, False),
        ("tt", 27.0, vdd_nom, True),
    ]
    t0 = time.perf_counter()
    metas = []
    for cname, tc, vdd, mm in cases:
        tag = f"{Path(args.ckpt).stem}_{cname}{'_mm' if mm else ''}"
        metas.append(build_vacask_netlist(ck, xs, cname, tc, vdd, mm, tag))

    print(f"\n=== FULL-CHIP ASAP7 7nm VACASK (BSIM-CMG) VERIFICATION: {Path(args.ckpt).stem} ({len(idxs)} unseen digits 0..{len(idxs)-1}) ===", flush=True)
    print(f"  Emitted {len(metas)} full-chip VACASK netlists ({metas[0]['n_fets']:,} FinFETs, {metas[0]['n_caps']:,} cmom_m2m4 caps each). Running vacask...", flush=True)

    # Run all 4 VACASK simulations + parse rawfiles inside ONE Docker container (which has python `rawfile`!)
    parse_helper = WORK / "run_and_parse.py"
    parse_helper.write_text("""
import json, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import rawfile

metas = json.loads(Path("/run/metas.json").read_text())

def run_one(m):
    sub = Path("/run") / m["tag"]
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    r = subprocess.run(
        ["vacask", "--extra-tomlfile", "/foss/pdks/asap7/libs.tech/vacask/.vacaskrc.toml", "sim.sim"],
        cwd=str(sub), env=env, capture_output=True, text=True, timeout=600,
    )
    if r.returncode != 0 or not (sub / "tr1.raw").exists():
        raise RuntimeError(f"VACASK failed for {m['tag']}: {r.stderr[-400:]} {r.stdout[-400:]}")
    plot = rawfile.rawread(str(sub / "tr1.raw")).get(0)
    t_s = np.asarray(plot["time"], dtype=np.float64)
    t_ns = t_s * 1e9
    names = list(plot.names)
    def find_flow(src_name):
        sn = src_name.lower()
        for k in names:
            kl = k.lower()
            if kl.startswith(sn + ":") or kl == f"i({sn})" or (sn in kl and ("flow" in kl or "br" in kl)):
                return np.asarray(plot[k], dtype=np.float64)
        raise KeyError(f"flow not found for {src_name}; sample names={names[:10]}")

    vdd = m["vdd"]
    n_cyc = m["n_cyc"]
    p_core = -vdd * find_flow("vvdd_core")
    p_clk = -vdd * find_flow("vvdd_clk")
    p_in = np.zeros_like(t_s)
    for i in m["used_x"]:
        vi = np.asarray(plot[f"x_{i}"], dtype=np.float64)
        ii = find_flow(f"vx_{i}")
        p_in += np.maximum(0.0, -vi * ii)

    e_core_pj = float(np.trapezoid(p_core, t_s)) * 1e12 / n_cyc
    e_clk_pj = float(np.trapezoid(p_clk, t_s)) * 1e12 / n_cyc
    e_in_pj = float(np.trapezoid(p_in, t_s)) * 1e12 / n_cyc

    o2p = np.column_stack([np.asarray(plot[f"o2p_{k}"], dtype=np.float64) for k in range(10)])
    o2m = np.column_stack([np.asarray(plot[f"o2m_{k}"], dtype=np.float64) for k in range(10)])
    dv2_sp = np.zeros((n_cyc, 10), dtype=np.float64)
    ph = []
    for c, ts in enumerate(m["out_sample_times"]):
        idx = int(np.argmin(np.abs(t_ns - ts)))
        dv2_sp[c] = o2p[idx] - o2m[idx]
        ph.append(float(p_core[idx]) * 1e6)

    H = m["H"]
    dv1_sp = np.zeros((n_cyc, H), dtype=np.float64)
    q1_sp = np.zeros((n_cyc, H), dtype=np.float64)
    for j in range(H):
        hp = np.asarray(plot[f"h1p_{j}"], dtype=np.float64)
        hm = np.asarray(plot[f"h1m_{j}"], dtype=np.float64)
        qv = np.asarray(plot[f"q_{j}"], dtype=np.float64)
        for c, (tpre, ts) in enumerate(zip(m["pre_sa_times"], m["out_sample_times"])):
            ip = int(np.argmin(np.abs(t_ns - tpre)))
            isamp = int(np.argmin(np.abs(t_ns - ts)))
            dv1_sp[c, j] = hp[ip] - hm[ip]
            q1_sp[c, j] = 1.0 if qv[isamp] > 0.5 * vdd else 0.0

    np.savez(
        sub / "parsed.npz",
        dv1_sp=dv1_sp, q1_sp=q1_sp, dv2_sp=dv2_sp,
        e_core_pj=e_core_pj, e_clk_pj=e_clk_pj, e_in_pj=e_in_pj,
        p_hold_med_uw=float(np.median(ph)), t_end_ns=float(t_ns[-1]),
    )
    return m["tag"]

with ThreadPoolExecutor(max_workers=4) as ex:
    for done in ex.map(run_one, metas):
        print("  [VACASK DONE]", done, flush=True)
""")
    (WORK / "metas.json").write_text(json.dumps(metas))
    cmd = [
        "docker", "run", "--rm", "--user", f"{os.getuid()}:{os.getgid()}",
        "-v", f"{WORK}:/run", "-w", "/run",
        "hpretl/iic-osic-tools:latest", "--skip",
        "bash", "-lc", "python3 /run/run_and_parse.py",
    ]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        raise RuntimeError(f"VACASK batch failed:\n{r.stdout[-600:]}\n{r.stderr[-600:]}")
    print(r.stdout.strip(), flush=True)

    results = []
    for m in metas:
        d = np.load(WORK / m["tag"] / "parsed.npz")
        dv1_sp, q1_sp, dv2_sp = d["dv1_sp"], d["q1_sp"], d["dv2_sp"]
        e_core, e_clk, e_in = float(d["e_core_pj"]), float(d["e_clk_pj"]), float(d["e_in_pj"])
        e_tot = e_core + e_clk + e_in
        dv1_ref, h1_ref, dv2_ref = gpu_reference(ck, xs, m["vdd"])

        r_l1 = float(np.corrcoef(dv1_sp.ravel(), dv1_ref.ravel())[0, 1])
        rmse_l1 = float(np.sqrt(np.mean((dv1_sp - dv1_ref) ** 2))) * 1e3
        bit_match = float(np.mean(q1_sp == h1_ref)) * 100.0
        r_l2 = float(np.corrcoef(dv2_sp.ravel(), dv2_ref.ravel())[0, 1])
        rmse_l2 = float(np.sqrt(np.mean((dv2_sp - dv2_ref) ** 2))) * 1e3
        pred_sp = dv2_sp.argmax(axis=1)
        pred_gpu = dv2_ref.argmax(axis=1)
        acc_sp = float(np.mean(pred_sp == y_true)) * 100.0
        acc_gpu = float(np.mean(pred_gpu == y_true)) * 100.0
        agree = float(np.mean(pred_sp == pred_gpu)) * 100.0
        edp_fjs = (e_tot * 1e3) * (m["t_cyc"] * 1e-9)

        row = {
            "tag": m["tag"], "pdk": "asap7", "simulator": "VACASK_BSIMCMG",
            "corner": m["corner"], "temp_c": m["temp_c"], "vdd": m["vdd"], "mm": m["mm"],
            "n_fets": m["n_fets"], "n_cap_inst": m["n_caps"], "n_digits": m["n_cyc"],
            "t_cyc_ns": m["t_cyc"],
            "e_tot_pJ": round(e_tot, 4), "e_core_pJ": round(e_core, 4),
            "e_clk_pJ": round(e_clk, 4), "e_in_pJ": round(e_in, 4),
            "edp_fJ_s": round(edp_fjs, 7),
            "p_hold_median_uW": round(float(d["p_hold_med_uw"]), 3),
            "l1_corr_r": round(r_l1, 5), "l1_rmse_mV": round(rmse_l1, 2),
            "l1_sa_bit_match_pct": round(bit_match, 2),
            "l2_corr_r": round(r_l2, 5), "l2_rmse_mV": round(rmse_l2, 2),
            "acc_spice_pct": round(acc_sp, 1), "acc_gpu_pct": round(acc_gpu, 1),
            "gpu_spice_pred_match_pct": round(agree, 1),
            "preds_spice": [int(x) for x in pred_sp],
            "preds_gpu": [int(x) for x in pred_gpu],
            "y_true": [int(x) for x in y_true],
        }
        results.append(row)
        mm_tag = "+MM" if row["mm"] else "   "
        print(
            f"  {row['corner']:2s}{mm_tag}@{row['temp_c']:4.0f}C {row['vdd']:.2f}V | "
            f"E={row['e_tot_pJ']:6.3f}pJ (core={row['e_core_pJ']:5.3f} clk={row['e_clk_pJ']:5.3f} in={row['e_in_pJ']:5.3f}) | "
            f"T={row['t_cyc_ns']:.2f}ns EDP={row['edp_fJ_s']:.6f}fJ*s | P_hold={row['p_hold_median_uW']:5.2f}uW | "
            f"L1 r={row['l1_corr_r']:.5f} ({row['l1_rmse_mV']:.2f}mV, bit={row['l1_sa_bit_match_pct']:.1f}%) | "
            f"L2 r={row['l2_corr_r']:.5f} ({row['l2_rmse_mV']:.2f}mV) | "
            f"acc={row['acc_spice_pct']:.0f}% (GPU={row['acc_gpu_pct']:.0f}%, match={row['gpu_spice_pred_match_pct']:.0f}%)",
            flush=True,
        )

    out_obj = {
        "ckpt": str(args.ckpt), "pdk": "asap7", "simulator": "VACASK_BSIMCMG",
        "digit_indices": idxs, "wall_sec": round(time.perf_counter() - t0, 1), "corners": results,
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(out_obj, indent=2))
    print(f"  [SAVED] {args.out_json} (wall={out_obj['wall_sec']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
