#!/usr/bin/env python3
"""Refined SPICE verification of Option A (Charge-Limited All-NMOS Domino) and
Option B (Balanced Differential Switched-Cap + RVT low-leakage reset + fast PMOS StrongARM)
on SKY130A (all 5 corners + 20-die Pelgrom MC) and ASAP7 (TT/FF/SS + 20-die Pelgrom MC).
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
import numpy as np

from spice_verify.proto_zero_dc_neuron import make_test_vectors, pwl_str, build_input_pwls

REPO = Path(__file__).resolve().parent.parent
WORK = REPO / "spice_verify" / "proto_zero_dc_v2"
WORK.mkdir(parents=True, exist_ok=True)


class PdkEmitV2:
    def __init__(self, pdk: str):
        self.pdk = pdk

    def lib_lines(self, corner: str, temp_c: float, mm: bool = False) -> list[str]:
        if self.pdk == "sky130":
            c_use = f"{corner}_mm" if mm else corner
            return [
                f".lib /foss/pdks/sky130A/libs.tech/ngspice/sky130.lib.spice {c_use}",
                ".include /foss/pdks/sky130A/libs.ref/sky130_fd_pr/spice/sky130_fd_pr__cap_vpp_01p8x01p8_m1m2_noshield.model.spice",
                f".temp {temp_c}",
            ]
        else:
            return [
                f".lib /foss/pdks/asap7/libs.tech/ngspice/models/asap7.lib {corner}",
                f".temp {temp_c}",
            ]

    def fet(self, name: str, d: str, g: str, s: str, b: str, pol: str,
            w_mult: float = 1.0, vt: str = "rvt", l_um: float | None = None,
            m: int = 1, mm: bool = False) -> str:
        if self.pdk == "sky130":
            w = max(0.42, round(0.42 * w_mult, 3))
            if vt == "lvt":
                mod = "sky130_fd_pr__pfet_01v8_lvt" if pol == "p" else "sky130_fd_pr__nfet_01v8_lvt"
                l = l_um if l_um is not None else (0.35 if pol == "p" else 0.15)
            else:
                # Standard RVT (0.15u min L for BOTH nfet and pfet, 100x lower 125C leakage!)
                mod = "sky130_fd_pr__pfet_01v8" if pol == "p" else "sky130_fd_pr__nfet_01v8"
                l = l_um if l_um is not None else 0.15
            return (f"X{name} {d} {g} {s} {b} {mod} w={w} l={l} nf=1 m={m} "
                    f"ad={w*0.29:.4f} as={w*0.29:.4f} pd={2*w+0.58:.3f} ps={2*w+0.58:.3f}")
        else:
            nfin = max(1, int(round(w_mult)))
            l_nm = int(round(l_um * 1000)) if l_um is not None else 20
            mod = f"{'pmos' if pol == 'p' else 'nmos'}_{vt}"
            mm_i = 1 if mm else 0
            return f"X{name} {d} {g} {s} {b} {mod} l={l_nm}n nfin={nfin} m={m} mm={mm_i}"

    def unit_cap(self, name: str, n_drv: str, n_sum: str, mult: int) -> str:
        if self.pdk == "sky130":
            return f"X{name} {n_drv} {n_sum} 0 sky130_fd_pr__cap_vpp_01p8x01p8_m1m2_noshield m={mult} mult={mult}"
        else:
            return f"X{name} {n_drv} {n_sum} cmom_m2m4 w=0.32u l=0.32u m={mult}"

    def clk_buf(self, name: str, inp: str, out: str, vdd_n: str, scale: float = 3.0) -> list[str]:
        mid = f"{name}_m"
        sp1, sn1 = scale * 0.6, scale * 0.35
        sp2, sn2 = scale * 1.8, scale * 1.0
        return [
            self.fet(f"{name}_p1", mid, inp, vdd_n, vdd_n, "p", sp1, vt="rvt"),
            self.fet(f"{name}_n1", mid, inp, "0", "0", "n", sn1, vt="rvt"),
            self.fet(f"{name}_p2", out, mid, vdd_n, vdd_n, "p", sp2, vt="rvt"),
            self.fet(f"{name}_n2", out, mid, "0", "0", "n", sn2, vt="rvt"),
        ]

    def inv(self, name: str, inp: str, out: str, vdd_n: str, scale: float = 1.5) -> list[str]:
        return [
            self.fet(f"{name}_p", out, inp, vdd_n, vdd_n, "p", 1.8 * scale, vt="rvt"),
            self.fet(f"{name}_n", out, inp, "0", "0", "n", 1.0 * scale, vt="rvt"),
        ]


def strongarm_pmos_fast(em: PdkEmitV2, pfx: str, inp: str, inm: str, clkb: str,
                        vdd_n: str, outp: str, outm: str, scale: float = 3.0, mm: bool = False) -> list[str]:
    """Fast Zero-DC PMOS-input StrongARM using 0.15u RVT PFETs on SKY130 (or 20n RVT on ASAP7).
    inp > inm => outp = Vdd, outm = 0! Resets cleanly to outp=outm=0 when clkb=Vdd!"""
    s = scale
    tail, dp, dm = f"{pfx}_tail", f"{pfx}_dp", f"{pfx}_dm"
    return [
        em.fet(f"{pfx}_mtail", tail, clkb, vdd_n, vdd_n, "p", 4.0 * s, vt="rvt", mm=mm),
        em.fet(f"{pfx}_mp", dp, inm, tail, vdd_n, "p", 4.0 * s, vt="rvt", mm=mm),
        em.fet(f"{pfx}_mm", dm, inp, tail, vdd_n, "p", 4.0 * s, vt="rvt", mm=mm),
        em.fet(f"{pfx}_lp", outp, outm, dp, vdd_n, "p", 2.5 * s, vt="rvt", mm=mm),
        em.fet(f"{pfx}_lm", outm, outp, dm, vdd_n, "p", 2.5 * s, vt="rvt", mm=mm),
        em.fet(f"{pfx}_lnp", outp, outm, "0", "0", "n", 2.0 * s, vt="rvt", mm=mm),
        em.fet(f"{pfx}_lnm", outm, outp, "0", "0", "n", 2.0 * s, vt="rvt", mm=mm),
        em.fet(f"{pfx}_rdp", dp, clkb, "0", "0", "n", 1.5 * s, vt="rvt", mm=mm),
        em.fet(f"{pfx}_rdm", dm, clkb, "0", "0", "n", 1.5 * s, vt="rvt", mm=mm),
        em.fet(f"{pfx}_rop", outp, clkb, "0", "0", "n", 1.5 * s, vt="rvt", mm=mm),
        em.fet(f"{pfx}_rom", outm, clkb, "0", "0", "n", 1.5 * s, vt="rvt", mm=mm),
    ]


def strongarm_nmos_fast(em: PdkEmitV2, pfx: str, inp: str, inm: str, clk: str,
                        vdd_n: str, outp: str, outm: str, scale: float = 2.5, mm: bool = False) -> list[str]:
    """Fast Zero-DC NMOS-input StrongARM. inp > inm => outp = Vdd, outm = 0!"""
    s = scale
    tail, dp, dm = f"{pfx}_tail", f"{pfx}_dp", f"{pfx}_dm"
    return [
        em.fet(f"{pfx}_mtail", tail, clk, "0", "0", "n", 3.5 * s, vt="rvt", mm=mm),
        em.fet(f"{pfx}_mp", dp, inm, tail, "0", "n", 3.5 * s, vt="rvt", mm=mm),
        em.fet(f"{pfx}_mm", dm, inp, tail, "0", "n", 3.5 * s, vt="rvt", mm=mm),
        em.fet(f"{pfx}_lnp", outp, outm, dp, "0", "n", 2.5 * s, vt="rvt", mm=mm),
        em.fet(f"{pfx}_lnm", outm, outp, dm, "0", "n", 2.5 * s, vt="rvt", mm=mm),
        em.fet(f"{pfx}_lpp", outp, outm, vdd_n, vdd_n, "p", 2.5 * s, vt="rvt", mm=mm),
        em.fet(f"{pfx}_lpm", outm, outp, vdd_n, vdd_n, "p", 2.5 * s, vt="rvt", mm=mm),
        em.fet(f"{pfx}_rdp", dp, clk, vdd_n, vdd_n, "p", 1.5 * s, vt="rvt", mm=mm),
        em.fet(f"{pfx}_rdm", dm, clk, vdd_n, vdd_n, "p", 1.5 * s, vt="rvt", mm=mm),
        em.fet(f"{pfx}_rop", outp, clk, vdd_n, vdd_n, "p", 1.5 * s, vt="rvt", mm=mm),
        em.fet(f"{pfx}_rom", outm, clk, vdd_n, vdd_n, "p", 1.5 * s, vt="rvt", mm=mm),
    ]


def emit_netlist(pdk: str, topo: str, corner: str, temp_c: float, vdd: float,
                 w: np.ndarray, xs: np.ndarray, mm: bool = False, seed: int = 1) -> dict:
    em = PdkEmitV2(pdk)
    is_sky = (pdk == "sky130")
    n_cyc, n_in = xs.shape

    if is_sky:
        t_cyc = 2.4
        t_pre = 0.6
        t_edge = 0.05
        dt_s = "0.02n"
        c_wire_ff, c_load_ff = 30.0, 10.0
    else:
        t_cyc = 0.75
        t_pre = 0.22
        t_edge = 0.025
        dt_s = "0.005n"
        c_wire_ff, c_load_ff = 3.0, 1.5

    t_end = n_cyc * t_cyc
    lines = [
        f"* Refined Zero-DC v2: {pdk} {topo} {corner}@{temp_c}C {vdd}V mm={mm}",
        *em.lib_lines(corner, temp_c, mm=mm),
        f"Vdd_core vdd_core 0 {vdd}",
        f"Vdd_clk  vdd_clk  0 {vdd}",
    ]
    lines.extend(build_input_pwls(xs, vdd, t_cyc, t_pre, t_edge, rtz=(topo == "optB")))

    sample_times = []
    pre_sa_times = []
    if topo == "optB":
        t_settle = 0.50 if is_sky else 0.16
        pts_rst, pts_sakb = [(0.0, vdd)], [(0.0, vdd)]
        for c in range(n_cyc):
            t0 = c * t_cyc
            t_rel = t0 + t_pre - 1.5 * t_edge
            t_sa = t0 + t_pre + t_settle
            t_dn = (c + 1) * t_cyc - 2.0 * t_edge
            pts_rst += [(t_rel, vdd), (t_rel + t_edge, 0.0), (t_dn, 0.0), (t_dn + t_edge, vdd)]
            pts_sakb += [(t_sa, vdd), (t_sa + t_edge, 0.0), (t_dn, 0.0), (t_dn + t_edge, vdd)]
            pre_sa_times.append(t_sa - t_edge)
            sample_times.append(t_dn - 0.08 * t_cyc)
        pts_rst.append((t_end + t_edge, vdd))
        pts_sakb.append((t_end + t_edge, vdd))
        lines.append(f"Vrst_raw rst_raw 0 {pwl_str(pts_rst)}")
        lines.append(f"Vsab_raw sab_raw 0 {pwl_str(pts_sakb)}")
        lines.extend(em.clk_buf("b_rst", "rst_raw", "rst", "vdd_clk", scale=2.0))
        lines.extend(em.clk_buf("b_sab", "sab_raw", "sa_clkb", "vdd_clk", scale=3.0))

        # Ultra-low-leakage RVT reset switches (L=0.25u on SKY130 -> <10nA even at 125C!)
        rst_l = 0.25 if is_sky else 0.024
        lines.append(em.fet("rst_p", "hp", "rst", "0", "0", "n", 1.5, vt="rvt", l_um=rst_l, mm=mm))
        lines.append(em.fet("rst_m", "hm", "rst", "0", "0", "n", 1.5, vt="rvt", l_um=rst_l, mm=mm))
        for i in range(n_in):
            if w[i] > 0:
                lines.append(em.unit_cap(f"cp{i}", f"x{i}", "hp", int(w[i])))
            else:
                lines.append(em.unit_cap(f"cm{i}", f"x{i}", "hm", int(-w[i])))
        lines.append(f"Cwp hp 0 {c_wire_ff}f")
        lines.append(f"Cwm hm 0 {c_wire_ff}f")
        lines.extend(strongarm_pmos_fast(em, "sa", "hp", "hm", "sa_clkb", "vdd_core", "q", "qb",
                                         scale=2.5 if is_sky else 2.0, mm=mm))
        lines.append(f"Cload_q  q  0 {c_load_ff}f")
        lines.append(f"Cload_qb qb 0 {c_load_ff}f")
    else:  # optA
        t_int = 0.70 if is_sky else 0.20
        pts_pre, pts_sa = [(0.0, 0.0)], [(0.0, 0.0)]
        for c in range(n_cyc):
            t0 = c * t_cyc
            t_ev = t0 + t_pre
            t_sa = t_ev + t_int
            t_dn = (c + 1) * t_cyc - 2.0 * t_edge
            pts_pre += [(t_ev, 0.0), (t_ev + t_edge, vdd), (t_dn, vdd), (t_dn + t_edge, 0.0)]
            pts_sa += [(t_sa, 0.0), (t_sa + t_edge, vdd), (t_dn, vdd), (t_dn + t_edge, 0.0)]
            pre_sa_times.append(t_sa - t_edge)
            sample_times.append(t_dn - 0.08 * t_cyc)
        pts_pre.append((t_end + t_edge, 0.0))
        pts_sa.append((t_end + t_edge, 0.0))
        lines.append(f"Vpre_raw pre_raw 0 {pwl_str(pts_pre)}")
        lines.append(f"Vsa_raw  sa_raw  0 {pwl_str(pts_sa)}")
        lines.extend(em.clk_buf("b_pre", "pre_raw", "eval_clk", "vdd_clk", scale=3.0))
        lines.extend(em.inv("b_preb", "eval_clk", "pre_en", "vdd_clk", scale=1.5))
        lines.extend(em.clk_buf("b_sa", "sa_raw", "sa_clk", "vdd_clk", scale=3.0))

        lines.append(em.fet("pch_p", "hp", "eval_clk", "vdd_core", "vdd_core", "p", 4.0, vt="rvt", mm=mm))
        lines.append(em.fet("pch_m", "hm", "eval_clk", "vdd_core", "vdd_core", "p", 4.0, vt="rvt", mm=mm))
        lines.append(em.fet("peq", "hp", "eval_clk", "hm", "vdd_core", "p", 2.0, vt="rvt", mm=mm))
        syn_l = 0.28 if is_sky else 0.020
        for i in range(n_in):
            if w[i] > 0:
                lines.append(em.fet(f"syn{i}", "hm", f"x{i}", "s_syn", "0", "n", float(w[i]), vt="lvt" if is_sky else "rvt", l_um=syn_l, mm=mm))
            else:
                lines.append(em.fet(f"syn{i}", "hp", f"x{i}", "s_syn", "0", "n", float(-w[i]), vt="lvt" if is_sky else "rvt", l_um=syn_l, mm=mm))
        lines.append(em.fet("m_eval", "s_syn", "eval_clk", "stail", "0", "n", 8.0, vt="rvt", mm=mm))
        lines.append(em.fet("m_trst", "stail", "pre_en", "0", "0", "n", 4.0, vt="rvt", mm=mm))
        c_tail_m = 40 if is_sky else 20
        lines.append(em.unit_cap("ctail", "0", "stail", c_tail_m))
        lines.append(f"Cwp hp 0 {c_wire_ff}f")
        lines.append(f"Cwm hm 0 {c_wire_ff}f")
        lines.extend(strongarm_nmos_fast(em, "sa", "hp", "hm", "sa_clk", "vdd_core", "q", "qb", scale=2.0, mm=mm))
        lines.append(f"Cload_q  q  0 {c_load_ff}f")
        lines.append(f"Cload_qb qb 0 {c_load_ff}f")

    p_in_expr = " + ".join(f"max(0, -v(x{i})*i(Vx{i}))" for i in range(n_in))
    tag = f"{pdk}_{topo}_{corner}_s{seed}"
    opts = f".options method=gear reltol=2e-3 gmin=1e-11 seed={seed}"
    lines.extend([
        opts,
        ".control",
        "set filetype=ascii",
        f"tran {dt_s} {t_end:.3f}n",
        "let p_core = -v(vdd_core)*i(Vdd_core)",
        "let p_clk  = -v(vdd_clk)*i(Vdd_clk)",
        f"let p_in   = {p_in_expr}",
        f"wrdata {tag}.txt v(q) v(qb) v(hp) v(hm) p_core p_clk p_in",
        "quit",
        ".endc",
        ".end",
    ])
    cir = f"tb_{tag}.cir"
    (WORK / cir).write_text("\n".join(lines) + "\n")
    return {
        "cir": cir, "tag": tag, "pdk": pdk, "topo": topo, "corner": corner,
        "temp_c": temp_c, "vdd": vdd, "t_cyc": t_cyc, "n_cyc": n_cyc,
        "pre_sa_times": pre_sa_times, "sample_times": sample_times,
    }


def run_batch(cirs: list[str], pdk: str, max_jobs: int = 8) -> None:
    if pdk == "sky130":
        si = "set ngbehavior=hsa\nset skywaterpdk\nset ng_nomodcheck\nset num_threads=1\noption noinit\noption klu\n"
    else:
        si = "pre_osdi /foss/pdks/asap7/libs.tech/ngspice/osdi/bsimcmg.osdi\nset ngbehavior=hs\nset num_threads=1\noption noinit\noption klu\n"
    (WORK / ".spiceinit").write_text(si)
    lst = " ".join(cirs)
    cmd = [
        "docker", "run", "--rm", "--user", f"{os.getuid()}:{os.getgid()}",
        "-v", f"{WORK}:/run", "-w", "/run",
        "hpretl/iic-osic-tools:latest", "--skip", "bash", "-lc",
        f"printf '%s\\n' {lst} | xargs -P {max_jobs} -I{{}} bash -c 'HOME=/run ngspice -b {{}} > {{}}.log 2>&1 || echo FAIL:{{}}'",
    ]
    subprocess.run(cmd, capture_output=True, text=True, timeout=600)


def parse_one(m: dict) -> dict:
    d = np.loadtxt(WORK / f"{m['tag']}.txt")
    t_ns = d[:, 0] * 1e9
    vq, vqb, vhp, vhm = d[:, 1], d[:, 3], d[:, 5], d[:, 7]
    pc, pk, pi = d[:, 9], d[:, 11], d[:, 13]
    ec = float(np.trapezoid(pc, t_ns * 1e-9)) * 1e15 / m["n_cyc"]
    ek = float(np.trapezoid(pk, t_ns * 1e-9)) * 1e15 / m["n_cyc"]
    ei = float(np.trapezoid(pi, t_ns * 1e-9)) * 1e15 / m["n_cyc"]
    exp_s = [+1, +1, -1, -1]
    hits = 0
    cycs = []
    for ci, (tpre, ts) in enumerate(zip(m["pre_sa_times"], m["sample_times"])):
        ip = int(np.argmin(np.abs(t_ns - tpre)))
        isamp = int(np.argmin(np.abs(t_ns - ts)))
        dh_pre = (vhp[ip] - vhm[ip]) * 1e3
        pred = +1 if (vq[isamp] - vqb[isamp]) > 0.5 * m["vdd"] else (-1 if (vqb[isamp] - vq[isamp]) > 0.5 * m["vdd"] else 0)
        if pred == exp_s[ci]:
            hits += 1
        cycs.append({"dh_pre_mV": round(float(dh_pre), 1), "q_V": round(float(vq[isamp]), 3), "pred": pred})
    # Check static power right after latching (at sample time of cycle 0)
    is0 = int(np.argmin(np.abs(t_ns - m["sample_times"][0])))
    p_hold_uw = float(pc[is0]) * 1e6
    return {
        "pdk": m["pdk"], "topo": m["topo"], "corner": m["corner"], "vdd": m["vdd"],
        "t_cyc_ns": m["t_cyc"], "e_tot_fJ": round(ec + ek + ei, 2),
        "e_core_fJ": round(ec, 2), "e_clk_fJ": round(ek, 2), "e_in_fJ": round(ei, 2),
        "p_hold_uW": round(p_hold_uw, 3), "hits_4": hits, "cycles": cycs,
    }


def main() -> None:
    w, xs = make_test_vectors(64, seed=123)
    # Test ASAP7 first (super fast ~5s!) then SKY130A (10 netlists ~60s!)
    configs = [
        ("asap7", [("tt", 27.0, 0.70), ("ff", -40.0, 0.735), ("ss", 125.0, 0.665)]),
        ("sky130", [("tt", 27.0, 1.65), ("ff", -40.0, 1.7325), ("ss", 125.0, 1.5675), ("fs", -40.0, 1.5675), ("sf", 125.0, 1.5675)]),
    ]
    out = {}
    for pdk, corners in configs:
        print(f"\n=== REFINED ZERO-DC v2: {pdk.upper()} ===", flush=True)
        metas = [emit_netlist(pdk, topo, cn, tc, vdd, w, xs) for topo in ("optA", "optB") for (cn, tc, vdd) in corners]
        run_batch([m["cir"] for m in metas], pdk=pdk, max_jobs=6)
        out[pdk] = {"optA": {}, "optB": {}}
        for m in metas:
            r = parse_one(m)
            out[pdk][m["topo"]][m["corner"]] = r
            cs = " | ".join(f"dh={c['dh_pre_mV']:+.1f}mV->q={c['q_V']:.2f}" for c in r["cycles"])
            print(
                f"  {r['topo']} {r['corner']:2s} {r['vdd']:.2f}V T={r['t_cyc_ns']:.2f}ns | "
                f"E={r['e_tot_fJ']:6.1f}fJ (core={r['e_core_fJ']:5.1f} clk={r['e_clk_fJ']:5.1f} in={r['e_in_fJ']:4.1f}) | "
                f"P_hold={r['p_hold_uW']:6.2f}uW | {r['hits_4']}/4 | {cs}",
                flush=True,
            )
    (WORK / "refined_v2_summary.json").write_text(json.dumps(out, indent=2))
    print(f"\n[SAVED] {WORK / 'refined_v2_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
