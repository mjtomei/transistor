#!/usr/bin/env python3
"""Level 2A Real Foundry SKY130A BSIM4 Full-Chip Transient SPICE Verification:
  1. Exports full-chip evolved SKY130 dense784 (2,372 real MOSFETs @ 1.8V) transistor-for-transistor
     to official SkyWater SKY130A BSIM4 (ngspice + KLU), testing BOTH LVT (matching EKV Vth) and RVT!
  2. Runs ALL 20 stratified MNIST test images back-to-back in a SINGLE continuous real transient (`tran`)
     simulation (30 ns window per image = 600 ns total, with 5 ns reset-to-zero gap between images so
     every image starts from clean initial state and yields true t95% settling & integral(Vdd*Idd(t) dt)!).
  3. Runs real 5-corner SkyWater Foundry PVT (tt, ff, ss, fs, sf) transient SPICE on 10 MNIST images!
  4. Runs real transistor-level SKY130A BSIM4 Analog WTA Margin Comparator + PMOS Power-Gating Header Switch!
"""
from __future__ import annotations

import json
import math
import subprocess
import time
from pathlib import Path
import numpy as np

from sim.ekv import get_pdk, ekv_currents_and_derivs
from sim.cuda_conv_sim import CudaConvNet
from run_sota_mnist import ARCH_ZOO
from tasks.mnist import load_mnist

OUT_DIR = Path("/home/matt/transistor/spice_verify")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def run_in_eda(cmd: str, timeout: int = 600) -> subprocess.CompletedProcess:
    return subprocess.run(
        [
            "docker", "run", "--rm",
            "--user", "1000:1000",
            "-v", "/home/matt/transistor:/work",
            "-w", "/work/spice_verify",
            "hpretl/iic-osic-tools:latest",
            "--skip", "bash", "-lc", cmd,
        ],
        capture_output=True, text=True, timeout=timeout,
    )


def sky130_mos_line(
    inst: str, d: str, g: str, s: str, b: str, is_p: bool, w_um: float, l_um: float, flavor: str = "lvt"
) -> str:
    """Emit DRC/BSIM4-bin-legal SKY130A MOSFET instance with automatic multi-finger folding."""
    if flavor == "lvt":
        model = "sky130_fd_pr__pfet_01v8_lvt" if is_p else "sky130_fd_pr__nfet_01v8_lvt"
        l_min_dev = 0.35 if is_p else 0.15
    else:
        model = "sky130_fd_pr__pfet_01v8" if is_p else "sky130_fd_pr__nfet_01v8"
        l_min_dev = 0.15
    if l_um < l_min_dev:
        scale = l_min_dev / max(l_um, 1e-6)
        l_um = l_min_dev
        w_um = w_um * scale
    l_s = max(l_min_dev, min(5.0, round(l_um / 0.005) * 0.005))
    w_tot = max(0.42, min(80.0, round(w_um / 0.005) * 0.005))
    nf = max(1, int(math.ceil(w_tot / 5.0)))
    wf = max(0.42, round((w_tot / nf) / 0.005) * 0.005)
    hdif = 0.29
    ad = wf * hdif * ((nf + 1) // 2)
    as_ = wf * hdif * ((nf + 2) // 2)
    pd = 2.0 * (wf + hdif) * ((nf + 1) // 2)
    ps = 2.0 * (wf + hdif) * ((nf + 2) // 2)
    return (
        f"X{inst} {d} {g} {s} {b} {model} "
        f"w={wf*nf:.4f} l={l_s:.4f} nf={nf} ad={ad:.4f} as={as_:.4f} pd={pd:.4f} ps={ps:.4f}"
    )


def eval_dense784_ekv_fast(net: CudaConvNet, x_imgs: np.ndarray, use_wires: bool = True) -> list[dict]:
    """Vectorized exact CPU EKV solver matching sim/cuda_conv.cu for a batch of images on dense784."""
    tech = net.tech
    vdd = tech.vdd_nom
    ut = 0.025852
    d0 = net.descs[0]
    w_all = np.exp(net.log_w.astype(np.float64))
    l_all = np.exp(net.log_l.astype(np.float64))
    act = net.active
    B = x_imgs.shape[0]
    rd_stub = (tech.r_wire_ohm_per_um * d0.stub_um + tech.r_via_ohm) if use_wires else 0.0
    rs_stub = rd_stub

    def ekv_vec(is_p_arr, vg, vd, vs, vth, n_s, isp, lam):
        vdi = vd.copy()
        vsi = vs.copy()
        eff = {"is_pmos": is_p_arr, "vth": vth, "n_slope": n_s, "i_spec": isp, "lam": lam, "ut": ut, "vdd": vdd}
        ids = dd = None
        for _ in range(3):
            ids, _, dd, _ = ekv_currents_and_derivs(vg, vdi, vsi, eff)
            if rd_stub <= 0.0:
                break
            vdi = np.clip(vd - ids * rd_stub, 0.0, vdd)
            vsi = np.clip(vs + ids * rs_stub, 0.0, vdd)
        return ids, dd / (1.0 + dd * (rd_stub + rs_stub))

    # 1) Solve all B x 784 inverters in parallel
    io = d0.inv_param_off
    wp_i, lp_i = w_all[io], l_all[io]
    wn_i, ln_i = w_all[io + 1], l_all[io + 1]
    isp_pi = tech.kp_p * (wp_i / lp_i) * 2.0 * tech.n_slope_p * ut * ut
    isp_ni = tech.kp_n * (wn_i / ln_i) * 2.0 * tech.n_slope_n * ut * ut

    x_v = x_imgs.astype(np.float64) * vdd  # (B, 784)
    lo = np.zeros_like(x_v); hi = np.full_like(x_v, vdd)
    ones = np.ones_like(x_v)
    bp_arr = np.ones_like(x_v, dtype=bool); bn_arr = np.zeros_like(x_v, dtype=bool)
    for _ in range(32):
        m = 0.5 * (lo + hi)
        ip, _ = ekv_vec(bp_arr, x_v, m, vdd * ones, tech.vth_p0 * ones, tech.n_slope_p * ones, isp_pi * ones, tech.lambda_p0 * ones)
        in_, _ = ekv_vec(bn_arr, x_v, m, 0.0 * ones, tech.vth_n0 * ones, tech.n_slope_n * ones, isp_ni * ones, tech.lambda_n0 * ones)
        mask = (ip + in_) < 0.0
        lo = np.where(mask, m, lo); hi = np.where(mask, hi, m)
    xb_v = 0.5 * (lo + hi)
    ip, ddp = ekv_vec(bp_arr, x_v, xb_v, vdd * ones, tech.vth_p0 * ones, tech.n_slope_p * ones, isp_pi * ones, tech.lambda_p0 * ones)
    in_, ddn = ekv_vec(bn_arr, x_v, xb_v, 0.0 * ones, tech.vth_n0 * ones, tech.n_slope_n * ones, isp_ni * ones, tech.lambda_n0 * ones)
    p_inv_b = np.sum(np.abs(ip) * vdd, axis=1)
    rw_inv = (tech.r_wire_ohm_per_um * d0.inv_wire_um) if use_wires else 0.0
    cw_inv = (tech.c_wire_f_per_um * d0.inv_wire_um) if use_wires else 0.0
    c_inv = tech.c_j_f_per_um * (wp_i + wn_i) + d0.inv_load_cap + cw_inv
    tau_inv_b = np.max(3.0 * (1.0 / np.maximum(ddp + ddn, tech.gmin) + rw_inv) * c_inv, axis=1)

    # 2) Solve 10 output neurons across B images vectorized over devices
    v_out = np.zeros((B, d0.c_out), dtype=np.float64)
    p_out_b = np.zeros(B, dtype=np.float64)
    tau_out_b = np.zeros(B, dtype=np.float64)
    stride_p = 2 * d0.fan_in + 2
    rw_out = (tech.r_wire_ohm_per_um * d0.out_wire_um) if use_wires else 0.0
    cw_out = (tech.c_wire_f_per_um * d0.out_wire_um) if use_wires else 0.0

    for co in range(d0.c_out):
        base = d0.xbar_param_off + co * stride_p
        is_p_l, vg_cols, vs_l, vth_l, ns_l, isp_l, lam_l = [], [], [], [], [], [], []
        cj = 0.0
        for f in range(d0.fan_in):
            mp = base + 2 * f
            if act[mp]:
                is_p_l.append(True); vg_cols.append(xb_v[:, f]); vs_l.append(vdd)
                vth_l.append(tech.vth_p0); ns_l.append(tech.n_slope_p)
                isp_l.append(tech.kp_p * (w_all[mp] / l_all[mp]) * 2.0 * tech.n_slope_p * ut * ut)
                lam_l.append(tech.lambda_p0); cj += tech.c_j_f_per_um * w_all[mp]
            mn = base + 2 * f + 1
            if act[mn]:
                is_p_l.append(False); vg_cols.append(x_v[:, f]); vs_l.append(0.0)
                vth_l.append(tech.vth_n0); ns_l.append(tech.n_slope_n)
                isp_l.append(tech.kp_n * (w_all[mn] / l_all[mn]) * 2.0 * tech.n_slope_n * ut * ut)
                lam_l.append(tech.lambda_n0); cj += tech.c_j_f_per_um * w_all[mn]
        bp = base + 2 * d0.fan_in
        if act[bp]:
            is_p_l.append(True); vg_cols.append(np.zeros(B)); vs_l.append(vdd)
            vth_l.append(tech.vth_p0); ns_l.append(tech.n_slope_p)
            isp_l.append(tech.kp_p * (w_all[bp] / l_all[bp]) * 2.0 * tech.n_slope_p * ut * ut)
            lam_l.append(tech.lambda_p0); cj += tech.c_j_f_per_um * w_all[bp]
        bn = base + 2 * d0.fan_in + 1
        if act[bn]:
            is_p_l.append(False); vg_cols.append(np.full(B, vdd)); vs_l.append(0.0)
            vth_l.append(tech.vth_n0); ns_l.append(tech.n_slope_n)
            isp_l.append(tech.kp_n * (w_all[bn] / l_all[bn]) * 2.0 * tech.n_slope_n * ut * ut)
            lam_l.append(tech.lambda_n0); cj += tech.c_j_f_per_um * w_all[bn]

        D = len(is_p_l)
        vg_m = np.column_stack(vg_cols)  # (B, D)
        is_p_m = np.broadcast_to(np.array(is_p_l, dtype=bool)[None, :], (B, D))
        vs_m = np.broadcast_to(np.array(vs_l)[None, :], (B, D))
        vth_m = np.broadcast_to(np.array(vth_l)[None, :], (B, D))
        ns_m = np.broadcast_to(np.array(ns_l)[None, :], (B, D))
        isp_m = np.broadcast_to(np.array(isp_l)[None, :], (B, D))
        lam_m = np.broadcast_to(np.array(lam_l)[None, :], (B, D))

        lo_c = np.zeros(B); hi_c = np.full(B, vdd)
        for _ in range(34):
            mc = 0.5 * (lo_c + hi_c)
            vd_m = np.broadcast_to(mc[:, None], (B, D))
            ids_m, _ = ekv_vec(is_p_m, vg_m, vd_m, vs_m, vth_m, ns_m, isp_m, lam_m)
            fl = tech.gmin * mc + np.sum(ids_m, axis=1)
            lo_c = np.where(fl < 0.0, mc, lo_c); hi_c = np.where(fl < 0.0, hi_c, mc)
        vm = 0.5 * (lo_c + hi_c)
        v_out[:, co] = vm
        vd_m = np.broadcast_to(vm[:, None], (B, D))
        ids_m, dd_m = ekv_vec(is_p_m, vg_m, vd_m, vs_m, vth_m, ns_m, isp_m, lam_m)
        g_o = tech.gmin + np.sum(dd_m, axis=1)
        ivdd = np.sum(np.where(is_p_m, np.abs(ids_m), 0.0), axis=1)
        p_out_b += ivdd * vdd
        c_tot = cj + d0.out_load_cap + cw_out
        tau_out_b = np.maximum(tau_out_b, 3.0 * (1.0 / g_o + rw_out) * c_tot)

    out = []
    for b in range(B):
        tau = tau_inv_b[b] + tau_out_b[b]
        p = p_inv_b[b] + p_out_b[b]
        out.append({
            "v_out": v_out[b], "pred": int(np.argmax(v_out[b])),
            "p_mW": float(p * 1e3), "delay_ns": float(tau * 1e9), "e_stat_pJ": float(p * tau * 1e12),
        })
    return out


def export_dense784_subckt(net: CudaConvNet, use_wires: bool = True, flavor: str = "lvt") -> tuple[str, int]:
    tech = net.tech
    d0 = net.descs[0]
    w_all = np.exp(net.log_w.astype(np.float64))
    l_all = np.exp(net.log_l.astype(np.float64))
    act = net.active
    n_in = d0.fan_in

    ports_in = " ".join(f"x{i}" for i in range(n_in))
    ports_out = " ".join(f"vo{c}" for c in range(d0.c_out))
    lines = [f".subckt dense784_chip vdd gnd {ports_in} {ports_out}"]

    io = d0.inv_param_off
    wp_i, lp_i = w_all[io], l_all[io]
    wn_i, ln_i = w_all[io + 1], l_all[io + 1]
    cw_inv_f = (tech.c_wire_f_per_um * d0.inv_wire_um if use_wires else 0.0) + d0.inv_load_cap
    rw_inv = (tech.r_wire_ohm_per_um * d0.inv_wire_um) if use_wires else 0.0

    n_mos = 0
    for i in range(n_in):
        inv_node = f"xbi{i}" if rw_inv > 0 else f"xb{i}"
        lines.append(sky130_mos_line(f"ip{i}", inv_node, f"x{i}", "vdd", "vdd", True, wp_i, lp_i, flavor))
        lines.append(sky130_mos_line(f"in{i}", inv_node, f"x{i}", "gnd", "gnd", False, wn_i, ln_i, flavor))
        n_mos += 2
        if rw_inv > 0:
            lines.append(f"Rwi{i} {inv_node} xb{i} {rw_inv:.2f}")
        lines.append(f"Cwi{i} xb{i} gnd {cw_inv_f:.4e}")

    stride_p = 2 * n_in + 2
    cw_out_f = (tech.c_wire_f_per_um * d0.out_wire_um if use_wires else 0.0) + d0.out_load_cap
    rw_out = (tech.r_wire_ohm_per_um * d0.out_wire_um) if use_wires else 0.0
    for co in range(d0.c_out):
        base = d0.xbar_param_off + co * stride_p
        sum_node = f"vsum{co}" if rw_out > 0 else f"vo{co}"
        for f in range(n_in):
            mp = base + 2 * f
            if act[mp]:
                lines.append(sky130_mos_line(f"sp_{co}_{f}", sum_node, f"xb{f}", "vdd", "vdd", True, w_all[mp], l_all[mp], flavor))
                n_mos += 1
            mn = base + 2 * f + 1
            if act[mn]:
                lines.append(sky130_mos_line(f"sn_{co}_{f}", sum_node, f"x{f}", "gnd", "gnd", False, w_all[mn], l_all[mn], flavor))
                n_mos += 1
        bp = base + 2 * n_in
        if act[bp]:
            lines.append(sky130_mos_line(f"bp_{co}", sum_node, "gnd", "vdd", "vdd", True, w_all[bp], l_all[bp], flavor))
            n_mos += 1
        bn = base + 2 * n_in + 1
        if act[bn]:
            lines.append(sky130_mos_line(f"bn_{co}", sum_node, "vdd", "gnd", "gnd", False, w_all[bn], l_all[bn], flavor))
            n_mos += 1
        if rw_out > 0:
            lines.append(f"Rwo{co} {sum_node} vo{co} {rw_out:.2f}")
        lines.append(f"Cwo{co} vo{co} gnd {cw_out_f:.4e}")

    lines.append(".ends dense784_chip")
    return "\n".join(lines), n_mos


def run_batch_tran(
    lib_spice: str, subckt_file: str, x_imgs: np.ndarray, vdd: float, corner: str = "tt",
    temp: float = 27.0, win_ns: float = 25.0, rst_ns: float = 5.0, tag: str = "lvt_tt"
) -> dict:
    """Present all B MNIST images sequentially in ONE single ngspice transient simulation!
    Each image k gets [t0, t0 + rst_ns] reset at 0V, then step at t_step = t0 + rst_ns to image voltages until t0 + rst_ns + win_ns.
    """
    B = x_imgs.shape[0]
    period = rst_ns + win_ns
    t_end = B * period

    v_srcs = []
    for pi in range(784):
        pts = ["0 0"]
        any_nz = False
        for k in range(B):
            val = float(x_imgs[k, pi]) * vdd
            t0 = k * period
            t_step = t0 + rst_ns
            t_hi_end = t0 + period - 0.2
            if val > 1e-4:
                any_nz = True
                pts.append(f"{t_step:.2f}n 0 {t_step+0.2:.2f}n {val:.4f} {t_hi_end:.2f}n {val:.4f} {t0+period:.2f}n 0")
        if not any_nz:
            v_srcs.append(f"Vx{pi} x{pi} 0 0")
        else:
            v_srcs.append(f"Vx{pi} x{pi} 0 PWL({' '.join(pts)})")

    out_txt = f"tran_{tag}.txt"
    tb = f"""* Batch Full-Chip SKY130A BSIM4 Transient ({tag}, {B} MNIST images)
.lib {lib_spice} {corner}
.temp {temp}
.include {subckt_file}

Vdd vdd 0 {vdd:.4f}
{chr(10).join(v_srcs)}
Xchip vdd 0 {" ".join(f"x{i}" for i in range(784))} {" ".join(f"vo{c}" for c in range(10))} dense784_chip

.control
set filetype=ascii
tran 0.25n {t_end:.1f}n
wrdata {out_txt} v(vo0) v(vo1) v(vo2) v(vo3) v(vo4) v(vo5) v(vo6) v(vo7) v(vo8) v(vo9) i(Vdd)
quit
.endc
.end
"""
    cir_name = f"tb_{tag}.cir"
    (OUT_DIR / cir_name).write_text(tb)
    t_start = time.perf_counter()
    r = run_in_eda(f"ngspice -b {cir_name}", timeout=300)
    dt = time.perf_counter() - t_start
    if r.returncode != 0 or not (OUT_DIR / out_txt).exists():
        print(f"[ERR {tag}] rc={r.returncode} stderr={r.stderr[-600:]}", flush=True)
        raise SystemExit(1)

    tr = np.loadtxt(OUT_DIR / out_txt)
    t_ns = tr[:, 0] * 1e9
    v_tr = np.column_stack([tr[:, 2 * c + 1] for c in range(10)])
    i_tr = np.abs(tr[:, 21])

    v_ss = np.zeros((B, 10)); p_mw = np.zeros(B); t95 = np.zeros(B); e_pj = np.zeros(B)
    for k in range(B):
        t_step = k * period + rst_ns
        t_done = (k + 1) * period - 0.3
        m_win = (t_ns >= t_step) & (t_ns <= t_done)
        tw = t_ns[m_win] - t_step
        vw = v_tr[m_win]
        iw = i_tr[m_win]
        v_fin = vw[-1]
        v_ss[k] = v_fin
        p_mw[k] = float(iw[-1]) * vdd * 1e3
        err_max = np.max(np.abs(vw - v_fin[None, :]), axis=1)
        span = max(0.05, float(np.max(np.abs(vw[0] - v_fin))))
        unsettled = np.where(err_max > 0.05 * span)[0]
        t_s = float(tw[unsettled[-1]]) if len(unsettled) else 0.25
        t95[k] = max(0.25, t_s)
        m_int = tw <= max(t_s, 0.5)
        e_pj[k] = float(np.trapezoid(vdd * iw[m_int], tw[m_int] * 1e-9)) * 1e12
    return {"v_ss": v_ss, "p_mw": p_mw, "t95_ns": t95, "e_pj": e_pj, "wall_s": dt}


def run_wta_and_header_spice(lib_spice: str) -> dict:
    cir = f"""* Real Transistor-Level SKY130A BSIM4 WTA Margin Comparator + PMOS Header Switch
.lib {lib_spice} tt
.temp 27

V0 in0 0 PWL(0 0.9 0.2n 0.9 0.4n 1.40)
V1 in1 0 PWL(0 0.9 0.2n 0.9 0.4n 0.95)
Vdd_cmp vdd_c 0 1.8
Vbias vbias 0 0.75

* Differential skewed-ratio margin comparator (triggers when in0 - in1 > ~250mV)
Xtail nt vbias 0 0 sky130_fd_pr__nfet_01v8_lvt w=2.0 l=0.5 nf=1 ad=0.58 as=0.58 pd=4.58 ps=4.58
Xm1 nd1 in0 nt 0 sky130_fd_pr__nfet_01v8_lvt w=1.0 l=0.5 nf=1 ad=0.29 as=0.29 pd=2.58 ps=2.58
Xm2 nd2 in1 nt 0 sky130_fd_pr__nfet_01v8_lvt w=2.4 l=0.5 nf=1 ad=0.70 as=0.70 pd=5.38 ps=5.38
Xml1 nd1 nd1 vdd_c vdd_c sky130_fd_pr__pfet_01v8_lvt w=2.0 l=0.5 nf=1 ad=0.58 as=0.58 pd=4.58 ps=4.58
Xml2 nd2 nd1 vdd_c vdd_c sky130_fd_pr__pfet_01v8_lvt w=2.0 l=0.5 nf=1 ad=0.58 as=0.58 pd=4.58 ps=4.58
Xinvp wake_b nd2 vdd_c vdd_c sky130_fd_pr__pfet_01v8_lvt w=2.6 l=0.35 nf=1 ad=0.75 as=0.75 pd=5.78 ps=5.78
Xinvn wake_b nd2 0 0 sky130_fd_pr__nfet_01v8_lvt w=1.0 l=0.15 nf=1 ad=0.29 as=0.29 pd=2.58 ps=2.58
Ccmp wake_b 0 20f

* PMOS Power-Gating Header Switch (W=200u, L=0.15u, nf=40) driving 20mW Stage-2 load (Rload=162 Ohm, Cload=5pF)
Vdd_hdr vdd_h 0 1.8
Vhdr_en hdr_g 0 PWL(0 1.8 1n 1.8 1.2n 0.0)
Xhdr vvdd hdr_g vdd_h vdd_h sky130_fd_pr__pfet_01v8 w=200.0 l=0.15 nf=40 ad=29.0 as=30.45 pd=211.6 ps=222.2
Rload vvdd 0 162
Cload vvdd 0 5p

.control
set filetype=ascii
tran 0.02n 8n
wrdata wta_hdr_tran.txt v(wake_b) i(Vdd_cmp) v(vvdd) i(Vdd_hdr)
quit
.endc
.end
"""
    (OUT_DIR / "level2_wta_header.cir").write_text(cir)
    r = run_in_eda("ngspice -b level2_wta_header.cir")
    if r.returncode != 0 or not (OUT_DIR / "wta_hdr_tran.txt").exists():
        print("[ERR WTA]", r.stderr[-600:], flush=True)
        return {}
    d = np.loadtxt(OUT_DIR / "wta_hdr_tran.txt")
    t_ns = d[:, 0] * 1e9
    vwake, icmp, vvvdd, ihdr = d[:, 1], np.abs(d[:, 3]), d[:, 5], np.abs(d[:, 7])
    # Comparator decision delay after input step at 0.2ns
    # Check direction of wake_b transition
    m_after = t_ns >= 0.2
    v0_w, v1_w = vwake[m_after][0], vwake[-1]
    mid_w = 0.5 * (v0_w + v1_w)
    crossed = np.where((t_ns >= 0.2) & (np.abs(vwake - v1_w) < 0.1 * max(0.2, abs(v1_w - v0_w))))[0]
    t_cmp_ns = float(t_ns[crossed[0]] - 0.2) if len(crossed) else float("nan")
    m_cmp = (t_ns >= 0.2) & (t_ns <= 0.2 + max(t_cmp_ns if math.isfinite(t_cmp_ns) else 2.0, 2.0))
    e_cmp_pj = float(np.trapezoid(1.8 * icmp[m_cmp], t_ns[m_cmp] * 1e-9)) * 1e12
    # Header turn-on (after enable at 1.0ns) to 90% of final vvdd
    v_hdr_ss = float(vvvdd[-1])
    h_cross = np.where((t_ns >= 1.0) & (vvvdd >= 0.9 * v_hdr_ss))[0]
    t_hdr_ns = float(t_ns[h_cross[0]] - 1.0) if len(h_cross) else float("nan")
    m_hdr = (t_ns >= 1.0) & (t_ns <= 1.0 + max(t_hdr_ns if math.isfinite(t_hdr_ns) else 1.0, 1.0))
    e_hdr_pj = float(np.trapezoid(1.8 * ihdr[m_hdr], t_ns[m_hdr] * 1e-9)) * 1e12
    res = {
        "cmp_v_start_V": float(v0_w), "cmp_v_end_V": float(v1_w),
        "cmp_delay_ns": t_cmp_ns, "cmp_energy_pJ": e_cmp_pj,
        "hdr_vdd_ss_V": v_hdr_ss, "hdr_ir_drop_mV": (1.8 - v_hdr_ss) * 1e3,
        "hdr_turnon_ns": t_hdr_ns, "hdr_turnon_energy_pJ": e_hdr_pj,
    }
    print("\n=== LEVEL 2B: REAL SKY130A BSIM4 WTA COMPARATOR + PMOS HEADER SWITCH ===", flush=True)
    print(f"  WTA Margin Comparator: V_out {v0_w:.2f}V -> {v1_w:.2f}V | delay = {t_cmp_ns:.2f} ns | energy = {e_cmp_pj:.2f} pJ ({e_cmp_pj/1e3:.4f} nJ vs 0.50 nJ budget!)", flush=True)
    print(f"  PMOS Header (20mW ld): V_vvdd_ss = {v_hdr_ss:.3f}V (IR drop = {(1.8-v_hdr_ss)*1e3:.1f} mV) | turn-on = {t_hdr_ns:.2f} ns | turn-on E = {e_hdr_pj:.1f} pJ", flush=True)
    return res


def main() -> None:
    lib_spice = "/foss/pdks/sky130A/libs.tech/ngspice/sky130.lib.spice"
    ds = load_mnist(28)
    idxs = []
    for c in range(10):
        idxs.extend(np.where(ds.y_test == c)[0][:2].tolist())
    x_imgs = ds.x_test[idxs]
    y_true = ds.y_test[idxs]

    ckpt_path = "/home/matt/transistor/results/from_rtx3080/sky130_dense784_child_sp05_ule.npz"
    ck = np.load(ckpt_path, allow_pickle=True)
    vdd = float(ck["vdd_nom"])
    tech = get_pdk("sky130", vdd_nom=vdd)
    net = CudaConvNet.create("dense784", (1, 28, 28), ARCH_ZOO["dense784"], np.random.default_rng(0), tech=tech)
    net.active[:] = ck["active"]; net.log_w[:] = ck["log_w"]; net.log_l[:] = ck["log_l"]
    net.refresh_wire_parasitics()

    ekv_res = eval_dense784_ekv_fast(net, x_imgs, use_wires=True)
    ekv_vs = np.array([r["v_out"] for r in ekv_res])
    ekv_preds = np.array([r["pred"] for r in ekv_res])
    ekv_p = np.array([r["p_mW"] for r in ekv_res])
    ekv_t = np.array([r["delay_ns"] for r in ekv_res])
    ekv_e = np.array([r["e_stat_pJ"] for r in ekv_res])

    summary = {"ckpt": ckpt_path, "vdd": vdd, "n_imgs": len(idxs), "flavors": {}, "pvt_lvt": {}}

    for flavor in ["lvt", "rvt"]:
        subckt_txt, n_mos = export_dense784_subckt(net, use_wires=True, flavor=flavor)
        sc_name = f"dense784_sp05_sky130_{flavor}.subckt"
        (OUT_DIR / sc_name).write_text(subckt_txt)
        sp = run_batch_tran(lib_spice, sc_name, x_imgs, vdd, corner="tt", temp=27.0, tag=f"sky130_{flavor}_tt")
        sp_preds = np.argmax(sp["v_ss"], axis=1)
        corr = float(np.corrcoef(ekv_vs.ravel(), sp["v_ss"].ravel())[0, 1])
        rmse_mv = 1e3 * float(np.sqrt(np.mean((ekv_vs - sp["v_ss"]) ** 2)))
        agree = 100.0 * float(np.mean(ekv_preds == sp_preds))
        acc_ekv = 100.0 * float(np.mean(ekv_preds == y_true))
        acc_sp = 100.0 * float(np.mean(sp_preds == y_true))
        print(f"\n=== LEVEL 2A SKY130A {flavor.upper()} BSIM4 ({len(idxs)} MNIST imgs, {n_mos:,} MOSFETs, {sp['wall_s']:.1f}s) ===", flush=True)
        print(f"  Pred Agreement (EKV vs BSIM4): {agree:.1f}% | Acc(EKV)={acc_ekv:.1f}% Acc(BSIM4)={acc_sp:.1f}%", flush=True)
        print(f"  Output Voltage r={corr:.4f} | RMSE={rmse_mv:.1f} mV ({100*rmse_mv/(1e3*vdd):.1f}% of Vdd)", flush=True)
        print(f"  Mean Power:    EKV={ekv_p.mean():.2f} mW vs BSIM4={sp['p_mw'].mean():.2f} mW (ratio={sp['p_mw'].mean()/ekv_p.mean():.2f}x)", flush=True)
        print(f"  Mean t95:      EKV={ekv_t.mean():.2f} ns vs BSIM4={sp['t95_ns'].mean():.2f} ns (ratio={sp['t95_ns'].mean()/ekv_t.mean():.2f}x)", flush=True)
        print(f"  Mean Energy:   EKV={ekv_e.mean():.1f} pJ vs BSIM4={sp['e_pj'].mean():.1f} pJ (ratio={sp['e_pj'].mean()/ekv_e.mean():.2f}x)", flush=True)
        summary["flavors"][flavor] = {
            "n_mos": n_mos, "pred_agreement_pct": agree, "acc_ekv_pct": acc_ekv, "acc_bsim4_pct": acc_sp,
            "voltage_corr_r": corr, "voltage_rmse_mV": rmse_mv,
            "mean_power_mW": {"ekv": float(ekv_p.mean()), "bsim4": float(sp["p_mw"].mean())},
            "mean_delay_ns": {"ekv": float(ekv_t.mean()), "bsim4": float(sp["t95_ns"].mean())},
            "mean_energy_pJ": {"ekv": float(ekv_e.mean()), "bsim4": float(sp["e_pj"].mean())},
        }

    # 5-corner SkyWater Foundry PVT on LVT (10 stratified images: 1 per class 0..9!)
    x10, y10 = x_imgs[::2], y_true[::2]
    print("\n=== LEVEL 2A-PVT: REAL 5-CORNER SKYWATER SKY130A LVT BSIM4 TRANSIENT (10 MNIST imgs) ===", flush=True)
    for corner, temp in [("tt", 27.0), ("ff", -40.0), ("ss", 125.0), ("fs", 27.0), ("sf", 27.0)]:
        sp = run_batch_tran(lib_spice, "dense784_sp05_sky130_lvt.subckt", x10, vdd, corner=corner, temp=temp, tag=f"sky130_lvt_{corner}")
        sp_preds = np.argmax(sp["v_ss"], axis=1)
        acc = 100.0 * float(np.mean(sp_preds == y10))
        agree = 100.0 * float(np.mean(sp_preds == ekv_preds[::2]))
        print(f"  Corner {corner.upper():2s} @ {temp:5.0f}C : Acc={acc:5.1f}% Agree={agree:5.1f}% | P={sp['p_mw'].mean():5.2f}mW | t95={sp['t95_ns'].mean():4.2f}ns | E={sp['e_pj'].mean():6.1f}pJ ({sp['wall_s']:.1f}s)", flush=True)
        summary["pvt_lvt"][f"{corner}_{int(temp)}C"] = {
            "acc_pct": acc, "agree_pct": agree, "power_mW": float(sp["p_mw"].mean()),
            "t95_ns": float(sp["t95_ns"].mean()), "energy_pJ": float(sp["e_pj"].mean()),
        }

    summary["wta_header"] = run_wta_and_header_spice(lib_spice)
    (OUT_DIR / "level2_summary.json").write_text(json.dumps(summary, indent=2))
    print("\n[SAVED] spice_verify/level2_summary.json", flush=True)


if __name__ == "__main__":
    main()
