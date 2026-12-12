#!/usr/bin/env python3
"""100% Apples-to-Apples check: Take the EXACT worst-case moving inverter in EACH of the 5 layers
of asap7_v070_ew30, ptm65_ew04, sky130_ew10 (with its EXACT per-pixel C_inv(flat_i)!) and run
THAT EXACT INVERTER on THOSE EXACT 10 real MNIST transitions in real ngspice vs our simulator!
"""
from __future__ import annotations

import subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

sys.path.insert(0, "/home/matt/transistor")
from sim.cuda_conv_sim import CudaConvNet
from sim.ekv import get_pdk
from run_sota_mnist import ARCH_ZOO
import sim.cuda_conv_sim as ccs

WDIR = Path("/home/matt/transistor/spice_verify/inv_exact_work")
WDIR.mkdir(parents=True, exist_ok=True)
(WDIR / ".spiceinit").write_text(Path("/home/matt/transistor/spice_verify/lut_work_v2/.spiceinit").read_text())

def lut_ids(tbl, li, vgs, vds, vg_min, vg_max, vd_min, vd_max, w, is_p):
    ng, nd = tbl.shape[1], tbl.shape[2]
    rev = vds < 0.0
    vgs_e = np.where(rev, vgs - vds, vgs)
    vds_e = np.where(rev, -vds, vds)
    fg = np.clip((vgs_e - vg_min) / (vg_max - vg_min) * (ng - 1), 0.0, ng - 1.0001)
    fd = np.clip((vds_e - vd_min) / (vd_max - vd_min) * (nd - 1), 0.0, nd - 1.0001)
    g0 = fg.astype(np.int32); tg = fg - g0
    d0 = fd.astype(np.int32); td = fd - d0
    v00 = tbl[li, g0, d0]; v01 = tbl[li, g0, d0 + 1]
    v10 = tbl[li, g0 + 1, d0]; v11 = tbl[li, g0 + 1, d0 + 1]
    val = ((v00 + td * (v01 - v00)) + tg * ((v10 + td * (v11 - v10)) - (v00 + td * (v01 - v00)))) * w
    sgn = -1.0 if is_p else 1.0
    return np.where(rev, -sgn * val, sgn * val)

def dev_line(pdk, name, dr, ga, sr, bk, is_p, nf, wu, lu):
    if pdk == "asap7":
        return f"X{name} {dr} {ga} {sr} {bk} {'pmos_rvt' if is_p else 'nmos_rvt'} l={int(round(lu*1e3))}n nfin={nf}"
    elif pdk == "ptm65":
        ad, pd = 0.20 * wu, 2.0 * wu + 0.40
        return f"M{name} {dr} {ga} {sr} {bk} {'pmos' if is_p else 'nmos'} w={wu:.4f}u l={lu:.4f}u ad={ad:.4f}p as={ad:.4f}p pd={pd:.4f}u ps={pd:.4f}u m={nf}"
    wt = nf * wu; ad, pd = 0.29 * wt, 2.0 * wt + 0.58 * nf
    return f"X{name} {dr} {ga} {sr} {bk} {'sky130_fd_pr__pfet_01v8_lvt' if is_p else 'sky130_fd_pr__nfet_01v8_lvt'} w={wt:.4f} l={lu:.4f} nf={nf} ad={ad:.4f} as={ad:.4f} pd={pd:.4f} ps={pd:.4f}"

def exact_per_pixel_inv_cap(net: CudaConvNet, li: int, wu: float, lp_g: np.ndarray, cgg_p: np.ndarray) -> np.ndarray:
    """Compute EXACT per-pixel capacitive load C_inv_load[flat_i] (sum of active PMOS gates attached to flat_i)."""
    d = net.descs[li]
    n_in = d.c_in * d.h_in * d.w_in
    hw_in = d.h_in * d.w_in
    cap = np.zeros(n_in, dtype=np.float64)
    w_all = np.exp(net.log_w.astype(np.float64))
    l_all = np.exp(net.log_l.astype(np.float64))
    act = net.active
    stride_p = 2 * d.fan_in + 2
    g_in = d.c_in // d.groups
    g_out = d.c_out // d.groups

    # Vectorized accumulation over output channels & kernel taps
    for co in range(d.c_out):
        g = co // g_out
        ci_start = g * g_in
        off = d.xbar_param_off + co * stride_p
        p_idx = off + 2 * np.arange(d.fan_in)
        active_f = np.where(act[p_idx] > 0)[0]
        if len(active_f) == 0:
            continue
        p_w = np.maximum(1, np.round(w_all[p_idx[active_f]] / wu)) * wu
        p_li = np.argmin(np.abs(l_all[p_idx[active_f]][:, None] - lp_g[None, :]), axis=1)
        p_cg = cgg_p[p_li] * p_w  # (n_act,)
        for f, cg in zip(active_f, p_cg):
            ci_rel = f // (d.kh * d.kw)
            rem = f % (d.kh * d.kw)
            ky, kx = rem // d.kw, rem % d.kw
            ci = ci_start + ci_rel
            # All (oy, ox) that hit valid (iy, ix)
            iy = np.arange(d.h_out) * d.stride - d.pad + ky
            ix = np.arange(d.w_out) * d.stride - d.pad + kx
            iy = iy[(iy >= 0) & (iy < d.h_in)]
            ix = ix[(ix >= 0) & (ix < d.w_in)]
            if len(iy) and len(ix):
                idx_2d = ci * hw_in + iy[:, None] * d.w_in + ix[None, :]
                cap[idx_2d.ravel()] += cg
    return cap

def run_ng_job(args):
    tag, pdk, vdd, li, s, nf_p, lu_p, nf_n, lu_n, wu, v_in0, v_in1, c_ext, rw = args
    t_slot = 8e-9 if pdk == "asap7" else (45e-9 if pdk == "ptm65" else 90e-9)
    t_dt = 0.01e-9 if pdk == "asap7" else (0.04e-9 if pdk == "ptm65" else 0.08e-9)
    if pdk == "asap7":
        lib, osdi = ".lib /foss/pdks/asap7/libs.tech/ngspice/models/asap7.lib tt", "pre_osdi /foss/pdks/asap7/libs.tech/ngspice/osdi/bsimcmg.osdi"
    elif pdk == "ptm65":
        lib, osdi = ".include ../lut_work_v2/ptm65_tt.pm", ""
    else:
        lib, osdi = ".lib /foss/pdks/sky130A/libs.tech/ngspice/sky130.lib.spice tt", ""
    t0 = 1e-9
    cir = f"""* Exact worst INV {tag} L{li} s{s}
{lib}
.temp 27
Vvdd vdd 0 {vdd:.6f}
Vin vx 0 PWL(0 {v_in0:.6f} {t0:.4e} {v_in0:.6f} {t0+0.05e-9:.4e} {v_in1:.6f})
{dev_line(pdk, 'ip', 'vxi', 'vx', 'vdd', 'vdd', True, nf_p, wu, lu_p)}
{dev_line(pdk, 'in', 'vxi', 'vx', '0', '0', False, nf_n, wu, lu_n)}
Rw vxi vxo {max(1e-3, rw):.6f}
Cl vxo 0 {max(1e-18, c_ext):.6e}
.control
set filetype=ascii
{osdi}
tran {t_dt:.4e} {t0 + t_slot:.4e}
wrdata ex_{tag}_L{li}_s{s}.txt v(vxo)
quit
.endc
.end
"""
    cfn = f"tb_ex_{tag}_L{li}_s{s}.cir"
    (WDIR / cfn).write_text(cir)
    r = subprocess.run(
        ["docker", "run", "--rm", "--user", "1000:1000", "-v", "/home/matt/transistor:/work",
         "-w", "/work/spice_verify/inv_exact_work", "hpretl/iic-osic-tools:latest", "--skip", "bash", "-lc", f"ngspice -b {cfn}"],
        capture_output=True, text=True, timeout=120,
    )
    assert r.returncode == 0, r.stderr[-300:]
    arr = np.loadtxt(WDIR / f"ex_{tag}_L{li}_s{s}.txt")
    t, v = arr[:, 0], arr[:, 1]
    m = t >= t0
    ts, vs = t[m] - t0, v[m]
    v0, vf = float(vs[0]), float(vs[-1])
    dv = abs(vf - v0)
    if dv < 0.02 * vdd:
        return 0.0
    ab = np.where(np.abs(vs - vf) > 0.05 * dv)[0]
    return 0.0 if len(ab) == 0 else float(ts[min(int(ab[-1]) + 1, len(ts) - 1)] * 1e9)

def main() -> None:
    acts = np.load("/home/matt/transistor/spice_verify/lenet5_d2d_acts.npz")
    x11 = acts["x11"].astype(np.float64)
    CASES = [
        ("asap7_v070_ew30", "asap7", 0.70, "sim/bsim_luts/bsim_lut_v2_bank_asap7_rvt.npz", "results/runpod_wave17/w17_asap7_s1_v070_ew30_dw30.npz"),
        ("ptm65_ew04",      "ptm65", 1.15, "sim/bsim_luts/bsim_lut_v2_bank_ptm65.npz",     "results/runpod_wave17/w17_ptm65_s1_ew04_dw04.npz"),
        ("sky130_ew10",     "sky130", 1.65, "sim/bsim_luts/bsim_lut_v2_bank_sky130_lvt.npz","results/runpod_wave17/w17_sky130_s1_ew10_dw10.npz"),
    ]
    LNAMES = ["Conv1", "Pool1", "Conv2", "Pool2", "Readout"]

    for tag, pdk, vdd, bank_p, ckpt_p in CASES:
        tech = get_pdk(pdk, vdd_nom=vdd)
        ck = np.load("/home/matt/transistor/" + ckpt_p)
        b = np.load("/home/matt/transistor/" + bank_p, allow_pickle=True)
        tt_slot = [str(x) for x in b["tags"].tolist()].index("tt_27C")
        id_n = b["id_n"][tt_slot].astype(np.float64); id_p = b["id_p"][tt_slot].astype(np.float64)
        ln_g = b["l_n_um"].astype(np.float64); lp_g = b["l_p_um"].astype(np.float64)
        cdd_n = b["c_dd_n_f_per_um"].astype(np.float64); cdd_p = b["c_dd_p_f_per_um"].astype(np.float64)
        cgg_p = b["c_gg_p_f_per_um"].astype(np.float64)
        wu = float(b["w_unit_um"])
        vg_min, vg_max = float(b["vg_min"]), float(b["vg_max"])
        vd_min, vd_max = float(b["vd_min"]), float(b["vd_max"])
        ccs._lut_bank_meta = {"l_n_um": ln_g, "l_p_um": lp_g, "c_gg_n": b["c_gg_n_f_per_um"].astype(np.float64), "c_gg_p": cgg_p, "w_unit_um": wu, "snap_l": True}
        net = CudaConvNet.create(tag, (1, 28, 28), ARCH_ZOO["lenet16_64"], np.random.default_rng(1), tech=tech)
        net.active[:] = ck["active"]; net.log_w[:] = ck["log_w"]; net.log_l[:] = ck["log_l"]
        net.refresh_wire_parasitics()
        w_all = np.exp(net.log_w.astype(np.float64)); l_all = np.exp(net.log_l.astype(np.float64))
        x_layers = [x11] + [acts[f"{tag}_L{l}"].astype(np.float64) for l in range(1, 5)]

        print(f"\n================ [{tag}] APPLES-TO-APPLES EXACT WINNING INV (PER-PIXEL C_inv!) ================", flush=True)
        tot_rc, tot_ode, tot_sp = 0.0, 0.0, 0.0
        for li, d in enumerate(net.descs):
            xin = x_layers[li]
            n_in = xin.shape[1]; hw_in = d.h_in * d.w_in
            c_idx = np.arange(n_in) // hw_in
            inv_p = d.inv_param_off + 2 * (c_idx if d.inv_per_channel else np.arange(n_in))
            inv_n = inv_p + 1
            nfp = np.maximum(1, np.round(w_all[inv_p] / wu)).astype(int)
            nfn = np.maximum(1, np.round(w_all[inv_n] / wu)).astype(int)
            wp = nfp * wu; wn = nfn * wu
            lpi = np.argmin(np.abs(l_all[inv_p][:, None] - lp_g[None, :]), axis=1)
            lni = np.argmin(np.abs(l_all[inv_n][:, None] - ln_g[None, :]), axis=1)

            c_px_load = exact_per_pixel_inv_cap(net, li, wu, lp_g, cgg_p)
            c_wire = tech.c_wire_f_per_um * d.inv_wire_um
            c_ext = c_px_load + c_wire
            c_tot = cdd_p[lpi] * wp + cdd_n[lni] * wn + c_ext
            rw = tech.r_wire_ohm_per_um * d.inv_wire_um
            used = c_px_load > 0.0

            vxb = np.zeros((11, n_in)); gout = np.zeros((11, n_in))
            for s in range(11):
                vg = xin[s] * vdd
                lo, hi = np.zeros(n_in), np.full(n_in, vdd)
                for _ in range(22):
                    mid = 0.5 * (lo + hi)
                    F = (lut_ids(id_p, lpi, vdd - vg, vdd - mid, vg_min, vg_max, vd_min, vd_max, wp, True) +
                         lut_ids(id_n, lni, vg, mid, vg_min, vg_max, vd_min, vd_max, wn, False))
                    lo = np.where(F < 0, mid, lo); hi = np.where(F >= 0, mid, hi)
                vo = 0.5 * (lo + hi); vxb[s] = vo
                vp, vm = np.minimum(vdd, vo + 1e-3), np.maximum(0.0, vo - 1e-3)
                Fp = lut_ids(id_p, lpi, vdd-vg, vdd-vp, vg_min, vg_max, vd_min, vd_max, wp, True) + lut_ids(id_n, lni, vg, vp, vg_min, vg_max, vd_min, vd_max, wn, False)
                Fm = lut_ids(id_p, lpi, vdd-vg, vdd-vm, vg_min, vg_max, vd_min, vd_max, wp, True) + lut_ids(id_n, lni, vg, vm, vg_min, vg_max, vd_min, vd_max, wn, False)
                gout[s] = np.maximum((Fp - Fm) / np.maximum(vp - vm, 1e-6), 1e-12)

            tau_rc = np.where(used[None, :], 2.995732 * (1.0 / gout + rw) * c_tot[None, :] * 1e9, 0.0)
            moving = (np.abs(np.diff(vxb, axis=0)) > 0.02 * vdd) & used[None, :]

            jobs, rc_w, ode_w = [], [], []
            for s in range(1, 11):
                t_cand = np.where(moving[s - 1], tau_rc[s], 0.0)
                ii = int(np.argmax(t_cand))
                rc_w.append(float(t_cand[ii]))
                # Exact 1D ODE on ii
                v0, vf, vg = vxb[s - 1, ii], vxb[s, ii], xin[s, ii] * vdd
                vt = vf + 0.05 * (v0 - vf)
                vs = np.linspace(v0, vt, 80)
                F = lut_ids(id_p, np.full(80, lpi[ii]), np.full(80, vdd-vg), vdd-vs, vg_min, vg_max, vd_min, vd_max, np.full(80, wp[ii]), True) + \
                    lut_ids(id_n, np.full(80, lni[ii]), np.full(80, vg), vs, vg_min, vg_max, vd_min, vd_max, np.full(80, wn[ii]), False)
                ode_w.append(float((abs(np.trapezoid(c_tot[ii] / np.maximum(np.abs(F), 1e-15), vs)) + 2.995732 * rw * c_tot[ii]) * 1e9))
                jobs.append((tag, pdk, vdd, li, s, int(nfp[ii]), float(lp_g[lpi[ii]]), int(nfn[ii]), float(ln_g[lni[ii]]), wu,
                             float(xin[s-1, ii]*vdd), float(xin[s, ii]*vdd), float(c_ext[ii]), float(rw)))

            with ThreadPoolExecutor(max_workers=10) as ex:
                sp_w = list(ex.map(run_ng_job, jobs))
            tot_rc += np.mean(rc_w); tot_ode += np.mean(ode_w); tot_sp += np.mean(sp_w)
            print(
                f"  {LNAMES[li]:8s} | EXACT-PX SPICE={np.mean(sp_w):5.2f}ns (max={np.max(sp_w):5.2f}) | "
                f"RC={np.mean(rc_w):5.2f}ns ({np.mean(rc_w)/max(np.mean(sp_w),1e-6):.2f}x) | "
                f"1D-ODE={np.mean(ode_w):5.2f}ns ({np.mean(ode_w)/max(np.mean(sp_w),1e-6):.2f}x)",
                flush=True,
            )
        print(f"  --> TOTAL INV (EXACT WINNING PX): SPICE={tot_sp:.2f}ns | RC={tot_rc:.2f}ns ({tot_rc/tot_sp:.2f}x) | 1D-ODE={tot_ode:.2f}ns ({tot_ode/tot_sp:.2f}x)", flush=True)


if __name__ == "__main__":
    main()
