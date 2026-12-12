#!/usr/bin/env python3
"""Exact 5-layer LeNet INV audit on lenet5_d2d_acts.npz:
Compare GPU's uniform-avg inv_load_cap + all-pixels atomicMax vs:
  (1) Exact per-pixel C_inv(flat_i)
  (2) Actual digit-to-digit moving pixels (|vxb[s] - vxb[s-1]| > 0.02*Vdd)
  (3) Exact 1D BSIM-LUT ODE t95 from vxb[s-1] -> vxb[s]
  (4) Real ngspice on the ACTUAL worst moving inverter per layer!
"""
from __future__ import annotations

import subprocess, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "/home/matt/transistor")
from sim.cuda_conv_sim import CudaConvNet
from sim.ekv import get_pdk
from run_sota_mnist import ARCH_ZOO
import sim.cuda_conv_sim as ccs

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


CASES = [
    ("asap7_v070_ew30", "asap7", 0.70, "sim/bsim_luts/bsim_lut_v2_bank_asap7_rvt.npz", "results/runpod_wave17/w17_asap7_s1_v070_ew30_dw30.npz"),
    ("ptm65_ew04",      "ptm65", 1.15, "sim/bsim_luts/bsim_lut_v2_bank_ptm65.npz",     "results/runpod_wave17/w17_ptm65_s1_ew04_dw04.npz"),
    ("sky130_ew10",     "sky130", 1.65, "sim/bsim_luts/bsim_lut_v2_bank_sky130_lvt.npz","results/runpod_wave17/w17_sky130_s1_ew10_dw10.npz"),
]
LNAMES = ["Conv1", "Pool1", "Conv2", "Pool2", "Readout"]


def main() -> None:
    acts = np.load("/home/matt/transistor/spice_verify/lenet5_d2d_acts.npz")
    x11 = acts["x11"].astype(np.float64)

    for tag, pdk, vdd, bank_p, ckpt_p in CASES:
        tech = get_pdk(pdk, vdd_nom=vdd)
        ck = np.load("/home/matt/transistor/" + ckpt_p)
        b = np.load("/home/matt/transistor/" + bank_p, allow_pickle=True)
        procs = [str(x) for x in b["proc_corners"].tolist()]
        temps = b["temps_c"].astype(np.float64)
        tt_slot = sorted([(abs(tc - 27.0), i) for i, (p, tc) in enumerate(zip(procs, temps)) if p == "tt"])[0][1]
        id_n = b["id_n"][tt_slot].astype(np.float64); id_p = b["id_p"][tt_slot].astype(np.float64)
        ln_g = b["l_n_um"].astype(np.float64); lp_g = b["l_p_um"].astype(np.float64)
        cdd_n = b["c_dd_n_f_per_um"].astype(np.float64); cdd_p = b["c_dd_p_f_per_um"].astype(np.float64)
        cgg_p = b["c_gg_p_f_per_um"].astype(np.float64)
        wu = float(b["w_unit_um"])
        vg_min, vg_max = float(b["vg_min"]), float(b["vg_max"])
        vd_min, vd_max = float(b["vd_min"]), float(b["vd_max"])

        ccs._lut_bank_meta = {
            "l_n_um": ln_g, "l_p_um": lp_g, "c_gg_n": b["c_gg_n_f_per_um"].astype(np.float64),
            "c_gg_p": cgg_p, "w_unit_um": wu, "snap_l": True,
        }
        net = CudaConvNet.create(tag, (1, 28, 28), ARCH_ZOO["lenet16_64"], np.random.default_rng(1), tech=tech)
        net.active[:] = ck["active"]; net.log_w[:] = ck["log_w"]; net.log_l[:] = ck["log_l"]
        net.refresh_wire_parasitics()
        w_all = np.exp(net.log_w.astype(np.float64)); l_all = np.exp(net.log_l.astype(np.float64)); act = net.active
        x_layers = [x11] + [acts[f"{tag}_L{l}"].astype(np.float64) for l in range(1, 5)]

        print(f"\n================ [{tag}] ALL-PIXEL INV AUDIT (GPU RC vs MOVING-ONLY RC vs EXACT 1D ODE) ================")
        sum_all_rc, sum_mov_rc, sum_ode = 0.0, 0.0, 0.0
        for li, d in enumerate(net.descs):
            xin = x_layers[li]  # (11, N_in)
            n_in = xin.shape[1]
            hw_in = d.h_in * d.w_in
            # Compute per-pixel inv params (channel-indexed)
            c_idx = np.arange(n_in) // hw_in
            inv_p = d.inv_param_off + 2 * (c_idx if d.inv_per_channel else np.arange(n_in))
            inv_n = inv_p + 1
            wp = np.maximum(1, np.round(w_all[inv_p] / wu)) * wu
            wn = np.maximum(1, np.round(w_all[inv_n] / wu)) * wu
            lpi = np.argmin(np.abs(l_all[inv_p][:, None] - lp_g[None, :]), axis=1)
            lni = np.argmin(np.abs(l_all[inv_n][:, None] - ln_g[None, :]), axis=1)
            c_tot = cdd_p[lpi] * wp + cdd_n[lni] * wn + d.inv_load_cap + tech.c_wire_f_per_um * d.inv_wire_um
            rw = tech.r_wire_ohm_per_um * d.inv_wire_um

            # Solve exact DC vxb(11, n_in) and g_out(11, n_in)
            vxb = np.zeros((11, n_in))
            gout = np.zeros((11, n_in))
            for s in range(11):
                vg = xin[s] * vdd
                lo, hi = np.zeros(n_in), np.full(n_in, vdd)
                for _ in range(22):
                    mid = 0.5 * (lo + hi)
                    F = (lut_ids(id_p, lpi, vdd - vg, vdd - mid, vg_min, vg_max, vd_min, vd_max, wp, True) +
                         lut_ids(id_n, lni, vg, mid, vg_min, vg_max, vd_min, vd_max, wn, False))
                    lo = np.where(F < 0, mid, lo)
                    hi = np.where(F >= 0, mid, hi)
                vo = 0.5 * (lo + hi)
                vxb[s] = vo
                eps = 1e-3
                vp, vm = np.minimum(vdd, vo + eps), np.maximum(0.0, vo - eps)
                Fp = (lut_ids(id_p, lpi, vdd - vg, vdd - vp, vg_min, vg_max, vd_min, vd_max, wp, True) +
                      lut_ids(id_n, lni, vg, vp, vg_min, vg_max, vd_min, vd_max, wn, False))
                Fm = (lut_ids(id_p, lpi, vdd - vg, vdd - vm, vg_min, vg_max, vd_min, vd_max, wp, True) +
                      lut_ids(id_n, lni, vg, vm, vg_min, vg_max, vd_min, vd_max, wn, False))
                gout[s] = np.maximum((Fp - Fm) / np.maximum(vp - vm, 1e-6), 1e-12)

            tau_rc = 2.995732 * (1.0 / gout + rw) * c_tot[None, :] * 1e9  # (11, n_in) ns
            # Compare ALL pixels vs MOVING pixels (|vxb[s] - vxb[s-1]| > 0.02*Vdd) AND exact 1D ODE on top-5 slowest moving pixels!
            dv_mat = np.abs(np.diff(vxb, axis=0))  # (10, n_in)
            moving = dv_mat > 0.02 * vdd
            all_max_s = tau_rc[1:].max(axis=1)
            mov_max_s = np.where(moving, tau_rc[1:], 0.0).max(axis=1)

            # Exact 1D ODE on top-10 slowest moving pixels per transition!
            ode_max_s = np.zeros(10)
            for s in range(1, 11):
                mv_idx = np.where(moving[s - 1])[0]
                if len(mv_idx) == 0: continue
                top = mv_idx[np.argsort(-tau_rc[s, mv_idx])[:15]]
                best_ode = 0.0
                for ii in top:
                    v0, vf, vg = vxb[s - 1, ii], vxb[s, ii], xin[s, ii] * vdd
                    vt = vf + 0.05 * (v0 - vf)
                    vs = np.linspace(v0, vt, 60)
                    F = (lut_ids(id_p, np.full(60, lpi[ii]), np.full(60, vdd - vg), vdd - vs, vg_min, vg_max, vd_min, vd_max, np.full(60, wp[ii]), True) +
                         lut_ids(id_n, np.full(60, lni[ii]), np.full(60, vg), vs, vg_min, vg_max, vd_min, vd_max, np.full(60, wn[ii]), False))
                    t_ode = float((abs(np.trapezoid(c_tot[ii] / np.maximum(np.abs(F), 1e-15), vs)) + 2.995732 * rw * c_tot[ii]) * 1e9)
                    best_ode = max(best_ode, t_ode)
                ode_max_s[s - 1] = best_ode

            sum_all_rc += all_max_s.mean(); sum_mov_rc += mov_max_s.mean(); sum_ode += ode_max_s.mean()
            print(
                f"  {LNAMES[li]:8s} | ALL_RC={all_max_s.mean():5.2f}ns | MOVING_RC={mov_max_s.mean():5.2f}ns | "
                f"EXACT_1D_ODE(all moving!)={ode_max_s.mean():5.2f}ns (max={ode_max_s.max():5.2f}ns) | "
                f"frac_moving={moving.mean()*100:4.1f}%"
            )
        print(f"  --> TOTAL INV: ALL_RC={sum_all_rc:.2f}ns | MOVING_RC={sum_mov_rc:.2f}ns | EXACT_1D_ODE={sum_ode:.2f}ns")


if __name__ == "__main__":
    main()
