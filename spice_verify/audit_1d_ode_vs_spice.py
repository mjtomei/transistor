#!/usr/bin/env python3
"""Exact neuron-by-neuron audit: Real ngspice digit-to-digit t95(c, s) vs:
  (A) Exact 1D BSIM-LUT ODE integration: dV/dt = -F_LUT(V) / C_tot from exact V_prev -> V_final!
  (B) Small-signal ln(20) * C_tot / g_out(V_final)
  (C) Closed-form hyperbolic chord formula
Across ALL 3 PDKs (ASAP7 0.70V, PTM65 1.15V, SKY130A 1.80V) on dense784_sp05 (50 neuron-transitions per PDK)!
"""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "/home/matt/transistor")
from sim.cuda_conv_sim import CudaConvNet
from sim.ekv import get_pdk
from run_sota_mnist import ARCH_ZOO
from tasks.mnist import load_mnist

SPECS = [
    ("asap7",  0.70, "sim/bsim_luts/bsim_lut_v2_bank_asap7_rvt.npz", "results/wave16_small/w16_asap7_dense784_sp05.npz", 5e-9),
    ("ptm65",  1.15, "sim/bsim_luts/bsim_lut_v2_bank_ptm65.npz",     "results/wave16_small/w16_ptm65_dense784_sp05.npz", 15e-9),
    ("sky130", 1.80, "sim/bsim_luts/bsim_lut_v2_bank_sky130_lvt.npz","results/wave16_small/w16_sky130_dense784_sp05.npz", 40e-9),
]


def lut_ids_vec(tbl: np.ndarray, l_idx: np.ndarray, vgs: np.ndarray, vds: np.ndarray,
                vg_min: float, vg_max: float, vd_min: float, vd_max: float, w_um: np.ndarray, is_p: bool) -> np.ndarray:
    """Exact bilinear interpolation on bank slot 0 (TT 27C), handling reverse Vds."""
    ng, nd = tbl.shape[1], tbl.shape[2]
    rev = vds < 0.0
    vgs_e = np.where(rev, vgs - vds, vgs)
    vds_e = np.where(rev, -vds, vds)
    fg = np.clip((vgs_e - vg_min) / (vg_max - vg_min) * (ng - 1), 0.0, ng - 1.0001)
    fd = np.clip((vds_e - vd_min) / (vd_max - vd_min) * (nd - 1), 0.0, nd - 1.0001)
    g0 = fg.astype(np.int32); tg = fg - g0
    d0 = fd.astype(np.int32); td = fd - d0
    v00 = tbl[l_idx, g0, d0]
    v01 = tbl[l_idx, g0, d0 + 1]
    v10 = tbl[l_idx, g0 + 1, d0]
    v11 = tbl[l_idx, g0 + 1, d0 + 1]
    row0 = v00 + td * (v01 - v00)
    row1 = v10 + td * (v11 - v10)
    val = (row0 + tg * (row1 - row0)) * w_um
    sgn = -1.0 if is_p else 1.0
    return np.where(rev, -sgn * val, sgn * val)


def main() -> None:
    ds = load_mnist(28)
    x6 = ds.x_test[:6].astype(np.float64)

    for pdk, vdd, bank_p, ckpt_p, t_slot in SPECS:
        tech = get_pdk(pdk, vdd_nom=vdd)
        ck = np.load("/home/matt/transistor/" + ckpt_p)
        b = np.load("/home/matt/transistor/" + bank_p, allow_pickle=True)
        # Find TT 27C slot in bank
        procs = [str(x) for x in b["proc_corners"].tolist()]
        temps = b["temps_c"].astype(np.float64)
        tt_cands = [(abs(tc - 27.0), i) for i, (p, tc) in enumerate(zip(procs, temps)) if p == "tt"]
        tt_slot = sorted(tt_cands)[0][1]
        id_n = b["id_n"][tt_slot].astype(np.float64)
        id_p = b["id_p"][tt_slot].astype(np.float64)
        ln_g = b["l_n_um"].astype(np.float64)
        lp_g = b["l_p_um"].astype(np.float64)
        cdd_n = b["c_dd_n_f_per_um"].astype(np.float64)
        cdd_p = b["c_dd_p_f_per_um"].astype(np.float64)
        wu = float(b["w_unit_um"])
        vg_min, vg_max = float(b["vg_min"]), float(b["vg_max"])
        vd_min, vd_max = float(b["vd_min"]), float(b["vd_max"])

        net = CudaConvNet.create(f"aud_{pdk}", (1, 28, 28), ARCH_ZOO["dense784"], np.random.default_rng(1), tech=tech)
        net.active[:] = ck["active"]; net.log_w[:] = ck["log_w"]; net.log_l[:] = ck["log_l"]
        net.refresh_wire_parasitics()
        d0 = net.descs[0]
        w_all = np.exp(net.log_w.astype(np.float64))
        l_all = np.exp(net.log_l.astype(np.float64))
        act = net.active
        c_ext = float(d0.out_load_cap + tech.c_wire_f_per_um * d0.out_wire_um)

        # Solve exact inverter outputs vxb[s, ii] for s=0..5
        io = d0.inv_param_off
        wp_inv = max(1, int(round(w_all[io] / wu))) * wu
        lp_inv_i = int(np.argmin(np.abs(lp_g - l_all[io])))
        wn_inv = max(1, int(round(w_all[io + 1] / wu))) * wu
        ln_inv_i = int(np.argmin(np.abs(ln_g - l_all[io + 1])))
        vxb = np.zeros_like(x6)
        for s in range(6):
            vg = x6[s] * vdd
            lo, hi = np.zeros(784), np.full(784, vdd)
            for _ in range(25):
                mid = 0.5 * (lo + hi)
                fp = lut_ids_vec(id_p, np.full(784, lp_inv_i), vdd - vg, vdd - mid, vg_min, vg_max, vd_min, vd_max, np.full(784, wp_inv), True)
                fn = lut_ids_vec(id_n, np.full(784, ln_inv_i), vg, mid, vg_min, vg_max, vd_min, vd_max, np.full(784, wn_inv), False)
                F = fp + fn
                lo = np.where(F < 0, mid, lo)
                hi = np.where(F >= 0, mid, hi)
            vxb[s] = 0.5 * (lo + hi)

        # Load real ngspice transient waveform tr_{pdk}.txt
        arr = np.loadtxt(f"/home/matt/transistor/spice_verify/v2_pd_diag/tr_{pdk}.txt")
        t_arr = arr[:, 0]

        print(f"\n================ [{pdk.upper()} @ {vdd:.2f}V] EXACT 1D BSIM-LUT ODE vs REAL ngspice (dense784_sp05) ================")
        ratios_ode, ratios_rc, ratios_hyp = [], [], []
        sp_max_s, ode_max_s, rc_max_s = [], [], []

        for s in range(1, 6):
            t0, t1 = s * t_slot, (s + 1) * t_slot
            m = (t_arr >= t0) & (t_arr <= t1)
            ts = t_arr[m] - t0
            sp_max, ode_max, rc_max = 0.0, 0.0, 0.0
            for c in range(10):
                vc = arr[m, 5 + 2 * c]
                v0_sp, vf_sp = float(vc[0]), float(vc[-1])
                dv = abs(vf_sp - v0_sp)
                if dv < 0.05 * vdd:
                    continue
                ab = np.where(np.abs(vc - vf_sp) > 0.05 * dv)[0]
                t95_sp = 0.0 if len(ab) == 0 else float(ts[min(int(ab[-1]) + 1, len(ts) - 1)] * 1e9)
                if t95_sp <= 0.02:
                    continue

                # Build exact transistor lists for neuron c
                stride = 2 * d0.fan_in + 2
                off = d0.xbar_param_off + c * stride
                p_idx, p_w, p_li, p_vg = [], [], [], []
                n_idx, n_w, n_li, n_vg = [], [], [], []
                for ii in range(d0.fan_in):
                    ip, inn = off + 2 * ii, off + 2 * ii + 1
                    if act[ip]:
                        p_w.append(max(1, int(round(w_all[ip] / wu))) * wu)
                        p_li.append(int(np.argmin(np.abs(lp_g - l_all[ip]))))
                        p_vg.append(vxb[s, ii])
                    if act[inn]:
                        n_w.append(max(1, int(round(w_all[inn] / wu))) * wu)
                        n_li.append(int(np.argmin(np.abs(ln_g - l_all[inn]))))
                        n_vg.append(x6[s, ii] * vdd)
                bp, bn = off + 2 * d0.fan_in, off + 2 * d0.fan_in + 1
                if act[bp]:
                    p_w.append(max(1, int(round(w_all[bp] / wu))) * wu)
                    p_li.append(int(np.argmin(np.abs(lp_g - l_all[bp]))))
                    p_vg.append(0.0)
                if act[bn]:
                    n_w.append(max(1, int(round(w_all[bn] / wu))) * wu)
                    n_li.append(int(np.argmin(np.abs(ln_g - l_all[bn]))))
                    n_vg.append(vdd)
                p_w = np.array(p_w); p_li = np.array(p_li, dtype=np.int32); p_vg = np.array(p_vg)
                n_w = np.array(n_w); n_li = np.array(n_li, dtype=np.int32); n_vg = np.array(n_vg)
                c_j = float(np.sum(cdd_p[p_li] * p_w) + np.sum(cdd_n[n_li] * n_w))
                c_tot = c_j + c_ext

                def F_of_v(v_val: float) -> float:
                    fp = np.sum(lut_ids_vec(id_p, p_li, vdd - p_vg, np.full_like(p_vg, vdd - v_val), vg_min, vg_max, vd_min, vd_max, p_w, True)) if len(p_w) else 0.0
                    fn = np.sum(lut_ids_vec(id_n, n_li, n_vg, np.full_like(n_vg, v_val), vg_min, vg_max, vd_min, vd_max, n_w, False)) if len(n_w) else 0.0
                    return float(fp + fn)

                # Exact DC V_f from LUT
                lo, hi = 0.0, vdd
                for _ in range(30):
                    mid = 0.5 * (lo + hi)
                    if F_of_v(mid) < 0: lo = mid
                    else: hi = mid
                vf_lut = 0.5 * (lo + hi)
                eps = 1e-3
                g_out = (F_of_v(min(vdd, vf_lut + eps)) - F_of_v(max(0.0, vf_lut - eps))) / (min(vdd, vf_lut + eps) - max(0.0, vf_lut - eps))

                # (A) EXACT 1D ODE integration from v0_sp -> vf_lut + 0.05*(v0_sp - vf_lut) using 200-step Gauss/trapz!
                v_target = vf_lut + 0.05 * (v0_sp - vf_lut)
                vs_grid = np.linspace(v0_sp, v_target, 120)
                f_grid = np.array([abs(F_of_v(float(vv))) for vv in vs_grid])
                f_grid = np.maximum(f_grid, 1e-15)
                t95_ode = float(abs(np.trapezoid(c_tot / f_grid, vs_grid)) * 1e9)

                # (B) Small-signal RC
                t95_rc = float(2.995732 * c_tot / max(g_out, 1e-15) * 1e9)

                # (C) Hyperbolic chord using F(v_mid_actual) = F(0.5*(v0_sp + vf_lut))
                v_mid = 0.5 * (v0_sp + vf_lut)
                f_mid = abs(F_of_v(v_mid))
                g_ch = f_mid / max(abs(v_mid - vf_lut), 1e-6)
                t95_hyp = float(c_tot * (2.995732 / max(g_out, 1e-15) + 0.95 * 2.0 * max(0.0, 1.0 / max(g_ch, 1e-15) - 1.0 / max(g_out, 1e-15))) * 1e9)

                ratios_ode.append(t95_ode / t95_sp)
                ratios_rc.append(t95_rc / t95_sp)
                ratios_hyp.append(t95_hyp / t95_sp)
                sp_max = max(sp_max, t95_sp)
                ode_max = max(ode_max, t95_ode)
                rc_max = max(rc_max, t95_rc)
            sp_max_s.append(sp_max); ode_max_s.append(ode_max); rc_max_s.append(rc_max)
            print(f"  trans {s}: max_c SPICE={sp_max:6.2f}ns | 1D-ODE={ode_max:6.2f}ns ({ode_max/sp_max:.2f}x) | RC={rc_max:6.2f}ns ({rc_max/sp_max:.2f}x)")

        print(
            f"  --> PER-NEURON MEDIAN RATIO (n={len(ratios_ode)}): 1D-ODE/SPICE={np.median(ratios_ode):.3f}x (IQR={np.percentile(ratios_ode,25):.2f}-{np.percentile(ratios_ode,75):.2f}) | "
            f"HYP/SPICE={np.median(ratios_hyp):.3f}x | RC/SPICE={np.median(ratios_rc):.3f}x"
        )
        print(
            f"  --> 5-TRANS MEAN-OF-MAX: SPICE={np.mean(sp_max_s):.2f}ns | 1D-ODE={np.mean(ode_max_s):.2f}ns ({np.mean(ode_max_s)/np.mean(sp_max_s):.2f}x) | "
            f"RC={np.mean(rc_max_s):.2f}ns ({np.mean(rc_max_s)/np.mean(sp_max_s):.2f}x)"
        )


if __name__ == "__main__":
    main()
