#!/usr/bin/env python3
"""Exact per-pixel C_inv(ii) + 2-stage coupled 1D ODE (INV -> XBAR) vs real ngspice on dense784_sp05 (all 3 PDKs)!"""
from __future__ import annotations

import sys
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


def main() -> None:
    ds = load_mnist(28)
    x6 = ds.x_test[:6].astype(np.float64)

    for pdk, vdd, bank_p, ckpt_p, t_slot in SPECS:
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

        net = CudaConvNet.create(f"aud_{pdk}", (1, 28, 28), ARCH_ZOO["dense784"], np.random.default_rng(1), tech=tech)
        net.active[:] = ck["active"]; net.log_w[:] = ck["log_w"]; net.log_l[:] = ck["log_l"]
        net.refresh_wire_parasitics()
        d0 = net.descs[0]
        w_all = np.exp(net.log_w.astype(np.float64))
        l_all = np.exp(net.log_l.astype(np.float64))
        act = net.active
        c_ext_xbar = float(d0.out_load_cap + tech.c_wire_f_per_um * d0.out_wire_um)

        # EXACT per-pixel C_inv(ii) = C_dd(inv_p) + C_dd(inv_n) + sum_c C_gg(pmos_{c, ii})!
        io = d0.inv_param_off
        wp_i = max(1, int(round(w_all[io] / wu))) * wu
        lpi = int(np.argmin(np.abs(lp_g - l_all[io])))
        wn_i = max(1, int(round(w_all[io + 1] / wu))) * wu
        lni = int(np.argmin(np.abs(ln_g - l_all[io + 1])))
        c_inv_self = cdd_p[lpi] * wp_i + cdd_n[lni] * wn_i
        c_inv_px = np.zeros(784)
        used_p = np.zeros(784, dtype=bool)
        stride = 2 * d0.fan_in + 2
        for c in range(10):
            off = d0.xbar_param_off + c * stride
            for ii in range(784):
                ip = off + 2 * ii
                if act[ip]:
                    used_p[ii] = True
                    w_p = max(1, int(round(w_all[ip] / wu))) * wu
                    li_p = int(np.argmin(np.abs(lp_g - l_all[ip])))
                    c_inv_px[ii] += cgg_p[li_p] * w_p
        c_inv_tot = c_inv_self + c_inv_px
        print(f"\n=== [{pdk.upper()}] active_inv={used_p.sum()}/784 | exact C_inv(active): mean={c_inv_tot[used_p].mean()*1e15:.1f}fF max={c_inv_tot[used_p].max()*1e15:.1f}fF | old avg inv_load={d0.inv_load_cap*1e15:.1f}fF ===")

        # Solve exact inverter DC vxb[s, ii] AND exact 1D ODE t95_inv(s, ii) for every active pixel that moves!
        vxb = np.zeros((6, 784))
        for s in range(6):
            vg = x6[s] * vdd
            lo, hi = np.zeros(784), np.full(784, vdd)
            for _ in range(28):
                mid = 0.5 * (lo + hi)
                F = (lut_ids(id_p, np.full(784, lpi), vdd - vg, vdd - mid, vg_min, vg_max, vd_min, vd_max, np.full(784, wp_i), True) +
                     lut_ids(id_n, np.full(784, lni), vg, mid, vg_min, vg_max, vd_min, vd_max, np.full(784, wn_i), False))
                lo = np.where(F < 0, mid, lo)
                hi = np.where(F >= 0, mid, hi)
            vxb[s] = 0.5 * (lo + hi)

        arr = np.loadtxt(f"/home/matt/transistor/spice_verify/v2_pd_diag/tr_{pdk}.txt")
        t_arr = arr[:, 0]

        sp_list, ode_tot_list, ode_inv_list, ode_xb_list = [], [], [], []
        for s in range(1, 6):
            # Compute exact 1D ODE t95 for every active inverter that changes > 2% Vdd
            t_inv_px = np.zeros(784)
            for ii in np.where(used_p)[0]:
                v0, vf = vxb[s - 1, ii], vxb[s, ii]
                if abs(vf - v0) < 0.02 * vdd:
                    continue
                vg = x6[s, ii] * vdd
                vt = vf + 0.05 * (v0 - vf)
                vs = np.linspace(v0, vt, 80)
                F = (lut_ids(id_p, np.full(80, lpi), np.full(80, vdd - vg), vdd - vs, vg_min, vg_max, vd_min, vd_max, np.full(80, wp_i), True) +
                     lut_ids(id_n, np.full(80, lni), np.full(80, vg), vs, vg_min, vg_max, vd_min, vd_max, np.full(80, wn_i), False))
                t_inv_px[ii] = float(abs(np.trapezoid(c_inv_tot[ii] / np.maximum(np.abs(F), 1e-15), vs)) * 1e9)

            t0, t1 = s * t_slot, (s + 1) * t_slot
            m = (t_arr >= t0) & (t_arr <= t1)
            ts = t_arr[m] - t0
            sp_max, xb_max, tot_max, inv_max = 0.0, 0.0, 0.0, 0.0
            for c in range(10):
                vc = arr[m, 5 + 2 * c]
                v0_sp, vf_sp = float(vc[0]), float(vc[-1])
                dv = abs(vf_sp - v0_sp)
                if dv < 0.02 * vdd:
                    continue
                ab = np.where(np.abs(vc - vf_sp) > 0.05 * dv)[0]
                t95_sp = 0.0 if len(ab) == 0 else float(ts[min(int(ab[-1]) + 1, len(ts) - 1)] * 1e9)

                off = d0.xbar_param_off + c * stride
                p_w, p_li, p_vg, n_w, n_li, n_vg = [], [], [], [], [], []
                c_inv_max_c = 0.0
                for ii in range(784):
                    ip, inn = off + 2 * ii, off + 2 * ii + 1
                    if act[ip]:
                        p_w.append(max(1, int(round(w_all[ip] / wu))) * wu)
                        p_li.append(int(np.argmin(np.abs(lp_g - l_all[ip]))))
                        p_vg.append(vxb[s, ii])
                        c_inv_max_c = max(c_inv_max_c, t_inv_px[ii])
                    if act[inn]:
                        n_w.append(max(1, int(round(w_all[inn] / wu))) * wu)
                        n_li.append(int(np.argmin(np.abs(ln_g - l_all[inn]))))
                        n_vg.append(x6[s, ii] * vdd)
                bp, bn = off + 2 * d0.fan_in, off + 2 * d0.fan_in + 1
                if act[bp]:
                    p_w.append(max(1, int(round(w_all[bp] / wu))) * wu); p_li.append(int(np.argmin(np.abs(lp_g - l_all[bp])))); p_vg.append(0.0)
                if act[bn]:
                    n_w.append(max(1, int(round(w_all[bn] / wu))) * wu); n_li.append(int(np.argmin(np.abs(ln_g - l_all[bn])))); n_vg.append(vdd)
                p_w = np.array(p_w); p_li = np.array(p_li, dtype=np.int32); p_vg = np.array(p_vg)
                n_w = np.array(n_w); n_li = np.array(n_li, dtype=np.int32); n_vg = np.array(n_vg)
                c_tot = float(np.sum(cdd_p[p_li] * p_w) + np.sum(cdd_n[n_li] * n_w)) + c_ext_xbar

                def F_v(v_val: float) -> float:
                    fp = np.sum(lut_ids(id_p, p_li, vdd - p_vg, np.full_like(p_vg, vdd - v_val), vg_min, vg_max, vd_min, vd_max, p_w, True)) if len(p_w) else 0.0
                    fn = np.sum(lut_ids(id_n, n_li, n_vg, np.full_like(n_vg, v_val), vg_min, vg_max, vd_min, vd_max, n_w, False)) if len(n_w) else 0.0
                    return float(fp + fn)

                vt = vf_sp + 0.05 * (v0_sp - vf_sp)
                vs = np.linspace(v0_sp, vt, 80)
                fg = np.maximum(np.abs([F_v(float(vv)) for vv in vs]), 1e-15)
                t_xb = float(abs(np.trapezoid(c_tot / fg, vs)) * 1e9)
                sp_max = max(sp_max, t95_sp)
                xb_max = max(xb_max, t_xb)
                inv_max = max(inv_max, c_inv_max_c)
                tot_max = max(tot_max, c_inv_max_c + t_xb)
            sp_list.append(sp_max); ode_tot_list.append(tot_max); ode_inv_list.append(inv_max); ode_xb_list.append(xb_max)
            print(f"  trans {s}: SPICE={sp_max:6.2f}ns | ODE(INV+XBAR)={tot_max:6.2f}ns (INV={inv_max:5.2f} XBAR={xb_max:5.2f}) | ratio={tot_max/sp_max:.2f}x")
        print(f"  --> MEAN: SPICE={np.mean(sp_list):.2f}ns | ODE(INV+XBAR)={np.mean(ode_tot_list):.2f}ns | ratio={np.mean(ode_tot_list)/np.mean(sp_list):.2f}x")


if __name__ == "__main__":
    main()
