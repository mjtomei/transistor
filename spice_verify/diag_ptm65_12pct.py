#!/usr/bin/env python3
"""Pinpoint the exact +12.4% on ptm65_ew04 (GPU 38.25ns vs SPICE 34.04ns):
  (1) Check 5-pt Simpson vs 8-pt Gauss-Legendre vs 80-pt ODE on the exact winning pixels
  (2) Check argmax(tau_rc) vs argmax(tau_ode) pixel selection in real ngspice!
"""
from __future__ import annotations
import subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

sys.path.insert(0, "/home/matt/transistor")
from spice_verify.verify_exact_winning_inv_spice import lut_ids, exact_per_pixel_inv_cap, run_ng_job
from sim.cuda_conv_sim import CudaConvNet
from sim.ekv import get_pdk
from run_sota_mnist import ARCH_ZOO
import sim.cuda_conv_sim as ccs

LNAMES = ["Conv1", "Pool1", "Conv2", "Pool2", "Readout"]
# 6-point Gauss-Legendre nodes/weights on [0, 1] -> scaled to [0, ln(20)]
GL6_X = np.array([0.03376524, 0.16939531, 0.38069041, 0.61930959, 0.83060469, 0.96623476])
GL6_W = np.array([0.08566225, 0.18038079, 0.23395697, 0.23395697, 0.18038079, 0.08566225])
LN20 = float(np.log(20.0))


def main() -> None:
    acts = np.load("/home/matt/transistor/spice_verify/lenet5_d2d_acts.npz")
    x11 = acts["x11"].astype(np.float64)
    tag, pdk, vdd = "ptm65_ew04", "ptm65", 1.15
    tech = get_pdk(pdk, vdd_nom=vdd)
    ck = np.load("/home/matt/transistor/results/runpod_wave17/w17_ptm65_s1_ew04_dw04.npz")
    b = np.load("/home/matt/transistor/sim/bsim_luts/bsim_lut_v2_bank_ptm65.npz", allow_pickle=True)
    tt_slot = [str(x) for x in b["tags"].tolist()].index("tt_27C")
    id_n = b["id_n"][tt_slot].astype(np.float64); id_p = b["id_p"][tt_slot].astype(np.float64)
    ln_g = b["l_n_um"].astype(np.float64); lp_g = b["l_p_um"].astype(np.float64)
    cdd_n = b["c_dd_n_f_per_um"].astype(np.float64); cdd_p = b["c_dd_p_f_per_um"].astype(np.float64)
    cgg_p = b["c_gg_p_f_per_um"].astype(np.float64); wu = float(b["w_unit_um"])
    vg_min, vg_max, vd_min, vd_max = float(b["vg_min"]), float(b["vg_max"]), float(b["vd_min"]), float(b["vd_max"])
    ccs._lut_bank_meta = {"l_n_um": ln_g, "l_p_um": lp_g, "c_gg_n": b["c_gg_n_f_per_um"].astype(np.float64), "c_gg_p": cgg_p, "w_unit_um": wu, "snap_l": True}
    net = CudaConvNet.create(tag, (1, 28, 28), ARCH_ZOO["lenet16_64"], np.random.default_rng(1), tech=tech)
    net.active[:] = ck["active"]; net.log_w[:] = ck["log_w"]; net.log_l[:] = ck["log_l"]
    net.refresh_wire_parasitics()
    w_all = np.exp(net.log_w.astype(np.float64)); l_all = np.exp(net.log_l.astype(np.float64))
    x_layers = [x11] + [acts[f"{tag}_L{l}"].astype(np.float64) for l in range(1, 5)]

    tot_sp_ode, tot_s5, tot_gl6, tot_ode80 = 0.0, 0.0, 0.0, 0.0
    for li, d in enumerate(net.descs):
        xin = x_layers[li]; n_in = xin.shape[1]; hw_in = d.h_in * d.w_in
        c_idx = np.arange(n_in) // hw_in
        inv_p = d.inv_param_off + 2 * (c_idx if d.inv_per_channel else np.arange(n_in))
        inv_n = inv_p + 1
        nfp = np.maximum(1, np.round(w_all[inv_p] / wu)).astype(int)
        nfn = np.maximum(1, np.round(w_all[inv_n] / wu)).astype(int)
        wp = nfp * wu; wn = nfn * wu
        lpi = np.argmin(np.abs(l_all[inv_p][:, None] - lp_g[None, :]), axis=1)
        lni = np.argmin(np.abs(l_all[inv_n][:, None] - ln_g[None, :]), axis=1)
        c_px = exact_per_pixel_inv_cap(net, li, wu, lp_g, cgg_p)
        c_wire = tech.c_wire_f_per_um * d.inv_wire_um
        c_ext = c_px + c_wire
        c_tot = cdd_p[lpi]*wp + cdd_n[lni]*wn + c_ext
        rw = tech.r_wire_ohm_per_um * d.inv_wire_um
        used = c_px > 0.0

        vxb = np.zeros((11, n_in)); gout = np.zeros((11, n_in))
        for s in range(11):
            vg = xin[s] * vdd
            lo, hi = np.zeros(n_in), np.full(n_in, vdd)
            for _ in range(22):
                mid = 0.5*(lo+hi)
                F = lut_ids(id_p, lpi, vdd-vg, vdd-mid, vg_min, vg_max, vd_min, vd_max, wp, True) + lut_ids(id_n, lni, vg, mid, vg_min, vg_max, vd_min, vd_max, wn, False)
                lo = np.where(F < 0, mid, lo); hi = np.where(F >= 0, mid, hi)
            vo = 0.5*(lo+hi); vxb[s] = vo
            vp, vm = np.minimum(vdd, vo+1e-3), np.maximum(0.0, vo-1e-3)
            Fp = lut_ids(id_p, lpi, vdd-vg, vdd-vp, vg_min, vg_max, vd_min, vd_max, wp, True) + lut_ids(id_n, lni, vg, vp, vg_min, vg_max, vd_min, vd_max, wn, False)
            Fm = lut_ids(id_p, lpi, vdd-vg, vdd-vm, vg_min, vg_max, vd_min, vd_max, wp, True) + lut_ids(id_n, lni, vg, vm, vg_min, vg_max, vd_min, vd_max, wn, False)
            gout[s] = np.maximum((Fp - Fm) / np.maximum(vp - vm, 1e-6), 1e-12)

        moving = (np.abs(np.diff(vxb, axis=0)) > 0.02 * vdd) & (np.abs(np.diff(xin, axis=0)) > 0.01) & used[None, :]

        # Compute EXACT 5-pt Simpson on ALL moving pixels (identical to GPU!) to pick the true argmax(tau_s5) pixel!
        jobs, s5_l, gl6_l, ode80_l = [], [], [], []
        for s in range(1, 11):
            mv = np.where(moving[s - 1])[0]
            v0 = vxb[s - 1, mv]; vo = vxb[s, mv]; vg = xin[s, mv] * vdd
            du0 = v0 - vo
            sum_h = 1.0 / gout[s, mv]
            for ex, wt in [(1.0, 1.0), (0.4728708, 4.0), (0.2236068, 2.0), (0.1057371, 4.0)]:
                uq = du0 * ex; vq = vo + uq
                Fq = np.abs(lut_ids(id_p, lpi[mv], vdd-vg, vdd-vq, vg_min, vg_max, vd_min, vd_max, wp[mv], True) +
                            lut_ids(id_n, lni[mv], vg, vq, vg_min, vg_max, vd_min, vd_max, wn[mv], False))
                sum_h += wt * np.abs(uq) / np.maximum(Fq, 1e-15)
            tau_s5 = ((LN20 / 12.0) * sum_h + LN20 * rw) * c_tot[mv] * 1e9
            k_best = int(np.argmax(tau_s5))
            ii = int(mv[k_best])
            s5_l.append(float(tau_s5[k_best]))

            # Now compute 6-pt Gauss-Legendre AND 80-pt ODE on THIS EXACT SAME pixel ii!
            v0i, voi, vgi = vxb[s-1, ii], vxb[s, ii], xin[s, ii]*vdd
            du0i = v0i - voi
            gl_sum = 0.0
            for gx, gw in zip(GL6_X, GL6_W):
                uq = du0i * np.exp(-LN20 * gx)
                vq = voi + uq
                Fq = abs(float(lut_ids(id_p, np.array([lpi[ii]]), np.array([vdd-vgi]), np.array([vdd-vq]), vg_min, vg_max, vd_min, vd_max, np.array([wp[ii]]), True)[0] +
                               lut_ids(id_n, np.array([lni[ii]]), np.array([vgi]), np.array([vq]), vg_min, vg_max, vd_min, vd_max, np.array([wn[ii]]), False)[0]))
                gl_sum += gw * abs(uq) / max(Fq, 1e-15)
            gl6_l.append(float((LN20 * gl_sum + LN20 * rw) * c_tot[ii] * 1e9))

            vt = voi + 0.05 * du0i
            vs = np.linspace(v0i, vt, 120)
            F80 = lut_ids(id_p, np.full(120, lpi[ii]), np.full(120, vdd-vgi), vdd-vs, vg_min, vg_max, vd_min, vd_max, np.full(120, wp[ii]), True) + \
                  lut_ids(id_n, np.full(120, lni[ii]), np.full(120, vgi), vs, vg_min, vg_max, vd_min, vd_max, np.full(120, wn[ii]), False)
            ode80_l.append(float((abs(np.trapezoid(c_tot[ii] / np.maximum(np.abs(F80), 1e-15), vs)) + LN20 * rw * c_tot[ii]) * 1e9))
            jobs.append((f"{tag}_s5", pdk, vdd, li, s, int(nfp[ii]), float(lp_g[lpi[ii]]), int(nfn[ii]), float(ln_g[lni[ii]]), wu,
                         float(xin[s-1, ii]*vdd), float(xin[s, ii]*vdd), float(c_ext[ii]), float(rw)))

        with ThreadPoolExecutor(max_workers=10) as ex:
            sp_l = list(ex.map(run_ng_job, jobs))
        tot_sp_ode += np.mean(sp_l); tot_s5 += np.mean(s5_l); tot_gl6 += np.mean(gl6_l); tot_ode80 += np.mean(ode80_l)
        print(
            f"  {LNAMES[li]:8s} | SPICE(true argmax_ode px)={np.mean(sp_l):5.2f}ns | "
            f"S5={np.mean(s5_l):5.2f}ns ({np.mean(s5_l)/np.mean(sp_l):.3f}x) | "
            f"GL6={np.mean(gl6_l):5.2f}ns ({np.mean(gl6_l)/np.mean(sp_l):.3f}x) | "
            f"ODE120={np.mean(ode80_l):5.2f}ns ({np.mean(ode80_l)/np.mean(sp_l):.3f}x)",
            flush=True,
        )
    print(f"  --> TOTAL ptm65_ew04: SPICE={tot_sp_ode:.2f}ns | S5={tot_s5:.2f}ns ({tot_s5/tot_sp_ode:.3f}x) | GL6={tot_gl6:.2f}ns ({tot_gl6/tot_sp_ode:.3f}x) | ODE120={tot_ode80:.2f}ns ({tot_ode80/tot_sp_ode:.3f}x)", flush=True)


if __name__ == "__main__":
    main()
