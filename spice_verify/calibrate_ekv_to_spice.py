#!/usr/bin/env python3
"""Calibrate GPU EKV parameters directly against real foundry BSIM4 (SKY130A LVT/RVT)
and BSIM-CMG (ASAP7 7nm RVT/LVT) I-V and 2T-Inverter VTC curves, and measure the exact
residual surrogate mismatch sigma_sim BEFORE vs AFTER parameter centering!
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize

from sim.ekv import get_pdk, ekv_currents_and_derivs

DIR = Path("/home/matt/transistor/spice_verify")


def solve_inv_vtc(vg: np.ndarray, vdd: float, wn_l: float, wp_l: float, params: tuple) -> tuple[np.ndarray, np.ndarray]:
    vth_n, vth_p, kp_n, kp_p, nn, np_, lam_n, lam_p = params
    ut = 0.025852
    isp_n = kp_n * wn_l * 2.0 * nn * ut * ut
    isp_p = kp_p * wp_l * 2.0 * np_ * ut * ut
    lo = np.zeros_like(vg); hi = np.full_like(vg, vdd)
    en = {"is_pmos": np.zeros_like(vg, dtype=bool), "vth": vth_n, "n_slope": nn, "i_spec": isp_n, "lam": lam_n, "ut": ut, "vdd": vdd}
    ep = {"is_pmos": np.ones_like(vg, dtype=bool), "vth": vth_p, "n_slope": np_, "i_spec": isp_p, "lam": lam_p, "ut": ut, "vdd": vdd}
    for _ in range(30):
        m = 0.5 * (lo + hi)
        ip = ekv_currents_and_derivs(vg, m, np.full_like(vg, vdd), ep)[0]
        in_ = ekv_currents_and_derivs(vg, m, np.zeros_like(vg), en)[0]
        lo = np.where(ip + in_ < 0.0, m, lo)
        hi = np.where(ip + in_ < 0.0, hi, m)
    vm = 0.5 * (lo + hi)
    idd = np.abs(ekv_currents_and_derivs(vg, vm, np.full_like(vg, vdd), ep)[0])
    return vm, idd


def fit_pdk(name: str, vdd: float, wn_l: float, wp_l: float, vg: np.ndarray, id_n_sp: np.ndarray, id_p_sp: np.ndarray,
            vo_sp: np.ndarray, idd_sp: np.ndarray, init_tech) -> dict:
    ut = 0.025852
    p0 = np.array([
        init_tech.vth_n0, init_tech.vth_p0, np.log(init_tech.kp_n * 1e6), np.log(init_tech.kp_p * 1e6),
        init_tech.n_slope_n, init_tech.n_slope_p, init_tech.lambda_n0, init_tech.lambda_p0,
    ])

    def unpack(p):
        return p[0], p[1], float(np.exp(p[2])), float(np.exp(p[3])), p[4], p[5], p[6], p[7]

    def eval_p(p):
        vth_n, vth_p, kpn_u, kpp_u, nn, np_, ln, lp = unpack(p)
        en = {"is_pmos": np.zeros_like(vg, dtype=bool), "vth": vth_n, "n_slope": nn, "i_spec": (kpn_u*1e-6)*wn_l*2*nn*ut*ut, "lam": ln, "ut": ut, "vdd": vdd}
        ep = {"is_pmos": np.ones_like(vg, dtype=bool), "vth": vth_p, "n_slope": np_, "i_spec": (kpp_u*1e-6)*wp_l*2*np_*ut*ut, "lam": lp, "ut": ut, "vdd": vdd}
        in_e = np.abs(ekv_currents_and_derivs(vg, np.full_like(vg, vdd), np.zeros_like(vg), en)[0])
        ip_e = np.abs(ekv_currents_and_derivs(vg, np.zeros_like(vg), np.full_like(vg, vdd), ep)[0])
        vo_e, idd_e = solve_inv_vtc(vg, vdd, wn_l, wp_l, (vth_n, vth_p, kpn_u*1e-6, kpp_u*1e-6, nn, np_, ln, lp))
        return in_e, ip_e, vo_e, idd_e

    def loss(p):
        in_e, ip_e, vo_e, idd_e = eval_p(p)
        l_vtc = np.mean(((vo_e - vo_sp) / vdd) ** 2) * 30.0
        l_in = np.mean(((in_e - id_n_sp) / (np.max(id_n_sp) + 1e-12)) ** 2) * 5.0
        l_ip = np.mean(((ip_e - id_p_sp) / (np.max(id_p_sp) + 1e-12)) ** 2) * 5.0
        l_log = 0.1 * (np.mean((np.log10(in_e + 1e-11) - np.log10(id_n_sp + 1e-11)) ** 2) +
                       np.mean((np.log10(ip_e + 1e-11) - np.log10(id_p_sp + 1e-11)) ** 2))
        l_idd = np.mean(((idd_e - idd_sp) / (np.max(idd_sp) + 1e-12)) ** 2) * 5.0
        return float(l_vtc + l_in + l_ip + l_log + l_idd)

    bounds = [(0.05, 0.95), (0.05, 0.95), (np.log(5.0), np.log(2000.0)), (np.log(5.0), np.log(2000.0)), (1.02, 2.0), (1.02, 2.0), (0.01, 0.6), (0.01, 0.6)]
    _, _, vo0, idd0 = eval_p(p0)
    res = minimize(loss, p0, method="L-BFGS-B", bounds=bounds)
    pf = unpack(res.x)
    p0u = unpack(p0)
    in_f, ip_f, vof, iddf = eval_p(res.x)

    vm_sp = float(vg[int(np.argmin(np.abs(vo_sp - vg)))])
    vm_0 = float(vg[int(np.argmin(np.abs(vo0 - vg)))])
    vm_f = float(vg[int(np.argmin(np.abs(vof - vg)))])
    rmse_0 = 1e3 * float(np.sqrt(np.mean((vo0 - vo_sp) ** 2)))
    rmse_f = 1e3 * float(np.sqrt(np.mean((vof - vo_sp) ** 2)))
    pk_sp, pk_0, pk_f = float(np.max(idd_sp)*1e6), float(np.max(idd0)*1e6), float(np.max(iddf)*1e6)

    print(f"\n=== EKV CENTERING CALIBRATION: {name} ===")
    print(f"  BEFORE: Vth=({p0u[0]:.3f}, {p0u[1]:.3f})V  kp=({p0u[2]:.1f}, {p0u[3]:.1f})uA/V^2  n=({p0u[4]:.2f}, {p0u[5]:.2f}) | Vm={vm_0:.3f}V (SPICE {vm_sp:.3f}V) | VTC_RMSE={rmse_0:5.1f}mV | PeakIdd={pk_0:5.1f}uA (SPICE {pk_sp:5.1f}uA)")
    print(f"  AFTER : Vth=({pf[0]:.3f}, {pf[1]:.3f})V  kp=({pf[2]:.1f}, {pf[3]:.1f})uA/V^2  n=({pf[4]:.2f}, {pf[5]:.2f}) | Vm={vm_f:.3f}V (SPICE {vm_sp:.3f}V) | VTC_RMSE={rmse_f:5.1f}mV | PeakIdd={pk_f:5.1f}uA (SPICE {pk_sp:5.1f}uA)")
    return {
        "before": {"vth_n": float(p0u[0]), "vth_p": float(p0u[1]), "kp_n_uA": float(p0u[2]), "kp_p_uA": float(p0u[3]),
                   "n_n": float(p0u[4]), "n_p": float(p0u[5]), "vm_V": vm_0, "vtc_rmse_mV": rmse_0, "peak_idd_uA": pk_0},
        "after":  {"vth_n": float(pf[0]), "vth_p": float(pf[1]), "kp_n_uA": float(pf[2]), "kp_p_uA": float(pf[3]),
                   "n_n": float(pf[4]), "n_p": float(pf[5]), "lam_n": float(pf[6]), "lam_p": float(pf[7]),
                   "vm_V": vm_f, "vtc_rmse_mV": rmse_f, "peak_idd_uA": pk_f},
        "spice":  {"vm_V": vm_sp, "peak_idd_uA": pk_sp},
    }


def main() -> None:
    out = {}
    # 1) SKY130A LVT BSIM4 (Wn/L=1.0/0.15=6.667, Wp/L=2.6/0.15=17.333 in lvt_*.txt)
    dn = np.loadtxt(DIR / "lvt_nmos.txt"); dp = np.loadtxt(DIR / "lvt_pmos.txt"); di = np.loadtxt(DIR / "lvt_inv.txt")
    out["sky130_lvt"] = fit_pdk(
        "SKY130A 130nm LVT (BSIM4)", 1.8, 1.0/0.15, 2.6/0.15,
        dn[:, 0], np.abs(dn[:, 1]), np.abs(dp[:, 1]), di[:, 1], np.abs(di[:, 3]), get_pdk("sky130", vdd_nom=1.8)
    )
    # 2) SKY130A RVT BSIM4
    dnr = np.loadtxt(DIR / "nmos_id_vgs.txt"); dpr = np.loadtxt(DIR / "pmos_id_vgs.txt"); dir_ = np.loadtxt(DIR / "inv_vtc_tt.txt")
    out["sky130_rvt"] = fit_pdk(
        "SKY130A 130nm RVT (BSIM4)", 1.8, 1.0/0.15, 2.6/0.15,
        dnr[:, 0], np.abs(dnr[:, 1]), np.abs(dpr[:, 1]), dir_[:, 1], np.abs(dir_[:, 3]), get_pdk("sky130", vdd_nom=1.8)
    )
    # 3) ASAP7 7nm RVT & LVT BSIM-CMG (1 fin = W/L = 72/20 = 3.60)
    an = np.loadtxt(DIR / "asap7_nmos.txt"); ap = np.loadtxt(DIR / "asap7_pmos.txt"); ai = np.loadtxt(DIR / "asap7_inv.txt")
    for k, fl in [(0, "rvt"), (1, "lvt")]:
        out[f"asap7_{fl}"] = fit_pdk(
            f"ASAP7 7nm {fl.upper()} (BSIM-CMG)", 0.7, 0.072/0.020, 0.072/0.020,
            an[:, 0], np.abs(an[:, 2*k+1]), np.abs(ap[:, 2*k+1]), ai[:, 4*k+1], np.abs(ai[:, 4*k+3]), get_pdk("asap7", vdd_nom=0.7)
        )
    (DIR / "ekv_spice_calibration.json").write_text(json.dumps(out, indent=2))
    print("\n[SAVED] spice_verify/ekv_spice_calibration.json")


if __name__ == "__main__":
    main()
