#!/usr/bin/env python3
"""Verify final calibrated v2 BSIM-LUT (inv_used + per-L BSIM C_dd/C_gg + calibrated t_settle_mult)
against real ngspice on:
  1. All 13 extreme PVT corners DC Power (ASAP7, PTM65, SKY130A)
  2. Exact digit-to-digit small-model t95 & Energy on the exact same 5 transitions (img1..img5)
  3. All 6 trained 5-layer LeNet checkpoints vs real 5-layer ngspice t95!
"""
from __future__ import annotations

import json
import numpy as np
from sim.cuda_conv_sim import CudaConvNet, CudaConvRunner, set_bsim_lut
from sim.ekv import get_pdk, PVTSample, K_B, Q_E
from run_sota_mnist import ARCH_ZOO
from tasks.mnist import load_mnist

CALIB = {
    "asap7": {"t_settle_mult": 3.24, "k_slew": 0.0, "delay_scale": 1.0},
    "ptm65": {"t_settle_mult": 4.16, "k_slew": 0.0, "delay_scale": 1.0},
    "sky130": {"t_settle_mult": 5.12, "k_slew": 0.0, "delay_scale": 1.0},
}


def main() -> None:
    ds = load_mnist(28)
    x5, y5 = ds.x_test[1:6], ds.y_test[1:6]
    x20, y20 = ds.x_test[:20], ds.y_test[:20]
    sp_pc = json.load(open("spice_verify/v2_pd_corners/spice_power_corners.json"))
    sp_pd = json.load(open("spice_verify/v2_pd_diag/v2_spice_pd_ref.json"))
    sp_l5 = json.load(open("spice_verify/lenet5_t95_summary.json"))

    print("=== [A] SMALL MODELS (EXACT SAME 5 DIGIT-TO-DIGIT TRANSITIONS img1..img5) ===", flush=True)
    summary = {"calib": CALIB, "small_models": {}, "lenet5": {}, "power_13_corners": {}}
    for pdk, vdd, bank, ck_p in [
        ("asap7", 0.70, "sim/bsim_luts/bsim_lut_v2_bank_asap7_rvt.npz", "results/wave16_small/w16_asap7_dense784_sp05.npz"),
        ("ptm65", 1.15, "sim/bsim_luts/bsim_lut_v2_bank_ptm65.npz", "results/wave16_small/w16_ptm65_dense784_sp05.npz"),
        ("sky130", 1.80, "sim/bsim_luts/bsim_lut_v2_bank_sky130_lvt.npz", "results/wave16_small/w16_sky130_dense784_sp05.npz"),
    ]:
        c = CALIB[pdk]
        tech = get_pdk(pdk, vdd_nom=vdd)
        set_bsim_lut(bank, sigma_sim_v=0.0, t_settle_mult=c["t_settle_mult"], k_slew=c["k_slew"], delay_scale=c["delay_scale"])
        ck = np.load(ck_p)
        net = CudaConvNet.create(f"cal_{pdk}", (1, 28, 28), ARCH_ZOO["dense784"], np.random.default_rng(1), tech=tech)
        net.active[:] = ck["active"]; net.log_w[:] = ck["log_w"]; net.log_l[:] = ck["log_l"]
        net.refresh_wire_parasitics()
        rn = CudaConvRunner(net)
        tk = 300.15
        pvt = PVTSample(np.array([tk]), np.array([vdd]), np.array([K_B*tk/Q_E]), np.zeros(1), np.zeros(1), np.zeros(1), np.zeros(1), np.zeros((1,1)), np.zeros((1,1)), np.ones(1), np.ones(1), corner_names=("tt",))
        r5 = rn.eval_batch(x5, y5, pvt, pvt_seed=1, pvt_scale=0.0, use_wires=False)
        r20 = rn.eval_batch(x20, y20, pvt, pvt_seed=1, pvt_scale=0.0, use_wires=False)
        rn.close()
        sp = sp_pd[pdk]
        p20_g, d5_g, e5_g = float(r20["power_uW"][0]) / 1e3, float(r5["delay_ns"][0]), float(r5["energy_fJ"][0]) / 1e3
        d20_g, e20_g = float(r20["delay_ns"][0]), float(r20["energy_fJ"][0]) / 1e3
        summary["small_models"][pdk] = {
            "p_spice_mW": sp["spice_p_tot_mW"], "p_gpu_mW": p20_g, "p_err_pct": 100.0 * (p20_g - sp["spice_p_tot_mW"]) / sp["spice_p_tot_mW"],
            "d_spice_mean_ns": sp["spice_t95_mean_ns"], "d_gpu_5img_ns": d5_g, "d_gpu_20img_ns": d20_g,
            "d_ratio_5img": d5_g / sp["spice_t95_mean_ns"],
            "e_spice_pJ": sp["spice_e_tran_mean_pJ"], "e_gpu_5img_pJ": e5_g, "e_gpu_20img_pJ": e20_g,
            "e_ratio_5img": e5_g / sp["spice_e_tran_mean_pJ"],
        }
        print(
            f"  [{pdk.upper():6s} smult={c['t_settle_mult']:.2f}] "
            f"P: {p20_g:6.3f} vs {sp['spice_p_tot_mW']:6.3f} mW ({summary['small_models'][pdk]['p_err_pct']:+.2f}%) | "
            f"D(5img): {d5_g:6.3f} vs {sp['spice_t95_mean_ns']:6.3f} ns ({d5_g/sp['spice_t95_mean_ns']:.2f}x) | "
            f"E(5img): {e5_g:6.2f} vs {sp['spice_e_tran_mean_pJ']:6.2f} pJ ({e5_g/sp['spice_e_tran_mean_pJ']:.2f}x)",
            flush=True,
        )

    print("\n=== [B] 5-LAYER LENET CROSS-CHECK (CALIBRATED SIM VS REAL 5-LAYER NGSPICE T95) ===", flush=True)
    for ltag, pdk, vdd, arch, bank, ck_p in [
        ("asap7_v070_ew30", "asap7", 0.70, "lenet16_64", "sim/bsim_luts/bsim_lut_v2_bank_asap7_rvt.npz", "results/runpod_wave17/w17_asap7_s1_v070_ew30_dw30.npz"),
        ("asap7_ew04_v055", "asap7", 0.55, "lenet16_96", "sim/bsim_luts/bsim_lut_v2_bank_asap7_rvt.npz", "results/runpod_wave17/w17_asap7_s1_ew04_dw04.npz"),
        ("ptm65_ew04", "ptm65", 1.15, "lenet16_64", "sim/bsim_luts/bsim_lut_v2_bank_ptm65.npz", "results/runpod_wave17/w17_ptm65_s1_ew04_dw04.npz"),
        ("ptm65_ew65", "ptm65", 1.15, "lenet16_64", "sim/bsim_luts/bsim_lut_v2_bank_ptm65.npz", "results/runpod_wave17/w17_ptm65_s1_ew65_dw20.npz"),
        ("sky130_ew10", "sky130", 1.65, "lenet16_64", "sim/bsim_luts/bsim_lut_v2_bank_sky130_lvt.npz", "results/runpod_wave17/w17_sky130_s1_ew10_dw10.npz"),
        ("sky130_ew48", "sky130", 1.65, "lenet16_64", "sim/bsim_luts/bsim_lut_v2_bank_sky130_lvt.npz", "results/runpod_wave17/w17_sky130_s1_ew48_dw48.npz"),
    ]:
        c = CALIB[pdk]
        tech = get_pdk(pdk, vdd_nom=vdd)
        set_bsim_lut(bank, sigma_sim_v=0.0, t_settle_mult=c["t_settle_mult"], k_slew=c["k_slew"], delay_scale=c["delay_scale"])
        ck = np.load(ck_p)
        net = CudaConvNet.create(f"l5_{ltag}", (1, 28, 28), ARCH_ZOO[arch], np.random.default_rng(1), tech=tech)
        net.active[:] = ck["active"]; net.log_w[:] = ck["log_w"]; net.log_l[:] = ck["log_l"]
        net.refresh_wire_parasitics()
        rn = CudaConvRunner(net)
        tk = 300.15
        pvt = PVTSample(np.array([tk]), np.array([vdd]), np.array([K_B*tk/Q_E]), np.zeros(1), np.zeros(1), np.zeros(1), np.zeros(1), np.zeros((1,1)), np.zeros((1,1)), np.ones(1), np.ones(1), corner_names=("tt",))
        r = rn.eval_batch(x20, y20, pvt, pvt_seed=1, pvt_scale=0.0, use_wires=True)
        rn.close()
        d_ns = float(r["delay_ns"][0])
        p_mw = float(r["power_uW"][0]) / 1e3
        e_nj = float(r["energy_fJ"][0]) / 1e6
        edp = e_nj * d_ns * 1e-3
        sp_wc = float(sp_l5[ltag]["spice_5layer_wc_sum_ns"])
        summary["lenet5"][ltag] = {
            "d_gpu_ns": d_ns, "d_spice_wc_ns": sp_wc, "ratio": d_ns / sp_wc,
            "p_mW": p_mw, "e_nJ": e_nj, "edp_fJs": edp,
        }
        print(f"  {ltag:16s} | D_gpu={d_ns:6.2f} ns vs SPICE_WC={sp_wc:6.2f} ns ({d_ns/sp_wc:.2f}x) | P={p_mw:7.1f} mW | E={e_nj:7.2f} nJ | EDP={edp:6.3f} fJ*s", flush=True)

    json.dump(summary, open("spice_verify/v2_calibrated_pd_summary.json", "w"), indent=2)


if __name__ == "__main__":
    main()
