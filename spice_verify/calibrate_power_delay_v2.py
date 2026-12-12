#!/usr/bin/env python3
"""Verify upgraded v2 Power (all 13 corners) + Calibrate Slew-Aware Delay & Energy against real ngspice!"""
from __future__ import annotations

import json
import numpy as np
from sim.cuda_conv_sim import CudaConvNet, CudaConvRunner, set_bsim_lut
from sim.ekv import get_pdk, PVTSample, K_B, Q_E
from run_sota_mnist import ARCH_ZOO
from tasks.mnist import load_mnist


def main() -> None:
    ds = load_mnist(28)
    x20, y20 = ds.x_test[:20], ds.y_test[:20]
    sp_pc = json.load(open("spice_verify/v2_pd_corners/spice_power_corners.json"))
    sp_pd = json.load(open("spice_verify/v2_pd_diag/v2_spice_pd_ref.json"))
    sp_l5 = json.load(open("spice_verify/lenet5_t95_summary.json"))

    CORNERS = [("tt", 27.0, 1.00), ("ff", -40.0, 1.10), ("ss", 125.0, 0.90), ("fs", -40.0, 0.90), ("sf", 125.0, 0.90)]
    SPECS = [
        ("asap7", 0.70, "sim/bsim_luts/bsim_lut_v2_bank_asap7_rvt.npz", "results/wave16_small/w16_asap7_dense784_sp05.npz"),
        ("ptm65", 1.15, "sim/bsim_luts/bsim_lut_v2_bank_ptm65.npz", "results/wave16_small/w16_ptm65_dense784_sp05.npz"),
        ("sky130", 1.80, "sim/bsim_luts/bsim_lut_v2_bank_sky130_lvt.npz", "results/wave16_small/w16_sky130_dense784_sp05.npz"),
    ]

    print("=== [1] UPGRADED POWER VERIFICATION ACROSS ALL 13 EXTREME CORNERS (inv_used MASK ACTIVE) ===", flush=True)
    max_err_by_pdk = {}
    for pdk, vdd_nom, bank, ck_p in SPECS:
        tech = get_pdk(pdk, vdd_nom=vdd_nom)
        set_bsim_lut(bank, sigma_sim_v=0.0, t_settle_mult=3.0, k_slew=1.0, delay_scale=1.0)
        ck = np.load(ck_p)
        net = CudaConvNet.create(f"v_{pdk}", (1, 28, 28), ARCH_ZOO["dense784"], np.random.default_rng(1), tech=tech)
        net.active[:] = ck["active"]; net.log_w[:] = ck["log_w"]; net.log_l[:] = ck["log_l"]
        net.refresh_wire_parasitics()
        rn = CudaConvRunner(net)
        errs = []
        for proc, tc, vm in CORNERS:
            tag = f"{pdk}_{proc}_{int(tc)}C_{int(round(vm*100))}v"
            if tag not in sp_pc:
                continue
            tk = tc + 273.15
            vdd = vdd_nom * vm
            pvt = PVTSample(np.array([tk]), np.array([vdd]), np.array([K_B*tk/Q_E]), np.zeros(1), np.zeros(1), np.zeros(1), np.zeros(1), np.zeros((1,1)), np.zeros((1,1)), np.ones(1), np.ones(1), corner_names=(proc,))
            r = rn.eval_batch(x20, y20, pvt, pvt_seed=1, pvt_scale=0.0, use_wires=False)
            p_gpu = float(r["power_uW"][0]) / 1e3
            p_sp = float(sp_pc[tag])
            err_pct = 100.0 * (p_gpu - p_sp) / p_sp
            errs.append(abs(err_pct))
            print(f"  {tag:26s} | ngspice={p_sp:7.3f} mW | GPU={p_gpu:7.3f} mW | err={err_pct:+6.2f}%", flush=True)
        max_err_by_pdk[pdk] = float(max(errs))
        rn.close()

    print("\n=== [2] SLEW-AWARE DELAY & ENERGY CALIBRATION ON SMALL MODELS (dense784_sp05) ===", flush=True)
    for pdk, vdd_nom, bank, ck_p in SPECS:
        tech = get_pdk(pdk, vdd_nom=vdd_nom)
        ck = np.load(ck_p)
        sp = sp_pd[pdk]
        tk = 300.15
        pvt = PVTSample(np.array([tk]), np.array([vdd_nom]), np.array([K_B*tk/Q_E]), np.zeros(1), np.zeros(1), np.zeros(1), np.zeros(1), np.zeros((1,1)), np.zeros((1,1)), np.ones(1), np.ones(1), corner_names=("tt",))
        print(f"--- {pdk.upper()} ngspice ref: t95_mean={sp['spice_t95_mean_ns']:.3f}ns (max={sp['spice_t95_max_ns']:.3f}ns) | E_tran={sp['spice_e_tran_mean_pJ']:.2f}pJ ---", flush=True)
        for k_slew in (0.0, 0.5, 0.8, 1.0, 1.25, 1.5, 2.0):
            set_bsim_lut(bank, sigma_sim_v=0.0, t_settle_mult=3.0, k_slew=k_slew, delay_scale=1.0)
            net = CudaConvNet.create(f"d_{pdk}", (1, 28, 28), ARCH_ZOO["dense784"], np.random.default_rng(1), tech=tech)
            net.active[:] = ck["active"]; net.log_w[:] = ck["log_w"]; net.log_l[:] = ck["log_l"]
            net.refresh_wire_parasitics()
            rn = CudaConvRunner(net)
            r = rn.eval_batch(x20, y20, pvt, pvt_seed=1, pvt_scale=0.0, use_wires=False)
            d_ns = float(r["delay_ns"][0])
            e_pj = float(r["energy_fJ"][0]) / 1e3
            rn.close()
            print(f"  k_slew={k_slew:4.2f} (dscale=1.0): D={d_ns:6.3f}ns ({d_ns/sp['spice_t95_mean_ns']:.2f}x mean, {d_ns/sp['spice_t95_max_ns']:.2f}x max) | E={e_pj:7.2f}pJ ({e_pj/sp['spice_e_tran_mean_pJ']:.2f}x)", flush=True)

    print("\n=== [3] 5-LAYER LENET CROSS-CHECK (REAL WAVE-17 CHECKPOINTS VS REAL NGSPICE 5-LAYER T95) ===", flush=True)
    lenet_checks = [
        ("asap7_v070_ew30", "asap7", 0.70, "lenet16_64", "sim/bsim_luts/bsim_lut_v2_bank_asap7_rvt.npz", "results/runpod_wave17/w17_asap7_s1_v070_ew30_dw30.npz"),
        ("asap7_ew04_v055", "asap7", 0.55, "lenet16_96", "sim/bsim_luts/bsim_lut_v2_bank_asap7_rvt.npz", "results/runpod_wave17/w17_asap7_s1_ew04_dw04.npz"),
        ("ptm65_ew04", "ptm65", 1.15, "lenet16_64", "sim/bsim_luts/bsim_lut_v2_bank_ptm65.npz", "results/runpod_wave17/w17_ptm65_s1_ew04_dw04.npz"),
        ("ptm65_ew65", "ptm65", 1.15, "lenet16_64", "sim/bsim_luts/bsim_lut_v2_bank_ptm65.npz", "results/runpod_wave17/w17_ptm65_s1_ew65_dw20.npz"),
        ("sky130_ew10", "sky130", 1.65, "lenet16_64", "sim/bsim_luts/bsim_lut_v2_bank_sky130_lvt.npz", "results/runpod_wave17/w17_sky130_s1_ew10_dw10.npz"),
        ("sky130_ew48", "sky130", 1.65, "lenet16_64", "sim/bsim_luts/bsim_lut_v2_bank_sky130_lvt.npz", "results/runpod_wave17/w17_sky130_s1_ew48_dw48.npz"),
    ]
    for ltag, pdk, vdd, arch, bank, ck_p in lenet_checks:
        tech = get_pdk(pdk, vdd_nom=vdd)
        ck = np.load(ck_p)
        sp_wc = float(sp_l5[ltag]["spice_5layer_wc_sum_ns"])
        tk = 300.15
        pvt = PVTSample(np.array([tk]), np.array([vdd]), np.array([K_B*tk/Q_E]), np.zeros(1), np.zeros(1), np.zeros(1), np.zeros(1), np.zeros((1,1)), np.zeros((1,1)), np.ones(1), np.ones(1), corner_names=("tt",))
        print(f"--- {ltag:16s} (ngspice 5-layer WC sum = {sp_wc:.2f} ns) ---", flush=True)
        for k_slew in (0.0, 0.8, 1.0, 1.25, 1.5, 2.0):
            set_bsim_lut(bank, sigma_sim_v=0.0, t_settle_mult=3.0, k_slew=k_slew, delay_scale=1.0)
            net = CudaConvNet.create(f"l5_{ltag}", (1, 28, 28), ARCH_ZOO[arch], np.random.default_rng(1), tech=tech)
            net.active[:] = ck["active"]; net.log_w[:] = ck["log_w"]; net.log_l[:] = ck["log_l"]
            net.refresh_wire_parasitics()
            rn = CudaConvRunner(net)
            r = rn.eval_batch(x20, y20, pvt, pvt_seed=1, pvt_scale=0.0, use_wires=True)
            d_ns = float(r["delay_ns"][0])
            e_nj = float(r["energy_fJ"][0]) / 1e6
            p_mw = float(r["power_uW"][0]) / 1e3
            rn.close()
            print(f"  k_slew={k_slew:4.2f}: D={d_ns:6.2f}ns ({d_ns/sp_wc:.2f}x SPICE WC) | P={p_mw:7.1f}mW | E={e_nj:7.2f}nJ", flush=True)


if __name__ == "__main__":
    main()
