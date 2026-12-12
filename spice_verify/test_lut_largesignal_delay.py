#!/usr/bin/env python3
"""Benchmark zero-overhead LUT large-signal hyperbolic settling integral (universal ln(20)=2.996, ZERO per-node fudge!)
against ALL 8 real digit-to-digit ngspice benchmarks:
  - 3x dense784_sp05 (ASAP7 0.70V, PTM65 1.15V, SKY130A 1.80V)
  - 5x 5-layer LeNet (ASAP7 0.70V, PTM65 1.15V ew04/ew65, SKY130A 1.65V ew10/ew48)
"""
from __future__ import annotations

import ctypes
import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sim.cuda_conv_sim import CudaConvNet, CudaConvRunner, set_bsim_lut, _get_lib
from sim.ekv import get_pdk, PVTSample, K_B, Q_E
from run_sota_mnist import ARCH_ZOO
from tasks.mnist import load_mnist


def main() -> None:
    ds = load_mnist(28)
    x20, y20 = ds.x_test[:20].astype(np.float32), ds.y_test[:20].astype(np.int64)
    x11, y11 = ds.x_test[:11].astype(np.float32), ds.y_test[:11].astype(np.int64)
    sp_small = json.loads(Path("spice_verify/v2_pd_diag/v2_spice_pd_ref.json").read_text())
    sp_l5 = json.loads(Path("spice_verify/lenet5_inv_plus_xbar_d2d.json").read_text())

    lib = _get_lib()
    lib.cuda_conv_get_tau_layers.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_float)]
    lib.cuda_conv_get_tau_layers.restype = None

    SMALL_CASES = [
        ("asap7",  0.70, "sim/bsim_luts/bsim_lut_v2_bank_asap7_rvt.npz", "results/wave16_small/w16_asap7_dense784_sp05.npz"),
        ("ptm65",  1.15, "sim/bsim_luts/bsim_lut_v2_bank_ptm65.npz",     "results/wave16_small/w16_ptm65_dense784_sp05.npz"),
        ("sky130", 1.80, "sim/bsim_luts/bsim_lut_v2_bank_sky130_lvt.npz","results/wave16_small/w16_sky130_dense784_sp05.npz"),
    ]
    L5_CASES = [
        ("asap7_v070_ew30", "asap7",  0.70, "sim/bsim_luts/bsim_lut_v2_bank_asap7_rvt.npz", "results/runpod_wave17/w17_asap7_s1_v070_ew30_dw30.npz"),
        ("ptm65_ew04",      "ptm65",  1.15, "sim/bsim_luts/bsim_lut_v2_bank_ptm65.npz",     "results/runpod_wave17/w17_ptm65_s1_ew04_dw04.npz"),
        ("ptm65_ew65",      "ptm65",  1.15, "sim/bsim_luts/bsim_lut_v2_bank_ptm65.npz",     "results/runpod_wave17/w17_ptm65_s1_ew65_dw20.npz"),
        ("sky130_ew10",     "sky130", 1.65, "sim/bsim_luts/bsim_lut_v2_bank_sky130_lvt.npz","results/runpod_wave17/w17_sky130_s1_ew10_dw10.npz"),
        ("sky130_ew48",     "sky130", 1.65, "sim/bsim_luts/bsim_lut_v2_bank_sky130_lvt.npz","results/runpod_wave17/w17_sky130_s1_ew48_dw48.npz"),
    ]

    for ks in [0.0, 1.0, 1.5, 2.0, 2.5]:
        print(f"\n================ [UNIVERSAL ln(20)=2.996 | k_slew = {ks:.1f}] ================", flush=True)
        for pdk, vdd, bank, ckpt in SMALL_CASES:
            tech = get_pdk(pdk, vdd_nom=vdd)
            ck = np.load(ckpt)
            set_bsim_lut(bank, sigma_sim_v=0.0, t_settle_mult=2.995732, k_slew=ks, delay_scale=1.0)
            net = CudaConvNet.create(f"s_{pdk}", (1, 28, 28), ARCH_ZOO["dense784"], np.random.default_rng(1), tech=tech)
            net.active[:] = ck["active"]; net.log_w[:] = ck["log_w"]; net.log_l[:] = ck["log_l"]
            net.refresh_wire_parasitics()
            tk = 300.15
            pvt = PVTSample(np.array([tk]), np.array([vdd]), np.array([K_B*tk/Q_E]),
                            np.zeros(1), np.zeros(1), np.zeros(1), np.zeros(1),
                            np.zeros((1,1)), np.zeros((1,1)), np.ones(1), np.ones(1), corner_names=("tt",))
            rn = CudaConvRunner(net)
            r5 = rn.eval_batch(x20[1:6], y20[1:6], pvt, use_wires=True, pvt_seed=0, pvt_scale=0.0)
            r20 = rn.eval_batch(x20, y20, pvt, use_wires=True, pvt_seed=0, pvt_scale=0.0)
            tau = np.zeros((2, 5), dtype=np.float32)
            # Re-run 5 to read per-image max
            rn.eval_batch(x20[1:6], y20[1:6], pvt, use_wires=True, pvt_seed=0, pvt_scale=0.0)
            lib.cuda_conv_get_tau_layers(rn.handle, 2, 5, tau.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
            d_max5 = float((tau.sum(axis=0) * 1e9).max())
            rn.close()
            sp = sp_small[pdk]
            d5, d20 = float(r5["delay_ns"][0]), float(r20["delay_ns"][0])
            e5 = float(r5["energy_fJ"][0]) / 1e3
            print(
                f"  [SMALL {pdk:6s}] D_sp={sp['spice_t95_mean_ns']:5.2f}ns (max={sp['spice_t95_max_ns']:5.2f}) | "
                f"GPU_5={d5:5.2f}ns ({d5/sp['spice_t95_mean_ns']:.2f}x) GPU_20={d20:5.2f}ns ({d20/sp['spice_t95_mean_ns']:.2f}x) max5={d_max5:5.2f}ns ({d_max5/sp['spice_t95_max_ns']:.2f}x) | "
                f"E_sp={sp['spice_e_tran_mean_pJ']:6.1f}pJ GPU={e5:6.1f}pJ ({e5/sp['spice_e_tran_mean_pJ']:.2f}x)",
                flush=True,
            )

        for tag, pdk, vdd, bank, ckpt in L5_CASES:
            tech = get_pdk(pdk, vdd_nom=vdd)
            ck = np.load(ckpt)
            set_bsim_lut(bank, sigma_sim_v=0.0, t_settle_mult=2.995732, k_slew=ks, delay_scale=1.0)
            net = CudaConvNet.create(tag, (1, 28, 28), ARCH_ZOO["lenet16_64"], np.random.default_rng(1), tech=tech)
            net.active[:] = ck["active"]; net.log_w[:] = ck["log_w"]; net.log_l[:] = ck["log_l"]
            net.refresh_wire_parasitics()
            tk = 300.15
            pvt = PVTSample(np.array([tk]), np.array([vdd]), np.array([K_B*tk/Q_E]),
                            np.zeros(1), np.zeros(1), np.zeros(1), np.zeros(1),
                            np.zeros((1,1)), np.zeros((1,1)), np.ones(1), np.ones(1), corner_names=("tt",))
            rn = CudaConvRunner(net)
            r11 = rn.eval_batch(x11, y11, pvt, use_wires=True, pvt_seed=0, pvt_scale=0.0)
            tau = np.zeros((10, 11), dtype=np.float32)
            lib.cuda_conv_get_tau_layers(rn.handle, 10, 11, tau.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
            inv_m = float(tau[0::2, 1:].sum(axis=0).mean() * 1e9)
            xbar_m = float(tau[1::2, 1:].sum(axis=0).mean() * 1e9)
            tot_m = inv_m + xbar_m
            tot_max = float(tau[:, 1:].sum(axis=0).max() * 1e9)
            rn.close()
            sp = sp_l5[tag]
            print(
                f"  [L5 {tag:15s}] SPICE(I+X)={sp['total_spice_inv_plus_xbar_mean_ns']:5.2f}ns (max={sp['total_spice_inv_plus_xbar_max_ns']:5.2f} | I={sp['inv_sum_mean_ns']:4.2f} X={sp['xbar_sum_mean_ns']:5.2f}) | "
                f"GPU={tot_m:5.2f}ns (I={inv_m:5.2f} X={xbar_m:5.2f}) | vs_mean={tot_m/sp['total_spice_inv_plus_xbar_mean_ns']:.2f}x vs_max={tot_m/sp['total_spice_inv_plus_xbar_max_ns']:.2f}x | X_rat={xbar_m/sp['xbar_sum_mean_ns']:.2f}x",
                flush=True,
            )


if __name__ == "__main__":
    main()
