#!/usr/bin/env python3
"""Verify final universal zero-overhead LUT large-signal delay (t_settle_mult=2.996, k_slew=2.0 on XBAR, 0.0 on INV)
across all 8 real digit-to-digit ngspice benchmarks AND measure clockable T_clk (mean / P95 / max across 200 images)
at TT@27C and SS@125C, 0.90 Vdd!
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


def mk_pvt(vdd: float, temp_c: float, proc: str) -> PVTSample:
    tk = temp_c + 273.15
    return PVTSample(
        np.array([tk]), np.array([vdd]), np.array([K_B * tk / Q_E]),
        np.zeros(1), np.zeros(1), np.zeros(1), np.zeros(1),
        np.zeros((1, 1)), np.zeros((1, 1)), np.ones(1), np.ones(1), corner_names=(proc,),
    )


def main() -> None:
    ds = load_mnist(28)
    x200, y200 = ds.x_test[:200].astype(np.float32), ds.y_test[:200].astype(np.int64)
    x20, y20 = x200[:20], y200[:20]
    x11, y11 = x200[:11], y200[:11]
    sp_small = json.loads(Path("spice_verify/v2_pd_diag/v2_spice_pd_ref.json").read_text())
    sp_l5 = json.loads(Path("spice_verify/lenet5_inv_plus_xbar_d2d.json").read_text())

    lib = _get_lib()
    lib.cuda_conv_get_tau_layers.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_float)]
    lib.cuda_conv_get_tau_layers.restype = None

    SMALL = [
        ("asap7",  0.70, "sim/bsim_luts/bsim_lut_v2_bank_asap7_rvt.npz", "results/wave16_small/w16_asap7_dense784_sp05.npz"),
        ("ptm65",  1.15, "sim/bsim_luts/bsim_lut_v2_bank_ptm65.npz",     "results/wave16_small/w16_ptm65_dense784_sp05.npz"),
        ("sky130", 1.80, "sim/bsim_luts/bsim_lut_v2_bank_sky130_lvt.npz","results/wave16_small/w16_sky130_dense784_sp05.npz"),
    ]
    L5 = [
        ("asap7_v070_ew30", "asap7",  0.70, "sim/bsim_luts/bsim_lut_v2_bank_asap7_rvt.npz", "results/runpod_wave17/w17_asap7_s1_v070_ew30_dw30.npz"),
        ("ptm65_ew04",      "ptm65",  1.15, "sim/bsim_luts/bsim_lut_v2_bank_ptm65.npz",     "results/runpod_wave17/w17_ptm65_s1_ew04_dw04.npz"),
        ("ptm65_ew65",      "ptm65",  1.15, "sim/bsim_luts/bsim_lut_v2_bank_ptm65.npz",     "results/runpod_wave17/w17_ptm65_s1_ew65_dw20.npz"),
        ("sky130_ew10",     "sky130", 1.65, "sim/bsim_luts/bsim_lut_v2_bank_sky130_lvt.npz","results/runpod_wave17/w17_sky130_s1_ew10_dw10.npz"),
        ("sky130_ew48",     "sky130", 1.65, "sim/bsim_luts/bsim_lut_v2_bank_sky130_lvt.npz","results/runpod_wave17/w17_sky130_s1_ew48_dw48.npz"),
    ]

    print("=== [1] SMALL MODELS (dense784_sp05) | UNIVERSAL ln(20)=2.996, k_slew=2.0 (XBAR) ===", flush=True)
    for pdk, vdd, bank, ckpt in SMALL:
        tech = get_pdk(pdk, vdd_nom=vdd)
        ck = np.load(ckpt)
        set_bsim_lut(bank, sigma_sim_v=0.0, t_settle_mult=2.995732, k_slew=2.0, delay_scale=1.0)
        net = CudaConvNet.create(f"s_{pdk}", (1, 28, 28), ARCH_ZOO["dense784"], np.random.default_rng(1), tech=tech)
        net.active[:] = ck["active"]; net.log_w[:] = ck["log_w"]; net.log_l[:] = ck["log_l"]
        net.refresh_wire_parasitics()
        rn = CudaConvRunner(net)
        r6 = rn.eval_batch(x20[:6], y20[:6], mk_pvt(vdd, 27.0, "tt"), use_wires=False, pvt_seed=0, pvt_scale=0.0)
        tau6 = np.zeros((2, 6), dtype=np.float32)
        lib.cuda_conv_get_tau_layers(rn.handle, 2, 6, tau6.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        d5_inv = float(tau6[0, 1:].mean() * 1e9)
        d5_xb = float(tau6[1, 1:].mean() * 1e9)
        d5 = d5_inv + d5_xb
        r20 = rn.eval_batch(x20, y20, mk_pvt(vdd, 27.0, "tt"), use_wires=False, pvt_seed=0, pvt_scale=0.0)
        rn.close()
        sp = sp_small[pdk]
        d20 = float(r20["delay_ns"][0])
        p_mw = float(r6["power_uW"][0]) / 1e3
        e5 = p_mw * d5
        print(
            f"  {pdk:6s} | D_sp={sp['spice_t95_mean_ns']:5.2f}ns | GPU_5={d5:5.2f}ns (I={d5_inv:5.2f} X={d5_xb:4.2f} | {d5/sp['spice_t95_mean_ns']:.2f}x) "
            f"GPU_20={d20:5.2f}ns ({d20/sp['spice_t95_mean_ns']:.2f}x) | E_sp={sp['spice_e_tran_mean_pJ']:6.1f}pJ GPU={e5:6.1f}pJ ({e5/sp['spice_e_tran_mean_pJ']:.2f}x)",
            flush=True,
        )

    print("\n=== [2] 5-LAYER LeNet (INV=pure ln20, XBAR=hyperbolic k_slew=2.0) + CLOCKABLE T_clk (200 imgs, TT vs SS@125C) ===", flush=True)
    for tag, pdk, vdd, bank, ckpt in L5:
        tech = get_pdk(pdk, vdd_nom=vdd)
        ck = np.load(ckpt)
        set_bsim_lut(bank, sigma_sim_v=0.0, t_settle_mult=2.995732, k_slew=2.0, delay_scale=1.0)
        net = CudaConvNet.create(tag, (1, 28, 28), ARCH_ZOO["lenet16_64"], np.random.default_rng(1), tech=tech)
        net.active[:] = ck["active"]; net.log_w[:] = ck["log_w"]; net.log_l[:] = ck["log_l"]
        net.refresh_wire_parasitics()
        rn = CudaConvRunner(net)

        rn.eval_batch(x11, y11, mk_pvt(vdd, 27.0, "tt"), use_wires=True, pvt_seed=0, pvt_scale=0.0)
        tau11 = np.zeros((10, 11), dtype=np.float32)
        lib.cuda_conv_get_tau_layers(rn.handle, 10, 11, tau11.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        inv11 = float(tau11[0::2, 1:].sum(axis=0).mean() * 1e9)
        xbar11 = float(tau11[1::2, 1:].sum(axis=0).mean() * 1e9)

        # 200-image distribution at TT@27C and SS@125C, 0.90Vdd!
        r_tt = rn.eval_batch(x200, y200, mk_pvt(vdd, 27.0, "tt"), use_wires=True, pvt_seed=0, pvt_scale=0.0)
        tau_tt = np.zeros((10, 200), dtype=np.float32)
        lib.cuda_conv_get_tau_layers(rn.handle, 10, 200, tau_tt.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        d_tt = tau_tt.sum(axis=0) * 1e9

        r_ss = rn.eval_batch(x200, y200, mk_pvt(vdd * 0.90, 125.0, "ss"), use_wires=True, pvt_seed=0, pvt_scale=0.0)
        tau_ss = np.zeros((10, 200), dtype=np.float32)
        lib.cuda_conv_get_tau_layers(rn.handle, 10, 200, tau_ss.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        d_ss = tau_ss.sum(axis=0) * 1e9
        rn.close()

        sp = sp_l5[tag]
        print(
            f"  {tag:15s} | SPICE_10={sp['total_spice_inv_plus_xbar_mean_ns']:5.2f}ns (max={sp['total_spice_inv_plus_xbar_max_ns']:5.2f}) | "
            f"GPU_10={inv11+xbar11:5.2f}ns (I={inv11:5.2f} X={xbar11:5.2f}) | "
            f"TT200: mean={d_tt.mean():5.1f} P95={np.percentile(d_tt,95):5.1f} max={d_tt.max():5.1f}ns | "
            f"SS125: mean={d_ss.mean():5.1f} P95={np.percentile(d_ss,95):5.1f} max={d_ss.max():5.1f}ns",
            flush=True,
        )


if __name__ == "__main__":
    main()
