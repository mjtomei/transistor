#!/usr/bin/env python3
"""Benchmark exact GPU throughput + print per-layer INV and XBAR breakdown of our zero-parameter v2 delay model!"""
from __future__ import annotations

import ctypes, time, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sim.cuda_conv_sim import CudaConvNet, CudaConvRunner, set_bsim_lut, _get_lib
from sim.ekv import get_pdk, PVTSample, K_B, Q_E
from run_sota_mnist import ARCH_ZOO
from tasks.mnist import load_mnist


def main() -> None:
    ds = load_mnist(28)
    x140 = ds.x_test[:140].astype(np.float32)
    y140 = ds.y_test[:140].astype(np.int64)
    x11, y11 = x140[:11], y140[:11]
    lib = _get_lib()
    lib.cuda_conv_get_tau_layers.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_float)]
    lib.cuda_conv_get_tau_layers.restype = None

    # 1. Speed benchmark on lenet16_64
    tech = get_pdk("asap7", vdd_nom=0.70)
    ck = np.load("results/runpod_wave17/w17_asap7_s1_v070_ew30_dw30.npz")
    set_bsim_lut("sim/bsim_luts/bsim_lut_v2_bank_asap7_rvt.npz", sigma_sim_v=3e-3, t_settle_mult=2.995732, k_slew=2.0, delay_scale=1.0)
    net = CudaConvNet.create("spd", (1, 28, 28), ARCH_ZOO["lenet16_64"], np.random.default_rng(1), tech=tech)
    net.active[:] = ck["active"]; net.log_w[:] = ck["log_w"]; net.log_l[:] = ck["log_l"]
    net.refresh_wire_parasitics()
    tk = np.full(4, 300.15)
    pvt4 = PVTSample(tk, np.full(4, 0.70), K_B*tk/Q_E, np.zeros(4), np.zeros(4), np.zeros(4), np.zeros(4),
                     np.zeros((4,1)), np.zeros((4,1)), np.ones(4), np.ones(4), corner_names=("tt","ff","ss","fs"))
    rn = CudaConvRunner(net)
    rn.eval_batch(x140, y140, pvt4, use_wires=True, pvt_seed=1, pvt_scale=1.0)
    t0 = time.perf_counter()
    for i in range(5):
        rn.eval_batch(x140, y140, pvt4, use_wires=True, pvt_seed=i+1, pvt_scale=1.0)
    dt_p1 = (time.perf_counter() - t0) / 5.0 * 1e3
    t0 = time.perf_counter()
    rn.eval_batch(x140[:80], y140[:80], pvt4, n_pert_pairs=32, es_sigma=0.02, es_seed=1, use_wires=True, pvt_seed=1, pvt_scale=1.0)
    dt_p64 = (time.perf_counter() - t0) * 1e3
    rn.close()
    print(f"GPU SPEED (RTX 3080, lenet16_64): P=1 K=4 B=140 -> {dt_p1:.1f} ms | P=64 K=4 B=80 -> {dt_p64:.1f} ms", flush=True)

    # 2. Per-layer INV & XBAR breakdown across the 3 headline checkpoints
    LNAMES = ["Conv1", "Pool1", "Conv2", "Pool2", "Readout"]
    for tag, pdk, vdd, bank, ckpt in [
        ("asap7_v070_ew30", "asap7",  0.70, "sim/bsim_luts/bsim_lut_v2_bank_asap7_rvt.npz", "results/runpod_wave17/w17_asap7_s1_v070_ew30_dw30.npz"),
        ("ptm65_ew04",      "ptm65",  1.15, "sim/bsim_luts/bsim_lut_v2_bank_ptm65.npz",     "results/runpod_wave17/w17_ptm65_s1_ew04_dw04.npz"),
        ("sky130_ew10",     "sky130", 1.65, "sim/bsim_luts/bsim_lut_v2_bank_sky130_lvt.npz","results/runpod_wave17/w17_sky130_s1_ew10_dw10.npz"),
    ]:
        tech = get_pdk(pdk, vdd_nom=vdd)
        ck = np.load(ckpt)
        set_bsim_lut(bank, sigma_sim_v=0.0, t_settle_mult=2.995732, k_slew=2.0, delay_scale=1.0)
        net = CudaConvNet.create(tag, (1, 28, 28), ARCH_ZOO["lenet16_64"], np.random.default_rng(1), tech=tech)
        net.active[:] = ck["active"]; net.log_w[:] = ck["log_w"]; net.log_l[:] = ck["log_l"]
        net.refresh_wire_parasitics()
        tk1 = np.array([300.15])
        pvt1 = PVTSample(tk1, np.array([vdd]), K_B*tk1/Q_E, np.zeros(1), np.zeros(1), np.zeros(1), np.zeros(1),
                         np.zeros((1,1)), np.zeros((1,1)), np.ones(1), np.ones(1), corner_names=("tt",))
        rn = CudaConvRunner(net)
        rn.eval_batch(x11, y11, pvt1, use_wires=True, pvt_seed=0, pvt_scale=0.0)
        tau = np.zeros((10, 11), dtype=np.float32)
        lib.cuda_conv_get_tau_layers(rn.handle, 10, 11, tau.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        tau_ns = tau * 1e9
        rn.close()
        print(f"\n=== [{tag}] PER-LAYER ZERO-PARAM GPU DELAY ===")
        for li in range(5):
            print(f"  {LNAMES[li]:8s} | INV={tau_ns[2*li,1:].mean():6.2f}ns (max {tau_ns[2*li,1:].max():6.2f}) | XBAR={tau_ns[2*li+1,1:].mean():6.2f}ns (max {tau_ns[2*li+1,1:].max():6.2f})")


if __name__ == "__main__":
    main()
