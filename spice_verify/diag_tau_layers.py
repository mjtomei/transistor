#!/usr/bin/env python3
"""Dump exact per-layer tau (inv0, xbar0, ..., inv4, xbar4) from CudaConvRunner on x11
to pinpoint EXACTLY which layers cause the 4.7x-7.5x overestimate vs real 5-layer digit-to-digit ngspice!
"""
from __future__ import annotations
import ctypes, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sim.cuda_conv_sim import CudaConvNet, CudaConvRunner, set_bsim_lut, _get_lib
from sim.ekv import get_pdk, PVTSample, K_B, Q_E
from run_sota_mnist import ARCH_ZOO
from tasks.mnist import load_mnist

CASES = [
    ("asap7_v070_ew30", "asap7", 0.70, "lenet16_64", "sim/bsim_luts/bsim_lut_v2_bank_asap7_rvt.npz", "results/runpod_wave17/w17_asap7_s1_v070_ew30_dw30.npz"),
    ("ptm65_ew04",      "ptm65", 1.15, "lenet16_64", "sim/bsim_luts/bsim_lut_v2_bank_ptm65.npz",     "results/runpod_wave17/w17_ptm65_s1_ew04_dw04.npz"),
    ("ptm65_ew65",      "ptm65", 1.15, "lenet16_64", "sim/bsim_luts/bsim_lut_v2_bank_ptm65.npz",     "results/runpod_wave17/w17_ptm65_s1_ew65_dw20.npz"),
    ("sky130_ew10",     "sky130", 1.65, "lenet16_64", "sim/bsim_luts/bsim_lut_v2_bank_sky130_lvt.npz","results/runpod_wave17/w17_sky130_s1_ew10_dw10.npz"),
    ("sky130_ew48",     "sky130", 1.65, "lenet16_64", "sim/bsim_luts/bsim_lut_v2_bank_sky130_lvt.npz","results/runpod_wave17/w17_sky130_s1_ew48_dw48.npz"),
]
LNAMES = ["Conv1", "Pool1", "Conv2", "Pool2", "Readout"]


def main() -> None:
    ds = load_mnist(28)
    x11 = ds.x_test[:11].astype(np.float32)
    y11 = ds.y_test[:11].astype(np.int64)
    lib = _get_lib()
    lib.cuda_conv_get_tau_layers.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_float)]
    lib.cuda_conv_get_tau_layers.restype = None

    for tag, pdk, vdd, arch, bank, ckpt in CASES:
        tech = get_pdk(pdk, vdd_nom=vdd)
        ck = np.load(ckpt)
        net = CudaConvNet.create(tag, (1, 28, 28), ARCH_ZOO[arch], np.random.default_rng(1), tech=tech)
        net.active[:] = ck["active"]; net.log_w[:] = ck["log_w"]; net.log_l[:] = ck["log_l"]
        set_bsim_lut(bank, sigma_sim_v=0.0, t_settle_mult=3.0, k_slew=0.0, delay_scale=1.0)
        net.refresh_wire_parasitics()
        tk = 300.15
        pvt = PVTSample(np.array([tk]), np.array([vdd]), np.array([K_B*tk/Q_E]),
                        np.zeros(1), np.zeros(1), np.zeros(1), np.zeros(1),
                        np.zeros((1,1)), np.zeros((1,1)), np.ones(1), np.ones(1), corner_names=("tt",))
        rn = CudaConvRunner(net)
        r = rn.eval_batch(x11, y11, pvt, use_wires=True, pvt_seed=0, pvt_scale=0.0)
        tau = np.zeros((10, 11), dtype=np.float32)
        lib.cuda_conv_get_tau_layers(rn.handle, 10, 11, tau.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        tau_ns = tau * 1e9
        tot_per_img = tau_ns.sum(axis=0)
        print(f"\n=== [{tag}] TOTAL D_sim(m=3.0): mean={tot_per_img[1:].mean():.2f}ns max={tot_per_img[1:].max():.2f}ns ===")
        for li in range(5):
            ti = tau_ns[2*li, 1:]
            tx = tau_ns[2*li+1, 1:]
            print(f"  {LNAMES[li]:8s} | INV: mean={ti.mean():6.2f}ns (max={ti.max():6.2f}ns) | XBAR: mean={tx.mean():6.2f}ns (max={tx.max():6.2f}ns) | SUM={ti.mean()+tx.mean():6.2f}ns")
        rn.close()


if __name__ == "__main__":
    main()
