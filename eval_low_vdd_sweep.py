#!/usr/bin/env python3
"""Zero-retraining Low-Vdd supply-voltage scaling sweep on trained analog CMOS checkpoints.

Sweeps Vdd from nominal down into near-threshold / deep subthreshold on ASAP7 (7nm) & PTM65 (65nm),
measuring exact EKV + 2D wire R/C + Elmore settling energy (nJ), latency (ns), TT@27C accuracy,
and 5-PVT unseen die accuracy (zero per-die calibration, zero backprop, zero ADCs!).
"""
from __future__ import annotations

import numpy as np
from sim.cuda_conv_sim import CudaConvNet, CudaConvRunner
from sim.ekv import get_pdk, sample_pvt
from tasks.mnist import load_mnist
from run_sota_mnist import ARCH_ZOO, _make_anchor_pvt


def sweep_ckpt(path: str, vdds: list[float], x_te: np.ndarray, y_te: np.ndarray, n_pvt: int = 5) -> None:
    ck = np.load(path, allow_pickle=True)
    pdk = str(ck["pdk"])
    arch = str(ck["arch"])
    vdd_orig = float(ck["vdd_nom"])
    print(f"\n=== LOW-VDD SWEEP: {path} ({pdk}/{arch}, trained Vdd={vdd_orig:.2f}V) ===", flush=True)
    for vdd in vdds:
        tech = get_pdk(pdk, vdd_nom=vdd)
        net = CudaConvNet.create(arch, (1, 28, 28), ARCH_ZOO[arch], np.random.default_rng(0), tech=tech)
        net.active[:] = ck["active"]
        net.log_w[:] = ck["log_w"]
        net.log_l[:] = ck["log_l"]
        net.refresh_wire_parasitics()
        runner = CudaConvRunner(net)
        n_l = len(net.descs)

        pvt_tt = _make_anchor_pvt(tech, 0.0, 0.0, 27.0, 1.0)
        V_tt = np.empty((len(x_te), 10), dtype=np.float32)
        for s0 in range(0, len(x_te), 500):
            s1 = min(len(x_te), s0 + 500)
            V_tt[s0:s1] = runner.extract_layer_features(n_l, x_te[s0:s1], pvt_tt, pvt_seed=777, pvt_scale=0.0, use_wires=True)[0] / np.float32(vdd)
        acc_tt = 100.0 * float(np.mean(np.argmax(V_tt, axis=1) == y_te))
        o_tt = runner.eval_batch(x_te[:500], y_te[:500], pvt_tt, pvt_seed=777, pvt_scale=0.0, use_wires=True)
        e_tt = float(o_tt["energy_fJ"][0]) / 1e6
        d_tt = float(o_tt["delay_ns"][0])
        c_tt = 100.0 * float(o_tt["conv"][0])

        pvt_rng = np.random.default_rng(777777)
        ap = []
        ep, dp, cp = 0.0, 0.0, 0.0
        for di in range(n_pvt):
            pvt = sample_pvt(pvt_rng, 1, 1, tech)
            pseed = 900001 + di * 1009
            Vp = np.empty((len(x_te), 10), dtype=np.float32)
            for s0 in range(0, len(x_te), 500):
                s1 = min(len(x_te), s0 + 500)
                Vp[s0:s1] = runner.extract_layer_features(n_l, x_te[s0:s1], pvt, pvt_seed=pseed, pvt_scale=1.0, use_wires=True)[0] / np.float32(vdd)
            ap.append(100.0 * float(np.mean(np.argmax(Vp, axis=1) == y_te)))
            op = runner.eval_batch(x_te[:500], y_te[:500], pvt, pvt_seed=pseed, pvt_scale=1.0, use_wires=True)
            ep += float(op["energy_fJ"][0]) / 1e6
            dp += float(op["delay_ns"][0])
            cp += 100.0 * float(op["conv"][0])
        runner.close()
        print(
            f"  Vdd={vdd:.2f}V | TT={acc_tt:5.2f}% | E={e_tt:7.2f} nJ | D={d_tt:7.1f} ns | conv={c_tt:5.1f}% | "
            f"5-PVT={np.mean(ap):5.2f}% (W={min(ap):5.2f}%, E={ep/n_pvt:7.2f} nJ, D={dp/n_pvt:7.1f} ns, conv={cp/n_pvt:5.1f}%)",
            flush=True,
        )


def main() -> None:
    ds = load_mnist(28)
    sweep_ckpt("results/runpod_wave13/w13_asap7_lenet16_96.npz", [0.70, 0.55, 0.45, 0.40, 0.35, 0.30], ds.x_test, ds.y_test, n_pvt=5)
    sweep_ckpt("results/runpod_wave10/w10_asap7_boost1_k3.npz", [0.70, 0.55, 0.45, 0.40, 0.35], ds.x_test, ds.y_test, n_pvt=5)
    sweep_ckpt("results/runpod_wave10/w10_asap7_boost1_k5.npz", [0.70, 0.55, 0.45, 0.40, 0.35], ds.x_test, ds.y_test, n_pvt=5)
    sweep_ckpt("results/runpod_wave11/w11_ptm65_lenet16_96.npz", [1.20, 0.90, 0.75, 0.65, 0.55], ds.x_test, ds.y_test, n_pvt=5)
    sweep_ckpt("results/runpod_wave11/w11_ptm65_boost1_k5.npz", [1.20, 0.90, 0.75, 0.65, 0.55], ds.x_test, ds.y_test, n_pvt=5)


if __name__ == "__main__":
    main()
