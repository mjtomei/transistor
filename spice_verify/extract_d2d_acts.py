#!/usr/bin/env python3
"""Extract exact 5-layer real-MNIST activations (img0..img10 -> 10 digit-to-digit transitions)
and GPU simulator delay/energy for all 5 Wave-17 LeNet checkpoints across ASAP7, PTM65, and SKY130A.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sim.cuda_conv_sim import CudaConvNet, CudaConvRunner, set_bsim_lut
from sim.ekv import get_pdk, PVTSample, K_B, Q_E
from run_sota_mnist import ARCH_ZOO
from tasks.mnist import load_mnist

CASES = [
    ("asap7_v070_ew30", "asap7", 0.70, "lenet16_64", "sim/bsim_luts/bsim_lut_v2_bank_asap7_rvt.npz", "results/runpod_wave17/w17_asap7_s1_v070_ew30_dw30.npz", 3.24),
    ("ptm65_ew04",      "ptm65", 1.15, "lenet16_64", "sim/bsim_luts/bsim_lut_v2_bank_ptm65.npz",     "results/runpod_wave17/w17_ptm65_s1_ew04_dw04.npz",      4.16),
    ("ptm65_ew65",      "ptm65", 1.15, "lenet16_64", "sim/bsim_luts/bsim_lut_v2_bank_ptm65.npz",     "results/runpod_wave17/w17_ptm65_s1_ew65_dw20.npz",      4.16),
    ("sky130_ew10",     "sky130", 1.65, "lenet16_64", "sim/bsim_luts/bsim_lut_v2_bank_sky130_lvt.npz","results/runpod_wave17/w17_sky130_s1_ew10_dw10.npz",     5.12),
    ("sky130_ew48",     "sky130", 1.65, "lenet16_64", "sim/bsim_luts/bsim_lut_v2_bank_sky130_lvt.npz","results/runpod_wave17/w17_sky130_s1_ew48_dw48.npz",     5.12),
]


def main() -> None:
    ds = load_mnist(28)
    n_seq = 11  # img0 -> img1 -> ... -> img10 = 10 real digit-to-digit transitions!
    x11 = ds.x_test[:n_seq].astype(np.float32)
    y11 = ds.y_test[:n_seq].astype(np.int64)
    print(f"MNIST test[:{n_seq}] labels: {y11.tolist()}", flush=True)

    out_npz: dict[str, np.ndarray] = {"x11": x11, "y11": y11}
    meta: dict[str, dict] = {}

    for tag, pdk, vdd, arch, bank, ckpt, tmult_cal in CASES:
        tech = get_pdk(pdk, vdd_nom=vdd)
        ck = np.load(ckpt)
        net = CudaConvNet.create(tag, (1, 28, 28), ARCH_ZOO[arch], np.random.default_rng(1), tech=tech)
        net.active[:] = ck["active"]
        net.log_w[:] = ck["log_w"]
        net.log_l[:] = ck["log_l"]

        tk = 300.15
        pvt = PVTSample(
            np.array([tk]), np.array([vdd]), np.array([K_B * tk / Q_E]),
            np.zeros(1), np.zeros(1), np.zeros(1), np.zeros(1),
            np.zeros((1, 1)), np.zeros((1, 1)), np.ones(1), np.ones(1), corner_names=("tt",),
        )

        set_bsim_lut(bank, sigma_sim_v=0.0, t_settle_mult=3.0, k_slew=0.0, delay_scale=1.0)
        net.refresh_wire_parasitics()
        rn = CudaConvRunner(net)

        # Extract exact normalized layer outputs after each of the 5 layers on x11
        for sl in range(1, len(net.descs) + 1):
            feats = rn.extract_layer_features(sl, x11, pvt, pvt_seed=0, pvt_scale=0.0, use_wires=True)[0]  # (11, D)
            out_npz[f"{tag}_L{sl}"] = feats.astype(np.float32)

        r3_11 = rn.eval_batch(x11, y11, pvt, use_wires=True, pvt_seed=0, pvt_scale=0.0)
        r3_200 = rn.eval_batch(ds.x_test[:200], ds.y_test[:200], pvt, use_wires=True, pvt_seed=0, pvt_scale=0.0)
        d3_per_img = [
            float(rn.eval_batch(x11[s:s+1], y11[s:s+1], pvt, use_wires=True, pvt_seed=0, pvt_scale=0.0)["delay_ns"][0])
            for s in range(1, n_seq)
        ]

        set_bsim_lut(bank, sigma_sim_v=0.0, t_settle_mult=tmult_cal, k_slew=0.0, delay_scale=1.0)
        rc_11 = rn.eval_batch(x11, y11, pvt, use_wires=True, pvt_seed=0, pvt_scale=0.0)
        rc_200 = rn.eval_batch(ds.x_test[:200], ds.y_test[:200], pvt, use_wires=True, pvt_seed=0, pvt_scale=0.0)
        dc_per_img = [
            float(rn.eval_batch(x11[s:s+1], y11[s:s+1], pvt, use_wires=True, pvt_seed=0, pvt_scale=0.0)["delay_ns"][0])
            for s in range(1, n_seq)
        ]
        rn.close()

        meta[tag] = {
            "pdk": pdk, "vdd": vdd, "arch": arch, "tmult_cal": tmult_cal,
            "d_sim_m3_11img_ns": float(r3_11["delay_ns"][0]),
            "d_sim_m3_200img_ns": float(r3_200["delay_ns"][0]),
            "d_sim_m3_per_img_ns": d3_per_img,
            "d_sim_cal_11img_ns": float(rc_11["delay_ns"][0]),
            "d_sim_cal_200img_ns": float(rc_200["delay_ns"][0]),
            "d_sim_cal_per_img_ns": dc_per_img,
            "p_sim_200img_mW": float(rc_200["power_uW"][0]) / 1e3,
            "e_sim_cal_200img_nJ": float(rc_200["energy_fJ"][0]) / 1e6,
            "acc_200img": float(rc_200["acc"][0]),
        }
        print(
            f"[{tag:16s}] D_sim(m=3.0): 11img={meta[tag]['d_sim_m3_11img_ns']:.2f}ns 200img={meta[tag]['d_sim_m3_200img_ns']:.2f}ns | "
            f"D_sim(cal={tmult_cal}): 11img={meta[tag]['d_sim_cal_11img_ns']:.2f}ns 200img={meta[tag]['d_sim_cal_200img_ns']:.2f}ns | "
            f"P={meta[tag]['p_sim_200img_mW']:.1f}mW E={meta[tag]['e_sim_cal_200img_nJ']:.2f}nJ acc={meta[tag]['acc_200img']*100:.1f}%",
            flush=True,
        )

    np.savez_compressed("spice_verify/lenet5_d2d_acts.npz", **out_npz)
    Path("spice_verify/lenet5_d2d_sim_meta.json").write_text(json.dumps(meta, indent=2))
    print("Saved spice_verify/lenet5_d2d_acts.npz & spice_verify/lenet5_d2d_sim_meta.json", flush=True)


if __name__ == "__main__":
    main()
