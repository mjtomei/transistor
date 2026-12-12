#!/usr/bin/env python3
import numpy as np
from sim.cuda_conv_sim import CudaConvNet, CudaConvRunner, set_bsim_lut
from sim.ekv import get_pdk, sample_pvt, PVTSample, K_B, Q_E
from run_sota_mnist import ARCH_ZOO
from tasks.mnist import load_mnist

ds = load_mnist(28)
for pdk, vdd, bank, s2_t, s3_t in [
    ("asap7", 0.70, "sim/bsim_luts/bsim_lut_v2_bank_asap7_rvt.npz", "w17_asap7_s2_v070", "w17_asap7_s3a_res50"),
    ("ptm65", 1.15, "sim/bsim_luts/bsim_lut_v2_bank_ptm65.npz", "w17_ptm65_s2_v115", "w17_ptm65_s3a_res50"),
]:
    tech = get_pdk(pdk, vdd_nom=vdd)
    set_bsim_lut(bank, sigma_sim_v=3e-3, t_settle_mult=3.0)
    tk = 300.15
    pvt_tt = PVTSample(
        np.array([tk]), np.array([vdd]), np.array([K_B * tk / Q_E]),
        np.zeros(1), np.zeros(1), np.zeros(1), np.zeros(1),
        np.zeros((1, 1)), np.zeros((1, 1)), np.ones(1), np.ones(1),
        corner_names=("tt",),
    )
    pvt20 = sample_pvt(np.random.default_rng(12345), n_corners=20, n_devices=1, tech=tech)
    outs_tt, outs_mc = {}, {}
    for tag, arch, sd in [(s2_t, "lenet16_96", 111), (s3_t, "lenet24_160", 222)]:
        ck = np.load(f"results/runpod_wave17/{tag}.npz")
        net = CudaConvNet.create("t", (1, 28, 28), ARCH_ZOO[arch], np.random.default_rng(1), tech=tech)
        net.active[:] = ck["active"]
        net.log_w[:] = ck["log_w"]
        net.log_l[:] = ck["log_l"]
        net.refresh_wire_parasitics()
        rn = CudaConvRunner(net)
        vtt = np.concatenate([rn.extract_layer_features(5, ds.x_test[i:i + 500], pvt_tt, pvt_seed=1, pvt_scale=0.0)[0] for i in range(0, 10000, 500)], axis=0)
        vmc = np.concatenate([rn.extract_layer_features(5, ds.x_test[i:i + 500], pvt20, pvt_seed=sd, pvt_scale=1.0) for i in range(0, 10000, 500)], axis=1)
        outs_tt[tag] = vtt
        outs_mc[tag] = vmc
        rn.close()
    s2_tt = np.mean(np.argmax(outs_tt[s2_t], 1) == ds.y_test) * 100
    s3_tt = np.mean(np.argmax(outs_tt[s3_t], 1) == ds.y_test) * 100
    c_tt = np.mean(np.argmax(0.5 * (outs_tt[s2_t] + outs_tt[s3_t]), 1) == ds.y_test) * 100
    s2_mc = np.mean(np.argmax(outs_mc[s2_t], 2) == ds.y_test[None, :], 1) * 100
    c_mc = np.mean(np.argmax(0.5 * (outs_mc[s2_t] + outs_mc[s3_t]), 2) == ds.y_test[None, :], 1) * 100
    print(f"[{pdk.upper()}] TT: S2={s2_tt:.2f}% | S3A_alone={s3_tt:.2f}% | 1:1 ChargeShare(S2+S3A)={c_tt:.2f}% | MC20: S2={s2_mc.mean():.2f}% -> 1:1(S2+S3A)={c_mc.mean():.2f}% (P05={np.percentile(c_mc, 5):.2f}%, W={c_mc.min():.2f}%)", flush=True)
