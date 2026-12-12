#!/usr/bin/env python3
import numpy as np
from sim.cuda_conv_sim import CudaConvNet, CudaConvRunner, set_bsim_lut
from sim.ekv import get_pdk, PVTSample, K_B, Q_E
from run_sota_mnist import ARCH_ZOO
from tasks.mnist import load_mnist

ds = load_mnist(28)
tech = get_pdk("asap7", vdd_nom=0.70)
set_bsim_lut("sim/bsim_luts/bsim_lut_v2_bank_asap7_rvt.npz", sigma_sim_v=3e-3, t_settle_mult=3.3)
tk = 300.15
pvt_tt = PVTSample(
    np.array([tk]), np.array([0.70]), np.array([K_B * tk / Q_E]),
    np.zeros(1), np.zeros(1), np.zeros(1), np.zeros(1),
    np.zeros((1, 1)), np.zeros((1, 1)), np.ones(1), np.ones(1),
    corner_names=("tt",),
)
outs = {}
for tag, arch in [("w17_asap7_s2_v070", "lenet16_96"), ("w17_asap7_s3a_res50", "lenet24_160"), ("w17_asap7_s3b_res67", "lenet24_160_k3")]:
    ck = np.load(f"results/runpod_wave17/{tag}.npz")
    net = CudaConvNet.create("t", (1, 28, 28), ARCH_ZOO[arch], np.random.default_rng(1), tech=tech)
    net.active[:] = ck["active"]; net.log_w[:] = ck["log_w"]; net.log_l[:] = ck["log_l"]
    net.refresh_wire_parasitics()
    rn = CudaConvRunner(net)
    outs[tag] = np.concatenate([rn.extract_layer_features(5, ds.x_test[i:i + 500], pvt_tt, pvt_seed=1, pvt_scale=0.0)[0] for i in range(0, 10000, 500)], axis=0)
    rn.close()
v2, v3a, v3b = outs["w17_asap7_s2_v070"], outs["w17_asap7_s3a_res50"], outs["w17_asap7_s3b_res67"]
print(f"[ASAP7 TT 10k] S2={np.mean(np.argmax(v2,1)==ds.y_test)*100:.2f}% | 1:1(S2+S3A)={np.mean(np.argmax((v2+v3a)/2,1)==ds.y_test)*100:.2f}% | 1:1:1(S2+S3A+S3B)={np.mean(np.argmax((v2+v3a+v3b)/3,1)==ds.y_test)*100:.2f}%", flush=True)
