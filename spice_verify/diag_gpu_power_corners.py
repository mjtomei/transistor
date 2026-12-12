#!/usr/bin/env python3
import json
import numpy as np
from sim.cuda_conv_sim import CudaConvNet, CudaConvRunner, set_bsim_lut
from sim.ekv import get_pdk, PVTSample, K_B, Q_E
from run_sota_mnist import ARCH_ZOO
from tasks.mnist import load_mnist

CORNERS = [("tt", 27.0, 1.00), ("ff", -40.0, 1.10), ("ss", 125.0, 0.90), ("fs", -40.0, 0.90), ("sf", 125.0, 0.90)]
ds = load_mnist(28)
x20, y20 = ds.x_test[:20], ds.y_test[:20]

out = {}
for pdk, vdd_nom, bank, ck_p in [
    ("asap7", 0.70, "sim/bsim_luts/bsim_lut_v2_bank_asap7_rvt.npz", "results/wave16_small/w16_asap7_dense784_sp05.npz"),
    ("ptm65", 1.15, "sim/bsim_luts/bsim_lut_v2_bank_ptm65.npz", "results/wave16_small/w16_ptm65_dense784_sp05.npz"),
    ("sky130", 1.80, "sim/bsim_luts/bsim_lut_v2_bank_sky130_lvt.npz", "results/wave16_small/w16_sky130_dense784_sp05.npz"),
]:
    tech = get_pdk(pdk, vdd_nom=vdd_nom)
    set_bsim_lut(bank, sigma_sim_v=0.0, t_settle_mult=3.0)
    ck = np.load(ck_p)
    net = CudaConvNet.create(f"gc_{pdk}", (1, 28, 28), ARCH_ZOO["dense784"], np.random.default_rng(1), tech=tech)
    net.active[:] = ck["active"]; net.log_w[:] = ck["log_w"]; net.log_l[:] = ck["log_l"]
    net.refresh_wire_parasitics()
    rn = CudaConvRunner(net)
    for proc, tc, vm in CORNERS:
        tk = tc + 273.15
        vdd = vdd_nom * vm
        pvt = PVTSample(np.array([tk]), np.array([vdd]), np.array([K_B*tk/Q_E]), np.zeros(1), np.zeros(1), np.zeros(1), np.zeros(1), np.zeros((1,1)), np.zeros((1,1)), np.ones(1), np.ones(1), corner_names=(proc,))
        r = rn.eval_batch(x20, y20, pvt, pvt_seed=1, pvt_scale=0.0, use_wires=False)
        tag = f"{pdk}_{proc}_{int(tc)}C_{int(round(vm*100))}v"
        out[tag] = float(r["power_uW"][0]) / 1e3
        print(f"  [GPU POWER] {tag:28s}: {out[tag]:.4f} mW", flush=True)
    rn.close()
json.dump(out, open("spice_verify/v2_pd_corners/gpu_power_corners.json", "w"), indent=2)
