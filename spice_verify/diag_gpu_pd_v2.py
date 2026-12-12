#!/usr/bin/env python3
import numpy as np
from sim.cuda_conv_sim import CudaConvNet, CudaConvRunner, set_bsim_lut
from sim.ekv import get_pdk, PVTSample, K_B, Q_E
from run_sota_mnist import ARCH_ZOO
from tasks.mnist import load_mnist

ds = load_mnist(28)
x20, y20 = ds.x_test[:20], ds.y_test[:20]
for pdk, vdd, bank, ck_p, tmult in [
    ("asap7", 0.70, "sim/bsim_luts/bsim_lut_v2_bank_asap7_rvt.npz", "results/wave16_small/w16_asap7_dense784_sp05.npz", 3.3),
    ("ptm65", 1.15, "sim/bsim_luts/bsim_lut_v2_bank_ptm65.npz", "results/wave16_small/w16_ptm65_dense784_sp05.npz", 2.8),
    ("sky130", 1.80, "sim/bsim_luts/bsim_lut_v2_bank_sky130_lvt.npz", "results/wave16_small/w16_sky130_dense784_sp05.npz", 3.4),
]:
    tech = get_pdk(pdk, vdd_nom=vdd)
    set_bsim_lut(bank, sigma_sim_v=0.0, t_settle_mult=tmult)
    ck = np.load(ck_p)
    net = CudaConvNet.create(f"g_{pdk}", (1, 28, 28), ARCH_ZOO["dense784"], np.random.default_rng(1), tech=tech)
    net.active[:] = ck["active"]; net.log_w[:] = ck["log_w"]; net.log_l[:] = ck["log_l"]
    net.refresh_wire_parasitics()
    rn = CudaConvRunner(net)
    tk = 300.15
    pvt = PVTSample(np.array([tk]), np.array([vdd]), np.array([K_B*tk/Q_E]), np.zeros(1), np.zeros(1), np.zeros(1), np.zeros(1), np.zeros((1,1)), np.zeros((1,1)), np.ones(1), np.ones(1), corner_names=("tt",))
    for uw in (False, True):
        r = rn.eval_batch(x20, y20, pvt, pvt_seed=1, pvt_scale=0.0, use_wires=uw)
        print(f"[{pdk.upper()} wires={str(uw):5s}] P={float(r['power_uW'][0])/1e3:.3f}mW | D={float(r['delay_ns'][0]):.3f}ns | E={float(r['energy_fJ'][0])/1e3:.3f}pJ", flush=True)
    rn.close()
