#!/usr/bin/env bash
set -e
cd ~/transistor
PYTHONPATH=. python3 -u -c "
import numpy as np
from sim.cuda_conv_sim import CudaConvNet, CudaConvRunner, set_bsim_lut, set_training_opts
from sim.ekv import get_pdk
from run_sota_mnist import ARCH_ZOO, sample_corner_anchored_pvt
from tasks.mnist import load_mnist

ds = load_mnist(28)
tech = get_pdk('asap7', vdd_nom=0.55)
set_bsim_lut('sim/bsim_luts/bsim_lut_bank_asap7_rvt.npz', sigma_sim_v=0.010, t_settle_mult=2.6)
net = CudaConvNet.create('smoke', (1,28,28), ARCH_ZOO['dense784'], np.random.default_rng(1), tech=tech)
runner = CudaConvRunner(net)
rng = np.random.default_rng(2)
pvt = sample_corner_anchored_pvt(rng, 4, tech)
set_training_opts(0.0, 0, -1e9)
r0 = runner.eval_batch(ds.x_test[:32], ds.y_test[:32], pvt, n_pert_pairs=4, es_sigma=0.05, es_seed=11, pvt_seed=22)
set_training_opts(0.35, 1, float(np.log(tech.w_min * 2.0)))
r1 = runner.eval_batch(ds.x_test[:32], ds.y_test[:32], pvt, n_pert_pairs=4, es_sigma=0.05, es_seed=11, pvt_seed=22)
cl = runner.get_class_loss(9, 10)
print(f'SMOKE_OK | mean_ce={r0[\"ce\"][0]:.4f} | cvar35_ce={r1[\"ce\"][0]:.4f} (diff={r1[\"ce\"][0]-r0[\"ce\"][0]:+.4f}) | cls_loss_mean={cl[0].mean():.4f} | corners_T={(pvt.temp_k-273.15).round(1).tolist()}')
runner.close()
"
