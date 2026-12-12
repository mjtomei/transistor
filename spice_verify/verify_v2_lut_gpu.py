#!/usr/bin/env python3
"""GPU side of v2 192x128 unit-finger + exact L-snap 15-corner verification across ASAP7, PTM65, SKY130A."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from sim.cuda_conv_sim import CudaConvNet, CudaConvRunner, set_bsim_lut
from sim.ekv import get_pdk, PVTSample, K_B, Q_E
from run_sota_mnist import ARCH_ZOO
from tasks.mnist import load_mnist


def make_corner(tech, corner: str, temp_c: float) -> PVTSample:
    tk = temp_c + 273.15
    return PVTSample(
        temp_k=np.array([tk]), vdd=np.array([tech.vdd_nom]), ut=np.array([K_B * tk / Q_E]),
        dvth_global_n=np.array([0.0]), dvth_global_p=np.array([0.0]),
        dbeta_global_n=np.array([0.0]), dbeta_global_p=np.array([0.0]),
        z_vth_local=np.zeros((1, 1)), z_beta_local=np.zeros((1, 1)),
        rho_wire=np.array([1.0]), cap_wire_mult=np.array([1.0]),
        corner_names=(corner,),
    )


def main() -> None:
    ds = load_mnist(28)
    x20 = ds.x_test[:20]
    out = {}
    for pdk, vdd, bank in [
        ("asap7", 0.70, "sim/bsim_luts/bsim_lut_v2_bank_asap7_rvt.npz"),
        ("ptm65", 1.15, "sim/bsim_luts/bsim_lut_v2_bank_ptm65.npz"),
        ("sky130", 1.80, "sim/bsim_luts/bsim_lut_v2_bank_sky130_lvt.npz"),
    ]:
        tech = get_pdk(pdk, vdd_nom=vdd)
        ck = np.load(f"results/wave16_small/w16_{pdk}_dense784_sp05.npz")
        net = CudaConvNet.create(f"v2_{pdk}", (1, 28, 28), ARCH_ZOO["dense784"], np.random.default_rng(1), tech=tech)
        net.active[:] = ck["active"]; net.log_w[:] = ck["log_w"]; net.log_l[:] = ck["log_l"]
        set_bsim_lut(bank, sigma_sim_v=0.0, t_settle_mult=3.0)
        runner = CudaConvRunner(net)
        out[pdk] = {}
        for corner, tc in [("tt", 27.0), ("ff", -40.0), ("ss", 125.0)]:
            pvt = make_corner(tech, corner, tc)
            v = runner.extract_layer_features(1, x20, pvt, pvt_seed=1, pvt_scale=0.0, use_wires=False)[0] * vdd
            out[pdk][f"{corner}_{int(tc)}C"] = v.tolist()
        runner.close()
        print(f"[GPU V2 DONE] {pdk}", flush=True)
    Path("spice_verify/w16_small_verify/v2_gpu_check_all3.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main()
