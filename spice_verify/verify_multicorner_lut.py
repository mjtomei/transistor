#!/usr/bin/env python3
"""Verify 15-corner BSIM LUT bank on GPU vs single-corner TT LUT vs real ngspice on FF@-40C / TT@27C / SS@125C."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from sim.cuda_conv_sim import CudaConvNet, CudaConvRunner, set_bsim_lut
from sim.ekv import get_pdk, PVTSample, K_B, Q_E
from tasks.mnist import load_mnist


def make_corner_pvt(tech, corner: str, temp_c: float) -> PVTSample:
    sig_map = {
        "tt": (0.0, 0.0),
        "ff": (-3.0, -3.0),
        "ss": (+3.0, +3.0),
        "fs": (-3.0, +3.0),
        "sf": (+3.0, -3.0),
    }
    ns, ps = sig_map[corner]
    sv_n = 0.015 * (tech.vth_n0 / 0.45)
    sv_p = 0.015 * (tech.vth_p0 / 0.48)
    sb = 0.04
    tk = temp_c + 273.15
    pvt = PVTSample(
        temp_k=np.array([tk], dtype=np.float64),
        vdd=np.array([tech.vdd_nom], dtype=np.float64),
        ut=np.array([K_B * tk / Q_E], dtype=np.float64),
        dvth_global_n=np.array([ns * sv_n], dtype=np.float64),
        dvth_global_p=np.array([ps * sv_p], dtype=np.float64),
        dbeta_global_n=np.array([-ns * sb], dtype=np.float64),
        dbeta_global_p=np.array([-ps * sb], dtype=np.float64),
        z_vth_local=np.zeros((1, 1), dtype=np.float64),
        z_beta_local=np.zeros((1, 1), dtype=np.float64),
        rho_wire=np.array([1.0], dtype=np.float64),
        cap_wire_mult=np.array([1.0], dtype=np.float64),
        corner_names=(corner,),
    )
    return pvt


def main() -> None:
    ds = load_mnist(28)
    x20 = ds.x_test[:20]

    for pdk, vdd, ckpt, bank_npz, tt_npz in [
        (
            "asap7", 0.70,
            "results/wave16_small/w16_asap7_dense784_sp05.npz",
            "sim/bsim_luts/bsim_lut_bank_asap7_rvt.npz",
            "sim/bsim_luts/bsim_lut_asap7_rvt_tt_27C.npz",
        ),
        (
            "sky130", 1.80,
            "results/wave16_small/w16_sky130_dense784_sp05.npz",
            "sim/bsim_luts/bsim_lut_bank_sky130_lvt.npz",
            "sim/bsim_luts/bsim_lut_sky130_lvt_tt_27C.npz",
        ),
    ]:
        tech = get_pdk(pdk, vdd_nom=vdd)
        d = np.load(ckpt)
        from run_sota_mnist import ARCH_ZOO
        net = CudaConvNet.create(f"chk_{pdk}", (1, 28, 28), ARCH_ZOO["dense784"], np.random.default_rng(1), tech=tech)
        net.active[:] = d["active"]
        net.log_w[:] = d["log_w"]
        net.log_l[:] = d["log_l"]
        runner = CudaConvRunner(net)

        out = {}
        for mode_name, lut_file in [("single_tt", tt_npz), ("bank_15c", bank_npz)]:
            set_bsim_lut(lut_file, sigma_sim_v=0.0, t_settle_mult=3.0)
            out[mode_name] = {}
            for corner, temp_c in [("tt", 27.0), ("ff", -40.0), ("ss", 125.0)]:
                pvt = make_corner_pvt(tech, corner, temp_c)
                v_out = runner.extract_layer_features(1, x20, pvt, pvt_seed=1, pvt_scale=0.0, use_wires=False)[0] * vdd
                out[mode_name][f"{corner}_{int(temp_c)}C"] = v_out.tolist()
        runner.close()
        Path(f"spice_verify/w16_small_verify/lut_bank_check_{pdk}.json").write_text(json.dumps(out))
        print(f"[DONE GPU] {pdk} bank_15c vs single_tt saved", flush=True)


if __name__ == "__main__":
    main()
