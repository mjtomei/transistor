#!/usr/bin/env python3
"""Compute exact 100-die MC yield (10k imgs/die) + 15-corner deterministic PVT + exact 100-img subset check."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from sim.cuda_conv_sim import CudaConvNet, CudaConvRunner, set_bsim_lut
from sim.ekv import get_pdk, sample_pvt, PVTSample, K_B, Q_E
from run_sota_mnist import ARCH_ZOO
from tasks.mnist import load_mnist


def stratified_100(y: np.ndarray) -> np.ndarray:
    idxs = []
    for c in range(10):
        idxs.extend(np.where(y == c)[0][:10].tolist())
    return np.array(idxs, dtype=np.int64)


def make_det_corner(tech, corner: str, temp_c: float, vdd_mult: float) -> PVTSample:
    sig_map = {"tt": (0, 0), "ff": (-3, -3), "ss": (3, 3), "fs": (-3, 3), "sf": (3, -3)}
    ns, ps = sig_map[corner]
    sv_n = 0.015 * (tech.vth_n0 / 0.45)
    sv_p = 0.015 * (tech.vth_p0 / 0.48)
    sb = 0.04
    tk = temp_c + 273.15
    return PVTSample(
        temp_k=np.array([tk]), vdd=np.array([tech.vdd_nom * vdd_mult]),
        ut=np.array([K_B * tk / Q_E]),
        dvth_global_n=np.array([ns * sv_n]), dvth_global_p=np.array([ps * sv_p]),
        dbeta_global_n=np.array([-ns * sb]), dbeta_global_p=np.array([-ps * sb]),
        z_vth_local=np.zeros((1, 1)), z_beta_local=np.zeros((1, 1)),
        rho_wire=np.array([1.0]), cap_wire_mult=np.array([1.0]),
        corner_names=(corner,),
    )


def eval_per_die_accs(runner: CudaConvRunner, x: np.ndarray, y: np.ndarray, pvt: PVTSample, seed: int, pvt_scale: float) -> np.ndarray:
    K = pvt.n_corners
    correct = np.zeros(K, dtype=np.int64)
    for s0 in range(0, len(y), 1000):
        s1 = min(len(y), s0 + 1000)
        v = runner.extract_layer_features(1, x[s0:s1], pvt, pvt_seed=seed, pvt_scale=pvt_scale, use_wires=True)
        preds = np.argmax(v, axis=2)  # (K, B)
        correct += np.sum(preds == y[s0:s1][None, :], axis=1)
    return 100.0 * correct / len(y)


def main() -> None:
    ds = load_mnist(28)
    idx100 = stratified_100(ds.y_test)
    out = {}

    for pdk, vdd, bank, ssim in [
        ("asap7", 0.70, "sim/bsim_luts/bsim_lut_bank_asap7_rvt.npz", 0.15e-3),
        ("ptm65", 1.15, "sim/bsim_luts/bsim_lut_bank_ptm65.npz", 6.88e-3),
        ("sky130", 1.80, "sim/bsim_luts/bsim_lut_bank_sky130_lvt.npz", 21.0e-3),
    ]:
        tech = get_pdk(pdk, vdd_nom=vdd)
        ck = np.load(f"results/wave16_small/w16_{pdk}_dense784_sp05.npz")
        net = CudaConvNet.create(f"yld_{pdk}", (1, 28, 28), ARCH_ZOO["dense784"], np.random.default_rng(0), tech=tech)
        net.active[:] = ck["active"]; net.log_w[:] = ck["log_w"]; net.log_l[:] = ck["log_l"]
        net.refresh_wire_parasitics()
        set_bsim_lut(bank, sigma_sim_v=ssim, t_settle_mult=3.0)
        runner = CudaConvRunner(net)

        # Nominal TT @ 27C (0 mismatch)
        pvt_tt = make_det_corner(tech, "tt", 27.0, 1.0)
        tt_10k = float(eval_per_die_accs(runner, ds.x_test, ds.y_test, pvt_tt, seed=1, pvt_scale=0.0)[0])
        tt_100 = float(eval_per_die_accs(runner, ds.x_test[idx100], ds.y_test[idx100], pvt_tt, seed=1, pvt_scale=0.0)[0])

        # Exact 100-die random MC (full PVT + Pelgrom + measured sigma_sim) on full 10k!
        rng = np.random.default_rng(202612)
        pvt100 = sample_pvt(rng, n_corners=100, n_devices=1, tech=tech)
        mc100_10k = eval_per_die_accs(runner, ds.x_test, ds.y_test, pvt100, seed=7777, pvt_scale=1.0)
        mc100_100 = eval_per_die_accs(runner, ds.x_test[idx100], ds.y_test[idx100], pvt100, seed=7777, pvt_scale=1.0)

        # 45 deterministic corners ({tt,ff,ss,fs,sf} x {-40,27,125}C x {0.9,1.0,1.1} Vdd)
        c45 = {}
        for proc in ["tt", "ff", "ss", "fs", "sf"]:
            for tc in [-40.0, 27.0, 125.0]:
                for vm in [0.90, 1.00, 1.10]:
                    pc = make_det_corner(tech, proc, tc, vm)
                    c45[f"{proc}_{int(tc)}C_{int(round(vm*100))}v"] = float(
                        eval_per_die_accs(runner, ds.x_test, ds.y_test, pc, seed=1, pvt_scale=0.0)[0]
                    )

        # One-sided yield: acc >= tt_10k - delta, and two-sided: |acc - tt_10k| <= delta
        deltas = [0.25, 0.50, 1.00, 1.50, 2.00, 3.00]
        yld_one = {f"-{d:.2f}%": float(np.mean(mc100_10k >= tt_10k - d) * 100.0) for d in deltas}
        yld_two = {f"+/-{d:.2f}%": float(np.mean(np.abs(mc100_10k - tt_10k) <= d) * 100.0) for d in deltas}

        out[pdk] = {
            "tt_10k": tt_10k,
            "tt_100_subset": tt_100,
            "mc100_10k": {
                "mean": float(np.mean(mc100_10k)),
                "std": float(np.std(mc100_10k)),
                "p95": float(np.percentile(mc100_10k, 95)),
                "p50": float(np.percentile(mc100_10k, 50)),
                "p10": float(np.percentile(mc100_10k, 10)),
                "p05": float(np.percentile(mc100_10k, 5)),
                "p01": float(np.percentile(mc100_10k, 1)),
                "worst": float(np.min(mc100_10k)),
            },
            "mc100_100_subset": {
                "mean": float(np.mean(mc100_100)),
                "std": float(np.std(mc100_100)),
                "worst": float(np.min(mc100_100)),
            },
            "yield_at_least_tt_minus": yld_one,
            "yield_within_plus_minus": yld_two,
            "corners_45": {
                "tt_27C_100v": c45["tt_27C_100v"],
                "ff_-40C_100v": c45["ff_-40C_100v"],
                "ss_125C_100v": c45["ss_125C_100v"],
                "worst_45c": min(c45.values()),
                "worst_45c_name": min(c45, key=c45.get),
                "mean_45c": float(np.mean(list(c45.values()))),
                "pct_within_1pct_45c": float(np.mean([v >= tt_10k - 1.0 for v in c45.values()]) * 100.0),
                "pct_within_2pct_45c": float(np.mean([v >= tt_10k - 2.0 for v in c45.values()]) * 100.0),
            },
        }
        runner.close()
        print(f"[{pdk.upper()}] TT={tt_10k:.2f}% | MC100={out[pdk]['mc100_10k']['mean']:.2f}%±{out[pdk]['mc100_10k']['std']:.2f}% (P05={out[pdk]['mc100_10k']['p05']:.2f}%, W={out[pdk]['mc100_10k']['worst']:.2f}%) | 45C-W={out[pdk]['corners_45']['worst_45c']:.2f}% ({out[pdk]['corners_45']['worst_45c_name']})", flush=True)

    Path("spice_verify/w16_small_verify/small_yield_100mc.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
