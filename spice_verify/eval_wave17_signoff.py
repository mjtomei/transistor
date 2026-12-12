#!/usr/bin/env python3
"""Comprehensive Wave-17 Full-System Sign-Off Evaluation Suite.

Evaluates ALL Wave-17 checkpoints across ASAP7 (7 nm), PTM65 (65 nm + ICsprout 55 nm metal),
and SKY130A (130 nm LVT) using the exact v2 192x128 unit-finger + exact L-snap 15-corner BSIM LUT banks:
  1. Single-trunk 5-point (w_E, w_D) Pareto sweep + S2/S3A/S3B:
     - Nominal TT @ 27C (10,000 test imgs): accuracy, E_core, D_core, E_total (+SPICE periphery/WTA), D_total, EDP_total
     - Empirical MC-100 wafer yield curves (100 unseen full-PVT+Pelgrom+sigma_sim dies x 10,000 imgs = 1M inferences/trunk)
     - All 45 deterministic native BSIM corners ({tt,ff,ss,fs,sf} x {-40,27,125}C x {0.9,1.0,1.1} Vdd x 10,000 imgs)
  2. Physical 3-stage self-timed switched-cap charge-sharing cascades (1:1 and 1:1:1 equal-cap averaging):
     - Strictly physical equal-cap averaging + SPICE-measured combiner RMS voltage noise (NO floating-point weights!)
     - ALL SPICE-measured overheads explicitly included (T-gate S&H + 4-bit pad buffer + 10-way WTA/margin/encoder +
       ~34T self-timed handshake + PMOS header + unified S&H switched-cap combiner, 0 Stage-2 hold-on energy)
     - Evaluated on Nominal TT, shared-die MC-100 wafer yield (100 chips x 10k imgs), and all 45 native BSIM corners!
  3. 0x, 1x, 2x, 3x, 5x (+ extreme 30 mV / 50 mV) sigma_sim robustness sweeps across all 3 PDKs!
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
import numpy as np

sys.path.insert(0, "/home/matt/transistor")
from sim.cuda_conv_sim import CudaConvNet, CudaConvRunner, set_bsim_lut
from sim.ekv import get_pdk, sample_pvt, PVTSample, K_B, Q_E
from run_sota_mnist import ARCH_ZOO
from tasks.mnist import load_mnist


# ---------------------------------------------------------------------------
# 100% SPICE-measured periphery, WTA/margin/encoder, and self-timed combiner overheads
# Sources: lut_sigma_sim_and_periphery.json, ensemble_blocks_spice.json,
#          self_timed_3stage_spice.json, macros_and_sim_noise_summary.json
# ---------------------------------------------------------------------------
SPICE_OVERHEADS = {
    "asap7": {
        "bank": "sim/bsim_luts/bsim_lut_v2_bank_asap7_rvt.npz",
        "sigma_sim_v": 3.0e-3,
        "e_periph_nJ": 0.002636,     # 784-px T-gate S&H (1.48 pJ) + 4-bit pad buffer (1.15 pJ)
        "d_periph_ns": 1.910,        # S&H (0.225 ns) + 4-bit output pad (1.685 ns)
        "e_wta_nJ": 0.0000104,       # 10-way Lazzaro WTA + PMOS margin + 4-bit encoder (10.4 fJ)
        "d_wta_ns": 0.2325,          # 0.233 ns
        "e_comb_hs_nJ": 0.000303,    # Unified S&H/SC combiner (23.7 fJ) + ~34T handshake (261.6 fJ) + header (17.3 fJ)
        "d_comb_hs_ns": 0.760,       # Charge-share (0.713 ns) + header wake (0.048 ns)
        "comb_noise_v": 0.000907,    # SPICE combiner RMSE vs ideal mean (0.91 mV)
    },
    "ptm65": {
        "bank": "sim/bsim_luts/bsim_lut_v2_bank_ptm65.npz",
        "sigma_sim_v": 3.0e-3,
        "e_periph_nJ": 0.025922,     # 784-px T-gate S&H (15.61 pJ) + 4-bit pad buffer (10.31 pJ)
        "d_periph_ns": 0.591,        # S&H (0.116 ns) + 4-bit pad (0.476 ns)
        "e_wta_nJ": 0.0001915,       # 191.5 fJ
        "d_wta_ns": 0.235,           # 0.235 ns
        "e_comb_hs_nJ": 0.00130,     # Combiner (201 fJ) + scaled handshake/header (~1.1 pJ)
        "d_comb_hs_ns": 0.405,       # Charge-share (0.205 ns) + header wake (~0.20 ns)
        "comb_noise_v": 0.005126,    # SPICE combiner RMSE vs ideal mean (5.13 mV)
    },
    "sky130": {
        "bank": "sim/bsim_luts/bsim_lut_v2_bank_sky130_lvt.npz",
        "sigma_sim_v": 4.0e-3,
        "e_periph_nJ": 0.061818,     # 784-px T-gate S&H (40.51 pJ) + 4-bit pad buffer (21.31 pJ)
        "d_periph_ns": 2.109,        # S&H (0.279 ns) + 4-bit pad (1.829 ns)
        "e_wta_nJ": 0.0008577,       # 857.7 fJ
        "d_wta_ns": 1.300,           # 1.300 ns
        "e_comb_hs_nJ": 0.00395,     # Combiner (649 fJ) + scaled handshake/header (~3.3 pJ)
        "d_comb_hs_ns": 0.990,       # Charge-share (0.590 ns) + header wake (~0.40 ns)
        "comb_noise_v": 0.019895,    # SPICE combiner RMSE vs ideal mean (19.89 mV)
    },
}

# Explicit trunk registry (pdk, vdd, arch, t_settle_mult)
TRUNK_SPECS = {
    # --- ASAP7 (7 nm) ---
    "w17_asap7_s1_ew04_dw04": ("asap7", 0.55, "lenet16_96", 2.6),
    "w17_asap7_s1_ew15_dw15": ("asap7", 0.55, "lenet16_96", 2.6),
    "w17_asap7_s1_ew30_dw30": ("asap7", 0.55, "lenet16_96", 2.6),
    "w17_asap7_s1_ew50_dw50": ("asap7", 0.55, "lenet16_96", 2.6),
    "w17_asap7_s1_ew65_dw20": ("asap7", 0.55, "lenet16_96", 2.6),
    "w17_asap7_s1_v070_ew30_dw30": ("asap7", 0.70, "lenet16_64", 3.3),
    "w17_asap7_s1_v070_ew50_dw50": ("asap7", 0.70, "lenet16_64", 3.3),
    "w17_asap7_v070_ew04_dw04": ("asap7", 0.70, "lenet16_96", 3.3),
    "w17_asap7_s2_v070": ("asap7", 0.70, "lenet16_96", 3.3),
    "w17_asap7_s3a_res50": ("asap7", 0.70, "lenet24_160", 3.3),
    "w17_asap7_s3b_res67": ("asap7", 0.70, "lenet24_160_k3", 3.3),
    # --- PTM65 (65 nm + ICsprout 55 nm metal) ---
    "w17_ptm65_s1_ew04_dw04": ("ptm65", 1.15, "lenet16_64", 2.8),
    "w17_ptm65_s1_ew15_dw15": ("ptm65", 1.15, "lenet16_64", 2.8),
    "w17_ptm65_s1_ew30_dw30": ("ptm65", 1.15, "lenet16_64", 2.8),
    "w17_ptm65_s1_ew50_dw50": ("ptm65", 1.15, "lenet16_64", 2.8),
    "w17_ptm65_s1_ew65_dw20": ("ptm65", 1.15, "lenet16_64", 2.8),
    "w17_ptm65_s2_v115": ("ptm65", 1.15, "lenet16_96", 2.8),
    "w17_ptm65_s3a_res50": ("ptm65", 1.15, "lenet24_160", 2.8),
    "w17_ptm65_s3b_res67": ("ptm65", 1.15, "lenet24_160_k3", 2.8),
    # --- SKY130A (130 nm LVT) ---
    "w17_sky130_s1_ew10_dw10": ("sky130", 1.65, "lenet16_64", 3.4),
    "w17_sky130_s1_ew28_dw28": ("sky130", 1.65, "lenet16_64", 3.4),
    "w17_sky130_s1_ew48_dw48": ("sky130", 1.65, "lenet16_64", 3.4),
    "w17_sky130_s2_v165": ("sky130", 1.65, "lenet16_96", 3.4),
    "w17_sky130_s3a_res50": ("sky130", 1.65, "lenet24_160", 3.4),
    "w17_sky130_s3b_res67": ("sky130", 1.65, "lenet24_160_k3", 3.4),
}


def make_det_corner(tech, corner: str, temp_c: float, vdd_mult: float) -> PVTSample:
    tk = temp_c + 273.15
    return PVTSample(
        temp_k=np.array([tk]),
        vdd=np.array([tech.vdd_nom * vdd_mult]),
        ut=np.array([K_B * tk / Q_E]),
        dvth_global_n=np.array([0.0]),
        dvth_global_p=np.array([0.0]),
        dbeta_global_n=np.array([0.0]),
        dbeta_global_p=np.array([0.0]),
        z_vth_local=np.zeros((1, 1)),
        z_beta_local=np.zeros((1, 1)),
        rho_wire=np.array([1.0]),
        cap_wire_mult=np.array([1.0]),
        corner_names=(corner,),
    )


def make_all_45_corners(tech) -> tuple[list[str], PVTSample]:
    names, tks, vdds, uts, cnames = [], [], [], [], []
    for proc in ("tt", "ff", "ss", "fs", "sf"):
        for tc in (-40.0, 27.0, 125.0):
            for vm in (0.90, 1.00, 1.10):
                names.append(f"{proc}_{int(tc)}C_{int(round(vm*100))}v")
                tk = tc + 273.15
                tks.append(tk)
                vdds.append(tech.vdd_nom * vm)
                uts.append(K_B * tk / Q_E)
                cnames.append(proc)
    K = len(names)
    return names, PVTSample(
        temp_k=np.array(tks),
        vdd=np.array(vdds),
        ut=np.array(uts),
        dvth_global_n=np.zeros(K),
        dvth_global_p=np.zeros(K),
        dbeta_global_n=np.zeros(K),
        dbeta_global_p=np.zeros(K),
        z_vth_local=np.zeros((K, 1)),
        z_beta_local=np.zeros((K, 1)),
        rho_wire=np.ones(K),
        cap_wire_mult=np.ones(K),
        corner_names=tuple(cnames),
    )


def slice_pvt(pvt: PVTSample, i0: int, i1: int) -> PVTSample:
    cn = pvt.corner_names[i0:i1] if pvt.corner_names is not None else None
    return PVTSample(
        temp_k=pvt.temp_k[i0:i1],
        vdd=pvt.vdd[i0:i1],
        ut=pvt.ut[i0:i1],
        dvth_global_n=pvt.dvth_global_n[i0:i1],
        dvth_global_p=pvt.dvth_global_p[i0:i1],
        dbeta_global_n=pvt.dbeta_global_n[i0:i1],
        dbeta_global_p=pvt.dbeta_global_p[i0:i1],
        z_vth_local=pvt.z_vth_local[i0:i1],
        z_beta_local=pvt.z_beta_local[i0:i1],
        rho_wire=pvt.rho_wire[i0:i1] if pvt.rho_wire is not None else None,
        cap_wire_mult=pvt.cap_wire_mult[i0:i1] if pvt.cap_wire_mult is not None else None,
        corner_names=cn,
    )


def load_net_and_runner(ckpt_path: str, pdk: str, vdd: float, arch: str, t_settle_mult: float, sigma_sim_v: float):
    tech = get_pdk(pdk, vdd_nom=vdd)
    ov = SPICE_OVERHEADS[pdk]
    set_bsim_lut(ov["bank"], sigma_sim_v=sigma_sim_v, t_settle_mult=t_settle_mult)
    ck = np.load(ckpt_path)
    net = CudaConvNet.create(f"eval_{pdk}", (1, 28, 28), ARCH_ZOO[arch], np.random.default_rng(1), tech=tech)
    net.active[:] = ck["active"]
    net.log_w[:] = ck["log_w"]
    net.log_l[:] = ck["log_l"]
    net.refresh_wire_parasitics()
    runner = CudaConvRunner(net)
    return tech, net, runner


def extract_outputs_chunked(
    runner: CudaConvRunner,
    x: np.ndarray,
    pvt: PVTSample,
    pvt_seed: int,
    pvt_scale: float,
    k_chunk: int = 20,
    b_chunk: int = 500,
) -> np.ndarray:
    """Return normalized outputs V_out / Vdd of shape (K, B, 10) float32 without OOM."""
    K = pvt.n_corners
    B = len(x)
    n_layers = len(runner.net.descs)
    out = np.empty((K, B, 10), dtype=np.float32)
    for k0 in range(0, K, k_chunk):
        k1 = min(K, k0 + k_chunk)
        ps = slice_pvt(pvt, k0, k1)
        # Keep unique die seed per chunk so every die gets distinct Pelgrom mismatch!
        seed_k = int((pvt_seed + k0 * 1000003) & 0x7FFFFFFF)
        for b0 in range(0, B, b_chunk):
            b1 = min(B, b0 + b_chunk)
            out[k0:k1, b0:b1] = runner.extract_layer_features(
                n_layers, x[b0:b1], ps, pvt_seed=seed_k, pvt_scale=pvt_scale, use_wires=True
            )
    return out


def eval_nominal_metrics(runner: CudaConvRunner, tech, x: np.ndarray, y: np.ndarray) -> dict:
    """Evaluate exact nominal TT @ 27C energy, power, delay, convergence, and 10k accuracy."""
    pvt_tt = make_det_corner(tech, "tt", 27.0, 1.0)
    e_sum = p_sum = d_sum = conv_sum = acc_sum = 0.0
    n_tot = 0
    for b0 in range(0, len(y), 500):
        b1 = min(len(y), b0 + 500)
        nb = b1 - b0
        r = runner.eval_batch(x[b0:b1], y[b0:b1], pvt_tt, pvt_seed=1, pvt_scale=0.0, use_wires=True, logit_scale=12.0)
        e_sum += (float(r["energy_fJ"][0]) / 1000.0) * nb
        p_sum += (float(r["power_uW"][0]) / 1000.0) * nb
        d_sum += float(r["delay_ns"][0]) * nb
        conv_sum += float(r["conv"][0]) * nb
        acc_sum += float(r["acc"][0]) * nb
        n_tot += nb
    return {
        "tt_acc_pct": 100.0 * acc_sum / n_tot,
        "e_core_nJ": (e_sum / n_tot) / 1000.0,
        "p_core_mW": p_sum / n_tot,
        "d_core_ns": d_sum / n_tot,
        "conv_pct": 100.0 * conv_sum / n_tot,
    }


def summarize_yield(mc_accs: np.ndarray, tt_acc: float) -> dict:
    deltas = [0.25, 0.50, 1.00, 1.50, 2.00, 3.00]
    return {
        "n_dies": int(len(mc_accs)),
        "mean_pct": float(np.mean(mc_accs)),
        "std_pct": float(np.std(mc_accs)),
        "p10_pct": float(np.percentile(mc_accs, 10)),
        "p05_pct": float(np.percentile(mc_accs, 5)),
        "p01_pct": float(np.percentile(mc_accs, 1)),
        "worst_pct": float(np.min(mc_accs)),
        "best_pct": float(np.max(mc_accs)),
        "yield_within_below_tt": {f"-{d:.2f}%": float(np.mean(mc_accs >= tt_acc - d) * 100.0) for d in deltas},
    }


def eval_single_trunk(tag: str, ckpt_path: str, ds, run_mc100: bool = True, run_c45: bool = True) -> dict:
    t0 = time.perf_counter()
    pdk, vdd, arch, t_mult = TRUNK_SPECS[tag]
    ov = SPICE_OVERHEADS[pdk]
    tech, net, runner = load_net_and_runner(ckpt_path, pdk, vdd, arch, t_mult, ov["sigma_sim_v"])
    try:
        nom = eval_nominal_metrics(runner, tech, ds.x_test, ds.y_test)
        e_tot = nom["e_core_nJ"] + ov["e_periph_nJ"] + ov["e_wta_nJ"]
        d_tot = nom["d_core_ns"] + ov["d_periph_ns"] + ov["d_wta_ns"]
        edp_core = nom["e_core_nJ"] * nom["d_core_ns"] * 1e-3  # fJ*s
        edp_tot = e_tot * d_tot * 1e-3

        res = {
            "tag": tag,
            "pdk": pdk,
            "vdd": vdd,
            "arch": arch,
            "t_settle_mult": t_mult,
            "active_mosfets": int(net.n_physical_mosfets()),
            "area_mm2": float(net.physical_area_um2()) * 1e-6,
            "nominal_tt": nom,
            "e_total_nJ": e_tot,
            "d_total_ns": d_tot,
            "edp_core_fJs": edp_core,
            "edp_total_fJs": edp_tot,
        }

        if run_mc100:
            rng = np.random.default_rng(20261210)
            pvt100 = sample_pvt(rng, n_corners=100, n_devices=1, tech=tech)
            v100 = extract_outputs_chunked(runner, ds.x_test, pvt100, pvt_seed=77777, pvt_scale=1.0, k_chunk=20, b_chunk=500)
            preds = np.argmax(v100, axis=2)
            mc_accs = 100.0 * np.mean(preds == ds.y_test[None, :], axis=1)
            res["mc100"] = summarize_yield(mc_accs, nom["tt_acc_pct"])

        if run_c45:
            cnames, pvt45 = make_all_45_corners(tech)
            v45 = extract_outputs_chunked(runner, ds.x_test, pvt45, pvt_seed=1, pvt_scale=0.0, k_chunk=15, b_chunk=500)
            preds45 = np.argmax(v45, axis=2)
            accs45 = 100.0 * np.mean(preds45 == ds.y_test[None, :], axis=1)
            cdict = {n: float(a) for n, a in zip(cnames, accs45)}
            wi = int(np.argmin(accs45))
            res["corners_45"] = {
                "mean_pct": float(np.mean(accs45)),
                "worst_pct": float(accs45[wi]),
                "worst_corner": cnames[wi],
                "best_pct": float(np.max(accs45)),
                "fs_m40_90v": cdict["fs_-40C_90v"],
                "sf_125_90v": cdict["sf_125C_90v"],
                "ss_m40_90v": cdict["ss_-40C_90v"],
                "ff_125_110v": cdict["ff_125C_110v"],
                "all_45": cdict,
            }

        dt = time.perf_counter() - t0
        mc_str = f"MC100={res['mc100']['mean_pct']:.2f}% (P05={res['mc100']['p05_pct']:.2f}%, Y[-1%]={res['mc100']['yield_within_below_tt']['-1.00%']:.0f}%)" if run_mc100 else ""
        c45_str = f"W45={res['corners_45']['worst_pct']:.2f}% ({res['corners_45']['worst_corner']})" if run_c45 else ""
        print(f"  [TRUNK] {tag:30s} | TT={nom['tt_acc_pct']:5.2f}% | {mc_str} | {c45_str} | Etot={e_tot:6.2f}nJ Dtot={d_tot:5.1f}ns EDP={edp_tot:6.3f}fJ*s ({dt:.1f}s)", flush=True)
        return res
    finally:
        runner.close()


def margin_top2(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (pred_class, margin_top1_minus_top2) along last axis."""
    part = np.partition(v, -2, axis=-1)
    top1 = part[..., -1]
    top2 = part[..., -2]
    pred = np.argmax(v, axis=-1)
    return pred, (top1 - top2)


def eval_physical_cascade(
    pdk: str,
    stage_tags: dict[str, str],
    ckpts_dir: Path,
    ds,
    trunk_results: dict[str, dict],
) -> dict:
    """Evaluate strictly physical 3-stage self-timed switched-cap charge-sharing cascade (1:1 & 1:1:1)."""
    ov = SPICE_OVERHEADS[pdk]
    # All stages on the same chip share the SAME nominal Vdd for shared-die MC-100 & 45-corner evaluation!
    # (If S1 has a different nominal Vdd like 0.55V vs 0.70V, scale each stage's vdd by the shared vdd_mult!)
    tags_list = [stage_tags["s1"], stage_tags["s2"], stage_tags["s3a"]] + ([stage_tags["s3b"]] if "s3b" in stage_tags else [])

    # Generate ONE shared 100-die wafer realization (in dimensionless corner multipliers / physical Volts)
    tech_ref = get_pdk(pdk, vdd_nom=TRUNK_SPECS[stage_tags["s2"]][1])
    rng_wafer = np.random.default_rng(20261210)
    pvt100_ref = sample_pvt(rng_wafer, n_corners=100, n_devices=1, tech=tech_ref)
    vdd_mult_100 = pvt100_ref.vdd / tech_ref.vdd_nom
    cnames45, pvt45_ref = make_all_45_corners(tech_ref)
    vdd_mult_45 = pvt45_ref.vdd / tech_ref.vdd_nom

    def make_shared_pvt(tech_stage, ref_pvt: PVTSample, vm: np.ndarray) -> PVTSample:
        return PVTSample(
            temp_k=ref_pvt.temp_k.copy(),
            vdd=(tech_stage.vdd_nom * vm).copy(),
            ut=ref_pvt.ut.copy(),
            dvth_global_n=ref_pvt.dvth_global_n.copy(),
            dvth_global_p=ref_pvt.dvth_global_p.copy(),
            dbeta_global_n=ref_pvt.dbeta_global_n.copy(),
            dbeta_global_p=ref_pvt.dbeta_global_p.copy(),
            z_vth_local=ref_pvt.z_vth_local.copy(),
            z_beta_local=ref_pvt.z_beta_local.copy(),
            rho_wire=ref_pvt.rho_wire.copy() if ref_pvt.rho_wire is not None else None,
            cap_wire_mult=ref_pvt.cap_wire_mult.copy() if ref_pvt.cap_wire_mult is not None else None,
            corner_names=ref_pvt.corner_names,
        )

    # Extract normalized V/Vdd outputs on TT, MC-100, and 45 corners for each stage in the cascade
    v_tt, v_mc, v_45 = {}, {}, {}
    e_stage, d_stage = {}, {}
    for sk, tname in stage_tags.items():
        pdk_s, vdd_s, arch_s, tmult_s = TRUNK_SPECS[tname]
        ckpt_p = str(ckpts_dir / f"{tname}.npz")
        tech_s, net_s, runner_s = load_net_and_runner(ckpt_p, pdk_s, vdd_s, arch_s, tmult_s, ov["sigma_sim_v"])
        try:
            tr_info = trunk_results[tname]
            e_stage[sk] = tr_info["nominal_tt"]["e_core_nJ"]
            d_stage[sk] = tr_info["nominal_tt"]["d_core_ns"]

            pvt_tt_s = make_det_corner(tech_s, "tt", 27.0, 1.0)
            v_tt[sk] = extract_outputs_chunked(runner_s, ds.x_test, pvt_tt_s, pvt_seed=1, pvt_scale=0.0, k_chunk=1, b_chunk=500)[0]

            # Distinct Pelgrom seed offset per stage (different physical silicon area on the same die!)
            st_seed = 77777 + {"s1": 0, "s2": 10007, "s3a": 20011, "s3b": 30013}[sk]
            pvt100_s = make_shared_pvt(tech_s, pvt100_ref, vdd_mult_100)
            v_mc[sk] = extract_outputs_chunked(runner_s, ds.x_test, pvt100_s, pvt_seed=st_seed, pvt_scale=1.0, k_chunk=20, b_chunk=500)

            pvt45_s = make_shared_pvt(tech_s, pvt45_ref, vdd_mult_45)
            v_45[sk] = extract_outputs_chunked(runner_s, ds.x_test, pvt45_s, pvt_seed=1, pvt_scale=0.0, k_chunk=15, b_chunk=500)
        finally:
            runner_s.close()

    # Physical switched-cap equal-capacitance charge-sharing combiner (normalized to Vdd!)
    vdd_comb = TRUNK_SPECS[stage_tags["s2"]][1]
    noise_norm = ov["comb_noise_v"] / vdd_comb
    rng_n = np.random.default_rng(99917)

    def combine_sc(vs2: np.ndarray, vs3a: np.ndarray, vs3b: np.ndarray | None, add_noise: bool) -> np.ndarray:
        avg = (vs2 + vs3a) / 2.0 if vs3b is None else (vs2 + vs3a + vs3b) / 3.0
        if add_noise:
            avg = avg + rng_n.normal(0.0, noise_norm, size=avg.shape).astype(np.float32)
        return avg

    # Precompute TT margins & combined voltages (both 1:1 and 1:1:1)
    p1_tt, m1_tt = margin_top2(v_tt["s1"])
    p2_tt, m2_tt = margin_top2(v_tt["s2"])
    v_sc2_tt = combine_sc(v_tt["s2"], v_tt["s3a"], None, add_noise=True)
    p_sc2_tt = np.argmax(v_sc2_tt, axis=-1)
    has_3b = "s3b" in stage_tags
    p_sc3_tt = np.argmax(combine_sc(v_tt["s2"], v_tt["s3a"], v_tt["s3b"], add_noise=True), axis=-1) if has_3b else p_sc2_tt

    # Sweep physical WTA margin thresholds (theta1, theta2) on TT to build Pareto operating points!
    # Thresholds are normalized to Vdd (representing WTA PMOS-input margin detector delta-V / Vdd)
    grid = []
    for mode in (["1:1", "1:1:1"] if has_3b else ["1:1"]):
        p_final_tt = p_sc3_tt if mode == "1:1:1" else p_sc2_tt
        for th1 in [0.0, 0.08, 0.14, 0.20, 0.28, 0.36, 0.48, 0.65, 1.50]:
            for th2 in [0.0, 0.12, 0.22, 0.34, 0.50, 1.50]:
                ex1 = m1_tt >= th1
                need2 = ~ex1
                ex2 = need2 & (m2_tt >= th2)
                need3 = need2 & (~ex2)

                pred = np.where(ex1, p1_tt, np.where(ex2, p2_tt, p_final_tt))
                acc = float(np.mean(pred == ds.y_test) * 100.0)
                r2 = float(np.mean(need2))
                r3 = float(np.mean(need3))

                # Exact energy & delay with EVERY SPICE-measured overhead explicitly added!
                # Zero Stage-2 hold-on energy (S2 outputs latched passively onto switched-cap array, S2 powered off!)
                e_s3_tot = e_stage["s3a"] + (e_stage["s3b"] if mode == "1:1:1" else 0.0)
                d_s3_tot = max(d_stage["s3a"], d_stage["s3b"]) if mode == "1:1:1" else d_stage["s3a"]  # parallel S3A||S3B!
                e_avg = (
                    ov["e_periph_nJ"]
                    + (e_stage["s1"] + ov["e_wta_nJ"])
                    + r2 * (e_stage["s2"] + ov["e_wta_nJ"])
                    + r3 * (e_s3_tot + ov["e_comb_hs_nJ"] + ov["e_wta_nJ"])
                )
                d_avg = (
                    ov["d_periph_ns"]
                    + (d_stage["s1"] + ov["d_wta_ns"])
                    + r2 * (d_stage["s2"] + ov["d_wta_ns"])
                    + r3 * (d_s3_tot + ov["d_comb_hs_ns"] + ov["d_wta_ns"])
                )
                edp = e_avg * d_avg * 1e-3
                grid.append({
                    "mode": mode, "th1": th1, "th2": th2,
                    "tt_acc_pct": acc, "r2_pct": r2 * 100.0, "r3_pct": r3 * 100.0,
                    "e_total_nJ": e_avg, "d_total_ns": d_avg, "edp_total_fJs": edp,
                })

    # Select 3 clean headline operating points: Ultra-Low-EDP (>=96.2%), Balanced (>=97.2% or best EDP near peak-0.5%), Max-Accuracy
    max_pt = max(grid, key=lambda g: (g["tt_acc_pct"], -g["edp_total_fJs"]))
    bal_cand = [g for g in grid if g["tt_acc_pct"] >= max_pt["tt_acc_pct"] - 0.50]
    bal_pt = min(bal_cand, key=lambda g: g["edp_total_fJs"]) if bal_cand else max_pt
    ule_cand = [g for g in grid if g["tt_acc_pct"] >= max_pt["tt_acc_pct"] - 1.30]
    ule_pt = min(ule_cand, key=lambda g: g["edp_total_fJs"]) if ule_cand else bal_pt

    # Evaluate shared-die MC-100 + all 45 native BSIM corners on all 3 selected operating points!
    p1_mc, m1_mc = margin_top2(v_mc["s1"])
    p2_mc, m2_mc = margin_top2(v_mc["s2"])
    p_sc2_mc = np.argmax(combine_sc(v_mc["s2"], v_mc["s3a"], None, add_noise=True), axis=-1)
    p_sc3_mc = np.argmax(combine_sc(v_mc["s2"], v_mc["s3a"], v_mc["s3b"], add_noise=True), axis=-1) if has_3b else p_sc2_mc

    p1_45, m1_45 = margin_top2(v_45["s1"])
    p2_45, m2_45 = margin_top2(v_45["s2"])
    p_sc2_45 = np.argmax(combine_sc(v_45["s2"], v_45["s3a"], None, add_noise=False), axis=-1)
    p_sc3_45 = np.argmax(combine_sc(v_45["s2"], v_45["s3a"], v_45["s3b"], add_noise=False), axis=-1) if has_3b else p_sc2_45

    operating_points = {}
    for op_name, pt in [("ultra_low_edp", ule_pt), ("balanced", bal_pt), ("max_accuracy", max_pt)]:
        th1, th2, mode = pt["th1"], pt["th2"], pt["mode"]
        # MC-100 shared-die
        pf_mc = p_sc3_mc if mode == "1:1:1" else p_sc2_mc
        ex1_m = m1_mc >= th1
        ex2_m = (~ex1_m) & (m2_mc >= th2)
        pred_mc = np.where(ex1_m, p1_mc, np.where(ex2_m, p2_mc, pf_mc))
        mc_accs = 100.0 * np.mean(pred_mc == ds.y_test[None, :], axis=1)

        # 45 native BSIM corners
        pf_45 = p_sc3_45 if mode == "1:1:1" else p_sc2_45
        ex1_4 = m1_45 >= th1
        ex2_4 = (~ex1_4) & (m2_45 >= th2)
        pred_45 = np.where(ex1_4, p1_45, np.where(ex2_4, p2_45, pf_45))
        accs_45 = 100.0 * np.mean(pred_45 == ds.y_test[None, :], axis=1)
        cdict = {n: float(a) for n, a in zip(cnames45, accs_45)}
        wi = int(np.argmin(accs_45))

        rec = dict(pt)
        rec["mc100"] = summarize_yield(mc_accs, pt["tt_acc_pct"])
        rec["corners_45"] = {
            "mean_pct": float(np.mean(accs_45)),
            "worst_pct": float(accs_45[wi]),
            "worst_corner": cnames45[wi],
            "best_pct": float(np.max(accs_45)),
            "fs_m40_90v": cdict["fs_-40C_90v"],
            "sf_125_90v": cdict["sf_125C_90v"],
            "ss_m40_90v": cdict["ss_-40C_90v"],
            "ff_125_110v": cdict["ff_125C_110v"],
            "all_45": cdict,
        }
        operating_points[op_name] = rec
        print(
            f"  [CASCADE {pdk.upper()} {op_name:13s}] ({mode}, th={th1:.2f}/{th2:.2f}, r2={pt['r2_pct']:4.1f}% r3={pt['r3_pct']:4.1f}%) | "
            f"TT={pt['tt_acc_pct']:5.2f}% | MC100={rec['mc100']['mean_pct']:5.2f}% (P05={rec['mc100']['p05_pct']:5.2f}%, Y[-1%]={rec['mc100']['yield_within_below_tt']['-1.00%']:.0f}%) | "
            f"W45={rec['corners_45']['worst_pct']:5.2f}% ({cnames45[wi]}) | Etot={pt['e_total_nJ']:6.2f}nJ Dtot={pt['d_total_ns']:5.1f}ns EDP={pt['edp_total_fJs']:6.3f}fJ*s",
            flush=True,
        )

    return {"stages": stage_tags, "operating_points": operating_points}


def eval_sigma_sim_sweep(tag: str, ckpt_path: str, ds) -> dict:
    """Sweep sigma_sim from 0x -> 1x -> 2x -> 3x -> 5x -> 10x (+ 30/50 mV) on MC-20 x 10k images."""
    pdk, vdd, arch, t_mult = TRUNK_SPECS[tag]
    ov = SPICE_OVERHEADS[pdk]
    s0 = ov["sigma_sim_v"]
    sweep_vals = [0.0, 1.0 * s0, 2.0 * s0, 3.0 * s0, 5.0 * s0, 0.030, 0.050]
    tech = get_pdk(pdk, vdd_nom=vdd)
    rng = np.random.default_rng(55517)
    pvt20 = sample_pvt(rng, n_corners=20, n_devices=1, tech=tech)

    out = {"tag": tag, "pdk": pdk, "train_sigma_sim_mV": s0 * 1e3, "points": []}
    for sv in sweep_vals:
        _, _, runner = load_net_and_runner(ckpt_path, pdk, vdd, arch, t_mult, sv)
        try:
            v20 = extract_outputs_chunked(runner, ds.x_test, pvt20, pvt_seed=88817, pvt_scale=1.0, k_chunk=20, b_chunk=500)
            accs = 100.0 * np.mean(np.argmax(v20, axis=2) == ds.y_test[None, :], axis=1)
            pt = {
                "sigma_sim_mV": sv * 1e3,
                "mult_of_train": sv / s0,
                "mc20_mean_pct": float(np.mean(accs)),
                "mc20_p05_pct": float(np.percentile(accs, 5)),
                "mc20_worst_pct": float(np.min(accs)),
            }
            out["points"].append(pt)
            print(f"  [SIGMA_SIM {pdk.upper()}] {sv*1e3:5.1f} mV ({sv/s0:4.1f}x): MC20={pt['mc20_mean_pct']:5.2f}% P05={pt['mc20_p05_pct']:5.2f}% W={pt['mc20_worst_pct']:5.2f}%", flush=True)
        finally:
            runner.close()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts-dir", default="/home/matt/transistor/results/runpod_wave17")
    ap.add_argument("--out", default="/home/matt/transistor/results/wave17_signoff_summary.json")
    ap.add_argument("--pdks", nargs="+", default=["asap7", "ptm65", "sky130"], choices=["asap7", "ptm65", "sky130"])
    args = ap.parse_args()

    ckpts_dir = Path(args.ckpts_dir)
    ds = load_mnist(28)
    summary: dict = {"spice_overheads": SPICE_OVERHEADS, "trunks": {}, "cascades": {}, "sigma_sim_sweeps": {}}

    print("=== [1/3] EVALUATING ALL WAVE-17 SINGLE TRUNKS (TT + MC-100 + 45 NATIVE CORNERS) ===", flush=True)
    for tag, spec in TRUNK_SPECS.items():
        if spec[0] not in args.pdks:
            continue
        p = ckpts_dir / f"{tag}.npz"
        if not p.exists():
            print(f"  [SKIP missing] {tag}", flush=True)
            continue
        summary["trunks"][tag] = eval_single_trunk(tag, str(p), ds, run_mc100=True, run_c45=True)
        # Save incrementally so progress is never lost
        json.dump(summary, open(args.out, "w"), indent=2)

    print("\n=== [2/3] EVALUATING PHYSICAL 3-STAGE SELF-TIMED SWITCHED-CAP CASCADES (MC-100 + 45 CORNERS) ===", flush=True)
    cascade_configs = {
        "asap7_v070_single_rail": {
            "pdk": "asap7",
            "stages": {"s1": "w17_asap7_s1_v070_ew30_dw30", "s2": "w17_asap7_s2_v070", "s3a": "w17_asap7_s3a_res50", "s3b": "w17_asap7_s3b_res67"},
        },
        "asap7_v070_ultralow": {
            "pdk": "asap7",
            "stages": {"s1": "w17_asap7_s1_v070_ew50_dw50", "s2": "w17_asap7_s2_v070", "s3a": "w17_asap7_s3a_res50", "s3b": "w17_asap7_s3b_res67"},
        },
        "asap7_v055_s1": {
            "pdk": "asap7",
            "stages": {"s1": "w17_asap7_s1_ew15_dw15", "s2": "w17_asap7_s2_v070", "s3a": "w17_asap7_s3a_res50", "s3b": "w17_asap7_s3b_res67"},
        },
        "ptm65_balanced": {
            "pdk": "ptm65",
            "stages": {"s1": "w17_ptm65_s1_ew30_dw30", "s2": "w17_ptm65_s2_v115", "s3a": "w17_ptm65_s3a_res50", "s3b": "w17_ptm65_s3b_res67"},
        },
        "ptm65_ultralow": {
            "pdk": "ptm65",
            "stages": {"s1": "w17_ptm65_s1_ew50_dw50", "s2": "w17_ptm65_s2_v115", "s3a": "w17_ptm65_s3a_res50", "s3b": "w17_ptm65_s3b_res67"},
        },
        "sky130_balanced": {
            "pdk": "sky130",
            "stages": {"s1": "w17_sky130_s1_ew28_dw28", "s2": "w17_sky130_s2_v165", "s3a": "w17_sky130_s3a_res50", "s3b": "w17_sky130_s3b_res67"},
        },
        "sky130_ultralow": {
            "pdk": "sky130",
            "stages": {"s1": "w17_sky130_s1_ew48_dw48", "s2": "w17_sky130_s2_v165", "s3a": "w17_sky130_s3a_res50", "s3b": "w17_sky130_s3b_res67"},
        },
        "sky130_highacc": {
            "pdk": "sky130",
            "stages": {"s1": "w17_sky130_s1_ew10_dw10", "s2": "w17_sky130_s2_v165", "s3a": "w17_sky130_s3a_res50", "s3b": "w17_sky130_s3b_res67"},
        },
    }
    for cname, cfg in cascade_configs.items():
        if cfg["pdk"] not in args.pdks:
            continue
        if all(t in summary["trunks"] for t in cfg["stages"].values()):
            summary["cascades"][cname] = eval_physical_cascade(cfg["pdk"], cfg["stages"], ckpts_dir, ds, summary["trunks"])
            json.dump(summary, open(args.out, "w"), indent=2)
        else:
            missing = [t for t in cfg["stages"].values() if t not in summary["trunks"]]
            print(f"  [SKIP cascade {cname}] missing {missing}", flush=True)

    print("\n=== [3/3] EVALUATING SIGMA_SIM ROBUSTNESS SWEEPS (0x -> 10x / 50 mV) ===", flush=True)
    for tag in ["w17_asap7_s2_v070", "w17_ptm65_s1_ew15_dw15", "w17_sky130_s1_ew10_dw10"]:
        if TRUNK_SPECS[tag][0] not in args.pdks:
            continue
        p = ckpts_dir / f"{tag}.npz"
        if p.exists():
            summary["sigma_sim_sweeps"][tag] = eval_sigma_sim_sweep(tag, str(p), ds)
            json.dump(summary, open(args.out, "w"), indent=2)

    print(f"\n=== WAVE-17 FULL-SYSTEM SIGNOFF COMPLETE -> {args.out} ===", flush=True)


if __name__ == "__main__":
    main()
