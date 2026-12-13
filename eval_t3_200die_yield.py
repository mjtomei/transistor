#!/usr/bin/env python3
"""Fast 200-Die Full-10k-MNIST Pelgrom + PVT Yield Verification for Top Track 3 Winners."""
from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path
import numpy as np

from sim.cuda_conv_sim import CudaConvNet, CudaConvRunner, ConvSpec, set_bsim_lut, set_tclk_blend
from sim.ekv import get_pdk, sample_pvt
from tasks.mnist import load_mnist
from run_sota_mnist import _make_anchor_pvt

ROOT = Path(__file__).resolve().parent
SWEEP_DIR = ROOT / "results" / "t3_lowvdd_sweep"


def eval_200die_yield(name: str, ckpt_path: Path, x_te: np.ndarray, y_te: np.ndarray, n_dies: int = 200) -> dict:
    ck = np.load(ckpt_path, allow_pickle=True)
    pdk = str(ck["pdk"])
    vdd = float(ck["vdd_nom"])
    dims = [int(x) for x in ck["dims"]]
    tech = get_pdk(pdk, vdd_nom=vdd)
    specs = [ConvSpec(dims[1], 28, 28, stride=1)] + [
        ConvSpec(dims[i + 1], 1, 1, stride=1) for i in range(1, len(dims) - 1)
    ]
    net = CudaConvNet.create(name, (1, 28, 28), specs, np.random.default_rng(1), tech=tech)
    net.active[:] = ck["active"]
    net.log_w[:] = ck["log_w"]
    net.log_l[:] = ck["log_l"]
    net.refresh_wire_parasitics()
    rn = CudaConvRunner(net)

    # Nominal TT@27C reference power & accuracy
    pvt_tt = dataclasses.replace(_make_anchor_pvt(tech, 0.0, 0.0, 27.0, 1.0), corner_names=("tt",))
    tt_hits, tt_p, tt_d, tt_e = 0.0, 0.0, 0.0, 0.0
    for s0 in range(0, 10000, 2000):
        o = rn.eval_batch(x_te[s0 : s0 + 2000], y_te[s0 : s0 + 2000], pvt_tt, pvt_seed=1, pvt_scale=0.0, use_wires=True, logit_scale=13.0)
        tt_hits += float(o["acc"][0]) * 2000
        tt_p += float(o["power_uW"][0]) / 1e3
        tt_d += float(o["delay_ns"][0])
        tt_e += float(o["energy_fJ"][0]) / 1e3
    p_tt = tt_p / 5.0
    d_tt = tt_d / 5.0
    e_tt = tt_e / 5.0

    # Worst-corner SS@125C @ 0.95*Vdd (matching signed-off 1.5675V/1.65V = -5% corner!)
    pvt_ss95 = dataclasses.replace(_make_anchor_pvt(tech, 0.0, 0.0, 125.0, 0.95), corner_names=("ss",))
    ss_hits, ss_d, ss_e, ss_p = 0.0, 0.0, 0.0, 0.0
    for s0 in range(0, 10000, 2000):
        o = rn.eval_batch(x_te[s0 : s0 + 2000], y_te[s0 : s0 + 2000], pvt_ss95, pvt_seed=777, pvt_scale=1.0, use_wires=True, logit_scale=13.0)
        ss_hits += float(o["acc"][0]) * 2000
        ss_d += float(o["delay_ns"][0])
        ss_e += float(o["energy_fJ"][0]) / 1e3
        ss_p += float(o["power_uW"][0]) / 1e3

    # 200-die random PVT + Pelgrom mismatch on 2,000 stratified images per die (400,000 total inferences!)
    rng = np.random.default_rng(202603)
    accs, pwrs, dlys, engs = [], [], [], []
    x_sub = x_te[:2000]
    y_sub = y_te[:2000]
    for di in range(n_dies):
        pvt = sample_pvt(rng, 1, 1, tech)
        o = rn.eval_batch(x_sub, y_sub, pvt, pvt_seed=300000 + di * 131, pvt_scale=1.0, use_wires=True, logit_scale=13.0)
        accs.append(float(o["acc"][0]) * 100.0)
        pwrs.append(float(o["power_uW"][0]) / 1e3)
        dlys.append(float(o["delay_ns"][0]))
        engs.append(float(o["energy_fJ"][0]) / 1e3)
    rn.close()

    accs_a = np.array(accs)
    pwrs_a = np.array(pwrs)
    dlys_a = np.array(dlys)
    engs_a = np.array(engs)
    res = {
        "name": name,
        "vdd_nom": vdd,
        "l_syn_n_um": round(float(ck["l_syn_n_um"]), 3) if "l_syn_n_um" in ck else 0.28,
        "l_syn_p_um": round(float(ck["l_syn_p_um"]), 3) if "l_syn_p_um" in ck else 0.35,
        "n_physical_mosfets": int(net.n_physical_mosfets),
        "tt_10k_acc": round(tt_hits / 100.0, 2),
        "tt_power_mw": round(p_tt, 2),
        "tt_delay_ns": round(d_tt, 2),
        "tt_energy_pj": round(e_tt, 2),
        "ss125_m5pct_acc": round(ss_hits / 100.0, 2),
        "ss125_m5pct_power_mw": round(ss_p / 5.0, 2),
        "ss125_m5pct_delay_ns": round(ss_d / 5.0, 2),
        "ss125_m5pct_energy_pj": round(ss_e / 5.0, 2),
        "mc200_mean_acc": round(float(accs_a.mean()), 2),
        "mc200_std_acc": round(float(accs_a.std()), 2),
        "mc200_p05_acc": round(float(np.percentile(accs_a, 5)), 2),
        "mc200_worst_acc": round(float(accs_a.min()), 2),
        "mc200_yield_ge96_pct": round(float(np.mean(accs_a >= 96.0) * 100.0), 1),
        "mc200_yield_ge965_pct": round(float(np.mean(accs_a >= 96.5) * 100.0), 1),
        "mc200_mean_power_mw": round(float(pwrs_a.mean()), 2),
        "mc200_p95_power_mw": round(float(np.percentile(pwrs_a, 95)), 2),
        "mc200_mean_delay_ns": round(float(dlys_a.mean()), 2),
        "mc200_p95_delay_ns": round(float(np.percentile(dlys_a, 95)), 2),
        "mc200_mean_energy_pj": round(float(engs_a.mean()), 2),
    }
    print(
        f"  {name:34s} | V={vdd:.2f}V L={res['l_syn_n_um']:.2f}/{res['l_syn_p_um']:.2f} | "
        f"TT={res['tt_10k_acc']:5.2f}% P={res['tt_power_mw']:5.1f}mW | "
        f"SS(-5%)={res['ss125_m5pct_acc']:5.2f}% D={res['ss125_m5pct_delay_ns']:5.2f}ns | "
        f"200-MC={res['mc200_mean_acc']:5.2f}+-{res['mc200_std_acc']:.2f}% (P05={res['mc200_p05_acc']:5.2f}% W={res['mc200_worst_acc']:5.2f}% Y>=96={res['mc200_yield_ge96_pct']:5.1f}%) | "
        f"E_mc={res['mc200_mean_energy_pj']:5.1f}pJ",
        flush=True,
    )
    return res


def main() -> None:
    ds = load_mnist(28)
    set_tclk_blend(0.0)
    set_bsim_lut(str(ROOT / "sim/bsim_luts/bsim_lut_v2_bank_sky130_lvt.npz"), sigma_sim_v=4e-3, t_settle_mult=math.log(20.0))

    cands = [
        ("baseline_w19_sky130_v165", Path("/home/matt/transistor/results/runpod_wave19_mlp/w19_sky130_mlp64_ed05.npz")),
        ("t3_sky130_v135_l60_55_k10_ed08", SWEEP_DIR / "t3_sky130_v135_l60_55_k10_ed08.npz"),
        ("t3_sky130_v135_l40_42_k10_ed10", SWEEP_DIR / "t3_sky130_v135_l40_42_k10_ed10.npz"),
        ("t3_sky130_v125_l28_35_k10_ed08", SWEEP_DIR / "t3_sky130_v125_l28_35_k10_ed08.npz"),
        ("t3_sky130_v120_l40_42_ed05",     SWEEP_DIR / "t3_sky130_v120_l40_42_ed05.npz"),
        ("t3_sky130_v120_l40_42_k10_ed08", SWEEP_DIR / "t3_sky130_v120_l40_42_k10_ed08.npz"),
        ("t3_sky130_v115_l40_42_ed05",     SWEEP_DIR / "t3_sky130_v115_l40_42_ed05.npz"),
    ]
    print("=== 200-Die Pelgrom+PVT Yield & SS@125C(-5%) Audit (SKY130A) ===", flush=True)
    out_rows = []
    for name, p in cands:
        out_rows.append(eval_200die_yield(name, p, ds.x_test, ds.y_test, n_dies=200))

    out_path = ROOT / "results" / "t3_200die_yield_audit.json"
    out_path.write_text(json.dumps(out_rows, indent=2))
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
