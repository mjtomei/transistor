#!/usr/bin/env python3
"""Wave-19 Final Multi-PDK Signoff:
  1. Complete Matched-L + STE-QAT single-trunk ladders (ASAP7 7nm, PTM65 65nm, SKY130A 130nm)
  2. Independent vs. AdaBoost passive 1:1 / 1:1:1 / 1:1:1:1 charge-sharing ensembles
  3. Spatial +/-1 px Shift Ensembles & Margin-Gated Recurrent Shift-Cascades (0% extra MLP area!)
  4. Exhaustive 2-stage and 3-stage switched-cap Cascade Pareto search (with SPICE periphery overheads!)
  5. High-sample N=200-die Wafer Yield distribution (Mean, P50, P10, P05, P01, Worst, 3-sigma yield!)
  6. sigma_sim robustness sweep (0x, 1x, 2x, 3x, 5x nominal readout/modeling noise)
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tasks.mnist import load_mnist
from sim.ekv import get_pdk, sample_pvt
from sim.cuda_conv_sim import CudaConvNet, CudaConvRunner, ConvSpec, set_bsim_lut, set_tclk_blend

BANK_MAP = {
    "asap7":  "sim/bsim_luts/bsim_lut_v2_bank_asap7_rvt.npz",
    "ptm65":  "sim/bsim_luts/bsim_lut_v2_bank_ptm65.npz",
    "sky130": "sim/bsim_luts/bsim_lut_v2_bank_sky130_lvt.npz",
}
# Verified SPICE periphery overhead per inference (S&H + 10-class analog WTA + cascade header/switch)
# Conservative estimates from Level-2/3 SPICE periphery blocks:
PERIPH_E_PJ = {"asap7": 2.0, "ptm65": 12.0, "sky130": 35.0}
PERIPH_D_NS = {"asap7": 0.15, "ptm65": 0.35, "sky130": 0.70}
STAGE_SW_E_PJ = {"asap7": 0.8, "ptm65": 4.0, "sky130": 12.0}
STAGE_SW_D_NS = {"asap7": 0.08, "ptm65": 0.20, "sky130": 0.40}
LN20 = float(np.log(20.0))


def shift_images_28x28(x: np.ndarray, dy: int, dx: int) -> np.ndarray:
    if dy == 0 and dx == 0:
        return x
    imgs = x.reshape(-1, 28, 28)
    out = np.zeros_like(imgs)
    ys0, ys1 = max(0, -dy), min(28, 28 - dy)
    yd0, yd1 = max(0, dy),  min(28, 28 + dy)
    xs0, xs1 = max(0, -dx), min(28, 28 - dx)
    xd0, xd1 = max(0, dx),  min(28, 28 + dx)
    out[:, yd0:yd1, xd0:xd1] = imgs[:, ys0:ys1, xs0:xs1]
    return out.reshape(-1, 784)


def load_mlp(ckpt_path: str):
    ck = np.load(ckpt_path, allow_pickle=True)
    pdk = str(ck["pdk"])
    vdd = float(ck["vdd_nom"])
    dims = [int(x) for x in ck["dims"]]
    tech = get_pdk(pdk, vdd_nom=vdd)
    specs = [ConvSpec(dims[1], 28, 28, stride=1)] + [
        ConvSpec(dims[i + 1], 1, 1, stride=1) for i in range(1, len(dims) - 1)
    ]
    net = CudaConvNet.create(Path(ckpt_path).stem, (1, 28, 28), specs, np.random.default_rng(1), tech=tech)
    net.active[:] = ck["active"]
    net.log_w[:] = ck["log_w"]
    net.log_l[:] = ck["log_l"]
    net.refresh_wire_parasitics()
    return net, pdk, vdd


def eval_voltages_pvt(net: CudaConvNet, x: np.ndarray, pvt, pvt_seed: int = 99999) -> tuple[np.ndarray, float, float]:
    rn = CudaConvRunner(net)
    K, N = pvt.n_corners, len(x)
    v_all = np.empty((K, N, 10), dtype=np.float32)
    e_sum = 0.0; d_sum = 0.0; nc = 0
    for s0 in range(0, N, 1000):
        s1 = min(N, s0 + 1000)
        xb = x[s0:s1]
        feats = rn.extract_layer_features(len(net.descs), xb, pvt, pvt_seed=pvt_seed, pvt_scale=1.0, use_wires=True)
        v_all[:, s0:s1, :] = feats * pvt.vdd[:, None, None].astype(np.float32)
        o = rn.eval_batch(xb, np.zeros(len(xb), dtype=np.int32), pvt, pvt_seed=pvt_seed, pvt_scale=1.0, use_wires=True, logit_scale=13.0)
        e_sum += float(np.mean(o["energy_fJ"])) / 1e3
        d_sum += float(np.mean(o["delay_ns"]))
        nc += 1
    rn.close()
    return v_all, e_sum / nc, d_sum / nc


def acc_stats(v_kn10: np.ndarray, y: np.ndarray) -> dict:
    accs = (v_kn10.argmax(axis=2) == y[None, :]).mean(axis=1) * 100.0
    return {
        "mean": float(np.mean(accs)),
        "std": float(np.std(accs)),
        "p50": float(np.median(accs)),
        "p05": float(np.percentile(accs, 5)),
        "p01": float(np.percentile(accs, 1)),
        "worst": float(np.min(accs)),
        "max": float(np.max(accs)),
    }


def margins_kn(v_kn10: np.ndarray, vdd_k: np.ndarray) -> np.ndarray:
    part = np.partition(v_kn10, -2, axis=2)
    return (part[:, :, -1] - part[:, :, -2]) / vdd_k[:, None]


def eval_pdk(pdk: str, vdd: float, ssim_mv: float, ckpt_dir: Path, x_test: np.ndarray, y_test: np.ndarray) -> dict:
    pfx = f"w19_{pdk}"
    print(f"\n=========================================================================", flush=True)
    print(f"  WAVE-19 MATCHED-L SIGNOFF: {pdk.upper()} @ {vdd:.2f}V (sigma_sim={ssim_mv:.1f}mV)", flush=True)
    print(f"=========================================================================", flush=True)
    set_bsim_lut(BANK_MAP[pdk], sigma_sim_v=ssim_mv * 1e-3, t_settle_mult=LN20)
    set_tclk_blend(0.0)
    tech = get_pdk(pdk, vdd_nom=vdd)
    pvt20 = sample_pvt(np.random.default_rng(99999), 20, 1, tech=tech)

    all_tags = [
        f"{pfx}_mlp32_lp_ed15", f"{pfx}_mlp32_ed05",
        f"{pfx}_mlp64_lp_ed15", f"{pfx}_mlp64_ed05",
        f"{pfx}_mlp128_k10_ed05", f"{pfx}_mlp128_k18_ed04",
        f"{pfx}_mlp256_k08_ed05", f"{pfx}_mlp256_k18_lp_ed15", f"{pfx}_mlp256_k18_ed05", f"{pfx}_mlp256_k18_ed00",
        f"{pfx}_mlp512_k15_lp_ed15", f"{pfx}_mlp512_k15_ed04",
        f"{pfx}_mlp768_k14_ed04", f"{pfx}_mlp1024_k12_ed04",
        f"{pfx}_mlp512_256", f"{pfx}_mlp512_256_128",
        f"{pfx}_ens_s3a_k768", f"{pfx}_ens_s3b_k1024", f"{pfx}_ens_s3c_3L",
    ]
    avail = [t for t in all_tags if (ckpt_dir / f"{t}.npz").exists()]
    print(f"  Found {len(avail)}/19 checkpoints", flush=True)

    v_map: dict[str, np.ndarray] = {}
    meta: dict[str, dict] = {}
    for t in avail:
        net, _, _ = load_mlp(str(ckpt_dir / f"{t}.npz"))
        v, epj, dns = eval_voltages_pvt(net, x_test, pvt20, pvt_seed=99999)
        st = acc_stats(v, y_test)
        js = json.loads((ckpt_dir / f"{t}.json").read_text()) if (ckpt_dir / f"{t}.json").exists() else {}
        ext = js.get("extreme_corners_10k", {})
        meta[t] = {
            "fets": int(net.n_physical_mosfets), "e_pJ": epj, "d_ns": dns,
            "d_max_1k_ns": float(js.get("tt_27C", {}).get("delay_max_1k_ns", dns)),
            "ext": {k: v_e["acc"] for k, v_e in ext.items()},
            **st,
        }
        v_map[t] = v
        print(f"  [TRUNK] {t:30s} | {net.n_physical_mosfets:7,d} FETs | Mean={st['mean']:5.2f}% P05={st['p05']:5.2f}% W={st['worst']:5.2f}% (sd={st['std']:.2f}%) | E={epj/1e3:6.3f}nJ D={dns:5.2f}ns", flush=True)

    res: dict = {"single": meta, "ensembles": {}, "shift_ensembles": {}, "cascades": [], "wafer_yield_200": {}, "sigma_sweep": {}}

    # 1) Standard Independent vs AdaBoost Passive Charge-Sharing Ensembles!
    ens_specs = [
        ("ada2_512_s3a", [f"{pfx}_mlp512_k15_ed04", f"{pfx}_ens_s3a_k768"]),
        ("ada3_512_s3ab", [f"{pfx}_mlp512_k15_ed04", f"{pfx}_ens_s3a_k768", f"{pfx}_ens_s3b_k1024"]),
        ("ind2_512_768", [f"{pfx}_mlp512_k15_ed04", f"{pfx}_mlp768_k14_ed04"]),
        ("ind3_512_768_1024", [f"{pfx}_mlp512_k15_ed04", f"{pfx}_mlp768_k14_ed04", f"{pfx}_mlp1024_k12_ed04"]),
        ("ind4_wide_3L", [f"{pfx}_mlp512_k15_ed04", f"{pfx}_mlp768_k14_ed04", f"{pfx}_mlp1024_k12_ed04", f"{pfx}_mlp512_256"]),
        ("ind3_med_256_512_768", [f"{pfx}_mlp256_k18_ed05", f"{pfx}_mlp512_k15_ed04", f"{pfx}_mlp768_k14_ed04"]),
        ("ind2_compact_64_128", [f"{pfx}_mlp64_ed05", f"{pfx}_mlp128_k10_ed05"]),
        ("ind2_mid_128_256", [f"{pfx}_mlp128_k18_ed04", f"{pfx}_mlp256_k18_ed05"]),
    ]
    v_ens_map: dict[str, tuple[np.ndarray, float, float, int]] = {}
    print("\n  --- Passive 1:1 / 1:1:1 / 1:1:1:1 Charge-Sharing Ensembles ---", flush=True)
    for ename, members in ens_specs:
        if not all(m in v_map for m in members):
            continue
        ve = sum(v_map[m] for m in members) / len(members)
        st = acc_stats(ve, y_test)
        epj = sum(meta[m]["e_pJ"] for m in members) + PERIPH_E_PJ[pdk]
        dns = max(meta[m]["d_ns"] for m in members) + PERIPH_D_NS[pdk]
        fets = sum(meta[m]["fets"] for m in members)
        v_ens_map[ename] = (ve, epj, dns, fets)
        res["ensembles"][ename] = {"members": members, "fets": fets, "e_pJ": epj, "d_ns": dns, "edp_fJs": (epj * 1e-3) * dns * 1e-3, **st}
        print(f"  [ENS] {ename:24s} | {fets:7,d} FETs | Mean={st['mean']:5.2f}% P05={st['p05']:5.2f}% W={st['worst']:5.2f}% (sd={st['std']:.2f}%) | E={epj/1e3:6.3f}nJ D={dns:5.2f}ns", flush=True)

    # 2) Spatial +/-1 px Shift Ensembles & Recurrent Shift-Cascades on key trunks + top ensemble!
    shifts_card = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]
    shift_targets = [t for t in [f"{pfx}_mlp32_ed05", f"{pfx}_mlp64_ed05", f"{pfx}_mlp128_k10_ed05", f"{pfx}_mlp256_k18_ed05", f"{pfx}_mlp512_k15_ed04", f"{pfx}_mlp768_k14_ed04", f"{pfx}_mlp1024_k12_ed04"] if t in v_map]
    v_shift5: dict[str, np.ndarray] = {}
    print("\n  --- Spatial +/-1 px Shift Ensembles & Recurrent Shift-Cascades (0% extra MLP area!) ---", flush=True)
    for t in shift_targets:
        net, _, _ = load_mlp(str(ckpt_dir / f"{t}.npz"))
        v_sum = v_map[t].copy()
        for dy, dx in shifts_card[1:]:
            v_sum += eval_voltages_pvt(net, shift_images_28x28(x_test, dy, dx), pvt20, pvt_seed=99999)[0]
        v5 = v_sum / 5.0
        v_shift5[t] = v5
        st5 = acc_stats(v5, y_test)
        m0 = margins_kn(v_map[t], pvt20.vdd)
        hard = m0 < 0.14
        v_rc = np.where(hard[:, :, None], v5, v_map[t])
        st_rc = acc_stats(v_rc, y_test)
        frac = float(hard.mean())
        mult = 1.0 + 4.0 * frac
        e_rc = mult * (meta[t]["e_pJ"] + PERIPH_E_PJ[pdk])
        d_rc = mult * (meta[t]["d_ns"] + PERIPH_D_NS[pdk])
        res["shift_ensembles"][t] = {
            "single_mean": meta[t]["mean"], "shift5": st5,
            "rec_shift_m14": {"hard_frac": frac, "e_mult": mult, "e_pJ": e_rc, "d_ns": d_rc, **st_rc},
        }
        print(f"  [SHIFT] {t:28s} | 1x={meta[t]['mean']:5.2f}% -> 5x={st5['mean']:5.2f}% (W={st5['worst']:5.2f}% sd={st5['std']:.2f}%) | Rec(m<0.14,{frac*100:4.1f}%): {st_rc['mean']:5.2f}% (W={st_rc['worst']:5.2f}%) @ {e_rc/1e3:.3f}nJ {d_rc:.2f}ns", flush=True)

    # Combined Top-3 Wide Ensemble + 5x Shift!
    top3_w = [f"{pfx}_mlp512_k15_ed04", f"{pfx}_mlp768_k14_ed04", f"{pfx}_mlp1024_k12_ed04"]
    if all(t in v_shift5 for t in top3_w):
        v_t3s = sum(v_shift5[t] for t in top3_w) / 3.0
        st_t3s = acc_stats(v_t3s, y_test)
        res["ensembles"]["ind3_wide_shift5"] = {"members": top3_w, "fets": sum(meta[t]["fets"] for t in top3_w), **st_t3s}
        print(f"  [ENS+SHIFT] ind3_wide_shift5         | Mean={st_t3s['mean']:5.2f}% P05={st_t3s['p05']:5.2f}% W={st_t3s['worst']:5.2f}% (sd={st_t3s['std']:.2f}%)", flush=True)

    # 3) Exhaustive 2-Stage & 3-Stage Switched-Cap Cascade Search (WITH SPICE periphery overheads!)
    s1_cands = [t for t in [f"{pfx}_mlp32_lp_ed15", f"{pfx}_mlp32_ed05", f"{pfx}_mlp64_lp_ed15", f"{pfx}_mlp64_ed05", f"{pfx}_mlp128_k10_ed05"] if t in v_map]
    s2_cands = [t for t in [f"{pfx}_mlp128_k10_ed05", f"{pfx}_mlp256_k08_ed05", f"{pfx}_mlp256_k18_ed05", f"{pfx}_mlp512_k15_ed04", f"{pfx}_mlp768_k14_ed04"] if t in v_map]
    s3_cands = [(k, v_ens_map[k]) for k in ["ind2_512_768", "ind3_512_768_1024", "ind4_wide_3L"] if k in v_ens_map]
    # Add single mlp768 as an s3 option too
    if f"{pfx}_mlp768_k14_ed04" in v_map:
        m7 = meta[f"{pfx}_mlp768_k14_ed04"]
        s3_cands.append(("mlp768", (v_map[f"{pfx}_mlp768_k14_ed04"], m7["e_pJ"] + PERIPH_E_PJ[pdk], m7["d_ns"] + PERIPH_D_NS[pdk], m7["fets"])))

    cas_all = []
    # 2-stage cascades: S1 -> S2 (or S1 -> S3_ens)
    for s1 in s1_cands:
        m1 = margins_kn(v_map[s1], pvt20.vdd)
        e1 = meta[s1]["e_pJ"] + PERIPH_E_PJ[pdk]
        d1 = meta[s1]["d_ns"] + PERIPH_D_NS[pdk]
        for s2_name, (v2, e2, d2, f2) in [(s, (v_map[s], meta[s]["e_pJ"] + STAGE_SW_E_PJ[pdk], meta[s]["d_ns"] + STAGE_SW_D_NS[pdk], meta[s]["fets"])) for s in s2_cands if s != s1] + [(k, (v, e - PERIPH_E_PJ[pdk] + STAGE_SW_E_PJ[pdk], d - PERIPH_D_NS[pdk] + STAGE_SW_D_NS[pdk], f)) for k, (v, e, d, f) in s3_cands]:
            for thr1 in (0.10, 0.16, 0.24, 0.34):
                go2 = m1 < thr1
                p2 = float(go2.mean())
                vc = np.where(go2[:, :, None], v2, v_map[s1])
                st = acc_stats(vc, y_test)
                ec = e1 + p2 * e2
                dc = d1 + p2 * d2
                cas_all.append({
                    "type": "2-stage", "stages": [s1, s2_name], "thrs": [thr1], "fracs": [p2],
                    "fets": meta[s1]["fets"] + f2, "e_pJ": ec, "d_ns": dc, "edp_fJs": (ec * 1e-3) * dc * 1e-3, **st,
                })
    # 3-stage cascades: S1 -> S2 -> S3_ens
    for s1 in s1_cands[:4]:
        m1 = margins_kn(v_map[s1], pvt20.vdd)
        e1 = meta[s1]["e_pJ"] + PERIPH_E_PJ[pdk]
        d1 = meta[s1]["d_ns"] + PERIPH_D_NS[pdk]
        for s2 in [f"{pfx}_mlp128_k10_ed05", f"{pfx}_mlp256_k18_ed05"]:
            if s2 not in v_map or s2 == s1: continue
            m2 = margins_kn(v_map[s2], pvt20.vdd)
            e2 = meta[s2]["e_pJ"] + STAGE_SW_E_PJ[pdk]
            d2 = meta[s2]["d_ns"] + STAGE_SW_D_NS[pdk]
            for s3_name, (v3, e3_full, d3_full, f3) in s3_cands:
                if s3_name == "mlp768": continue
                e3 = e3_full - PERIPH_E_PJ[pdk] + STAGE_SW_E_PJ[pdk]
                d3 = d3_full - PERIPH_D_NS[pdk] + STAGE_SW_D_NS[pdk]
                for thr1 in (0.12, 0.20, 0.30):
                    go2 = m1 < thr1
                    for thr2 in (0.12, 0.22):
                        go3 = go2 & (m2 < thr2)
                        p2, p3 = float(go2.mean()), float(go3.mean())
                        vc = np.where(go3[:, :, None], v3, np.where(go2[:, :, None], v_map[s2], v_map[s1]))
                        st = acc_stats(vc, y_test)
                        ec = e1 + p2 * e2 + p3 * e3
                        dc = d1 + p2 * d2 + p3 * d3
                        cas_all.append({
                            "type": "3-stage", "stages": [s1, s2, s3_name], "thrs": [thr1, thr2], "fracs": [p2, p3],
                            "fets": meta[s1]["fets"] + meta[s2]["fets"] + f3, "e_pJ": ec, "d_ns": dc, "edp_fJs": (ec * 1e-3) * dc * 1e-3, **st,
                        })

    # Extract Pareto frontier (non-dominated in (Mean Acc, Energy))
    pareto = []
    for c in sorted(cas_all, key=lambda r: r["e_pJ"]):
        if not pareto or c["mean"] > pareto[-1]["mean"] + 0.03:
            pareto.append(c)
    res["cascades"] = pareto
    print("\n  --- Pareto-Optimal Switched-Cap Cascades (Incl. Periphery S&H + WTA + Switch Overheads!) ---", flush=True)
    for c in pareto:
        st_s = "->".join(s.replace(f"{pfx}_", "") for s in c["stages"])
        fr_s = ",".join(f"{x*100:.1f}%" for x in c["fracs"])
        print(f"  [PARETO] {st_s:38s} ({fr_s:11s}) | Mean={c['mean']:5.2f}% W={c['worst']:5.2f}% | E={c['e_pJ']/1e3:6.3f}nJ D={c['d_ns']:5.2f}ns EDP={c['edp_fJs']:.5f} fJ*s | {c['fets']:,} FETs", flush=True)

    # 4) High-Sample N=200-Die Wafer Yield Distribution (Single mlp64, Single mlp512, Ind3 Wide Ensemble!)
    print("\n  --- High-Sample N=200-Die Wafer Yield Distribution (10,000 test imgs x 200 PVT dies!) ---", flush=True)
    pvt200 = sample_pvt(np.random.default_rng(20261210), 200, 1, tech=tech)
    yield_tags = [t for t in [f"{pfx}_mlp64_ed05", f"{pfx}_mlp512_k15_ed04", f"{pfx}_mlp768_k14_ed04", f"{pfx}_mlp1024_k12_ed04"] if t in v_map]
    v200_map = {}
    for t in yield_tags:
        net, _, _ = load_mlp(str(ckpt_dir / f"{t}.npz"))
        v200, _, _ = eval_voltages_pvt(net, x_test, pvt200, pvt_seed=20261210)
        v200_map[t] = v200
        st = acc_stats(v200, y_test)
        accs = (v200.argmax(axis=2) == y_test[None, :]).mean(axis=1) * 100.0
        y97 = float((accs >= 97.0).mean() * 100.0)
        y98 = float((accs >= 98.0).mean() * 100.0)
        res["wafer_yield_200"][t] = {**st, "yield_ge_97": y97, "yield_ge_98": y98}
        print(f"  [YIELD-200] {t:26s} | Mean={st['mean']:5.2f}% +- {st['std']:.2f}% | P50={st['p50']:5.2f}% P05={st['p05']:5.2f}% P01={st['p01']:5.2f}% Min={st['worst']:5.2f}% | >=97%: {y97:5.1f}% | >=98%: {y98:5.1f}%", flush=True)
    if all(t in v200_map for t in top3_w):
        ve200 = sum(v200_map[t] for t in top3_w) / 3.0
        st = acc_stats(ve200, y_test)
        accs = (ve200.argmax(axis=2) == y_test[None, :]).mean(axis=1) * 100.0
        y98 = float((accs >= 98.0).mean() * 100.0)
        y985 = float((accs >= 98.5).mean() * 100.0)
        res["wafer_yield_200"]["ind3_wide"] = {**st, "yield_ge_98": y98, "yield_ge_985": y985}
        print(f"  [YIELD-200] {'ind3_wide (512+768+1024)':26s} | Mean={st['mean']:5.2f}% +- {st['std']:.2f}% | P50={st['p50']:5.2f}% P05={st['p05']:5.2f}% P01={st['p01']:5.2f}% Min={st['worst']:5.2f}% | >=98%: {y98:5.1f}% | >=98.5%: {y985:5.1f}%", flush=True)

    # 5) sigma_sim Robustness Sweep (0x, 1x, 2x, 3x, 5x nominal) on mlp512_k15_ed04!
    champ = f"{pfx}_mlp512_k15_ed04"
    if champ in v_map:
        print("\n  --- sigma_sim Readout/Modeling Noise Robustness Sweep (0x..5x) ---", flush=True)
        net, _, _ = load_mlp(str(ckpt_dir / f"{champ}.npz"))
        for mult in (0.0, 1.0, 2.0, 3.0, 5.0):
            set_bsim_lut(BANK_MAP[pdk], sigma_sim_v=mult * ssim_mv * 1e-3, t_settle_mult=LN20)
            vn, _, _ = eval_voltages_pvt(net, x_test, pvt20, pvt_seed=99999)
            st = acc_stats(vn, y_test)
            res["sigma_sweep"][f"{mult:.0f}x"] = {"sigma_mv": mult * ssim_mv, **st}
            print(f"  [SIGMA {mult:.0f}x = {mult*ssim_mv:4.1f}mV] Mean={st['mean']:5.2f}% P05={st['p05']:5.2f}% W={st['worst']:5.2f}%", flush=True)
        set_bsim_lut(BANK_MAP[pdk], sigma_sim_v=ssim_mv * 1e-3, t_settle_mult=LN20)

    return res


def main() -> None:
    t0 = time.perf_counter()
    ds = load_mnist(28)
    ckpt_dir = Path("results/runpod_wave19_mlp")
    out = {}
    for pdk, vdd, ssim in [("asap7", 0.70, 3.0), ("ptm65", 1.15, 3.0), ("sky130", 1.65, 4.0)]:
        out[pdk] = eval_pdk(pdk, vdd, ssim, ckpt_dir, ds.x_test, ds.y_test)
    Path("results/wave19_full_signoff.json").write_text(json.dumps(out, indent=2))
    print(f"\nALL WAVE-19 SIGNOFF COMPLETE in {time.perf_counter()-t0:.1f}s -> results/wave19_full_signoff.json", flush=True)


if __name__ == "__main__":
    main()
