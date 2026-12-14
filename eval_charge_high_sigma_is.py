#!/usr/bin/env python3
"""Exact Mixture Importance-Sampling High-Sigma (3σ–6σ) Parametric Yield & ±3σ Corner Auditor
for Zero-DC Charge-Domain Single Chips and Passive Charge-Summed Ensembles (SKY130A 130 nm).

Mirrors `eval_high_sigma_is.py` on `main` (commit 51a299d) for Charge-Domain physics:
  Target global prior p(z_cap, z_sys, V):
    - z_cap ~ N(0, 1): global foundry MoM capacitor process corner (cvpp5_cor, sigma_cap = 5.0% -> ±15% at ±3σ)
    - z_sys ~ N(0, 1): global systematic comparator offset / corner drift (sigma_sys = 4.0 mV -> ±12 mV at ±3σ)
    - Vdd ~ Uniform(0.95, 1.05) * Vdd_nom (1.35 V ± 5%)
    - Local per-device foundry mismatch drawn from exact Xyce-calibrated priors:
        * StrongARM Pelgrom offset sigma_Vos = 12.3 mV (measured pfet_01v8 RVT L=0.25um in tt_mm)
        * Exact Vos_sys(vcm) = -6.8 + 11.5*(vcm - 0.06) mV + exact L1/L2 C_gnd skew (-9.7 / -20.6 fF)
        * Foundry cap_vpp_02p4x04p6 mismatch 0.80%/sqrt(k) + per-rail C_par asymmetry (2.0%)

  5-component 2D Gaussian mixture proposal q(z_cap, z_sys) out to ~7σ with exact likelihood-ratio weights
  w_i = p(z_i) / q(z_i), computing unbiased DPM, 95% UB, Yield %, Nines (-log10 P_fail), and Effective Sigma,
  plus a full deterministic 27-corner ±3σ matrix ({0, ±3σ} x {0, ±3σ} x {0.95, 1.00, 1.05} Vdd)!
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from tasks.mnist import load_mnist
from train_charge_v2_gpu import V2_SPECS

# Identical 5-component 2D Gaussian mixture proposal out to ~7σ as main's eval_high_sigma_is.py
PROPOSAL_MIX = [
    (0.20,  0.0,  0.0, 2.0),   # Body + 2-3σ ring
    (0.30, -3.2, +3.2, 1.5),   # Low-C / +Vos tail (out to ~7σ)
    (0.30, +3.2, -3.2, 1.5),   # High-C / -Vos tail (out to ~7σ)
    (0.10, -3.0, -3.0, 1.5),   # Worst-case Low-C / -Vos corner tail (SS-like)
    (0.10, +3.0, +3.0, 1.5),   # High-C / +Vos corner tail (FF-like)
]


def norm2d_pdf(z1: np.ndarray, z2: np.ndarray, m1: float, m2: float, sd: float) -> np.ndarray:
    inv_v = 1.0 / (sd * sd)
    r2 = (z1 - m1) ** 2 + (z2 - m2) ** 2
    return (inv_v / (2.0 * math.pi)) * np.exp(-0.5 * r2 * inv_v)


def inv_norm_cdf(p: float) -> float:
    if p <= 0.0:
        return -9.0
    if p >= 1.0:
        return 9.0
    if p < 0.5:
        return -inv_norm_cdf(1.0 - p)
    lo, hi = 0.0, 9.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if 0.5 * (1.0 + math.erf(mid / math.sqrt(2.0))) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def load_members(npz_paths: list[Path], spec: dict, dev: torch.device):
    c_u = spec["c_u_ff"]
    members = []
    tot_caps = 0
    tot_h = 0
    for p in npz_paths:
        ck = np.load(p, allow_pickle=True)
        W1 = torch.tensor(ck["W1_int"].astype(np.float32), device=dev)
        b1 = torch.tensor(ck["b1_int"].astype(np.float32), device=dev)
        W2 = torch.tensor(ck["W2_int"].astype(np.float32), device=dev)
        b2 = torch.tensor(ck["b2_int"].astype(np.float32), device=dev)
        Wp1, Wm1 = F.relu(W1), F.relu(-W1)
        bp1, bm1 = F.relu(b1), F.relu(-b1)
        Wp2, Wm2 = F.relu(W2), F.relu(-W2)
        bp2, bm2 = F.relu(b2), F.relu(-b2)
        n1 = torch.maximum(Wp1.sum(0) + bp1, Wm1.sum(0) + bm1).clamp(min=1.0)
        n2 = torch.maximum(Wp2.sum(0) + bp2, Wm2.sum(0) + bm2).clamp(min=1.0)
        cp1_u = float(ck["c_par1_ff"]) / c_u
        cp2_u = float(ck["c_par2_ff"]) / c_u
        tot_caps += int(
            np.abs(ck["W1_int"]).sum() + np.abs(ck["b1_int"]).sum() + ck["pad1_p"].sum() + ck["pad1_m"].sum()
            + np.abs(ck["W2_int"]).sum() + np.abs(ck["b2_int"]).sum() + ck["pad2_p"].sum() + ck["pad2_m"].sum()
        )
        tot_h += int(W1.shape[1])
        members.append((Wp1, Wm1, bp1, bm1, n1, cp1_u, Wp2, Wm2, bp2, bm2, n2, cp2_u))
    return members, tot_caps, tot_h


@torch.no_grad()
def forward_charge_die(
    members, x_te: torch.Tensor, spec: dict,
    z_cap: float, z_sys: float, v_sc: float,
    g: torch.Generator | None,
    sigma_cap_frac: float = 0.05,
    sigma_sys_mv: float = 4.0,
) -> torch.Tensor:
    dev = x_te.device
    vdd = spec["vdd_nom"]
    c_u = spec["c_u_ff"]
    c0_f = spec["c0_par_ff"] / c_u
    sig_c = spec["sigma_c_unit"]
    sig_vos = spec["sigma_vos_mv"] * 1e-3 / vdd
    sk1_u = spec["l1_cpar_skew_ff"] / c_u
    sk2_u = spec["l2_cpar_skew_ff"] / c_u
    vos0 = spec["vos_sys0_mv"] * 1e-3 / vdd
    vos_sl = spec["vos_vcm_slope"] * 1e-3

    c_sc = max(0.45, 1.0 + sigma_cap_frac * z_cap)
    sys_os = (sigma_sys_mv * z_sys * 1e-3) / (vdd * v_sc)

    num_p = torch.zeros((x_te.shape[0], 10), device=dev)
    num_m = torch.zeros((x_te.shape[0], 10), device=dev)
    den_p = torch.zeros((1, 10), device=dev)
    den_m = torch.zeros((1, 10), device=dev)

    for Wp1, Wm1, bp1, bm1, n1, cp1_u, Wp2, Wm2, bp2, bm2, n2, cp2_u in members:
        h_dim = Wp1.shape[1]
        if g is not None:
            def rc(m):
                return torch.randn(m.shape, generator=g, device=dev) * sig_c / m.clamp(min=1.0).sqrt()
            Wp1e, Wm1e = Wp1 * (1.0 + rc(Wp1)), Wm1 * (1.0 + rc(Wm1))
            bp1e, bm1e = bp1 * (1.0 + rc(bp1)), bm1 * (1.0 + rc(bm1))
            Wp2e, Wm2e = Wp2 * (1.0 + rc(Wp2)), Wm2 * (1.0 + rc(Wm2))
            bp2e, bm2e = bp2 * (1.0 + rc(bp2)), bm2 * (1.0 + rc(bm2))
            vos1 = torch.randn((1, h_dim), generator=g, device=dev) * (sig_vos / v_sc) + sys_os
            a1 = torch.randn((1, h_dim), generator=g, device=dev) * 0.02
            a2 = torch.randn((1, 10), generator=g, device=dev) * 0.02
        else:
            Wp1e, Wm1e, bp1e, bm1e = Wp1, Wm1, bp1, bm1
            Wp2e, Wm2e, bp2e, bm2e = Wp2, Wm2, bp2, bm2
            vos1 = sys_os
            a1 = 0.0
            a2 = 0.0

        d1p = n1 * (1.0 + c0_f) + (cp1_u / c_sc) * (1.0 + a1) + 0.5 * (sk1_u / c_sc)
        d1m = n1 * (1.0 + c0_f) + (cp1_u / c_sc) * (1.0 - a1) - 0.5 * (sk1_u / c_sc)
        vhp = (x_te @ Wp1e + bp1e) / d1p
        vhm = (x_te @ Wm1e + bm1e) / d1m
        vcm1 = 0.5 * (vhp + vhm)
        vos_cm = vos0 + vos_sl * (vcm1 - 0.044)
        h1 = ((vhp - vhm) - vos_cm + vos1 > 0.0).float()

        # Passive capacitive charge sharing across shorted L2 o2p_k / o2m_k rails!
        num_p = num_p + (h1 @ Wp2e + bp2e)
        num_m = num_m + (h1 @ Wm2e + bm2e)
        den_p = den_p + (n2 * (1.0 + c0_f) + (cp2_u / c_sc) * (1.0 + a2) + 0.5 * (sk2_u / c_sc))
        den_m = den_m + (n2 * (1.0 + c0_f) + (cp2_u / c_sc) * (1.0 - a2) - 0.5 * (sk2_u / c_sc))

    return num_p / den_p - num_m / den_m


@torch.no_grad()
def audit_candidate(
    tag: str, ckpt_paths: list[Path], x_te: torch.Tensor, y_te: torch.Tensor,
    spec: dict, n_is: int = 1000, n_c3_seeds: int = 20, seed: int = 202699,
) -> dict:
    dev = x_te.device
    t0 = time.perf_counter()
    members, tot_caps, tot_h = load_members(ckpt_paths, spec, dev)
    K = len(ckpt_paths)

    # 1. Nominal zero-mismatch TT accuracy
    dv2_nom = forward_charge_die(members, x_te, spec, 0.0, 0.0, 1.0, None)
    nom_acc = float((dv2_nom.argmax(1) == y_te).float().mean().item() * 100.0)

    # 2. Deterministic ±3σ Corner Matrix (27 corners: {0, ±3σ}_cap x {0, ±3σ}_sys x {0.95, 1.00, 1.05} Vdd, x n_c3_seeds local mismatch!)
    g_c3 = torch.Generator(device=dev).manual_seed(seed + 777)
    corner_stats = []
    for zc in (-3.0, 0.0, +3.0):
        for zs in (-3.0, 0.0, +3.0):
            for vs in (0.95, 1.00, 1.05):
                accs = []
                for _ in range(n_c3_seeds):
                    dv2 = forward_charge_die(members, x_te, spec, zc, zs, vs, g_c3)
                    accs.append(float((dv2.argmax(1) == y_te).float().mean().item() * 100.0))
                a = np.array(accs)
                corner_stats.append({
                    "z_cap": zc, "z_sys": zs, "vdd_scale": vs,
                    "mean": round(float(a.mean()), 2), "std": round(float(a.std()), 2),
                    "p05": round(float(np.percentile(a, 5)), 2), "min": round(float(a.min()), 2),
                })
    worst_3sig_mean = min(corner_stats, key=lambda r: r["mean"])
    worst_3sig_min = min(corner_stats, key=lambda r: r["min"])
    ss_3sig = [r for r in corner_stats if r["z_cap"] == -3.0 and r["z_sys"] == -3.0 and r["vdd_scale"] == 0.95][0]
    tt_0sig = [r for r in corner_stats if r["z_cap"] == 0.0 and r["z_sys"] == 0.0 and r["vdd_scale"] == 1.00][0]

    # 3. High-Sigma Mixture Importance Sampling (N = n_is dies out to ~7σ!)
    rng = np.random.default_rng(seed)
    pis = np.array([c[0] for c in PROPOSAL_MIX], dtype=np.float64)
    pis /= pis.sum()
    comp_ids = rng.choice(len(PROPOSAL_MIX), size=n_is, p=pis)
    z_cap = np.empty(n_is, dtype=np.float64)
    z_sys = np.empty(n_is, dtype=np.float64)
    for m, (_, m1, m2, sd) in enumerate(PROPOSAL_MIX):
        mask = comp_ids == m
        cnt = int(mask.sum())
        if cnt > 0:
            z_cap[mask] = rng.normal(m1, sd, size=cnt)
            z_sys[mask] = rng.normal(m2, sd, size=cnt)

    p_val = norm2d_pdf(z_cap, z_sys, 0.0, 0.0, 1.0)
    q_val = np.zeros(n_is, dtype=np.float64)
    for pi, m1, m2, sd in PROPOSAL_MIX:
        q_val += pi * norm2d_pdf(z_cap, z_sys, m1, m2, sd)
    weights = p_val / np.maximum(q_val, 1e-300)
    v_scales = rng.uniform(0.95, 1.05, size=n_is)

    g_is = torch.Generator(device=dev).manual_seed(seed + 1337)
    die_accs = np.empty(n_is, dtype=np.float64)
    for di in range(n_is):
        dv2 = forward_charge_die(members, x_te, spec, float(z_cap[di]), float(z_sys[di]), float(v_scales[di]), g_is)
        die_accs[di] = float((dv2.argmax(1) == y_te).float().mean().item() * 100.0)

    w_mean = float(weights.mean())
    thresholds = {}
    print(f"\n=== [{tag}] HIGH-SIGMA IS (N={n_is} dies x 10k imgs | SKY130@1.35V K={K}, H_tot={tot_h}, Caps={tot_caps}) ===", flush=True)
    print(f"  Nom={nom_acc:.2f}% | TT(0σ)={tt_0sig['mean']:.2f}% (min={tt_0sig['min']:.2f}%) | "
          f"SS(-3σ,-3σ,0.95V)={ss_3sig['mean']:.2f}% (min={ss_3sig['min']:.2f}%) | "
          f"Worst-of-27 3σ={worst_3sig_mean['mean']:.2f}% (min={worst_3sig_min['min']:.2f}% at zc={worst_3sig_min['z_cap']:+.0f},zs={worst_3sig_min['z_sys']:+.0f},V={worst_3sig_min['vdd_scale']})", flush=True)
    print(f"  E_q[w]={w_mean:.4f} | IS Acc range=[{die_accs.min():.2f}%, {die_accs.max():.2f}%]", flush=True)
    print(f"  {'Thresh':>8s} | {'RawFails':>9s} | {'P_fail (est)':>12s} | {'DPM (est +- SE)':>20s} | {'DPM 95% UB':>11s} | {'Yield %':>10s} | {'Nines':>6s} | {'Eff Sig':>7s}")
    print("  " + "-" * 99)

    for tau in (96.0, 96.5, 97.0, 97.5, 98.0, 98.2):
        ind = (die_accs < tau).astype(np.float64)
        n_fail = int(ind.sum())
        wi = weights * ind
        p_fail = float(wi.mean())
        se = float(wi.std(ddof=1) / math.sqrt(n_is)) if n_is > 1 else 0.0
        p_ub = min(1.0, p_fail + 1.64485 * se)
        dpm, dpm_se, dpm_ub = p_fail * 1e6, se * 1e6, p_ub * 1e6
        yld = (1.0 - p_fail) * 100.0
        nines = -math.log10(max(p_fail, 1e-15)) if p_fail > 0.0 else float("inf")
        eff_sig = inv_norm_cdf(1.0 - p_fail) if p_fail > 0.0 else 9.0

        fail_idx = np.where(ind > 0.5)[0]
        top_fail = sorted(fail_idx, key=lambda idx: -weights[idx])[:5]
        boundary_dies = [
            {
                "die_idx": int(idx), "acc_pct": round(float(die_accs[idx]), 3),
                "z_cap_sig": round(float(z_cap[idx]), 2), "z_sys_sig": round(float(z_sys[idx]), 2),
                "vdd_scale": round(float(v_scales[idx]), 4), "is_weight": float(weights[idx]),
            }
            for idx in top_fail
        ]
        thresholds[f">={tau:.1f}%"] = {
            "raw_fails": n_fail, "p_fail": p_fail, "se_p_fail": se,
            "dpm": round(dpm, 3), "dpm_se": round(dpm_se, 3), "dpm_95ub": round(dpm_ub, 3),
            "yield_pct": round(yld, 6),
            "nines": round(nines, 2) if math.isfinite(nines) else ">8.0",
            "eff_sigma": round(eff_sig, 2),
            "boundary_dies": boundary_dies,
        }
        nines_s = f"{nines:5.2f}" if math.isfinite(nines) else " >8.0"
        print(
            f"  >={tau:5.1f}% | {n_fail:4d}/{n_is:<4d} | {p_fail:12.3e} | "
            f"{dpm:9.2f} +- {dpm_se:<8.2f} | {dpm_ub:11.2f} | {yld:9.5f}% | {nines_s:>6s} | {eff_sig:6.2f}s",
            flush=True,
        )

    return {
        "tag": tag, "K": K, "ckpts": [str(p) for p in ckpt_paths],
        "tot_hidden": tot_h, "tot_caps": tot_caps, "nom_acc": round(nom_acc, 2),
        "n_is_samples": n_is, "weight_mean_sanity": round(w_mean, 5),
        "tt_0sigma": tt_0sig, "ss_3sigma": ss_3sig,
        "worst_3sigma_mean": worst_3sig_mean, "worst_3sigma_min": worst_3sig_min,
        "thresholds": thresholds, "wall_sec": round(time.perf_counter() - t0, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-is", type=int, default=1000)
    ap.add_argument("--n-c3-seeds", type=int, default=20)
    ap.add_argument("--out-json", type=str, default="results/charge_domain/high_sigma_is_audit.json")
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = load_mnist(28)
    x_te = torch.tensor(ds.x_test, dtype=torch.float32, device=dev)
    y_te = torch.tensor(ds.y_test, dtype=torch.long, device=dev)
    spec = V2_SPECS["sky130_v2_1v35"]

    yh = Path("results/charge_domain/yh_sweep")
    candidates = [
        ("v2_closed_mlp128",    [Path("results/charge_domain/v2_sky130_mlp128_1v35.npz")]),
        ("yh4_mlp128_1x",       [yh / "yh4_vos18_m180.npz"]),
        ("yh8_lc8_k9s4_1x",     [yh / "yh8_lc8_k9s4.npz"]),
        ("ens2_mlp128_yh",      [yh / "yh4_vos18_m180.npz", yh / "yh3_vos32.npz"]),
        ("ens3_top_mlp128_yh",  [yh / "yh4_vos18_m180.npz", yh / "yh3_vos32.npz", yh / "yh5_vos18_m220.npz"]),
        ("ens3_yh4_yh3_lc8",    [yh / "yh4_vos18_m180.npz", yh / "yh3_vos32.npz", yh / "yh8_lc8_k9s4.npz"]),
    ]

    all_res = []
    for tag, paths in candidates:
        all_res.append(audit_candidate(tag, paths, x_te, y_te, spec, n_is=args.n_is, n_c3_seeds=args.n_c3_seeds))

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"spec": "sky130_v2_1v35", "candidates": all_res}, indent=2))
    print(f"\n[SAVED] {out_p}", flush=True)


if __name__ == "__main__":
    main()
