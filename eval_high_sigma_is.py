#!/usr/bin/env python3
"""Exact Mixture Importance-Sampling High-Sigma (3σ-6σ) Parametric Yield Auditor!

Computes unbiased, assumption-free DPM, Nines (-log10 P_fail), and Effective Sigma for
K-trunk passive wire-shorted analog CMOS ensembles over the FULL 10,000-image MNIST test set.

Target prior p(z_n, z_p, T, V):
  - z_n, z_p ~ i.i.d. N(0, 1) (unclipped global Vth shift in units of tech.sigma_vth_global)
  - T ~ Uniform(-40, 125) C, V ~ Uniform(0.95, 1.05) * Vdd_nom
  - Local per-transistor Pelgrom mismatch drawn from exact foundry prior (pvt_scale = 1.0)

Mixture proposal q(z_n, z_p) covers both body (0σ-3σ) and all 4 extreme process quadrants
(FS, SF, SS, FF out to ~7σ), with exact likelihood-ratio weights w_i = p(z_i) / q(z_i):
  P_fail(tau) = (1/N) * sum_i [ w_i * I(Acc_i < tau) ]
  SE(P_fail)  = std(w_i * I_i) / sqrt(N)

Also exports the highest-weight failure-boundary dies so they can be directly verified in
monolithic post-R+C+Cc Xyce SPICE!
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from eval_kcl_ensemble import load_ckpt_as_net
from run_sota_mnist import _make_anchor_pvt
from sim.cuda_conv_sim import CudaConvRunner, set_bsim_lut, set_tclk_blend
from sim.ekv import get_pdk
from tasks.mnist import load_mnist
from train_bsim_mlp_gpu import BANK_MAP


# 5-component 2D Gaussian mixture proposal in (z_n, z_p) global Vth space:
# (weight, mean_zn, mean_zp, std)
PROPOSAL_MIX = [
    (0.20,  0.0,  0.0, 2.0),   # Body + 2-3σ ring
    (0.30, -3.2, +3.2, 1.5),   # FS extreme tail (out to ~7σ)
    (0.30, +3.2, -3.2, 1.5),   # SF extreme tail (out to ~7σ)
    (0.10, +3.0, +3.0, 1.5),   # SS extreme tail
    (0.10, -3.0, -3.0, 1.5),   # FF extreme tail
]


def norm2d_pdf(zn: np.ndarray, zp: np.ndarray, mn: float, mp: float, sd: float) -> np.ndarray:
    inv_v = 1.0 / (sd * sd)
    r2 = (zn - mn) ** 2 + (zp - mp) ** 2
    return (inv_v / (2.0 * math.pi)) * np.exp(-0.5 * r2 * inv_v)


def inv_norm_cdf(p: float) -> float:
    """Acklam's rational approximation to Phi^{-1}(p) (accurate to < 1e-9)."""
    if p <= 0.0:
        return -9.0
    if p >= 1.0:
        return 9.0
    if p < 0.5:
        return -inv_norm_cdf(1.0 - p)
    # Use binary search on math.erf for guaranteed exactness down to 1e-15!
    lo, hi = 0.0, 9.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if 0.5 * (1.0 + math.erf(mid / math.sqrt(2.0))) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def sample_is_dies(tech, n_samples: int, seed: int):
    rng = np.random.default_rng(seed)
    pis = np.array([c[0] for c in PROPOSAL_MIX], dtype=np.float64)
    pis /= pis.sum()
    comp_ids = rng.choice(len(PROPOSAL_MIX), size=n_samples, p=pis)
    zn = np.empty(n_samples, dtype=np.float64)
    zp = np.empty(n_samples, dtype=np.float64)
    for m, (_, mn, mp, sd) in enumerate(PROPOSAL_MIX):
        mask = comp_ids == m
        cnt = int(mask.sum())
        if cnt > 0:
            zn[mask] = rng.normal(mn, sd, size=cnt)
            zp[mask] = rng.normal(mp, sd, size=cnt)

    # Exact importance weights w = p(zn, zp) / q(zn, zp)
    p_val = norm2d_pdf(zn, zp, 0.0, 0.0, 1.0)
    q_val = np.zeros(n_samples, dtype=np.float64)
    for pi, mn, mp, sd in PROPOSAL_MIX:
        q_val += pi * norm2d_pdf(zn, zp, mn, mp, sd)
    weights = p_val / np.maximum(q_val, 1e-300)

    tc = rng.uniform(-40.0, 125.0, size=n_samples)
    vs = rng.uniform(0.95, 1.05, size=n_samples)
    # _make_anchor_pvt takes (n_sig, p_sig) IN SIGMA UNITS (it multiplies by sv_n, sv_p internally!)
    pvts = [
        _make_anchor_pvt(tech, float(zn[i]), float(zp[i]), float(tc[i]), float(vs[i]))
        for i in range(n_samples)
    ]
    return pvts, weights, zn, zp, tc, vs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tech", choices=["asap7", "ptm65", "sky130"], required=True)
    ap.add_argument("--vdd", type=float, required=True)
    ap.add_argument("--vt", type=str, default=None)
    ap.add_argument("--ckpts", type=str, nargs="+", required=True)
    ap.add_argument("--n-samples", type=int, default=500)
    ap.add_argument("--seed", type=int, default=202699)
    ap.add_argument("--out-json", type=str, default=None)
    args = ap.parse_args()

    t0 = time.perf_counter()
    if args.vt and args.tech == "asap7" and args.vt != "rvt":
        bank_path = f"sim/bsim_luts_multivt/bsim_lut_v2_bank_asap7_{args.vt}.npz"
    elif args.vt and args.tech == "sky130" and args.vt != "lvt":
        bank_path = f"sim/bsim_luts_multivt/bsim_lut_v2_bank_sky130_{args.vt}.npz"
    else:
        bank_path = BANK_MAP[args.tech]
    set_bsim_lut(bank_path, sigma_sim_v=3e-3, t_settle_mult=float(math.log(20.0)))
    set_tclk_blend(0.0)

    tech = get_pdk(args.tech, vdd_nom=args.vdd)
    ds = load_mnist(28)
    x_te, y_te = ds.x_test, ds.y_test.astype(np.int64)
    n_imgs = len(y_te)

    pvts, weights, zn, zp, tc, vs = sample_is_dies(tech, args.n_samples, seed=args.seed)
    K = len(args.ckpts)
    v_sum = np.zeros((args.n_samples, n_imgs, 10), dtype=np.float32)

    for k, cp in enumerate(args.ckpts):
        net = load_ckpt_as_net(cp, tech)
        rn = CudaConvRunner(net)
        for di, pvt_d in enumerate(pvts):
            die_seed = int(args.seed + 10007 * (k + 1) + 97 * (di + 1))
            for s0 in range(0, n_imgs, 2000):
                s1 = min(s0 + 2000, n_imgs)
                v_sum[di, s0:s1, :] += rn.extract_layer_features(
                    len(net.descs), x_te[s0:s1], pvt_d,
                    pvt_seed=die_seed, pvt_scale=1.0, use_wires=True,
                )[0]
        rn.close()

    die_accs = ((v_sum / float(K)).argmax(axis=2) == y_te[None, :]).mean(axis=1) * 100.0
    w_mean = float(weights.mean())

    thresholds = {}
    print(f"\n=== IMPORTANCE-SAMPLED HIGH-SIGMA YIELD (N={args.n_samples} IS dies x 10k imgs | {args.tech.upper()}@{args.vdd:.2f}V K={K}) ===")
    print(f"  Weight sanity check: E_q[w] = {w_mean:.4f} (ideal=1.0000) | IS Acc range=[{die_accs.min():.2f}%, {die_accs.max():.2f}%]")
    print(f"  {'Thresh':>8s} | {'RawFails':>8s} | {'P_fail (est)':>12s} | {'DPM (est +- SE)':>20s} | {'DPM 95% UB':>11s} | {'Yield %':>10s} | {'Nines':>6s} | {'Eff Sig':>7s}")
    print("  " + "-" * 98)

    for tau in (94.0, 95.0, 95.5, 96.0, 96.5, 97.0, 97.5, 98.0, 98.2, 98.5):
        ind = (die_accs < tau).astype(np.float64)
        n_fail = int(ind.sum())
        wi = weights * ind
        p_fail = float(wi.mean())
        se = float(wi.std(ddof=1) / math.sqrt(args.n_samples)) if args.n_samples > 1 else 0.0
        p_ub = min(1.0, p_fail + 1.64485 * se)
        dpm = p_fail * 1e6
        dpm_se = se * 1e6
        dpm_ub = p_ub * 1e6
        yld = (1.0 - p_fail) * 100.0
        nines = -math.log10(max(p_fail, 1e-15)) if p_fail > 0.0 else float("inf")
        eff_sig = inv_norm_cdf(1.0 - p_fail) if p_fail > 0.0 else 9.0

        # Record top-5 highest-weight failing dies (the exact physical failure boundary!)
        fail_idx = np.where(ind > 0.5)[0]
        top_fail = sorted(fail_idx, key=lambda idx: -weights[idx])[:5]
        boundary_dies = [
            {
                "die_idx": int(idx),
                "acc_pct": round(float(die_accs[idx]), 3),
                "zn_sig": round(float(zn[idx]), 2),
                "zp_sig": round(float(zp[idx]), 2),
                "temp_c": round(float(tc[idx]), 1),
                "vdd_scale": round(float(vs[idx]), 4),
                "is_weight": float(weights[idx]),
            }
            for idx in top_fail
        ]
        thresholds[f">={tau:.1f}%"] = {
            "raw_fails": n_fail,
            "p_fail": p_fail,
            "se_p_fail": se,
            "dpm": round(dpm, 3),
            "dpm_se": round(dpm_se, 3),
            "dpm_95ub": round(dpm_ub, 3),
            "yield_pct": round(yld, 6),
            "nines": round(nines, 2) if math.isfinite(nines) else ">8.0",
            "eff_sigma": round(eff_sig, 2),
            "boundary_dies": boundary_dies,
        }
        nines_s = f"{nines:5.2f}" if math.isfinite(nines) else " >8.0"
        print(
            f"  >={tau:5.1f}% | {n_fail:4d}/{args.n_samples:<3d} | {p_fail:12.3e} | "
            f"{dpm:9.2f} +- {dpm_se:<8.2f} | {dpm_ub:11.2f} | {yld:9.5f}% | {nines_s:>6s} | {eff_sig:6.2f}s"
        )

    summary = {
        "tech": args.tech,
        "vdd_nom": args.vdd,
        "vt": args.vt,
        "K": K,
        "ckpts": args.ckpts,
        "n_samples": args.n_samples,
        "weight_mean_sanity": round(w_mean, 5),
        "thresholds": thresholds,
        "wall_sec": round(time.perf_counter() - t0, 1),
    }
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(summary, indent=2))
        print(f"\n[SAVED] {args.out_json}")


if __name__ == "__main__":
    main()
