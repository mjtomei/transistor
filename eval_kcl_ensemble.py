#!/usr/bin/env python3
"""High-Confidence Per-Die Parametric Yield Evaluator for K-Trunk Passive Wire-Shorted Ensembles.

Evaluates K independent analog CMOS trunks (2L LC / Conv / MLP) whose 10 output wires (vo0..vo9)
are passively shorted together on M5 across ALL 10,000 unseen MNIST test images and N physical
dies (independent per-die global PVT corner + per-transistor Pelgrom mismatch).

Reports BOTH:
  1. Simple voltage averaging (1/K * sum_k V_o^(k)), AND
  2. Exact Clopper-Pearson 95% lower confidence bounds on per-die parametric yield Y(acc >= tau)
     for tau in {97.5%, 98.0%, 98.2%, 98.5%, 98.7%, 99.0%}.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from sim.cuda_conv_sim import ConvSpec, CudaConvNet, CudaConvRunner, set_bsim_lut, set_tclk_blend
from sim.ekv import get_pdk
from tasks.mnist import load_mnist

BANK_MAP = {
    "asap7": "sim/bsim_luts/bsim_lut_v2_bank_asap7_rvt.npz",
    "ptm65": "sim/bsim_luts/bsim_lut_v2_bank_ptm65.npz",
    "sky130": "sim/bsim_luts/bsim_lut_v2_bank_sky130_lvt.npz",
}


def clopper_pearson_lower(k: int, n: int, alpha: float = 0.05) -> float:
    """Exact one-sided (1-alpha) Clopper-Pearson lower bound for k successes in n trials."""
    if k <= 0:
        return 0.0
    if k == n:
        return float(alpha ** (1.0 / n))
    # Binary search on exact binomial CDF sum_{j=k}^n C(n,j) p^j (1-p)^(n-j) == alpha
    lo, hi = 0.0, float(k) / n
    log_fact = [math.lgamma(i + 1) for i in range(n + 1)]
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if mid <= 0.0:
            cdf = 0.0
        else:
            lm = math.log(mid)
            l1m = math.log(1.0 - mid)
            cdf = sum(
                math.exp(log_fact[n] - log_fact[j] - log_fact[n - j] + j * lm + (n - j) * l1m)
                for j in range(k, n + 1)
            )
        if cdf < alpha:
            lo = mid
        else:
            hi = mid
    return lo


def load_ckpt_as_net(ckpt_path: str, tech) -> CudaConvNet:
    ck = np.load(ckpt_path, allow_pickle=True)
    if "layer_specs_json" in ck:
        raw_specs = json.loads(str(ck["layer_specs_json"]))
        specs = [
            ConvSpec(
                c["c_out"], c["kh"], c["kw"],
                stride=c.get("stride", 1), pad=c.get("pad", 0),
                groups=c.get("groups", 1),
            )
            for c in raw_specs
        ]
        net = CudaConvNet.create(Path(ckpt_path).stem, (1, 28, 28), specs, np.random.default_rng(1), tech=tech)
        untile_idxs = [
            li for li, (c, d) in enumerate(zip(raw_specs, net.descs))
            if c.get("untiled", False) and (d.h_out * d.w_out > 1)
        ]
        if untile_idxs:
            net = net.untile_conv_layers(layer_indices=untile_idxs, untile_invs=False)
            net.name = Path(ckpt_path).stem
    else:
        dims = [int(x) for x in ck["dims"]]
        specs = [ConvSpec(dims[1], 28, 28, stride=1)] + [
            ConvSpec(dims[i + 1], 1, 1, stride=1) for i in range(1, len(dims) - 1)
        ]
        net = CudaConvNet.create(Path(ckpt_path).stem, (1, 28, 28), specs, np.random.default_rng(1), tech=tech)
    net.active[:] = ck["active"]
    net.log_w[:] = ck["log_w"]
    net.log_l[:] = ck["log_l"]
    net.refresh_wire_parasitics()
    return net


def sample_die_pvts(tech, n_dies: int, seed: int = 202612) -> list:
    """Sample N realistic physical dies via exact sim.ekv.sample_pvt (true global Vth/beta + T + Vdd)."""
    from sim.ekv import sample_pvt
    rng = np.random.default_rng(seed)
    return [sample_pvt(rng, n_corners=1, n_devices=1, tech=tech) for _ in range(n_dies)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tech", choices=["asap7", "ptm65", "sky130"], required=True)
    ap.add_argument("--vdd", type=float, required=True)
    ap.add_argument("--vt", type=str, default=None, help="Optional VT flavor (e.g. lvt, slvt for asap7)")
    ap.add_argument("--ckpts", type=str, nargs="+", required=True)
    ap.add_argument("--n-dies", type=int, default=100)
    ap.add_argument("--seed", type=int, default=202612)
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

    pvts = sample_die_pvts(tech, args.n_dies, seed=args.seed)
    K = len(args.ckpts)

    import dataclasses
    from run_sota_mnist import _make_anchor_pvt
    # Exact unmodified foundry 3-sigma BSIM corner tables (tt/ss/ff/fs/sf) at worst T & Vdd!
    ext_defs = [
        ("tt_27",  dataclasses.replace(_make_anchor_pvt(tech, 0.0, 0.0,  27.0, 1.00), corner_names=("tt",)), 0.0),
        ("ss_125", dataclasses.replace(_make_anchor_pvt(tech, 0.0, 0.0, 125.0, 0.95), corner_names=("ss",)), 1.0),
        ("ff_m40", dataclasses.replace(_make_anchor_pvt(tech, 0.0, 0.0, -40.0, 1.05), corner_names=("ff",)), 1.0),
        ("fs_m40", dataclasses.replace(_make_anchor_pvt(tech, 0.0, 0.0, -40.0, 0.95), corner_names=("fs",)), 1.0),
        ("sf_125", dataclasses.replace(_make_anchor_pvt(tech, 0.0, 0.0, 125.0, 0.95), corner_names=("sf",)), 1.0),
    ]
    v_ext_sum = {nm: np.zeros((n_imgs, 10), dtype=np.float32) for nm, _, _ in ext_defs}

    # Accumulate passive averaged normalized outputs (n_dies, n_imgs, 10).
    # On the SAME physical die, all K macros share the same global PVT (vth_global, T, Vdd)
    # while getting independent per-transistor Pelgrom mismatch seeds!
    v_sum = np.zeros((args.n_dies, n_imgs, 10), dtype=np.float32)
    e_sum = np.zeros(args.n_dies, dtype=np.float64)
    d_max = np.zeros(args.n_dies, dtype=np.float64)
    per_trunk_accs = []
    total_fets = 0

    for k, cp in enumerate(args.ckpts):
        net = load_ckpt_as_net(cp, tech)
        total_fets += int(net.n_physical_mosfets)
        rn = CudaConvRunner(net)
        trunk_hits = np.zeros(args.n_dies, dtype=np.int64)
        for di, pvt_d in enumerate(pvts):
            die_seed = int(args.seed + 10007 * (k + 1) + 97 * (di + 1))
            for s0 in range(0, n_imgs, 2000):
                s1 = min(s0 + 2000, n_imgs)
                v_norm = rn.extract_layer_features(
                    len(net.descs), x_te[s0:s1], pvt_d,
                    pvt_seed=die_seed, pvt_scale=1.0, use_wires=True,
                )[0]  # (B, 10)
                v_sum[di, s0:s1, :] += v_norm
                trunk_hits[di] += int((v_norm.argmax(axis=1) == y_te[s0:s1]).sum())
            # Also sample PPA on first 1000 images for this die
            o = rn.eval_batch(x_te[:1000], y_te[:1000], pvt_d, pvt_seed=die_seed, pvt_scale=1.0, use_wires=True)
            e_sum[di] += float(o["energy_fJ"][0]) * 1e-3
            d_max[di] = max(d_max[di], float(o["delay_ns"][0]))
        for nm, pvt_e, psc in ext_defs:
            ext_seed = int(args.seed + 50021 * (k + 1) + 777)
            for s0 in range(0, n_imgs, 2000):
                s1 = min(s0 + 2000, n_imgs)
                v_ext_sum[nm][s0:s1, :] += rn.extract_layer_features(
                    len(net.descs), x_te[s0:s1], pvt_e,
                    pvt_seed=ext_seed, pvt_scale=psc, use_wires=True,
                )[0]
        rn.close()
        t_acc = trunk_hits / float(n_imgs) * 100.0
        per_trunk_accs.append({
            "ckpt": cp,
            "mean_acc": round(float(t_acc.mean()), 3),
            "std_acc": round(float(t_acc.std(ddof=1)) if len(t_acc) > 1 else 0.0, 4),
            "p05_acc": round(float(np.percentile(t_acc, 5)), 3),
            "min_acc": round(float(t_acc.min()), 3),
        })
        print(
            f"  Trunk {k+1}/{K} ({Path(cp).stem}): mean={t_acc.mean():.2f}% P05={np.percentile(t_acc, 5):.2f}% min={t_acc.min():.2f}%",
            flush=True,
        )

    v_ens = v_sum / float(K)
    ens_preds = v_ens.argmax(axis=2)  # (n_dies, n_imgs)
    die_accs = (ens_preds == y_te[None, :]).mean(axis=1) * 100.0
    ext_accs = {
        nm: round(float(((v_ext_sum[nm] / float(K)).argmax(axis=1) == y_te).mean() * 100.0), 3)
        for nm, _, _ in ext_defs
    }

    yields = {}
    for tau in (95.0, 96.0, 96.5, 97.0, 97.5, 98.0, 98.2, 98.5, 98.7, 99.0):
        k_pass = int((die_accs >= tau).sum())
        lb95 = clopper_pearson_lower(k_pass, args.n_dies, alpha=0.05) * 100.0
        yields[f">={tau:.1f}%"] = {
            "pass": k_pass,
            "n_dies": args.n_dies,
            "yield_pct": round(100.0 * k_pass / args.n_dies, 2),
            "ci95_lower_pct": round(lb95, 2),
        }

    summary = {
        "tech": args.tech,
        "vdd_nom": args.vdd,
        "K": K,
        "n_dies": args.n_dies,
        "n_imgs_per_die": n_imgs,
        "total_fets_raw": total_fets,
        "per_trunk": per_trunk_accs,
        "ensemble_acc_mean": round(float(die_accs.mean()), 3),
        "ensemble_acc_std": round(float(die_accs.std(ddof=1)) if len(die_accs) > 1 else 0.0, 4),
        "ensemble_acc_p05": round(float(np.percentile(die_accs, 5)), 3),
        "ensemble_acc_min": round(float(die_accs.min()), 3),
        "ensemble_acc_max": round(float(die_accs.max()), 3),
        "extreme_3sig_corners": ext_accs,
        "ensemble_energy_pJ_mean": round(float(e_sum.mean()), 2),
        "ensemble_delay_ns_mean": round(float(d_max.mean()), 3),
        "parametric_yield": yields,
        "wall_sec": round(time.perf_counter() - t0, 1),
    }

    print(
        f"\n=== K={K} PASSIVE ENSEMBLE ({args.n_dies} dies x 10,000 imgs, {args.tech.upper()}@{args.vdd:.2f}V) ===\n"
        f"  Acc: mean={summary['ensemble_acc_mean']:.2f}% (std={summary['ensemble_acc_std']:.3f}%) | "
        f"P05={summary['ensemble_acc_p05']:.2f}% | min={summary['ensemble_acc_min']:.2f}% | max={summary['ensemble_acc_max']:.2f}%\n"
        f"  3sig Corners: TT={ext_accs['tt_27']:.2f}% SS125={ext_accs['ss_125']:.2f}% FFm40={ext_accs['ff_m40']:.2f}% "
        f"FSm40={ext_accs['fs_m40']:.2f}% SF125={ext_accs['sf_125']:.2f}%\n"
        f"  PPA: E={summary['ensemble_energy_pJ_mean']:.1f}pJ | D={summary['ensemble_delay_ns_mean']:.2f}ns",
        flush=True,
    )
    for k_tau, v in yields.items():
        print(f"  Yield({k_tau:7s}): {v['pass']:3d}/{v['n_dies']} = {v['yield_pct']:6.2f}% (95% CP lower bound >= {v['ci95_lower_pct']:.2f}%)")

    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
