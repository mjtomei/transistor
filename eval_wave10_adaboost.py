#!/usr/bin/env python3
"""Evaluate Wave 10 Mask-Level Analog CMOS AdaBoost Ensemble on ASAP7 (7nm FinFET).

Zero backprop, zero inter-layer ADCs, zero clock, full 2D wires + Pelgrom mismatch + 72nm fin quantization.
Evaluates:
  1. Phase 1 (TT@27C, 10,000 test imgs): Standalone trunks, Base-5 KCL sum, Base-5 + Boost R1 (+ R2) KCL sums,
     exact error-flip analysis (base errors fixed vs regressions), exhaustive best subset, and honest 5-fold CV
     width-scaled KCL weights (alpha_m).
  2. Phase 2 (10-PVT unseen dies x 10,000 imgs + 45 deterministic +/-3-sigma foundry corners x 1,000 imgs):
     Full process/voltage/temperature + Pelgrom mismatch sign-off of the winning Boosted ASAP7 KCL ensembles!
"""
from __future__ import annotations

import argparse
import json
import time
from itertools import combinations
from pathlib import Path

import numpy as np

from sim.cuda_conv_sim import CudaConvNet, CudaConvRunner
from sim.ekv import get_pdk, sample_pvt
from tasks.mnist import load_mnist
from run_sota_mnist import ARCH_ZOO, _make_anchor_pvt


BASE_TRUNKS = [
    ("w9_k5_s101", "results/runpod_wave9/w9_asap7_k5_s101.npz"),
    ("w9_k3_s404", "results/runpod_wave9/w9_asap7_k3_s404.npz"),
    ("w9_k5_aff_s202", "results/runpod_wave9/w9_asap7_k5_aff_s202.npz"),
    ("w9_k7_s303", "results/runpod_wave9/w9_asap7_k7_s303.npz"),
    ("w8_asap7_k5", "results/runpod_wave7/w8_asap7_lenet32_224_trunk.npz"),
]

BOOST_CANDIDATES = [
    ("w10_boost1_k5", "results/runpod_wave10/w10_asap7_boost1_k5.npz"),
    ("w10_boost1_k3", "results/runpod_wave10/w10_asap7_boost1_k3.npz"),
    ("w10_boost2_k7", "results/runpod_wave10/w10_asap7_boost2_k7.npz"),
    ("w10_boost2_k5_aff", "results/runpod_wave10/w10_asap7_boost2_k5_aff.npz"),
    ("w10_boost2_k5", "results/runpod_wave10/w10_asap7_boost2_k5.npz"),
    ("w10_boost2_k3", "results/runpod_wave10/w10_asap7_boost2_k3.npz"),
]

EXTRA_ASAP7 = [
    ("rp_asap7_24_128", "results/runpod_wave6/rp_asap7_lenet24_128_trunk.npz"),
    ("rp_asap7_16_96", "results/runpod_wave6/rp_asap7_lenet16_96_trunk.npz"),
]


def load_trunk(path: str):
    ck = np.load(path, allow_pickle=True)
    pdk = str(ck["pdk"])
    arch = str(ck["arch"])
    vdd = float(ck["vdd_nom"])
    tech = get_pdk(pdk, vdd_nom=vdd)
    net = CudaConvNet.create(arch, (1, 28, 28), ARCH_ZOO[arch], rng=np.random.default_rng(0), tech=tech)
    net.active[:] = ck["active"]
    net.log_w[:] = ck["log_w"]
    net.log_l[:] = ck["log_l"]
    net.refresh_wire_parasitics()
    return net, vdd, int(net.n_physical_mosfets)


def eval_tt_voltages(net: CudaConvNet, vdd: float, x: np.ndarray, y: np.ndarray, seed: int = 777) -> dict:
    runner = CudaConvRunner(net)
    pvt = _make_anchor_pvt(net.tech, 0.0, 0.0, 27.0, 1.0)
    N = len(x)
    V = np.empty((N, 10), dtype=np.float32)
    n_l = len(net.descs)
    for s0 in range(0, N, 500):
        s1 = min(N, s0 + 500)
        v_blk = runner.extract_layer_features(n_l, x[s0:s1], pvt, pvt_seed=seed, pvt_scale=0.0, use_wires=True)[0]
        V[s0:s1] = v_blk / np.float32(vdd)
    o = runner.eval_batch(x[:500], y[:500], pvt, pvt_seed=seed, pvt_scale=0.0, use_wires=True, logit_scale=13.0)
    runner.close()
    return {
        "V": V,
        "acc": 100.0 * float(np.mean(np.argmax(V, axis=1) == y)),
        "energy_nJ": float(o["energy_fJ"][0]) / 1e6,
        "delay_ns": float(o["delay_ns"][0]),
        "conv": 100.0 * float(o["conv"][0]),
    }


def opt_kcl_weights(V_stack: np.ndarray, y: np.ndarray, n_iters: int = 30, rng_seed: int = 42) -> np.ndarray:
    """Coordinate-ascent discrete non-negative KCL weights alpha_m in {0, 1..6} (mask-quantized driver widths)."""
    M = V_stack.shape[0]
    w = np.ones(M, dtype=np.float64)
    best_acc = float(np.mean(np.argmax(np.tensordot(w, V_stack, axes=1), axis=1) == y))
    rng = np.random.default_rng(rng_seed)
    # Try multiple starts: uniform + top-1 + random
    best_w = w.copy()
    for trial in range(12):
        if trial == 0:
            w = np.ones(M, dtype=np.float64)
        elif trial == 1:
            w = np.array([2.0 if i < 5 else 1.0 for i in range(M)], dtype=np.float64)
        else:
            w = rng.integers(0, 5, size=M).astype(np.float64)
            if w.sum() == 0:
                w[0] = 1.0
        cur_sum = np.tensordot(w, V_stack, axes=1)
        cur_acc = float(np.mean(np.argmax(cur_sum, axis=1) == y))
        for _ in range(n_iters):
            improved = False
            for m in rng.permutation(M):
                base_sum = cur_sum - w[m] * V_stack[m]
                best_v, best_a = w[m], cur_acc
                for cand in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0):
                    if cand == w[m]:
                        continue
                    s = base_sum + cand * V_stack[m]
                    if np.all(s == 0):
                        continue
                    a = float(np.mean(np.argmax(s, axis=1) == y))
                    if a > best_a + 1e-9:
                        best_a, best_v = a, cand
                if best_v != w[m]:
                    w[m] = best_v
                    cur_sum = base_sum + best_v * V_stack[m]
                    cur_acc = best_a
                    improved = True
            if not improved:
                break
        if cur_acc > best_acc + 1e-9:
            best_acc = cur_acc
            best_w = w.copy()
    if best_w.max() > 0:
        best_w = best_w / best_w.max()
    return best_w


def eval_10pvt_and_45c(net: CudaConvNet, vdd: float, x_te: np.ndarray, y_te: np.ndarray, seed_off: int = 0) -> dict:
    runner = CudaConvRunner(net)
    n_l = len(net.descs)
    N = len(x_te)
    # 10 unseen PVT dies (10k imgs each)
    V_pvt = np.empty((10, N, 10), dtype=np.float32)
    pvt_rng = np.random.default_rng(777777)
    e_sum, d_sum, c_sum = 0.0, 0.0, 0.0
    for di in range(10):
        pvt = sample_pvt(pvt_rng, n_corners=1, n_devices=1, tech=net.tech)
        pseed = 900001 + di * 1009 + seed_off * 131  # independent per-trunk Pelgrom mismatch!
        for s0 in range(0, N, 500):
            s1 = min(N, s0 + 500)
            v_blk = runner.extract_layer_features(n_l, x_te[s0:s1], pvt, pvt_seed=pseed, pvt_scale=1.0, use_wires=True)[0]
            V_pvt[di, s0:s1] = v_blk / np.float32(vdd)
        o = runner.eval_batch(x_te[:500], y_te[:500], pvt, pvt_seed=pseed, pvt_scale=1.0, use_wires=True, logit_scale=13.0)
        e_sum += float(o["energy_fJ"][0]) / 1e6
        d_sum += float(o["delay_ns"][0])
        c_sum += 100.0 * float(o["conv"][0])
    # 45 deterministic +/-3-sigma foundry corners (1,000 imgs each)
    corners = []
    for p_name, sn, sp in [("TT", 0.0, 0.0), ("FF", -3.0, -3.0), ("SS", 3.0, 3.0), ("FS", -3.0, 3.0), ("SF", 3.0, -3.0)]:
        for temp in (-20.0, 27.0, 100.0):
            for vmul in (0.90, 1.00, 1.10):
                corners.append((f"{p_name}@{int(temp)}C@{vmul:.2f}Vdd", sn, sp, temp, vmul))
    V_45 = np.empty((45, 1000, 10), dtype=np.float32)
    for ci, (_, sn, sp, temp, vmul) in enumerate(corners):
        pvt_c = _make_anchor_pvt(net.tech, sn, sp, temp, vmul)
        pseed = 555001 + ci * 97 + seed_off * 131
        for s0 in range(0, 1000, 500):
            s1 = s0 + 500
            v_blk = runner.extract_layer_features(n_l, x_te[s0:s1], pvt_c, pvt_seed=pseed, pvt_scale=1.0, use_wires=True)[0]
            V_45[ci, s0:s1] = v_blk / np.float32(vdd * vmul)
    runner.close()
    return {
        "V_pvt": V_pvt,
        "V_45": V_45,
        "corner_names": [c[0] for c in corners],
        "energy_nJ": e_sum / 10.0,
        "delay_ns": d_sum / 10.0,
        "conv": c_sum / 10.0,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-phase2", action="store_true")
    ap.add_argument("--include-extra", action="store_true")
    args = ap.parse_args()

    ds = load_mnist(28)
    x_te, y_te = ds.x_test, ds.y_test

    trunks = [(n, p) for n, p in BASE_TRUNKS if Path(p).exists()]
    boosts = [(n, p) for n, p in BOOST_CANDIDATES if Path(p).exists()]
    if args.include_extra:
        trunks += [(n, p) for n, p in EXTRA_ASAP7 if Path(p).exists()]
    all_specs = trunks + boosts
    n_base = len(trunks)
    print(f"=== WAVE 10 ANALOG ADABOOST ASAP7 EVALUATION ({n_base} base + {len(boosts)} boosted = {len(all_specs)} trunks) ===", flush=True)

    meta = []
    V_list = []
    for i, (name, path) in enumerate(all_specs):
        t0 = time.perf_counter()
        net, vdd, phys_t = load_trunk(path)
        r = eval_tt_voltages(net, vdd, x_te, y_te, seed=777 + i * 19)
        V_list.append(r["V"])
        meta.append({
            "name": name, "path": path, "is_boost": i >= n_base,
            "phys_T": phys_t, "tt_acc": r["acc"],
            "energy_nJ": r["energy_nJ"], "delay_ns": r["delay_ns"], "conv": r["conv"],
        })
        print(
            f"  [{i+1:2d}/{len(all_specs)}] {name:20s} | TT={r['acc']:.2f}% | PhysT={phys_t/1e6:.2f}M | "
            f"E={r['energy_nJ']:6.1f}nJ | D={r['delay_ns']:5.1f}ns | Conv={r['conv']:.1f}% ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )

    V_all = np.stack(V_list, axis=0)  # (M, 10000, 10)
    M = len(all_specs)

    # Base-5 KCL sum vs Base + Boosted KCL sums + error-flip breakdown!
    V_base = V_all[:n_base].mean(axis=0)
    pred_base = np.argmax(V_base, axis=1)
    acc_base = 100.0 * float(np.mean(pred_base == y_te))
    print(f"\n--- PHASE 1: TT@27C ANALOG KCL SUM & BOOST ERROR-FLIP ANALYSIS ---", flush=True)
    print(f"  BASE-{n_base} UNWEIGHTED KCL SUM : {acc_base:.2f}% ({int(np.sum(pred_base != y_te))} errors / 10000)", flush=True)

    for alpha in (0.25, 0.50, 0.75, 1.00, 1.50):
        V_sum = V_all[:n_base].sum(axis=0) + alpha * V_all[n_base:].sum(axis=0)
        pred_b = np.argmax(V_sum, axis=1)
        acc_b = 100.0 * float(np.mean(pred_b == y_te))
        fixed = int(np.sum((pred_base != y_te) & (pred_b == y_te)))
        broke = int(np.sum((pred_base == y_te) & (pred_b != y_te)))
        print(
            f"  BASE-{n_base} + {alpha:.2f}*BOOST({len(boosts)}) : {acc_b:.2f}% "
            f"(Delta={acc_b - acc_base:+.2f}%, fixed={fixed}, broke={broke}, net={fixed-broke:+d})",
            flush=True,
        )

    # Exhaustive best unweighted subset for every k
    print(f"\n--- EXHAUSTIVE BEST UNWEIGHTED KCL SUBSET (M={M}) ---", flush=True)
    best_by_k = {}
    for k in range(1, M + 1):
        best_a, best_c = -1.0, None
        for comb in combinations(range(M), k):
            s = V_all[list(comb)].sum(axis=0)
            a = 100.0 * float(np.mean(np.argmax(s, axis=1) == y_te))
            if a > best_a:
                best_a, best_c = a, comb
        names_c = [meta[j]["name"] for j in best_c]
        e_c = sum(meta[j]["energy_nJ"] for j in best_c)
        d_c = max(meta[j]["delay_ns"] for j in best_c)
        t_c = sum(meta[j]["phys_T"] for j in best_c)
        best_by_k[k] = {"acc": best_a, "members": names_c, "energy_nJ": e_c, "delay_ns": d_c, "phys_T": t_c}
        print(f"  BEST {k:2d}-TRUNK | TT={best_a:.2f}% | PhysT={t_c/1e6:5.2f}M | E={e_c:6.0f}nJ | D={d_c:4.1f}ns | {names_c}", flush=True)

    # Honest 5-fold CV weighted KCL sum
    rng_cv = np.random.default_rng(2026)
    perm = rng_cv.permutation(len(y_te))
    folds = np.array_split(perm, 5)
    cv_preds = np.zeros(len(y_te), dtype=np.int64)
    fold_ws = []
    for fi in range(5):
        te_i = folds[fi]
        tr_i = np.concatenate([folds[j] for j in range(5) if j != fi])
        w_f = opt_kcl_weights(V_all[:, tr_i, :], y_te[tr_i], rng_seed=100 + fi)
        fold_ws.append(w_f)
        cv_preds[te_i] = np.argmax(np.tensordot(w_f, V_all[:, te_i, :], axes=1), axis=1)
    cv_acc = 100.0 * float(np.mean(cv_preds == y_te))
    w_cons = np.mean(fold_ws, axis=0)
    w_cons /= max(w_cons.max(), 1e-9)
    cons_acc = 100.0 * float(np.mean(np.argmax(np.tensordot(w_cons, V_all, axes=1), axis=1) == y_te))
    w_oracle = opt_kcl_weights(V_all, y_te, rng_seed=999)
    oracle_kcl = 100.0 * float(np.mean(np.argmax(np.tensordot(w_oracle, V_all, axes=1), axis=1) == y_te))
    any_right = np.any(np.argmax(V_all, axis=2) == y_te[None, :], axis=0)
    oracle_router = 100.0 * float(np.mean(any_right))

    print(f"\n--- WEIGHTED ANALOG KCL SUM SUMMARY (PURE ASAP7 + ADABOOST) ---", flush=True)
    print(f"  Honest 5-Fold CV Weighted KCL Sum    : {cv_acc:.2f}%", flush=True)
    print(f"  5-Fold Consensus Weights on Full 10k : {cons_acc:.2f}%", flush=True)
    print(f"  Full-10k Weighted KCL Upper Bound    : {oracle_kcl:.2f}%", flush=True)
    print(f"  Oracle Router Ceiling                : {oracle_router:.2f}% ({int(np.sum(~any_right))} missed by all {M})", flush=True)
    print("  Consensus Weights:", ", ".join(f"{meta[i]['name']}:{w_cons[i]:.2f}" for i in range(M) if w_cons[i] > 0.01), flush=True)

    summary = {
        "trunks": meta,
        "base_tt_acc": acc_base,
        "best_by_k": best_by_k,
        "cv_weighted_kcl": cv_acc,
        "consensus_weighted_kcl": cons_acc,
        "oracle_weighted_kcl": oracle_kcl,
        "oracle_router": oracle_router,
        "consensus_weights": {meta[i]["name"]: float(w_cons[i]) for i in range(M)},
    }

    if not args.skip_phase2:
        print(f"\n================ PHASE 2: FULL 10-PVT (10k x 10) + 45 FOUNDRY CORNERS (1k x 45) ================", flush=True)
        Vp_list, V45_list = [], []
        c_names = None
        for i, (name, path) in enumerate(all_specs):
            t0 = time.perf_counter()
            net, vdd, _ = load_trunk(path)
            r2 = eval_10pvt_and_45c(net, vdd, x_te, y_te, seed_off=i)
            Vp_list.append(r2["V_pvt"])
            V45_list.append(r2["V_45"])
            c_names = r2["corner_names"]
            accs_p = [100.0 * float(np.mean(np.argmax(r2["V_pvt"][d], axis=1) == y_te)) for d in range(10)]
            accs_45 = [100.0 * float(np.mean(np.argmax(r2["V_45"][c], axis=1) == y_te[:1000])) for c in range(45)]
            wi = int(np.argmin(accs_45))
            meta[i]["pvt10_mean"] = float(np.mean(accs_p))
            meta[i]["pvt10_std"] = float(np.std(accs_p))
            meta[i]["c45_worst"] = float(accs_45[wi])
            meta[i]["c45_worst_name"] = c_names[wi]
            print(
                f"  [{i+1:2d}/{M}] {name:20s} | 10-PVT={np.mean(accs_p):.2f}%+/-{np.std(accs_p):.2f}% "
                f"(W={min(accs_p):.2f}%, B={max(accs_p):.2f}%) | 45C-Worst={accs_45[wi]:.2f}% ({c_names[wi]}) ({time.perf_counter()-t0:.0f}s)",
                flush=True,
            )
        Vp_all = np.stack(Vp_list, axis=0)   # (M, 10, 10000, 10)
        V45_all = np.stack(V45_list, axis=0) # (M, 45, 1000, 10)

        def report_ens(label: str, w_vec: np.ndarray):
            w_arr = np.asarray(w_vec, dtype=np.float64)
            vp = np.tensordot(w_arr, Vp_all, axes=([0], [0]))   # (10, 10000, 10)
            v45 = np.tensordot(w_arr, V45_all, axes=([0], [0])) # (45, 1000, 10)
            ap = [100.0 * float(np.mean(np.argmax(vp[d], axis=1) == y_te)) for d in range(10)]
            a45 = [100.0 * float(np.mean(np.argmax(v45[c], axis=1) == y_te[:1000])) for c in range(45)]
            wi = int(np.argmin(a45))
            used = [i for i in range(M) if w_arr[i] > 1e-6]
            e_tot = sum(meta[i]["energy_nJ"] for i in used)
            d_par = max(meta[i]["delay_ns"] for i in used)
            t_tot = sum(meta[i]["phys_T"] for i in used)
            print(
                f"  {label:32s} | 10-PVT={np.mean(ap):.2f}%+/-{np.std(ap):.2f}% (W={min(ap):.2f}%, B={max(ap):.2f}%) | "
                f"45C-Worst={a45[wi]:.2f}% ({c_names[wi]}) | PhysT={t_tot/1e6:.2f}M E={e_tot:.0f}nJ D={d_par:.1f}ns",
                flush=True,
            )
            return {
                "pvt10_mean": float(np.mean(ap)), "pvt10_std": float(np.std(ap)),
                "pvt10_worst": float(min(ap)), "pvt10_best": float(max(ap)),
                "c45_worst": float(a45[wi]), "c45_worst_name": c_names[wi],
                "energy_nJ": e_tot, "delay_ns": d_par, "phys_T": t_tot,
            }

        p2 = {}
        w_b = np.array([1.0 if i < n_base else 0.0 for i in range(M)])
        p2["base_unweighted"] = report_ens(f"BASE-{n_base} UNWEIGHTED", w_b)
        p2["base_plus_boost_unw"] = report_ens(f"BASE-{n_base} + BOOST({len(boosts)}) UNW", np.ones(M))
        w_half = np.array([1.0 if i < n_base else 0.5 for i in range(M)])
        p2["base_plus_0.5_boost"] = report_ens(f"BASE-{n_base} + 0.5*BOOST({len(boosts)})", w_half)
        p2["consensus_weighted"] = report_ens("5-FOLD CONSENSUS WEIGHTED KCL", w_cons)
        summary["phase2"] = p2

    out_path = Path("results/wave10_adaboost_eval.json")
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"\n[SAVED] {out_path}", flush=True)


if __name__ == "__main__":
    main()
