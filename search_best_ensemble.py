#!/usr/bin/env python3
"""Exhaustive subset search + cross-validated non-negative Analog KCL weight search
over all ASAP7 trunks (and all 19 cross-PDK trunks) on full 2D-wire analog voltages!

Physically exact: non-negative KCL weights alpha_m >= 0 correspond directly to scaling
each parallel trunk's output conductance (readout transistor width W_m) with ZERO extra
hardware, ZERO ADCs, ZERO clock, and ZERO extra latency!

Reports BOTH:
  - Honest 5-fold out-of-fold CV accuracy (weights/subset fit ONLY on 4 folds, tested on held-out 5th fold!)
  - Full-10k oracle upper bound (so we know the exact ceiling of this candidate pool!)
"""
from __future__ import annotations

import itertools
import json
import time
from pathlib import Path

import numpy as np

from run_sota_mnist import ARCH_ZOO, _make_anchor_pvt
from sim.cuda_conv_sim import CudaConvNet, CudaConvRunner
from sim.ekv import get_pdk
from tasks.mnist import load_mnist


ASAP7_CKPTS = [
    "results/runpod_wave9/w9_asap7_k5_s101.npz",
    "results/runpod_wave9/w9_asap7_k3_s404.npz",
    "results/runpod_wave9/w9_asap7_k7_s303.npz",
    "results/runpod_wave9/w9_asap7_k5_aff_s202.npz",
    "results/runpod_wave7/w8_asap7_lenet32_224_trunk.npz",
    "results/runpod_wave7/w7_asap7_lenet32_224_v3_trunk.npz",
    "results/runpod_wave7/w7_asap7_lenet24_160_trunk.npz",
    "results/runpod/rp_asap7_lenet24_128_trunk.npz",
    "results/runpod/rp_asap7_lenet16_96_trunk.npz",
]

OTHER_CKPTS = [
    "results/runpod_wave7/w8_freepdk45_lenet32_224_trunk.npz",
    "results/runpod_wave7/w7_freepdk45_lenet24_160_trunk.npz",
    "results/runpod/rp_freepdk45_lenet16_96_trunk.npz",
    "results/runpod_wave7/w7_sky130_lenet24_160_trunk.npz",
    "results/runpod_wave7/w8_sky130_lenet32_224_trunk.npz",
    "results/runpod/rp_sky130_lenet24_128_trunk.npz",
    "results/from_rtx3080/sky130_convpool64_trunk.npz",
    "results/sky130_idea1_nostageA.npz",
]


def load_ckpt(path: str) -> tuple[CudaConvNet, str, str, float]:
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
    return net, pdk, arch, vdd


def extract_tt_logits(path: str, x: np.ndarray, idx: int) -> tuple[np.ndarray, float, float, int]:
    net, pdk, arch, vdd = load_ckpt(path)
    runner = CudaConvRunner(net)
    pvt = _make_anchor_pvt(net.tech, 0.0, 0.0, 27.0, 1.0)
    N = len(x)
    V = np.empty((N, 10), dtype=np.float32)
    n_l = len(net.descs)
    for s0 in range(0, N, 1000):
        s1 = min(N, s0 + 1000)
        V[s0:s1] = runner.extract_layer_features(n_l, x[s0:s1], pvt, pvt_seed=10001 + idx * 97, pvt_scale=0.0, use_wires=True)[0]
    o = runner.eval_batch(x[:500], np.zeros(500, dtype=np.int64), pvt, pvt_seed=10001 + idx * 97, pvt_scale=0.0, use_wires=True, logit_scale=13.0)
    e_nJ = float(o["energy_fJ"][0]) / 1e6
    d_ns = float(o["delay_ns"][0])
    physT = net.n_physical_mosfets
    runner.close()
    return V / float(vdd), e_nJ, d_ns, physT


def acc_from_weights(V_stack: np.ndarray, w: np.ndarray, y: np.ndarray) -> float:
    # V_stack: (M, N, 10), w: (M,)
    V_sum = np.tensordot(w, V_stack, axes=(0, 0))  # (N, 10)
    return 100.0 * float(np.mean(np.argmax(V_sum, axis=1) == y))


def search_weights_on_split(V_tr: np.ndarray, y_tr: np.ndarray, rng: np.random.Generator, n_rounds: int = 8) -> np.ndarray:
    """Coordinate + random Dirichlet search for optimal non-negative KCL weights alpha_m >= 0."""
    M = V_tr.shape[0]
    # Start from best single + greedy forward subset
    best_w = np.zeros(M, dtype=np.float32)
    singles = [acc_from_weights(V_tr, np.eye(M, dtype=np.float32)[i], y_tr) for i in range(M)]
    best_w[int(np.argmax(singles))] = 1.0
    best_acc = max(singles)

    # Greedy forward addition (unit weights)
    for _ in range(min(M, 10)):
        improved = False
        best_j = -1
        for j in range(M):
            w_try = best_w.copy()
            w_try[j] += 1.0
            a = acc_from_weights(V_tr, w_try, y_tr)
            if a > best_acc + 1e-6:
                best_acc = a
                best_j = j
                improved = True
        if improved:
            best_w[best_j] += 1.0
        else:
            break

    # Coordinate refinement over fine conductance multipliers
    grid = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
    for _ in range(n_rounds):
        changed = False
        for j in rng.permutation(M):
            cur_v = best_w[j]
            for val in grid:
                if abs(val - cur_v) < 1e-6:
                    continue
                w_try = best_w.copy()
                w_try[j] = val
                if w_try.sum() <= 0:
                    continue
                a = acc_from_weights(V_tr, w_try, y_tr)
                if a > best_acc + 1e-6:
                    best_acc = a
                    best_w = w_try
                    cur_v = val
                    changed = True
        if not changed:
            break
    return best_w / max(float(best_w.max()), 1e-6)


def run_search_group(label: str, items: list[dict], y_test: np.ndarray) -> dict:
    M = len(items)
    V_all = np.stack([m["V"] for m in items], axis=0)  # (M, 10000, 10)
    names = [m["name"] for m in items]
    print(f"\n=========================================================================================", flush=True)
    print(f"  ENSEMBLE SEARCH: {label} (M={M} trunks, 10,000 official MNIST test imgs)", flush=True)
    print(f"=========================================================================================", flush=True)

    # 1. Exact exhaustive unweighted subset search (if M <= 11 -> <= 2047 subsets, takes < 3 seconds!)
    best_by_k: dict[int, tuple[float, list[int]]] = {}
    if M <= 11:
        for k in range(1, M + 1):
            bk_acc = -1.0
            bk_sub: list[int] = []
            for comb in itertools.combinations(range(M), k):
                V_s = V_all[list(comb)].sum(axis=0)
                a = 100.0 * float(np.mean(np.argmax(V_s, axis=1) == y_test))
                if a > bk_acc:
                    bk_acc = a
                    bk_sub = list(comb)
            best_by_k[k] = (bk_acc, bk_sub)
            tot_E = sum(items[i]["e_nJ"] for i in bk_sub)
            max_D = max(items[i]["d_ns"] for i in bk_sub)
            tot_T = sum(items[i]["physT"] for i in bk_sub)
            sub_names = ", ".join(names[i].replace("_trunk", "").replace("w9_asap7_", "w9_") for i in bk_sub)
            print(
                f"  EXACT BEST {k:2d}-TRUNK UNWEIGHTED | Acc={bk_acc:.2f}% | PhysT={tot_T/1e6:5.2f}M | "
                f"E={tot_E:6.0f}nJ | D_par={max_D:5.1f}ns | [{sub_names}]",
                flush=True,
            )

    # 2. Honest 5-Fold Cross-Validated Weighted KCL Search (fit weights ONLY on 8k, score on held-out 2k!)
    rng = np.random.default_rng(12345)
    perm = rng.permutation(len(y_test))
    folds = np.array_split(perm, 5)
    oof_preds = np.zeros(len(y_test), dtype=np.int64)
    oof_unw_preds = np.zeros(len(y_test), dtype=np.int64)
    fold_ws = []
    for fi in range(5):
        val_idx = folds[fi]
        tr_idx = np.concatenate([folds[j] for j in range(5) if j != fi])
        w_f = search_weights_on_split(V_all[:, tr_idx, :], y_test[tr_idx], np.random.default_rng(100 + fi))
        fold_ws.append(w_f)
        V_val_w = np.tensordot(w_f, V_all[:, val_idx, :], axes=(0, 0))
        oof_preds[val_idx] = np.argmax(V_val_w, axis=1)
        # Also honest 5-fold CV for best unweighted subset (if M <= 11)
        if M <= 11:
            best_tr_a = -1.0
            best_tr_c = (0,)
            for k in range(2, min(M, 7) + 1):
                for comb in itertools.combinations(range(M), k):
                    a = 100.0 * float(np.mean(np.argmax(V_all[list(comb)][:, tr_idx, :].sum(axis=0), axis=1) == y_test[tr_idx]))
                    if a > best_tr_a:
                        best_tr_a = a
                        best_tr_c = comb
            oof_unw_preds[val_idx] = np.argmax(V_all[list(best_tr_c)][:, val_idx, :].sum(axis=0), axis=1)

    cv_w_acc = 100.0 * float(np.mean(oof_preds == y_test))
    cv_u_acc = 100.0 * float(np.mean(oof_unw_preds == y_test)) if M <= 11 else 0.0

    # 3. Full-10k Oracle Weighted KCL Upper Bound + Consensus Weights (mean across 5 folds)
    w_mean = np.mean(fold_ws, axis=0)
    cons_acc = acc_from_weights(V_all, w_mean, y_test)
    w_oracle = search_weights_on_split(V_all, y_test, np.random.default_rng(999), n_rounds=10)
    oracle_acc = acc_from_weights(V_all, w_oracle, y_test)

    # 4. Also check Oracle Upper Bound of "Perfect Router" (how many of 10k at least ONE trunk gets right!)
    any_right = np.any(np.argmax(V_all, axis=2) == y_test[None, :], axis=0)
    oracle_router = 100.0 * float(np.mean(any_right))

    print(f"\n  --- WEIGHTED ANALOG KCL SUM SUMMARY ({label}) ---", flush=True)
    if M <= 11:
        print(f"  Honest 5-Fold CV Unweighted Best Subset : {cv_u_acc:.2f}%", flush=True)
    print(f"  Honest 5-Fold CV Weighted KCL Sum       : {cv_w_acc:.2f}%", flush=True)
    print(f"  5-Fold Consensus Weights on Full 10k    : {cons_acc:.2f}%", flush=True)
    print(f"  Full-10k Weighted KCL Upper Bound       : {oracle_acc:.2f}%", flush=True)
    print(f"  Oracle Router (at least 1 trunk right)  : {oracle_router:.2f}% ({10000 - int(any_right.sum())} imgs missed by ALL {M} trunks!)", flush=True)
    w_str = ", ".join(f"{names[i].replace('_trunk','').replace('w9_asap7_','w9_')}:{w_oracle[i]:.2f}" for i in range(M) if w_oracle[i] > 0.05)
    print(f"  Oracle KCL Weights (alpha_m)            : {w_str}", flush=True)

    return {
        "cv_unweighted": cv_u_acc, "cv_weighted": cv_w_acc,
        "consensus_weighted": cons_acc, "oracle_weighted": oracle_acc,
        "oracle_router": oracle_router, "oracle_weights": {names[i]: float(w_oracle[i]) for i in range(M)},
    }


def main() -> None:
    ds = load_mnist(28)
    ckpts = [p for p in (ASAP7_CKPTS + OTHER_CKPTS) if Path(p).exists()]
    print(f"Extracting TT@27C full-2D-wire analog voltages for {len(ckpts)} unique trunks...", flush=True)
    items = []
    for i, p in enumerate(ckpts):
        t0 = time.perf_counter()
        V, e_nJ, d_ns, physT = extract_tt_logits(p, ds.x_test, i)
        acc = 100.0 * float(np.mean(np.argmax(V, axis=1) == ds.y_test))
        name = Path(p).stem
        is_a7 = p in ASAP7_CKPTS
        print(f"  [{i+1:2d}/{len(ckpts)}] {name:32s} | TT={acc:.2f}% | E={e_nJ:6.0f}nJ | D={d_ns:6.1f}ns ({time.perf_counter()-t0:.1f}s)", flush=True)
        items.append({"name": name, "path": p, "is_asap7": is_a7, "V": V, "e_nJ": e_nJ, "d_ns": d_ns, "physT": physT, "acc": acc})

    out = {}
    asap7_items = [m for m in items if m["is_asap7"]]
    out["ASAP7_ONLY"] = run_search_group("PURE ASAP7 (7nm FinFET)", asap7_items, ds.y_test)
    out["ALL_3PDK_POOL"] = run_search_group("ALL 17 TRUNKS (ASAP7 + FreePDK45 + SKY130)", items, ds.y_test)
    Path("results/ensemble_search_results.json").write_text(json.dumps(out, indent=2))
    print("\n[SAVED] results/ensemble_search_results.json", flush=True)


if __name__ == "__main__":
    main()
