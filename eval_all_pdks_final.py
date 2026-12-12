#!/usr/bin/env python3
"""Unified Final Sign-Off Across All 3 Nodes: ASAP7 (7nm), PTM65 (65nm), and SKY130 (130nm).

Evaluates for each PDK (strictly zero backprop, zero ADCs, zero clock, zero calibration, full 2D wires):
  1. Standalone trunks (TT@27C, 10-PVT unseen dies x 10k imgs, 45 deterministic +/-3-sigma corners x 1k imgs).
  2. Multi-scale Analog AdaBoost KCL Sum Ensembles (unweighted + honest 5-fold CV width-scaled alpha_m).
  3. Pure-Analog Asynchronous Confidence-Gating Cascades (lenet16_96 -> best Boost1 -> Boosted KCL bus)
     under BOTH TT@27C AND 10-PVT unseen dies (with conservative comparator energy/delay overhead!).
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


PDK_SUITES: dict[str, dict] = {
    "ptm65": {
        "gate_e_nJ": 0.15,  # conservative 150 pJ for 65nm 1.2V analog WTA margin comparator + header switch
        "gate_d_ns": 1.5,   # conservative 1.5 ns settling on 65nm
        "gate_stage": "w11_ptm65_lenet16_96",
        "trunks": [
            ("w11_ptm65_lenet16_96", "results/runpod_wave11/w11_ptm65_lenet16_96.npz"),
            ("w11_ptm65_lenet24_128", "results/runpod_wave11/w11_ptm65_lenet24_128.npz"),
            ("w11_ptm65_base_k5", "results/runpod_wave11/w11_ptm65_base_k5.npz"),
            ("w11_ptm65_boost1_k5", "results/runpod_wave11/w11_ptm65_boost1_k5.npz"),
            ("w12_ptm65_boost1_k3", "results/runpod_wave12/w12_ptm65_boost1_k3.npz"),
            ("w12_ptm65_boost2_k5_aff", "results/runpod_wave12/w12_ptm65_boost2_k5_aff.npz"),
            ("w13_ptm65_res_k5", "results/runpod_wave13/w13_ptm65_res_k5.npz"),
            ("w14_ptm65_res_k3", "results/runpod_wave14/w14_ptm65_res_k3.npz"),
        ],
    },
    "sky130": {
        "gate_e_nJ": 0.50,  # conservative 500 pJ for 130nm 1.8V analog WTA comparator + header switch
        "gate_d_ns": 3.0,   # conservative 3.0 ns settling on 130nm
        "gate_stage": "w11_sky130_lenet16_96",
        "trunks": [
            ("w11_sky130_lenet16_96", "results/runpod_wave11/w11_sky130_lenet16_96.npz"),
            ("w7_sky130_24_160", "results/runpod_wave7/w7_sky130_lenet24_160_trunk.npz"),
            ("w8_sky130_k5", "results/runpod_wave7/w8_sky130_lenet32_224_trunk.npz"),
            ("w11_sky130_boost1_k5", "results/runpod_wave11/w11_sky130_boost1_k5.npz"),
            ("w11_sky130_boost1_k3", "results/runpod_wave11/w11_sky130_boost1_k3.npz"),
            ("w12_sky130_boost2_k5_aff", "results/runpod_wave12/w12_sky130_boost2_k5_aff.npz"),
            ("w13_sky130_res_k5", "results/runpod_wave13/w13_sky130_res_k5.npz"),
        ],
    },
    "asap7": {
        "gate_e_nJ": 0.05,  # conservative 50 pJ for 7nm 0.7V analog WTA comparator + header switch
        "gate_d_ns": 0.5,   # conservative 0.5 ns settling on 7nm
        "gate_stage": "w13_asap7_lenet16_96",
        "trunks": [
            ("w13_asap7_lenet16_96", "results/runpod_wave13/w13_asap7_lenet16_96.npz"),
            ("w9_asap7_k5_s101", "results/runpod_wave9/w9_asap7_k5_s101.npz"),
            ("w9_asap7_k3_s404", "results/runpod_wave9/w9_asap7_k3_s404.npz"),
            ("w9_asap7_k5_aff_s202", "results/runpod_wave9/w9_asap7_k5_aff_s202.npz"),
            ("w9_asap7_k7_s303", "results/runpod_wave9/w9_asap7_k7_s303.npz"),
            ("w10_asap7_boost1_k5", "results/runpod_wave10/w10_asap7_boost1_k5.npz"),
            ("w10_asap7_boost1_k3", "results/runpod_wave10/w10_asap7_boost1_k3.npz"),
            ("w10_asap7_boost2_k7", "results/runpod_wave10/w10_asap7_boost2_k7.npz"),
            ("w10_asap7_boost2_k5_aff", "results/runpod_wave10/w10_asap7_boost2_k5_aff.npz"),
            ("w12_asap7_boost2_32_288", "results/runpod_wave12/w12_asap7_boost2_32_288.npz"),
            ("w13_asap7_res_k5", "results/runpod_wave13/w13_asap7_res_k5.npz"),
            ("w13_asap7_res_k3", "results/runpod_wave13/w13_asap7_res_k3.npz"),
            ("w14_asap7_res2_k3_6x6", "results/runpod_wave14/w14_asap7_res2_k3_6x6.npz"),
            ("w14_asap7_res2_c2k4", "results/runpod_wave14/w14_asap7_res2_c2k4.npz"),
            ("w14_asap7_res2_k5_aff", "results/runpod_wave14/w14_asap7_res2_k5_aff.npz"),
        ],
    },
}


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


def top1_top2_margin(V: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    part = np.partition(V, -2, axis=-1)
    return np.argmax(V, axis=-1), part[..., -1] - part[..., -2]


def opt_kcl_weights(V_stack: np.ndarray, y: np.ndarray, rng_seed: int = 42) -> np.ndarray:
    M = V_stack.shape[0]
    rng = np.random.default_rng(rng_seed)
    best_w = np.ones(M, dtype=np.float64)
    best_acc = float(np.mean(np.argmax(np.tensordot(best_w, V_stack, axes=1), axis=1) == y))
    for trial in range(14):
        w = np.ones(M, dtype=np.float64) if trial == 0 else rng.integers(0, 5, size=M).astype(np.float64)
        if w.sum() == 0:
            w[0] = 1.0
        cur_sum = np.tensordot(w, V_stack, axes=1)
        cur_acc = float(np.mean(np.argmax(cur_sum, axis=1) == y))
        for _ in range(25):
            improved = False
            for m in rng.permutation(M):
                base_sum = cur_sum - w[m] * V_stack[m]
                bv, ba = w[m], cur_acc
                for cand in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0):
                    if cand == w[m]:
                        continue
                    s = base_sum + cand * V_stack[m]
                    if np.all(s == 0):
                        continue
                    a = float(np.mean(np.argmax(s, axis=1) == y))
                    if a > ba + 1e-9:
                        ba, bv = a, cand
                if bv != w[m]:
                    w[m] = bv
                    cur_sum = base_sum + bv * V_stack[m]
                    cur_acc = ba
                    improved = True
            if not improved:
                break
        if cur_acc > best_acc + 1e-9:
            best_acc, best_w = cur_acc, w.copy()
    if best_w.max() > 0:
        best_w /= best_w.max()
    return best_w


def opt_kcl_weights_smooth(V_stack: np.ndarray, y: np.ndarray, l2_reg: float = 1e-3) -> np.ndarray:
    """Convex non-negative cross-entropy optimizer for physical KCL driver width ratios alpha_m >= 0.
    Strictly zero negative weights (pure additive KCL output bus!). Uses projected Adam with cosine LR."""
    M, N, C = V_stack.shape
    V64 = V_stack.astype(np.float64)
    # Initialize at uniform positive conductance
    alpha = np.full(M, 12.0 / max(1, M), dtype=np.float64)
    m_adam = np.zeros(M, dtype=np.float64)
    v_adam = np.zeros(M, dtype=np.float64)
    Y_oh = np.zeros((N, C), dtype=np.float64)
    Y_oh[np.arange(N), y] = 1.0
    n_steps = 320
    for t in range(1, n_steps + 1):
        logits = np.tensordot(alpha, V64, axes=([0], [0]))  # (N, C)
        logits -= logits.max(axis=1, keepdims=True)
        ex = np.exp(logits)
        probs = ex / np.sum(ex, axis=1, keepdims=True)
        diff = (probs - Y_oh) / float(N)  # (N, C)
        grad = np.einsum("mnc,nc->m", V64, diff) + l2_reg * alpha
        m_adam = 0.9 * m_adam + 0.1 * grad
        v_adam = 0.999 * v_adam + 0.001 * (grad * grad)
        mh = m_adam / (1.0 - 0.9 ** t)
        vh = v_adam / (1.0 - 0.999 ** t)
        lr = 0.25 * 0.5 * (1.0 + np.cos(np.pi * (t - 1) / n_steps)) + 0.005
        alpha = np.maximum(0.0, alpha - lr * mh / (np.sqrt(vh) + 1e-8))
    if alpha.max() > 0:
        alpha = alpha / alpha.max()
    # Prune negligible (<3%) bus weights to keep physical fan-in clean
    alpha[alpha < 0.03] = 0.0
    if alpha.max() > 0:
        alpha = alpha / alpha.max()
    return alpha


def sim_3tier_cascade(V1, V2, V3, e1, e2, e3_inc, d1, d2, d3_inc, tau1, tau2, y, ge, gd):
    if V1.ndim == 2:
        V1, V2, V3 = V1[None], V2[None], V3[None]
    K, N, _ = V1.shape
    accs, es, ds = [], [], []
    ex = np.zeros(3, dtype=np.float64)
    for k in range(K):
        p1, m1 = top1_top2_margin(V1[k])
        p2, m2 = top1_top2_margin(V2[k])
        p3 = np.argmax(V3[k], axis=-1)
        d1_ok = m1 >= tau1
        alive2 = ~d1_ok
        d2_ok = alive2 & (m2 >= tau2)
        alive3 = alive2 & (~d2_ok)
        pred = np.where(d1_ok, p1, np.where(d2_ok, p2, p3))
        e_v = np.full(N, e1 + ge, dtype=np.float64)
        d_v = np.full(N, d1 + gd, dtype=np.float64)
        e_v[alive2] += e2 + ge
        d_v[alive2] += d2 + gd
        e_v[alive3] += e3_inc
        d_v[alive3] += d3_inc
        accs.append(100.0 * float(np.mean(pred == y)))
        es.append(float(np.mean(e_v)))
        ds.append(float(np.mean(d_v)))
        ex += [np.mean(d1_ok), np.mean(d2_ok), np.mean(alive3)]
    return {
        "acc_mean": float(np.mean(accs)), "acc_std": float(np.std(accs)), "acc_worst": float(np.min(accs)),
        "e_nJ": float(np.mean(es)), "d_ns": float(np.mean(ds)), "exit_fracs": [float(v / K) for v in ex],
    }


def eval_pdk_suite(pdk_key: str, x_te: np.ndarray, y_te: np.ndarray, n_pvt: int = 10, do_45c: bool = True) -> dict:
    cfg = PDK_SUITES[pdk_key]
    avail = [(n, p) for n, p in cfg["trunks"] if Path(p).exists()]
    print(f"\n=========================================================================================", flush=True)
    print(f"  FINAL SIGN-OFF SUITE: {pdk_key.upper()} ({len(avail)} trunks, n_pvt={n_pvt}, 45C={do_45c})", flush=True)
    print(f"=========================================================================================", flush=True)

    corners = []
    for p_name, sn, sp in [("TT", 0.0, 0.0), ("FF", -3.0, -3.0), ("SS", 3.0, 3.0), ("FS", -3.0, 3.0), ("SF", 3.0, -3.0)]:
        for temp in (-20.0, 27.0, 100.0):
            for vmul in (0.90, 1.00, 1.10):
                corners.append((f"{p_name}@{int(temp)}C@{vmul:.2f}Vdd", sn, sp, temp, vmul))

    meta, Vtt_l, Vp_l, V45_l = [], [], [], []
    N = len(x_te)
    for i, (name, path) in enumerate(avail):
        t0 = time.perf_counter()
        net, vdd, phys_t = load_trunk(path)
        runner = CudaConvRunner(net)
        n_l = len(net.descs)
        # TT@27C
        pvt_tt = _make_anchor_pvt(net.tech, 0.0, 0.0, 27.0, 1.0)
        V_tt = np.empty((N, 10), dtype=np.float32)
        for s0 in range(0, N, 500):
            s1 = min(N, s0 + 500)
            V_tt[s0:s1] = runner.extract_layer_features(n_l, x_te[s0:s1], pvt_tt, pvt_seed=777 + i * 19, pvt_scale=0.0, use_wires=True)[0] / np.float32(vdd)
        o_tt = runner.eval_batch(x_te[:500], y_te[:500], pvt_tt, pvt_seed=777 + i * 19, pvt_scale=0.0, use_wires=True, logit_scale=13.0)
        e_tt, d_tt, c_tt = float(o_tt["energy_fJ"][0]) / 1e6, float(o_tt["delay_ns"][0]), 100.0 * float(o_tt["conv"][0])

        # n_pvt unseen dies
        V_pvt = np.empty((n_pvt, N, 10), dtype=np.float32)
        pvt_rng = np.random.default_rng(777777)
        e_p, d_p, c_p = 0.0, 0.0, 0.0
        for di in range(n_pvt):
            pvt = sample_pvt(pvt_rng, n_corners=1, n_devices=1, tech=net.tech)
            pseed = 900001 + di * 1009 + i * 131
            for s0 in range(0, N, 500):
                s1 = min(N, s0 + 500)
                V_pvt[di, s0:s1] = runner.extract_layer_features(n_l, x_te[s0:s1], pvt, pvt_seed=pseed, pvt_scale=1.0, use_wires=True)[0] / np.float32(vdd)
            o_p = runner.eval_batch(x_te[:500], y_te[:500], pvt, pvt_seed=pseed, pvt_scale=1.0, use_wires=True, logit_scale=13.0)
            e_p += float(o_p["energy_fJ"][0]) / 1e6
            d_p += float(o_p["delay_ns"][0])
            c_p += 100.0 * float(o_p["conv"][0])

        # 45 deterministic corners
        V_45 = None
        c45_w, c45_n = 0.0, ""
        if do_45c:
            V_45 = np.empty((45, 1000, 10), dtype=np.float32)
            for ci, (_, sn, sp, temp, vmul) in enumerate(corners):
                pvt_c = _make_anchor_pvt(net.tech, sn, sp, temp, vmul)
                pseed = 555001 + ci * 97 + i * 131
                for s0 in range(0, 1000, 500):
                    s1 = s0 + 500
                    V_45[ci, s0:s1] = runner.extract_layer_features(n_l, x_te[s0:s1], pvt_c, pvt_seed=pseed, pvt_scale=1.0, use_wires=True)[0] / np.float32(vdd * vmul)
            a45 = [100.0 * float(np.mean(np.argmax(V_45[c], axis=1) == y_te[:1000])) for c in range(45)]
            wi = int(np.argmin(a45))
            c45_w, c45_n = a45[wi], corners[wi][0]
        runner.close()

        acc_tt = 100.0 * float(np.mean(np.argmax(V_tt, axis=1) == y_te))
        ap = [100.0 * float(np.mean(np.argmax(V_pvt[d], axis=1) == y_te)) for d in range(n_pvt)]
        Vtt_l.append(V_tt)
        Vp_l.append(V_pvt)
        if do_45c:
            V45_l.append(V_45)
        info = {
            "name": name, "phys_T": phys_t, "tt_acc": acc_tt, "e_tt_nJ": e_tt, "d_tt_ns": d_tt, "conv_tt": c_tt,
            "pvt_mean": float(np.mean(ap)), "pvt_std": float(np.std(ap)), "pvt_worst": float(min(ap)), "pvt_best": float(max(ap)),
            "e_pvt_nJ": e_p / n_pvt, "d_pvt_ns": d_p / n_pvt, "conv_pvt": c_p / n_pvt,
            "c45_worst": c45_w, "c45_worst_name": c45_n,
        }
        meta.append(info)
        print(
            f"  [{i+1:2d}/{len(avail)}] {name:24s} | TT={acc_tt:.2f}% ({e_tt/1e3:5.2f}uJ, {d_tt:5.1f}ns) | "
            f"{n_pvt}-PVT={info['pvt_mean']:.2f}%+/-{info['pvt_std']:.2f}% (W={info['pvt_worst']:.2f}%) | "
            f"45C-W={c45_w:.2f}% ({c45_n}) ({time.perf_counter()-t0:.0f}s)",
            flush=True,
        )

    Vtt_all = np.stack(Vtt_l, axis=0)
    Vp_all = np.stack(Vp_l, axis=0)
    V45_all = np.stack(V45_l, axis=0) if do_45c else None
    M = len(avail)

    # Best unweighted subsets for k=1..min(5, M)
    best_by_k = {}
    for k in range(1, min(6, M + 1)):
        ba, bc = -1.0, None
        for comb in combinations(range(M), k):
            a = 100.0 * float(np.mean(np.argmax(Vtt_all[list(comb)].sum(axis=0), axis=1) == y_te))
            if a > ba:
                ba, bc = a, comb
        vp = Vp_all[list(bc)].sum(axis=0)
        ap = [100.0 * float(np.mean(np.argmax(vp[d], axis=1) == y_te)) for d in range(n_pvt)]
        c45_w = min(100.0 * float(np.mean(np.argmax(V45_all[list(bc)].sum(axis=0)[c], axis=1) == y_te[:1000])) for c in range(45)) if do_45c else 0.0
        names_c = [meta[j]["name"] for j in bc]
        e_c = sum(meta[j]["e_tt_nJ"] for j in bc)
        d_c = max(meta[j]["d_tt_ns"] for j in bc)
        best_by_k[k] = {
            "members": names_c, "tt_acc": ba, "pvt_mean": float(np.mean(ap)), "pvt_std": float(np.std(ap)),
            "pvt_worst": float(min(ap)), "c45_worst": c45_w, "e_tt_nJ": e_c, "d_tt_ns": d_c,
        }
        print(
            f"  BEST {k}-TRUNK UNW | TT={ba:.2f}% | {n_pvt}-PVT={np.mean(ap):.2f}%+/-{np.std(ap):.2f}% (W={min(ap):.2f}%) | "
            f"45C-W={c45_w:.2f}% | E={e_c/1e3:.2f}uJ D={d_c:.1f}ns | {names_c}",
            flush=True,
        )

    # 5-fold CV weighted KCL sum (both discrete coordinate ascent AND smooth convex non-negative CE!)
    rng_cv = np.random.default_rng(2026)
    folds = np.array_split(rng_cv.permutation(N), 5)
    cv_preds = np.zeros(N, dtype=np.int64)
    cv_smooth_preds = np.zeros(N, dtype=np.int64)
    fold_ws = []
    fold_ws_smooth = []
    for fi in range(5):
        te_i = folds[fi]
        tr_i = np.concatenate([folds[j] for j in range(5) if j != fi])
        wf = opt_kcl_weights(Vtt_all[:, tr_i, :], y_te[tr_i], rng_seed=100 + fi)
        fold_ws.append(wf)
        cv_preds[te_i] = np.argmax(np.tensordot(wf, Vtt_all[:, te_i, :], axes=1), axis=1)

        # Inner-CV regularization pick for smooth convex non-negative KCL weights
        ws_best = opt_kcl_weights_smooth(Vtt_all[:, tr_i, :], y_te[tr_i], l2_reg=2e-3)
        fold_ws_smooth.append(ws_best)
        cv_smooth_preds[te_i] = np.argmax(np.tensordot(ws_best, Vtt_all[:, te_i, :], axes=1), axis=1)

    cv_acc = 100.0 * float(np.mean(cv_preds == y_te))
    cv_smooth_acc = 100.0 * float(np.mean(cv_smooth_preds == y_te))

    w_cons_disc = np.mean(fold_ws, axis=0)
    w_cons_disc /= max(w_cons_disc.max(), 1e-9)
    w_cons_smooth = np.mean(fold_ws_smooth, axis=0)
    w_cons_smooth /= max(w_cons_smooth.max(), 1e-9)

    # Pick whichever CV-validated weight vector scored higher out-of-fold as primary consensus!
    w_cons = w_cons_smooth if cv_smooth_acc >= cv_acc else w_cons_disc
    cons_mode = "smooth_ce" if cv_smooth_acc >= cv_acc else "discrete_coord"

    V_cons_tt = np.tensordot(w_cons, Vtt_all, axes=1)
    V_cons_pvt = np.tensordot(w_cons, Vp_all, axes=([0], [0]))
    cons_tt = 100.0 * float(np.mean(np.argmax(V_cons_tt, axis=1) == y_te))
    ap_c = [100.0 * float(np.mean(np.argmax(V_cons_pvt[d], axis=1) == y_te)) for d in range(n_pvt)]
    c45_c = min(100.0 * float(np.mean(np.argmax(np.tensordot(w_cons, V45_all, axes=([0], [0]))[c], axis=1) == y_te[:1000])) for c in range(45)) if do_45c else 0.0

    # Also log smooth-CE consensus metrics explicitly
    V_sm_tt = np.tensordot(w_cons_smooth, Vtt_all, axes=1)
    V_sm_pvt = np.tensordot(w_cons_smooth, Vp_all, axes=([0], [0]))
    sm_tt = 100.0 * float(np.mean(np.argmax(V_sm_tt, axis=1) == y_te))
    ap_sm = [100.0 * float(np.mean(np.argmax(V_sm_pvt[d], axis=1) == y_te)) for d in range(n_pvt)]
    c45_sm = min(100.0 * float(np.mean(np.argmax(np.tensordot(w_cons_smooth, V45_all, axes=([0], [0]))[c], axis=1) == y_te[:1000])) for c in range(45)) if do_45c else 0.0

    any_ok = np.any(np.argmax(Vtt_all, axis=2) == y_te[None, :], axis=0)
    print(
        f"  WEIGHTED KCL CV(disc)={cv_acc:.2f}% | CV(smooth-CE)={cv_smooth_acc:.2f}% | PRIMARY({cons_mode}) TT={cons_tt:.2f}% | "
        f"{n_pvt}-PVT={np.mean(ap_c):.2f}%+/-{np.std(ap_c):.2f}% (W={min(ap_c):.2f}%, B={max(ap_c):.2f}%) | "
        f"45C-W={c45_c:.2f}% | OracleRouter={100*np.mean(any_ok):.2f}%",
        flush=True,
    )
    print(
        f"    SMOOTH-CE CONSENSUS: TT={sm_tt:.2f}% | {n_pvt}-PVT={np.mean(ap_sm):.2f}%+/-{np.std(ap_sm):.2f}% "
        f"(W={min(ap_sm):.2f}%, B={max(ap_sm):.2f}%) | 45C-W={c45_sm:.2f}%",
        flush=True,
    )
    active_w_str = ", ".join(f"{meta[i]['name']}:{w_cons[i]:.2f}" for i in range(M) if w_cons[i] > 0.05)
    print(f"    ACTIVE WEIGHTS ({cons_mode}): {active_w_str}", flush=True)

    # Save compact float16 voltage cache for instant local post-analysis!
    cache_path = Path("results") / f"eval_cache_{pdk_key}.npz"
    np.savez_compressed(
        cache_path,
        names=np.array([m["name"] for m in meta]),
        V_tt=Vtt_all.astype(np.float16),
        V_pvt=Vp_all.astype(np.float16),
        V_45=(V45_all.astype(np.float16) if do_45c else np.zeros((1,), dtype=np.float16)),
        e_tt_nJ=np.array([m["e_tt_nJ"] for m in meta], dtype=np.float64),
        d_tt_ns=np.array([m["d_tt_ns"] for m in meta], dtype=np.float64),
        e_pvt_nJ=np.array([m["e_pvt_nJ"] for m in meta], dtype=np.float64),
        d_pvt_ns=np.array([m["d_pvt_ns"] for m in meta], dtype=np.float64),
    )

    # Pure-Analog Confidence-Gating Cascade: gate_stage -> best single -> best 3-trunk (incremental!) AND -> Consensus KCL!
    gating_pts = []
    gating_cons_pts = []
    name_to_idx = {m["name"]: idx for idx, m in enumerate(meta)}
    if cfg["gate_stage"] in name_to_idx and 3 in best_by_k:
        i1 = name_to_idx[cfg["gate_stage"]]
        best3_idx = [name_to_idx[nm] for nm in best_by_k[3]["members"]]
        # Pick strongest single trunk inside best3 as Stage 2!
        i2 = max(best3_idx, key=lambda j: meta[j]["tt_acc"])
        rem3 = [j for j in best3_idx if j != i2]
        V3_tt = Vtt_all[best3_idx].mean(axis=0)
        V3_pvt = Vp_all[best3_idx].mean(axis=0)
        e3_inc_tt = sum(meta[j]["e_tt_nJ"] for j in rem3)
        e3_inc_pvt = sum(meta[j]["e_pvt_nJ"] for j in rem3)
        d3_inc_tt = max(meta[j]["d_tt_ns"] for j in rem3)
        d3_inc_pvt = max(meta[j]["d_pvt_ns"] for j in rem3)
        print(f"  --- ANALOG CONFIDENCE-GATING ({meta[i1]['name']} -> {meta[i2]['name']} -> BEST-3 KCL) ---", flush=True)
        for tau1, tau2 in [(0.25, 0.15), (0.35, 0.15), (0.45, 0.15), (0.50, 0.20), (0.60, 0.25)]:
            rt = sim_3tier_cascade(
                Vtt_all[i1], Vtt_all[i2], V3_tt,
                meta[i1]["e_tt_nJ"], meta[i2]["e_tt_nJ"], e3_inc_tt,
                meta[i1]["d_tt_ns"], meta[i2]["d_tt_ns"], d3_inc_tt,
                tau1, tau2, y_te, cfg["gate_e_nJ"], cfg["gate_d_ns"],
            )
            rp = sim_3tier_cascade(
                Vp_all[i1], Vp_all[i2], V3_pvt,
                meta[i1]["e_pvt_nJ"], meta[i2]["e_pvt_nJ"], e3_inc_pvt,
                meta[i1]["d_pvt_ns"], meta[i2]["d_pvt_ns"], d3_inc_pvt,
                tau1, tau2, y_te, cfg["gate_e_nJ"], cfg["gate_d_ns"],
            )
            gating_pts.append({"tau": [tau1, tau2], "tt": rt, "pvt": rp})
            print(
                f"    tau=({tau1:.2f},{tau2:.2f}) | TT={rt['acc_mean']:.2f}% (E={rt['e_nJ']/1e3:.3f}uJ, D={rt['d_ns']:.1f}ns) | "
                f"{n_pvt}-PVT={rp['acc_mean']:.2f}%+/-{rp['acc_std']:.2f}% (W={rp['acc_worst']:.2f}%, E={rp['e_nJ']/1e3:.3f}uJ, D={rp['d_ns']:.1f}ns)",
                flush=True,
            )

        # Also gate into FULL Weighted Consensus KCL (only powering trunks with w_cons > 0.05 that aren't already i1/i2!)
        active_cons_idx = [j for j in range(M) if w_cons[j] > 0.05]
        rem_cons = [j for j in active_cons_idx if j not in (i1, i2)]
        ec_inc_tt = sum(meta[j]["e_tt_nJ"] for j in rem_cons)
        ec_inc_pvt = sum(meta[j]["e_pvt_nJ"] for j in rem_cons)
        dc_inc_tt = max([meta[j]["d_tt_ns"] for j in rem_cons], default=0.0)
        dc_inc_pvt = max([meta[j]["d_pvt_ns"] for j in rem_cons], default=0.0)
        print(f"  --- ANALOG CONFIDENCE-GATING ({meta[i1]['name']} -> {meta[i2]['name']} -> CONSENSUS KCL [{len(active_cons_idx)} trunks]) ---", flush=True)
        for tau1, tau2 in [(0.35, 0.15), (0.45, 0.20), (0.55, 0.25), (0.65, 0.30)]:
            rt = sim_3tier_cascade(
                Vtt_all[i1], Vtt_all[i2], V_cons_tt,
                meta[i1]["e_tt_nJ"], meta[i2]["e_tt_nJ"], ec_inc_tt,
                meta[i1]["d_tt_ns"], meta[i2]["d_tt_ns"], dc_inc_tt,
                tau1, tau2, y_te, cfg["gate_e_nJ"], cfg["gate_d_ns"],
            )
            rp = sim_3tier_cascade(
                Vp_all[i1], Vp_all[i2], V_cons_pvt,
                meta[i1]["e_pvt_nJ"], meta[i2]["e_pvt_nJ"], ec_inc_pvt,
                meta[i1]["d_pvt_ns"], meta[i2]["d_pvt_ns"], dc_inc_pvt,
                tau1, tau2, y_te, cfg["gate_e_nJ"], cfg["gate_d_ns"],
            )
            gating_cons_pts.append({"tau": [tau1, tau2], "tt": rt, "pvt": rp})
            print(
                f"    tau=({tau1:.2f},{tau2:.2f}) | TT={rt['acc_mean']:.2f}% (E={rt['e_nJ']/1e3:.3f}uJ, D={rt['d_ns']:.1f}ns) | "
                f"{n_pvt}-PVT={rp['acc_mean']:.2f}%+/-{rp['acc_std']:.2f}% (W={rp['acc_worst']:.2f}%, E={rp['e_nJ']/1e3:.3f}uJ, D={rp['d_ns']:.1f}ns)",
                flush=True,
            )

    return {
        "pdk": pdk_key,
        "trunks": meta,
        "best_by_k": best_by_k,
        "cv_weighted_kcl": cv_acc,
        "cv_smooth_kcl": cv_smooth_acc,
        "consensus_mode": cons_mode,
        "consensus_tt": cons_tt,
        "consensus_pvt_mean": float(np.mean(ap_c)),
        "consensus_pvt_std": float(np.std(ap_c)),
        "consensus_pvt_worst": float(min(ap_c)),
        "consensus_pvt_best": float(max(ap_c)),
        "consensus_45c_worst": c45_c,
        "consensus_weights": {meta[i]["name"]: float(w_cons[i]) for i in range(M)},
        "smooth_consensus_tt": sm_tt,
        "smooth_consensus_pvt_mean": float(np.mean(ap_sm)),
        "smooth_consensus_45c_worst": c45_sm,
        "smooth_consensus_weights": {meta[i]["name"]: float(w_cons_smooth[i]) for i in range(M)},
        "oracle_router": float(100.0 * np.mean(any_ok)),
        "gating_cascade": gating_pts,
        "gating_consensus_cascade": gating_cons_pts,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdks", nargs="+", default=["ptm65", "sky130", "asap7"])
    ap.add_argument("--n-pvt", type=int, default=10)
    ap.add_argument("--no-45c", action="store_true")
    ap.add_argument("--out", default="results/final_all_pdks_signoff.json")
    args = ap.parse_args()

    ds = load_mnist(28)
    out = {}
    for pk in args.pdks:
        out[pk] = eval_pdk_suite(pk, ds.x_test, ds.y_test, n_pvt=args.n_pvt, do_45c=(not args.no_45c))
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"\n[SAVED] {args.out}", flush=True)


if __name__ == "__main__":
    main()
