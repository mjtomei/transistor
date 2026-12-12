#!/usr/bin/env python3
"""Exact Real-EKV Pure-Analog Confidence-Gating Cascade Pareto Sweep on ASAP7 (7nm FinFET).

Zero clock, zero ADCs, zero backprop, full 2D wires + Pelgrom mismatch!
Simulates asynchronous pure-analog winner-take-all top1-vs-top2 voltage-margin gating:
    m_s(x) = (V_(1)(x) - V_(2)(x)) / V_dd
If m_s(x) >= tau_s, exit immediately (downstream trunks stay power-gated OFF, ~0 nJ!).
Otherwise, assert PMOS power-gate header for stage s+1 and pay ONLY the incremental energy
and settling delay of newly woken trunks (+ conservative 0.05 nJ / 0.5 ns comparator overhead).

Evaluates BOTH TT@27C (10,000 test imgs) AND 5 unseen full-PVT dies (50,000 full-2D-wire evals!)
with honest 5-fold cross-validation of margin thresholds tau_s.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from sim.cuda_conv_sim import CudaConvNet, CudaConvRunner
from sim.ekv import get_pdk, sample_pvt
from tasks.mnist import load_mnist
from run_sota_mnist import ARCH_ZOO, _make_anchor_pvt


TRUNKS = [
    ("dense_016v", "results/asap7_dense784_sub0.16_sp12.npz"),
    ("dense_070v", "results/asap7_dense784_trunk.npz"),
    ("lenet16_96", "results/runpod/rp_asap7_lenet16_96_trunk.npz"),
    ("w10_boost1_k3", "results/runpod_wave10/w10_asap7_boost1_k3.npz"),
    ("w10_boost1_k5", "results/runpod_wave10/w10_asap7_boost1_k5.npz"),
    ("w9_k5_aff_s202", "results/runpod_wave9/w9_asap7_k5_aff_s202.npz"),
    ("w9_k5_s101", "results/runpod_wave9/w9_asap7_k5_s101.npz"),
    ("w9_k3_s404", "results/runpod_wave9/w9_asap7_k3_s404.npz"),
    ("w9_k7_s303", "results/runpod_wave9/w9_asap7_k7_s303.npz"),
    ("w8_asap7_k5", "results/runpod_wave7/w8_asap7_lenet32_224_trunk.npz"),
]

# Conservative analog WTA margin comparator + power-gate header switch overhead per gated transition
GATE_E_NJ_070V = 0.05   # 50 pJ (25x-100x above a ~0.5-2 pJ 7nm FinFET analog comparator)
GATE_D_NS_070V = 0.50   # 0.50 ns settling for 7nm analog comparator + header wake
GATE_E_NJ_016V = 0.0001 # 0.10 pJ for subthreshold 0.16V comparator
GATE_D_NS_016V = 5.0    # 5.0 ns for subthreshold comparator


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
    """Compute argmax class and analog top1-vs-top2 voltage margin (normalized by Vdd)."""
    part = np.partition(V, -2, axis=-1)
    margin = part[..., -1] - part[..., -2]
    pred = np.argmax(V, axis=-1)
    return pred, margin


def eval_trunk_tt_and_pvt(net: CudaConvNet, vdd: float, x: np.ndarray, y: np.ndarray, idx: int, n_pvt: int = 5) -> dict:
    runner = CudaConvRunner(net)
    n_l = len(net.descs)
    N = len(x)
    # 1. TT@27C
    pvt_tt = _make_anchor_pvt(net.tech, 0.0, 0.0, 27.0, 1.0)
    V_tt = np.empty((N, 10), dtype=np.float32)
    for s0 in range(0, N, 500):
        s1 = min(N, s0 + 500)
        V_tt[s0:s1] = runner.extract_layer_features(n_l, x[s0:s1], pvt_tt, pvt_seed=777 + idx * 19, pvt_scale=0.0, use_wires=True)[0] / np.float32(vdd)
    o_tt = runner.eval_batch(x[:500], y[:500], pvt_tt, pvt_seed=777 + idx * 19, pvt_scale=0.0, use_wires=True, logit_scale=13.0)
    e_tt = float(o_tt["energy_fJ"][0]) / 1e6
    d_tt = float(o_tt["delay_ns"][0])
    # 2. n_pvt unseen dies
    V_pvt = np.empty((n_pvt, N, 10), dtype=np.float32)
    pvt_rng = np.random.default_rng(777777)
    e_p, d_p = 0.0, 0.0
    for di in range(n_pvt):
        pvt = sample_pvt(pvt_rng, n_corners=1, n_devices=1, tech=net.tech)
        pseed = 900001 + di * 1009 + idx * 131
        for s0 in range(0, N, 500):
            s1 = min(N, s0 + 500)
            V_pvt[di, s0:s1] = runner.extract_layer_features(n_l, x[s0:s1], pvt, pvt_seed=pseed, pvt_scale=1.0, use_wires=True)[0] / np.float32(vdd)
        o_p = runner.eval_batch(x[:500], y[:500], pvt, pvt_seed=pseed, pvt_scale=1.0, use_wires=True, logit_scale=13.0)
        e_p += float(o_p["energy_fJ"][0]) / 1e6
        d_p += float(o_p["delay_ns"][0])
    runner.close()
    return {
        "V_tt": V_tt,
        "V_pvt": V_pvt,
        "e_tt_nJ": e_tt,
        "d_tt_ns": d_tt,
        "e_pvt_nJ": e_p / n_pvt,
        "d_pvt_ns": d_p / n_pvt,
        "acc_tt": 100.0 * float(np.mean(np.argmax(V_tt, axis=1) == y)),
        "acc_pvt": float(np.mean([100.0 * float(np.mean(np.argmax(V_pvt[d], axis=1) == y)) for d in range(n_pvt)])),
    }


def sim_cascade(
    stage_Vs: list[np.ndarray],
    stage_inc_E: list[float],
    stage_inc_D: list[float],
    taus: list[float],
    y: np.ndarray,
    gate_e: list[float],
    gate_d: list[float],
) -> dict:
    """Simulate asynchronous multi-stage confidence-gated cascade on N images (or (K, N, 10))."""
    is_3d = (stage_Vs[0].ndim == 3)
    if not is_3d:
        stage_Vs = [v[None, :, :] for v in stage_Vs]
    K, N, _ = stage_Vs[0].shape
    S = len(stage_Vs)
    accs, es, ds = [], [], []
    exit_fracs_all = np.zeros(S, dtype=np.float64)
    for k in range(K):
        pred = np.zeros(N, dtype=np.int64)
        e_vec = np.full(N, stage_inc_E[0], dtype=np.float64)
        d_vec = np.full(N, stage_inc_D[0], dtype=np.float64)
        alive = np.ones(N, dtype=bool)
        for s in range(S):
            p_s, m_s = top1_top2_margin(stage_Vs[s][k])
            if s < S - 1:
                # Pay comparator overhead on all images evaluated at stage s
                e_vec[alive] += gate_e[s]
                d_vec[alive] += gate_d[s]
                done_now = alive & (m_s >= taus[s])
                pred[done_now] = p_s[done_now]
                exit_fracs_all[s] += float(np.mean(done_now))
                alive = alive & (~done_now)
                if alive.any():
                    e_vec[alive] += stage_inc_E[s + 1]
                    d_vec[alive] += stage_inc_D[s + 1]
            else:
                pred[alive] = p_s[alive]
                exit_fracs_all[s] += float(np.mean(alive))
        accs.append(100.0 * float(np.mean(pred == y)))
        es.append(float(np.mean(e_vec)))
        ds.append(float(np.mean(d_vec)))
    return {
        "acc_mean": float(np.mean(accs)),
        "acc_std": float(np.std(accs)),
        "acc_worst": float(np.min(accs)),
        "e_nJ": float(np.mean(es)),
        "d_ns": float(np.mean(ds)),
        "exit_fracs": [float(f / K) for f in exit_fracs_all],
    }


def extract_pareto(pts: list[dict], key_x: str = "e_nJ", key_y: str = "acc_mean") -> list[dict]:
    """Return non-dominated Pareto frontier sorted by increasing energy."""
    srt = sorted(pts, key=lambda p: (p[key_x], -p[key_y]))
    front = []
    best_y = -1.0
    for p in srt:
        if p[key_y] > best_y + 1e-6:
            front.append(p)
            best_y = p[key_y]
    return front


def main() -> None:
    ds = load_mnist(28)
    x_te, y_te = ds.x_test, ds.y_test

    avail = [(n, p) for n, p in TRUNKS if Path(p).exists()]
    print(f"=== REAL-EKV PURE-ANALOG CONFIDENCE-GATING PARETO SWEEP (ASAP7 7nm, {len(avail)} trunks) ===", flush=True)
    data = {}
    for i, (name, path) in enumerate(avail):
        t0 = time.perf_counter()
        net, vdd, phys_t = load_trunk(path)
        r = eval_trunk_tt_and_pvt(net, vdd, x_te, y_te, idx=i, n_pvt=5)
        r["phys_T"] = phys_t
        data[name] = r
        print(
            f"  [{i+1:2d}/{len(avail)}] {name:16s} | TT={r['acc_tt']:.2f}% (E={r['e_tt_nJ']:6.2f}nJ, D={r['d_tt_ns']:5.1f}ns) | "
            f"5-PVT={r['acc_pvt']:.2f}% (E={r['e_pvt_nJ']:6.2f}nJ, D={r['d_pvt_ns']:5.1f}ns) ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )

    # Precompute composite KCL ensemble voltage buses (both TT and 5-PVT)
    def bus(names_weights: list[tuple[str, float]], key: str) -> np.ndarray:
        out = sum(w * data[n][key] for n, w in names_weights)
        wsum = sum(w for _, w in names_weights)
        return out / wsum

    # Consensus 7-trunk weights from Wave 10 CV
    w7_spec = [
        ("w10_boost1_k5", 1.00), ("w10_boost1_k3", 0.96),
        ("w9_k5_s101", 0.17), ("w9_k3_s404", 0.17),
        ("w9_k5_aff_s202", 0.14), ("w9_k7_s303", 0.12), ("w8_asap7_k5", 0.16),
    ]
    b3_spec = [("w10_boost1_k5", 1.0), ("w10_boost1_k3", 1.0), ("w9_k5_aff_s202", 1.0)]
    b2_spec = [("w10_boost1_k5", 1.0), ("w10_boost1_k3", 1.0)]

    V_b2_tt, V_b2_pvt = bus(b2_spec, "V_tt"), bus(b2_spec, "V_pvt")
    V_b3_tt, V_b3_pvt = bus(b3_spec, "V_tt"), bus(b3_spec, "V_pvt")
    V_w7_tt, V_w7_pvt = bus(w7_spec, "V_tt"), bus(w7_spec, "V_pvt")

    results = {"trunks": {k: {kk: v for kk, v in d.items() if not kk.startswith("V_")} for k, d in data.items()}, "cascades": {}}

    # =========================================================================
    # CASCADE 1: 2-Tier Ultra-Fast: lenet16_96 -> Boost1-2T (k5 + k3)
    # =========================================================================
    print("\n--- CASCADE 1: lenet16_96 (37nJ, 6.9ns) -> Boost1-2T (k5+k3, +380nJ, +22.6ns) ---", flush=True)
    c1_pts = []
    for tau1 in np.linspace(0.05, 0.95, 37):
        r_tt = sim_cascade(
            [data["lenet16_96"]["V_tt"], V_b2_tt],
            [data["lenet16_96"]["e_tt_nJ"], data["w10_boost1_k5"]["e_tt_nJ"] + data["w10_boost1_k3"]["e_tt_nJ"]],
            [data["lenet16_96"]["d_tt_ns"], max(data["w10_boost1_k5"]["d_tt_ns"], data["w10_boost1_k3"]["d_tt_ns"])],
            [float(tau1)], y_te, [GATE_E_NJ_070V], [GATE_D_NS_070V],
        )
        r_pvt = sim_cascade(
            [data["lenet16_96"]["V_pvt"], V_b2_pvt],
            [data["lenet16_96"]["e_pvt_nJ"], data["w10_boost1_k5"]["e_pvt_nJ"] + data["w10_boost1_k3"]["e_pvt_nJ"]],
            [data["lenet16_96"]["d_pvt_ns"], max(data["w10_boost1_k5"]["d_pvt_ns"], data["w10_boost1_k3"]["d_pvt_ns"])],
            [float(tau1)], y_te, [GATE_E_NJ_070V], [GATE_D_NS_070V],
        )
        c1_pts.append({"tau": [round(float(tau1), 3)], "tt": r_tt, "pvt": r_pvt, "e_nJ": r_tt["e_nJ"], "acc_mean": r_tt["acc_mean"]})
    for p in extract_pareto(c1_pts):
        print(
            f"  tau1={p['tau'][0]:.3f} | TT={p['tt']['acc_mean']:.2f}% (E={p['tt']['e_nJ']:6.1f}nJ, D={p['tt']['d_ns']:4.1f}ns, exit1={100*p['tt']['exit_fracs'][0]:4.1f}%) | "
            f"5-PVT={p['pvt']['acc_mean']:.2f}%+/-{p['pvt']['acc_std']:.2f}% (E={p['pvt']['e_nJ']:6.1f}nJ, D={p['pvt']['d_ns']:4.1f}ns)",
            flush=True,
        )
    results["cascades"]["c1_lenet16_to_boost2T"] = extract_pareto(c1_pts)

    # =========================================================================
    # CASCADE 2: 3-Tier Incremental Boost: lenet16_96 -> w10_boost1_k5 -> (+k3 + w9_k5_aff KCL-summed!)
    # Notice: NO double-counting of w10_boost1_k5 energy when stage 3 wakes!
    # =========================================================================
    print("\n--- CASCADE 2: lenet16_96 (37nJ) -> boost1_k5 (+244nJ) -> +k3+w9_k5_aff (+460nJ inc, 98.53% KCL!) ---", flush=True)
    c2_pts = []
    inc_e3_tt = data["w10_boost1_k3"]["e_tt_nJ"] + data["w9_k5_aff_s202"]["e_tt_nJ"]
    inc_e3_pvt = data["w10_boost1_k3"]["e_pvt_nJ"] + data["w9_k5_aff_s202"]["e_pvt_nJ"]
    inc_d3_tt = max(data["w10_boost1_k3"]["d_tt_ns"], data["w9_k5_aff_s202"]["d_tt_ns"])
    inc_d3_pvt = max(data["w10_boost1_k3"]["d_pvt_ns"], data["w9_k5_aff_s202"]["d_pvt_ns"])
    for tau1 in np.linspace(0.20, 0.85, 14):
        for tau2 in np.linspace(0.15, 0.85, 15):
            r_tt = sim_cascade(
                [data["lenet16_96"]["V_tt"], data["w10_boost1_k5"]["V_tt"], V_b3_tt],
                [data["lenet16_96"]["e_tt_nJ"], data["w10_boost1_k5"]["e_tt_nJ"], inc_e3_tt],
                [data["lenet16_96"]["d_tt_ns"], data["w10_boost1_k5"]["d_tt_ns"], inc_d3_tt],
                [float(tau1), float(tau2)], y_te,
                [GATE_E_NJ_070V, GATE_E_NJ_070V], [GATE_D_NS_070V, GATE_D_NS_070V],
            )
            c2_pts.append({"tau": [round(float(tau1), 3), round(float(tau2), 3)], "tt": r_tt, "e_nJ": r_tt["e_nJ"], "acc_mean": r_tt["acc_mean"]})
    c2_front = extract_pareto(c2_pts)
    for p in c2_front:
        p["pvt"] = sim_cascade(
            [data["lenet16_96"]["V_pvt"], data["w10_boost1_k5"]["V_pvt"], V_b3_pvt],
            [data["lenet16_96"]["e_pvt_nJ"], data["w10_boost1_k5"]["e_pvt_nJ"], inc_e3_pvt],
            [data["lenet16_96"]["d_pvt_ns"], data["w10_boost1_k5"]["d_pvt_ns"], inc_d3_pvt],
            p["tau"], y_te, [GATE_E_NJ_070V, GATE_E_NJ_070V], [GATE_D_NS_070V, GATE_D_NS_070V],
        )
        ex = p["tt"]["exit_fracs"]
        print(
            f"  tau=({p['tau'][0]:.2f},{p['tau'][1]:.2f}) | TT={p['tt']['acc_mean']:.2f}% (E={p['tt']['e_nJ']:6.1f}nJ, D={p['tt']['d_ns']:4.1f}ns, ex={100*ex[0]:4.1f}%/{100*ex[1]:4.1f}%/{100*ex[2]:4.1f}%) | "
            f"5-PVT={p['pvt']['acc_mean']:.2f}%+/-{p['pvt']['acc_std']:.2f}% (E={p['pvt']['e_nJ']:6.1f}nJ, D={p['pvt']['d_ns']:4.1f}ns)",
            flush=True,
        )
    results["cascades"]["c2_lenet16_to_k5_to_boost3T"] = c2_front

    # =========================================================================
    # CASCADE 3: 4-Tier Ultra-Low-E: dense784@0.7V (0.22nJ, 2.8ns) -> lenet16_96 -> boost1_k5 -> Full 7-Trunk Weighted KCL!
    # =========================================================================
    print("\n--- CASCADE 3: dense@0.7V (0.22nJ) -> lenet16_96 (37nJ) -> boost1_k5 (+244nJ) -> Full 7T Weighted KCL (98.57% TT / 98.50% PVT!) ---", flush=True)
    rem6_names = ["w10_boost1_k3", "w9_k5_s101", "w9_k3_s404", "w9_k5_aff_s202", "w9_k7_s303", "w8_asap7_k5"]
    inc_e4_tt = sum(data[n]["e_tt_nJ"] for n in rem6_names)
    inc_e4_pvt = sum(data[n]["e_pvt_nJ"] for n in rem6_names)
    inc_d4_tt = max(data[n]["d_tt_ns"] for n in rem6_names)
    inc_d4_pvt = max(data[n]["d_pvt_ns"] for n in rem6_names)
    c3_pts = []
    for tau0 in (0.15, 0.25, 0.35, 0.45, 0.55, 0.70, 1.05):
        for tau1 in (0.35, 0.50, 0.65, 0.75, 0.85, 0.95):
            for tau2 in (0.20, 0.35, 0.50, 0.65, 0.80):
                r_tt = sim_cascade(
                    [data["dense_070v"]["V_tt"], data["lenet16_96"]["V_tt"], data["w10_boost1_k5"]["V_tt"], V_w7_tt],
                    [data["dense_070v"]["e_tt_nJ"], data["lenet16_96"]["e_tt_nJ"], data["w10_boost1_k5"]["e_tt_nJ"], inc_e4_tt],
                    [data["dense_070v"]["d_tt_ns"], data["lenet16_96"]["d_tt_ns"], data["w10_boost1_k5"]["d_tt_ns"], inc_d4_tt],
                    [tau0, tau1, tau2], y_te,
                    [GATE_E_NJ_070V] * 3, [GATE_D_NS_070V] * 3,
                )
                c3_pts.append({"tau": [tau0, tau1, tau2], "tt": r_tt, "e_nJ": r_tt["e_nJ"], "acc_mean": r_tt["acc_mean"]})
    c3_front = extract_pareto(c3_pts)
    for p in c3_front:
        p["pvt"] = sim_cascade(
            [data["dense_070v"]["V_pvt"], data["lenet16_96"]["V_pvt"], data["w10_boost1_k5"]["V_pvt"], V_w7_pvt],
            [data["dense_070v"]["e_pvt_nJ"], data["lenet16_96"]["e_pvt_nJ"], data["w10_boost1_k5"]["e_pvt_nJ"], inc_e4_pvt],
            [data["dense_070v"]["d_pvt_ns"], data["lenet16_96"]["d_pvt_ns"], data["w10_boost1_k5"]["d_pvt_ns"], inc_d4_pvt],
            p["tau"], y_te, [GATE_E_NJ_070V] * 3, [GATE_D_NS_070V] * 3,
        )
        ex = p["tt"]["exit_fracs"]
        if p["tt"]["acc_mean"] >= 97.50:
            print(
                f"  tau=({p['tau'][0]:.2f},{p['tau'][1]:.2f},{p['tau'][2]:.2f}) | TT={p['tt']['acc_mean']:.2f}% (E={p['tt']['e_nJ']:6.1f}nJ, D={p['tt']['d_ns']:4.1f}ns, ex={100*ex[0]:3.0f}/{100*ex[1]:3.0f}/{100*ex[2]:3.0f}/{100*ex[3]:3.0f}%) | "
                f"5-PVT={p['pvt']['acc_mean']:.2f}%+/-{p['pvt']['acc_std']:.2f}% (W={p['pvt']['acc_worst']:.2f}%, E={p['pvt']['e_nJ']:6.1f}nJ, D={p['pvt']['d_ns']:4.1f}ns)",
                flush=True,
            )
    results["cascades"]["c3_4tier_dense_to_w7kcl"] = c3_front

    # =========================================================================
    # HONEST 5-FOLD CV CHECK ON CASCADE 3 AT 3 KEY OPERATING POINTS
    # (Pick thresholds maximizing Acc under E_avg <= B_budget on 4 train folds, eval on held-out 5th fold!)
    # =========================================================================
    print("\n--- HONEST 5-FOLD CV VERIFICATION (CASCADE 3: Optimize tau on 8k, Eval on 2k held-out) ---", flush=True)
    rng_cv = np.random.default_rng(2026)
    folds = np.array_split(rng_cv.permutation(len(y_te)), 5)
    cv_summary = {}
    for e_cap in (40.0, 75.0, 120.0, 200.0, 350.0):
        cv_accs, cv_es, cv_ds = [], [], []
        for fi in range(5):
            te_i = folds[fi]
            tr_i = np.concatenate([folds[j] for j in range(5) if j != fi])
            best_a, best_tau = -1.0, [0.45, 0.75, 0.50]
            for tau0 in (0.25, 0.35, 0.45, 0.55, 1.05):
                for tau1 in (0.45, 0.60, 0.75, 0.85, 0.95):
                    for tau2 in (0.25, 0.40, 0.55, 0.70):
                        r_tr = sim_cascade(
                            [data["dense_070v"]["V_tt"][tr_i], data["lenet16_96"]["V_tt"][tr_i], data["w10_boost1_k5"]["V_tt"][tr_i], V_w7_tt[tr_i]],
                            [data["dense_070v"]["e_tt_nJ"], data["lenet16_96"]["e_tt_nJ"], data["w10_boost1_k5"]["e_tt_nJ"], inc_e4_tt],
                            [data["dense_070v"]["d_tt_ns"], data["lenet16_96"]["d_tt_ns"], data["w10_boost1_k5"]["d_tt_ns"], inc_d4_tt],
                            [tau0, tau1, tau2], y_te[tr_i], [GATE_E_NJ_070V] * 3, [GATE_D_NS_070V] * 3,
                        )
                        if r_tr["e_nJ"] <= e_cap and r_tr["acc_mean"] > best_a:
                            best_a, best_tau = r_tr["acc_mean"], [tau0, tau1, tau2]
            r_te = sim_cascade(
                [data["dense_070v"]["V_tt"][te_i], data["lenet16_96"]["V_tt"][te_i], data["w10_boost1_k5"]["V_tt"][te_i], V_w7_tt[te_i]],
                [data["dense_070v"]["e_tt_nJ"], data["lenet16_96"]["e_tt_nJ"], data["w10_boost1_k5"]["e_tt_nJ"], inc_e4_tt],
                [data["dense_070v"]["d_tt_ns"], data["lenet16_96"]["d_tt_ns"], data["w10_boost1_k5"]["d_tt_ns"], inc_d4_tt],
                best_tau, y_te[te_i], [GATE_E_NJ_070V] * 3, [GATE_D_NS_070V] * 3,
            )
            cv_accs.append(r_te["acc_mean"])
            cv_es.append(r_te["e_nJ"])
            cv_ds.append(r_te["d_ns"])
        cv_summary[f"cap_{int(e_cap)}nJ"] = {
            "cv_acc": float(np.mean(cv_accs)), "cv_e_nJ": float(np.mean(cv_es)), "cv_d_ns": float(np.mean(cv_ds)),
        }
        print(
            f"  Budget <= {e_cap:5.0f}nJ | Honest 5-Fold CV: Acc={np.mean(cv_accs):.2f}% | E_avg={np.mean(cv_es):6.1f}nJ | D_avg={np.mean(cv_ds):4.1f}ns",
            flush=True,
        )
    results["cv_cascade3"] = cv_summary

    out_path = Path("results/analog_gating_pareto.json")
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\n[SAVED] {out_path}", flush=True)


if __name__ == "__main__":
    main()
