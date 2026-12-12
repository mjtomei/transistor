#!/usr/bin/env python3
"""Close Simulation Gaps (1) & (2):
  - Realistic WTA Margin Comparator Input-Referred Offset (sigma_off = 0..50 mV, 30 MC trials)
  - Nodal Thermal (kT/C) + 1/f Voltage Noise Injection (sigma_n = 0..25 mV, 30 MC trials)
across our Wave 15 EDP Cascades on ASAP7 (7nm), PTM65 (65nm), and SKY130 (130nm).
"""
from __future__ import annotations

import json
import numpy as np
from tasks.mnist import load_mnist


def load_c(p: str):
    c = np.load(p, allow_pickle=True)
    return (
        c["V_tt"].astype(np.float64),
        c["V_pvt"].astype(np.float64),
        float(c["e_tt_nJ"]),
        float(c["d_tt_ns"]),
        float(c["e_pvt_nJ"]),
        float(c["d_pvt_ns"]),
    )


def eval_cascade_noisy(
    V1, V2, V3, e1, e2, e3i, d1, d2, d3i, t1, t2, ge, gd, y, vdd_nom,
    comp_off_mV: float = 0.0, node_noise_mV: float = 0.0, n_trials: int = 30, seed: int = 42,
):
    rng = np.random.default_rng(seed)
    N = len(y)
    # Normalized noise/offset in V/Vdd units!
    sig_off = (comp_off_mV * 1e-3) / vdd_nom
    sig_n = (node_noise_mV * 1e-3) / vdd_nom
    accs, es, ds = [], [], []
    for _ in range(n_trials):
        v1 = V1 + (rng.normal(0.0, sig_n, size=V1.shape) if sig_n > 0 else 0.0)
        v2 = V2 + (rng.normal(0.0, sig_n, size=V2.shape) if sig_n > 0 else 0.0)
        v3 = V3 + (rng.normal(0.0, sig_n, size=V3.shape) if sig_n > 0 else 0.0)
        p1 = np.argmax(v1, axis=1)
        m1 = np.partition(v1, -2, axis=1)[:, -1] - np.partition(v1, -2, axis=1)[:, -2]
        p2 = np.argmax(v2, axis=1)
        m2 = np.partition(v2, -2, axis=1)[:, -1] - np.partition(v2, -2, axis=1)[:, -2]
        p3 = np.argmax(v3, axis=1)
        # Per-die fixed comparator offset (different per die!) + per-sample thermal jitter
        off1 = rng.normal(0.0, sig_off) if sig_off > 0 else 0.0
        off2 = rng.normal(0.0, sig_off) if sig_off > 0 else 0.0
        ok1 = (m1 + off1) >= t1
        a2 = ~ok1
        ok2 = a2 & ((m2 + off2) >= t2)
        a3 = a2 & (~ok2)
        pred = np.where(ok1, p1, np.where(ok2, p2, p3))
        ev = np.full(N, e1 + ge)
        dv = np.full(N, d1 + gd)
        ev[a2] += e2 + ge
        dv[a2] += d2 + gd
        ev[a3] += e3i
        dv[a3] += d3i
        accs.append(100.0 * float(np.mean(pred == y)))
        es.append(float(np.mean(ev)))
        ds.append(float(np.mean(dv)))
    e_m, d_m = float(np.mean(es)), float(np.mean(ds))
    return {
        "acc_mean": float(np.mean(accs)), "acc_std": float(np.std(accs)), "acc_worst": float(np.min(accs)),
        "e_nJ": e_m, "d_ns": d_m, "edp_fJs": e_m * d_m / 1e3,
    }


def main() -> None:
    ds = load_mnist(28)
    y = ds.y_test

    # 1. ASAP7 (7nm, 0.55V/0.70V): lv_v055_16_96 -> w10_boost1_k3 -> BEST-3 @ tau=(0.60, 0.25) [98.64%, 0.98 fJ*s]
    da7 = np.load("/home/matt/transistor/results/eval_cache_asap7_w14.npz", allow_pickle=True)
    na7 = list(da7["names"]); ia7 = {n: i for i, n in enumerate(na7)}
    Vta7 = da7["V_tt"].astype(np.float64); eta7, dta7 = da7["e_tt_nJ"], da7["d_tt_ns"]
    v1a, _, e1a, d1a, _, _ = load_c("/home/matt/transistor/results/low_vdd/eval_cache_lv_asap7_v055.npz")
    b3a = [ia7["w10_asap7_boost1_k5"], ia7["w10_asap7_boost1_k3"], ia7["w13_asap7_res_k3"]]
    i2a = ia7["w10_asap7_boost1_k3"]; rem_a = [j for j in b3a if j != i2a]
    V3a = Vta7[b3a].mean(axis=0)
    e3a, d3a = sum(eta7[j] for j in rem_a), max(dta7[j] for j in rem_a)

    # 2. PTM65 (65nm, 1.15V/1.20V): edp_16_64 -> edp_boost1_k3 -> CONSENSUS-5 @ tau=(0.35, 0.15) [98.61%, 49.6 fJ*s]
    dp65 = np.load("/home/matt/transistor/results/eval_cache_ptm65_w14.npz", allow_pickle=True)
    n65 = list(dp65["names"]); i65 = {n: i for i, n in enumerate(n65)}
    Vt65 = dp65["V_tt"].astype(np.float64); et65, dt65 = dp65["e_tt_nJ"], dp65["d_tt_ns"]
    v1p, _, e1p, d1p, _, _ = load_c("/home/matt/transistor/results/runpod_wave15_edp/eval_cache_edp_ptm65_lenet16_64_v115.npz")
    v2p, _, e2p, d2p, _, _ = load_c("/home/matt/transistor/results/runpod_wave15_edp/eval_cache_edp_ptm65_boost1_k3_v115.npz")
    w_c65 = np.zeros(len(n65))
    for k, v in [("w11_ptm65_base_k5", 0.15), ("w11_ptm65_boost1_k5", 1.00), ("w12_ptm65_boost2_k5_aff", 0.55), ("w13_ptm65_res_k5", 0.88), ("w14_ptm65_res_k3", 0.72)]:
        w_c65[i65[k]] = v
    V3p = np.tensordot(w_c65, Vt65, axes=1)
    c65_idx = [j for j in range(len(n65)) if w_c65[j] > 0]
    e3p, d3p = sum(et65[j] for j in c65_idx), max(dt65[j] for j in c65_idx)

    # 3. SKY130 (130nm, 1.65V/1.80V): edp_sky130_16_64 -> boost1_k3 -> BEST-3 @ tau=(0.25, 0.15) [98.31%, 1234 fJ*s]
    ds130 = np.load("/home/matt/transistor/results/eval_cache_sky130_w14.npz", allow_pickle=True)
    n130 = list(ds130["names"]); i130 = {n: i for i, n in enumerate(n130)}
    Vt130 = ds130["V_tt"].astype(np.float64); et130, dt130 = ds130["e_tt_nJ"], ds130["d_tt_ns"]
    v1s, _, e1s, d1s, _, _ = load_c("/home/matt/transistor/results/low_vdd/eval_cache_edp_sky130_16_64.npz")
    b3s = [i130["w11_sky130_lenet16_96"], i130["w11_sky130_boost1_k5"], i130["w11_sky130_boost1_k3"]]
    i2s = i130["w11_sky130_boost1_k3"]; rem_s = [j for j in b3s if j != i2s]
    V3s = Vt130[b3s].mean(axis=0)
    e3s, d3s = sum(et130[j] for j in rem_s), max(dt130[j] for j in rem_s)

    suites = [
        ("ASAP7_7nm_98.64%", v1a, Vta7[i2a], V3a, e1a, eta7[i2a], e3a, d1a, dta7[i2a], d3a, 0.60, 0.25, 0.05, 0.5, 0.55),
        ("PTM65_65nm_98.61%", v1p, v2p, V3p, e1p, e2p, e3p, d1p, d2p, d3p, 0.35, 0.15, 0.15, 1.5, 1.15),
        ("SKY130_130nm_98.31%", v1s, Vt130[i2s], V3s, e1s, et130[i2s], e3s, d1s, dt130[i2s], d3s, 0.25, 0.15, 0.50, 3.0, 1.65),
    ]

    out = {}
    for name, V1, V2, V3, e1, e2, e3, d1, d2, d3, t1, t2, ge, gd, vdd in suites:
        print(f"\n=== {name} (Vdd_ref={vdd}V) ===")
        out[name] = {}
        for off_mv, n_mv in [(0, 0), (10, 0), (20, 0), (30, 0), (50, 0), (0, 5), (0, 10), (0, 20), (20, 5), (30, 10)]:
            r = eval_cascade_noisy(V1, V2, V3, e1, e2, e3, d1, d2, d3, t1, t2, ge, gd, y, vdd, off_mv, n_mv, n_trials=(1 if off_mv == 0 and n_mv == 0 else 40))
            out[name][f"off{off_mv}mV_noise{n_mv}mV"] = r
            print(f"  off={off_mv:2d}mV noise={n_mv:2d}mV | Acc={r['acc_mean']:.2f}%+/-{r['acc_std']:.2f}% (W={r['acc_worst']:.2f}%) | E={r['e_nJ']:6.1f}nJ D={r['d_ns']:5.1f}ns EDP={r['edp_fJs']:6.2f}fJ*s")

    with open("/home/matt/transistor/results/noise_and_offset_signoff.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\n[SAVED] /home/matt/transistor/results/noise_and_offset_signoff.json")


if __name__ == "__main__":
    main()
