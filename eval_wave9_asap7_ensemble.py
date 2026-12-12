#!/usr/bin/env python3
"""Evaluate Wave 9 Multi-Scale ASAP7 (7nm FinFET) Parallel KCL Sum Ensembles!

Phase 1 (~5 min): Full 10,000-img TT@27C (full 2D wires) for all 8 ASAP7 trunks + all ensemble tables!
Phase 2 (~35 min): Full 10,000-img x 10 unseen full-PVT dies + 45 deterministic +/-3sigma foundry corners (1k imgs)!
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from run_sota_mnist import ARCH_ZOO, _make_anchor_pvt
from sim.cuda_conv_sim import CudaConvNet, CudaConvRunner
from sim.ekv import PVTSample, get_pdk, sample_pvt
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


def build_45_corners(tech) -> tuple[list[str], list[PVTSample]]:
    proc_corners = [("TT", 0.0, 0.0), ("FF", -3.0, -3.0), ("SS", +3.0, +3.0), ("FS", -3.0, +3.0), ("SF", +3.0, -3.0)]
    temps = [-20.0, 27.0, 100.0]
    vdds = [0.90, 1.00, 1.10]
    names, pvts = [], []
    for pname, ns, ps in proc_corners:
        for tc in temps:
            for vm in vdds:
                names.append(f"{pname}@{int(tc)}C@{vm:.2f}Vdd")
                pvts.append(_make_anchor_pvt(tech, ns, ps, tc, vm))
    return names, pvts


def eval_trunk_logits(
    net: CudaConvNet,
    x: np.ndarray,
    pvts: list[PVTSample],
    trunk_idx: int,
    base_seed: int,
    pvt_scale: float = 1.0,
    chunk: int = 1000,
) -> tuple[np.ndarray, float, float, float]:
    runner = CudaConvRunner(net)
    K = len(pvts)
    N = len(x)
    n_layers = len(net.descs)
    V = np.empty((K, N, 10), dtype=np.float32)
    e_sum = d_sum = c_sum = 0.0
    for k, pvt_1 in enumerate(pvts):
        p_seed = 555555 + trunk_idx * 100003 + k * 7919 + base_seed
        for s0 in range(0, N, chunk):
            s1 = min(N, s0 + chunk)
            V[k, s0:s1] = runner.extract_layer_features(
                n_layers, x[s0:s1], pvt_1,
                pvt_seed=p_seed, pvt_scale=pvt_scale, use_wires=True,
            )[0]
        o = runner.eval_batch(
            x[:500], np.zeros(500, dtype=np.int64), pvt_1,
            pvt_seed=p_seed, pvt_scale=pvt_scale, use_wires=True, logit_scale=13.0,
        )
        e_sum += float(o["energy_fJ"][0]) / 1e3
        d_sum += float(o["delay_ns"][0])
        c_sum += float(o["conv"][0])
    runner.close()
    return V, e_sum / K, d_sum / K, 100.0 * c_sum / K


def score_V(V: np.ndarray, y: np.ndarray) -> dict:
    accs = 100.0 * np.mean(np.argmax(V, axis=2) == y[None, :], axis=1)
    return {
        "mean": float(np.mean(accs)),
        "std": float(np.std(accs)),
        "worst": float(np.min(accs)),
        "best": float(np.max(accs)),
        "per_corner": [float(a) for a in accs],
    }


def main() -> None:
    ds = load_mnist(28)
    tech = get_pdk("asap7")
    avail = [p for p in ASAP7_CKPTS if Path(p).exists()]
    print(f"Loaded {len(avail)} ASAP7 trunks for Wave 9 Diverse Parallel KCL Sum Ensemble!", flush=True)

    # ===== PHASE 1: FAST TT@27C (10,000 imgs, full 2D wires) — ~5 min! =====
    print("\n================ PHASE 1: FULL 2D-WIRES TT@27C (10,000 TEST IMGS) ================", flush=True)
    pvt_tt = [_make_anchor_pvt(tech, 0.0, 0.0, 27.0, 1.0)]
    models = []
    for idx, p in enumerate(avail):
        t0 = time.perf_counter()
        net, pdk, arch, vdd = load_ckpt(p)
        name = Path(p).stem
        V_tt, e_tt, d_tt, c_tt = eval_trunk_logits(net, ds.x_test, pvt_tt, idx, 10001, pvt_scale=0.0)
        s_tt = score_V(V_tt, ds.y_test)
        print(
            f"  [{idx+1}/{len(avail)}] {name:28s} ({arch:14s}) | TT={s_tt['mean']:.2f}% | "
            f"E={e_tt/1e3:.0f}nJ D={d_tt:.1f}ns Conv={c_tt:.1f}% ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )
        models.append({
            "path": p, "name": name, "arch": arch, "physT": net.n_physical_mosfets,
            "V_tt": V_tt, "e_tt": e_tt, "d_tt": d_tt, "c_tt": c_tt, "s_tt": s_tt,
        })

    by_name = {m["name"]: m for m in models}
    w9 = [m for m in models if m["name"].startswith("w9_")]
    ranked_tt = sorted(models, key=lambda m: m["s_tt"]["mean"], reverse=True)
    print("\n  --- PHASE 1: ASAP7 PARALLEL KCL SUM ENSEMBLES (TT@27C, FULL 2D WIRES) ---", flush=True)
    p1_out = []
    for label, subset in [
        ("W9-2T (k5 + k3 ultra-fast)", [by_name["w9_asap7_k5_s101"], by_name["w9_asap7_k3_s404"]]),
        ("W9-3T (k5 + k3 + k7 multi-scale)", [by_name["w9_asap7_k5_s101"], by_name["w9_asap7_k3_s404"], by_name["w9_asap7_k7_s303"]]),
        ("W9-4T ALL (k5+k3+k7+k5_aff)", w9),
    ] + [(f"ALL-ASAP7 TOP-{k} SUM", ranked_tt[:k]) for k in range(2, len(ranked_tt) + 1)]:
        sc = score_V(sum(m["V_tt"] for m in subset), ds.y_test)
        tot_T = sum(m["physT"] for m in subset)
        tot_E = sum(m["e_tt"] for m in subset) / 1e3
        max_D = max(m["d_tt"] for m in subset)
        print(f"  {label:34s} | TT={sc['mean']:.2f}% | PhysT={tot_T/1e6:.2f}M | E={tot_E:.0f}nJ | D_par={max_D:.1f}ns", flush=True)
        p1_out.append({"label": label, "tt": sc["mean"], "physT": tot_T, "e_nJ": tot_E, "d_par_ns": max_D})

    # ===== PHASE 2: FULL 10-PVT (10k imgs x 10 dies) + 45 FOUNDRY 3-SIGMA CORNERS (1k imgs x 45) =====
    print("\n================ PHASE 2: FULL 10-PVT (10k x 10) + 45 FOUNDRY CORNERS (1k x 45) ================", flush=True)
    pvt_10_all = sample_pvt(np.random.default_rng(99999), n_corners=10, n_devices=1, tech=tech)
    pvt_10 = [
        PVTSample(
            temp_k=pvt_10_all.temp_k[k : k + 1], vdd=pvt_10_all.vdd[k : k + 1], ut=pvt_10_all.ut[k : k + 1],
            dvth_global_n=pvt_10_all.dvth_global_n[k : k + 1], dvth_global_p=pvt_10_all.dvth_global_p[k : k + 1],
            dbeta_global_n=pvt_10_all.dbeta_global_n[k : k + 1], dbeta_global_p=pvt_10_all.dbeta_global_p[k : k + 1],
            z_vth_local=pvt_10_all.z_vth_local[k : k + 1], z_beta_local=pvt_10_all.z_beta_local[k : k + 1],
            rho_wire=pvt_10_all.rho_wire[k : k + 1], cap_wire_mult=pvt_10_all.cap_wire_mult[k : k + 1],
        )
        for k in range(10)
    ]
    c45_names, pvt_45 = build_45_corners(tech)

    for idx, m in enumerate(models):
        t0 = time.perf_counter()
        net, _, _, _ = load_ckpt(m["path"])
        V_10, e_10, d_10, c_10 = eval_trunk_logits(net, ds.x_test, pvt_10, idx, 20002, pvt_scale=1.0)
        V_45, _, _, _ = eval_trunk_logits(net, ds.x_test[:1000], pvt_45, idx, 30003, pvt_scale=1.0)
        s_10 = score_V(V_10, ds.y_test)
        s_45 = score_V(V_45, ds.y_test[:1000])
        wi = int(np.argmin(s_45["per_corner"]))
        m.update({"V_10": V_10, "V_45": V_45, "e_10": e_10, "d_10": d_10, "c_10": c_10, "s_10": s_10, "s_45": s_45})
        print(
            f"  [{idx+1}/{len(models)}] {m['name']:28s} | 10-PVT={s_10['mean']:.2f}%+/-{s_10['std']:.2f}% "
            f"(W={s_10['worst']:.2f}%, B={s_10['best']:.2f}%) | 45C-Worst={s_45['worst']:.2f}% ({c45_names[wi]}) | "
            f"E={e_10/1e3:.0f}nJ D={d_10:.1f}ns Conv={c_10:.1f}% ({time.perf_counter()-t0:.0f}s)",
            flush=True,
        )

    ranked_10 = sorted(models, key=lambda m: m["s_10"]["mean"], reverse=True)
    print("\n  --- PHASE 2: ASAP7 PARALLEL KCL SUM ENSEMBLES (FULL 10-PVT + 45 FOUNDRY CORNERS) ---", flush=True)
    p2_out = []
    for label, subset in [
        ("W9-2T (k5 + k3 ultra-fast)", [by_name["w9_asap7_k5_s101"], by_name["w9_asap7_k3_s404"]]),
        ("W9-3T (k5 + k3 + k7 multi-scale)", [by_name["w9_asap7_k5_s101"], by_name["w9_asap7_k3_s404"], by_name["w9_asap7_k7_s303"]]),
        ("W9-4T ALL (k5+k3+k7+k5_aff)", w9),
    ] + [(f"ALL-ASAP7 TOP-{k} SUM", ranked_10[:k]) for k in range(2, len(ranked_10) + 1)]:
        s_10 = score_V(sum(m["V_10"] for m in subset), ds.y_test)
        s_45 = score_V(sum(m["V_45"] for m in subset), ds.y_test[:1000])
        wi = int(np.argmin(s_45["per_corner"]))
        tot_T = sum(m["physT"] for m in subset)
        tot_E = sum(m["e_10"] for m in subset) / 1e3
        max_D = max(m["d_10"] for m in subset)
        print(
            f"  {label:34s} | 10-PVT={s_10['mean']:.2f}%+/-{s_10['std']:.2f}% (W={s_10['worst']:.2f}%, B={s_10['best']:.2f}%) | "
            f"45C-Worst={s_45['worst']:.2f}% ({c45_names[wi]}) | PhysT={tot_T/1e6:.2f}M | E={tot_E:.0f}nJ | D_par={max_D:.1f}ns",
            flush=True,
        )
        p2_out.append({
            "label": label, "trunks": [m["name"] for m in subset],
            "pvt10_mean": s_10["mean"], "pvt10_std": s_10["std"],
            "pvt10_worst": s_10["worst"], "pvt10_best": s_10["best"],
            "c45_worst": s_45["worst"], "c45_worst_corner": c45_names[wi],
            "physT": tot_T, "e_nJ": tot_E, "d_par_ns": max_D,
        })

    Path("results/wave9_asap7_ensemble.json").write_text(json.dumps({"phase1_tt": p1_out, "phase2_pvt10_c45": p2_out}, indent=2))
    print("\n[SAVED] results/wave9_asap7_ensemble.json", flush=True)


if __name__ == "__main__":
    main()
