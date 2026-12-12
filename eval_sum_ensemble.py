#!/usr/bin/env python3
"""Fast Cached Pure-Analog Parallel Sum Ensemble Benchmark (KCL Voltage/Current Summation).

Evaluates each unique checkpoint ONCE and computes all per-PDK + cross-PDK cumulative sum ensembles
(argmax(sum_m V_out^(m) / Vdd_m), parallel latency = max_m D_m) under:
  1. NO_WIRES_UPPER_BOUND (10,000 test imgs, use_wires=False, K=1 TT@27C + K=3 PVT)
  2. FULL_2D_WIRES_5PVT   (10,000 test imgs x 5 unseen full-PVT dies, use_wires=True, shared die PVT + independent Pelgrom)
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from run_sota_mnist import ARCH_ZOO
from sim.cuda_conv_sim import CudaConvNet, CudaConvRunner
from sim.ekv import PVTSample, get_pdk, sample_pvt
from tasks.mnist import load_mnist


CKPTS = [
    # FreePDK45 (45nm)
    "results/runpod_wave7/w8_freepdk45_lenet32_224_trunk.npz",
    "results/runpod_wave7/w7_freepdk45_lenet24_160_trunk.npz",
    "results/runpod/rp_freepdk45_lenet16_96_trunk.npz",
    "results/freepdk45_lenet16_64_trunk.npz",
    # ASAP7 (7nm FinFET)
    "results/runpod_wave7/w8_asap7_lenet32_224_trunk.npz",
    "results/runpod_wave7/w7_asap7_lenet32_224_v3_trunk.npz",
    "results/runpod_wave7/w7_asap7_lenet24_160_trunk.npz",
    "results/runpod/rp_asap7_lenet24_128_trunk.npz",
    "results/runpod/rp_asap7_lenet16_96_trunk.npz",
    # SKY130 (130nm)
    "results/runpod_wave7/w7_sky130_lenet24_160_trunk.npz",
    "results/runpod_wave7/w8_sky130_lenet32_224_trunk.npz",
    "results/runpod/rp_sky130_lenet24_128_trunk.npz",
    "results/runpod/rp_sky130_lenet16_96_trunk.npz",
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


def make_nominal_pvt(tech) -> PVTSample:
    vdd = float(tech.vdd_nom)
    ut = 1.380649e-23 * 300.15 / 1.602176634e-19
    z1 = np.zeros(1, dtype=np.float32)
    o1 = np.ones(1, dtype=np.float32)
    return PVTSample(
        temp_k=np.array([300.15], dtype=np.float32),
        vdd=np.array([vdd], dtype=np.float32),
        ut=np.array([ut], dtype=np.float32),
        dvth_global_n=z1, dvth_global_p=z1, dbeta_global_n=z1, dbeta_global_p=z1,
        z_vth_local=np.zeros((1, 1), dtype=np.float32),
        z_beta_local=np.zeros((1, 1), dtype=np.float32),
        rho_wire=o1, cap_wire_mult=o1,
    )


def eval_model_logits(
    net: CudaConvNet,
    x_test: np.ndarray,
    n_corners: int,
    use_wires: bool,
    use_pvt: bool,
    die_seed: int,
    trunk_idx: int,
    chunk: int = 1000,
) -> tuple[np.ndarray, float, float]:
    runner = CudaConvRunner(net)
    N = len(x_test)
    n_layers = len(net.descs)
    K = n_corners if use_pvt else 1
    pvt_all = sample_pvt(np.random.default_rng(die_seed), n_corners=K, n_devices=1, tech=net.tech) if use_pvt else make_nominal_pvt(net.tech)
    V_out = np.empty((K, N, 10), dtype=np.float32)
    e_sum = d_sum = 0.0
    for k in range(K):
        pvt_1 = PVTSample(
            temp_k=pvt_all.temp_k[k : k + 1],
            vdd=pvt_all.vdd[k : k + 1],
            ut=pvt_all.ut[k : k + 1],
            dvth_global_n=pvt_all.dvth_global_n[k : k + 1],
            dvth_global_p=pvt_all.dvth_global_p[k : k + 1],
            dbeta_global_n=pvt_all.dbeta_global_n[k : k + 1],
            dbeta_global_p=pvt_all.dbeta_global_p[k : k + 1],
            z_vth_local=pvt_all.z_vth_local[k : k + 1],
            z_beta_local=pvt_all.z_beta_local[k : k + 1],
            rho_wire=pvt_all.rho_wire[k : k + 1] if pvt_all.rho_wire is not None else None,
            cap_wire_mult=pvt_all.cap_wire_mult[k : k + 1] if pvt_all.cap_wire_mult is not None else None,
        )
        p_seed = 555555 + trunk_idx * 100003 + k * 7919 + die_seed
        ps = 1.0 if use_pvt else 0.0
        for s0 in range(0, N, chunk):
            s1 = min(N, s0 + chunk)
            V_out[k, s0:s1] = runner.extract_layer_features(
                n_layers, x_test[s0:s1], pvt_1,
                pvt_seed=p_seed, pvt_scale=ps, use_wires=use_wires,
            )[0]
        o = runner.eval_batch(
            x_test[:500], np.zeros(500, dtype=np.int64), pvt_1,
            pvt_seed=p_seed, pvt_scale=ps, use_wires=use_wires, logit_scale=11.0,
        )
        e_sum += float(o["energy_fJ"][0]) / 1e3
        d_sum += float(o["delay_ns"][0])
    runner.close()
    return V_out, e_sum / K, d_sum / K


def score_logits(V: np.ndarray, y_test: np.ndarray) -> dict[str, float]:
    preds = np.argmax(V, axis=2)
    accs = 100.0 * np.mean(preds == y_test[None, :], axis=1)
    return {
        "mean": float(np.mean(accs)),
        "std": float(np.std(accs)),
        "worst": float(np.min(accs)),
        "best": float(np.max(accs)),
    }


def report_group(group_name: str, items: list[dict], y_test: np.ndarray) -> dict:
    items_s = sorted(items, key=lambda m: m["score"]["mean"], reverse=True)
    print(f"\n  --- {group_name} ({len(items_s)} trunks, Latency = max D_m) ---", flush=True)
    best1 = items_s[0]
    print(
        f"  SINGLE #1  ({best1['name']:30s}) | Mean={best1['score']['mean']:.2f}% +/- {best1['score']['std']:.2f}% | "
        f"Worst={best1['score']['worst']:.2f}% | Best={best1['score']['best']:.2f}% | D={best1['d_ns']:.1f}ns",
        flush=True,
    )
    V_acc = np.zeros_like(items_s[0]["V_norm"])
    tot_T = 0
    tot_E = 0.0
    max_D = 0.0
    ens = []
    for k_m, m in enumerate(items_s, 1):
        V_acc = V_acc + m["V_norm"]
        tot_T += m["physT"]
        tot_E += m["e_pJ"]
        max_D = max(max_D, m["d_ns"])
        if k_m >= 2:
            sc = score_logits(V_acc, y_test)
            print(
                f"  TOP-{k_m:2d} SUM (+{m['name']:29s}) | Mean={sc['mean']:.2f}% +/- {sc['std']:.2f}% | "
                f"Worst={sc['worst']:.2f}% | Best={sc['best']:.2f}% | PhysT={tot_T:,} | E={tot_E/1e3:.1f}nJ | D_par={max_D:.1f}ns",
                flush=True,
            )
            ens.append({"k": k_m, "added": m["name"], "score": sc, "physT": tot_T, "e_pJ": tot_E, "d_par_ns": max_D})
    return {"best_single": best1["score"], "ensembles": ens}


def main() -> None:
    ds = load_mnist(28)
    y_test = ds.y_test
    avail = [p for p in CKPTS if Path(p).exists()]
    print(f"Loaded {len(avail)} unique archived checkpoints.", flush=True)

    all_out: dict = {}
    modes = [
        ("NO_WIRES_TT27C_UPPER_BOUND", False, False, 1),
        ("FULL_2D_WIRES_TT27C", True, False, 1),
        ("FULL_2D_WIRES_5PVT", True, True, 5),
    ]
    for m_name, use_wires, use_pvt, K in modes:
        print(f"\n================================================================================", flush=True)
        print(f"  MODE: {m_name} (use_wires={use_wires}, use_pvt={use_pvt}, K={K}, 10,000 test imgs)", flush=True)
        print(f"================================================================================", flush=True)
        models = []
        for idx, p in enumerate(avail):
            t0 = time.perf_counter()
            net, pdk, arch, vdd = load_ckpt(p)
            V, e_pJ, d_ns = eval_model_logits(net, ds.x_test, K, use_wires, use_pvt, 99999, idx)
            sc = score_logits(V, y_test)
            name = Path(p).stem
            print(
                f"  [{idx+1:2d}/{len(avail)}] {name:34s} ({pdk:9s}/{arch:11s}) | "
                f"Mean={sc['mean']:.2f}% +/- {sc['std']:.2f}% | Worst={sc['worst']:.2f}% | "
                f"E={e_pJ/1e3:.1f}nJ D={d_ns:.1f}ns ({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )
            models.append({
                "name": name, "pdk": pdk, "arch": arch, "vdd": vdd,
                "physT": net.n_physical_mosfets, "V_norm": V / float(vdd),
                "e_pJ": e_pJ, "d_ns": d_ns, "score": sc,
            })

        mode_res = {}
        for pdk in ("freepdk45", "asap7", "sky130"):
            sub = [m for m in models if m["pdk"] == pdk]
            if len(sub) >= 2:
                mode_res[pdk] = report_group(pdk.upper(), sub, y_test)
        mode_res["ALL_MODELS_COMBINED"] = report_group("ALL_MODELS_COMBINED", models, y_test)
        all_out[m_name] = mode_res

    Path("results/sum_ensemble_upper_bounds.json").write_text(json.dumps(all_out, indent=2))
    print("\n[SAVED] results/sum_ensemble_upper_bounds.json", flush=True)


if __name__ == "__main__":
    main()
