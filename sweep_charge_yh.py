#!/usr/bin/env python3
"""Track 5 — Charge-Domain Yield-Hardening (YH) Parameter Sweep & Passive Charge-Summed Ensemble Suite.

Sweeps Charge-Domain-specific yield-hardening knobs at Vdd = 1.35 V using our silicon-calibrated
simulator (r = 0.986 vs post-R+C+Cc Xyce, true measured pfet_01v8 RVT sigma_Vos = 12.3 mV,
exact Vos_sys(vcm), exact L1/L2 C_gnd skew, and 200-die full-10k-MNIST MC = 2,000,000 inferences/config!):
  - QAT comparator Pelgrom noise (`train_vos_mv` = 12.3 .. 32.0 mV, i.e., 1.0x .. 2.6x real silicon)
  - Systematic offset jitter (`train_sys_os_mv` = 6 .. 18 mV)
  - L2 output margin hinge loss (`l2_margin_mv` + `margin_wt`)
  - Gentle L1 deadzone regularizer (`m1_wt`)
  - Architecture scaling (`mlp128` vs `mlp192` vs Track-6 #1 `lc8_k9s4`)
  - Passive charge-summed `2x` & `3x` ensembles (shorted L2 summing rails — zero adder circuits!)
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from tasks.mnist import load_mnist
from train_charge_v2_gpu import V2_SPECS

PY = sys.executable
OUT_DIR = Path("results/charge_domain/yh_sweep")
OUT_DIR.mkdir(parents=True, exist_ok=True)
SUMMARY_PATH = Path("results/charge_domain/yh_sweep_summary.json")

JOBS: list[tuple[str, list[str]]] = [
    # 1. Baseline calibrated to exact measured 12.3 mV silicon Vos (1.0x)
    ("yh0_base_vos12", ["--arch", "mlp128", "--k1", "2", "--k2", "3", "--keep1", "0.07", "--keep2", "0.70",
                        "--train-vos-mv", "12.3", "--train-sys-os-mv", "6.0", "--margin-wt", "0.0", "--seed", "42"]),
    # 2. 1.5x Vos hardening (18.5 mV)
    ("yh1_vos18",      ["--arch", "mlp128", "--k1", "2", "--k2", "3", "--keep1", "0.07", "--keep2", "0.70",
                        "--train-vos-mv", "18.5", "--train-sys-os-mv", "10.0", "--margin-wt", "0.0", "--seed", "42"]),
    # 3. 2.0x Vos hardening (25.0 mV)
    ("yh2_vos25",      ["--arch", "mlp128", "--k1", "2", "--k2", "3", "--keep1", "0.07", "--keep2", "0.70",
                        "--train-vos-mv", "25.0", "--train-sys-os-mv", "15.0", "--margin-wt", "0.0", "--seed", "42"]),
    # 4. 2.6x Vos hardening (32.0 mV)
    ("yh3_vos32",      ["--arch", "mlp128", "--k1", "2", "--k2", "3", "--keep1", "0.07", "--keep2", "0.70",
                        "--train-vos-mv", "32.0", "--train-sys-os-mv", "18.0", "--margin-wt", "0.0", "--seed", "42"]),
    # 5. 1.5x Vos + L2 output margin hinge loss (180 mV, wt=1.0)
    ("yh4_vos18_m180", ["--arch", "mlp128", "--k1", "2", "--k2", "3", "--keep1", "0.07", "--keep2", "0.70",
                        "--train-vos-mv", "18.5", "--train-sys-os-mv", "10.0", "--l2-margin-mv", "180.0", "--margin-wt", "1.0", "--seed", "42"]),
    # 6. 1.5x Vos + strong L2 margin hinge loss (220 mV, wt=3.0)
    ("yh5_vos18_m220", ["--arch", "mlp128", "--k1", "2", "--k2", "3", "--keep1", "0.07", "--keep2", "0.70",
                        "--train-vos-mv", "18.5", "--train-sys-os-mv", "10.0", "--l2-margin-mv", "220.0", "--margin-wt", "3.0", "--seed", "42"]),
    # 7. 1.5x Vos + L2 margin + gentle L1 deadzone regularizer (m1_wt=0.05, 25 mV)
    ("yh6_vos18_m1l1", ["--arch", "mlp128", "--k1", "2", "--k2", "3", "--keep1", "0.07", "--keep2", "0.70",
                        "--train-vos-mv", "18.5", "--train-sys-os-mv", "10.0", "--l2-margin-mv", "180.0", "--margin-wt", "1.0",
                        "--m1-wt", "0.05", "--m1-deadzone-mv", "25.0", "--seed", "42"]),
    # 8. Width scaling: mlp192 under YH
    ("yh7_mlp192_yh",  ["--arch", "mlp192", "--k1", "2", "--k2", "3", "--keep1", "0.06", "--keep2", "0.65",
                        "--train-vos-mv", "18.5", "--train-sys-os-mv", "10.0", "--l2-margin-mv", "180.0", "--margin-wt", "1.0", "--seed", "42"]),
    # 9. Track 6 #1 LC architecture: lc8_k9s4 under YH
    ("yh8_lc8_k9s4",   ["--arch", "lc8_k9s4", "--k1", "2", "--k2", "3", "--keep1", "0.45", "--keep2", "0.60",
                        "--train-vos-mv", "18.5", "--train-sys-os-mv", "10.0", "--l2-margin-mv", "180.0", "--margin-wt", "1.0", "--seed", "42"]),
    # 10 & 11. Diverse seeds of yh4_vos18_m180 for passive charge-summed 2x / 3x ensembles!
    ("yh4_vos18_m180_s101", ["--arch", "mlp128", "--k1", "2", "--k2", "3", "--keep1", "0.07", "--keep2", "0.70",
                             "--train-vos-mv", "18.5", "--train-sys-os-mv", "10.0", "--l2-margin-mv", "180.0", "--margin-wt", "1.0", "--seed", "101"]),
    ("yh4_vos18_m180_s202", ["--arch", "mlp128", "--k1", "2", "--k2", "3", "--keep1", "0.07", "--keep2", "0.70",
                             "--train-vos-mv", "18.5", "--train-sys-os-mv", "10.0", "--l2-margin-mv", "180.0", "--margin-wt", "1.0", "--seed", "202"]),
]


@torch.no_grad()
def eval_passive_charge_ensemble(npz_paths: list[Path], spec: dict, n_dies: int = 200, seed: int = 77777) -> dict:
    """Exact passive capacitive charge-sharing ensemble: shorts L2 o2p_k & o2m_k rails of M sub-chips!"""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = load_mnist(28)
    x_te = torch.tensor(ds.x_test, dtype=torch.float32, device=dev)
    y_te = torch.tensor(ds.y_test, dtype=torch.long, device=dev)

    vdd = spec["vdd_nom"]
    c_u = spec["c_u_ff"]
    c0_f = spec["c0_par_ff"] / c_u
    sig_c = spec["sigma_c_unit"]
    sig_vos = spec["sigma_vos_mv"] * 1e-3 / vdd
    sk1_u = spec["l1_cpar_skew_ff"] / c_u
    sk2_u = spec["l2_cpar_skew_ff"] / c_u
    vos0 = spec["vos_sys0_mv"] * 1e-3 / vdd
    vos_sl = spec["vos_vcm_slope"] * 1e-3

    members = []
    tot_caps = 0
    for p in npz_paths:
        ck = np.load(p, allow_pickle=True)
        W1 = torch.tensor(ck["W1_int"].astype(np.float32), device=dev)
        b1 = torch.tensor(ck["b1_int"].astype(np.float32), device=dev)
        W2 = torch.tensor(ck["W2_int"].astype(np.float32), device=dev)
        b2 = torch.tensor(ck["b2_int"].astype(np.float32), device=dev)
        Wp1, Wm1 = F.relu(W1), F.relu(-W1); bp1, bm1 = F.relu(b1), F.relu(-b1)
        Wp2, Wm2 = F.relu(W2), F.relu(-W2); bp2, bm2 = F.relu(b2), F.relu(-b2)
        n1 = torch.maximum(Wp1.sum(0) + bp1, Wm1.sum(0) + bm1).clamp(min=1.0)
        n2 = torch.maximum(Wp2.sum(0) + bp2, Wm2.sum(0) + bm2).clamp(min=1.0)
        cp1_u = float(ck["c_par1_ff"]) / c_u
        cp2_u = float(ck["c_par2_ff"]) / c_u
        tot_caps += int(np.abs(ck["W1_int"]).sum() + np.abs(ck["b1_int"]).sum() + ck["pad1_p"].sum() + ck["pad1_m"].sum()
                        + np.abs(ck["W2_int"]).sum() + np.abs(ck["b2_int"]).sum() + ck["pad2_p"].sum() + ck["pad2_m"].sum())
        members.append((Wp1, Wm1, bp1, bm1, n1, cp1_u, Wp2, Wm2, bp2, bm2, n2, cp2_u))

    def forward_ens(c_sc: float, v_sc: float, sys_os: float, vos_mult: float, asym_std: float, g: torch.Generator | None):
        num_p = torch.zeros((x_te.shape[0], 10), device=dev)
        num_m = torch.zeros((x_te.shape[0], 10), device=dev)
        den_p = torch.zeros((1, 10), device=dev)
        den_m = torch.zeros((1, 10), device=dev)
        for Wp1, Wm1, bp1, bm1, n1, cp1_u, Wp2, Wm2, bp2, bm2, n2, cp2_u in members:
            h_dim = Wp1.shape[1]
            if g is not None:
                def rc(m): return torch.randn(m.shape, generator=g, device=dev) * sig_c / m.clamp(min=1.0).sqrt()
                Wp1e, Wm1e = Wp1 * (1.0 + rc(Wp1)), Wm1 * (1.0 + rc(Wm1))
                bp1e, bm1e = bp1 * (1.0 + rc(bp1)), bm1 * (1.0 + rc(bm1))
                Wp2e, Wm2e = Wp2 * (1.0 + rc(Wp2)), Wm2 * (1.0 + rc(Wm2))
                bp2e, bm2e = bp2 * (1.0 + rc(bp2)), bm2 * (1.0 + rc(bm2))
                vos1 = torch.randn((1, h_dim), generator=g, device=dev) * (vos_mult * sig_vos / v_sc) + sys_os
                a1 = torch.randn((1, h_dim), generator=g, device=dev) * asym_std
                a2 = torch.randn((1, 10), generator=g, device=dev) * asym_std
            else:
                Wp1e, Wm1e, bp1e, bm1e = Wp1, Wm1, bp1, bm1
                Wp2e, Wm2e, bp2e, bm2e = Wp2, Wm2, bp2, bm2
                vos1 = 0.0; a1 = 0.0; a2 = 0.0
            d1p = n1 * (1.0 + c0_f) + (cp1_u / c_sc) * (1.0 + a1) + 0.5 * (sk1_u / c_sc)
            d1m = n1 * (1.0 + c0_f) + (cp1_u / c_sc) * (1.0 - a1) - 0.5 * (sk1_u / c_sc)
            vhp = (x_te @ Wp1e + bp1e) / d1p
            vhm = (x_te @ Wm1e + bm1e) / d1m
            vcm1 = 0.5 * (vhp + vhm)
            vos_cm = vos0 + vos_sl * (vcm1 - 0.044)
            h1 = ((vhp - vhm) - vos_cm + vos1 > 0.0).float()

            # Passive charge sharing: shorted o2p_k / o2m_k rails sum total charge Q_p, Q_m and total C_p, C_m!
            num_p = num_p + (h1 @ Wp2e + bp2e)
            num_m = num_m + (h1 @ Wm2e + bm2e)
            den_p = den_p + (n2 * (1.0 + c0_f) + (cp2_u / c_sc) * (1.0 + a2) + 0.5 * (sk2_u / c_sc))
            den_m = den_m + (n2 * (1.0 + c0_f) + (cp2_u / c_sc) * (1.0 - a2) - 0.5 * (sk2_u / c_sc))
        return num_p / den_p - num_m / den_m

    dv2_nom = forward_ens(1.0, 1.0, 0.0, 0.0, 0.0, None)
    nom_acc = float((dv2_nom.argmax(1) == y_te).float().mean().item() * 100.0)
    top2 = torch.topk(dv2_nom, 2, dim=1).values
    nom_marg_p50_mv = float(((top2[:, 0] - top2[:, 1]) * vdd * 1e3).median().item())

    g = torch.Generator(device=dev).manual_seed(seed)
    pa, sa = [], []
    for _ in range(n_dies):
        c_sc = float(torch.empty(1, device=dev).uniform_(0.90, 1.10, generator=g).item())
        v_sc = float(torch.empty(1, device=dev).uniform_(0.95, 1.05, generator=g).item())
        sys_os = float(torch.empty(1, device=dev).uniform_(-0.004, 0.004, generator=g).item()) / (vdd * v_sc)
        dv2_p = forward_ens(c_sc, v_sc, sys_os, 1.0, 0.02, g)
        pa.append(float((dv2_p.argmax(1) == y_te).float().mean().item() * 100.0))

        dv2_s = forward_ens(0.90, 0.95, -0.012 / (vdd * 0.95), 1.5, 0.03, g)
        sa.append(float((dv2_s.argmax(1) == y_te).float().mean().item() * 100.0))

    pa, sa = np.array(pa), np.array(sa)
    return {
        "members": [p.stem for p in npz_paths],
        "n_members": len(npz_paths),
        "total_caps": tot_caps,
        "nom_acc": round(nom_acc, 2),
        "nom_marg_p50_mv": round(nom_marg_p50_mv, 1),
        "pvt_mc_mean": round(float(pa.mean()), 2), "pvt_mc_std": round(float(pa.std()), 2),
        "pvt_mc_p05": round(float(np.percentile(pa, 5)), 2), "pvt_mc_min": round(float(pa.min()), 2),
        "pvt_yield_975": round(float(np.mean(pa >= 97.5) * 100.0), 1),
        "pvt_yield_980": round(float(np.mean(pa >= 98.0) * 100.0), 1),
        "stress_mc_mean": round(float(sa.mean()), 2), "stress_mc_std": round(float(sa.std()), 2),
        "stress_mc_p05": round(float(np.percentile(sa, 5)), 2), "stress_mc_min": round(float(sa.min()), 2),
        "stress_yield_975": round(float(np.mean(sa >= 97.5) * 100.0), 1),
        "stress_yield_980": round(float(np.mean(sa >= 98.0) * 100.0), 1),
    }


def main() -> None:
    t_all = time.perf_counter()
    results = []
    for tag, extra in JOBS:
        out_npz = OUT_DIR / f"{tag}.npz"
        out_json = OUT_DIR / f"{tag}.json"
        if out_npz.exists() and out_json.exists():
            print(f"[SKIP] {tag} already completed", flush=True)
            results.append({"tag": tag, **json.loads(out_json.read_text())})
            continue
        print(f"\n================ [{tag}] ================", flush=True)
        cmd = [PY, "-u", "train_charge_v2_gpu.py", "--spec", "sky130_v2_1v35", "--epochs", "60", "--eval-dies", "200", *extra, "--out", str(out_npz)]
        subprocess.run(cmd, check=True)
        results.append({"tag": tag, **json.loads(out_json.read_text())})

    spec = V2_SPECS["sky130_v2_1v35"]
    ensembles = []
    ens_specs = [
        ("ens2_mlp128_yh",      [OUT_DIR / "yh4_vos18_m180.npz", OUT_DIR / "yh4_vos18_m180_s101.npz"]),
        ("ens3_mlp128_yh",      [OUT_DIR / "yh4_vos18_m180.npz", OUT_DIR / "yh4_vos18_m180_s101.npz", OUT_DIR / "yh4_vos18_m180_s202.npz"]),
        ("ens2_mlp128_lc8_yh",  [OUT_DIR / "yh4_vos18_m180.npz", OUT_DIR / "yh8_lc8_k9s4.npz"]),
        ("ens3_diverse_yh",     [OUT_DIR / "yh4_vos18_m180.npz", OUT_DIR / "yh7_mlp192_yh.npz", OUT_DIR / "yh8_lc8_k9s4.npz"]),
    ]
    print("\n================ PASSIVE CHARGE-SUMMED ENSEMBLES (200-DIE 10K-MNIST) ================", flush=True)
    for etag, paths in ens_specs:
        if all(p.exists() for p in paths):
            er = {"tag": etag, **eval_passive_charge_ensemble(paths, spec, n_dies=200)}
            ensembles.append(er)
            print(f"  {etag:20s} | nom={er['nom_acc']:.2f}% (marg={er['nom_marg_p50_mv']:.0f}mV) | "
                  f"pvt={er['pvt_mc_mean']:.2f}% (min={er['pvt_mc_min']:.2f}%, y98={er['pvt_yield_980']:.0f}%) | "
                  f"stress={er['stress_mc_mean']:.2f}% (min={er['stress_mc_min']:.2f}%, y98={er['stress_yield_980']:.0f}%)", flush=True)

    summary = {"elapsed_s": round(time.perf_counter() - t_all, 1), "single_models": results, "ensembles": ensembles}
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2))

    print("\n=== YH SWEEP SUMMARY TABLE (Vdd=1.35V, true 12.3mV Vos + Vos(vcm) + L1/L2 skew, 200 dies x 10k) ===")
    print(f"{'Tag':20s} {'Arch':9s} {'H':>4s} {'Caps':>6s} {'Nom%':>6s} {'Marg':>6s} {'PVT_m':>6s} {'PVT_p05':>7s} {'Y97.5':>6s} {'STR_m':>6s} {'STR_min':>7s}")
    for r in results:
        m = r["metrics_200die_10k"]
        print(f"{r['tag']:20s} {r['arch']:9s} {r['hidden_active']:4d} {r['n_caps_total']:6d} "
              f"{m['nom_acc']:6.2f} {m['nom_marg_p50_mv']:5.0f}m {m['pvt_mc_mean']:6.2f} {m['pvt_mc_p05']:7.2f} "
              f"{m['pvt_yield_975']:5.1f}% {m['stress_mc_mean']:6.2f} {m['stress_mc_min']:7.2f}")
    print(f"\n[SAVED] {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
