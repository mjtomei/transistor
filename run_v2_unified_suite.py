#!/usr/bin/env python3
"""Centralized Paper-4 v2 Unified Training Suite (Folded + Parasitic RC/IR + Low-Vdd + Multi-VT + 2L LC).

Trains the unified clockless v2 hero candidates sequentially on the local GPU
(resumable — skips any tag whose JSON & NPZ already exist) into results/v2_unified/.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

PY = sys.executable
OUT_DIR = Path("results/v2_unified")
OUT_DIR.mkdir(parents=True, exist_ok=True)

JOBS: list[tuple[str, list[str]]] = [
    # 1. SKY130@1.65V Single-VT Folded + Parasitic RC + Differentiable PDN IR-drop (Ultra-Fast / Lowest-EDP)
    (
        "v2_sky130_v165_folded_rcir",
        [
            PY, "-u", "train_bsim_mlp_gpu.py",
            "--tech", "sky130", "--vdd", "1.65",
            "--dims", "784", "64", "10", "--keep", "0.10", "0.70",
            "--layout-style", "folded",
            "--epochs", "50", "--batch-size", "256", "--lr", "0.015",
            "--energy-weight", "0.05", "--delay-weight", "0.05", "--ir-weight", "0.10",
            "--affine-aug", "--test-corners", "20", "--seed", "42",
            "--out-dir", str(OUT_DIR), "--out-tag", "v2_sky130_v165_folded_rcir",
        ],
    ),
    # 2. SKY130@1.25V Single-VT Low-Vdd + Folded + Parasitic RC + IR-drop (Ultra-Low-Energy 130nm)
    (
        "v2_sky130_v125_folded_rcir",
        [
            PY, "-u", "train_bsim_mlp_gpu.py",
            "--tech", "sky130", "--vdd", "1.25",
            "--dims", "784", "64", "10", "--keep", "0.10", "0.70",
            "--l-syn-n", "0.28", "--l-syn-p", "0.35",
            "--layout-style", "folded",
            "--epochs", "55", "--batch-size", "256", "--lr", "0.015",
            "--energy-weight", "0.06", "--delay-weight", "0.05", "--ir-weight", "0.10",
            "--affine-aug", "--test-corners", "20", "--seed", "42",
            "--out-dir", str(OUT_DIR), "--out-tag", "v2_sky130_v125_folded_rcir",
        ],
    ),
    # 3. SKY130@1.65V Full-Stack Multi-VT + Folded + Parasitic RC
    (
        "v2_sky130_v165_folded_rc_mvt",
        [
            PY, "-u", "train_bsim_mlp_gpu.py",
            "--tech", "sky130", "--vdd", "1.65",
            "--dims", "784", "64", "10", "--keep", "0.10", "0.70",
            "--layout-style", "folded",
            "--vt-mode", "neuron_np", "--inv-vt", "lvt:rvt",
            "--epochs", "50", "--batch-size", "256", "--lr", "0.015",
            "--energy-weight", "0.05", "--delay-weight", "0.05",
            "--affine-aug", "--test-corners", "20", "--seed", "42",
            "--out-dir", str(OUT_DIR), "--out-tag", "v2_sky130_v165_folded_rc_mvt",
        ],
    ),
    # 4. SKY130@1.25V Full-Stack Low-Vdd + Multi-VT + Folded + Parasitic RC
    (
        "v2_sky130_v125_folded_rc_mvt",
        [
            PY, "-u", "train_bsim_mlp_gpu.py",
            "--tech", "sky130", "--vdd", "1.25",
            "--dims", "784", "64", "10", "--keep", "0.10", "0.70",
            "--layout-style", "folded",
            "--vt-mode", "neuron_np", "--inv-vt", "lvt:rvt",
            "--epochs", "55", "--batch-size", "256", "--lr", "0.015",
            "--energy-weight", "0.06", "--delay-weight", "0.05",
            "--affine-aug", "--test-corners", "20", "--seed", "42",
            "--out-dir", str(OUT_DIR), "--out-tag", "v2_sky130_v125_folded_rc_mvt",
        ],
    ),
    # 5. ASAP7@0.70V Full-Stack 4-VT + Parasitic RC (Ultra-Fast 7nm)
    (
        "v2_asap7_v070_rc_mvt",
        [
            PY, "-u", "train_bsim_mlp_gpu.py",
            "--tech", "asap7", "--vdd", "0.70",
            "--dims", "784", "64", "10", "--keep", "0.12", "0.70",
            "--vt-mode", "neuron_np", "--inv-vt", "slvt",
            "--epochs", "50", "--batch-size", "256", "--lr", "0.015",
            "--energy-weight", "0.05", "--delay-weight", "0.05",
            "--affine-aug", "--test-corners", "20", "--seed", "42",
            "--out-dir", str(OUT_DIR), "--out-tag", "v2_asap7_v070_rc_mvt",
        ],
    ),
    # 6. ASAP7@0.55V Full-Stack Low-Vdd + 4-VT + Parasitic RC (Sub-5 pJ 7nm!)
    (
        "v2_asap7_v055_rc_mvt",
        [
            PY, "-u", "train_bsim_mlp_gpu.py",
            "--tech", "asap7", "--vdd", "0.55",
            "--dims", "784", "64", "10", "--keep", "0.12", "0.70",
            "--vt-mode", "neuron_np", "--inv-vt", "slvt",
            "--epochs", "55", "--batch-size", "256", "--lr", "0.015",
            "--energy-weight", "0.06", "--delay-weight", "0.05",
            "--affine-aug", "--test-corners", "20", "--seed", "42",
            "--out-dir", str(OUT_DIR), "--out-tag", "v2_asap7_v055_rc_mvt",
        ],
    ),
    # 7. SKY130@1.35V 2-Layer Locally-Connected lc8_k7s3 (Low-Vdd High-Accuracy >98% MC!)
    (
        "v2_sky130_v135_lc8_k7s3",
        [
            PY, "-u", "train_bsim_conv_gpu.py",
            "--tech", "sky130", "--vdd", "1.35",
            "--arch", "lc8_k7s3", "--keep", "0.23", "0.65", "--w-max-mult", "24",
            "--epochs", "60", "--batch-size", "256", "--lr", "0.015",
            "--energy-weight", "0.04", "--delay-weight", "0.03",
            "--affine-aug", "--test-corners", "20", "--seed", "42",
            "--out-dir", str(OUT_DIR), "--out-tag", "v2_sky130_v135_lc8_k7s3",
        ],
    ),
    # 8. ASAP7@0.55V 2-Layer Locally-Connected lc8_k7s3 (Low-Vdd High-Accuracy 7nm!)
    (
        "v2_asap7_v055_lc8_k7s3",
        [
            PY, "-u", "train_bsim_conv_gpu.py",
            "--tech", "asap7", "--vdd", "0.55",
            "--arch", "lc8_k7s3", "--keep", "0.23", "0.65", "--w-max-mult", "24",
            "--epochs", "60", "--batch-size", "256", "--lr", "0.015",
            "--energy-weight", "0.04", "--delay-weight", "0.03",
            "--affine-aug", "--test-corners", "20", "--seed", "42",
            "--out-dir", str(OUT_DIR), "--out-tag", "v2_asap7_v055_lc8_k7s3",
        ],
    ),
]


def main() -> None:
    t_all = time.perf_counter()
    print(f"=== PAPER-4 V2 UNIFIED TRAINING SUITE ({len(JOBS)} hero models) ===", flush=True)
    for idx, (tag, cmd) in enumerate(JOBS, 1):
        jpath = OUT_DIR / f"{tag}.json"
        npath = OUT_DIR / f"{tag}.npz"
        if jpath.exists() and npath.exists():
            print(f"\n[{idx}/{len(JOBS)}] SKIP {tag} (already exists)", flush=True)
            continue
        print(f"\n[{idx}/{len(JOBS)}] START {tag}", flush=True)
        t0 = time.perf_counter()
        rc = subprocess.run(cmd, check=False).returncode
        dt = time.perf_counter() - t0
        if rc != 0:
            print(f"[{idx}/{len(JOBS)}] FAILED {tag} (rc={rc}) after {dt:.1f}s", flush=True)
        else:
            print(f"[{idx}/{len(JOBS)}] DONE {tag} in {dt:.1f}s", flush=True)

    # Print compact summary table
    print("\n=== V2 UNIFIED SUITE SUMMARY ===", flush=True)
    for tag, _ in JOBS:
        jpath = OUT_DIR / f"{tag}.json"
        if not jpath.exists():
            print(f"  {tag:32s} | MISSING")
            continue
        d = json.loads(jpath.read_text())
        mc = d.get("mc_10k_pvt", {})
        tt = d.get("tt_27C", {})
        ext = d.get("extreme_corners_10k", {})
        ss = ext.get("ss_125C_09v", {})
        nf = d.get("n_physical_mosfets", d.get("n_fets", 0))
        acc_mc = mc.get("mean_acc", mc.get("acc_mean", 0.0))
        acc_tt = tt.get("acc", 0.0)
        acc_ss = ss.get("acc", 0.0)
        e_pj = mc.get("energy_pJ", tt.get("energy_pJ", mc.get("energy_nJ", 0.0) * 1e3))
        d_ns = mc.get("delay_ns", tt.get("delay_ns", 0.0))
        print(
            f"  {tag:32s} | FETs={nf:6,d} | TT={acc_tt:5.2f}% MC={acc_mc:5.2f}% SS125={acc_ss:5.2f}% | "
            f"E={e_pj:6.1f}pJ D={d_ns:5.2f}ns",
            flush=True,
        )
    print(f"\nTotal suite wall time: {(time.perf_counter()-t_all)/60.0:.1f} min", flush=True)


if __name__ == "__main__":
    main()
