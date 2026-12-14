#!/usr/bin/env python3
"""Full-Space Yield-Hardening Hyperparameter Sensitivity Study on `lc6_k5s4` (~5k-6k FETs).

Sweeps:
  1. --train-noise-mv (0% -> ~20% of Vdd, past the accuracy knee)
  2. --train-pelgrom-scale (0 -> 0.75 -> 1.25 -> 2.00 -> 3.00 -> 4.00)
  3. --corner-skew-boost (1x -> 2x -> 3x -> 4x)
  4. Combined Pareto points trading energy/mean for maximum tail yield & 3-sigma corner floor.

Every single point is evaluated under an IDENTICAL 200-die x 10,000-image foundry mismatch & PVT
audit + deterministic 3-sigma extreme corners (SS125, FFm40, FSm40, SF125) via `eval_kcl_ensemble.py`!
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent
PY = sys.executable


def build_configs(tech: str, vdd: float) -> list[tuple[str, float, float, int, float, float]]:
    if tech == "asap7":
        # Vdd = 0.55V (legacy default noise = 11.8 mV)
        n_vals = [0.0, 15.0, 30.0, 50.0, 80.0, 120.0]
        c_n = (25.0, 45.0, 65.0)
    else:
        # SKY130 Vdd = 1.35V (legacy default noise = 28.9 mV)
        n_vals = [0.0, 25.0, 50.0, 90.0, 150.0, 220.0]
        c_n = (50.0, 90.0, 130.0)

    cfgs: list[tuple[str, float, float, int, float, float]] = [
        ("base_default", -1.0, 0.00, 1, 0.030, 0.030),
    ]
    for nv in n_vals:
        cfgs.append((f"noise_{int(nv)}mV", nv, 0.00, 1, 0.030, 0.030))
    for ps in (0.75, 1.25, 2.00, 3.00, 4.00):
        cfgs.append((f"pelg_{ps:.2f}".replace(".", "p"), -1.0, ps, 1, 0.030, 0.030))
    for sk in (2, 3, 4):
        cfgs.append((f"skew_x{sk}", -1.0, 0.00, sk, 0.030, 0.030))
    cfgs.extend([
        ("combo_mild",     c_n[0], 1.25, 2, 0.030, 0.030),
        ("combo_strong",   c_n[1], 2.00, 2, 0.015, 0.020),
        ("combo_maxyield", c_n[2], 2.50, 3, 0.005, 0.015),
    ])
    return cfgs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tech", choices=["sky130", "asap7"], required=True)
    ap.add_argument("--vdd", type=float, required=True)
    ap.add_argument("--vt", type=str, default=None)
    ap.add_argument("--arch", type=str, default="lc6_k5s4")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--out-dir", type=str, default="results")
    ap.add_argument("--tag-pfx", type=str, required=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ssim = 4.0 if args.tech == "sky130" else 3.0
    vt_args = ["--vt", args.vt] if args.vt else []

    configs = build_configs(args.tech, args.vdd)
    t_all = time.perf_counter()
    rows = []

    for idx, (tag, n_mv, pelg, skew, ew, dw) in enumerate(configs, 1):
        full_tag = f"{args.tag_pfx}_{tag}"
        ckpt = out_dir / f"{full_tag}.npz"
        yj = out_dir / f"{full_tag}_yield200.json"
        t0 = time.perf_counter()
        cmd = [
            PY, "-u", "train_bsim_conv_gpu.py",
            "--tech", args.tech, "--vdd", f"{args.vdd:.2f}", *vt_args,
            "--arch", args.arch, "--keep", "0.25", "0.65", "--w-max-mult", "24.0",
            "--sigma-sim-mv", f"{ssim:.1f}",
            "--train-noise-mv", f"{n_mv:.1f}",
            "--train-pelgrom-scale", f"{pelg:.2f}",
            "--corner-skew-boost", str(skew),
            "--epochs", str(args.epochs), "--batch-size", "256", "--lr", "0.015",
            "--energy-weight", f"{ew:.3f}", "--delay-weight", f"{dw:.3f}",
            "--affine-aug", "--test-corners", "10", "--seed", "4242",
            "--out-dir", str(out_dir), "--out-tag", full_tag,
        ]
        print(f"\n>>> [{idx:2d}/{len(configs)}] {full_tag} | noise={n_mv}mV pelg={pelg} skew={skew} ew={ew}", flush=True)
        r = subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True)
        if r.returncode != 0:
            print(f"FAIL {full_tag}:\n{r.stdout[-500:]}\n{r.stderr[-500:]}", flush=True)
            continue

        r2 = subprocess.run(
            [
                PY, "-u", "eval_kcl_ensemble.py",
                "--tech", args.tech, "--vdd", f"{args.vdd:.2f}", *vt_args,
                "--ckpts", str(ckpt),
                "--n-dies", "200", "--seed", "9999",
                "--out-json", str(yj),
            ],
            cwd=str(REPO), capture_output=True, text=True,
        )
        dt = time.perf_counter() - t0
        if r2.returncode != 0 or not yj.exists():
            print(f"EVAL FAIL {full_tag}:\n{r2.stdout[-400:]}\n{r2.stderr[-400:]}", flush=True)
            continue

        d = json.loads(yj.read_text())
        ext = d.get("extreme_3sig_corners", {})
        row = {
            "tag": tag,
            "train_noise_mv": n_mv,
            "train_pelgrom_scale": pelg,
            "corner_skew_boost": skew,
            "ew": ew,
            "dw": dw,
            "fets": d["total_fets_raw"],
            "tt_acc": ext.get("tt_27", 0.0),
            "ss125_acc": ext.get("ss_125", 0.0),
            "ffm40_acc": ext.get("ff_m40", 0.0),
            "fsm40_acc": ext.get("fs_m40", 0.0),
            "sf125_acc": ext.get("sf_125", 0.0),
            "worst_3sig_corner": min(ext.get("ss_125", 0.0), ext.get("ff_m40", 0.0), ext.get("fs_m40", 0.0), ext.get("sf_125", 0.0)),
            "mean_200": d["ensemble_acc_mean"],
            "std_200": d.get("ensemble_acc_std", 0.0),
            "p05_200": d["ensemble_acc_p05"],
            "min_200": d["ensemble_acc_min"],
            "spread_200": round(float(d["ensemble_acc_max"] - d["ensemble_acc_min"]), 3),
            "e_pJ": d["ensemble_energy_pJ_mean"],
            "d_ns": d["ensemble_delay_ns_mean"],
            "y_ge960": d["parametric_yield"][">=96.0%"]["yield_pct"],
            "y_ge965": d["parametric_yield"][">=96.5%"]["yield_pct"],
            "y_ge970": d["parametric_yield"][">=97.0%"]["yield_pct"],
            "wall_s": round(dt, 1),
        }
        rows.append(row)
        # Drop large .npz weights after eval to keep tar tiny (summary JSONs preserved!)
        ckpt.unlink(missing_ok=True)
        print(
            f"  DONE {tag:15s} ({dt:4.1f}s) | FETs={row['fets']:5d} | "
            f"Mean={row['mean_200']:6.2f}% (std={row['std_200']:.3f}%) P05={row['p05_200']:5.2f}% Min={row['min_200']:5.2f}% | "
            f"3sig[FS={row['fsm40_acc']:5.2f}% SF={row['sf125_acc']:5.2f}%] | E={row['e_pJ']:6.1f}pJ D={row['d_ns']:5.2f}ns",
            flush=True,
        )

    out_sum = out_dir / f"{args.tag_pfx}_summary.json"
    out_sum.write_text(json.dumps(rows, indent=2))
    print(f"\n=== ALL {len(rows)}/{len(configs)} DONE in {time.perf_counter()-t_all:.1f}s -> {out_sum} ===", flush=True)


if __name__ == "__main__":
    main()
