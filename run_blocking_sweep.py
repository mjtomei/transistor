#!/usr/bin/env python3
"""Blocking-size sweep & Energy-Performance Pareto experiment with physical wires (C+OpenMP)."""

from __future__ import annotations

import argparse
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from evo.pareto import (
    ParetoConfig,
    compute_hypervolume_2d,
    fast_nondominated_sort,
    run_pareto_evolution,
)
from sim.ekv import ProcessTech, sample_pvt
from sim.fabric import make_blocking_layout
from sim.fast_sim import eval_population_fast
from tasks.benchmarks import get_task


def main() -> None:
    p = argparse.ArgumentParser(description="Blocking-size sweep with NSGA-II Energy-Performance Pareto")
    p.add_argument("--task", choices=["xor", "xor_analog", "circle"], default="circle")
    p.add_argument("--total-devices", type=int, default=24)
    p.add_argument(
        "--block-sizes",
        type=str,
        default="none,12,8,6,4",
        help="Comma-separated block sizes ('none' = no blocking / flat)",
    )
    p.add_argument("--pop", type=int, default=128)
    p.add_argument("--gens", type=int, default=150)
    p.add_argument("--k-screen", type=int, default=2)
    p.add_argument("--k-eval", type=int, default=8)
    p.add_argument("--test-corners", type=int, default=200)
    p.add_argument("--no-wires", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log-every", type=int, default=50)
    args = p.parse_args()

    task = get_task(args.task, seed=args.seed)
    tech = ProcessTech()
    use_wires = not args.no_wires

    raw_sizes = [s.strip().lower() for s in args.block_sizes.split(",") if s.strip()]
    block_sizes: list[int | None] = [None if s in ("none", "flat", "0") else int(s) for s in raw_sizes]

    summary_rows = []

    for bs in block_sizes:
        lay = make_blocking_layout(
            chip_n_in=task.n_in,
            chip_n_out=task.n_out,
            total_devices=args.total_devices,
            block_size=bs,
        )
        label = "flat(no-blk)" if bs is None else f"block={bs}"
        print(
            f"\n======================================================================\n"
            f"Layout: {label} ({lay.name}) | blocks={lay.n_blocks}, layers={lay.n_layers}, "
            f"total_devs={lay.total_devs}, wires={'ON' if use_wires else 'OFF'}\n"
            f"======================================================================",
            flush=True,
        )

        cfg = ParetoConfig(
            pop_size=args.pop,
            n_generations=args.gens,
            k_screen=args.k_screen,
            k_eval=args.k_eval,
            use_wires=use_wires,
            seed=args.seed,
            log_every=args.log_every,
        )
        res = run_pareto_evolution(task, lay, cfg, tech=tech, verbose=True)

        # Held-out full-PVT evaluation of the ENTIRE evolved Pareto front (200 unseen dies/temps)
        f0_genomes = [res.population[i] for i in res.pareto_indices]
        test_rng = np.random.default_rng(99999 + args.seed)
        pvt_test = sample_pvt(test_rng, n_corners=args.test_corners, n_devices=lay.total_devs, tech=tech)
        t_res = eval_population_fast(
            f0_genomes,
            task.x_test,
            task.y_test,
            pvt_test,
            tech=tech,
            use_wires=use_wires,
            ratiometric_inputs=task.ratiometric_inputs,
            logit_scale=cfg.logit_scale,
        )

        t_err = (
            t_res.mean_bce
            + cfg.tail_risk_beta * t_res.std_bce
            + cfg.nonconv_weight * (1.0 - t_res.conv_rate)
        )
        t_loge = np.log10(np.maximum(t_res.energy_fJ, 0.1))
        # Evaluate held-out HV strictly over working circuits (err < 0.65) so dead circuits don't inflate HV
        test_hv = compute_hypervolume_2d(t_err, t_loge, ref_err=0.65, ref_log_e=6.0)
        work_mask = t_err < 0.65
        if np.any(work_mask):
            w_idx = np.flatnonzero(work_mask)
            t_fronts, _ = fast_nondominated_sort(t_err[w_idx], t_loge[w_idx])
            tf0 = [int(w_idx[i]) for i in t_fronts[0]]
        else:
            t_fronts, _ = fast_nondominated_sort(t_err, t_loge)
            tf0 = t_fronts[0]

        best_acc_i = int(np.argmax(t_res.acc))
        best_err_i = int(np.argmin(t_err))
        # Lowest-energy held-out circuit reaching >= 85% and >= 90% mean PVT test acc
        idx85 = np.flatnonzero(t_res.acc >= 0.85)
        min_e85 = float(np.min(t_res.energy_fJ[idx85])) if len(idx85) > 0 else float("nan")
        idx90 = np.flatnonzero(t_res.acc >= 0.90)
        min_e90 = float(np.min(t_res.energy_fJ[idx90])) if len(idx90) > 0 else float("nan")

        print(f"\n--- Held-out Full-PVT Pareto Front ({args.test_corners} unseen dies/temps, |F0|={len(tf0)}) ---")
        print("   #   Acc(%)  Worst(%)  BCE      Energy(fJ)  Power(uW)  Delay(ns)  Wire(um)  Area(um2)  Act")
        # Print up to 8 evenly spaced points along the held-out Pareto front
        show_pos = (
            np.linspace(0, len(tf0) - 1, min(8, len(tf0)), dtype=int)
            if len(tf0) > 0
            else []
        )
        for rank_k, fi in enumerate([tf0[p_i] for p_i in show_pos]):
            print(
                f"  {rank_k+1:2d}   {100*t_res.acc[fi]:6.2f}   {100*t_res.worst_acc[fi]:6.2f}  "
                f"{t_res.mean_bce[fi]:6.4f}  {t_res.energy_fJ[fi]:10.1f}  "
                f"{t_res.power_uW[fi]:9.2f}  {t_res.delay_ns[fi]:9.1f}  "
                f"{t_res.wire_um[fi]:8.1f}  {t_res.area_um2[fi]:9.2f}  {t_res.n_active[fi]:3d}"
            )

        summary_rows.append(
            {
                "label": label,
                "blocks": lay.n_blocks,
                "wall_s": res.wall_time_s,
                "solves_s": res.total_dc_solves / max(res.wall_time_s, 1e-6),
                "best_acc": 100.0 * float(t_res.acc[best_acc_i]),
                "best_worst": 100.0 * float(t_res.worst_acc[best_acc_i]),
                "best_err_e_fJ": float(t_res.energy_fJ[best_err_i]),
                "min_e85_fJ": min_e85,
                "min_e90_fJ": min_e90,
                "test_hv": test_hv,
                "avg_wire_um": float(np.mean(t_res.wire_um[tf0])) if len(tf0) else 0.0,
            }
        )

    print("\n================ BLOCKING-SIZE TRADEOFF SUMMARY (HELD-OUT 200 PVT CORNERS) ================")
    print(
        f"{'Layout':<13s} {'Blks':>4s} {'Wall(s)':>7s} {'Solves/s':>10s} "
        f"{'BestAcc':>8s} {'Worst%':>7s} {'MinE@85%':>10s} {'MinE@90%':>10s} "
        f"{'TestHV':>7s} {'Wire(um)':>9s}"
    )
    for r in summary_rows:
        e85 = f"{r['min_e85_fJ']:8.1f}fJ" if np.isfinite(r["min_e85_fJ"]) else "       n/a"
        e90 = f"{r['min_e90_fJ']:8.1f}fJ" if np.isfinite(r["min_e90_fJ"]) else "       n/a"
        print(
            f"{r['label']:<13s} {r['blocks']:4d} {r['wall_s']:7.1f} {r['solves_s']:10,.0f} "
            f"{r['best_acc']:7.2f}% {r['best_worst']:6.2f}% {e85:>10s} {e90:>10s} "
            f"{r['test_hv']:7.3f} {r['avg_wire_um']:9.1f}"
        )


if __name__ == "__main__":
    main()
