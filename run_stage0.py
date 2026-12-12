#!/usr/bin/env python3
"""Stage 0 runner: evolve mask-level CMOS transistor arrays under random PVT variation."""

from __future__ import annotations

import os
import sys

# Avoid OpenBLAS/OMP thread oversubscription across ProcessPoolExecutor workers
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from evo.engine import EvoConfig, run_evolution
from sim.ekv import ProcessTech
from sim.inspect import describe_circuit, evaluate_pvt_robustness, export_spice
from tasks.benchmarks import get_task


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 0 CMOS mask-level evolutionary experiments")
    p.add_argument("--task", choices=["xor", "xor_analog", "circle"], default="xor")
    p.add_argument("--devices", type=int, default=16)
    p.add_argument("--internal", type=int, default=5)
    p.add_argument("--pop", type=int, default=128)
    p.add_argument("--elites", type=int, default=12)
    p.add_argument("--gens", type=int, default=250)
    p.add_argument("--k-screen", type=int, default=2)
    p.add_argument("--k-eval", type=int, default=8)
    p.add_argument("--pvt-scale", type=float, default=1.0, help="1.0=full PVT, 0.0=nominal ablation")
    p.add_argument("--power-weight", type=float, default=0.05)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--test-corners", type=int, default=200)
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--spice-out", type=str, default="")
    args = p.parse_args()

    task = get_task(args.task, seed=args.seed)
    tech = ProcessTech()
    cfg = EvoConfig(
        n_devices=args.devices,
        n_int=args.internal,
        pop_size=args.pop,
        n_elites=args.elites,
        n_generations=args.gens,
        k_screen=args.k_screen,
        k_eval=args.k_eval,
        pvt_scale=args.pvt_scale,
        power_weight=args.power_weight,
        n_workers=args.workers,
        seed=args.seed,
        log_every=args.log_every,
    )

    print(
        f"=== Stage 0: task={task.name} | M={cfg.n_devices}, N_int={cfg.n_int} | "
        f"pop={cfg.pop_size}, gens={cfg.n_generations} | "
        f"PVT scale={cfg.pvt_scale} (screen={cfg.k_screen}, eval={cfg.k_eval}) | "
        f"workers={cfg.n_workers} ===",
        flush=True,
    )

    res = run_evolution(task, cfg, tech, verbose=True)

    print("\n--- Best Evolved Circuit ---")
    print(describe_circuit(res.best_genome))
    print(
        f"\nSearch stats: wall={res.wall_time_s:.1f}s | "
        f"DC solves={res.total_dc_solves:,} | "
        f"struct_filtered={res.filtered_struct:,} | screen_filtered={res.filtered_screen:,}"
    )

    print(f"\n--- Held-out Full-PVT Evaluation ({args.test_corners} unseen random dies/temps) ---")
    test_stats = evaluate_pvt_robustness(
        res.best_genome,
        task.x_test,
        task.y_test,
        n_corners=args.test_corners,
        seed=99999 + args.seed,
        tech=tech,
        ratiometric_inputs=task.ratiometric_inputs,
    )
    for k, v in test_stats.items():
        print(f"  {k:<22s}: {v:.4f}")

    if args.spice_out:
        with open(args.spice_out, "w", encoding="utf-8") as f:
            f.write(export_spice(res.best_genome, title=f"Stage0 {task.name} seed={args.seed}"))
        print(f"\nExported SPICE netlist to {args.spice_out}")


if __name__ == "__main__":
    main()
