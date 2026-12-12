#!/usr/bin/env python3
"""Stage 1 runner: 8x8 (and 14x14 / 28x28) MNIST blocking-size sweep with wires, NSGA-II + ES."""

from __future__ import annotations

import argparse
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from evo.pareto import (
    ParetoConfig,
    compute_hypervolume_2d,
    dead_error_threshold,
    fast_nondominated_sort,
    run_pareto_evolution,
)
from sim.ekv import ProcessTech, sample_pvt
from sim.fabric import make_blocking_layout
from sim.fast_sim import eval_population_fast
from tasks.mnist import load_mnist


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 1 MNIST blocking-size & Pareto sweep (CPU C+OpenMP)")
    p.add_argument("--img-size", type=int, default=8, help="Image resolution (8, 14, or 28)")
    p.add_argument("--classes", type=str, default="", help="Optional comma-separated digits, e.g. '0,1,2,3' (empty = all 10)")
    p.add_argument("--total-devices", type=int, default=240)
    p.add_argument(
        "--block-sizes",
        type=str,
        default="none,48,24,12,8",
        help="Comma-separated block sizes ('none' = flat / no blocking)",
    )
    p.add_argument("--pop", type=int, default=80)
    p.add_argument("--gens", type=int, default=160)
    p.add_argument("--per-class-batch", type=int, default=6, help="Stratified train samples per class per gen")
    p.add_argument("--k-screen", type=int, default=1)
    p.add_argument("--k-eval", type=int, default=4)
    p.add_argument("--logit-scale", type=float, default=3.0)
    p.add_argument("--es-every", type=int, default=4)
    p.add_argument("--es-steps", type=int, default=4)
    p.add_argument("--es-pairs", type=int, default=24)
    p.add_argument("--no-ovr-diversity", action="store_true")
    p.add_argument("--max-topo-edits", type=int, default=4)
    p.add_argument("--test-per-class", type=int, default=50, help="Held-out test images per class (50x10=500)")
    p.add_argument("--test-corners", type=int, default=50, help="Held-out unseen random PVT dies/temps")
    p.add_argument("--no-wires", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log-every", type=int, default=20)
    args = p.parse_args()

    cls_tuple = (
        tuple(int(c.strip()) for c in args.classes.split(",") if c.strip())
        if args.classes.strip()
        else None
    )
    ds = load_mnist(img_size=args.img_size, classes=cls_tuple)
    tech = ProcessTech()
    use_wires = not args.no_wires

    # Fixed held-out test subset for apples-to-apples multi-PVT evaluation across all layouts
    test_rng_data = np.random.default_rng(77777)
    x_test_eval, y_test_eval = ds.sample_stratified_batch(
        test_rng_data, per_class=args.test_per_class, split="test"
    )
    # Initial dummy train batch (overridden every generation by batch_fn)
    x_tr0, y_tr0 = ds.sample_stratified_batch(np.random.default_rng(args.seed), per_class=args.per_class_batch, split="train")
    task = ds.to_task_data(x_tr0, y_tr0, x_test_eval, y_test_eval)

    def batch_fn(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        return ds.sample_stratified_batch(rng, per_class=args.per_class_batch, split="train")

    raw_sizes = [s.strip().lower() for s in args.block_sizes.split(",") if s.strip()]
    block_sizes: list[int | None] = [None if s in ("none", "flat", "0") else int(s) for s in raw_sizes]
    dead_thresh = dead_error_threshold(ds.n_out)

    print(
        f"=== Stage 1 MNIST Sweep: {ds.name} ({ds.n_in} in -> {ds.n_out} out) | "
        f"M={args.total_devices}T | pop={args.pop}, gens={args.gens} | "
        f"batch={args.per_class_batch*ds.n_out}/gen | logit_scale={args.logit_scale} | "
        f"PVT screen={args.k_screen}->eval={args.k_eval} | "
        f"Adam-ES every {args.es_every} ({args.es_steps}x{args.es_pairs} pairs) | "
        f"OVR-div={'OFF' if args.no_ovr_diversity else 'ON'} | wires={'ON' if use_wires else 'OFF'} ===",
        flush=True,
    )

    summary_rows = []

    for bs in block_sizes:
        lay = make_blocking_layout(
            chip_n_in=ds.n_in,
            chip_n_out=ds.n_out,
            total_devices=args.total_devices,
            block_size=bs,
        )
        label = "flat(no-blk)" if bs is None else f"block={bs}"
        max_free = int(np.max(lay.block_n_free))
        print(
            f"\n======================================================================\n"
            f"Layout: {label} ({lay.name}) | blocks={lay.n_blocks}, layers={lay.n_layers}, "
            f"max_free={max_free}, total_devs={lay.total_devs}\n"
            f"======================================================================",
            flush=True,
        )

        cfg = ParetoConfig(
            pop_size=args.pop,
            n_generations=args.gens,
            k_screen=args.k_screen,
            k_eval=args.k_eval,
            logit_scale=args.logit_scale,
            use_wires=use_wires,
            max_topo_edits=args.max_topo_edits,
            use_ovr_diversity=not args.no_ovr_diversity,
            es_every=args.es_every,
            es_steps=args.es_steps,
            es_pairs=args.es_pairs,
            seed=args.seed,
            log_every=args.log_every,
        )
        res = run_pareto_evolution(task, lay, cfg, tech=tech, batch_fn=batch_fn, verbose=True)

        # Held-out full-PVT evaluation of the top Pareto front on unseen test images x unseen PVT dies/temps
        # Cap to up to 24 evenly spaced front members if front is huge so held-out test stays crisp
        f0_all = res.pareto_indices
        if len(f0_all) > 24:
            pick = np.linspace(0, len(f0_all) - 1, 24, dtype=int)
            f0_eval_idx = [f0_all[i] for i in pick]
        else:
            f0_eval_idx = list(f0_all)
        if res.best_acc_idx not in f0_eval_idx:
            f0_eval_idx.insert(0, res.best_acc_idx)

        f0_genomes = [res.population[i] for i in f0_eval_idx]
        test_rng = np.random.default_rng(99999 + args.seed)
        pvt_test = sample_pvt(test_rng, n_corners=args.test_corners, n_devices=lay.total_devs, tech=tech)
        t_res = eval_population_fast(
            f0_genomes,
            x_test_eval,
            y_test_eval,
            pvt_test,
            tech=tech,
            use_wires=use_wires,
            ratiometric_inputs=task.ratiometric_inputs,
            logit_scale=cfg.logit_scale,
            max_iters=cfg.max_iters,
        )

        t_err = (
            t_res.mean_bce
            + cfg.tail_risk_beta * t_res.std_bce
            + cfg.nonconv_weight * (1.0 - t_res.conv_rate)
        )
        t_loge = np.log10(np.maximum(t_res.energy_fJ, 0.1))
        test_hv = compute_hypervolume_2d(t_err, t_loge, ref_err=dead_thresh, ref_log_e=6.5)

        work_mask = t_err < dead_thresh
        if np.any(work_mask):
            w_idx = np.flatnonzero(work_mask)
            t_fronts, _ = fast_nondominated_sort(t_err[w_idx], t_loge[w_idx])
            tf0 = [int(w_idx[i]) for i in t_fronts[0]]
        else:
            t_fronts, _ = fast_nondominated_sort(t_err, t_loge)
            tf0 = t_fronts[0]

        best_acc_i = int(np.argmax(t_res.acc))
        print(
            f"\n--- Held-out Full-PVT Test ({len(y_test_eval)} unseen imgs x {args.test_corners} unseen dies/temps, |F0|={len(tf0)}) ---"
        )
        print("   #   Acc(%)  Worst(%)   CE      Energy(fJ)  Power(uW)  Delay(ns)  Wire(um)  Area(um2)  Act")
        show_pos = (
            np.linspace(0, len(tf0) - 1, min(8, len(tf0)), dtype=int)
            if len(tf0) > 0
            else []
        )
        for rank_k, fi in enumerate([tf0[p_i] for p_i in show_pos]):
            print(
                f"  {rank_k+1:2d}   {100*t_res.acc[fi]:6.2f}   {100*t_res.worst_acc[fi]:6.2f}  "
                f"{t_res.mean_bce[fi]:6.4f}  {t_res.energy_fJ[fi]:10.1f}  "
                f"{t_res.power_uW[fi]:9.1f}  {t_res.delay_ns[fi]:9.1f}  "
                f"{t_res.wire_um[fi]:8.0f}  {t_res.area_um2[fi]:9.1f}  {t_res.n_active[fi]:3d}"
            )

        summary_rows.append(
            {
                "label": label,
                "blocks": lay.n_blocks,
                "max_free": max_free,
                "wall_s": res.wall_time_s,
                "solves_s": res.total_dc_solves / max(res.wall_time_s, 1e-6),
                "best_acc": 100.0 * float(t_res.acc[best_acc_i]),
                "best_worst": 100.0 * float(t_res.worst_acc[best_acc_i]),
                "best_ce": float(t_res.mean_bce[best_acc_i]),
                "best_e_fJ": float(t_res.energy_fJ[best_acc_i]),
                "best_delay_ns": float(t_res.delay_ns[best_acc_i]),
                "test_hv": test_hv,
                "avg_wire_um": float(np.mean(t_res.wire_um[tf0])) if len(tf0) else 0.0,
            }
        )

    print(
        f"\n================ {ds.name.upper()} BLOCKING TRADEOFF SUMMARY ({len(y_test_eval)} imgs x {args.test_corners} PVT) ================"
    )
    print(
        f"{'Layout':<13s} {'Blks':>4s} {'MaxFr':>5s} {'Wall(s)':>7s} {'Solves/s':>9s} "
        f"{'BestAcc':>8s} {'Worst%':>7s} {'BestCE':>7s} {'BestE(fJ)':>11s} {'Delay(ns)':>9s} {'TestHV':>7s} {'Wire(um)':>9s}"
    )
    for r in summary_rows:
        print(
            f"{r['label']:<13s} {r['blocks']:4d} {r['max_free']:5d} {r['wall_s']:7.1f} {r['solves_s']:9,.0f} "
            f"{r['best_acc']:7.2f}% {r['best_worst']:6.2f}% {r['best_ce']:7.4f} "
            f"{r['best_e_fJ']:11.1f} {r['best_delay_ns']:9.1f} {r['test_hv']:7.3f} {r['avg_wire_um']:9.0f}"
        )


if __name__ == "__main__":
    main()
