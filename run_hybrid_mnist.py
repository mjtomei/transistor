#!/usr/bin/env python3
"""Hybrid Mode: Train signed CMOS crossbar to high accuracy -> prune -> unfreeze into
completely unconstrained flat array -> evolve 3D (Error, Energy, Delay) Pareto surface!
"""

from __future__ import annotations

import argparse
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from evo.adam_es import AdamESConfig, prune_transconductance_mask, train_adam_es
from evo.pareto import (
    ParetoConfig,
    compute_hypervolume_3d,
    dead_error_threshold,
    fast_nondominated_sort_nd,
    run_pareto_evolution,
)
from sim.ekv import ProcessTech, sample_pvt
from sim.fabric import compact_xbar_to_flat, make_transconductance_fabric
from sim.fast_sim import eval_population_fast
from tasks.mnist import load_mnist


def main() -> None:
    p = argparse.ArgumentParser(description="Hybrid Crossbar -> Unfrozen Flat 3D Pareto (Err, Energy, Delay)")
    p.add_argument("--img-size", type=int, default=8)
    p.add_argument("--es-steps", type=int, default=180)
    p.add_argument("--recovery-steps", type=int, default=45)
    p.add_argument("--pairs", type=int, default=48)
    p.add_argument("--prune-target", type=float, default=0.10)
    p.add_argument("--spare-devs", type=int, default=24)
    p.add_argument("--hybrid-pop", type=int, default=48)
    p.add_argument("--hybrid-gens", type=int, default=100)
    p.add_argument("--test-per-class", type=int, default=50)
    p.add_argument("--test-corners", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    ds = load_mnist(img_size=args.img_size)
    tech = ProcessTech()

    x_test_eval, y_test_eval = ds.sample_stratified_batch(
        np.random.default_rng(77777), per_class=args.test_per_class, split="test"
    )
    x_tr0, y_tr0 = ds.sample_stratified_batch(np.random.default_rng(args.seed), per_class=8, split="train")
    task = ds.to_task_data(x_tr0, y_tr0, x_test_eval, y_test_eval)

    def batch_fn_es(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        return ds.sample_stratified_batch(rng, per_class=10, split="train")

    def batch_fn_evo(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        return ds.sample_stratified_batch(rng, per_class=6, split="train")

    # === PHASE 1: Train structured xbar1L + progressive mask pruning ===
    print("=== PHASE 1: Structured xbar1L + Adam-ES + Progressive Pruning ===", flush=True)
    lay_xbar, g = make_transconductance_fabric(ds.n_in, ds.n_out, hidden_width=0, rng=np.random.default_rng(args.seed), tech=tech)

    g = train_adam_es(
        g,
        batch_fn_es,
        cfg=AdamESConfig(
            n_steps=args.es_steps,
            n_pairs=args.pairs,
            k_pvt=1,
            sigma=0.16,
            lr=0.10,
            logit_scale=4.0,
            energy_weight=0.02,
            seed=args.seed,
            log_every=45,
        ),
        tech=tech,
    ).genome

    for stage_i, frac in enumerate([0.40, 0.20, args.prune_target]):
        g = prune_transconductance_mask(g, keep_synapse_frac=frac, tech=tech)
        print(f"--- Prune -> {int(100*frac)}% | active={g.n_active} ---", flush=True)
        g = train_adam_es(
            g,
            batch_fn_es,
            cfg=AdamESConfig(
                n_steps=args.recovery_steps,
                n_pairs=args.pairs,
                k_pvt=1,
                sigma=0.14,
                lr=0.06,
                logit_scale=4.0,
                energy_weight=0.04 * (stage_i + 1),
                seed=args.seed + 100 + stage_i,
                log_every=45,
            ),
            tech=tech,
        ).genome

    # === PHASE 2: Unfreeze into completely unconstrained FLAT transistor array! ===
    g_flat_seed = compact_xbar_to_flat(g, spare_devs=args.spare_devs, rng=np.random.default_rng(args.seed), tech=tech)
    flat_lay = g_flat_seed.layout
    print(
        f"\n=== PHASE 2: Unfrozen to FLAT array ({flat_lay.name}) | "
        f"active={g_flat_seed.n_active}/{flat_lay.total_devs}, free_nodes={flat_lay.blocks[0].n_free} ===",
        flush=True,
    )

    # Evaluate BEFORE free-form relaxation on the 500x50 held-out PVT test
    pvt_test = sample_pvt(
        np.random.default_rng(99999 + args.seed),
        n_corners=args.test_corners,
        n_devices=max(lay_xbar.total_devs, flat_lay.total_devs),
        tech=tech,
    )
    pre_res = eval_population_fast(
        [g_flat_seed],
        x_test_eval,
        y_test_eval,
        pvt_test,
        tech=tech,
        use_wires=True,
        logit_scale=4.0,
        max_iters=35,
    )
    print(
        f"[Before Unfrozen 3D-Pareto] Acc={100*pre_res.acc[0]:.2f}% (worst={100*pre_res.worst_acc[0]:.2f}%) "
        f"CE={pre_res.mean_bce[0]:.4f} | E={pre_res.energy_fJ[0]:.1f}fJ P={pre_res.power_uW[0]:.1f}uW "
        f"D={pre_res.delay_ns[0]:.1f}ns Wire={pre_res.wire_um[0]:.0f}um Act={pre_res.n_active[0]}",
        flush=True,
    )

    # Seed population around g_flat_seed and run 3D NSGA-II (Error, Energy, Delay) + Adam-ES!
    evo_cfg = ParetoConfig(
        pop_size=args.hybrid_pop,
        n_generations=args.hybrid_gens,
        k_screen=1,
        k_eval=3,
        use_delay_objective=True,
        logit_scale=4.0,
        use_wires=True,
        max_topo_edits=3,
        geom_sigma=0.18,
        topo_rate=0.65,
        use_ovr_diversity=True,
        es_every=5,
        es_n_anchors=2,
        es_steps=3,
        es_pairs=20,
        seed=args.seed + 500,
        log_every=20,
    )
    res = run_pareto_evolution(
        task,
        flat_lay,
        cfg=evo_cfg,
        tech=tech,
        batch_fn=batch_fn_evo,
        init_pop=[g_flat_seed],
        verbose=True,
    )

    # Evaluate final 3D Pareto front on 500x50 held-out PVT test
    f0 = res.pareto_indices
    if len(f0) > 20:
        pick = np.linspace(0, len(f0) - 1, 20, dtype=int)
        f0 = [f0[i] for i in pick]
    if res.best_acc_idx not in f0:
        f0.insert(0, res.best_acc_idx)
    f0_genomes = [res.population[i] for i in f0]
    t_res = eval_population_fast(
        f0_genomes,
        x_test_eval,
        y_test_eval,
        pvt_test,
        tech=tech,
        use_wires=True,
        logit_scale=4.0,
        max_iters=35,
    )

    t_err = t_res.mean_bce + evo_cfg.tail_risk_beta * t_res.std_bce + evo_cfg.nonconv_weight * (1.0 - t_res.conv_rate)
    t_loge = np.log10(np.maximum(t_res.energy_fJ, 0.1))
    t_logd = np.log10(np.maximum(t_res.delay_ns, 1.0))
    t_objs = np.stack([t_err, t_loge, t_logd], axis=1)
    tf0, _ = fast_nondominated_sort_nd(t_objs)
    hv3 = compute_hypervolume_3d(t_err, t_loge, t_logd, ref_err=dead_error_threshold(ds.n_out))

    print(
        f"\n================ HYBRID UNFREEZE 3D PARETO (Err, Energy, Delay) | HV3D={hv3:.3f} | |F0|={len(tf0[0])} ================"
    )
    print("   #   Acc(%)  Worst(%)    CE    Energy(fJ)  Power(uW)  Delay(ns)  Wire(um)  Area(um2)  Act")
    for k_i, fi in enumerate(tf0[0][:12]):
        print(
            f"  {k_i+1:2d}   {100*t_res.acc[fi]:6.2f}   {100*t_res.worst_acc[fi]:6.2f}  "
            f"{t_res.mean_bce[fi]:6.4f}  {t_res.energy_fJ[fi]:10.1f}  "
            f"{t_res.power_uW[fi]:9.1f}  {t_res.delay_ns[fi]:9.1f}  "
            f"{t_res.wire_um[fi]:8.0f}  {t_res.area_um2[fi]:9.1f}  {t_res.n_active[fi]:3d}"
        )


if __name__ == "__main__":
    main()
