#!/usr/bin/env python3
"""Train 1L and 2L CMOS Transconductance fabrics via Adam-ES + Iterative Mask Pruning on MNIST.

Evaluated on the EXACT same held-out 500 unseen images x 50 unseen full-PVT dies/temps
(and exact same EKV + physical wire-RC simulator) as our arbitrary flat & blocked baselines!
"""

from __future__ import annotations

import argparse
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from evo.adam_es import AdamESConfig, prune_transconductance_mask, train_adam_es
from sim.ekv import ProcessTech, sample_pvt
from sim.fabric import make_transconductance_fabric
from sim.fast_sim import eval_population_fast
from tasks.mnist import load_mnist


def main() -> None:
    p = argparse.ArgumentParser(description="Transconductance CMOS + Adam-ES + Mask Pruning on MNIST")
    p.add_argument("--img-size", type=int, default=8)
    p.add_argument("--hidden", type=int, default=0, help="0 = 1-layer crossbar, >0 = 2-layer MLP")
    p.add_argument("--steps", type=int, default=220)
    p.add_argument("--recovery-steps", type=int, default=60)
    p.add_argument("--pairs", type=int, default=48)
    p.add_argument("--per-class-batch", type=int, default=10, help="10 x 10 classes = 100 imgs/step")
    p.add_argument("--k-pvt", type=int, default=2)
    p.add_argument("--logit-scale", type=float, default=4.0)
    p.add_argument("--lr", type=float, default=0.09)
    p.add_argument("--sigma", type=float, default=0.16)
    p.add_argument("--energy-weight", type=float, default=0.02)
    p.add_argument("--prune-fracs", type=str, default="1.0,0.50,0.30,0.18,0.10")
    p.add_argument("--test-per-class", type=int, default=50)
    p.add_argument("--test-corners", type=int, default=50)
    p.add_argument("--no-wires", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log-every", type=int, default=40)
    args = p.parse_args()

    ds = load_mnist(img_size=args.img_size)
    tech = ProcessTech()
    use_wires = not args.no_wires

    # EXACT SAME held-out test set & PVT seed as run_mnist_sweep.py for apples-to-apples comparison!
    x_test_eval, y_test_eval = ds.sample_stratified_batch(
        np.random.default_rng(77777), per_class=args.test_per_class, split="test"
    )

    def batch_fn(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        return ds.sample_stratified_batch(rng, per_class=args.per_class_batch, split="train")

    init_rng = np.random.default_rng(args.seed)
    layout, genome = make_transconductance_fabric(
        chip_n_in=ds.n_in,
        chip_n_out=ds.n_out,
        hidden_width=args.hidden,
        rng=init_rng,
        tech=tech,
    )

    print(
        f"=== Transconductance CMOS + Adam-ES + Mask Pruning: {layout.name} on {ds.name} ===\n"
        f"    blocks={layout.n_blocks}, layers={layout.n_layers}, total_devs={layout.total_devs}, "
        f"pairs={args.pairs}, batch={args.per_class_batch*ds.n_out}, k_pvt={args.k_pvt}, wires={'ON' if use_wires else 'OFF'}",
        flush=True,
    )

    fracs = [float(s.strip()) for s in args.prune_fracs.split(",") if s.strip()]
    checkpoints: list[tuple[str, object]] = []

    cur_g = genome
    total_wall = 0.0
    total_solves = 0

    for fi, frac in enumerate(fracs):
        if fi == 0:
            if frac < 1.0:
                cur_g = prune_transconductance_mask(cur_g, keep_synapse_frac=frac, tech=tech)
            steps_here = args.steps
            lr_here = args.lr
            e_w = args.energy_weight
            stage_name = f"dense({int(round(100*frac))}%)"
        else:
            cur_g = prune_transconductance_mask(cur_g, keep_synapse_frac=frac, tech=tech)
            steps_here = args.recovery_steps
            lr_here = args.lr * 0.65
            # Ramp energy pressure gently on sparser checkpoints to trace the low-energy Pareto wing!
            e_w = args.energy_weight * (1.0 + 1.5 * fi)
            stage_name = f"pruned({int(round(100*frac))}%)"

        print(f"\n--- Stage {fi+1}/{len(fracs)}: {stage_name} | active MOSFETs={cur_g.n_active}/{layout.total_devs} ---", flush=True)
        cfg = AdamESConfig(
            n_steps=steps_here,
            n_pairs=args.pairs,
            k_pvt=args.k_pvt,
            sigma=args.sigma,
            lr=lr_here,
            logit_scale=args.logit_scale,
            energy_weight=e_w,
            use_wires=use_wires,
            seed=args.seed + 100 * fi,
            log_every=args.log_every,
        )
        res = train_adam_es(cur_g, batch_fn, cfg=cfg, tech=tech, verbose=True)
        cur_g = res.genome
        total_wall += res.wall_time_s
        total_solves += res.total_dc_solves
        checkpoints.append((stage_name, cur_g.copy()))

    # Evaluate ALL checkpoints together on the EXACT SAME held-out 500 imgs x 50 unseen PVT corners!
    ckpt_genomes = [g for _, g in checkpoints]
    pvt_test = sample_pvt(
        np.random.default_rng(99999 + args.seed),
        n_corners=args.test_corners,
        n_devices=layout.total_devs,
        tech=tech,
    )
    t_res = eval_population_fast(
        ckpt_genomes,
        x_test_eval,
        y_test_eval,
        pvt_test,
        tech=tech,
        use_wires=use_wires,
        ratiometric_inputs=True,
        logit_scale=args.logit_scale,
        max_iters=30,
    )

    print(
        f"\n================ {layout.name.upper()} HELD-OUT FULL-PVT PARETO ({len(y_test_eval)} imgs x {args.test_corners} PVT) ================"
    )
    print(f"Total train wall={total_wall:.1f}s | DC solves={total_solves:,} ({total_solves/max(total_wall,1e-6):,.0f}/s)")
    print(
        f"{'Stage':<15s} {'ActT':>5s} {'Acc(%)':>7s} {'Worst%':>7s} {'CE':>7s} "
        f"{'Energy(fJ)':>11s} {'Power(uW)':>10s} {'Delay(ns)':>9s} {'Wire(um)':>9s} {'Area(um2)':>9s}"
    )
    for i, (sname, _) in enumerate(checkpoints):
        print(
            f"{sname:<15s} {t_res.n_active[i]:5d} {100*t_res.acc[i]:7.2f} {100*t_res.worst_acc[i]:7.2f} "
            f"{t_res.mean_bce[i]:7.4f} {t_res.energy_fJ[i]:11.1f} {t_res.power_uW[i]:10.1f} "
            f"{t_res.delay_ns[i]:9.1f} {t_res.wire_um[i]:9.0f} {t_res.area_um2[i]:9.1f}"
        )


if __name__ == "__main__":
    main()
