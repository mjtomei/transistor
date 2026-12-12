#!/usr/bin/env python3
"""RTX 3080 CUDA Multi-Layer CMOS Transconductance + Adam-ES + Mask Pruning on 8x8 & Full 28x28 MNIST!

Tracks the full 3D (Error, Energy, Delay) Pareto frontier across sparsity checkpoints under
full stochastic Monte Carlo PVT variation (-20C..+100C, +/-10% Vdd, global corners, Pelgrom mismatch)
and physical 2D wire parasitics.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from evo.pareto import compute_hypervolume_3d, dead_error_threshold
from sim.cuda_sim import CudaXbarNet, CudaXbarRunner
from sim.ekv import ProcessTech, sample_pvt
from tasks.mnist import load_mnist


def train_gpu_stage(
    runner: CudaXbarRunner,
    batch_fn,
    n_steps: int,
    n_pairs: int,
    k_pvt: int,
    sigma: float,
    lr: float,
    logit_scale: float,
    energy_weight: float,
    delay_weight: float,
    use_wires: bool,
    pvt_scale: float,
    seed: int,
    log_every: int,
    es_rank: int = 0,
    regrow_every: int = 0,
    regrow_drop_frac: float = 0.25,
    input_importance: np.ndarray | None = None,
) -> tuple[float, int]:
    rng = np.random.default_rng(seed)
    tech = runner.net.tech
    beta1, beta2 = 0.90, 0.99
    t0 = time.perf_counter()
    total_solves = 0
    stride = 2 * n_pairs
    total_regrown = 0

    for step in range(1, n_steps + 1):
        prog = step / max(1, n_steps)
        cur_sigma = sigma * (0.45 + 0.55 * (1.0 - prog))
        cur_lr = lr * (0.25 + 0.75 * (1.0 - prog))

        x_b, y_b = batch_fn(rng)
        pvt = sample_pvt(
            rng, n_corners=k_pvt, n_devices=1, tech=tech,
            nominal=(pvt_scale == 0.0), scale=pvt_scale,
        )
        es_seed = int(rng.integers(1, 2**31 - 1))
        pvt_seed = int(rng.integers(1, 2**31 - 1))

        res = runner.eval_batch(
            x_b, y_b, pvt,
            n_pert_pairs=n_pairs,
            es_sigma=cur_sigma,
            es_seed=es_seed,
            es_rank=es_rank,
            pvt_seed=pvt_seed,
            pvt_scale=pvt_scale,
            use_wires=use_wires,
            logit_scale=logit_scale,
        )
        total_solves += (1 + stride) * k_pvt * len(y_b)

        err = res["ce"] + 0.35 * res["std_ce"] + 5.0 * (1.0 - res["conv"])
        log_e = np.log10(np.maximum(res["energy_fJ"], 0.1))
        log_d = np.log10(np.maximum(res["delay_ns"], 1.0))
        obj = err + energy_weight * log_e + delay_weight * log_d

        f_vals = -obj[1:]
        ranks_f = np.argsort(np.argsort(f_vals)).astype(np.float32)
        shaped = (ranks_f / max(1, stride - 1)) - 0.5
        diff_pairs = shaped[0::2] - shaped[1::2]

        runner.adam_es_step(
            diff_pairs, cur_sigma, es_seed, cur_lr, beta1, beta2, step, es_rank=es_rank
        )

        # Intermediate Dynamic Sparse Training: prune weakest/stuck synapses & regrow onto fresh slots!
        if regrow_every > 0 and (step % regrow_every == 0) and (step <= int(0.82 * n_steps)):
            runner.sync_from_gpu()
            # Decay drop fraction gently over training so late training stabilizes
            cur_drop = regrow_drop_frac * (0.4 + 0.6 * (1.0 - prog))
            rmask, n_rg = runner.net.dynamic_prune_and_regrow(
                layer_idx=0, drop_frac=cur_drop, rng=rng, input_importance=input_importance
            )
            total_regrown += n_rg
            runner.sync_to_gpu(reset_adam=False)
            runner.reset_adam_subset(rmask)
        elif step % 25 == 0:
            runner.sync_from_gpu()
            runner.sync_to_gpu(reset_adam=False)

        if step == 1 or step % log_every == 0 or step == n_steps:
            dt = time.perf_counter() - t0
            rg_str = f" rg={total_regrown}" if regrow_every > 0 else ""
            print(
                f"  step {step:4d}/{n_steps} | ce={res['ce'][0]:.4f}±{res['std_ce'][0]:.3f} | "
                f"acc={100*res['acc'][0]:5.1f}% (worst={100*res['worst_acc'][0]:5.1f}%) | "
                f"E={res['energy_fJ'][0]:9.1f}fJ P={res['power_uW'][0]:7.1f}uW "
                f"D={res['delay_ns'][0]:5.1f}ns | act={runner.net.n_active:5d}{rg_str} | t={dt:.1f}s",
                flush=True,
            )

    runner.sync_from_gpu()
    return time.perf_counter() - t0, total_solves


def main() -> None:
    p = argparse.ArgumentParser(description="RTX 3080 CUDA Multi-Layer CMOS Transconductance on MNIST")
    p.add_argument("--img-size", type=int, default=28, help="8, 14, or 28 (full MNIST!)")
    p.add_argument("--hidden", type=str, default="", help="Comma-separated hidden widths, e.g. '16' or '32' or '' for 1L")
    p.add_argument("--steps", type=int, default=350)
    p.add_argument("--recovery-steps", type=int, default=80)
    p.add_argument("--pairs", type=int, default=64)
    p.add_argument("--per-class-batch", type=int, default=12, help="12 x 10 = 120 images/step")
    p.add_argument("--k-pvt", type=int, default=1)
    p.add_argument("--logit-scale", type=float, default=4.5)
    p.add_argument("--lr", type=float, default=0.09)
    p.add_argument("--sigma", type=float, default=0.14)
    p.add_argument("--energy-weight", type=float, default=0.015)
    p.add_argument("--delay-weight", type=float, default=0.02)
    p.add_argument("--es-rank", type=int, default=0, help="0=isotropic ES, >0=EGGROLL low-rank ES")
    p.add_argument("--init-sparse", type=float, default=1.0, help="Initial Layer-0 keep frac (e.g. 0.15 for Dynamic Sparse)")
    p.add_argument("--regrow-every", type=int, default=0, help="Intermediate prune+regrow interval (0=off)")
    p.add_argument("--regrow-drop-frac", type=float, default=0.25)
    p.add_argument("--prune-fracs", type=str, default="1.0,0.40,0.20,0.10,0.05")
    p.add_argument("--test-per-class", type=int, default=100, help="100 x 10 = 1,000 unseen MNIST test imgs")
    p.add_argument("--test-corners", type=int, default=50, help="50 unseen full-PVT dies/temps")
    p.add_argument("--no-wires", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log-every", type=int, default=50)
    args = p.parse_args()

    ds = load_mnist(img_size=args.img_size)
    tech = ProcessTech()
    use_wires = not args.no_wires

    h_list = [int(s.strip()) for s in args.hidden.split(",") if s.strip()]
    dims = [ds.n_in] + h_list + [ds.n_out]
    arch_name = "x".join(str(d) for d in dims)

    x_test_eval, y_test_eval = ds.sample_stratified_batch(
        np.random.default_rng(77777), per_class=args.test_per_class, split="test"
    )

    def batch_fn(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        return ds.sample_stratified_batch(rng, per_class=args.per_class_batch, split="train")

    # Pixel variance across training set for informative sparse init & regrow (avoids dead borders)
    pixel_imp = np.std(ds.x_train, axis=0) + 0.02

    net = CudaXbarNet.create(dims, rng=np.random.default_rng(args.seed), tech=tech)
    if args.init_sparse < 1.0:
        net.init_sparse_layer(
            layer_idx=0,
            keep_frac=args.init_sparse,
            rng=np.random.default_rng(args.seed + 7),
            input_importance=pixel_imp,
        )

    print(
        f"=== CUDA RTX 3080 Transconductance CMOS: {arch_name} on {ds.name} ===\n"
        f"    active/total={net.n_active:,}/{len(net.active):,}, pairs={args.pairs}, "
        f"es_rank={args.es_rank}, regrow_every={args.regrow_every}, "
        f"batch={args.per_class_batch*ds.n_out}, k_pvt={args.k_pvt}, wires={'ON' if use_wires else 'OFF'}",
        flush=True,
    )

    fracs = [float(s.strip()) for s in args.prune_fracs.split(",") if s.strip()]
    results_table = []
    total_wall = 0.0
    total_solves = 0

    pvt_test = sample_pvt(
        np.random.default_rng(99999 + args.seed), n_corners=args.test_corners, n_devices=1, tech=tech
    )

    with CudaXbarRunner(net) as runner:
        for fi, frac in enumerate(fracs):
            if fi == 0:
                if frac < 1.0 and args.init_sparse >= 1.0:
                    net.prune_synapses(frac, per_layer=True)
                    runner.sync_to_gpu(reset_adam=True)
                steps_here = args.steps
                lr_here = args.lr
                ew, dw = args.energy_weight, args.delay_weight
                rg_here = args.regrow_every
                stage_name = f"init({int(round(100*min(frac, args.init_sparse)))}%)"
            else:
                net.prune_synapses(frac, per_layer=True)
                runner.sync_to_gpu(reset_adam=True)
                steps_here = args.recovery_steps
                lr_here = args.lr * 0.65
                ew = args.energy_weight * (1.0 + 1.5 * fi)
                dw = args.delay_weight * (1.0 + 1.0 * fi)
                rg_here = 0
                stage_name = f"pruned({int(round(100*frac))}%)"

            print(
                f"\n--- Stage {fi+1}/{len(fracs)}: {stage_name} | active MOSFETs={net.n_active:,}/{len(net.active):,} ---",
                flush=True,
            )
            dt, sol = train_gpu_stage(
                runner, batch_fn, steps_here, args.pairs, args.k_pvt,
                args.sigma, lr_here, args.logit_scale, ew, dw,
                use_wires, 1.0, args.seed + 100 * fi, args.log_every,
                es_rank=args.es_rank,
                regrow_every=rg_here,
                regrow_drop_frac=args.regrow_drop_frac,
                input_importance=pixel_imp,
            )
            total_wall += dt
            total_solves += sol

            # Refresh wire caps for exact held-out test evaluation
            runner.sync_to_gpu(reset_adam=False)
            t_res = runner.eval_batch(
                x_test_eval, y_test_eval, pvt_test,
                n_pert_pairs=0, es_sigma=0.0, es_seed=0,
                pvt_seed=555555 + args.seed, pvt_scale=1.0,
                use_wires=use_wires, logit_scale=args.logit_scale,
            )
            results_table.append(
                {
                    "stage": stage_name,
                    "act": net.n_active,
                    "acc": 100.0 * float(t_res["acc"][0]),
                    "worst": 100.0 * float(t_res["worst_acc"][0]),
                    "ce": float(t_res["ce"][0]),
                    "std_ce": float(t_res["std_ce"][0]),
                    "conv": 100.0 * float(t_res["conv"][0]),
                    "energy_fJ": float(t_res["energy_fJ"][0]),
                    "power_uW": float(t_res["power_uW"][0]),
                    "delay_ns": float(t_res["delay_ns"][0]),
                    "wire_um": runner.total_wire_um,
                    "area_um2": net.active_area_um2,
                }
            )

    errs = np.array([r["ce"] + 0.5 * r["std_ce"] for r in results_table])
    log_e = np.log10(np.maximum([r["energy_fJ"] for r in results_table], 0.1))
    log_d = np.log10(np.maximum([r["delay_ns"] for r in results_table], 1.0))
    hv3 = compute_hypervolume_3d(errs, log_e, log_d, ref_err=dead_error_threshold(ds.n_out), ref_log_e=7.5, ref_log_d=4.5)

    print(
        f"\n================ CUDA {arch_name} ON {ds.name.upper()} HELD-OUT FULL-PVT 3D PARETO "
        f"({len(y_test_eval)} imgs x {args.test_corners} PVT | HV3D={hv3:.3f}) ================"
    )
    print(f"Total train wall={total_wall:.1f}s | DC solves={total_solves:,} ({total_solves/max(total_wall,1e-6):,.0f}/s)")
    print(
        f"{'Stage':<15s} {'ActT':>6s} {'Acc(%)':>7s} {'Worst%':>7s} {'CE':>7s} {'Conv%':>6s} "
        f"{'Energy(pJ)':>10s} {'Power(mW)':>9s} {'Delay(ns)':>9s} {'Wire(mm)':>9s} {'Area(um2)':>10s}"
    )
    for r in results_table:
        print(
            f"{r['stage']:<15s} {r['act']:6d} {r['acc']:7.2f} {r['worst']:7.2f} {r['ce']:7.4f} {r['conv']:6.1f} "
            f"{r['energy_fJ']/1e3:10.2f} {r['power_uW']/1e3:9.2f} {r['delay_ns']:9.1f} "
            f"{r['wire_um']/1e3:9.1f} {r['area_um2']:10.1f}"
        )


if __name__ == "__main__":
    main()
