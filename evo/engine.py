"""Evolutionary search engine with stochastic PVT sampling and multi-fidelity filtering."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
import time
import numpy as np

from sim.circuit import CircuitGenome, solve_dc
from sim.ekv import ProcessTech, PVTSample, sample_pvt
from tasks.benchmarks import TaskData
from .operators import mutate_genome, crossover_genomes


@dataclass
class EvoConfig:
    n_devices: int = 16
    n_int: int = 5
    pop_size: int = 128
    n_elites: int = 12
    n_generations: int = 250

    # Stochastic PVT sampling & multi-fidelity filtering
    k_screen: int = 2        # Cheap random PVT corners for fast screening of all offspring
    k_eval: int = 8          # Larger random PVT batch for promoted candidates + elites
    screen_keep_frac: float = 0.35
    pvt_scale: float = 1.0   # 1.0 = full PVT; 0.0 = nominal ablation

    # Objective hyperparameters
    logit_scale: float = 8.0      # Sharpness of (Vout/Vdd - 0.5) -> logit
    tail_risk_beta: float = 0.5   # Penalize std of loss across random PVT corners
    power_weight: float = 0.05    # Penalty per mW static power
    nonconv_weight: float = 5.0   # Penalty for non-converging DC solves
    parsimony_weight: float = 2e-4  # Tiny tie-breaker favoring fewer active MOSFETs

    # Variation operators
    crossover_prob: float = 0.15
    geom_sigma: float = 0.25
    topo_rate: float = 0.65
    tournament_k: int = 4

    # Execution
    n_workers: int = 8
    seed: int = 0
    log_every: int = 25


@dataclass
class EvalMetrics:
    loss: float
    mean_bce: float
    std_bce: float
    acc: float
    worst_acc: float
    conv_rate: float
    mean_power_uW: float


@dataclass
class EvoResult:
    best_genome: CircuitGenome
    best_metrics: EvalMetrics
    history: list[dict[str, float]] = field(default_factory=list)
    wall_time_s: float = 0.0
    total_dc_solves: int = 0
    filtered_struct: int = 0
    filtered_screen: int = 0


def evaluate_circuit(
    genome: CircuitGenome,
    x_in: np.ndarray,
    y_true: np.ndarray,
    pvt: PVTSample,
    tech: ProcessTech,
    cfg: EvoConfig,
    ratiometric_inputs: bool = True,
) -> EvalMetrics:
    """Evaluate one circuit on a batch of K random PVT corners."""
    res = solve_dc(
        genome,
        x_in,
        pvt,
        tech=tech,
        ratiometric_inputs=ratiometric_inputs,
    )

    if genome.n_out == 1:
        v_norm = res.v_out[:, :, 0] / pvt.vdd[:, None]  # (K, B)
        sign = np.where(y_true[None, :] == 1, 1.0, -1.0)
        logits = cfg.logit_scale * (v_norm - 0.5)
        # Stable BCE: log(1 + exp(-sign * logits))
        u = -sign * logits
        bce_kb = np.where(u > 0.0, u + np.log1p(np.exp(-u)), np.log1p(np.exp(np.minimum(u, 50.0))))
        preds = (v_norm >= 0.5).astype(np.int64)
        correct = preds == y_true[None, :]
    else:
        logits = cfg.logit_scale * (res.v_out / pvt.vdd[:, None, None])  # (K, B, C)
        logits = logits - np.max(logits, axis=-1, keepdims=True)
        log_probs = logits - np.log(np.sum(np.exp(logits), axis=-1, keepdims=True))
        b_idx = np.arange(len(y_true))
        bce_kb = -log_probs[:, b_idx, y_true]
        preds = np.argmax(res.v_out, axis=-1)
        correct = preds == y_true[None, :]

    corner_bce = np.mean(bce_kb, axis=1)  # (K,)
    corner_acc = np.mean(correct, axis=1)

    mean_bce = float(np.mean(corner_bce))
    std_bce = float(np.std(corner_bce)) if len(corner_bce) > 1 else 0.0
    conv_rate = float(np.mean(res.converged))
    mean_power_w = float(np.mean(res.p_static))

    total_loss = (
        mean_bce
        + cfg.tail_risk_beta * std_bce
        + cfg.power_weight * (mean_power_w * 1e3)  # per mW
        + cfg.nonconv_weight * (1.0 - conv_rate)
        + cfg.parsimony_weight * genome.n_active
    )

    return EvalMetrics(
        loss=float(total_loss),
        mean_bce=mean_bce,
        std_bce=std_bce,
        acc=float(np.mean(corner_acc)),
        worst_acc=float(np.min(corner_acc)),
        conv_rate=conv_rate,
        mean_power_uW=mean_power_w * 1e6,
    )


def _eval_batch_worker(args: tuple) -> list[EvalMetrics]:
    genomes, x_in, y_true, pvt, tech, cfg, ratiometric_inputs = args
    return [
        evaluate_circuit(g, x_in, y_true, pvt, tech, cfg, ratiometric_inputs)
        for g in genomes
    ]


def _evaluate_many(
    genomes: list[CircuitGenome],
    x_in: np.ndarray,
    y_true: np.ndarray,
    pvt: PVTSample,
    tech: ProcessTech,
    cfg: EvoConfig,
    ratiometric_inputs: bool,
    pool: ProcessPoolExecutor | None,
) -> list[EvalMetrics]:
    if not genomes:
        return []
    if pool is None or len(genomes) < 16:
        return [
            evaluate_circuit(g, x_in, y_true, pvt, tech, cfg, ratiometric_inputs)
            for g in genomes
        ]
    n_chunks = min(cfg.n_workers, len(genomes))
    chunk_size = (len(genomes) + n_chunks - 1) // n_chunks
    chunks = [
        (
            genomes[i : i + chunk_size],
            x_in,
            y_true,
            pvt,
            tech,
            cfg,
            ratiometric_inputs,
        )
        for i in range(0, len(genomes), chunk_size)
    ]
    out: list[EvalMetrics] = []
    for res_chunk in pool.map(_eval_batch_worker, chunks):
        out.extend(res_chunk)
    return out


def _make_valid_random(
    rng: np.random.Generator,
    task: TaskData,
    cfg: EvoConfig,
    tech: ProcessTech,
) -> tuple[CircuitGenome, int]:
    rejected = 0
    for _ in range(50):
        g = CircuitGenome.random(
            rng,
            n_in=task.n_in,
            n_out=task.n_out,
            n_int=cfg.n_int,
            n_devices=cfg.n_devices,
            tech=tech,
        )
        if g.has_signal_path(require_all_inputs=task.require_all_inputs):
            return g, rejected
        rejected += 1
    return g, rejected


def run_evolution(
    task: TaskData,
    cfg: EvoConfig = EvoConfig(),
    tech: ProcessTech = ProcessTech(),
    verbose: bool = True,
) -> EvoResult:
    """Run mask-level evolutionary search under stochastic Monte Carlo PVT sampling."""
    rng = np.random.default_rng(cfg.seed)
    t_start = time.perf_counter()

    filtered_struct = 0
    filtered_screen = 0
    total_dc_solves = 0

    # Initialize population with structurally valid circuits
    pop: list[CircuitGenome] = []
    for _ in range(cfg.pop_size):
        g, rej = _make_valid_random(rng, task, cfg, tech)
        pop.append(g)
        filtered_struct += rej

    pool = ProcessPoolExecutor(max_workers=cfg.n_workers) if cfg.n_workers > 1 else None
    history: list[dict[str, float]] = []

    try:
        # Initial full-batch evaluation
        pvt_init = sample_pvt(
            rng,
            n_corners=cfg.k_eval,
            n_devices=cfg.n_devices,
            tech=tech,
            nominal=(cfg.pvt_scale == 0.0),
            scale=cfg.pvt_scale,
        )
        metrics = _evaluate_many(
            pop, task.x_train, task.y_train, pvt_init, tech, cfg, task.ratiometric_inputs, pool
        )
        total_dc_solves += len(pop) * cfg.k_eval * len(task.y_train)

        order = np.argsort([m.loss for m in metrics])
        pop = [pop[i] for i in order]
        metrics = [metrics[i] for i in order]

        best_genome = pop[0].copy()
        best_metrics = metrics[0]

        for gen in range(1, cfg.n_generations + 1):
            # Elites carried over (will be RE-EVALUATED on fresh random PVT draws!)
            elites = [pop[i].copy() for i in range(cfg.n_elites)]

            # Generate offspring via tournament selection + mutation/crossover + structural filter
            n_offspring = cfg.pop_size - cfg.n_elites
            offspring: list[CircuitGenome] = []

            # Mild annealing of continuous geometry step size over generations
            progress = gen / max(1, cfg.n_generations)
            cur_sigma = cfg.geom_sigma * (0.4 + 0.6 * (1.0 - progress))

            for _ in range(n_offspring):
                cand = None
                for _attempt in range(12):
                    # Tournament select parent 1
                    t_idx = rng.integers(0, len(pop), size=cfg.tournament_k)
                    p1 = pop[int(np.min(t_idx))]  # pop is already sorted by loss!
                    if rng.random() < cfg.crossover_prob:
                        t_idx2 = rng.integers(0, len(pop), size=cfg.tournament_k)
                        p2 = pop[int(np.min(t_idx2))]
                        base = crossover_genomes(p1, p2, rng)
                    else:
                        base = p1
                    c = mutate_genome(
                        base, rng, tech=tech, geom_sigma=cur_sigma, topo_rate=cfg.topo_rate
                    )
                    if c.has_signal_path(require_all_inputs=task.require_all_inputs):
                        cand = c
                        break
                    filtered_struct += 1
                if cand is None:
                    cand = elites[0].copy()
                offspring.append(cand)

            # Fresh random PVT sample for this generation (Common Random Numbers within gen)
            pvt_full = sample_pvt(
                rng,
                n_corners=cfg.k_eval,
                n_devices=cfg.n_devices,
                tech=tech,
                nominal=(cfg.pvt_scale == 0.0),
                scale=cfg.pvt_scale,
            )

            # Multi-fidelity screening: first score offspring on k_screen random PVT corners
            if cfg.k_screen < cfg.k_eval and cfg.screen_keep_frac < 1.0:
                pvt_screen = PVTSample(
                    temp_k=pvt_full.temp_k[: cfg.k_screen],
                    vdd=pvt_full.vdd[: cfg.k_screen],
                    ut=pvt_full.ut[: cfg.k_screen],
                    dvth_global_n=pvt_full.dvth_global_n[: cfg.k_screen],
                    dvth_global_p=pvt_full.dvth_global_p[: cfg.k_screen],
                    dbeta_global_n=pvt_full.dbeta_global_n[: cfg.k_screen],
                    dbeta_global_p=pvt_full.dbeta_global_p[: cfg.k_screen],
                    z_vth_local=pvt_full.z_vth_local[: cfg.k_screen],
                    z_beta_local=pvt_full.z_beta_local[: cfg.k_screen],
                )
                screen_m = _evaluate_many(
                    offspring,
                    task.x_train,
                    task.y_train,
                    pvt_screen,
                    tech,
                    cfg,
                    task.ratiometric_inputs,
                    pool,
                )
                total_dc_solves += len(offspring) * cfg.k_screen * len(task.y_train)

                n_keep = max(cfg.n_elites, int(round(len(offspring) * cfg.screen_keep_frac)))
                s_order = np.argsort([m.loss for m in screen_m])
                promoted = [offspring[i] for i in s_order[:n_keep]]
                rejected_off = [offspring[i] for i in s_order[n_keep:]]
                rejected_m = [screen_m[i] for i in s_order[n_keep:]]
                filtered_screen += len(rejected_off)

                # Evaluate elites + promoted offspring on the FULL K_eval random PVT batch
                to_full = elites + promoted
                full_m = _evaluate_many(
                    to_full,
                    task.x_train,
                    task.y_train,
                    pvt_full,
                    tech,
                    cfg,
                    task.ratiometric_inputs,
                    pool,
                )
                total_dc_solves += len(to_full) * cfg.k_eval * len(task.y_train)

                # Combine full-evaluated pool with screened-out tail (penalized slightly so
                # unverified offspring never outrank full-evaluated circuits)
                penalized_rej = [
                    EvalMetrics(
                        loss=m.loss + 1e3,
                        mean_bce=m.mean_bce,
                        std_bce=m.std_bce,
                        acc=m.acc,
                        worst_acc=m.worst_acc,
                        conv_rate=m.conv_rate,
                        mean_power_uW=m.mean_power_uW,
                    )
                    for m in rejected_m
                ]
                pop = to_full + rejected_off
                metrics = full_m + penalized_rej
            else:
                pop = elites + offspring
                metrics = _evaluate_many(
                    pop,
                    task.x_train,
                    task.y_train,
                    pvt_full,
                    tech,
                    cfg,
                    task.ratiometric_inputs,
                    pool,
                )
                total_dc_solves += len(pop) * cfg.k_eval * len(task.y_train)

            order = np.argsort([m.loss for m in metrics])
            pop = [pop[i] for i in order]
            metrics = [metrics[i] for i in order]

            best_genome = pop[0].copy()
            best_metrics = metrics[0]

            row = {
                "gen": float(gen),
                "loss": best_metrics.loss,
                "mean_bce": best_metrics.mean_bce,
                "std_bce": best_metrics.std_bce,
                "acc": best_metrics.acc,
                "worst_acc": best_metrics.worst_acc,
                "conv_rate": best_metrics.conv_rate,
                "power_uW": best_metrics.mean_power_uW,
                "n_active": float(best_genome.n_active),
                "elapsed_s": time.perf_counter() - t_start,
            }
            history.append(row)

            if verbose and (gen == 1 or gen % cfg.log_every == 0 or gen == cfg.n_generations):
                print(
                    f"gen {gen:4d}/{cfg.n_generations} | "
                    f"loss={best_metrics.loss:.4f} (bce={best_metrics.mean_bce:.4f}±{best_metrics.std_bce:.3f}) | "
                    f"acc={100*best_metrics.acc:5.1f}% (worst={100*best_metrics.worst_acc:5.1f}%) | "
                    f"pwr={best_metrics.mean_power_uW:6.1f}uW | act={best_genome.n_active:2d} | "
                    f"t={row['elapsed_s']:.1f}s",
                    flush=True,
                )
    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    return EvoResult(
        best_genome=best_genome,
        best_metrics=best_metrics,
        history=history,
        wall_time_s=time.perf_counter() - t_start,
        total_dc_solves=total_dc_solves,
        filtered_struct=filtered_struct,
        filtered_screen=filtered_screen,
    )
