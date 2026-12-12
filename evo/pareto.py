"""NSGA-II + OVR Diversity Niches + Multi-Step Adam-ES Energy-Performance Pareto Engine.

Simultaneously optimizes two physical objectives over freshly sampled Monte Carlo PVT corners
(and optional freshly sampled stratified mini-batches for large datasets like MNIST):
  1. obj_err    = mean_PVT(CE) + tail_risk_beta * std_PVT(CE) + nonconv_weight * (1 - conv_rate)
  2. obj_energy = log10(max(E_inf_fJ, 0.1))  where E_inf = E_dyn(wires+gates+junc) + P_stat * T_settle

Multi-class scaling mechanisms (all blocking-agnostic: work for both `flat` and `blocked`):
  - One-vs-Rest (OVR) Diversity Niches: protects the best specialist per class as stepping stones
    without forcing an ensemble; recombines specialists into generalists via targeted grafting.
  - Multi-Step Adam-ES: runs short parallel antithetic ES bursts with Adam momentum & per-device
    scaling over all continuous (log_W, log_L) parameters simultaneously.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Callable
import numpy as np

from sim.ekv import ProcessTech, PVTSample, sample_pvt
from sim.fabric import BlockedGenome, FabricLayout
from sim.fast_sim import PopEvalResult, eval_population_fast
from tasks.benchmarks import TaskData
from .blocked_ops import (
    mutate_blocked_genome,
    crossover_blocked_genomes,
    graft_class_specialist,
)


@dataclass
class ParetoConfig:
    pop_size: int = 128
    n_generations: int = 150

    # Stochastic Monte Carlo PVT sampling & multi-fidelity Pareto screening
    k_screen: int = 2
    k_eval: int = 8
    screen_keep_frac: float = 0.45
    pvt_scale: float = 1.0
    use_wires: bool = True
    max_iters: int = 35

    # Objectives: 3D Pareto over (PVT-robust Error, log10(Energy_fJ), log10(Delay_ns))
    use_delay_objective: bool = True
    logit_scale: float = 3.0
    tail_risk_beta: float = 0.5
    nonconv_weight: float = 5.0

    # Variation operators
    crossover_prob: float = 0.25
    geom_sigma: float = 0.25
    topo_rate: float = 0.68
    max_topo_edits: int = 2

    # One-vs-Rest Diversity Niches (multi-class stepping stones, not forced ensemble)
    use_ovr_diversity: bool = True
    ovr_graft_prob: float = 0.30
    target_weak_class_prob: float = 0.55

    # Hybrid Multi-Step Parallel Adam-ES over continuous (log_W, log_L)
    es_every: int = 0        # 0 = disabled; e.g. 4 = run Adam-ES every 4 generations
    es_n_anchors: int = 2    # Number of Pareto anchor points refined per ES round
    es_steps: int = 4        # Consecutive Adam-ES steps per round (accumulates momentum)
    es_pairs: int = 24       # Antithetic +/- pairs per step (on K=1 fresh random PVT corner)
    es_sigma: float = 0.14   # Perturbation std in log(W), log(L)
    es_lr: float = 0.12      # Adam-ES step size in log(W), log(L)

    seed: int = 0
    log_every: int = 25


def dead_error_threshold(n_out: int) -> float:
    """Error ceiling above which a circuit is no better than random guessing."""
    rand_ce = np.log(2.0) if n_out <= 1 else np.log(float(n_out))
    return 0.96 * float(rand_ce)


def fast_nondominated_sort(obj1: np.ndarray, obj2: np.ndarray) -> tuple[list[list[int]], np.ndarray]:
    """2D NSGA-II non-dominated sorting (minimization on both obj1 and obj2)."""
    n = len(obj1)
    order = np.lexsort((obj2, obj1))
    fronts: list[list[int]] = []
    front_min_o2: list[float] = []
    ranks = np.empty(n, dtype=np.int32)

    for idx in order:
        o2 = float(obj2[idx])
        placed = False
        for fi in range(len(fronts)):
            if o2 < front_min_o2[fi] - 1e-12:
                fronts[fi].append(int(idx))
                front_min_o2[fi] = o2
                ranks[idx] = fi
                placed = True
                break
        if not placed:
            ranks[idx] = len(fronts)
            fronts.append([int(idx)])
            front_min_o2.append(o2)

    return fronts, ranks


def crowding_distance(front: list[int], obj1: np.ndarray, obj2: np.ndarray) -> np.ndarray:
    """Compute NSGA-II crowding distance for indices in one Pareto front."""
    m = len(front)
    dist = np.zeros(m, dtype=np.float64)
    if m <= 2:
        dist[:] = np.inf
        return dist

    f_arr = np.array(front, dtype=np.int32)
    for obj in (obj1, obj2):
        vals = obj[f_arr]
        order = np.argsort(vals)
        dist[order[0]] = np.inf
        dist[order[-1]] = np.inf
        span = float(vals[order[-1]] - vals[order[0]])
        if span > 1e-12:
            for k in range(1, m - 1):
                dist[order[k]] += (vals[order[k + 1]] - vals[order[k - 1]]) / span
    return dist


def nsga2_select(
    obj1: np.ndarray,
    obj2: np.ndarray,
    n_select: int,
    protected_indices: list[int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Select n_select indices via NSGA-II, optionally reserving diversity-niche slots."""
    n = len(obj1)
    fronts, ranks = fast_nondominated_sort(obj1, obj2)
    crowd_all = np.zeros(n, dtype=np.float64)
    for front in fronts:
        cd = crowding_distance(front, obj1, obj2)
        for loc_i, glob_i in enumerate(front):
            crowd_all[glob_i] = cd[loc_i]

    selected: list[int] = []
    selected_set: set[int] = set()

    if protected_indices:
        for pi in protected_indices:
            if 0 <= pi < n and pi not in selected_set and len(selected) < n_select:
                selected.append(pi)
                selected_set.add(pi)

    for front in fronts:
        rem_front = [idx for idx in front if idx not in selected_set]
        if not rem_front:
            continue
        if len(selected) + len(rem_front) <= n_select:
            selected.extend(rem_front)
            selected_set.update(rem_front)
        else:
            rem = n_select - len(selected)
            cd_vals = np.array([crowd_all[idx] for idx in rem_front], dtype=np.float64)
            order = np.argsort(-cd_vals)
            for i in order[:rem]:
                idx = rem_front[int(i)]
                selected.append(idx)
                selected_set.add(idx)
            break

    return np.array(selected, dtype=np.int32), ranks, crowd_all


def compute_hypervolume_2d(
    err: np.ndarray,
    log_energy: np.ndarray,
    ref_err: float = 0.65,
    ref_log_e: float = 6.5,
) -> float:
    """Exact 2D dominated hypervolume relative to reference point (ref_err, ref_log_e)."""
    mask = (err < ref_err) & (log_energy < ref_log_e)
    if not np.any(mask):
        return 0.0
    e1 = err[mask]
    e2 = log_energy[mask]
    fronts, _ = fast_nondominated_sort(e1, e2)
    f0 = fronts[0]
    hv = 0.0
    prev_e2 = ref_log_e
    for idx in f0:
        width = ref_err - float(e1[idx])
        height = prev_e2 - float(e2[idx])
        if width > 0.0 and height > 0.0:
            hv += width * height
        prev_e2 = min(prev_e2, float(e2[idx]))
    return hv


def fast_nondominated_sort_nd(objs: np.ndarray) -> tuple[list[list[int]], np.ndarray]:
    """General M-objective Deb et al. (2002) fast non-dominated sorting (minimization on all cols).

    objs: shape (N, M). Handles 2D (Err, Energy) and 3D (Err, Energy, Delay) seamlessly.
    """
    n, m = objs.shape
    if m == 2:
        return fast_nondominated_sort(objs[:, 0], objs[:, 1])

    # Vectorized dominance matrix: dom[i, j] = True iff i dominates j
    # i dominates j iff all(objs[i] <= objs[j] + eps) and any(objs[i] < objs[j] - eps)
    eps = 1e-12
    le = np.all(objs[:, None, :] <= objs[None, :, :] + eps, axis=2)
    lt = np.any(objs[:, None, :] < objs[None, :, :] - eps, axis=2)
    dom = le & lt

    dom_count = np.sum(dom, axis=0).astype(np.int32)  # number of solutions dominating j
    fronts: list[list[int]] = []
    ranks = np.full(n, -1, dtype=np.int32)

    cur = list(np.flatnonzero(dom_count == 0))
    fi = 0
    while cur:
        # Sort front deterministically by primary objective (Error) ascending
        cur.sort(key=lambda idx: float(objs[idx, 0]))
        fronts.append([int(i) for i in cur])
        for i in cur:
            ranks[i] = fi
        next_front: list[int] = []
        for i in cur:
            dominated_by_i = np.flatnonzero(dom[i])
            for j in dominated_by_i:
                dom_count[j] -= 1
                if dom_count[j] == 0:
                    next_front.append(int(j))
        cur = next_front
        fi += 1

    # Safety fallback if numerical tie left any unassigned
    unassigned = np.flatnonzero(ranks < 0)
    if len(unassigned) > 0:
        ranks[unassigned] = fi
        fronts.append([int(i) for i in unassigned])
    return fronts, ranks


def crowding_distance_nd(front: list[int], objs: np.ndarray) -> np.ndarray:
    """Compute M-objective NSGA-II crowding distance for indices in one Pareto front."""
    k = len(front)
    dist = np.zeros(k, dtype=np.float64)
    if k <= 2:
        dist[:] = np.inf
        return dist
    f_arr = np.array(front, dtype=np.int32)
    for d in range(objs.shape[1]):
        vals = objs[f_arr, d]
        order = np.argsort(vals)
        dist[order[0]] = np.inf
        dist[order[-1]] = np.inf
        span = float(vals[order[-1]] - vals[order[0]])
        if span > 1e-12:
            for pos in range(1, k - 1):
                dist[order[pos]] += (vals[order[pos + 1]] - vals[order[pos - 1]]) / span
    return dist


def nsga2_select_nd(
    objs: np.ndarray,
    n_select: int,
    protected_indices: list[int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Select n_select indices via M-objective NSGA-II, optionally reserving diversity-niche slots."""
    n = objs.shape[0]
    fronts, ranks = fast_nondominated_sort_nd(objs)
    crowd_all = np.zeros(n, dtype=np.float64)
    for front in fronts:
        cd = crowding_distance_nd(front, objs)
        for loc_i, glob_i in enumerate(front):
            crowd_all[glob_i] = cd[loc_i]

    selected: list[int] = []
    selected_set: set[int] = set()

    if protected_indices:
        for pi in protected_indices:
            if 0 <= pi < n and pi not in selected_set and len(selected) < n_select:
                selected.append(pi)
                selected_set.add(pi)

    for front in fronts:
        rem_front = [idx for idx in front if idx not in selected_set]
        if not rem_front:
            continue
        if len(selected) + len(rem_front) <= n_select:
            selected.extend(rem_front)
            selected_set.update(rem_front)
        else:
            rem = n_select - len(selected)
            cd_vals = np.array([crowd_all[idx] for idx in rem_front], dtype=np.float64)
            order = np.argsort(-cd_vals)
            for i in order[:rem]:
                idx = rem_front[int(i)]
                selected.append(idx)
                selected_set.add(idx)
            break

    return np.array(selected, dtype=np.int32), ranks, crowd_all


def compute_hypervolume_3d(
    err: np.ndarray,
    log_energy: np.ndarray,
    log_delay: np.ndarray,
    ref_err: float = 0.65,
    ref_log_e: float = 6.5,
    ref_log_d: float = 4.5,
) -> float:
    """Exact 3D dominated hypervolume via z-slice sweep over (err, log_energy, log_delay)."""
    mask = (err < ref_err) & (log_energy < ref_log_e) & (log_delay < ref_log_d)
    if not np.any(mask):
        return 0.0
    e1 = err[mask]
    e2 = log_energy[mask]
    e3 = log_delay[mask]
    order = np.argsort(e3)
    hv = 0.0
    for idx_pos in range(len(order)):
        z_lo = float(e3[order[idx_pos]])
        z_hi = float(e3[order[idx_pos + 1]]) if idx_pos + 1 < len(order) else ref_log_d
        dz = z_hi - z_lo
        if dz <= 1e-12:
            continue
        active = order[: idx_pos + 1]
        area_2d = compute_hypervolume_2d(e1[active], e2[active], ref_err=ref_err, ref_log_e=ref_log_e)
        hv += area_2d * dz
    return hv


def _objectives_matrix(res: PopEvalResult, cfg: ParetoConfig, dead_thresh: float) -> np.ndarray:
    """Build (P, 2) or (P, 3) objective matrix: [err, log10(energy_fJ), (optional) log10(delay_ns)]."""
    err = (
        res.mean_bce
        + cfg.tail_risk_beta * res.std_bce
        + cfg.nonconv_weight * (1.0 - res.conv_rate)
    )
    log_e = np.log10(np.maximum(res.energy_fJ, 0.1))
    dead = err >= dead_thresh
    if np.any(dead):
        log_e = np.where(dead, 8.0 + err, log_e)
    if not cfg.use_delay_objective:
        return np.stack([err, log_e], axis=1)
    log_d = np.log10(np.maximum(res.delay_ns, 1.0))
    if np.any(dead):
        log_d = np.where(dead, 6.0 + err, log_d)
    return np.stack([err, log_e, log_d], axis=1)


def _objectives(res: PopEvalResult, cfg: ParetoConfig, dead_thresh: float) -> tuple[np.ndarray, np.ndarray]:
    m = _objectives_matrix(res, cfg, dead_thresh)
    return m[:, 0], m[:, 1]


def _find_ovr_specialists(res: PopEvalResult, cfg: ParetoConfig) -> list[int]:
    """Return the index of the best circuit for each class c in balanced OVR loss (+ conv penalty)."""
    C = res.ovr_loss.shape[1]
    if C <= 1:
        return []
    conv_pen = cfg.nonconv_weight * (1.0 - res.conv_rate)
    specialists: list[int] = []
    for c in range(C):
        score = res.ovr_loss[:, c] + conv_pen
        specialists.append(int(np.argmin(score)))
    return specialists


def _run_adam_es_round(
    anchors: list[tuple[BlockedGenome, float]],
    x_batch: np.ndarray,
    y_batch: np.ndarray,
    batch_fn: Callable[[np.random.Generator], tuple[np.ndarray, np.ndarray]] | None,
    tech: ProcessTech,
    cfg: ParetoConfig,
    ratiometric_inputs: bool,
    dead_thresh: float,
    rng: np.random.Generator,
) -> tuple[list[BlockedGenome], int]:
    """Run a multi-step parallel antithetic Adam-ES burst on continuous (log_W, log_L).

    Each step draws K=1 fresh random PVT corner (shared across all 2*es_pairs perturbations
    via Common Random Numbers) so each step is 4-8x cheaper than full K_eval, while Adam
    momentum (m, v) averages out both ES projection noise and PVT variation across steps!
    """
    n_pairs = cfg.es_pairs
    n_steps = max(1, cfg.es_steps)
    sigma = cfg.es_sigma
    lr = cfg.es_lr
    beta1, beta2, eps_adam = 0.70, 0.95, 1e-8

    w_lo, w_hi = np.log(tech.w_min), np.log(tech.w_max)
    l_lo, l_hi = np.log(tech.l_min), np.log(tech.l_max)

    n_anc = len(anchors)
    cur_genomes = [g.copy() for g, _ in anchors]
    alphas = [a for _, a in anchors]
    M = cur_genomes[0].layout.total_devs

    m_w = np.zeros((n_anc, M), dtype=np.float64)
    v_w = np.zeros((n_anc, M), dtype=np.float64)
    m_l = np.zeros((n_anc, M), dtype=np.float64)
    v_l = np.zeros((n_anc, M), dtype=np.float64)

    proposals: list[BlockedGenome] = []
    total_solves = 0
    stride = 2 * n_pairs

    for step in range(1, n_steps + 1):
        # Fresh random PVT corner (K=1) and optional fresh mini-batch per Adam-ES step
        x_s, y_s = batch_fn(rng) if (batch_fn is not None and step > 1) else (x_batch, y_batch)
        pvt_1 = sample_pvt(
            rng,
            n_corners=1,
            n_devices=M,
            tech=tech,
            nominal=(cfg.pvt_scale == 0.0),
            scale=cfg.pvt_scale,
        )

        pert_genomes: list[BlockedGenome] = []
        eps_w_all = np.empty((n_anc, n_pairs, M), dtype=np.float64)
        eps_l_all = np.empty((n_anc, n_pairs, M), dtype=np.float64)

        for ai, g_cur in enumerate(cur_genomes):
            act = (g_cur.active != 0) & (g_cur.d != g_cur.s)
            ew = rng.normal(0.0, 1.0, size=(n_pairs, M)) * act[None, :]
            el = rng.normal(0.0, 1.0, size=(n_pairs, M)) * act[None, :]
            eps_w_all[ai] = ew
            eps_l_all[ai] = el

            for k in range(n_pairs):
                for sgn in (1.0, -1.0):
                    cg = g_cur.copy()
                    cg.log_w = np.clip(g_cur.log_w + sgn * sigma * ew[k], w_lo, w_hi)
                    cg.log_l = np.clip(g_cur.log_l + sgn * sigma * el[k], l_lo, l_hi)
                    pert_genomes.append(cg)

        res = eval_population_fast(
            pert_genomes,
            x_s,
            y_s,
            pvt_1,
            tech=tech,
            use_wires=cfg.use_wires,
            ratiometric_inputs=ratiometric_inputs,
            logit_scale=cfg.logit_scale,
            max_iters=cfg.max_iters,
        )
        total_solves += len(pert_genomes) * len(y_s)
        err, log_e = _objectives(res, cfg, dead_thresh)

        for ai in range(n_anc):
            off = ai * stride
            f_vals = -(err[off : off + stride] + alphas[ai] * log_e[off : off + stride])
            # Centered rank shaping (OpenAI-ES standard) for outlier-proof gradient estimation
            ranks_f = np.argsort(np.argsort(f_vals)).astype(np.float64)
            shaped = (ranks_f / max(1, stride - 1)) - 0.5
            diff = shaped[0::2] - shaped[1::2]

            gw = np.mean(diff[:, None] * eps_w_all[ai], axis=0) / sigma
            gl = np.mean(diff[:, None] * eps_l_all[ai], axis=0) / sigma

            # Adam moment updates (ascent on fitness f)
            m_w[ai] = beta1 * m_w[ai] + (1.0 - beta1) * gw
            v_w[ai] = beta2 * v_w[ai] + (1.0 - beta2) * (gw * gw)
            m_l[ai] = beta1 * m_l[ai] + (1.0 - beta1) * gl
            v_l[ai] = beta2 * v_l[ai] + (1.0 - beta2) * (gl * gl)

            mw_hat = m_w[ai] / (1.0 - beta1**step)
            vw_hat = v_w[ai] / (1.0 - beta2**step)
            ml_hat = m_l[ai] / (1.0 - beta1**step)
            vl_hat = v_l[ai] / (1.0 - beta2**step)

            cur_genomes[ai].log_w = np.clip(
                cur_genomes[ai].log_w + lr * mw_hat / (np.sqrt(vw_hat) + eps_adam),
                w_lo,
                w_hi,
            )
            cur_genomes[ai].log_l = np.clip(
                cur_genomes[ai].log_l + lr * ml_hat / (np.sqrt(vl_hat) + eps_adam),
                l_lo,
                l_hi,
            )

            # On final step, propose the Adam-ES trajectory endpoint AND best perturbed sample
            if step == n_steps:
                proposals.append(cur_genomes[ai].copy())
                best_loc = int(np.argmax(f_vals))
                proposals.append(pert_genomes[off + best_loc])

    return proposals, total_solves


@dataclass
class ParetoRunResult:
    layout: FabricLayout
    population: list[BlockedGenome]
    pop_eval: PopEvalResult
    pareto_indices: list[int]
    best_acc_idx: int
    wall_time_s: float
    total_dc_solves: int
    filtered_struct: int
    filtered_screen: int
    history: list[dict[str, float]] = field(default_factory=list)


def _slice_pop_eval(res: PopEvalResult, sel: np.ndarray) -> PopEvalResult:
    return PopEvalResult(
        mean_bce=res.mean_bce[sel],
        std_bce=res.std_bce[sel],
        acc=res.acc[sel],
        worst_acc=res.worst_acc[sel],
        conv_rate=res.conv_rate[sel],
        energy_fJ=res.energy_fJ[sel],
        power_uW=res.power_uW[sel],
        delay_ns=res.delay_ns[sel],
        wire_um=res.wire_um[sel],
        area_um2=res.area_um2[sel],
        n_active=res.n_active[sel],
        ovr_loss=res.ovr_loss[sel],
    )


def run_pareto_evolution(
    task: TaskData,
    layout: FabricLayout,
    cfg: ParetoConfig = ParetoConfig(),
    tech: ProcessTech = ProcessTech(),
    batch_fn: Callable[[np.random.Generator], tuple[np.ndarray, np.ndarray]] | None = None,
    init_pop: list[BlockedGenome] | None = None,
    verbose: bool = True,
) -> ParetoRunResult:
    """Run 3D (Error, Energy, Delay) NSGA-II + OVR Diversity Niches + Multi-Step Adam-ES via C+OpenMP."""
    rng = np.random.default_rng(cfg.seed)
    t_start = time.perf_counter()

    filtered_struct = 0
    filtered_screen = 0
    total_dc_solves = 0
    dead_thresh = dead_error_threshold(task.n_out)
    ref_log_e = 6.5
    ref_log_d = 4.5
    use_ovr = cfg.use_ovr_diversity and task.n_out > 1

    # Initialize population (either seeded for Hybrid mode or random structurally valid)
    pop: list[BlockedGenome] = []
    if init_pop:
        for g in init_pop[: cfg.pop_size]:
            pop.append(g.copy())
        while len(pop) < cfg.pop_size:
            base = init_pop[int(rng.integers(0, len(init_pop)))]
            c = mutate_blocked_genome(
                base,
                rng,
                tech=tech,
                geom_sigma=cfg.geom_sigma * 0.6,
                topo_rate=0.5,
                max_topo_edits=2,
            )
            pop.append(c)
    else:
        for _ in range(cfg.pop_size):
            g = None
            for _att in range(40):
                cand = BlockedGenome.random(layout, rng, tech=tech)
                if cand.has_signal_path(require_all_inputs=task.require_all_inputs):
                    g = cand
                    break
                filtered_struct += 1
            pop.append(g if g is not None else cand)

    x_init, y_init = batch_fn(rng) if batch_fn is not None else (task.x_train, task.y_train)
    pvt_init = sample_pvt(
        rng,
        n_corners=cfg.k_eval,
        n_devices=layout.total_devs,
        tech=tech,
        nominal=(cfg.pvt_scale == 0.0),
        scale=cfg.pvt_scale,
    )
    pop_res = eval_population_fast(
        pop,
        x_init,
        y_init,
        pvt_init,
        tech=tech,
        use_wires=cfg.use_wires,
        ratiometric_inputs=task.ratiometric_inputs,
        logit_scale=cfg.logit_scale,
        max_iters=cfg.max_iters,
    )
    total_dc_solves += len(pop) * cfg.k_eval * len(y_init)

    objs = _objectives_matrix(pop_res, cfg, dead_thresh)
    _, ranks, crowd = nsga2_select_nd(objs, cfg.pop_size)
    ovr_specialists = _find_ovr_specialists(pop_res, cfg) if use_ovr else []

    history: list[dict[str, float]] = []

    for gen in range(1, cfg.n_generations + 1):
        progress = gen / max(1, cfg.n_generations)
        cur_sigma = cfg.geom_sigma * (0.35 + 0.65 * (1.0 - progress))
        cur_max_edits = max(1, int(round(cfg.max_topo_edits * (1.0 - 0.5 * progress))))

        x_cur, y_cur = batch_fn(rng) if batch_fn is not None else (task.x_train, task.y_train)
        B_cur = len(y_cur)

        def pick_parent_idx() -> int:
            i = int(rng.integers(0, len(pop)))
            j = int(rng.integers(0, len(pop)))
            if ranks[i] < ranks[j]:
                return i
            if ranks[j] < ranks[i]:
                return j
            return i if crowd[i] >= crowd[j] else j

        offspring: list[BlockedGenome] = []
        for _ in range(cfg.pop_size):
            cand = None
            for _att in range(12):
                p1_idx = pick_parent_idx()
                p1 = pop[p1_idx]
                tgt_cls: int | None = None

                if use_ovr:
                    # Pick a weak class for p1 proportional to its per-class OVR loss
                    w_ovr = np.maximum(pop_res.ovr_loss[p1_idx], 1e-4)
                    probs_c = w_ovr / np.sum(w_ovr)
                    weak_c = int(rng.choice(task.n_out, p=probs_c))
                    if rng.random() < cfg.target_weak_class_prob:
                        tgt_cls = weak_c

                    # Specialist grafting: pull weak_c's subcircuit from the current OVR specialist
                    if rng.random() < cfg.ovr_graft_prob and len(ovr_specialists) == task.n_out:
                        spec_idx = ovr_specialists[weak_c]
                        if spec_idx != p1_idx:
                            base = graft_class_specialist(p1, pop[spec_idx], weak_c, rng)
                        else:
                            base = p1
                    elif rng.random() < cfg.crossover_prob:
                        p2 = pop[pick_parent_idx()]
                        base = crossover_blocked_genomes(p1, p2, rng)
                    else:
                        base = p1
                else:
                    if rng.random() < cfg.crossover_prob:
                        p2 = pop[pick_parent_idx()]
                        base = crossover_blocked_genomes(p1, p2, rng)
                    else:
                        base = p1

                c = mutate_blocked_genome(
                    base,
                    rng,
                    tech=tech,
                    geom_sigma=cur_sigma,
                    topo_rate=cfg.topo_rate,
                    max_topo_edits=cur_max_edits,
                    target_class=tgt_cls,
                )
                if c.has_signal_path(require_all_inputs=task.require_all_inputs):
                    cand = c
                    break
                filtered_struct += 1
            offspring.append(cand if cand is not None else pop[pick_parent_idx()].copy())

        pvt_full = sample_pvt(
            rng,
            n_corners=cfg.k_eval,
            n_devices=layout.total_devs,
            tech=tech,
            nominal=(cfg.pvt_scale == 0.0),
            scale=cfg.pvt_scale,
        )

        # Multi-fidelity Pareto + OVR-specialist screening on k_screen corners
        if cfg.k_screen < cfg.k_eval and cfg.screen_keep_frac < 1.0:
            pvt_scr = PVTSample(
                temp_k=pvt_full.temp_k[: cfg.k_screen],
                vdd=pvt_full.vdd[: cfg.k_screen],
                ut=pvt_full.ut[: cfg.k_screen],
                dvth_global_n=pvt_full.dvth_global_n[: cfg.k_screen],
                dvth_global_p=pvt_full.dvth_global_p[: cfg.k_screen],
                dbeta_global_n=pvt_full.dbeta_global_n[: cfg.k_screen],
                dbeta_global_p=pvt_full.dbeta_global_p[: cfg.k_screen],
                z_vth_local=pvt_full.z_vth_local[: cfg.k_screen],
                z_beta_local=pvt_full.z_beta_local[: cfg.k_screen],
                rho_wire=pvt_full.rho_wire[: cfg.k_screen] if pvt_full.rho_wire is not None else None,
                cap_wire_mult=pvt_full.cap_wire_mult[: cfg.k_screen] if pvt_full.cap_wire_mult is not None else None,
            )
            scr_res = eval_population_fast(
                offspring,
                x_cur,
                y_cur,
                pvt_scr,
                tech=tech,
                use_wires=cfg.use_wires,
                ratiometric_inputs=task.ratiometric_inputs,
                logit_scale=cfg.logit_scale,
                max_iters=cfg.max_iters,
            )
            total_dc_solves += len(offspring) * cfg.k_screen * B_cur
            s_objs = _objectives_matrix(scr_res, cfg, dead_thresh)
            scr_specs = _find_ovr_specialists(scr_res, cfg) if use_ovr else None
            n_keep = max(16, int(round(len(offspring) * cfg.screen_keep_frac)))
            keep_idx, _, _ = nsga2_select_nd(s_objs, n_keep, protected_indices=scr_specs)
            promoted = [offspring[int(i)] for i in keep_idx]
            filtered_screen += len(offspring) - len(promoted)
        else:
            promoted = offspring

        # Periodic Multi-Step Parallel Adam-ES over continuous (log_W, log_L) on Pareto anchors!
        es_proposals: list[BlockedGenome] = []
        if cfg.es_every > 0 and (gen % cfg.es_every == 0):
            cur_fronts, _ = fast_nondominated_sort_nd(objs)
            f0 = cur_fronts[0]
            anchors: list[tuple[BlockedGenome, float]] = [(pop[f0[0]], 0.0)]
            if cfg.es_n_anchors >= 2 and len(f0) >= 2:
                anchors.append((pop[f0[len(f0) // 2]], 0.05))
            if cfg.es_n_anchors >= 3 and len(f0) >= 3:
                anchors.append((pop[f0[min(len(f0) - 1, (3 * len(f0)) // 4)]], 0.12))
            es_proposals, es_solves = _run_adam_es_round(
                anchors,
                x_cur,
                y_cur,
                batch_fn,
                tech,
                cfg,
                task.ratiometric_inputs,
                dead_thresh,
                rng,
            )
            total_dc_solves += es_solves

        # Evaluate ALL parents + promoted offspring + Adam-ES proposals on the same CRN (batch, PVT)
        merged = pop + promoted + es_proposals
        merged_res = eval_population_fast(
            merged,
            x_cur,
            y_cur,
            pvt_full,
            tech=tech,
            use_wires=cfg.use_wires,
            ratiometric_inputs=task.ratiometric_inputs,
            logit_scale=cfg.logit_scale,
            max_iters=cfg.max_iters,
        )
        total_dc_solves += len(merged) * cfg.k_eval * B_cur

        m_objs = _objectives_matrix(merged_res, cfg, dead_thresh)
        # Protect up to C per-class OVR specialists as diversity stepping stones (not required!)
        m_specs = _find_ovr_specialists(merged_res, cfg) if use_ovr else None
        sel, _, _ = nsga2_select_nd(m_objs, cfg.pop_size, protected_indices=m_specs)

        pop = [merged[int(i)] for i in sel]
        pop_res = _slice_pop_eval(merged_res, sel)
        objs = _objectives_matrix(pop_res, cfg, dead_thresh)
        fronts, ranks = fast_nondominated_sort_nd(objs)
        crowd = np.zeros(len(pop), dtype=np.float64)
        for front in fronts:
            cd = crowding_distance_nd(front, objs)
            for loc_i, glob_i in enumerate(front):
                crowd[glob_i] = cd[loc_i]
        ovr_specialists = _find_ovr_specialists(pop_res, cfg) if use_ovr else []

        err = objs[:, 0]
        log_e = objs[:, 1]
        best_i = int(np.argmin(err))
        if cfg.use_delay_objective:
            hv = compute_hypervolume_3d(
                err, log_e, objs[:, 2], ref_err=dead_thresh, ref_log_e=ref_log_e, ref_log_d=ref_log_d
            )
        else:
            hv = compute_hypervolume_2d(err, log_e, ref_err=dead_thresh, ref_log_e=ref_log_e)
        elapsed = time.perf_counter() - t_start
        best_ovr_mean = (
            float(np.mean(np.min(pop_res.ovr_loss, axis=0))) if use_ovr else 0.0
        )

        row = {
            "gen": float(gen),
            "best_err": float(err[best_i]),
            "best_bce": float(pop_res.mean_bce[best_i]),
            "best_acc": float(pop_res.acc[best_i]),
            "best_worst_acc": float(pop_res.worst_acc[best_i]),
            "best_energy_fJ": float(pop_res.energy_fJ[best_i]),
            "best_delay_ns": float(pop_res.delay_ns[best_i]),
            "best_ovr_mean": best_ovr_mean,
            "front_size": float(len(fronts[0])),
            "hv": hv,
            "elapsed_s": elapsed,
        }
        history.append(row)

        if verbose and (gen == 1 or gen % cfg.log_every == 0 or gen == cfg.n_generations):
            ovr_str = f" ovr={best_ovr_mean:.3f}" if use_ovr else ""
            hv_lbl = "HV3D" if cfg.use_delay_objective else "HV2D"
            print(
                f"gen {gen:4d}/{cfg.n_generations} | "
                f"best_err={err[best_i]:.4f} (ce={pop_res.mean_bce[best_i]:.4f}±{pop_res.std_bce[best_i]:.3f}) "
                f"acc={100*pop_res.acc[best_i]:5.1f}% (worst={100*pop_res.worst_acc[best_i]:5.1f}%) "
                f"E={pop_res.energy_fJ[best_i]:8.1f}fJ D={pop_res.delay_ns[best_i]:5.1f}ns{ovr_str} | "
                f"F0={len(fronts[0]):2d} {hv_lbl}={hv:.3f} | t={elapsed:.1f}s",
                flush=True,
            )

    objs = _objectives_matrix(pop_res, cfg, dead_thresh)
    fronts, _ = fast_nondominated_sort_nd(objs)
    return ParetoRunResult(
        layout=layout,
        population=pop,
        pop_eval=pop_res,
        pareto_indices=fronts[0],
        best_acc_idx=int(np.argmin(objs[:, 0])),
        wall_time_s=time.perf_counter() - t_start,
        total_dc_solves=total_dc_solves,
        filtered_struct=filtered_struct,
        filtered_screen=filtered_screen,
        history=history,
    )
