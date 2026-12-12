"""High-SNR Parallel Antithetic Adam-ES + Iterative Mask Pruning for CMOS Transistor Arrays.

Trains continuous mask-level geometries (log_W, log_L) directly under stochastic Monte Carlo
PVT variation and physical 2D wire parasitics, then sweeps mask sparsity via conductance-ratio
pruning (deleting weak MOSFETs from the mask) + recovery to map the Energy-Performance Pareto front.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Callable
import numpy as np

from sim.ekv import ProcessTech, sample_pvt
from sim.fabric import BlockedGenome
from sim.fast_sim import PopEvalResult, eval_population_fast


@dataclass
class AdamESConfig:
    n_steps: int = 200
    n_pairs: int = 48            # Antithetic +/- pairs per step (96 evals/step in parallel OpenMP)
    k_pvt: int = 2               # Fresh random PVT corners per ES step (shared via CRN across pairs)
    sigma: float = 0.16          # Perturbation std in log(W), log(L)
    lr: float = 0.08             # Adam learning rate
    beta1: float = 0.90
    beta2: float = 0.99
    logit_scale: float = 4.0
    tail_risk_beta: float = 0.35
    energy_weight: float = 0.0   # Weight on log10(energy_fJ) during ES (sweepable for Pareto!)
    use_wires: bool = True
    pvt_scale: float = 1.0
    max_iters: int = 25          # 1-node monotone KCL converges in 4-8 iters
    seed: int = 0
    log_every: int = 25


@dataclass
class AdamESResult:
    genome: BlockedGenome
    history: list[dict[str, float]] = field(default_factory=list)
    wall_time_s: float = 0.0
    total_dc_solves: int = 0


def train_adam_es(
    init_genome: BlockedGenome,
    batch_fn: Callable[[np.random.Generator], tuple[np.ndarray, np.ndarray]],
    cfg: AdamESConfig = AdamESConfig(),
    tech: ProcessTech = ProcessTech(),
    ratiometric_inputs: bool = True,
    verbose: bool = True,
) -> AdamESResult:
    """Train continuous (log_W, log_L) of active MOSFETs via parallel antithetic Adam-ES."""
    rng = np.random.default_rng(cfg.seed)
    t_start = time.perf_counter()

    g = init_genome.copy()
    M = g.layout.total_devs
    act = (g.active != 0) & (g.d != g.s)

    w_lo, w_hi = np.log(tech.w_min), np.log(tech.w_max)
    l_lo, l_hi = np.log(tech.l_min), np.log(tech.l_max)

    m_w = np.zeros(M, dtype=np.float64)
    v_w = np.zeros(M, dtype=np.float64)
    m_l = np.zeros(M, dtype=np.float64)
    v_l = np.zeros(M, dtype=np.float64)
    eps_adam = 1e-8

    history: list[dict[str, float]] = []
    total_solves = 0
    stride = 2 * cfg.n_pairs

    for step in range(1, cfg.n_steps + 1):
        # Cosine-like gentle decay on sigma and lr in second half
        prog = step / max(1, cfg.n_steps)
        cur_sigma = cfg.sigma * (0.45 + 0.55 * (1.0 - prog))
        cur_lr = cfg.lr * (0.30 + 0.70 * (1.0 - prog))

        x_b, y_b = batch_fn(rng)
        B = len(y_b)
        pvt = sample_pvt(
            rng,
            n_corners=cfg.k_pvt,
            n_devices=M,
            tech=tech,
            nominal=(cfg.pvt_scale == 0.0),
            scale=cfg.pvt_scale,
        )

        # Generate N antithetic Gaussian perturbations over active devices
        eps_w = rng.normal(0.0, 1.0, size=(cfg.n_pairs, M)) * act[None, :]
        eps_l = rng.normal(0.0, 1.0, size=(cfg.n_pairs, M)) * act[None, :]

        # Also evaluate unperturbed center g as index 0 so we log exact progress!
        pop_step: list[BlockedGenome] = [g]
        for k in range(cfg.n_pairs):
            for sgn in (1.0, -1.0):
                cg = g.copy()
                cg.log_w = np.clip(g.log_w + sgn * cur_sigma * eps_w[k], w_lo, w_hi)
                cg.log_l = np.clip(g.log_l + sgn * cur_sigma * eps_l[k], l_lo, l_hi)
                pop_step.append(cg)

        res = eval_population_fast(
            pop_step,
            x_b,
            y_b,
            pvt,
            tech=tech,
            use_wires=cfg.use_wires,
            ratiometric_inputs=ratiometric_inputs,
            logit_scale=cfg.logit_scale,
            max_iters=cfg.max_iters,
        )
        total_solves += len(pop_step) * cfg.k_pvt * B

        # Scalarized objective for ES ascent (negative loss)
        err = (
            res.mean_bce
            + cfg.tail_risk_beta * res.std_bce
            + 5.0 * (1.0 - res.conv_rate)
        )
        log_e = np.log10(np.maximum(res.energy_fJ, 0.1))
        obj = err + cfg.energy_weight * log_e

        # Center metrics (index 0)
        c_ce = float(res.mean_bce[0])
        c_std = float(res.std_bce[0])
        c_acc = float(res.acc[0])
        c_worst = float(res.worst_acc[0])
        c_e = float(res.energy_fJ[0])
        c_p = float(res.power_uW[0])
        c_d = float(res.delay_ns[0])

        # Perturbed fitnesses (indices 1..2*n_pairs)
        f_vals = -obj[1:]
        # Centered rank shaping (OpenAI-ES) for outlier robustness across PVT
        ranks_f = np.argsort(np.argsort(f_vals)).astype(np.float64)
        shaped = (ranks_f / max(1, stride - 1)) - 0.5
        diff = shaped[0::2] - shaped[1::2]

        gw = np.mean(diff[:, None] * eps_w, axis=0) / cur_sigma
        gl = np.mean(diff[:, None] * eps_l, axis=0) / cur_sigma

        # Adam moment updates
        m_w = cfg.beta1 * m_w + (1.0 - cfg.beta1) * gw
        v_w = cfg.beta2 * v_w + (1.0 - cfg.beta2) * (gw * gw)
        m_l = cfg.beta1 * m_l + (1.0 - cfg.beta1) * gl
        v_l = cfg.beta2 * v_l + (1.0 - cfg.beta2) * (gl * gl)

        mw_hat = m_w / (1.0 - cfg.beta1**step)
        vw_hat = v_w / (1.0 - cfg.beta2**step)
        ml_hat = m_l / (1.0 - cfg.beta1**step)
        vl_hat = v_l / (1.0 - cfg.beta2**step)

        g.log_w = np.clip(g.log_w + cur_lr * mw_hat / (np.sqrt(vw_hat) + eps_adam), w_lo, w_hi)
        g.log_l = np.clip(g.log_l + cur_lr * ml_hat / (np.sqrt(vl_hat) + eps_adam), l_lo, l_hi)

        elapsed = time.perf_counter() - t_start
        row = {
            "step": float(step),
            "ce": c_ce,
            "std_ce": c_std,
            "acc": c_acc,
            "worst_acc": c_worst,
            "energy_fJ": c_e,
            "power_uW": c_p,
            "delay_ns": c_d,
            "n_active": float(g.n_active),
            "elapsed_s": elapsed,
        }
        history.append(row)

        if verbose and (step == 1 or step % cfg.log_every == 0 or step == cfg.n_steps):
            print(
                f"  step {step:4d}/{cfg.n_steps} | ce={c_ce:.4f}±{c_std:.3f} | "
                f"acc={100*c_acc:5.1f}% (worst={100*c_worst:5.1f}%) | "
                f"E={c_e:8.1f}fJ P={c_p:6.1f}uW D={c_d:5.1f}ns | "
                f"act={g.n_active:4d} | t={elapsed:.1f}s",
                flush=True,
            )

    return AdamESResult(
        genome=g,
        history=history,
        wall_time_s=time.perf_counter() - t_start,
        total_dc_solves=total_solves,
    )


def prune_transconductance_mask(
    genome: BlockedGenome,
    keep_synapse_frac: float,
    tech: ProcessTech = ProcessTech(),
) -> BlockedGenome:
    """Prune the weakest synapse MOSFETs (lowest normalized drive strength W/L * kp) from the mask.

    Never prunes 2T input/hidden inverter blocks (n_dev == 2) or the 2 bias devices at the end of
    each transconductance neuron block. Physically deletes pruned MOSFETs (`active = 0`), removing
    their gate cap, junction cap, wire stub, and static leakage!
    """
    pruned = genome.copy()
    lay = pruned.layout

    # Collect all currently-active prunable synapse indices + their physical conductance score
    cand_indices: list[int] = []
    cand_scores: list[float] = []

    w = np.exp(pruned.log_w)
    l = np.exp(pruned.log_l)

    for bi, b in enumerate(lay.blocks):
        if b.n_dev <= 4:
            continue  # Protect 2T inverters
        doff = int(lay.block_dev_off[bi])
        # Last 2 devices of a transconductance block are bias PMOS/NMOS; synapses are 0..b.n_dev-3
        for m_loc in range(b.n_dev - 2):
            m = doff + m_loc
            if pruned.active[m]:
                kp = tech.kp_p if pruned.is_pmos[m] else tech.kp_n
                score = kp * (w[m] / l[m])
                cand_indices.append(m)
                cand_scores.append(float(score))

    if not cand_indices:
        return pruned

    n_total_syn = sum(max(0, b.n_dev - 2) for b in lay.blocks if b.n_dev > 4)
    target_keep = max(lay.chip_n_out * 4, int(round(n_total_syn * keep_synapse_frac)))
    if len(cand_indices) <= target_keep:
        return pruned

    order = np.argsort(cand_scores)  # ascending: weakest first
    n_drop = len(cand_indices) - target_keep
    for i in range(n_drop):
        pruned.active[cand_indices[int(order[i])]] = 0

    return pruned
