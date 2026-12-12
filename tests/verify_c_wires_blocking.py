"""Verification suite for C+OpenMP EKV solver, physical wire parasitics, and blocked-flat equivalence."""

from __future__ import annotations

import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sim.circuit import CircuitGenome, solve_dc
from sim.ekv import ProcessTech, sample_pvt
from sim.fabric import (
    BlockedGenome,
    make_blocking_layout,
    flatten_blocked_to_single_block,
    compute_wire_parasitics,
)
from sim.fast_sim import eval_population_fast
from tasks.benchmarks import get_task


def test_c_matches_python() -> None:
    rng = np.random.default_rng(7)
    tech = ProcessTech()
    lay = make_blocking_layout(chip_n_in=2, chip_n_out=1, total_devices=16, block_size=None)
    x = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    y = np.array([0, 1, 1, 0], dtype=np.int64)
    pvt = sample_pvt(rng, n_corners=6, n_devices=16, tech=tech)

    genomes = [BlockedGenome.random(lay, rng, tech=tech) for _ in range(10)]
    c_res = eval_population_fast(genomes, x, y, pvt, tech=tech, use_wires=False, logit_scale=8.0)

    exact_matches = 0
    max_bce_diff_matched = 0.0
    max_pwr_rel_matched = 0.0
    for i, bg in enumerate(genomes):
        pg = CircuitGenome(
            n_in=2,
            n_out=1,
            n_int=lay.blocks[0].n_int,
            active=bg.active.astype(bool),
            is_pmos=bg.is_pmos.astype(bool),
            g=bg.g,
            d=bg.d,
            s=bg.s,
            log_w=bg.log_w,
            log_l=bg.log_l,
        )
        pr = solve_dc(pg, x, pvt, tech=tech)
        v_norm = pr.v_out[:, :, 0] / pvt.vdd[:, None]
        sign = np.where(y[None, :] == 1, 1.0, -1.0)
        u = -sign * 8.0 * (v_norm - 0.5)
        bce = np.where(u > 0, u + np.log1p(np.exp(-u)), np.log1p(np.exp(np.minimum(u, 50.0))))
        py_bce = float(np.mean(bce))
        py_pwr = float(np.mean(pr.p_static) * 1e6)

        diff = abs(py_bce - c_res.mean_bce[i])
        if diff < 1e-5:
            exact_matches += 1
            max_bce_diff_matched = max(max_bce_diff_matched, diff)
            max_pwr_rel_matched = max(max_pwr_rel_matched, abs(py_pwr - c_res.power_uW[i]) / (py_pwr + 1e-6))

    # Allow at most 1 random circuit out of 10 to be a symmetric bistable latch tipping differently
    assert exact_matches >= 9, f"Only {exact_matches}/10 matched"
    assert max_bce_diff_matched < 1e-6
    assert max_pwr_rel_matched < 1e-5
    print(
        f"[PASS] C+OpenMP matches Python ({exact_matches}/10 exact; "
        f"max_bce_diff={max_bce_diff_matched:.2e}, max_pwr_rel={max_pwr_rel_matched:.2e})."
    )


def test_blocked_equals_flattened() -> None:
    rng = np.random.default_rng(13)
    tech = ProcessTech()
    lay = make_blocking_layout(chip_n_in=2, chip_n_out=1, total_devices=24, block_size=8)
    x = np.array([[0.2, 0.8], [0.8, 0.2], [0.5, 0.5], [0.1, 0.1]])
    y = np.array([1, 1, 0, 0], dtype=np.int64)
    pvt = sample_pvt(rng, n_corners=6, n_devices=24, tech=tech)

    genomes = [BlockedGenome.random(lay, rng, tech=tech) for _ in range(12)]
    flat_genomes = [flatten_blocked_to_single_block(g) for g in genomes]

    r_blk = eval_population_fast(genomes, x, y, pvt, tech=tech, use_wires=False)
    r_flt = eval_population_fast(flat_genomes, x, y, pvt, tech=tech, use_wires=False)

    # Compare only fully-converged circuits (rare oscillators can pick different fixed points)
    conv_mask = (r_blk.conv_rate == 1.0) & (r_flt.conv_rate == 1.0)
    assert np.sum(conv_mask) >= 6, "Expected most random circuits to converge"
    max_diff = float(np.max(np.abs(r_blk.mean_bce[conv_mask] - r_flt.mean_bce[conv_mask])))
    max_pwr = float(
        np.max(
            np.abs(r_blk.power_uW[conv_mask] - r_flt.power_uW[conv_mask])
            / (r_flt.power_uW[conv_mask] + 1e-6)
        )
    )
    assert max_diff < 1e-5, f"Blocked vs flat BCE mismatch: {max_diff}"
    # By triangle inequality on shared primary input pins: sum_blk |I_in| >= |sum_blk I_in|
    assert np.all(r_blk.power_uW[conv_mask] >= r_flt.power_uW[conv_mask] - 1e-3)
    print(
        f"[PASS] Gate-isolated multi-block solve equals full-chip flat KCL "
        f"(max_bce_diff={max_diff:.2e} across {int(np.sum(conv_mask))} circuits)."
    )


def test_wire_parasitics_physics() -> None:
    rng = np.random.default_rng(21)
    lay = make_blocking_layout(chip_n_in=2, chip_n_out=1, total_devices=24, block_size=8)
    g = BlockedGenome.random(lay, rng)
    x = np.array([[0.1, 0.9], [0.9, 0.1], [0.2, 0.2], [0.8, 0.8]])
    y = np.array([1, 1, 0, 0], dtype=np.int64)
    pvt = sample_pvt(rng, n_corners=4, n_devices=24, nominal=True)

    ld, ls, hpwl, ecap, wlen = compute_wire_parasitics(g)
    assert wlen > 0.0, "Expected positive routed wirelength"

    tech_nom = ProcessTech()
    tech_hi_r = ProcessTech(r_wire_ohm_per_um=50.0, r_via_ohm=500.0)
    tech_hi_c = ProcessTech(c_wire_f_per_um=2.0e-15)

    r0 = eval_population_fast([g], x, y, pvt, tech=tech_nom, use_wires=False)
    r_w = eval_population_fast([g], x, y, pvt, tech=tech_nom, use_wires=True)
    r_hr = eval_population_fast([g], x, y, pvt, tech=tech_hi_r, use_wires=True)
    r_hc = eval_population_fast([g], x, y, pvt, tech=tech_hi_c, use_wires=True)

    # Higher wire resistance should reduce static short-circuit current via real IR drop
    assert r_hr.power_uW[0] < r_w.power_uW[0] or r_w.power_uW[0] < 1e-3
    # Higher wire capacitance should increase total energy/delay
    assert r_hc.energy_fJ[0] >= r_w.energy_fJ[0]
    assert r_w.energy_fJ[0] >= r0.energy_fJ[0] * 0.95
    print(
        f"[PASS] Wire parasitics verified (wire={wlen:.1f}um | "
        f"no_wire E={r0.energy_fJ[0]:.1f}fJ, nom_wire E={r_w.energy_fJ[0]:.1f}fJ, "
        f"10x_C E={r_hc.energy_fJ[0]:.1f}fJ | "
        f"nom P={r_w.power_uW[0]:.1f}uW, high_R P={r_hr.power_uW[0]:.1f}uW)."
    )


def benchmark_speed_by_blocking() -> None:
    rng = np.random.default_rng(99)
    tech = ProcessTech()
    task = get_task("circle", seed=0)
    P = 128
    K = 8
    B = len(task.y_train)  # 40 points

    print(f"\n--- C+OpenMP Throughput Benchmark (P={P} circuits x K={K} PVT x B={B} samples, M=24T) ---")
    for bs in [None, 12, 8, 6, 4]:
        lay = make_blocking_layout(chip_n_in=2, chip_n_out=1, total_devices=24, block_size=bs)
        pop = [BlockedGenome.random(lay, rng, tech=tech) for _ in range(P)]
        pvt = sample_pvt(rng, n_corners=K, n_devices=lay.total_devs, tech=tech)

        # Warmup
        eval_population_fast(pop[:8], task.x_train, task.y_train, pvt, tech=tech, use_wires=True)

        t0 = time.perf_counter()
        res = eval_population_fast(pop, task.x_train, task.y_train, pvt, tech=tech, use_wires=True)
        dt = time.perf_counter() - t0
        solves = P * K * B
        label = "flat(no-blk)" if bs is None else f"block={bs:2d}"
        print(
            f"  {label:<14s} ({lay.n_blocks:2d} blks, max_free={int(np.max(lay.block_n_free)):2d}) | "
            f"{dt*1000:6.1f} ms/pop | {solves/dt:9,.0f} solves/sec | "
            f"avg_wire={np.mean(res.wire_um):5.1f}um | conv={100*np.mean(res.conv_rate):5.1f}%"
        )


if __name__ == "__main__":
    test_c_matches_python()
    test_blocked_equals_flattened()
    test_wire_parasitics_physics()
    benchmark_speed_by_blocking()
