"""Sanity checks for EKV MOSFET physics, analytical Jacobian, and DC KCL solver."""

from __future__ import annotations

import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sim.ekv import (
    ProcessTech,
    sample_pvt,
    compute_effective_device_params,
    ekv_currents_and_derivs,
)
from sim.circuit import CircuitGenome, solve_dc
from sim.inspect import evaluate_pvt_robustness


def test_ekv_derivatives() -> None:
    rng = np.random.default_rng(0)
    tech = ProcessTech()
    K, M = 10, 8
    is_pmos = np.array([False, True] * 4)
    w = rng.uniform(0.3, 5.0, size=M)
    l = rng.uniform(0.18, 2.0, size=M)
    pvt = sample_pvt(rng, K, M, tech=tech)
    eff = compute_effective_device_params(is_pmos, w, l, pvt, tech)

    # Test across subthreshold, linear, saturation, and reversed D/S
    vg = rng.uniform(0.0, 1.8, size=(K, M))
    vd = rng.uniform(0.0, 1.8, size=(K, M))
    vs = rng.uniform(0.0, 1.8, size=(K, M))

    ids, dg, dd, ds = ekv_currents_and_derivs(vg, vd, vs, eff)

    eps = 1e-6
    for name, idx, anal in [("dVg", 0, dg), ("dVd", 1, dd), ("dVs", 2, ds)]:
        args_p = [vg.copy(), vd.copy(), vs.copy()]
        args_m = [vg.copy(), vd.copy(), vs.copy()]
        args_p[idx] += eps
        args_m[idx] -= eps
        ip = ekv_currents_and_derivs(*args_p, eff)[0]
        im = ekv_currents_and_derivs(*args_m, eff)[0]
        num = (ip - im) / (2 * eps)
        rel_err = np.max(np.abs(anal - num) / (np.abs(num) + 1e-12))
        assert rel_err < 1e-4, f"{name} mismatch: max rel_err={rel_err}"
    print("[PASS] EKV analytical derivatives match finite differences (<1e-4 rel err).")


def test_cmos_inverter() -> None:
    # Nodes: 0=GND, 1=VDD, 2=IN0, 3=OUT0
    genome = CircuitGenome(
        n_in=1,
        n_out=1,
        n_int=0,
        active=np.array([True, True]),
        is_pmos=np.array([True, False]),
        g=np.array([2, 2], dtype=np.int32),
        d=np.array([3, 3], dtype=np.int32),
        s=np.array([1, 0], dtype=np.int32),
        log_w=np.log(np.array([2.0, 1.0])),
        log_l=np.log(np.array([0.18, 0.18])),
    )
    assert genome.has_signal_path(require_all_inputs=True)
    x = np.array([[0.0], [1.0]])
    y = np.array([1, 0])
    stats = evaluate_pvt_robustness(genome, x, y, n_corners=200)
    print(f"[PASS] CMOS Inverter (200 PVT corners): {stats}")
    assert stats["perfect_corner_yield"] == 1.0
    assert stats["conv_rate"] == 1.0
    assert stats["mean_power_uW"] < 1.0  # Static leakage should be tiny


def test_reference_cmos_xor() -> None:
    # Standard 12-transistor static CMOS XOR:
    # Nodes: 0=GND, 1=VDD, 2=A, 3=B, 4=nA, 5=nB, 6=PU_L, 7=PU_R, 8=PD_L, 9=PD_R, 10=OUT
    # OUT = (A & ~B) | (~A & B)
    # Pull-up (PMOS, conducts when OUT=1):
    #   Branch 1: A=0, B=1 -> PMOS(g=A, VDD->PU_L), PMOS(g=nB, PU_L->OUT)
    #   Branch 2: A=1, B=0 -> PMOS(g=nA, VDD->PU_R), PMOS(g=B, PU_R->OUT)
    # Pull-down (NMOS, conducts when OUT=0):
    #   Branch 1: A=0, B=0 -> NMOS(g=nA, OUT->PD_L), NMOS(g=nB, PD_L->GND)
    #   Branch 2: A=1, B=1 -> NMOS(g=A, OUT->PD_R), NMOS(g=B, PD_R->GND)
    devs = [
        # Inv A -> nA (4)
        (True,  2, 4, 1, 2.0, 0.18),
        (False, 2, 4, 0, 1.0, 0.18),
        # Inv B -> nB (5)
        (True,  3, 5, 1, 2.0, 0.18),
        (False, 3, 5, 0, 1.0, 0.18),
        # Pull-up branch 1 (A=0, nB=0)
        (True,  2, 6, 1, 3.0, 0.18),
        (True,  5, 10, 6, 3.0, 0.18),
        # Pull-up branch 2 (nA=0, B=0)
        (True,  4, 7, 1, 3.0, 0.18),
        (True,  3, 10, 7, 3.0, 0.18),
        # Pull-down branch 1 (nA=1, nB=1)
        (False, 4, 10, 8, 1.5, 0.18),
        (False, 5, 8, 0, 1.5, 0.18),
        # Pull-down branch 2 (A=1, B=1)
        (False, 2, 10, 9, 1.5, 0.18),
        (False, 3, 9, 0, 1.5, 0.18),
    ]
    genome = CircuitGenome(
        n_in=2,
        n_out=1,
        n_int=6,
        active=np.ones(len(devs), dtype=bool),
        is_pmos=np.array([d[0] for d in devs], dtype=bool),
        g=np.array([d[1] for d in devs], dtype=np.int32),
        d=np.array([d[2] for d in devs], dtype=np.int32),
        s=np.array([d[3] for d in devs], dtype=np.int32),
        log_w=np.log(np.array([d[4] for d in devs])),
        log_l=np.log(np.array([d[5] for d in devs])),
    )
    x = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    y = np.array([0, 1, 1, 0])
    stats = evaluate_pvt_robustness(genome, x, y, n_corners=200)
    print(f"[PASS] 12T Static CMOS XOR (200 PVT corners): {stats}")
    assert stats["perfect_corner_yield"] == 1.0
    assert stats["conv_rate"] == 1.0
    assert stats["min_margin_vdd"] > 0.45


def test_random_stress_and_speed() -> None:
    rng = np.random.default_rng(42)
    tech = ProcessTech()
    x = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    pvt = sample_pvt(rng, n_corners=8, n_devices=16, tech=tech)

    n_trials = 300
    t0 = time.perf_counter()
    conv_total = 0.0
    for _ in range(n_trials):
        g = CircuitGenome.random(rng, n_in=2, n_out=1, n_int=5, n_devices=16, tech=tech)
        res = solve_dc(g, x, pvt, tech=tech)
        assert np.all(np.isfinite(res.v_out)), "Non-finite voltage encountered!"
        assert np.all(np.isfinite(res.p_static)), "Non-finite power encountered!"
        conv_total += float(np.mean(res.converged))
    dt = time.perf_counter() - t0
    print(
        f"[PASS] Random circuit stress test ({n_trials} circuits x 8 PVT x 4 inputs): "
        f"{n_trials / dt:.1f} circuits/sec | avg conv={100 * conv_total / n_trials:.1f}%"
    )


if __name__ == "__main__":
    test_ekv_derivatives()
    test_cmos_inverter()
    test_reference_cmos_xor()
    test_random_stress_and_speed()
