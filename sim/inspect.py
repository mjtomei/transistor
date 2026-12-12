"""Circuit inspection, SPICE netlist export, and held-out Monte Carlo PVT diagnostics."""

from __future__ import annotations

import numpy as np

from .circuit import CircuitGenome, solve_dc
from .ekv import ProcessTech, sample_pvt


def node_name(idx: int, genome: CircuitGenome) -> str:
    if idx == 0:
        return "GND"
    if idx == 1:
        return "VDD"
    if idx < genome.n_fixed:
        return f"IN{idx - 2}"
    out_start = genome.n_nodes - genome.n_out
    if idx >= out_start:
        return f"OUT{idx - out_start}"
    return f"N{idx - genome.n_fixed}"


def describe_circuit(genome: CircuitGenome) -> str:
    """Human-readable mask-level transistor table."""
    lines = [
        f"Circuit: {genome.n_active}/{genome.n_devices} active MOSFETs | "
        f"in={genome.n_in}, int={genome.n_int}, out={genome.n_out} | "
        f"active W*L area={genome.active_area_um2:.2f} um^2",
        "  ID  TYPE   G     D     S     W(um)   L(um)   W/L",
    ]
    w = genome.w_um
    l = genome.l_um
    for m in range(genome.n_devices):
        if not genome.active[m] or genome.d[m] == genome.s[m]:
            continue
        t = "PMOS" if genome.is_pmos[m] else "NMOS"
        lines.append(
            f"  M{m:<2d} {t:<5s} {node_name(int(genome.g[m]), genome):<5s} "
            f"{node_name(int(genome.d[m]), genome):<5s} "
            f"{node_name(int(genome.s[m]), genome):<5s} "
            f"{w[m]:6.2f}  {l[m]:6.2f}  {w[m]/l[m]:5.2f}"
        )
    return "\n".join(lines)


def export_spice(genome: CircuitGenome, title: str = "Evolved CMOS Array") -> str:
    """Export active transistors as a standard SPICE subcircuit/netlist."""
    lines = [f"* {title}"]
    w = genome.w_um
    l = genome.l_um
    for m in range(genome.n_devices):
        if not genome.active[m] or genome.d[m] == genome.s[m]:
            continue
        is_p = bool(genome.is_pmos[m])
        model = "PMOS_EKV" if is_p else "NMOS_EKV"
        bulk = "VDD" if is_p else "GND"
        dn = node_name(int(genome.d[m]), genome)
        gn = node_name(int(genome.g[m]), genome)
        sn = node_name(int(genome.s[m]), genome)
        lines.append(f"M{m} {dn} {gn} {sn} {bulk} {model} W={w[m]:.3f}u L={l[m]:.3f}u")
    lines.append(".end")
    return "\n".join(lines)


def evaluate_pvt_robustness(
    genome: CircuitGenome,
    x_in: np.ndarray,
    y_true: np.ndarray,
    n_corners: int = 200,
    seed: int = 12345,
    tech: ProcessTech = ProcessTech(),
    ratiometric_inputs: bool = True,
) -> dict[str, float]:
    """Evaluate a circuit on a large held-out random Monte Carlo PVT test set.

    Supports binary classification (n_out == 1, threshold at Vdd/2)
    and multi-class classification (n_out > 1, argmax over outputs).
    """
    rng = np.random.default_rng(seed)
    pvt = sample_pvt(rng, n_corners=n_corners, n_devices=genome.n_devices, tech=tech)
    res = solve_dc(genome, x_in, pvt, tech=tech, ratiometric_inputs=ratiometric_inputs)

    if genome.n_out == 1:
        # Normalized output in [0, 1] relative to each corner's Vdd
        v_norm = res.v_out[:, :, 0] / pvt.vdd[:, None]  # (K, B)
        preds = (v_norm >= 0.5).astype(np.int64)
        correct = preds == y_true[None, :]
        # Voltage margin (positive = right side of Vdd/2, in units of Vdd)
        sign = np.where(y_true[None, :] == 1, 1.0, -1.0)
        margins = sign * (v_norm - 0.5)
        min_margin = float(np.min(margins))
        mean_margin = float(np.mean(margins))
    else:
        preds = np.argmax(res.v_out, axis=-1)  # (K, B)
        correct = preds == y_true[None, :]
        # Margin between true class and best other class, normalized by Vdd
        v_norm = res.v_out / pvt.vdd[:, None, None]
        b_idx = np.arange(len(y_true))
        true_v = v_norm[:, b_idx, y_true]
        masked = v_norm.copy()
        masked[:, b_idx, y_true] = -1e9
        other_v = np.max(masked, axis=-1)
        margins = true_v - other_v
        min_margin = float(np.min(margins))
        mean_margin = float(np.mean(margins))

    corner_acc = np.mean(correct, axis=1)  # (K,)
    return {
        "mean_acc": float(np.mean(corner_acc)),
        "worst_corner_acc": float(np.min(corner_acc)),
        "p05_corner_acc": float(np.percentile(corner_acc, 5)),
        "perfect_corner_yield": float(np.mean(corner_acc == 1.0)),
        "mean_margin_vdd": mean_margin,
        "min_margin_vdd": min_margin,
        "conv_rate": float(np.mean(res.converged)),
        "mean_power_uW": float(np.mean(res.p_static) * 1e6),
        "p95_power_uW": float(np.percentile(res.p_static, 95) * 1e6),
        "n_active": float(genome.n_active),
        "area_um2": genome.active_area_um2,
    }
