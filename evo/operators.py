"""Mask-level evolutionary mutation and crossover operators for CMOS transistor arrays."""

from __future__ import annotations

import numpy as np

from sim.circuit import CircuitGenome
from sim.ekv import ProcessTech


def _clamp_geometry(genome: CircuitGenome, tech: ProcessTech) -> None:
    np.clip(genome.log_w, np.log(tech.w_min), np.log(tech.w_max), out=genome.log_w)
    np.clip(genome.log_l, np.log(tech.l_min), np.log(tech.l_max), out=genome.log_l)


def mutate_genome(
    parent: CircuitGenome,
    rng: np.random.Generator,
    tech: ProcessTech = ProcessTech(),
    geom_sigma: float = 0.25,
    topo_rate: float = 0.70,
) -> CircuitGenome:
    """Apply a physics-aware mask mutation (topology, polarity, active flag, and/or W/L)."""
    child = parent.copy()
    M = child.n_devices
    n_nodes = child.n_nodes

    # Choose mutation mode:
    # - Topology + geometry (exploration)
    # - Geometry-only (continuous local/global W,L tuning)
    do_topo = rng.random() < topo_rate

    if do_topo:
        n_edits = 1 if rng.random() < 0.72 else 2
        for _ in range(n_edits):
            op = rng.random()
            m = int(rng.integers(0, M))

            if op < 0.42:
                # Rewire a single pin (G, D, or S) of device m
                pin = int(rng.integers(0, 3))
                new_node = int(rng.integers(0, n_nodes))
                if pin == 0:
                    child.g[m] = new_node
                elif pin == 1:
                    if new_node != child.s[m]:
                        child.d[m] = new_node
                else:
                    if new_node != child.d[m]:
                        child.s[m] = new_node
                child.active[m] = True

            elif op < 0.58:
                # Flip NMOS <-> PMOS; half the time also mirror GND <-> VDD rail pins
                child.is_pmos[m] = not child.is_pmos[m]
                if rng.random() < 0.5:
                    for arr in (child.d, child.s):
                        if arr[m] == 0:
                            arr[m] = 1
                        elif arr[m] == 1:
                            arr[m] = 0
                child.active[m] = True

            elif op < 0.72:
                # Toggle device active/inactive (always keep >= 2 active devices)
                if child.active[m] and child.n_active > 2:
                    child.active[m] = False
                else:
                    child.active[m] = True

            elif op < 0.86:
                # Rewire whole device (fresh transistor placement)
                child.active[m] = True
                child.is_pmos[m] = bool(rng.random() < 0.5)
                child.g[m] = int(rng.integers(0, n_nodes))
                d_new = int(rng.integers(0, n_nodes))
                s_new = int(rng.integers(0, n_nodes))
                while s_new == d_new:
                    s_new = int(rng.integers(0, n_nodes))
                child.d[m] = d_new
                child.s[m] = s_new

            else:
                # Duplicate an existing active device into slot m with one pin perturbed
                act = np.flatnonzero(child.active)
                src = int(rng.choice(act))
                child.active[m] = True
                child.is_pmos[m] = child.is_pmos[src]
                child.g[m] = child.g[src]
                child.d[m] = child.d[src]
                child.s[m] = child.s[src]
                child.log_w[m] = child.log_w[src] + rng.normal(0.0, geom_sigma)
                child.log_l[m] = child.log_l[src] + rng.normal(0.0, geom_sigma)
                # Slightly differentiate the clone
                if rng.random() < 0.5:
                    child.is_pmos[m] = not child.is_pmos[m]
                pin = int(rng.integers(0, 3))
                new_node = int(rng.integers(0, n_nodes))
                if pin == 0:
                    child.g[m] = new_node
                elif pin == 1 and new_node != child.s[m]:
                    child.d[m] = new_node
                elif pin == 2 and new_node != child.d[m]:
                    child.s[m] = new_node

    # Continuous W/L geometry perturbation (always on geometry-only moves, 60% alongside topo)
    if (not do_topo) or (rng.random() < 0.60):
        if rng.random() < 0.5:
            # Perturb 1-3 devices sharply
            k_dev = int(rng.integers(1, min(4, M + 1)))
            idxs = rng.choice(M, size=k_dev, replace=False)
            child.log_w[idxs] += rng.normal(0.0, geom_sigma, size=k_dev)
            child.log_l[idxs] += rng.normal(0.0, geom_sigma, size=k_dev)
        else:
            # ES-style gentle global sizing perturbation across all active devices
            act = child.active
            child.log_w[act] += rng.normal(0.0, geom_sigma * 0.45, size=int(np.sum(act)))
            child.log_l[act] += rng.normal(0.0, geom_sigma * 0.45, size=int(np.sum(act)))
        _clamp_geometry(child, tech)

    return child


def crossover_genomes(
    p1: CircuitGenome,
    p2: CircuitGenome,
    rng: np.random.Generator,
) -> CircuitGenome:
    """Device-wise uniform crossover between two mask-level genomes of equal layout."""
    child = p1.copy()
    mask = rng.random(p1.n_devices) < 0.5
    child.active[mask] = p2.active[mask]
    child.is_pmos[mask] = p2.is_pmos[mask]
    child.g[mask] = p2.g[mask]
    child.d[mask] = p2.d[mask]
    child.s[mask] = p2.s[mask]
    child.log_w[mask] = p2.log_w[mask]
    child.log_l[mask] = p2.log_l[mask]
    if not np.any(child.active):
        child.active[0] = True
    return child
