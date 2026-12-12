"""Mask-level variation operators (mutation & crossover) for flat and blocked CMOS fabrics.

Includes physics-aware pin sampling so high-fan-in tasks (64-784 pixels) don't drown out
power rails and free internal/output nodes during random pin rewires.
"""

from __future__ import annotations

import numpy as np

from sim.ekv import ProcessTech
from sim.fabric import BlockedGenome


def _clamp_geom(genome: BlockedGenome, tech: ProcessTech) -> None:
    np.clip(genome.log_w, np.log(tech.w_min), np.log(tech.w_max), out=genome.log_w)
    np.clip(genome.log_l, np.log(tech.l_min), np.log(tech.l_max), out=genome.log_l)


def _sample_gate_node(genome: BlockedGenome, bi: int, rng: np.random.Generator) -> int:
    b = genome.layout.blocks[bi]
    r = rng.random()
    if r < 0.62 and b.n_in > 0:
        return int(rng.integers(2, b.n_fixed))
    if r < 0.94 and b.n_free > 0:
        return int(rng.integers(b.n_fixed, b.n_nodes))
    return int(rng.integers(0, 2))


def _sample_ds_node(
    genome: BlockedGenome,
    bi: int,
    is_pmos: int,
    rng: np.random.Generator,
    exclude: int = -1,
) -> int:
    lay = genome.layout
    b = lay.blocks[bi]
    ioff = int(lay.block_in_off[bi])
    inter_ports = (
        {2 + j for j in range(b.n_in) if int(genome.in_src[ioff + j]) >= lay.chip_n_in}
        if b.gate_only_interblock
        else set()
    )
    primary_ds = [n for n in range(2, b.n_fixed) if n not in inter_ports and n != exclude]
    free_ds = [n for n in range(b.n_fixed, b.n_nodes) if n != exclude]
    rail_ds = [n for n in (0, 1) if n != exclude]

    r = rng.random()
    if r < 0.45 and rail_ds:
        if len(rail_ds) == 2:
            pref = 1 if is_pmos else 0
            return pref if rng.random() < 0.72 else (1 - pref)
        return rail_ds[0]
    if r < 0.92 and free_ds:
        return free_ds[int(rng.integers(0, len(free_ds)))]
    if primary_ds:
        return primary_ds[int(rng.integers(0, len(primary_ds)))]
    if free_ds:
        return free_ds[int(rng.integers(0, len(free_ds)))]
    if rail_ds:
        return rail_ds[0]
    return 0


def _output_block_for_class(genome: BlockedGenome, target_class: int) -> int:
    """Find which block owns chip output class `target_class` (0..chip_n_out-1)."""
    lay = genome.layout
    target_sig = lay.total_sigs - lay.chip_n_out + target_class
    for bi, b in enumerate(lay.blocks):
        soff = int(lay.block_sig_off[bi])
        if soff <= target_sig < soff + b.n_out:
            return bi
    return lay.n_blocks - 1


def mutate_blocked_genome(
    parent: BlockedGenome,
    rng: np.random.Generator,
    tech: ProcessTech = ProcessTech(),
    geom_sigma: float = 0.25,
    topo_rate: float = 0.68,
    max_topo_edits: int = 2,
    target_class: int | None = None,
) -> BlockedGenome:
    """Physics-aware mask mutation across flat or multi-block CMOS layouts.

    When `target_class` is provided (from per-class OVR diagnostics), biases ~40% of
    topology edits toward devices driving that weak output class (works for both flat & blocked).
    """
    child = parent.copy()
    lay = child.layout
    M = lay.total_devs

    # Fast mapping global device -> block index
    dev_to_blk = np.empty(M, dtype=np.int32)
    for bi, b in enumerate(lay.blocks):
        doff = int(lay.block_dev_off[bi])
        dev_to_blk[doff : doff + b.n_dev] = bi

    do_topo = rng.random() < topo_rate

    if do_topo:
        n_edits = int(rng.integers(1, max(2, max_topo_edits + 1)))
        routable_blocks = [
            bi for bi, b in enumerate(lay.blocks) if len(b.allowed_sources) > b.n_in
        ]
        if not routable_blocks and lay.n_blocks > 1:
            routable_blocks = [
                bi for bi, b in enumerate(lay.blocks) if len(b.allowed_sources) > 1
            ]

        tgt_bi = _output_block_for_class(child, target_class) if target_class is not None else -1
        tgt_flat_out = (
            (lay.blocks[0].n_nodes - lay.chip_n_out + target_class)
            if (target_class is not None and lay.n_blocks == 1)
            else -1
        )

        for _ in range(n_edits):
            if lay.n_blocks > 1 and routable_blocks and rng.random() < 0.20:
                if tgt_bi in routable_blocks and rng.random() < 0.45:
                    bi = tgt_bi
                else:
                    bi = int(rng.choice(routable_blocks))
                b = lay.blocks[bi]
                ioff = int(lay.block_in_off[bi])
                j = int(rng.integers(0, b.n_in))
                new_src = int(rng.choice(b.allowed_sources))
                child.in_src[ioff + j] = new_src
                child.enforce_constraints(rng)
                continue

            # Select device m: optionally bias toward weak target_class's output block or flat fan-in
            if target_class is not None and rng.random() < 0.40:
                if lay.n_blocks > 1:
                    b_t = lay.blocks[tgt_bi]
                    doff_t = int(lay.block_dev_off[tgt_bi])
                    m = doff_t + int(rng.integers(0, b_t.n_dev))
                else:
                    # Flat layout: pick a transistor currently touching tgt_flat_out, or wire a random one to it
                    touching = np.flatnonzero(
                        (child.d == tgt_flat_out) | (child.s == tgt_flat_out)
                    )
                    if len(touching) > 0 and rng.random() < 0.65:
                        m = int(rng.choice(touching))
                    else:
                        m = int(rng.integers(0, M))
                        # Rewire D onto tgt_flat_out directly to strengthen fan-in to this weak class!
                        if int(child.s[m]) != tgt_flat_out and rng.random() < 0.50:
                            child.active[m] = 1
                            child.d[m] = tgt_flat_out
                            child.g[m] = _sample_gate_node(child, 0, rng)
                            continue
            else:
                m = int(rng.integers(0, M))
            bi = int(dev_to_blk[m])
            b = lay.blocks[bi]
            doff = int(lay.block_dev_off[bi])

            op = rng.random()
            if op < 0.44:
                # Rewire one pin (G, D, or S) within block bi using physics-aware sampler
                pin = int(rng.integers(0, 3))
                if pin == 0:
                    child.g[m] = _sample_gate_node(child, bi, rng)
                elif pin == 1:
                    child.d[m] = _sample_ds_node(
                        child, bi, int(child.is_pmos[m]), rng, exclude=int(child.s[m])
                    )
                else:
                    child.s[m] = _sample_ds_node(
                        child, bi, int(child.is_pmos[m]), rng, exclude=int(child.d[m])
                    )
                child.active[m] = 1

            elif op < 0.60:
                # Flip NMOS <-> PMOS; 50% chance also mirror GND <-> VDD rail pins
                child.is_pmos[m] = 1 - child.is_pmos[m]
                if rng.random() < 0.5:
                    for arr in (child.d, child.s):
                        if arr[m] == 0:
                            arr[m] = 1
                        elif arr[m] == 1:
                            arr[m] = 0
                child.active[m] = 1

            elif op < 0.74:
                # Toggle active flag (keep >= 2 active devices across the chip)
                if child.active[m] and child.n_active > 2:
                    child.active[m] = 0
                else:
                    child.active[m] = 1

            elif op < 0.87:
                # Fresh random device inside block bi
                child.active[m] = 1
                is_p = int(rng.random() < 0.5)
                child.is_pmos[m] = np.uint8(is_p)
                child.g[m] = _sample_gate_node(child, bi, rng)
                d_new = _sample_ds_node(child, bi, is_p, rng)
                s_new = _sample_ds_node(child, bi, is_p, rng, exclude=d_new)
                child.d[m] = d_new
                child.s[m] = s_new

            else:
                # Clone another active device inside the same block with 1 pin perturbed
                blk_act = np.flatnonzero(child.active[doff : doff + b.n_dev])
                if len(blk_act) > 0:
                    src_m = doff + int(rng.choice(blk_act))
                    child.active[m] = 1
                    child.is_pmos[m] = child.is_pmos[src_m]
                    child.g[m] = child.g[src_m]
                    child.d[m] = child.d[src_m]
                    child.s[m] = child.s[src_m]
                    child.log_w[m] = child.log_w[src_m] + rng.normal(0.0, geom_sigma)
                    child.log_l[m] = child.log_l[src_m] + rng.normal(0.0, geom_sigma)
                    if rng.random() < 0.5:
                        child.is_pmos[m] = 1 - child.is_pmos[m]
                    pin = int(rng.integers(0, 3))
                    if pin == 0:
                        child.g[m] = _sample_gate_node(child, bi, rng)
                    elif pin == 1:
                        child.d[m] = _sample_ds_node(
                            child, bi, int(child.is_pmos[m]), rng, exclude=int(child.s[m])
                        )
                    else:
                        child.s[m] = _sample_ds_node(
                            child, bi, int(child.is_pmos[m]), rng, exclude=int(child.d[m])
                        )

    # Continuous W/L geometry perturbation
    if (not do_topo) or (rng.random() < 0.65):
        if rng.random() < 0.50:
            k_max = max(4, min(16, M // 10 + 3))
            k_dev = int(rng.integers(1, min(k_max, M) + 1))
            idxs = rng.choice(M, size=k_dev, replace=False)
            child.log_w[idxs] += rng.normal(0.0, geom_sigma, size=k_dev)
            child.log_l[idxs] += rng.normal(0.0, geom_sigma, size=k_dev)
        else:
            # ES-style gentle global perturbation across all active devices
            act = child.active != 0
            n_act = int(np.sum(act))
            if n_act > 0:
                child.log_w[act] += rng.normal(0.0, geom_sigma * 0.40, size=n_act)
                child.log_l[act] += rng.normal(0.0, geom_sigma * 0.40, size=n_act)
        _clamp_geom(child, tech)

    return child


def crossover_blocked_genomes(
    p1: BlockedGenome,
    p2: BlockedGenome,
    rng: np.random.Generator,
) -> BlockedGenome:
    """Block-level (for modular transfer!) or device-level crossover between two parents."""
    child = p1.copy()
    lay = child.layout

    if lay.n_blocks > 1 and rng.random() < 0.65:
        # Whole-block crossover: combine intact functional blocks from p1 and p2
        for bi, b in enumerate(lay.blocks):
            if rng.random() < 0.5:
                ioff = int(lay.block_in_off[bi])
                doff = int(lay.block_dev_off[bi])
                child.in_src[ioff : ioff + b.n_in] = p2.in_src[ioff : ioff + b.n_in]
                child.active[doff : doff + b.n_dev] = p2.active[doff : doff + b.n_dev]
                child.is_pmos[doff : doff + b.n_dev] = p2.is_pmos[doff : doff + b.n_dev]
                child.g[doff : doff + b.n_dev] = p2.g[doff : doff + b.n_dev]
                child.d[doff : doff + b.n_dev] = p2.d[doff : doff + b.n_dev]
                child.s[doff : doff + b.n_dev] = p2.s[doff : doff + b.n_dev]
                child.log_w[doff : doff + b.n_dev] = p2.log_w[doff : doff + b.n_dev]
                child.log_l[doff : doff + b.n_dev] = p2.log_l[doff : doff + b.n_dev]
    else:
        mask = rng.random(lay.total_devs) < 0.5
        child.active[mask] = p2.active[mask]
        child.is_pmos[mask] = p2.is_pmos[mask]
        child.g[mask] = p2.g[mask]
        child.d[mask] = p2.d[mask]
        child.s[mask] = p2.s[mask]
        child.log_w[mask] = p2.log_w[mask]
        child.log_l[mask] = p2.log_l[mask]
        child.enforce_constraints(rng)

    if child.n_active == 0:
        child.active[0] = 1
    return child


def graft_class_specialist(
    base: BlockedGenome,
    specialist: BlockedGenome,
    target_class: int,
    rng: np.random.Generator,
) -> BlockedGenome:
    """Graft the subcircuit driving `target_class` from a one-vs-rest specialist into `base`.

    Works cleanly for BOTH flat (no-blocking) and blocked layouts without forcing an ensemble:
    - Blocked: copies the output block owning `target_class` (plus 1 upstream hidden block it reads).
    - Flat: copies active transistors in `specialist` driving `OUT_{target_class}` (D or S == out_node)
      into `base`'s slots currently driving `OUT_{target_class}` (or inactive/random slots).
    """
    child = base.copy()
    lay = child.layout

    if lay.n_blocks > 1:
        bi_out = _output_block_for_class(child, target_class)
        blocks_to_copy = [bi_out]

        # Also optionally copy 1 upstream Layer-0 block that specialist's bi_out actively reads
        b_out = lay.blocks[bi_out]
        ioff_o = int(lay.block_in_off[bi_out])
        up_sigs = [
            int(specialist.in_src[ioff_o + j]) - lay.chip_n_in
            for j in range(b_out.n_in)
            if int(specialist.in_src[ioff_o + j]) >= lay.chip_n_in
        ]
        if up_sigs and rng.random() < 0.50:
            chosen_sig = int(rng.choice(up_sigs))
            for bi, b in enumerate(lay.blocks):
                soff = int(lay.block_sig_off[bi])
                if bi != bi_out and soff <= chosen_sig < soff + b.n_out:
                    blocks_to_copy.append(bi)
                    break

        for bi in blocks_to_copy:
            b = lay.blocks[bi]
            ioff = int(lay.block_in_off[bi])
            doff = int(lay.block_dev_off[bi])
            child.in_src[ioff : ioff + b.n_in] = specialist.in_src[ioff : ioff + b.n_in]
            child.active[doff : doff + b.n_dev] = specialist.active[doff : doff + b.n_dev]
            child.is_pmos[doff : doff + b.n_dev] = specialist.is_pmos[doff : doff + b.n_dev]
            child.g[doff : doff + b.n_dev] = specialist.g[doff : doff + b.n_dev]
            child.d[doff : doff + b.n_dev] = specialist.d[doff : doff + b.n_dev]
            child.s[doff : doff + b.n_dev] = specialist.s[doff : doff + b.n_dev]
            child.log_w[doff : doff + b.n_dev] = specialist.log_w[doff : doff + b.n_dev]
            child.log_l[doff : doff + b.n_dev] = specialist.log_l[doff : doff + b.n_dev]
    else:
        # Flat layout: graft active fan-in cone directly connected to OUT_{target_class}
        out_node = lay.blocks[0].n_nodes - lay.chip_n_out + target_class
        spec_devs = np.flatnonzero(
            (specialist.active != 0)
            & ((specialist.d == out_node) | (specialist.s == out_node))
        )
        if len(spec_devs) > 0:
            # Prefer replacing base's existing devices on out_node, then inactive slots
            base_out_slots = list(
                np.flatnonzero((child.d == out_node) | (child.s == out_node))
            )
            base_inact_slots = list(np.flatnonzero(child.active == 0))
            target_slots = base_out_slots + [s for s in base_inact_slots if s not in base_out_slots]
            if len(target_slots) < len(spec_devs):
                extra = rng.choice(lay.total_devs, size=len(spec_devs) - len(target_slots), replace=False)
                target_slots.extend([int(e) for e in extra if int(e) not in target_slots])
            for src_m, dst_m in zip(spec_devs, target_slots):
                child.active[dst_m] = specialist.active[src_m]
                child.is_pmos[dst_m] = specialist.is_pmos[src_m]
                child.g[dst_m] = specialist.g[src_m]
                child.d[dst_m] = specialist.d[src_m]
                child.s[dst_m] = specialist.s[src_m]
                child.log_w[dst_m] = specialist.log_w[src_m]
                child.log_l[dst_m] = specialist.log_l[src_m]

    if child.n_active == 0:
        child.active[0] = 1
    return child
