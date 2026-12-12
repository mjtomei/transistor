"""Blocked / Layered CMOS Fabric representation with 2D physical placement and wire parasitics.

Supports seamlessly:
  - Unblocked (flat) arrays: n_blocks = 1, all M transistors in one coupled KCL island
  - Blocked / layered arrays: n_blocks > 1 arranged in topological layers, where inter-block
    connections strictly drive downstream MOSFET gates (0 DC loading => 100% exact equivalence
    to full-chip coupled KCL!), while physically attributing inter-block Manhattan wire
    capacitance + downstream gate capacitance onto each upstream block's output node.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import numpy as np

from .ekv import ProcessTech


@dataclass(frozen=True)
class BlockSpec:
    layer: int
    n_in: int
    n_int: int
    n_out: int
    n_dev: int
    # Allowed source signal indices for this block's input ports:
    # 0 .. chip_n_in-1 = primary chip inputs; chip_n_in + s = upstream block output signal s
    allowed_sources: tuple[int, ...]
    # 2D physical center (x_um, y_um) of this block on the silicon die
    x_um: float
    y_um: float
    # If True, ports connected to upstream block outputs (src >= chip_n_in) are restricted
    # to Gate terminals only (guarantees exact DC isolation across blocks).
    gate_only_interblock: bool = True

    @property
    def n_free(self) -> int:
        return self.n_int + self.n_out

    @property
    def n_fixed(self) -> int:
        return 2 + self.n_in

    @property
    def n_nodes(self) -> int:
        return 2 + self.n_in + self.n_int + self.n_out


@dataclass(frozen=True)
class FabricLayout:
    """Static architectural layout of a flat or blocked CMOS transistor fabric."""

    name: str
    chip_n_in: int
    chip_n_out: int
    blocks: tuple[BlockSpec, ...]
    # 2D coordinates (um) of primary chip input pads (chip_n_in, 2) and output pads (chip_n_out, 2)
    in_pad_xy: np.ndarray
    out_pad_xy: np.ndarray
    dev_pitch_um: float = 4.0

    # Precomputed flat offsets for C/OpenMP batching
    n_layers: int = 1
    total_devs: int = 0
    total_in_ports: int = 0
    total_nodes: int = 0
    total_sigs: int = 0
    block_layer: np.ndarray = None  # type: ignore[assignment]
    block_n_in: np.ndarray = None  # type: ignore[assignment]
    block_n_free: np.ndarray = None  # type: ignore[assignment]
    block_n_out: np.ndarray = None  # type: ignore[assignment]
    block_n_dev: np.ndarray = None  # type: ignore[assignment]
    block_dev_off: np.ndarray = None  # type: ignore[assignment]
    block_in_off: np.ndarray = None  # type: ignore[assignment]
    block_node_off: np.ndarray = None  # type: ignore[assignment]
    block_sig_off: np.ndarray = None  # type: ignore[assignment]
    dev_xy_um: np.ndarray = None  # type: ignore[assignment]  # (total_devs, 2)

    @staticmethod
    def build(
        name: str,
        chip_n_in: int,
        chip_n_out: int,
        blocks: list[BlockSpec],
        dev_pitch_um: float = 4.0,
    ) -> FabricLayout:
        n_blocks = len(blocks)
        n_layers = max(b.layer for b in blocks) + 1

        block_layer = np.array([b.layer for b in blocks], dtype=np.int32)
        block_n_in = np.array([b.n_in for b in blocks], dtype=np.int32)
        block_n_free = np.array([b.n_free for b in blocks], dtype=np.int32)
        block_n_out = np.array([b.n_out for b in blocks], dtype=np.int32)
        block_n_dev = np.array([b.n_dev for b in blocks], dtype=np.int32)

        block_dev_off = np.zeros(n_blocks, dtype=np.int32)
        block_in_off = np.zeros(n_blocks, dtype=np.int32)
        block_node_off = np.zeros(n_blocks, dtype=np.int32)
        block_sig_off = np.zeros(n_blocks, dtype=np.int32)

        d_off = i_off = n_off = s_off = 0
        for bi, b in enumerate(blocks):
            block_dev_off[bi] = d_off
            block_in_off[bi] = i_off
            block_node_off[bi] = n_off
            block_sig_off[bi] = s_off
            d_off += b.n_dev
            i_off += b.n_in
            n_off += b.n_nodes
            s_off += b.n_out

        # Assign 2D transistor positions inside each block on a compact local square grid
        dev_xy = np.zeros((d_off, 2), dtype=np.float64)
        for bi, b in enumerate(blocks):
            cols = max(1, int(math.ceil(math.sqrt(b.n_dev))))
            rows = max(1, int(math.ceil(b.n_dev / cols)))
            for m in range(b.n_dev):
                r = m // cols
                c = m % cols
                dx = (c - 0.5 * (cols - 1)) * dev_pitch_um
                dy = (r - 0.5 * (rows - 1)) * dev_pitch_um
                dev_xy[block_dev_off[bi] + m, 0] = b.x_um + dx
                dev_xy[block_dev_off[bi] + m, 1] = b.y_um + dy

        # Place primary input pads along left edge (x_min - 6 um), output pads along right edge
        min_x = float(np.min(dev_xy[:, 0])) if d_off > 0 else 0.0
        max_x = float(np.max(dev_xy[:, 0])) if d_off > 0 else 10.0
        min_y = float(np.min(dev_xy[:, 1])) if d_off > 0 else 0.0
        max_y = float(np.max(dev_xy[:, 1])) if d_off > 0 else 10.0
        span_y = max(max_y - min_y, dev_pitch_um * max(chip_n_in, chip_n_out))
        mid_y = 0.5 * (min_y + max_y)

        in_pad_xy = np.zeros((chip_n_in, 2), dtype=np.float64)
        for j in range(chip_n_in):
            frac = (j + 0.5) / chip_n_in - 0.5
            in_pad_xy[j, 0] = min_x - 6.0
            in_pad_xy[j, 1] = mid_y + frac * span_y

        out_pad_xy = np.zeros((chip_n_out, 2), dtype=np.float64)
        for o in range(chip_n_out):
            frac = (o + 0.5) / chip_n_out - 0.5
            out_pad_xy[o, 0] = max_x + 6.0
            out_pad_xy[o, 1] = mid_y + frac * span_y

        return FabricLayout(
            name=name,
            chip_n_in=chip_n_in,
            chip_n_out=chip_n_out,
            blocks=tuple(blocks),
            in_pad_xy=in_pad_xy,
            out_pad_xy=out_pad_xy,
            dev_pitch_um=dev_pitch_um,
            n_layers=n_layers,
            total_devs=d_off,
            total_in_ports=i_off,
            total_nodes=n_off,
            total_sigs=s_off,
            block_layer=block_layer,
            block_n_in=block_n_in,
            block_n_free=block_n_free,
            block_n_out=block_n_out,
            block_n_dev=block_n_dev,
            block_dev_off=block_dev_off,
            block_in_off=block_in_off,
            block_node_off=block_node_off,
            block_sig_off=block_sig_off,
            dev_xy_um=dev_xy,
        )

    @property
    def n_blocks(self) -> int:
        return len(self.blocks)


def make_blocking_layout(
    chip_n_in: int,
    chip_n_out: int,
    total_devices: int,
    block_size: int | None,
    dev_pitch_um: float = 4.0,
) -> FabricLayout:
    """Create a physically apples-to-apples flat or 2-layer blocked layout for a fixed transistor budget.

    Handles both single-output (binary) and multi-class (e.g. 10-class MNIST) chips,
    supporting multi-output blocks when block_size is large relative to total_devices / chip_n_out.

    Args:
      block_size:
        - None or >= total_devices: Flat (NO BLOCKING) single coupled KCL array.
        - int < total_devices: 2-layer DAG of blocks of size ~block_size:
            Layer 0 (hidden feature blocks) -> Layer 1 (output block(s)).
            Total devices across all blocks equals `total_devices`.
    """
    if block_size is None or block_size >= total_devices:
        # Unblocked flat array: single coupled block with proportional internal nodes
        if chip_n_out == 1:
            n_int = max(4, min(28, total_devices // 3))
        else:
            # For multi-class large flat arrays, keep free-node count well-proportioned (~20-36 total free)
            n_int = max(8, min(32, total_devices // 10))
        blk = BlockSpec(
            layer=0,
            n_in=chip_n_in,
            n_int=n_int,
            n_out=chip_n_out,
            n_dev=total_devices,
            allowed_sources=tuple(range(chip_n_in)),
            x_um=0.0,
            y_um=0.0,
            gate_only_interblock=False,
        )
        return FabricLayout.build(
            name=f"flat_{total_devices}T",
            chip_n_in=chip_n_in,
            chip_n_out=chip_n_out,
            blocks=[blk],
            dev_pitch_um=dev_pitch_um,
        )

    # Blocked 2-layer layout:
    n_total_blocks = max(2, int(round(total_devices / block_size)))
    if n_total_blocks >= chip_n_out + 1:
        # At least 1 dedicated output block per class
        n_out_blocks = chip_n_out
        n_hidden = max(1, n_total_blocks - n_out_blocks)
    else:
        # Multi-output blocks: split roughly half Layer 0 (hidden), half Layer 1 (output)
        n_out_blocks = max(1, min(chip_n_out, n_total_blocks // 2))
        n_hidden = max(1, n_total_blocks - n_out_blocks)

    n_blocks = n_hidden + n_out_blocks
    base_m = total_devices // n_blocks
    rem_m = total_devices % n_blocks
    dev_counts = [base_m + (1 if i < rem_m else 0) for i in range(n_blocks)]

    # Distribute chip_n_out outputs evenly across n_out_blocks
    base_o = chip_n_out // n_out_blocks
    rem_o = chip_n_out % n_out_blocks
    out_counts = [base_o + (1 if i < rem_o else 0) for i in range(n_out_blocks)]

    # Each hidden block produces 1 output if small, or multiple outputs if large (>= 20T)
    h_out_per_blk = max(1, base_m // 12) if chip_n_out > 1 else 1
    total_hidden_sigs = n_hidden * h_out_per_blk

    tile_side = max(1.0, math.ceil(math.sqrt(max(dev_counts)))) * dev_pitch_um + 4.0
    blocks: list[BlockSpec] = []

    # Layer 0: Hidden blocks reading primary chip inputs
    if chip_n_in <= 8:
        h_in_ports = chip_n_in
    else:
        # Give each hidden block an evolvable receptive field proportional to its transistor budget
        h_in_ports = min(chip_n_in, max(12, min(48, (base_m * 3) // 2)))

    # Arrange each layer as a compact 2D grid (not a tall 1D ribbon when n_blocks > 8)
    h_cols = max(1, int(math.ceil(n_hidden / 8.0)))
    h_rows = max(1, int(math.ceil(n_hidden / h_cols)))
    for hi in range(n_hidden):
        m_b = dev_counts[hi]
        n_int_b = max(1, min(8, (m_b - 2 * h_out_per_blk) // 3))
        hc = hi // h_rows
        hr = hi % h_rows
        x_pos = hc * tile_side
        y_pos = (hr - 0.5 * (h_rows - 1)) * tile_side
        blocks.append(
            BlockSpec(
                layer=0,
                n_in=h_in_ports,
                n_int=n_int_b,
                n_out=h_out_per_blk,
                n_dev=m_b,
                allowed_sources=tuple(range(chip_n_in)),
                x_um=x_pos,
                y_um=y_pos,
                gate_only_interblock=True,
            )
        )

    # Layer 1: Output block(s) reading Layer 0 hidden outputs (+ optional direct skip pixels!)
    out_allowed = tuple(range(chip_n_in + total_hidden_sigs))
    skip_budget = min(chip_n_in, max(4, base_m // 2)) if chip_n_in > 8 else chip_n_in
    out_in_ports = min(len(out_allowed), total_hidden_sigs + skip_budget)
    if chip_n_in <= 8:
        out_in_ports = min(len(out_allowed), max(total_hidden_sigs, min(8, total_hidden_sigs + chip_n_in)))

    out_x0 = h_cols * tile_side + 6.0
    o_cols = max(1, int(math.ceil(n_out_blocks / 8.0)))
    o_rows = max(1, int(math.ceil(n_out_blocks / o_cols)))
    for oi in range(n_out_blocks):
        m_b = dev_counts[n_hidden + oi]
        n_o = out_counts[oi]
        n_int_b = max(1, min(8, (m_b - 2 * n_o) // 3))
        oc = oi // o_rows
        orow = oi % o_rows
        x_pos = out_x0 + oc * tile_side
        y_pos = (orow - 0.5 * (o_rows - 1)) * tile_side
        blocks.append(
            BlockSpec(
                layer=1,
                n_in=out_in_ports,
                n_int=n_int_b,
                n_out=n_o,
                n_dev=m_b,
                allowed_sources=out_allowed,
                x_um=x_pos,
                y_um=y_pos,
                gate_only_interblock=True,
            )
        )

    return FabricLayout.build(
        name=f"blk{block_size}_{n_hidden}h_{n_out_blocks}o_{total_devices}T",
        chip_n_in=chip_n_in,
        chip_n_out=chip_n_out,
        blocks=blocks,
        dev_pitch_um=dev_pitch_um,
    )


@dataclass
class BlockedGenome:
    """Mask-level genome for any FabricLayout (flat or multi-block)."""

    layout: FabricLayout
    in_src: np.ndarray     # (total_in_ports,) int32 source signal index per block input port
    active: np.ndarray     # (total_devs,) uint8
    is_pmos: np.ndarray    # (total_devs,) uint8
    g: np.ndarray          # (total_devs,) int32 local node index within device's block
    d: np.ndarray          # (total_devs,) int32 local node index within device's block
    s: np.ndarray          # (total_devs,) int32 local node index within device's block
    log_w: np.ndarray      # (total_devs,) float64
    log_l: np.ndarray      # (total_devs,) float64

    @property
    def n_active(self) -> int:
        return int(np.sum((self.active != 0) & (self.d != self.s)))

    @property
    def active_area_um2(self) -> float:
        mask = (self.active != 0) & (self.d != self.s)
        if not np.any(mask):
            return 0.0
        return float(np.sum(np.exp(self.log_w[mask] + self.log_l[mask])))

    def copy(self) -> BlockedGenome:
        return BlockedGenome(
            layout=self.layout,
            in_src=self.in_src.copy(),
            active=self.active.copy(),
            is_pmos=self.is_pmos.copy(),
            g=self.g.copy(),
            d=self.d.copy(),
            s=self.s.copy(),
            log_w=self.log_w.copy(),
            log_l=self.log_l.copy(),
        )

    def enforce_constraints(self, rng: np.random.Generator | None = None) -> None:
        """Ensure inter-block inputs only connect to Gates (exact DC isolation) and d != s."""
        lay = self.layout
        for bi, b in enumerate(lay.blocks):
            if not b.gate_only_interblock:
                continue
            ioff = int(lay.block_in_off[bi])
            doff = int(lay.block_dev_off[bi])
            # Ports whose source is an upstream block output (>= chip_n_in) cannot connect to D or S
            inter_ports = {
                2 + j
                for j in range(b.n_in)
                if int(self.in_src[ioff + j]) >= lay.chip_n_in
            }
            if not inter_ports:
                continue
            valid_ds = [n for n in range(b.n_nodes) if n not in inter_ports]
            for m_loc in range(b.n_dev):
                m = doff + m_loc
                if int(self.d[m]) in inter_ports:
                    self.d[m] = valid_ds[int(rng.integers(0, len(valid_ds)))] if rng is not None else 0
                if int(self.s[m]) in inter_ports:
                    self.s[m] = valid_ds[int(rng.integers(0, len(valid_ds)))] if rng is not None else 1
                if self.d[m] == self.s[m]:
                    # Pick distinct valid node
                    for cand in valid_ds:
                        if cand != int(self.d[m]):
                            self.s[m] = cand
                            break

    @classmethod
    def random(
        cls,
        layout: FabricLayout,
        rng: np.random.Generator,
        tech: ProcessTech = ProcessTech(),
        active_prob: float = 0.78,
    ) -> BlockedGenome:
        in_src = np.zeros(layout.total_in_ports, dtype=np.int32)
        active = np.zeros(layout.total_devs, dtype=np.uint8)
        is_pmos = np.zeros(layout.total_devs, dtype=np.uint8)
        g = np.zeros(layout.total_devs, dtype=np.int32)
        d = np.zeros(layout.total_devs, dtype=np.int32)
        s = np.zeros(layout.total_devs, dtype=np.int32)
        log_w = rng.uniform(np.log(tech.w_min), np.log(min(tech.w_max, 4.0)), size=layout.total_devs)
        log_l = rng.uniform(np.log(tech.l_min), np.log(min(tech.l_max, 1.5)), size=layout.total_devs)

        for bi, b in enumerate(layout.blocks):
            ioff = int(layout.block_in_off[bi])
            doff = int(layout.block_dev_off[bi])
            srcs = list(b.allowed_sources)
            if len(srcs) <= b.n_in:
                # Connect all available sources deterministically first, pad randomly if needed
                chosen = srcs + [int(rng.choice(srcs)) for _ in range(b.n_in - len(srcs))]
            else:
                # For layer 1 output blocks, prioritize connecting upstream hidden outputs first
                upstream = [x for x in srcs if x >= layout.chip_n_in]
                primary = [x for x in srcs if x < layout.chip_n_in]
                if upstream and len(upstream) <= b.n_in:
                    rem = b.n_in - len(upstream)
                    extra = list(rng.choice(primary, size=min(rem, len(primary)), replace=False)) if (rem > 0 and primary) else []
                    chosen = upstream + extra
                    while len(chosen) < b.n_in:
                        chosen.append(int(rng.choice(srcs)))
                else:
                    chosen = list(rng.choice(srcs, size=b.n_in, replace=False))
            in_src[ioff : ioff + b.n_in] = chosen

            # Determine allowed nodes for D/S (exclude inter-block input ports)
            inter_ports = {
                2 + j
                for j in range(b.n_in)
                if b.gate_only_interblock and chosen[j] >= layout.chip_n_in
            }
            free_nodes = np.arange(b.n_fixed, b.n_nodes, dtype=np.int32)
            in_ports = np.arange(2, b.n_fixed, dtype=np.int32)
            primary_ds_ports = np.array(
                [n for n in range(2, b.n_fixed) if n not in inter_ports], dtype=np.int32
            )

            act_b = (rng.random(b.n_dev) < active_prob).astype(np.uint8)
            if not np.any(act_b):
                act_b[0] = 1
            is_p_b = (rng.random(b.n_dev) < 0.5).astype(np.uint8)
            active[doff : doff + b.n_dev] = act_b
            is_pmos[doff : doff + b.n_dev] = is_p_b

            # Physics-aware CMOS initialization (essential when n_in is large, e.g. 64-784 pixels!):
            # - Gates predominantly read inputs & free nodes (not wasted on rails)
            # - Drain/Source predominantly connect to rails (GND/VDD) & free internal/output nodes
            #   so high pixel fan-in doesn't drown out rails and output nodes!
            g_b = np.empty(b.n_dev, dtype=np.int32)
            d_b = np.empty(b.n_dev, dtype=np.int32)
            s_b = np.empty(b.n_dev, dtype=np.int32)
            for m_loc in range(b.n_dev):
                rg = rng.random()
                if rg < 0.65 and len(in_ports) > 0:
                    g_b[m_loc] = int(rng.choice(in_ports))
                elif rg < 0.95 and len(free_nodes) > 0:
                    g_b[m_loc] = int(rng.choice(free_nodes))
                else:
                    g_b[m_loc] = int(rng.integers(0, 2))

                # Sample D (prefer free nodes: output/internal) and S (prefer rails + free nodes)
                if rng.random() < 0.85 and len(free_nodes) > 0:
                    dm = int(rng.choice(free_nodes))
                elif rng.random() < 0.5:
                    dm = 1 if is_p_b[m_loc] else 0
                elif len(primary_ds_ports) > 0:
                    dm = int(rng.choice(primary_ds_ports))
                else:
                    dm = int(rng.choice(free_nodes))

                rs = rng.random()
                if rs < 0.55:
                    # Slight natural rail preference (PMOS->VDD, NMOS->GND), still allowing both
                    sm = (1 if is_p_b[m_loc] else 0) if rng.random() < 0.80 else (0 if is_p_b[m_loc] else 1)
                elif rs < 0.92 and len(free_nodes) > 0:
                    sm = int(rng.choice(free_nodes))
                elif len(primary_ds_ports) > 0:
                    sm = int(rng.choice(primary_ds_ports))
                else:
                    sm = 1 if is_p_b[m_loc] else 0

                if sm == dm:
                    sm = 1 if dm == 0 else (0 if dm == 1 else (1 if is_p_b[m_loc] else 0))
                d_b[m_loc] = dm
                s_b[m_loc] = sm

            g[doff : doff + b.n_dev] = g_b
            d[doff : doff + b.n_dev] = d_b
            s[doff : doff + b.n_dev] = s_b

        genome = cls(
            layout=layout,
            in_src=in_src,
            active=active,
            is_pmos=is_pmos,
            g=g,
            d=d,
            s=s,
            log_w=log_w,
            log_l=log_l,
        )
        return genome

    def has_signal_path(self, require_all_inputs: bool = False) -> bool:
        """Fast structural pre-filter across the entire blocked/flat fabric."""
        lay = self.layout
        # Track which global signals (0..chip_n_in-1 primary, chip_n_in.. total) are reachable
        # from each input subset.
        n_sigs_all = lay.chip_n_in + lay.total_sigs

        def block_input_reaches_output(bi: int, active_in_ports: list[int]) -> list[int]:
            b = lay.blocks[bi]
            n_nodes = b.n_nodes
            n_fixed = b.n_fixed
            doff = int(lay.block_dev_off[bi])
            adj: list[list[int]] = [[] for _ in range(n_nodes)]
            for m_loc in range(b.n_dev):
                m = doff + m_loc
                if not self.active[m] or self.d[m] == self.s[m]:
                    continue
                gm = int(self.g[m])
                dm = int(self.d[m])
                sm = int(self.s[m])
                if dm >= n_fixed:
                    adj[gm].append(dm)
                if sm >= n_fixed:
                    adj[gm].append(sm)
                if sm >= n_fixed:
                    adj[dm].append(sm)
                if dm >= n_fixed:
                    adj[sm].append(dm)

            visited = set(active_in_ports)
            q = deque(active_in_ports)
            while q:
                u = q.popleft()
                for v in adj[u]:
                    if v not in visited:
                        visited.add(v)
                        q.append(v)
            out_start = n_nodes - b.n_out
            return [o for o in range(b.n_out) if (out_start + o) in visited]

        def propagate_from(start_primary: list[int]) -> set[int]:
            reached = set(start_primary)
            for bi, b in enumerate(lay.blocks):
                ioff = int(lay.block_in_off[bi])
                soff = int(lay.block_sig_off[bi])
                ports = [2 + j for j in range(b.n_in) if int(self.in_src[ioff + j]) in reached]
                if not ports:
                    continue
                outs = block_input_reaches_output(bi, ports)
                for o in outs:
                    reached.add(lay.chip_n_in + soff + o)
            return reached

        chip_outs = {lay.chip_n_in + lay.total_sigs - lay.chip_n_out + o for o in range(lay.chip_n_out)}
        all_reach = propagate_from(list(range(lay.chip_n_in)))
        if not chip_outs.issubset(all_reach):
            return False

        if require_all_inputs:
            for inp in range(lay.chip_n_in):
                if not (propagate_from([inp]) & chip_outs):
                    return False

        return True


def compute_wire_parasitics(
    genome: BlockedGenome,
    tech: ProcessTech = ProcessTech(),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Compute physical 2D wire lengths and load capacitances for a BlockedGenome.

    Returns:
      len_d_um:        (total_devs,) Manhattan wire stub length for each device's Drain (um)
      len_s_um:        (total_devs,) Manhattan wire stub length for each device's Source (um)
      net_hpwl_um:     (total_nodes,) Half-Perimeter Wire Length of every local net (um)
      net_extra_cap_f: (total_nodes,) Extra load capacitance on block outputs from downstream
                                      inter-block wires + downstream MOSFET gates (F)
      total_wire_um:   Total routed metal wirelength across the entire chip (um)
    """
    lay = genome.layout
    dev_xy = lay.dev_xy_um
    len_d = np.zeros(lay.total_devs, dtype=np.float64)
    len_s = np.zeros(lay.total_devs, dtype=np.float64)
    net_hpwl = np.zeros(lay.total_nodes, dtype=np.float64)
    net_extra_cap = np.zeros(lay.total_nodes, dtype=np.float64)

    w_um = np.exp(genome.log_w)
    l_um = np.exp(genome.log_l)

    # Track 2D coordinates of each block output node (for inter-block wirelength)
    sig_driver_xy = np.zeros((lay.total_sigs, 2), dtype=np.float64)
    sig_driver_node_flat = np.zeros(lay.total_sigs, dtype=np.int32)
    # Track inter-block fanout pin coordinates and downstream gate cap for each upstream signal
    sig_fanout_pts: list[list[tuple[float, float]]] = [[] for _ in range(lay.total_sigs)]
    sig_fanout_gate_cap = np.zeros(lay.total_sigs, dtype=np.float64)

    total_wire_um = 0.0

    for bi, b in enumerate(lay.blocks):
        doff = int(lay.block_dev_off[bi])
        ioff = int(lay.block_in_off[bi])
        noff = int(lay.block_node_off[bi])
        soff = int(lay.block_sig_off[bi])

        # Collect pin (x, y) coordinates per local net 0..b.n_nodes-1
        min_x = np.full(b.n_nodes, np.inf, dtype=np.float64)
        max_x = np.full(b.n_nodes, -np.inf, dtype=np.float64)
        min_y = np.full(b.n_nodes, np.inf, dtype=np.float64)
        max_y = np.full(b.n_nodes, -np.inf, dtype=np.float64)
        pin_cnt = np.zeros(b.n_nodes, dtype=np.int32)

        def add_pt(node: int, px: float, py: float) -> None:
            if px < min_x[node]:
                min_x[node] = px
            if px > max_x[node]:
                max_x[node] = px
            if py < min_y[node]:
                min_y[node] = py
            if py > max_y[node]:
                max_y[node] = py
            pin_cnt[node] += 1

        # Include primary input pads on ports reading primary chip inputs
        for j in range(b.n_in):
            src = int(genome.in_src[ioff + j])
            if src < lay.chip_n_in:
                add_pt(2 + j, float(lay.in_pad_xy[src, 0]), float(lay.in_pad_xy[src, 1]))

        # Include chip output pads on final chip output nodes
        out_start = b.n_nodes - b.n_out
        chip_out_sig_start = lay.total_sigs - lay.chip_n_out
        for o in range(b.n_out):
            sig_id = soff + o
            sig_driver_node_flat[sig_id] = noff + out_start + o
            if sig_id >= chip_out_sig_start:
                pad_i = sig_id - chip_out_sig_start
                add_pt(out_start + o, float(lay.out_pad_xy[pad_i, 0]), float(lay.out_pad_xy[pad_i, 1]))

        # Add active transistor pin positions
        for m_loc in range(b.n_dev):
            m = doff + m_loc
            if not genome.active[m] or genome.d[m] == genome.s[m]:
                continue
            px = float(dev_xy[m, 0])
            py = float(dev_xy[m, 1])
            gm = int(genome.g[m])
            dm = int(genome.d[m])
            sm = int(genome.s[m])
            add_pt(gm, px, py)
            add_pt(dm, px, py)
            add_pt(sm, px, py)

            # If gate connects to an inter-block input port, record fanout load on upstream signal!
            if 2 <= gm < 2 + b.n_in:
                src = int(genome.in_src[ioff + (gm - 2)])
                if src >= lay.chip_n_in:
                    up_sig = src - lay.chip_n_in
                    sig_fanout_pts[up_sig].append((px, py))
                    sig_fanout_gate_cap[up_sig] += tech.c_ox_f_per_um2 * w_um[m] * l_um[m]

        # Compute local net HPWL & hub (bounding-box midpoint)
        hub_x = np.full(b.n_nodes, b.x_um, dtype=np.float64)
        hub_y = np.full(b.n_nodes, b.y_um, dtype=np.float64)
        for n in range(b.n_nodes):
            if pin_cnt[n] >= 2:
                hpwl = (max_x[n] - min_x[n]) + (max_y[n] - min_y[n])
                hpwl = max(hpwl, 1.0)
                hub_x[n] = 0.5 * (min_x[n] + max_x[n])
                hub_y[n] = 0.5 * (min_y[n] + max_y[n])
                # Skip double-counting local HPWL on inter-block input ports (handled via upstream fanout!)
                is_inter_in = (2 <= n < 2 + b.n_in) and (int(genome.in_src[ioff + (n - 2)]) >= lay.chip_n_in)
                if not is_inter_in:
                    net_hpwl[noff + n] = hpwl
                    if n >= 2:  # Count signal wirelength (rails are power grid)
                        total_wire_um += hpwl
            elif pin_cnt[n] == 1:
                hub_x[n] = min_x[n]
                hub_y[n] = min_y[n]

        # Record 2D position of this block's output node(s)
        for o in range(b.n_out):
            sig_id = soff + o
            sig_driver_xy[sig_id, 0] = hub_x[out_start + o]
            sig_driver_xy[sig_id, 1] = hub_y[out_start + o]

        # Per-transistor Manhattan stub length to drain/source net hubs (for exact DC wire R!)
        for m_loc in range(b.n_dev):
            m = doff + m_loc
            if not genome.active[m] or genome.d[m] == genome.s[m]:
                continue
            px = float(dev_xy[m, 0])
            py = float(dev_xy[m, 1])
            dm = int(genome.d[m])
            sm = int(genome.s[m])
            # Power rails (GND=0, VDD=1) have dedicated local power stripes (~2 um stub)
            if dm < 2:
                len_d[m] = 2.0
            else:
                len_d[m] = max(1.0, abs(px - hub_x[dm]) + abs(py - hub_y[dm]))
            if sm < 2:
                len_s[m] = 2.0
            else:
                len_s[m] = max(1.0, abs(px - hub_x[sm]) + abs(py - hub_y[sm]))

    # Attribute inter-block Steiner/HPWL wire capacitance + downstream gate capacitance
    # directly onto each driving upstream block's output node!
    for sig_id in range(lay.total_sigs):
        pts = sig_fanout_pts[sig_id]
        if not pts:
            continue
        dx = float(sig_driver_xy[sig_id, 0])
        dy = float(sig_driver_xy[sig_id, 1])
        xs = [dx] + [p[0] for p in pts]
        ys = [dy] + [p[1] for p in pts]
        inter_hpwl = max(1.0, (max(xs) - min(xs)) + (max(ys) - min(ys)))
        total_wire_um += inter_hpwl
        drv_node = int(sig_driver_node_flat[sig_id])
        # Add inter-block wirelength onto the driver node's HPWL (so both C_wire and R_wire scale with PVT!)
        net_hpwl[drv_node] += inter_hpwl
        # Add downstream gate capacitance directly into extra_cap
        net_extra_cap[drv_node] += float(sig_fanout_gate_cap[sig_id])

    return len_d, len_s, net_hpwl, net_extra_cap, total_wire_um


def flatten_blocked_to_single_block(genome: BlockedGenome) -> BlockedGenome:
    """Flatten a multi-block gate-isolated genome into ONE single flat block (for exact verification)."""
    lay = genome.layout
    if lay.n_blocks == 1:
        return genome.copy()

    # Map every block's local node to a global flat node index:
    # 0=GND, 1=VDD, 2..2+chip_n_in-1 = primary inputs
    # Next: all internal nodes of all blocks, then intermediate block outputs,
    # and finally chip_n_out final outputs at the very end!
    chip_n_in = lay.chip_n_in
    chip_n_out = lay.chip_n_out
    next_free = 2 + chip_n_in

    # Allocate global node index for each block's internal nodes and non-chip outputs
    sig_to_global = np.zeros(lay.total_sigs, dtype=np.int32)
    block_int_global: list[list[int]] = []
    chip_out_sig_start = lay.total_sigs - chip_n_out

    for bi, b in enumerate(lay.blocks):
        int_nodes = []
        for _ in range(b.n_int):
            int_nodes.append(next_free)
            next_free += 1
        block_int_global.append(int_nodes)
        soff = int(lay.block_sig_off[bi])
        for o in range(b.n_out):
            if soff + o < chip_out_sig_start:
                sig_to_global[soff + o] = next_free
                next_free += 1

    # Final chip output signals at the very end
    for o in range(chip_n_out):
        sig_to_global[chip_out_sig_start + o] = next_free
        next_free += 1

    total_int = next_free - (2 + chip_n_in) - chip_n_out

    g_flat = np.zeros(lay.total_devs, dtype=np.int32)
    d_flat = np.zeros(lay.total_devs, dtype=np.int32)
    s_flat = np.zeros(lay.total_devs, dtype=np.int32)

    for bi, b in enumerate(lay.blocks):
        ioff = int(lay.block_in_off[bi])
        doff = int(lay.block_dev_off[bi])
        soff = int(lay.block_sig_off[bi])

        local_to_global = np.zeros(b.n_nodes, dtype=np.int32)
        local_to_global[0] = 0
        local_to_global[1] = 1
        for j in range(b.n_in):
            src = int(genome.in_src[ioff + j])
            if src < chip_n_in:
                local_to_global[2 + j] = 2 + src
            else:
                local_to_global[2 + j] = sig_to_global[src - chip_n_in]
        for k in range(b.n_int):
            local_to_global[2 + b.n_in + k] = block_int_global[bi][k]
        for o in range(b.n_out):
            local_to_global[2 + b.n_in + b.n_int + o] = sig_to_global[soff + o]

        for m_loc in range(b.n_dev):
            m = doff + m_loc
            g_flat[m] = local_to_global[int(genome.g[m])]
            d_flat[m] = local_to_global[int(genome.d[m])]
            s_flat[m] = local_to_global[int(genome.s[m])]

    flat_blk = BlockSpec(
        layer=0,
        n_in=chip_n_in,
        n_int=total_int,
        n_out=chip_n_out,
        n_dev=lay.total_devs,
        allowed_sources=tuple(range(chip_n_in)),
        x_um=0.0,
        y_um=0.0,
        gate_only_interblock=False,
    )
    flat_lay = FabricLayout.build(
        name=f"flattened_{lay.name}",
        chip_n_in=chip_n_in,
        chip_n_out=chip_n_out,
        blocks=[flat_blk],
        dev_pitch_um=lay.dev_pitch_um,
    )
    return BlockedGenome(
        layout=flat_lay,
        in_src=np.arange(chip_n_in, dtype=np.int32),
        active=genome.active.copy(),
        is_pmos=genome.is_pmos.copy(),
        g=g_flat,
        d=d_flat,
        s=s_flat,
        log_w=genome.log_w.copy(),
        log_l=genome.log_l.copy(),
    )


def make_transconductance_fabric(
    chip_n_in: int,
    chip_n_out: int,
    hidden_width: int = 0,
    rng: np.random.Generator | None = None,
    tech: ProcessTech = ProcessTech(),
    dev_pitch_um: float = 4.0,
) -> tuple[FabricLayout, BlockedGenome]:
    """Build a 1-node-per-neuron signed CMOS transconductance fabric (1L or 2L) as a standard BlockedGenome.

    Architecture (100% pure EKV MOSFETs + 2D physical wires, gate-isolated across layers => exact SPICE KCL):
      - Layer 0: `chip_n_in` compact 2T analog CMOS inverters producing complementary inputs xbar_j
                 (1 PMOS + 1 NMOS per input, sized gently for smooth grayscale analog inversion).
      - If hidden_width == 0 (1-Layer signed crossbar, `chip_n_in -> chip_n_out`):
          Layer 1: `chip_n_out` single-node KCL neurons. Each neuron has:
            * For every input j:
                - 1 PMOS (G=xbar_j, S=VDD, D=OUT) -> positive weight (+w: bright x_j pulls OUT UP!)
                - 1 NMOS (G=x_j,    S=GND, D=OUT) -> negative weight (-w: bright x_j pulls OUT DOWN!)
            * 1 bias PMOS (G=GND, S=VDD, D=OUT) + 1 bias NMOS (G=VDD, S=GND, D=OUT)
            (Black background pixels x_j=0, xbar_j=Vdd turn BOTH synapses OFF => near-zero static current!)
      - If hidden_width > 0 (2-Layer signed CMOS MLP, `chip_n_in -> hidden_width -> chip_n_out`):
          Layer 1: `hidden_width` transconductance neurons reading (x, xbar)
          Layer 2: `hidden_width` 2T analog inverters producing hbar_k
          Layer 3: `chip_n_out` transconductance neurons reading (h, hbar)
    """
    if rng is None:
        rng = np.random.default_rng(0)

    blocks: list[BlockSpec] = []
    # Track per-block wiring blueprints so we construct the exact BlockedGenome cleanly
    blueprints: list[tuple[str, int, list[int]]] = []

    def add_inverter_layer(layer_idx: int, src_signals: list[int], x_col: float) -> list[int]:
        """Add len(src_signals) 2T analog inverters; returns global signal indices of their outputs."""
        n_inv = len(src_signals)
        cols = max(1, int(math.ceil(n_inv / 16.0)))
        rows = max(1, int(math.ceil(n_inv / cols)))
        pitch = 2.0 * dev_pitch_um + 2.0
        out_sigs: list[int] = []
        sig_cursor = chip_n_in + sum(b.n_out for b in blocks)
        for idx, src in enumerate(src_signals):
            c = idx // rows
            r = idx % rows
            blocks.append(
                BlockSpec(
                    layer=layer_idx,
                    n_in=1,
                    n_int=0,
                    n_out=1,
                    n_dev=2,
                    allowed_sources=(src,),
                    x_um=x_col + c * pitch,
                    y_um=(r - 0.5 * (rows - 1)) * pitch,
                    gate_only_interblock=True,
                )
            )
            blueprints.append(("inv", 1, [src]))
            out_sigs.append(sig_cursor)
            sig_cursor += 1
        return out_sigs

    def add_xbar_layer(
        layer_idx: int,
        pos_srcs: list[int],
        neg_srcs: list[int],
        n_neurons: int,
        x_col: float,
    ) -> list[int]:
        """Add n_neurons 1-node KCL transconductance neurons reading pos_srcs (xbar) & neg_srcs (x)."""
        assert len(pos_srcs) == len(neg_srcs)
        d_in = len(pos_srcs)
        # Input port layout in each neuron block:
        #   ports 0..d_in-1      (local nodes 2 .. 2+d_in-1)       = neg_srcs (x_j -> NMOS gates)
        #   ports d_in..2*d_in-1 (local nodes 2+d_in .. 2+2*d_in-1)= pos_srcs (xbar_j -> PMOS gates)
        #   local node 2 + 2*d_in = OUT (the single free KCL node!)
        n_dev_b = 2 * d_in + 2  # d_in PMOS + d_in NMOS + 2 bias devices
        tile_side = max(1.0, math.ceil(math.sqrt(n_dev_b))) * dev_pitch_um + 4.0
        cols = max(1, int(math.ceil(n_neurons / 10.0)))
        rows = max(1, int(math.ceil(n_neurons / cols)))
        in_ports_src = list(neg_srcs) + list(pos_srcs)
        allowed = tuple(in_ports_src)

        out_sigs: list[int] = []
        sig_cursor = chip_n_in + sum(b.n_out for b in blocks)
        for ni in range(n_neurons):
            c = ni // rows
            r = ni % rows
            blocks.append(
                BlockSpec(
                    layer=layer_idx,
                    n_in=2 * d_in,
                    n_int=0,
                    n_out=1,
                    n_dev=n_dev_b,
                    allowed_sources=allowed,
                    x_um=x_col + c * tile_side,
                    y_um=(r - 0.5 * (rows - 1)) * tile_side,
                    gate_only_interblock=True,
                )
            )
            blueprints.append(("xbar", d_in, in_ports_src))
            out_sigs.append(sig_cursor)
            sig_cursor += 1
        return out_sigs

    primary_x = list(range(chip_n_in))
    xbar_sigs = add_inverter_layer(layer_idx=0, src_signals=primary_x, x_col=0.0)

    if hidden_width <= 0:
        add_xbar_layer(
            layer_idx=1,
            pos_srcs=xbar_sigs,
            neg_srcs=primary_x,
            n_neurons=chip_n_out,
            x_col=50.0,
        )
        name = f"xbar1L_{chip_n_in}x{chip_n_out}"
    else:
        h_sigs = add_xbar_layer(
            layer_idx=1,
            pos_srcs=xbar_sigs,
            neg_srcs=primary_x,
            n_neurons=hidden_width,
            x_col=50.0,
        )
        hbar_sigs = add_inverter_layer(layer_idx=2, src_signals=h_sigs, x_col=120.0)
        add_xbar_layer(
            layer_idx=3,
            pos_srcs=hbar_sigs,
            neg_srcs=h_sigs,
            n_neurons=chip_n_out,
            x_col=160.0,
        )
        name = f"xbar2L_{chip_n_in}x{hidden_width}x{chip_n_out}"

    layout = FabricLayout.build(
        name=name,
        chip_n_in=chip_n_in,
        chip_n_out=chip_n_out,
        blocks=blocks,
        dev_pitch_um=dev_pitch_um,
    )

    in_src = np.zeros(layout.total_in_ports, dtype=np.int32)
    active = np.ones(layout.total_devs, dtype=np.uint8)
    is_pmos = np.zeros(layout.total_devs, dtype=np.uint8)
    g = np.zeros(layout.total_devs, dtype=np.int32)
    d = np.zeros(layout.total_devs, dtype=np.int32)
    s = np.zeros(layout.total_devs, dtype=np.int32)
    log_w = np.zeros(layout.total_devs, dtype=np.float64)
    log_l = np.zeros(layout.total_devs, dtype=np.float64)

    for bi, (kind, d_in, port_srcs) in enumerate(blueprints):
        b = layout.blocks[bi]
        ioff = int(layout.block_in_off[bi])
        doff = int(layout.block_dev_off[bi])
        in_src[ioff : ioff + b.n_in] = port_srcs
        out_node = b.n_nodes - 1

        if kind == "inv":
            # Smooth analog CMOS inverter: PMOS (W=1.2u, L=0.5u) + NMOS (W=0.5u, L=0.5u)
            # PMOS: G=2, D=out_node, S=VDD(1)
            is_pmos[doff] = 1
            g[doff], d[doff], s[doff] = 2, out_node, 1
            log_w[doff], log_l[doff] = np.log(1.25), np.log(0.50)
            # NMOS: G=2, D=out_node, S=GND(0)
            is_pmos[doff + 1] = 0
            g[doff + 1], d[doff + 1], s[doff + 1] = 2, out_node, 0
            log_w[doff + 1], log_l[doff + 1] = np.log(0.50), np.log(0.50)
        else:
            # Transconductance neuron:
            # Balanced initial sizing (PMOS W ~ 2.5x NMOS W to match kp_n/kp_p=2.5!)
            # Small random symmetry breaking so Adam-ES starts right near Vdd/2 (CE ~ ln(10))!
            cur = doff
            for j in range(d_in):
                # Positive-weight PMOS: G = xbar_j (node 2 + d_in + j), D = out_node, S = VDD(1)
                is_pmos[cur] = 1
                g[cur] = 2 + d_in + j
                d[cur] = out_node
                s[cur] = 1
                log_w[cur] = np.log(0.90) + rng.normal(0.0, 0.10)
                log_l[cur] = np.log(1.00) + rng.normal(0.0, 0.08)
                cur += 1

                # Negative-weight NMOS: G = x_j (node 2 + j), D = out_node, S = GND(0)
                is_pmos[cur] = 0
                g[cur] = 2 + j
                d[cur] = out_node
                s[cur] = 0
                log_w[cur] = np.log(0.38) + rng.normal(0.0, 0.10)
                log_l[cur] = np.log(1.00) + rng.normal(0.0, 0.08)
                cur += 1

            # Learned bias pair (always-ON weak PMOS pull-up + NMOS pull-down)
            is_pmos[cur] = 1
            g[cur], d[cur], s[cur] = 0, out_node, 1  # G=GND -> PMOS always ON
            log_w[cur], log_l[cur] = np.log(1.20), np.log(1.00)
            cur += 1

            is_pmos[cur] = 0
            g[cur], d[cur], s[cur] = 1, out_node, 0  # G=VDD -> NMOS always ON
            log_w[cur], log_l[cur] = np.log(0.50), np.log(1.00)

    np.clip(log_w, np.log(tech.w_min), np.log(tech.w_max), out=log_w)
    np.clip(log_l, np.log(tech.l_min), np.log(tech.l_max), out=log_l)

    genome = BlockedGenome(
        layout=layout,
        in_src=in_src,
        active=active,
        is_pmos=is_pmos,
        g=g,
        d=d,
        s=s,
        log_w=log_w,
        log_l=log_l,
    )
    return layout, genome


def compact_xbar_to_flat(
    genome: BlockedGenome,
    spare_devs: int = 24,
    rng: np.random.Generator | None = None,
    tech: ProcessTech = ProcessTech(),
) -> BlockedGenome:
    """Relax a pruned transconductance crossbar into ONE completely unconstrained flat array!

    1. Automatically prunes any 2T input/hidden inverter whose output signal is no longer read
       by any active downstream transistor (removing dead wire & inverter static/dynamic energy).
    2. Flattens all surviving active MOSFETs into a single flat block (`n_blocks = 1`),
       preserving exact DC KCL voltages while adding `spare_devs` inactive slots so free-form
       3D NSGA-II evolution can rewire pins, bypass inverters, share nodes, or add devices freely!
    """
    if rng is None:
        rng = np.random.default_rng(0)

    lay = genome.layout
    chip_n_in = lay.chip_n_in
    chip_n_out = lay.chip_n_out
    chip_out_sig_start = lay.total_sigs - chip_n_out

    # Step 1: Identify which upstream block output signals are actually read by active gates downstream
    used_sigs: set[int] = set(range(chip_out_sig_start, lay.total_sigs))
    # Walk layers in reverse so multi-layer dead signals cascade cleanly
    for bi in range(lay.n_blocks - 1, -1, -1):
        b = lay.blocks[bi]
        soff = int(lay.block_sig_off[bi])
        if not any((soff + o) in used_sigs for o in range(b.n_out)):
            continue
        doff = int(lay.block_dev_off[bi])
        ioff = int(lay.block_in_off[bi])
        for m_loc in range(b.n_dev):
            m = doff + m_loc
            if not genome.active[m] or genome.d[m] == genome.s[m]:
                continue
            for node in (int(genome.g[m]), int(genome.d[m]), int(genome.s[m])):
                if 2 <= node < 2 + b.n_in:
                    src = int(genome.in_src[ioff + (node - 2)])
                    if src >= chip_n_in:
                        used_sigs.add(src - chip_n_in)

    # Step 2: Allocate flat global node indices ONLY for used intermediate signals + final outputs
    next_free = 2 + chip_n_in
    sig_to_global: dict[int, int] = {}
    for sig_id in sorted(used_sigs):
        if sig_id < chip_out_sig_start:
            sig_to_global[sig_id] = next_free
            next_free += 1
    for o in range(chip_n_out):
        sig_to_global[chip_out_sig_start + o] = next_free
        next_free += 1
    n_int_flat = next_free - (2 + chip_n_in) - chip_n_out

    # Step 3: Collect all surviving active transistors from used blocks
    devs: list[tuple[int, int, int, int, float, float]] = []
    for bi, b in enumerate(lay.blocks):
        soff = int(lay.block_sig_off[bi])
        if not any((soff + o) in used_sigs for o in range(b.n_out)):
            continue
        doff = int(lay.block_dev_off[bi])
        ioff = int(lay.block_in_off[bi])

        local_to_global: dict[int, int] = {0: 0, 1: 1}
        for j in range(b.n_in):
            src = int(genome.in_src[ioff + j])
            if src < chip_n_in:
                local_to_global[2 + j] = 2 + src
            elif (src - chip_n_in) in sig_to_global:
                local_to_global[2 + j] = sig_to_global[src - chip_n_in]
        out_start = b.n_nodes - b.n_out
        for o in range(b.n_out):
            if (soff + o) in sig_to_global:
                local_to_global[out_start + o] = sig_to_global[soff + o]

        for m_loc in range(b.n_dev):
            m = doff + m_loc
            if not genome.active[m] or genome.d[m] == genome.s[m]:
                continue
            gm, dm, sm = int(genome.g[m]), int(genome.d[m]), int(genome.s[m])
            if gm in local_to_global and dm in local_to_global and sm in local_to_global:
                devs.append(
                    (
                        int(genome.is_pmos[m]),
                        local_to_global[gm],
                        local_to_global[dm],
                        local_to_global[sm],
                        float(genome.log_w[m]),
                        float(genome.log_l[m]),
                    )
                )

    total_m = len(devs) + spare_devs
    flat_blk = BlockSpec(
        layer=0,
        n_in=chip_n_in,
        n_int=n_int_flat,
        n_out=chip_n_out,
        n_dev=total_m,
        allowed_sources=tuple(range(chip_n_in)),
        x_um=0.0,
        y_um=0.0,
        gate_only_interblock=False,
    )
    flat_lay = FabricLayout.build(
        name=f"hybrid_flat_{total_m}T",
        chip_n_in=chip_n_in,
        chip_n_out=chip_n_out,
        blocks=[flat_blk],
        dev_pitch_um=lay.dev_pitch_um,
    )

    active = np.zeros(total_m, dtype=np.uint8)
    is_pmos = np.zeros(total_m, dtype=np.uint8)
    g_arr = np.zeros(total_m, dtype=np.int32)
    d_arr = np.zeros(total_m, dtype=np.int32)
    s_arr = np.zeros(total_m, dtype=np.int32)
    log_w = np.full(total_m, np.log(0.6), dtype=np.float64)
    log_l = np.full(total_m, np.log(0.6), dtype=np.float64)

    for i, (ip, gn, dn, sn, lw, ll) in enumerate(devs):
        active[i] = 1
        is_pmos[i] = ip
        g_arr[i] = gn
        d_arr[i] = dn
        s_arr[i] = sn
        log_w[i] = lw
        log_l[i] = ll

    # Initialize spare slots as inactive placeholders ready for evolution to activate
    n_nodes = flat_blk.n_nodes
    for i in range(len(devs), total_m):
        active[i] = 0
        is_pmos[i] = np.uint8(rng.random() < 0.5)
        g_arr[i] = int(rng.integers(2, n_nodes))
        d_arr[i] = int(rng.integers(2 + chip_n_in, n_nodes))
        s_arr[i] = 1 if is_pmos[i] else 0
        log_w[i] = float(rng.uniform(np.log(tech.w_min), np.log(2.0)))
        log_l[i] = float(rng.uniform(np.log(tech.l_min), np.log(1.5)))

    return BlockedGenome(
        layout=flat_lay,
        in_src=np.arange(chip_n_in, dtype=np.int32),
        active=active,
        is_pmos=is_pmos,
        g=g_arr,
        d=d_arr,
        s=s_arr,
        log_w=log_w,
        log_l=log_l,
    )
