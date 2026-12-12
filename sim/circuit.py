"""Mask-level CMOS transistor array representation and batched KCL DC nodal solver.

Node index convention:
  0                 : GND (0 V)
  1                 : VDD (V_dd)
  2 .. 2+n_in-1     : Driven input nodes
  2+n_in .. N-1     : Free internal nodes + output nodes (last n_out nodes are outputs)
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import numpy as np

from .ekv import (
    ProcessTech,
    PVTSample,
    compute_effective_device_params,
    ekv_currents_and_derivs,
)


@dataclass
class CircuitGenome:
    """Mask-level parameterization of a CMOS transistor array."""

    n_in: int
    n_out: int
    n_int: int
    active: np.ndarray     # (M,) bool
    is_pmos: np.ndarray    # (M,) bool
    g: np.ndarray          # (M,) int32 gate node index
    d: np.ndarray          # (M,) int32 drain node index
    s: np.ndarray          # (M,) int32 source node index
    log_w: np.ndarray      # (M,) float64 ln(W in um)
    log_l: np.ndarray      # (M,) float64 ln(L in um)

    @property
    def n_devices(self) -> int:
        return int(self.active.shape[0])

    @property
    def n_active(self) -> int:
        return int(np.sum(self.active))

    @property
    def n_fixed(self) -> int:
        return 2 + self.n_in

    @property
    def n_free(self) -> int:
        return self.n_int + self.n_out

    @property
    def n_nodes(self) -> int:
        return 2 + self.n_in + self.n_int + self.n_out

    @property
    def input_nodes(self) -> range:
        return range(2, 2 + self.n_in)

    @property
    def output_nodes(self) -> range:
        return range(self.n_nodes - self.n_out, self.n_nodes)

    @property
    def w_um(self) -> np.ndarray:
        return np.exp(self.log_w)

    @property
    def l_um(self) -> np.ndarray:
        return np.exp(self.log_l)

    @property
    def active_area_um2(self) -> float:
        if not np.any(self.active):
            return 0.0
        return float(np.sum(np.exp(self.log_w[self.active] + self.log_l[self.active])))

    def copy(self) -> CircuitGenome:
        return CircuitGenome(
            n_in=self.n_in,
            n_out=self.n_out,
            n_int=self.n_int,
            active=self.active.copy(),
            is_pmos=self.is_pmos.copy(),
            g=self.g.copy(),
            d=self.d.copy(),
            s=self.s.copy(),
            log_w=self.log_w.copy(),
            log_l=self.log_l.copy(),
        )

    @classmethod
    def random(
        cls,
        rng: np.random.Generator,
        n_in: int,
        n_out: int,
        n_int: int,
        n_devices: int,
        active_prob: float = 0.75,
        tech: ProcessTech = ProcessTech(),
    ) -> CircuitGenome:
        """Create a random mask-level transistor array."""
        n_nodes = 2 + n_in + n_int + n_out
        active = rng.random(n_devices) < active_prob
        if not np.any(active):
            active[0] = True
        is_pmos = rng.random(n_devices) < 0.5

        g = rng.integers(0, n_nodes, size=n_devices, dtype=np.int32)
        d = rng.integers(0, n_nodes, size=n_devices, dtype=np.int32)
        s = rng.integers(0, n_nodes, size=n_devices, dtype=np.int32)

        # Avoid trivial dead devices (d == s) on initialization
        same = d == s
        while np.any(same):
            s[same] = rng.integers(0, n_nodes, size=int(np.sum(same)), dtype=np.int32)
            same = d == s

        log_w = rng.uniform(np.log(tech.w_min), np.log(min(tech.w_max, 4.0)), size=n_devices)
        log_l = rng.uniform(np.log(tech.l_min), np.log(min(tech.l_max, 1.5)), size=n_devices)

        return cls(
            n_in=n_in,
            n_out=n_out,
            n_int=n_int,
            active=active,
            is_pmos=is_pmos,
            g=g,
            d=d,
            s=s,
            log_w=log_w,
            log_l=log_l,
        )

    def has_signal_path(self, require_all_inputs: bool = False) -> bool:
        """Zero-cost structural pre-filter: check if signal can propagate inputs -> outputs.

        A transistor with d != s couples:
          G -> D, G -> S (transconductance)
          D <-> S        (channel conduction)
        Voltage rails (GND=0, VDD=1) and driven inputs act as fixed voltage sources
        (signals do not propagate *through* a fixed voltage rail).
        """
        n_nodes = self.n_nodes
        n_fixed = self.n_fixed
        adj: list[list[int]] = [[] for _ in range(n_nodes)]

        act_idx = np.flatnonzero(self.active)
        for m in act_idx:
            gm = int(self.g[m])
            dm = int(self.d[m])
            sm = int(self.s[m])
            if dm == sm:
                continue
            # Gate controls channel terminals that are free nodes
            if dm >= n_fixed:
                adj[gm].append(dm)
            if sm >= n_fixed:
                adj[gm].append(sm)
            # Channel couples D and S (only forward into free nodes)
            if sm >= n_fixed:
                adj[dm].append(sm)
            if dm >= n_fixed:
                adj[sm].append(dm)

        outputs = set(self.output_nodes)

        def reachable_from(starts: list[int]) -> set[int]:
            visited = set(starts)
            q = deque(starts)
            while q:
                u = q.popleft()
                for v in adj[u]:
                    if v not in visited:
                        visited.add(v)
                        q.append(v)
            return visited

        all_reach = reachable_from(list(self.input_nodes))
        if not outputs.issubset(all_reach):
            return False

        if require_all_inputs:
            for inp in self.input_nodes:
                if not (reachable_from([inp]) & outputs):
                    return False

        return True


@dataclass
class SolveResult:
    """Result of batched DC nodal solve over (K corners, B input samples)."""

    v_out: np.ndarray        # (K, B, n_out) output node voltages (V)
    v_nodes: np.ndarray      # (K, B, n_nodes) full node voltages (V)
    p_static: np.ndarray     # (K, B) static power drawn from VDD + input drivers (W)
    converged: np.ndarray    # (K, B) bool convergence mask
    max_resid: np.ndarray    # (K, B) max |KCL residual| (A)
    iters: int               # Newton iterations executed


def solve_dc(
    genome: CircuitGenome,
    x_in: np.ndarray,
    pvt: PVTSample,
    tech: ProcessTech = ProcessTech(),
    ratiometric_inputs: bool = True,
    max_iters: int = 40,
    tol_i: float = 1e-11,
    tol_v: float = 1e-4,
    max_step: float = 0.25,
) -> SolveResult:
    """Solve KCL DC equilibrium for (K PVT corners x B input vectors) simultaneously.

    Args:
      genome: Mask-level CMOS circuit.
      x_in: Input array of shape (B, n_in).
            If ratiometric_inputs=True, x_in in [0, 1] is scaled by each corner's Vdd.
            If ratiometric_inputs=False, x_in is interpreted directly as Volts.
      pvt: Batch of K random PVT realizations (with n_devices >= genome.n_devices).
      tech: Process technology parameters.
    """
    x_in = np.asarray(x_in, dtype=np.float64)
    if x_in.ndim == 1:
        x_in = x_in[None, :]
    B, n_in = x_in.shape
    assert n_in == genome.n_in, f"Expected {genome.n_in} inputs, got {n_in}"

    K = pvt.n_corners
    S = K * B
    n_fixed = genome.n_fixed
    n_free = genome.n_free
    n_nodes = genome.n_nodes

    # Broadcast Vdd to (S,)
    vdd_kb = np.broadcast_to(pvt.vdd[:, None], (K, B))
    vdd_s = vdd_kb.reshape(S)

    # Full node voltage tensor V: (S, n_nodes)
    V = np.empty((S, n_nodes), dtype=np.float64)
    V[:, 0] = 0.0
    V[:, 1] = vdd_s
    if ratiometric_inputs:
        v_in_kb = x_in[None, :, :] * pvt.vdd[:, None, None]
    else:
        v_in_kb = np.broadcast_to(x_in[None, :, :], (K, B, n_in))
    V[:, 2:n_fixed] = v_in_kb.reshape(S, n_in)

    # Initialize free nodes at Vdd / 2
    V[:, n_fixed:] = 0.5 * vdd_s[:, None]

    # Slice only active, non-degenerate (d != s) transistors
    valid_mask = genome.active & (genome.d != genome.s)
    act_idx = np.flatnonzero(valid_mask)
    M_act = len(act_idx)

    if M_act == 0:
        v_nodes = V.reshape(K, B, n_nodes)
        return SolveResult(
            v_out=v_nodes[:, :, -genome.n_out :],
            v_nodes=v_nodes,
            p_static=np.zeros((K, B), dtype=np.float64),
            converged=np.ones((K, B), dtype=bool),
            max_resid=np.zeros((K, B), dtype=np.float64),
            iters=0,
        )

    # Slice PVT local mismatch to match active devices
    pvt_act = PVTSample(
        temp_k=pvt.temp_k,
        vdd=pvt.vdd,
        ut=pvt.ut,
        dvth_global_n=pvt.dvth_global_n,
        dvth_global_p=pvt.dvth_global_p,
        dbeta_global_n=pvt.dbeta_global_n,
        dbeta_global_p=pvt.dbeta_global_p,
        z_vth_local=pvt.z_vth_local[:, act_idx],
        z_beta_local=pvt.z_beta_local[:, act_idx],
    )

    eff_km = compute_effective_device_params(
        is_pmos=genome.is_pmos[act_idx],
        w_um=np.exp(genome.log_w[act_idx]),
        l_um=np.exp(genome.log_l[act_idx]),
        pvt=pvt_act,
        tech=tech,
    )

    # Broadcast effective device params from (K, M_act) -> (S, M_act)
    eff_s = {}
    for key, val in eff_km.items():
        if val.shape[0] == 1:
            eff_s[key] = val  # (1, M_act) broadcasts cleanly with (S, M_act)
        else:
            eff_s[key] = np.repeat(val, B, axis=0)

    g_idx = genome.g[act_idx]
    d_idx = genome.d[act_idx]
    s_idx = genome.s[act_idx]

    # Precompute free-node index lists for fast Jacobian assembly
    # Tuples of (m, gi_free, di_free, si_free) where -1 means fixed node
    g_free = g_idx - n_fixed
    d_free = d_idx - n_fixed
    s_free = s_idx - n_fixed
    topo_ops = [
        (m, int(g_free[m]), int(d_free[m]), int(s_free[m]))
        for m in range(M_act)
        if (d_free[m] >= 0 or s_free[m] >= 0)
    ]

    gmin = tech.gmin

    # Pure voltage-limited Newton first; only damp samples that fail to settle early
    eye_n = np.eye(n_free, dtype=np.float64)[None, :, :]  # (1, N_free, N_free)

    F = np.empty((S, n_free), dtype=np.float64)
    J = np.empty((S, n_free, n_free), dtype=np.float64)
    diag_idx = np.arange(n_free)

    converged = np.zeros((S,), dtype=bool)
    max_resid = np.full((S,), np.inf, dtype=np.float64)
    max_dv = np.full((S,), np.inf, dtype=np.float64)
    iters_done = 0

    for it in range(max_iters):
        iters_done = it + 1

        vg = V[:, g_idx]
        vd = V[:, d_idx]
        vs = V[:, s_idx]

        ids, dids_dvg, dids_dvd, dids_dvs = ekv_currents_and_derivs(vg, vd, vs, eff_s)

        # Assemble KCL residual F and Jacobian J
        # Tiny SPICE-standard GMIN leakage to GND (substrate) prevents singular floating nodes
        # without giving evolution an artificial Vdd/2 voltage reference.
        F[:] = gmin * V[:, n_fixed:]
        J.fill(0.0)
        J[:, diag_idx, diag_idx] = gmin

        for m, gi, di, si in topo_ops:
            im = ids[:, m]
            gm_m = dids_dvg[:, m]
            gd_m = dids_dvd[:, m]
            gs_m = dids_dvs[:, m]

            if di >= 0:
                F[:, di] += im
                J[:, di, di] += gd_m
                if gi >= 0:
                    J[:, di, gi] += gm_m
                if si >= 0:
                    J[:, di, si] += gs_m

            if si >= 0:
                F[:, si] -= im
                J[:, si, si] -= gs_m
                if gi >= 0:
                    J[:, si, gi] -= gm_m
                if di >= 0:
                    J[:, si, di] -= gd_m

        max_resid = np.max(np.abs(F), axis=1)

        if it > 0:
            converged = (max_resid < tol_i) & (max_dv < tol_v)
            if np.all(converged):
                break

        # Tiny numerical jitter on diagonal; add mild step relaxation only if cycling late
        reg = 1e-12 if it < 20 else 1e-8
        step_relax = 1.0 if it < 20 else 0.5
        cur_max_step = max_step if it < 25 else max_step * 0.5

        J_reg = J + reg * eye_n
        try:
            dV = np.linalg.solve(J_reg, -F[:, :, None])[:, :, 0]
        except np.linalg.LinAlgError:
            J_reg = J + 1e-5 * eye_n
            dV = np.linalg.solve(J_reg, -F[:, :, None])[:, :, 0]

        # Per-node voltage-step limiting (SPICE-style fetlim):
        # Prevents a single subthreshold/high-impedance node from stalling strongly driven nodes.
        max_dv = np.max(np.abs(dV), axis=1)
        dV_step = np.clip(dV * step_relax, -cur_max_step, cur_max_step)
        dV_step[converged] = 0.0
        V[:, n_fixed:] += dV_step

        # By the maximum principle for passive-channel MOSFET networks,
        # all DC equilibria with inputs in [0, Vdd] lie strictly in [0, Vdd].
        np.clip(V[:, n_fixed:], 0.0, vdd_s[:, None], out=V[:, n_fixed:])

    # Final evaluation for exact power & residual at final voltages
    vg = V[:, g_idx]
    vd = V[:, d_idx]
    vs = V[:, s_idx]
    ids, _, _, _ = ekv_currents_and_derivs(vg, vd, vs, eff_s)

    # Recompute final KCL residual
    F[:] = gmin * V[:, n_fixed:]
    for m, gi, di, si in topo_ops:
        im = ids[:, m]
        if di >= 0:
            F[:, di] += im
        if si >= 0:
            F[:, si] -= im
    max_resid = np.max(np.abs(F), axis=1)
    converged = np.isfinite(max_resid) & (max_resid < tol_i * 10.0)

    # Compute static power drawn from VDD and input voltage sources
    # Current leaving fixed node f is sum(+ids where d==f) + sum(-ids where s==f)
    p_static_s = np.zeros((S,), dtype=np.float64)
    for f_node in range(1, n_fixed):  # VDD (1) and all input drivers (2..n_fixed-1)
        i_out_f = np.zeros((S,), dtype=np.float64)
        for m in range(M_act):
            if d_idx[m] == f_node:
                i_out_f += ids[:, m]
            if s_idx[m] == f_node:
                i_out_f -= ids[:, m]
        # Power sourced by rail/driver (count abs current * Vdd as conservative worst-case driver power)
        p_static_s += np.abs(i_out_f) * vdd_s

    v_nodes = V.reshape(K, B, n_nodes)
    return SolveResult(
        v_out=v_nodes[:, :, -genome.n_out :],
        v_nodes=v_nodes,
        p_static=p_static_s.reshape(K, B),
        converged=converged.reshape(K, B),
        max_resid=max_resid.reshape(K, B),
        iters=iters_done,
    )
