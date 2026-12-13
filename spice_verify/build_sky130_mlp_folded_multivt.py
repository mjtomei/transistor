#!/usr/bin/env python3
"""Compacted & 2x-Folded 0-DRC SkyWater SKY130A 130nm Physical Layout + True 3D R+C+Cc PEX
Generator for 2-Layer Wave-19 Analog CMOS MLPs (Zero Retraining!).

Major Physical Optimizations over build_sky130_mlp_fullchip.py (6.37 mm^2 -> ~1.5 mm^2):
  1. Joint (N, P) Column Packing + Zero-Channel Local Inverters:
       - Co-locates each input signal f (x_f and xb_f) in the SAME column (max 8 M4 tracks/col),
         placing inv(f) directly at the end of that column on the SAME M4 tracks.
       - Eliminates all 8 global inverter M4 tracks/col -> COL_W drops 15.60 um -> 7.50 um (2.08x)!
       - Eliminates the 500-track (~460 um) cross-chip horizontal inverter routing channel completely!
  2. Multi-Finger Folding of Tall FETs (W_f <= 4.0-4.5 um):
       - Folds tall inverter PMOS/NMOS (W=12/8/6 um) and tall crossbar NMOS (W=4.5..8 um)
         into nf=2..3 fingers with staggered M2 S/D straps inside cached PCell subcells.
       - Cuts row heights AND eliminates 100% of LU.3 (>15 um tap spacing) cleanly with 0 mid-row taps!
  3. Standard-Cell Flipped Row Pairs (Shared VDD/VSS Rails & Shared N-Well):
       - Adjacent neuron rows alternate N-P / P-N, halving VDD/VSS rails and N-well stripes
         and cutting neuron row pitch ~22 um -> ~14-15 um.
  4. Center-Fed Summing Rails + Center M4 Spine + Optional 2x Bank Folding (--fold-banks 1|2):
       - fold=1: Left Half-Bank + Center Spine + Right Half-Bank (square ~1.25 x 1.25 mm),
                 L1 centered directly above L0; every hidden rail h_c tapped at its horizontal center.
       - fold=2: 2x vertically stacked Half-Banks (Bank A bottom, L1 middle, Bank B top) sharing
                 one continuous Center Spine; every h_c has two ~350 um center-fed half-rails.
       - Neurons are ordered by drive strength (gm) so weakest/highest-R_out neurons sit closest
         to L1, and every h_c M3 rail is trimmed to its active column span.
  5. Hardened M5 PDN + Automated Signoff Assertions:
       - 4.0-6.0 um M5 VDD/VSS trunks every 12 cols + flanking spine + edges, 40-60 um M5 buses.
       - Verifies Magic drc(full) == 0, Netgen LVS 100% unique match, and full extresist R+C+Cc PEX.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import time
from pathlib import Path

import numpy as np

from sim.ekv import get_pdk
from sim.cuda_conv_sim import CudaConvNet, ConvSpec

REPO_ROOT = Path(__file__).resolve().parents[1]


def run_in_eda(cmd: str, work_dir: Path, timeout: int = 3600) -> subprocess.CompletedProcess:
    rel = str(work_dir.resolve().relative_to(REPO_ROOT.resolve()))
    return subprocess.run(
        [
            "docker", "run", "--rm", "--user", f"{os.getuid()}:{os.getgid()}",
            "-v", f"{REPO_ROOT.resolve()}:/work",
            "-w", f"/work/{rel}",
            "hpretl/iic-osic-tools:latest", "--skip", "bash", "-lc",
            f"HOME=/tmp {cmd}",
        ],
        capture_output=True, text=True, timeout=timeout,
    )


SKY130_SUBCKT_MAP = {
    (False, "lvt"): "sky130_fd_pr__nfet_01v8_lvt",
    (False, "rvt"): "sky130_fd_pr__nfet_01v8",
    (False, "hvt"): "sky130_fd_pr__nfet_01v8",
    (True, "lvt"): "sky130_fd_pr__pfet_01v8_lvt",
    (True, "rvt"): "sky130_fd_pr__pfet_01v8",
    (True, "hvt"): "sky130_fd_pr__pfet_01v8_hvt",
}


def legal_sky130(w_um: float, l_um: float, is_p: bool, vt: str = "lvt") -> tuple[float, float]:
    l_min = 0.35 if (is_p and vt == "lvt") else 0.15
    l_s = max(l_min, min(4.0, round(l_um / 0.01) * 0.01))
    w_s = max(0.42, min(20.0, round(w_um / 0.01) * 0.01))
    return w_s, l_s


def choose_fingers(w_um: float, max_finger_w: float = 4.0) -> tuple[int, float]:
    """Fold W into nf equal fingers with exact 0.01um grid width (nf * w_f == w_um when possible)."""
    if w_um <= max_finger_w + 1e-6:
        return 1, round(w_um, 2)
    # Prefer exact divisibility on 0.01um grid with w_f <= max_finger_w + 0.50
    for nf in range(2, 9):
        wf = round((w_um / nf) / 0.01) * 0.01
        if wf <= max_finger_w + 0.50 + 1e-6 and abs(wf * nf - w_um) < 1e-5:
            return nf, wf
    nf = max(1, int(math.ceil(w_um / max_finger_w - 1e-9)))
    wf = round((w_um / nf) / 0.01) * 0.01
    return nf, wf


def pack_joint_by_tracks(L: dict, max_tracks: int = 8) -> list[dict]:
    """Co-locate each signal f (both x_f and xb_f) in the same column; <= max_tracks M4 wires/col."""
    n_rows: dict[int, set[int]] = {}
    p_rows: dict[int, set[int]] = {}
    for nr in L["neurons"]:
        co = nr["co"]
        for d in nr["nmos"]:
            n_rows.setdefault(d["f"], set()).add(co)
        for d in nr["pmos"]:
            p_rows.setdefault(d["f"], set()).add(co)
    all_sigs = sorted(set(n_rows) | set(p_rows))
    all_sigs.sort(
        key=lambda f: (
            -(len(n_rows.get(f, set())) + len(p_rows.get(f, set()))),
            -max(len(n_rows.get(f, set())), len(p_rows.get(f, set()))),
            f,
        )
    )
    cols: list[dict] = []
    for f in all_sigs:
        nr_s = n_rows.get(f, set())
        pr_s = p_rows.get(f, set())
        has_p = len(pr_s) > 0
        need = 2 if has_p else 1
        placed = False
        for c in cols:
            if c["trks_used"] + need <= max_tracks and not (c["occ_n"] & nr_s) and not (c["occ_p"] & pr_s):
                c["occ_n"] |= nr_s
                c["occ_p"] |= pr_s
                t0 = c["trks_used"]
                c["trks_used"] += need
                c["sigs"].append({"f": f, "t_n": t0, "t_p": (t0 + 1) if has_p else None})
                placed = True
                break
        if not placed:
            cols.append({
                "occ_n": set(nr_s),
                "occ_p": set(pr_s),
                "trks_used": need,
                "sigs": [{"f": f, "t_n": 0, "t_p": 1 if has_p else None}],
            })
    return cols


def pack_horizontal_channel(segments: list[tuple[str, float, float]], margin: float = 1.05) -> tuple[int, dict[str, int]]:
    tracks: list[list[tuple[float, float]]] = []
    net_track: dict[str, int] = {}
    for name, x1, x2 in sorted(segments, key=lambda s: (min(s[1], s[2]), max(s[1], s[2]))):
        lo, hi = min(x1, x2), max(x1, x2)
        placed = False
        for ti, segs in enumerate(tracks):
            if all(hi + margin <= s_lo or lo >= s_hi + margin for s_lo, s_hi in segs):
                segs.append((lo, hi))
                net_track[name] = ti
                placed = True
                break
        if not placed:
            tracks.append([(lo, hi)])
            net_track[name] = len(tracks) - 1
    return len(tracks), net_track


def extract_mlp_spec(ckpt_path: str) -> dict:
    ck = np.load(ckpt_path, allow_pickle=True)
    vdd = float(ck["vdd_nom"])
    dims = [int(x) for x in ck["dims"]]
    if len(dims) != 3:
        raise ValueError(f"Expected 2-layer MLP dims [784, H, 10], got {dims}")
    tech = get_pdk("sky130", vdd_nom=vdd)
    specs = [ConvSpec(dims[1], 28, 28, stride=1)] + [
        ConvSpec(dims[i + 1], 1, 1, stride=1) for i in range(1, len(dims) - 1)
    ]
    net = CudaConvNet.create("sky130_mlp", (1, 28, 28), specs, np.random.default_rng(1), tech=tech)
    net.active[:] = ck["active"]
    net.log_w[:] = ck["log_w"]
    net.log_l[:] = ck["log_l"]
    net.refresh_wire_parasitics()
    w_all = np.exp(net.log_w.astype(np.float64))
    l_all = np.exp(net.log_l.astype(np.float64))

    inv_vt_n = [str(x) for x in ck["inv_vt_n"].tolist()] if "inv_vt_n" in ck else ["lvt", "lvt"]
    inv_vt_p = [str(x) for x in ck["inv_vt_p"].tolist()] if "inv_vt_p" in ck else ["lvt", "lvt"]
    layers = []
    for li, d in enumerate(net.descs):
        sp = 2 * d.fan_in + 2
        ivn, ivp = inv_vt_n[li], inv_vt_p[li]
        inv_wp, inv_lp = legal_sky130(float(w_all[d.inv_param_off]), float(l_all[d.inv_param_off]), True, ivp)
        inv_wn, inv_ln = legal_sky130(float(w_all[d.inv_param_off + 1]), float(l_all[d.inv_param_off + 1]), False, ivn)
        nr_vt_n = [str(x) for x in ck[f"neuron_vt_n_l{li}"].tolist()] if f"neuron_vt_n_l{li}" in ck else ["lvt"] * d.c_out
        nr_vt_p = [str(x) for x in ck[f"neuron_vt_p_l{li}"].tolist()] if f"neuron_vt_p_l{li}" in ck else ["lvt"] * d.c_out
        neurons = []
        used_p_in: set[int] = set()
        used_n_in: set[int] = set()
        for co in range(d.c_out):
            base = d.xbar_param_off + co * sp
            vtn, vtp = nr_vt_n[co], nr_vt_p[co]
            pmos, nmos = [], []
            for f in range(d.fan_in):
                mp = base + 2 * f
                if net.active[mp]:
                    ws, ls = legal_sky130(float(w_all[mp]), float(l_all[mp]), True, vtp)
                    pmos.append({"f": f, "w": ws, "l": ls})
                    used_p_in.add(f)
                mn = base + 2 * f + 1
                if net.active[mn]:
                    ws, ls = legal_sky130(float(w_all[mn]), float(l_all[mn]), False, vtn)
                    nmos.append({"f": f, "w": ws, "l": ls})
                    used_n_in.add(f)
            bp = base + 2 * d.fan_in
            bn = base + 2 * d.fan_in + 1
            bp_wl = legal_sky130(float(w_all[bp]), float(l_all[bp]), True, vtp) if net.active[bp] else None
            bn_wl = legal_sky130(float(w_all[bn]), float(l_all[bn]), False, vtn) if net.active[bn] else None
            neurons.append({"co": co, "vt_n": vtn, "vt_p": vtp, "pmos": pmos, "nmos": nmos, "bp": bp_wl, "bn": bn_wl})
        layers.append({
            "li": li, "din": d.fan_in, "cout": d.c_out,
            "inv_vt_n": ivn, "inv_vt_p": ivp,
            "inv_wp": inv_wp, "inv_lp": inv_lp, "inv_wn": inv_wn, "inv_ln": inv_ln,
            "used_p_in": sorted(used_p_in), "used_n_in": sorted(used_n_in),
            "neurons": neurons,
            "sim_inv_wire_um": float(d.inv_wire_um), "sim_out_wire_um": float(d.out_wire_um),
        })
    return {"vdd": vdd, "dims": dims, "layers": layers}


def make_symmetric_grid(
    n_left_max: int,
    n_right_max: int,
    col_w: float,
    pwr_alley_w: float,
    pwr_alley_every: int,
    spine_w: float,
) -> dict:
    """Build a unified X-coordinate grid centered on a vertical M4 Center Spine.

    Columns are indexed outward from the Center Spine:
      - Right columns: r = 0, 1, ..., n_right_max - 1 (r=0 is immediately right of spine's right PDN alley)
      - Left columns:  l = 0, 1, ..., n_left_max - 1  (l=0 is immediately left of spine's left PDN alley)

    PDN alleys (each of width pwr_alley_w) are placed:
      - Flanking the spine on BOTH sides (left & right of spine)
      - Every pwr_alley_every columns outward on both sides
      - At the outermost left and right chip edges!
    """
    # Compute right-side columns & alleys relative to x_spine_r = 0 first, then shift so x_min = 1.0
    right_col_xl: list[float] = []
    right_alley_xl: list[float] = []
    x = 0.0
    # Alley immediately right of spine
    right_alley_xl.append(x)
    x += pwr_alley_w
    for r in range(n_right_max):
        if r > 0 and r % pwr_alley_every == 0:
            right_alley_xl.append(x)
            x += pwr_alley_w
        right_col_xl.append(x)
        x += col_w
    # Outermost right edge alley
    right_alley_xl.append(x)
    x += pwr_alley_w
    x_rel_max = x

    # Compute left-side columns & alleys going leftward from x_spine_l = -spine_w
    left_col_xl: list[float] = []
    left_alley_xl: list[float] = []
    x = -spine_w
    # Alley immediately left of spine
    x -= pwr_alley_w
    left_alley_xl.append(x)
    for l in range(n_left_max):
        if l > 0 and l % pwr_alley_every == 0:
            x -= pwr_alley_w
            left_alley_xl.append(x)
        x -= col_w
        left_col_xl.append(x)
    # Outermost left edge alley
    x -= pwr_alley_w
    left_alley_xl.append(x)
    x_rel_min = x

    shift = 1.0 - x_rel_min
    return {
        "x_min": 1.0,
        "x_max": round(x_rel_max + shift, 3),
        "spine_xl": round(-spine_w + shift, 3),
        "spine_xr": round(0.0 + shift, 3),
        "left_col_xl": [round(v + shift, 3) for v in left_col_xl],
        "right_col_xl": [round(v + shift, 3) for v in right_col_xl],
        "alley_xl": sorted(round(v + shift, 3) for v in (left_alley_xl + right_alley_xl)),
    }


def build_folded_magic_tcl_and_sch(
    spec: dict,
    cell_base: str,
    fold_banks: int = 2,
    layer1_only: bool = False,
    max_tracks: int = 8,
    max_finger_w: float = 4.0,
    vout_w_um: float = 0.70,
    extresist_tol: float = 10.0,
    skip_rc_pex: bool = False,
) -> tuple[str, str, dict]:
    """Generate 0-DRC, 100%-LVS compacted/folded SKY130A Magic Tcl + golden SPICE schematic."""
    if fold_banks not in (1, 2):
        raise ValueError("--fold-banks must be 1 or 2")
    H = spec["dims"][1]
    cell_name = f"{cell_base}_l1" if layer1_only else cell_base

    TRACK_PITCH = 0.86
    COL_W = round(max(7.50, 0.60 + (max_tracks - 1) * TRACK_PITCH + 0.88), 2)  # 7.50 um for 8 tracks!
    M5_TRUNK_W = 6.0 if H >= 256 else 4.0
    M5_BUS_W = 60.0 if H >= 256 else 40.0
    M5_GAP = 2.0
    PWR_ALLEY_EVERY = 12
    PWR_ALLEY_W = round(2 * M5_TRUNK_W + M5_GAP + 2.4, 2)  # 14.4 um (4um trunks)
    half_m5 = M5_TRUNK_W / 2.0
    vout_hw = round(vout_w_um / 2.0, 3)

    L0, L1 = spec["layers"][0], spec["layers"][1]
    cols1 = pack_joint_by_tracks(L1, max_tracks=max_tracks)
    cols0 = [] if layer1_only else pack_joint_by_tracks(L0, max_tracks=max_tracks)

    active_h = sorted(set(L1["used_p_in"]) | set(L1["used_n_in"]))
    spine_h = [] if layer1_only else (list(range(L0["cout"])) if fold_banks == 2 else active_h)
    n_spine_tracks = len(spine_h)
    SPINE_W = 0.0 if layer1_only else round(2.0 + max(0, n_spine_tracks - 1) * TRACK_PITCH + 2.0, 2)

    # Use 2 bias columns (bn and bp cleanly separated for all W/nf & row-flipped layouts)
    target_layers = [L1] if layer1_only else [L0, L1]
    n_bias_cols = 2

    # Partition columns into banks & left/right halves around the Center Spine
    if layer1_only:
        l1_total_cols = len(cols1) + n_bias_cols
        n_left_max = l1_total_cols // 2
        n_right_max = l1_total_cols - n_left_max
        bank_cols_l0 = []
    else:
        if fold_banks == 1:
            bank_cols_l0 = [cols0]
        else:
            # Split L0 columns evenly into Bank A (bottom) and Bank B (top)
            mid_c = (len(cols0) + 1) // 2
            bank_cols_l0 = [cols0[:mid_c], cols0[mid_c:]]
        l0_max_cols_per_bank = max(len(bc) for bc in bank_cols_l0) + n_bias_cols
        l1_total_cols = len(cols1) + n_bias_cols
        max_cols_any = max(l0_max_cols_per_bank, l1_total_cols)
        n_left_max = max_cols_any // 2
        n_right_max = max_cols_any - n_left_max

    grid = make_symmetric_grid(
        n_left_max=n_left_max,
        n_right_max=n_right_max,
        col_w=COL_W,
        pwr_alley_w=PWR_ALLEY_W,
        pwr_alley_every=PWR_ALLEY_EVERY,
        spine_w=SPINE_W,
    )

    def assign_cols_to_slots(n_sig: int, include_bias: bool) -> tuple[list[float], list[float]]:
        """Assign signal cols & bias col(s) symmetrically around the Center Spine.
        Bias col(s) sit closest to the spine; signal cols fan outward left and right."""
        tot = n_sig + (n_bias_cols if include_bias else 0)
        n_l = tot // 2
        n_r = tot - n_l
        # Ordered outward from spine: alternate right[0], left[0], right[1], left[1], ...
        outward_xs: list[float] = []
        li_i = ri_i = 0
        while li_i < n_l or ri_i < n_r:
            if ri_i < n_r:
                outward_xs.append(grid["right_col_xl"][ri_i])
                ri_i += 1
            if li_i < n_l:
                outward_xs.append(grid["left_col_xl"][li_i])
                li_i += 1
        bias_xs = outward_xs[:n_bias_cols] if include_bias else []
        sig_xs = outward_xs[n_bias_cols:] if include_bias else outward_xs
        return sig_xs, bias_xs

    def col_track_x(col_xl: float, ti: int) -> float:
        return round(col_xl + 0.60 + ti * TRACK_PITCH, 3)

    # Spine M4 track X for each hidden neuron h_c on the spine
    spine_x: dict[int, float] = {}
    for idx_h, c in enumerate(spine_h):
        spine_x[c] = round(grid["spine_xl"] + 2.0 + idx_h * TRACK_PITCH, 3)

    # Register unique PCells with multi-finger folding & discrete VT flavor
    pcell_defs: dict[tuple[bool, str, float, float, int], str] = {}

    def reg_pcell(is_p: bool, vt: str, w: float, l: float) -> tuple[str, int, float]:
        vt_eff = "rvt" if ((not is_p) and vt == "hvt") else vt
        nf, wf = choose_fingers(w, max_finger_w=max_finger_w)
        key = (is_p, vt_eff, round(wf, 2), round(l, 2), nf)
        if key not in pcell_defs:
            pcell_defs[key] = f"pc_{'p' if is_p else 'n'}_{vt_eff}_{int(round(wf*100)):04d}_{int(round(l*100)):03d}_nf{nf}"
        return pcell_defs[key], nf, wf

    for L in target_layers:
        reg_pcell(True, L["inv_vt_p"], L["inv_wp"], L["inv_lp"])
        reg_pcell(False, L["inv_vt_n"], L["inv_wn"], L["inv_ln"])
        for nr in L["neurons"]:
            for d in nr["pmos"]:
                reg_pcell(True, nr["vt_p"], d["w"], d["l"])
            for d in nr["nmos"]:
                reg_pcell(False, nr["vt_n"], d["w"], d["l"])
            if nr["bp"]:
                reg_pcell(True, nr["vt_p"], nr["bp"][0], nr["bp"][1])
            if nr["bn"]:
                reg_pcell(False, nr["vt_n"], nr["bn"][0], nr["bn"][1])

    # Build Tcl header & DRC-proven helpers
    via3_offs = [-1.90, -0.95, 0.0, 0.95, 1.90] if M5_TRUNK_W >= 6.0 else [-1.20, 0.0, 1.20]
    pwr_stack_lines = [
        "proc place_pwr_stack {cx cy} {",
        f"    box [expr {{$cx - {half_m5-0.05:.2f}}}] [expr {{$cy - 0.90}}] [expr {{$cx + {half_m5-0.05:.2f}}}] [expr {{$cy + 0.90}}]; paint m4",
        f"    box [expr {{$cx - {half_m5:.2f}}}] [expr {{$cy - 0.90}}] [expr {{$cx + {half_m5:.2f}}}] [expr {{$cy + 0.90}}]; paint m5",
        f"    box [expr {{$cx - {half_m5-0.41:.2f}}}] [expr {{$cy - 0.59}}] [expr {{$cx + {half_m5-0.41:.2f}}}] [expr {{$cy + 0.59}}]; paint via4",
    ]
    for ox in via3_offs:
        pwr_stack_lines.append(f"    place_via3 [expr {{$cx + ({ox:.2f})}}] $cy")
    pwr_stack_lines.append("}")

    tcl: list[str] = [
        "drc off",
        "tech unlock *",
        "units microns",
        "",
        "# --- DRC-proven SKY130A metal/via/tap/multi-finger helpers ---",
        "proc bridge_m1_h {x1 x2 cy} {",
        "    set xlo [expr {min($x1, $x2) - 0.08}]; set xhi [expr {max($x1, $x2) + 0.08}]",
        "    box $xlo [expr {$cy - 0.16}] $xhi [expr {$cy + 0.16}]; paint m1",
        "}",
        "proc bridge_m1_v {cx y1 y2} {",
        "    set ylo [expr {min($y1, $y2) - 0.07}]; set yhi [expr {max($y1, $y2) + 0.07}]",
        "    box [expr {$cx - 0.07}] $ylo [expr {$cx + 0.07}] $yhi; paint m1",
        "}",
        "proc place_via1 {cx cy} {",
        "    box [expr {$cx - 0.19}] [expr {$cy - 0.19}] [expr {$cx + 0.19}] [expr {$cy + 0.19}]; paint m1; paint m2",
        "    box [expr {$cx - 0.13}] [expr {$cy - 0.13}] [expr {$cx + 0.13}] [expr {$cy + 0.13}]; paint via1",
        "}",
        "proc place_via1_slim {cx cy} {",
        "    box [expr {$cx - 0.16}] [expr {$cy - 0.19}] [expr {$cx + 0.16}] [expr {$cy + 0.19}]; paint m1; paint m2",
        "    box [expr {$cx - 0.13}] [expr {$cy - 0.13}] [expr {$cx + 0.13}] [expr {$cy + 0.13}]; paint via1",
        "}",
        "proc place_via2 {cx cy} {",
        "    box [expr {$cx - 0.24}] [expr {$cy - 0.24}] [expr {$cx + 0.24}] [expr {$cy + 0.24}]; paint m2; paint m3",
        "    box [expr {$cx - 0.14}] [expr {$cy - 0.14}] [expr {$cx + 0.14}] [expr {$cy + 0.14}]; paint via2",
        "}",
        "proc place_via3 {cx cy} {",
        "    box [expr {$cx - 0.26}] [expr {$cy - 0.26}] [expr {$cx + 0.26}] [expr {$cy + 0.26}]; paint m3; paint m4",
        "    box [expr {$cx - 0.16}] [expr {$cy - 0.16}] [expr {$cx + 0.16}] [expr {$cy + 0.16}]; paint via3",
        "}",
        *pwr_stack_lines,
        "proc route_m2_v {cx y1 y2} {",
        "    set ylo [expr {min($y1, $y2) - 0.24}]; set yhi [expr {max($y1, $y2) + 0.24}]",
        "    box [expr {$cx - 0.16}] $ylo [expr {$cx + 0.16}] $yhi; paint m2",
        "}",
        "proc route_m3_h {x1 x2 cy {hw 0.26}} {",
        "    set xlo [expr {min($x1, $x2) - 0.26}]; set xhi [expr {max($x1, $x2) + 0.26}]",
        "    box $xlo [expr {$cy - $hw}] $xhi [expr {$cy + $hw}]; paint m3",
        "}",
        "proc route_m4_v {cx y1 y2 {hw 0.16}} {",
        "    set ylo [expr {min($y1, $y2) - 0.26}]; set yhi [expr {max($y1, $y2) + 0.26}]",
        "    box [expr {$cx - $hw}] $ylo [expr {$cx + $hw}] $yhi; paint m4",
        "}",
        "proc place_ptap {cx cy} {",
        "    box [expr {$cx-0.40}] [expr {$cy-0.40}] [expr {$cx+0.40}] [expr {$cy+0.40}]; paint psd",
        "    box [expr {$cx-0.15}] [expr {$cy-0.15}] [expr {$cx+0.15}] [expr {$cy+0.15}]; paint psc",
        "    box [expr {$cx-0.26}] [expr {$cy-0.26}] [expr {$cx+0.26}] [expr {$cy+0.26}]; paint li1",
        "    box [expr {$cx-0.11}] [expr {$cy-0.11}] [expr {$cx+0.11}] [expr {$cy+0.11}]; paint mcon",
        "    box [expr {$cx-0.24}] [expr {$cy-0.24}] [expr {$cx+0.24}] [expr {$cy+0.24}]; paint m1",
        "    place_via1 $cx $cy; place_via2 $cx $cy",
        "}",
        "proc place_ntap {cx cy} {",
        "    box [expr {$cx-0.40}] [expr {$cy-0.40}] [expr {$cx+0.40}] [expr {$cy+0.40}]; paint nsd",
        "    box [expr {$cx-0.15}] [expr {$cy-0.15}] [expr {$cx+0.15}] [expr {$cy+0.15}]; paint nsc",
        "    box [expr {$cx-0.26}] [expr {$cy-0.26}] [expr {$cx+0.26}] [expr {$cy+0.26}]; paint li1",
        "    box [expr {$cx-0.11}] [expr {$cy-0.11}] [expr {$cx+0.11}] [expr {$cy+0.11}]; paint mcon",
        "    box [expr {$cx-0.24}] [expr {$cy-0.24}] [expr {$cx+0.24}] [expr {$cy+0.24}]; paint m1",
        "    place_via1 $cx $cy; place_via2 $cx $cy",
        "}",
        "",
        "# --- Build cached multi-finger PCell subcells ---",
        "array set PC_SXV {}; array set PC_SY {}; array set PC_DXV {}; array set PC_DY {}; array set PC_GX {}; array set PC_GY {}; array set PC_H {}",
        "proc build_pcell {cname dev wf l nf} {",
        "    global PC_SXV PC_SY PC_DXV PC_DY PC_GX PC_GY PC_H",
        "    load $cname -silent",
        "    units microns",
        "    box 0 0 0 0",
        "    magic::gencell $dev m0 w $wf l $l nf $nf guard 0 full_metal 1 topc 1 botc 0 conn_gates 1 doports 1",
        "    select cell m0; set tcb [box values]; pushstack; units microns; select top cell; set scb [box values]",
        "    set ox [expr {[lindex $tcb 0] - [lindex $scb 0]}]; set oy [expr {[lindex $tcb 1] - [lindex $scb 1]}]",
        "    goto G; set gb [box values]",
        "    set gx [expr {$ox + 0.5*([lindex $gb 0]+[lindex $gb 2])}]",
        "    set gy [expr {$oy + 0.5*([lindex $gb 1]+[lindex $gb 3])}]",
        "    if {$nf == 1} {",
        "        goto S; set sb [box values]",
        "        set sx [expr {$ox + 0.5*([lindex $sb 0]+[lindex $sb 2])}]",
        "        set sy [expr {$oy + 0.5*([lindex $sb 1]+[lindex $sb 3])}]",
        "        goto D; set db [box values]",
        "        set dx [expr {$ox + 0.5*([lindex $db 0]+[lindex $db 2])}]",
        "        set dy [expr {$oy + 0.5*([lindex $db 1]+[lindex $db 3])}]",
        "        popstack; units microns",
        "        set sxv 2.20; set dxv -0.45",
        "        bridge_m1_h $sx $sxv $sy; place_via1 $sxv $sy",
        "        bridge_m1_h $dx $dxv $dy; place_via1 $dxv $dy",
        "        set PC_SXV($cname) $sxv; set PC_SY($cname) $sy",
        "        set PC_DXV($cname) $dxv; set PC_DY($cname) $dy",
        "    } else {",
        "        goto D0; set db [box values]",
        "        set x0 [expr {$ox + 0.5*([lindex $db 0]+[lindex $db 2])}]",
        "        set yc [expr {$oy + 0.5*([lindex $db 1]+[lindex $db 3])}]",
        "        goto S1; set sb [box values]",
        "        set x1 [expr {$ox + 0.5*([lindex $sb 0]+[lindex $sb 2])}]",
        "        popstack; units microns",
        "        set dp [expr {$x1 - $x0}]",
        "        set x_last [expr {$x0 + $nf * $dp}]",
        "        set yd [expr {$yc - 0.50}]; set ys [expr {$yc + 0.50}]",
        "        set dxv [expr {min(-0.45, $x0 - 0.55)}]",
        "        set sxv [expr {max(2.20, $x_last + 0.55)}]",
        "        set x_last_d $x0",
        "        for {set k 0} {$k <= $nf} {incr k} {",
        "            set xk [expr {$x0 + $k * $dp}]",
        "            if {$k % 2 == 0} {",
        "                place_via1_slim $xk $yd",
        "                set x_last_d $xk",
        "            } else {",
        "                place_via1_slim $xk $ys",
        "            }",
        "        }",
        "        box [expr {$dxv - 0.16}] [expr {$yd - 0.16}] [expr {$x_last_d + 0.16}] [expr {$yd + 0.16}]; paint m2",
        "        box [expr {$x1 - 0.16}] [expr {$ys - 0.16}] [expr {$sxv + 0.16}] [expr {$ys + 0.16}]; paint m2",
        "        set PC_SXV($cname) $sxv; set PC_SY($cname) $ys",
        "        set PC_DXV($cname) $dxv; set PC_DY($cname) $yd",
        "    }",
        "    set PC_GX($cname) $gx; set PC_GY($cname) $gy",
        "    set PC_H($cname) [expr {[lindex $tcb 3] - [lindex $tcb 1]}]",
        "    save ${cname}.mag",
        "}",
    ]

    for (is_p, vt, wf, l, nf), cname in sorted(pcell_defs.items()):
        dev_type = f"sky130::{SKY130_SUBCKT_MAP[(is_p, vt)]}"
        tcl.append(f"build_pcell {cname} {dev_type} {wf:.2f} {l:.2f} {nf}")

    tcl += [
        "",
        f"load {cell_name} -silent",
        "units microns",
        "",
        "proc place_fet_sig {cname x0 y0 y_src y_drn y_gate x_m4} {",
        "    global PC_SXV PC_SY PC_DXV PC_DY PC_GX PC_GY",
        "    box $x0 $y0 $x0 $y0; getcell $cname child 0 0",
        "    set sxv [expr {$x0 + $PC_SXV($cname)}]; set sy [expr {$y0 + $PC_SY($cname)}]",
        "    set dxv [expr {$x0 + $PC_DXV($cname)}]; set dy [expr {$y0 + $PC_DY($cname)}]",
        "    set gx [expr {$x0 + $PC_GX($cname)}]; set gy [expr {$y0 + $PC_GY($cname)}]",
        "    route_m2_v $sxv $sy $y_src; place_via2 $sxv $y_src",
        "    route_m2_v $dxv $dy $y_drn; place_via2 $dxv $y_drn",
        "    bridge_m1_v $gx $gy $y_gate; place_via1 $gx $y_gate; place_via2 $gx $y_gate",
        "    route_m3_h $gx $x_m4 $y_gate; place_via3 $x_m4 $y_gate",
        "}",
        "proc place_fet_bias {cname x0 y0 y_src y_drn y_bias_rail} {",
        "    global PC_SXV PC_SY PC_DXV PC_DY PC_GX PC_GY",
        "    box $x0 $y0 $x0 $y0; getcell $cname child 0 0",
        "    set sxv [expr {$x0 + $PC_SXV($cname)}]; set sy [expr {$y0 + $PC_SY($cname)}]",
        "    set dxv [expr {$x0 + $PC_DXV($cname)}]; set dy [expr {$y0 + $PC_DY($cname)}]",
        "    set gx [expr {$x0 + $PC_GX($cname)}]; set gy [expr {$y0 + $PC_GY($cname)}]",
        "    route_m2_v $sxv $sy $y_src; place_via2 $sxv $y_src",
        "    route_m2_v $dxv $dy $y_drn; place_via2 $dxv $y_drn",
        "    set gyv [expr {$gy + 0.45}]",
        "    bridge_m1_v $gx $gy $gyv; place_via1 $gx $gyv; route_m2_v $gx $gyv $y_bias_rail; place_via2 $gx $y_bias_rail",
        "}",
        "proc place_inv_local {cn_n cn_p x0 y_vss y_n y_ign y_out y_p y_igp y_vdd x_in_m4 x_out_m4} {",
        "    global PC_DXV",
        "    place_fet_sig $cn_n $x0 $y_n $y_vss $y_out $y_ign $x_in_m4",
        "    place_fet_sig $cn_p $x0 $y_p $y_vdd $y_out $y_igp $x_in_m4",
        "    set ndxv [expr {$x0 + $PC_DXV($cn_n)}]; set pdxv [expr {$x0 + $PC_DXV($cn_p)}]",
        "    route_m3_h $ndxv $pdxv $y_out",
        "    route_m3_h $ndxv $x_out_m4 $y_out",
        "    place_via3 $x_out_m4 $y_out",
        "}",
        "",
    ]

    sch_devs: list[str] = []
    n_physical_fingers = 0
    vdd_rails: list[tuple[float, float, float]] = []
    vss_rails: list[tuple[float, float, float]] = []
    meta_blocks: dict[str, dict] = {}

    def neuron_drive_order(L: dict, weakest_at_top: bool) -> list[int]:
        """Order neurons so weakest (highest R_out) neurons sit closest to L1."""
        gm = []
        for nr in L["neurons"]:
            s = sum(d["w"] / d["l"] for d in nr["nmos"]) + 0.45 * sum(d["w"] / d["l"] for d in nr["pmos"])
            if nr["bn"]:
                s += nr["bn"][0] / nr["bn"][1]
            if nr["bp"]:
                s += 0.45 * nr["bp"][0] / nr["bp"][1]
            gm.append((s, nr["co"]))
        # Ascending gm -> weakest first
        gm.sort()
        order = [co for _, co in gm]
        if weakest_at_top:
            order.reverse()  # weakest last -> highest y (closest to L1 above!)
        return order

    def emit_bank(
        tag: str,
        L: dict,
        bank_cols: list[dict],
        y_start: float,
        in_pfx: str,
        inb_pfx: str,
        out_pfx: str,
        inv_position: str,  # "bottom" or "top"
        include_bias: bool,
        row_order: list[int],
        add_in_ports: bool,
        add_out_ports: bool,
        connect_to_spine: bool,
        trim_vout: bool,
    ) -> dict:
        nonlocal tcl, n_physical_fingers

        sig_xs, bias_xs = assign_cols_to_slots(len(bank_cols), include_bias=include_bias)
        all_col_xs = sorted(sig_xs + bias_xs)
        # Span x_left..x_right covers all used columns + adjacent PDN alleys so power rails touch the edge alleys!
        used_min_col = min(all_col_xs) if all_col_xs else grid["spine_xl"]
        used_max_col = (max(all_col_xs) + COL_W) if all_col_xs else grid["spine_xr"]
        # Extend power rails to cover the nearest PDN alley on both left and right of this block
        left_alleys = [ax for ax in grid["alley_xl"] if ax + PWR_ALLEY_W <= used_min_col + 0.5]
        right_alleys = [ax for ax in grid["alley_xl"] if ax >= used_max_col - 0.5]
        x_left = (max(left_alleys) if left_alleys else grid["x_min"])
        x_right = ((min(right_alleys) + PWR_ALLEY_W) if right_alleys else grid["x_max"])
        # Paint nwell strictly over active left/right column blocks (split across the wide Center Spine!)
        # so every point of every nwell is within <=8 um of an ntap (guaranteed 0 nwell.4 & 0 LU.3!).
        spine_mid = 0.5 * (grid["spine_xl"] + grid["spine_xr"])
        left_cols_used = [x for x in all_col_xs if x + COL_W <= spine_mid + 0.1]
        right_cols_used = [x for x in all_col_xs if x >= spine_mid - 0.1]
        nw_spans: list[tuple[float, float]] = []
        if grid["spine_xr"] - grid["spine_xl"] < 1.0:
            nw_spans.append((round(used_min_col - 0.4, 3), round(used_max_col + 0.4, 3)))
        else:
            if left_cols_used:
                nw_spans.append((round(min(left_cols_used) - 0.4, 3), round(max(left_cols_used) + COL_W + 0.4, 3)))
            if right_cols_used:
                nw_spans.append((round(min(right_cols_used) - 0.4, 3), round(max(right_cols_used) + COL_W + 0.4, 3)))

        def paint_nwell_y(ylo: float, yhi: float) -> None:
            for nxl, nxr in nw_spans:
                tcl.append(f"box {nxl:.3f} {ylo:.3f} {nxr:.3f} {yhi:.3f}; paint nwell")

        # Map signals in this bank to (col_xl, x_trk_n, x_trk_p)
        sig_to_col_xl: dict[int, float] = {}
        x_trk_n: dict[int, float] = {}
        x_trk_p: dict[int, float] = {}
        col_invs: list[tuple[float, list[int]]] = []
        bank_sigs: set[int] = set()
        for ci, cdict in enumerate(bank_cols):
            cxl = sig_xs[ci]
            inv_fs: list[int] = []
            for s in cdict["sigs"]:
                f = s["f"]
                bank_sigs.add(f)
                sig_to_col_xl[f] = cxl
                x_trk_n[f] = col_track_x(cxl, s["t_n"])
                if s["t_p"] is not None:
                    x_trk_p[f] = col_track_x(cxl, s["t_p"])
                    inv_fs.append(f)
            col_invs.append((cxl, inv_fs))

        n_inv_rows = max((len(ifs) for _, ifs in col_invs), default=0)
        cn_inv_n, nf_in, wf_in = reg_pcell(False, L["inv_vt_n"], L["inv_wn"], L["inv_ln"])
        cn_inv_p, nf_ip, wf_ip = reg_pcell(True, L["inv_vt_p"], L["inv_wp"], L["inv_lp"])
        inv_hn = wf_in + 0.65
        inv_hp = wf_ip + 0.90

        n_m4_ys: dict[int, list[float]] = {f: [] for f in bank_sigs}
        p_m4_ys: dict[int, list[float]] = {f: [] for f in x_trk_p}

        def emit_inv_strip(y_base: float) -> float:
            nonlocal n_physical_fingers
            y_cur = y_base
            for ir in range(n_inv_rows):
                y_vss = round(y_cur + 1.4, 3)
                y_n = round(y_vss + 1.8, 3)
                y_ign = round(y_n + inv_hn + 0.7, 3)
                y_out = round(y_ign + 1.4, 3)
                y_p = round(y_out + 1.6, 3)
                y_igp = round(y_p + inv_hp + 0.7, 3)
                y_vdd = round(y_igp + 1.6, 3)
                tcl.extend([
                    f"# {tag} Inverter Row {ir}",
                    f"box {x_left:.3f} {y_vss-0.60:.3f} {x_right:.3f} {y_vss+0.60:.3f}; paint m3",
                    f"box {x_left:.3f} {y_vdd-0.60:.3f} {x_right:.3f} {y_vdd+0.60:.3f}; paint m3",
                ])
                paint_nwell_y(y_p - 0.8, y_vdd + 0.8)
                vss_rails.append((x_left, x_right, y_vss))
                vdd_rails.append((x_left, x_right, y_vdd))
                for cxl in all_col_xs:
                    tx = round(cxl + 0.50, 3)
                    tcl.append(f"place_ptap {tx:.3f} {y_vss:.3f}; place_ntap {tx:.3f} {y_vdd:.3f}")
                for cxl, ifs in col_invs:
                    if ir < len(ifs):
                        f = ifs[ir]
                        x0 = round(cxl + 2.00, 3)
                        xi_m4 = x_trk_n[f]
                        xo_m4 = x_trk_p[f]
                        tcl.append(
                            f"place_inv_local {cn_inv_n} {cn_inv_p} {x0:.3f} {y_vss:.3f} {y_n:.3f} {y_ign:.3f} "
                            f"{y_out:.3f} {y_p:.3f} {y_igp:.3f} {y_vdd:.3f} {xi_m4:.3f} {xo_m4:.3f}"
                        )
                        n_m4_ys[f].extend([y_ign, y_igp])
                        p_m4_ys[f].append(y_out)
                        inv_p_sub = SKY130_SUBCKT_MAP[(True, L["inv_vt_p"])]
                        inv_n_sub = SKY130_SUBCKT_MAP[(False, L["inv_vt_n"])]
                        sch_devs.append(
                            f"Xinv_p_l{L['li']}_{f} {inb_pfx}{f} {in_pfx}{f} vdd vdd {inv_p_sub} w={L['inv_wp']:.2f} l={L['inv_lp']:.2f}"
                        )
                        sch_devs.append(
                            f"Xinv_n_l{L['li']}_{f} {inb_pfx}{f} {in_pfx}{f} vss vss {inv_n_sub} w={L['inv_wn']:.2f} l={L['inv_ln']:.2f}"
                        )
                        n_physical_fingers += nf_ip + nf_in
                y_cur = round(y_vdd + 2.4, 3)
            return y_cur

        def emit_xbar_rows(y_base: float) -> tuple[float, dict[int, float]]:
            nonlocal n_physical_fingers
            neurons_by_co = {nr["co"]: nr for nr in L["neurons"]}
            out_y_map: dict[int, float] = {}

            # Precompute per-row heights for THIS bank's active FETs (with multi-finger height!)
            row_specs = []
            for idx_r, co in enumerate(row_order):
                nr = neurons_by_co[co]
                b_nmos = [d for d in nr["nmos"] if d["f"] in bank_sigs]
                b_pmos = [d for d in nr["pmos"] if d["f"] in bank_sigs]
                b_bn = nr["bn"] if include_bias else None
                b_bp = nr["bp"] if include_bias else None
                wfs_n = [choose_fingers(d["w"], max_finger_w)[1] for d in b_nmos] + (
                    [choose_fingers(b_bn[0], max_finger_w)[1]] if b_bn else []
                )
                wfs_p = [choose_fingers(d["w"], max_finger_w)[1] for d in b_pmos] + (
                    [choose_fingers(b_bp[0], max_finger_w)[1]] if b_bp else []
                )
                hn = (max(wfs_n) if wfs_n else 0.50) + 0.65
                hp = (max(wfs_p) if wfs_p else 0.50) + 0.90
                row_specs.append({
                    "idx_r": idx_r, "co": co, "vt_n": nr["vt_n"], "vt_p": nr["vt_p"],
                    "nmos": b_nmos, "pmos": b_pmos,
                    "bn": b_bn, "bp": b_bp, "hn": hn, "hp": hp,
                })

            # Emit paired flipped rows sharing VDD (between even & odd) and VSS (between odd & next even)!
            y_vss_cur = round(y_base + 1.4, 3)
            # Bottom shared VSS rail
            tcl.append(f"# {tag} Shared Bottom VSS rail")
            tcl.append(f"box {x_left:.3f} {y_vss_cur-0.60:.3f} {x_right:.3f} {y_vss_cur+0.60:.3f}; paint m3")
            vss_rails.append((x_left, x_right, y_vss_cur))
            for cxl in all_col_xs:
                tcl.append(f"place_ptap {cxl+0.50:.3f} {y_vss_cur:.3f}")

            i = 0
            n_rows_tot = len(row_specs)
            while i < n_rows_tot:
                re = row_specs[i]
                ro = row_specs[i + 1] if (i + 1) < n_rows_tot else None

                # Even row (normal: VSS_cur -> N -> gn -> vout -> P -> gp -> VDD_shared)
                y_n_e = round(y_vss_cur + 1.8, 3)
                y_gn_e = round(y_n_e + re["hn"] + 0.7, 3)
                y_vo_e = round(y_gn_e + 1.4, 3)
                y_p_e = round(y_vo_e + 1.6, 3)
                y_gp_e = round(y_p_e + re["hp"] + 0.7, 3)
                y_vdd_sh = round(y_gp_e + 1.6, 3)

                # Shared VDD rail
                tcl.append(f"# {tag} Shared VDD rail (rows {re['co']}" + (f",{ro['co']}" if ro else "") + ")")
                tcl.append(f"box {x_left:.3f} {y_vdd_sh-0.60:.3f} {x_right:.3f} {y_vdd_sh+0.60:.3f}; paint m3")
                vdd_rails.append((x_left, x_right, y_vdd_sh))
                for cxl in all_col_xs:
                    tcl.append(f"place_ntap {cxl+0.50:.3f} {y_vdd_sh:.3f}")

                if ro is not None:
                    # Odd row (flipped: VDD_shared -> P -> gp -> vout -> N -> gn -> VSS_next)
                    y_p_o = round(y_vdd_sh + 1.8, 3)
                    y_gp_o = round(y_p_o + ro["hp"] + 0.7, 3)
                    y_vo_o = round(y_gp_o + 1.4, 3)
                    y_n_o = round(y_vo_o + 1.6, 3)
                    y_gn_o = round(y_n_o + ro["hn"] + 0.7, 3)
                    y_vss_next = round(y_gn_o + 1.6, 3)

                    # One contiguous shared N-well per half covering even PMOS + shared VDD ntap + odd PMOS!
                    paint_nwell_y(y_p_e - 0.8, y_p_o + ro["hp"] + 0.8)
                    # Top shared VSS rail for this pair
                    tcl.append(f"box {x_left:.3f} {y_vss_next-0.60:.3f} {x_right:.3f} {y_vss_next+0.60:.3f}; paint m3")
                    vss_rails.append((x_left, x_right, y_vss_next))
                    for cxl in all_col_xs:
                        tcl.append(f"place_ptap {cxl+0.50:.3f} {y_vss_next:.3f}")

                    pair_items = [
                        (re, y_vss_cur, y_n_e, y_gn_e, y_vo_e, y_p_e, y_gp_e, y_vdd_sh),
                        (ro, y_vss_next, y_n_o, y_gn_o, y_vo_o, y_p_o, y_gp_o, y_vdd_sh),
                    ]
                    y_vss_cur = y_vss_next
                    i += 2
                else:
                    paint_nwell_y(y_p_e - 0.8, y_vdd_sh + 0.8)
                    pair_items = [
                        (re, y_vss_cur, y_n_e, y_gn_e, y_vo_e, y_p_e, y_gp_e, y_vdd_sh),
                    ]
                    y_vss_cur = round(y_vdd_sh + 1.0, 3)
                    i += 1

                for rspec, y_vss_r, y_n_r, y_gn_r, y_vo_r, y_p_r, y_gp_r, y_vdd_r in pair_items:
                    co = rspec["co"]
                    out_y_map[co] = y_vo_r
                    # Determine active X span of y_vo_r (trim dead outer ends when requested!)
                    xs_touch: list[float] = []
                    if connect_to_spine and co in spine_x:
                        xs_touch.append(spine_x[co])
                    if add_out_ports:
                        xs_touch.append(x_right - 0.3)
                    for d in rspec["nmos"]:
                        xs_touch.append(sig_to_col_xl[d["f"]] + 1.4)
                        xs_touch.append(sig_to_col_xl[d["f"]] + 4.5)
                    for d in rspec["pmos"]:
                        xs_touch.append(sig_to_col_xl[d["f"]] + 1.4)
                        xs_touch.append(sig_to_col_xl[d["f"]] + 4.5)
                    if rspec["bn"]:
                        xs_touch.append(bias_xs[0] + 1.4)
                        xs_touch.append(bias_xs[0] + 3.5)
                    if rspec["bp"]:
                        bx_p = bias_xs[1] if len(bias_xs) > 1 else bias_xs[0]
                        xs_touch.append(bx_p + 1.4)
                        xs_touch.append(bx_p + 6.0)
                    if trim_vout and xs_touch:
                        vo_xl = max(x_left, min(xs_touch) - 0.5)
                        vo_xr = min(x_right, max(xs_touch) + 0.5)
                    else:
                        vo_xl, vo_xr = x_left, x_right
                    tcl.append(f"# {tag} Neuron {co}")
                    tcl.append(f"box {vo_xl:.3f} {y_vo_r-vout_hw:.3f} {vo_xr:.3f} {y_vo_r+vout_hw:.3f}; paint m3")

                    nr_n_sub = SKY130_SUBCKT_MAP[(False, rspec["vt_n"])]
                    nr_p_sub = SKY130_SUBCKT_MAP[(True, rspec["vt_p"])]
                    for d in rspec["nmos"]:
                        f = d["f"]
                        x0 = round(sig_to_col_xl[f] + 2.00, 3)
                        cn, nf_d, _ = reg_pcell(False, rspec["vt_n"], d["w"], d["l"])
                        tcl.append(f"place_fet_sig {cn} {x0:.3f} {y_n_r:.3f} {y_vss_r:.3f} {y_vo_r:.3f} {y_gn_r:.3f} {x_trk_n[f]:.3f}")
                        n_m4_ys[f].append(y_gn_r)
                        sch_devs.append(
                            f"Xn_l{L['li']}_c{co}_f{f} {out_pfx}{co} {in_pfx}{f} vss vss {nr_n_sub} w={d['w']:.2f} l={d['l']:.2f}"
                        )
                        n_physical_fingers += nf_d

                    for d in rspec["pmos"]:
                        f = d["f"]
                        x0 = round(sig_to_col_xl[f] + 2.00, 3)
                        cn, nf_d, _ = reg_pcell(True, rspec["vt_p"], d["w"], d["l"])
                        tcl.append(f"place_fet_sig {cn} {x0:.3f} {y_p_r:.3f} {y_vdd_r:.3f} {y_vo_r:.3f} {y_gp_r:.3f} {x_trk_p[f]:.3f}")
                        p_m4_ys[f].append(y_gp_r)
                        sch_devs.append(
                            f"Xp_l{L['li']}_c{co}_f{f} {out_pfx}{co} {inb_pfx}{f} vdd vdd {nr_p_sub} w={d['w']:.2f} l={d['l']:.2f}"
                        )
                        n_physical_fingers += nf_d

                    if rspec["bn"]:
                        xb_n = round(bias_xs[0] + (2.00 if len(bias_xs) > 1 else 1.80), 3)
                        cn, nf_d, _ = reg_pcell(False, rspec["vt_n"], rspec["bn"][0], rspec["bn"][1])
                        tcl.append(f"place_fet_bias {cn} {xb_n:.3f} {y_n_r:.3f} {y_vss_r:.3f} {y_vo_r:.3f} {y_vdd_r:.3f}")
                        sch_devs.append(
                            f"Xbn_l{L['li']}_c{co} {out_pfx}{co} vdd vss vss {nr_n_sub} w={rspec['bn'][0]:.2f} l={rspec['bn'][1]:.2f}"
                        )
                        n_physical_fingers += nf_d

                    if rspec["bp"]:
                        if len(bias_xs) > 1:
                            xb_p = round(bias_xs[1] + 2.00, 3)
                        else:
                            xb_p = round(bias_xs[0] + 4.40, 3)
                        cn, nf_d, _ = reg_pcell(True, rspec["vt_p"], rspec["bp"][0], rspec["bp"][1])
                        tcl.append(f"place_fet_bias {cn} {xb_p:.3f} {y_p_r:.3f} {y_vdd_r:.3f} {y_vo_r:.3f} {y_vss_r:.3f}")
                        sch_devs.append(
                            f"Xbp_l{L['li']}_c{co} {out_pfx}{co} vss vdd vdd {nr_p_sub} w={rspec['bp'][0]:.2f} l={rspec['bp'][1]:.2f}"
                        )
                        n_physical_fingers += nf_d

                    if connect_to_spine and co in spine_x:
                        tcl.append(f"place_via3 {spine_x[co]:.3f} {y_vo_r:.3f}")

                    if add_out_ports:
                        tcl.append(
                            f"box {x_right-0.8:.3f} {y_vo_r-0.25:.3f} {x_right-0.2:.3f} {y_vo_r+0.25:.3f}; label {out_pfx}{co} c m3; port make"
                        )

            return round(y_vss_cur + 2.4, 3), out_y_map

        if inv_position == "bottom":
            y_after_inv = emit_inv_strip(y_start)
            y_end, out_y_map = emit_xbar_rows(y_after_inv)
        else:
            y_after_xbar, out_y_map = emit_xbar_rows(y_start)
            y_end = emit_inv_strip(y_after_xbar)

        # Paint local vertical M4 column wires for THIS bank (strictly trimmed to [min(ys), max(ys)]!)
        in_pin_xy: dict[int, tuple[float, float]] = {}
        for f in sorted(bank_sigs):
            xt = x_trk_n[f]
            ys = n_m4_ys[f]
            y_lo, y_hi = min(ys), max(ys)
            tcl.append(f"route_m4_v {xt:.3f} {y_lo:.3f} {y_hi:.3f}")
            y_port = y_lo if inv_position == "bottom" else y_hi
            in_pin_xy[f] = (xt, y_port)
            if add_in_ports:
                tcl.append(
                    f"box {xt-0.14:.3f} {y_port-0.14:.3f} {xt+0.14:.3f} {y_port+0.14:.3f}; label {in_pfx}{f} c m4; port make"
                )
        for f in sorted(x_trk_p):
            xt = x_trk_p[f]
            ys = p_m4_ys[f]
            y_lo, y_hi = min(ys), max(ys)
            tcl.append(f"route_m4_v {xt:.3f} {y_lo:.3f} {y_hi:.3f}")

        meta_blocks[tag] = {
            "n_sig_cols": len(bank_cols),
            "n_inv_rows": n_inv_rows,
            "x_left_um": x_left,
            "x_right_um": x_right,
            "y_bot_um": y_start,
            "y_top_um": y_end,
        }
        return {
            "y_end": y_end,
            "out_y_map": out_y_map,
            "in_pin_xy": in_pin_xy,
            "x_left": x_left,
            "x_right": x_right,
        }

    # --- Assemble Full Chip ---
    if layer1_only:
        res1 = emit_bank(
            tag="layer_1",
            L=L1,
            bank_cols=cols1,
            y_start=0.0,
            in_pfx="h",
            inb_pfx="hb",
            out_pfx="vo",
            inv_position="bottom",
            include_bias=True,
            row_order=list(range(L1["cout"])),
            add_in_ports=True,
            add_out_ports=True,
            connect_to_spine=False,
            trim_vout=False,
        )
        y_top = res1["y_end"]
        ports = ["vdd", "vss"] + [f"h{f}" for f in active_h] + [f"vo{c}" for c in range(L1["cout"])]
    elif fold_banks == 1:
        # 1-Bank Split Left+Right Center-Fed + L1 Centered on Top
        order_l0 = neuron_drive_order(L0, weakest_at_top=True)
        res_a = emit_bank(
            tag="layer_0",
            L=L0,
            bank_cols=bank_cols_l0[0],
            y_start=0.0,
            in_pfx="x",
            inb_pfx="xb",
            out_pfx="h",
            inv_position="bottom",
            include_bias=True,
            row_order=order_l0,
            add_in_ports=True,
            add_out_ports=False,
            connect_to_spine=True,
            trim_vout=True,
        )
        # Pre-compute L1 input X coords to pack compact M3 bridge channel!
        l1_sig_xs, _ = assign_cols_to_slots(len(cols1), include_bias=True)
        l1_in_x: dict[int, float] = {}
        for ci, cdict in enumerate(cols1):
            for s in cdict["sigs"]:
                l1_in_x[s["f"]] = col_track_x(l1_sig_xs[ci], s["t_n"])
        br_segs = [(f"h_{c}", spine_x[c], l1_in_x[c]) for c in active_h]
        n_br_trks, br_trk_map = pack_horizontal_channel(br_segs)
        CHAN_PITCH = 0.92
        y_br_bot = round(res_a["y_end"] + 1.5, 3)
        y_l1_start = round(y_br_bot + max(1, n_br_trks) * CHAN_PITCH + 2.5, 3)

        res_l1 = emit_bank(
            tag="layer_1",
            L=L1,
            bank_cols=cols1,
            y_start=y_l1_start,
            in_pfx="h",
            inb_pfx="hb",
            out_pfx="vo",
            inv_position="bottom",
            include_bias=True,
            row_order=list(range(L1["cout"])),
            add_in_ports=False,
            add_out_ports=True,
            connect_to_spine=False,
            trim_vout=False,
        )
        y_top = res_l1["y_end"]

        # Route Center Spine M4 -> compact M3 bridge -> L1 input M4!
        tcl.append(f"# --- Center Spine -> L1 Bridge ({len(active_h)} active h_c nets, {n_br_trks} M3 tracks) ---")
        for c in active_h:
            xs = spine_x[c]
            y_src = res_a["out_y_map"][c]
            y_br = round(y_br_bot + br_trk_map[f"h_{c}"] * CHAN_PITCH, 3)
            xl1, yl1_pin = res_l1["in_pin_xy"][c]
            tcl.extend([
                f"route_m4_v {xs:.3f} {y_src:.3f} {y_br:.3f}",
                f"place_via3 {xs:.3f} {y_br:.3f}",
                f"route_m3_h {xs:.3f} {xl1:.3f} {y_br:.3f}",
                f"place_via3 {xl1:.3f} {y_br:.3f}",
                f"route_m4_v {xl1:.3f} {y_br:.3f} {yl1_pin:.3f}",
            ])
        meta_blocks["bridge"] = {"n_tracks": n_br_trks, "y_bot_um": y_br_bot, "y_top_um": y_l1_start}
        ports = ["vdd", "vss"] + [f"x{f}" for f in sorted(set(L0["used_p_in"]) | set(L0["used_n_in"]))] + [f"vo{c}" for c in range(L1["cout"])]
    else:
        # 2x-Folded Stacked Half-Banks: Bank A (bottom) -> Bridge + L1 (middle) -> Bank B (top)
        # Bank A: weakest neurons at TOP (closest to L1!)
        # Bank B: weakest neurons at BOTTOM (closest to L1!)
        order_a = neuron_drive_order(L0, weakest_at_top=True)
        order_b = neuron_drive_order(L0, weakest_at_top=False)

        res_a = emit_bank(
            tag="layer_0_bankA",
            L=L0,
            bank_cols=bank_cols_l0[0],
            y_start=0.0,
            in_pfx="x",
            inb_pfx="xb",
            out_pfx="h",
            inv_position="bottom",
            include_bias=True,
            row_order=order_a,
            add_in_ports=True,
            add_out_ports=False,
            connect_to_spine=True,
            trim_vout=True,
        )
        # Compact M3 bridge channel immediately above Bank A
        l1_sig_xs, _ = assign_cols_to_slots(len(cols1), include_bias=True)
        l1_in_x = {}
        for ci, cdict in enumerate(cols1):
            for s in cdict["sigs"]:
                l1_in_x[s["f"]] = col_track_x(l1_sig_xs[ci], s["t_n"])
        br_segs = [(f"h_{c}", spine_x[c], l1_in_x[c]) for c in active_h]
        n_br_trks, br_trk_map = pack_horizontal_channel(br_segs)
        CHAN_PITCH = 0.92
        y_br_bot = round(res_a["y_end"] + 1.5, 3)
        y_l1_start = round(y_br_bot + max(1, n_br_trks) * CHAN_PITCH + 2.5, 3)

        res_l1 = emit_bank(
            tag="layer_1",
            L=L1,
            bank_cols=cols1,
            y_start=y_l1_start,
            in_pfx="h",
            inb_pfx="hb",
            out_pfx="vo",
            inv_position="bottom",
            include_bias=True,
            row_order=list(range(L1["cout"])),
            add_in_ports=False,
            add_out_ports=True,
            connect_to_spine=False,
            trim_vout=False,
        )
        y_b_start = round(res_l1["y_end"] + 2.0, 3)
        res_b = emit_bank(
            tag="layer_0_bankB",
            L=L0,
            bank_cols=bank_cols_l0[1],
            y_start=y_b_start,
            in_pfx="x",
            inb_pfx="xb",
            out_pfx="h",
            inv_position="top",
            include_bias=False,
            row_order=order_b,
            add_in_ports=True,
            add_out_ports=False,
            connect_to_spine=True,
            trim_vout=True,
        )
        y_top = res_b["y_end"]

        # Continuous vertical Center Spine M4 straps tying Bank A h_c <-> Bank B h_c (all L0 neurons),
        # plus compact M3 bridge taps into L1 for all active_h neurons!
        active_h_set = set(active_h)
        tcl.append(f"# --- Continuous Center Spine tying Bank A <-> L1 Bridge <-> Bank B ({len(spine_h)} spine nets, {len(active_h)} L1 taps, {n_br_trks} bridge tracks) ---")
        for c in spine_h:
            xs = spine_x[c]
            y_a = res_a["out_y_map"][c]
            y_b = res_b["out_y_map"][c]
            tcl.append(f"route_m4_v {xs:.3f} {y_a:.3f} {y_b:.3f}")
            if c in active_h_set:
                y_br = round(y_br_bot + br_trk_map[f"h_{c}"] * CHAN_PITCH, 3)
                xl1, yl1_pin = res_l1["in_pin_xy"][c]
                tcl.extend([
                    f"place_via3 {xs:.3f} {y_br:.3f}",
                    f"route_m3_h {xs:.3f} {xl1:.3f} {y_br:.3f}",
                    f"place_via3 {xl1:.3f} {y_br:.3f}",
                    f"route_m4_v {xl1:.3f} {y_br:.3f} {yl1_pin:.3f}",
                ])
        meta_blocks["bridge"] = {"n_tracks": n_br_trks, "y_bot_um": y_br_bot, "y_top_um": y_l1_start}
        ports = ["vdd", "vss"] + [f"x{f}" for f in sorted(set(L0["used_p_in"]) | set(L0["used_n_in"]))] + [f"vo{c}" for c in range(L1["cout"])]

    # --- Hardened Global M5 Power Distribution Network ---
    alley_xs = [round(ax + 1.2 + half_m5, 3) for ax in grid["alley_xl"]]
    tcl.append(f"# --- Hardened Global M5 PDN ({len(alley_xs)} trunks, W_trunk={M5_TRUNK_W}um, W_bus={M5_BUS_W}um) ---")
    y_vdd_bus_lo = round(y_top + 2.0, 3)
    y_vdd_bus_hi = round(y_vdd_bus_lo + M5_BUS_W, 3)
    y_vss_bus_hi = -2.0
    y_vss_bus_lo = round(y_vss_bus_hi - M5_BUS_W, 3)

    for ax in alley_xs:
        xvdd = ax
        xvss = round(ax + M5_TRUNK_W + M5_GAP, 3)
        tcl.extend([
            f"box {xvdd-half_m5:.3f} 1.0 {xvdd+half_m5:.3f} {y_vdd_bus_lo+1.0:.3f}; paint m5",
            f"box {xvss-half_m5:.3f} {y_vss_bus_hi-1.0:.3f} {xvss+half_m5:.3f} {y_top-1.0:.3f}; paint m5",
        ])
        for xlo, xhi, yv in vdd_rails:
            if xlo + half_m5 <= xvdd <= xhi - half_m5:
                tcl.append(f"place_pwr_stack {xvdd:.3f} {yv:.3f}")
        for xlo, xhi, ys in vss_rails:
            if xlo + half_m5 <= xvss <= xhi - half_m5:
                tcl.append(f"place_pwr_stack {xvss:.3f} {ys:.3f}")

    x0_vdd = alley_xs[0] - half_m5
    x1_vdd = alley_xs[-1] + half_m5
    x0_vss = alley_xs[0] + M5_TRUNK_W + M5_GAP - half_m5
    x1_vss = alley_xs[-1] + M5_TRUNK_W + M5_GAP + half_m5
    xc_vdd = 0.5 * (x0_vdd + x1_vdd)
    xc_vss = 0.5 * (x0_vss + x1_vss)
    tcl.extend([
        f"box {x0_vdd:.3f} {y_vdd_bus_lo:.3f} {x1_vdd:.3f} {y_vdd_bus_hi:.3f}; paint m5",
        f"box {x0_vss:.3f} {y_vss_bus_lo:.3f} {x1_vss:.3f} {y_vss_bus_hi:.3f}; paint m5",
        f"box {xc_vdd-2.0:.3f} {y_vdd_bus_hi-4.0:.3f} {xc_vdd+2.0:.3f} {y_vdd_bus_hi-1.0:.3f}; label vdd c m5; port make",
        f"box {xc_vss-2.0:.3f} {y_vss_bus_lo+1.0:.3f} {xc_vss+2.0:.3f} {y_vss_bus_lo+4.0:.3f}; label vss c m5; port make",
        "",
        "select top cell",
        'puts "FINAL_BBOX_UM=[box values]"',
        f"save {cell_name}.mag",
        f"gds write {cell_name}.gds",
        "drc on",
        "drc style drc(full)",
        "drc check",
        "drc catchup",
        "set drc_tot [drc count total]",
        'puts "MAGIC_DRC_TOTAL=$drc_tot"',
        'foreach {why boxes} [drc listall why] { puts "DRC_CAT ([llength $boxes]): $why" }',
        f"flatten {cell_name}_flat",
        f"load {cell_name}_flat",
        "select top cell",
        "extract do local",
        "extract all",
        "ext2spice lvs",
        f"ext2spice -o {cell_name}_lvs.spice",
        "# Full 3D C + Cc PEX",
        "ext2spice cthresh 0",
        "ext2spice rthresh infinite",
        f"ext2spice -o {cell_name}_cc_pex.spice",
    ])
    if not skip_rc_pex:
        tcl.extend([
            "# Full 3D R + C + Cc PEX (TRUE wire + via + PDN resistance!)",
            "ext2sim labels on",
            "ext2sim",
            f"extresist tolerance {extresist_tol:g}",
            "extresist",
            "ext2spice lvs",
            "ext2spice cthresh 0",
            "ext2spice rthresh 0",
            "ext2spice extresist on",
            f"ext2spice -o {cell_name}_rc_pex.spice",
        ])
    tcl.append("quit -noprompt")

    sch = [
        f"* Golden Schematic for {cell_name} ({len(sch_devs)} logical MOSFETs, {n_physical_fingers} physical fingers)",
        f".subckt {cell_name} {' '.join(ports)}",
        *sch_devs,
        ".ends",
    ]
    meta = {
        "cell_name": cell_name,
        "fold_banks": fold_banks,
        "layer1_only": layer1_only,
        "dims": spec["dims"],
        "vdd": spec["vdd"],
        "n_logical_mosfets": len(sch_devs),
        "n_physical_fingers": n_physical_fingers,
        "n_unique_pcells": len(pcell_defs),
        "n_ports": len(ports),
        "blocks": meta_blocks,
        "col_w_um": COL_W,
        "vout_w_um": vout_w_um,
        "max_finger_w_um": max_finger_w,
        "spine_w_um": SPINE_W,
        "n_m5_trunks": len(alley_xs),
        "m5_trunk_w_um": M5_TRUNK_W,
        "m5_bus_w_um": M5_BUS_W,
    }
    return "\n".join(tcl) + "\n", "\n".join(sch) + "\n", meta


def audit_spice_counts(p: Path) -> dict:
    if not p.exists():
        return {"exists": False}
    nx = nr = nc = 0
    for line in p.read_text().splitlines():
        if not line:
            continue
        c0 = line[0]
        if c0 in ("X", "x"):
            nx += 1
        elif c0 in ("R", "r"):
            nr += 1
        elif c0 in ("C", "c"):
            nc += 1
    return {"exists": True, "n_x": nx, "n_r": nr, "n_c": nc}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--cell-name", type=str, default=None)
    ap.add_argument("--fold-banks", type=int, default=2, choices=[1, 2])
    ap.add_argument("--layer1-only", action="store_true")
    ap.add_argument("--max-tracks", type=int, default=8)
    ap.add_argument("--max-finger-w", type=float, default=4.0)
    ap.add_argument("--vout-w", type=float, default=0.70)
    ap.add_argument("--extresist-tol", type=float, default=10.0)
    ap.add_argument("--skip-rc-pex", action="store_true")
    ap.add_argument("--timeout", type=int, default=3600)
    args = ap.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    spec = extract_mlp_spec(args.ckpt)
    cell_base = args.cell_name or f"sky130_mlp{spec['dims'][1]}_fold{args.fold_banks}"
    tcl_str, sch_str, meta = build_folded_magic_tcl_and_sch(
        spec,
        cell_base,
        fold_banks=args.fold_banks,
        layer1_only=args.layer1_only,
        max_tracks=args.max_tracks,
        max_finger_w=args.max_finger_w,
        vout_w_um=args.vout_w,
        extresist_tol=args.extresist_tol,
        skip_rc_pex=args.skip_rc_pex,
    )
    cname = meta["cell_name"]
    (out_dir / f"build_{cname}.tcl").write_text(tcl_str)
    (out_dir / f"{cname}_sch.spice").write_text(sch_str)
    (out_dir / f"{cname}_meta.json").write_text(json.dumps(meta, indent=2))
    print(
        f"Generated {cname} (fold={args.fold_banks}): {meta['n_logical_mosfets']} logical FETs "
        f"({meta['n_physical_fingers']} fingers, {meta['n_unique_pcells']} PCells), "
        f"COL_W={meta['col_w_um']}um, spine={meta['spine_w_um']}um, "
        f"{meta['n_m5_trunks']} M5 trunks ({meta['m5_trunk_w_um']}um wide, {meta['m5_bus_w_um']}um bus)",
        flush=True,
    )

    cmd = (
        f"rm -f {cname}*.mag {cname}*.ext {cname}*.sim {cname}*.nodes "
        f"{cname}_lvs.spice {cname}_cc_pex.spice {cname}_rc_pex.spice pc_*.mag && "
        f"magic -dnull -noconsole -rcfile /foss/pdks/sky130A/libs.tech/magic/sky130A.magicrc build_{cname}.tcl && "
        f"netgen -batch lvs \"{cname}_lvs.spice {cname}_flat\" \"{cname}_sch.spice {cname}\" "
        f"/foss/pdks/sky130A/libs.tech/netgen/sky130A_setup.tcl {cname}_lvs_report.txt && "
        f"echo '=== NETGEN LVS REPORT TAIL ===' && tail -n 30 {cname}_lvs_report.txt"
    )
    t0 = time.perf_counter()
    r = run_in_eda(cmd, work_dir=out_dir, timeout=args.timeout)
    dt = time.perf_counter() - t0
    print(f"\n=== [{cname}] Magic GDSII + DRC + 3D R+C+Cc PEX + Netgen LVS ({dt:.1f}s, rc={r.returncode}) ===", flush=True)
    bbox_um = None
    drc_total = None
    for line in r.stdout.splitlines():
        if "FINAL_BBOX_UM=" in line:
            bbox_um = line.split("FINAL_BBOX_UM=")[1].strip()
        if "Total DRC errors found:" in line:
            drc_total = int(line.split("Total DRC errors found:")[1].strip())
        if any(k in line for k in (
            "FINAL_BBOX_UM", "MAGIC_DRC", "DRC_CAT", "Total DRC", "match", "Match",
            "devices", "nets", "MISMATCH", "Unique", "unique", "Final result", "===",
            "Error", "error", "Nets extracted", "Nets output",
        )):
            print(" ", line[:250], flush=True)
    if r.returncode != 0:
        print("STDERR:", r.stderr[-1200:], flush=True)

    cc_audit = audit_spice_counts(out_dir / f"{cname}_cc_pex.spice")
    rc_audit = audit_spice_counts(out_dir / f"{cname}_rc_pex.spice")
    lvs_txt = (out_dir / f"{cname}_lvs_report.txt").read_text() if (out_dir / f"{cname}_lvs_report.txt").exists() else ""
    lvs_ok = "Circuits match uniquely." in lvs_txt

    summary = {
        **meta,
        "elapsed_s": round(dt, 1),
        "bbox_um": bbox_um,
        "magic_drc_total": drc_total,
        "netgen_lvs_match": lvs_ok,
        "cc_pex_audit": cc_audit,
        "rc_pex_audit": rc_audit,
    }
    if bbox_um:
        vals = [float(x) for x in bbox_um.split()]
        w_um, h_um = vals[2] - vals[0], vals[3] - vals[1]
        summary["width_um"] = round(w_um, 2)
        summary["height_um"] = round(h_um, 2)
        summary["area_mm2"] = round((w_um * h_um) / 1e6, 4)
    (out_dir / f"{cname}_build_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nAUDIT [{cname}]: DRC={drc_total} | LVS={lvs_ok} | CC={cc_audit} | RC={rc_audit}", flush=True)
    if bbox_um:
        print(f"DIE [{cname}]: {summary['width_um']} x {summary['height_um']} um = {summary['area_mm2']} mm^2", flush=True)
    if drc_total != 0 or not lvs_ok:
        raise SystemExit(2)
    if not args.skip_rc_pex:
        assert rc_audit.get("n_x") == meta["n_physical_fingers"], f"FET finger count mismatch in RC PEX: {rc_audit} vs {meta['n_physical_fingers']}"
        assert rc_audit.get("n_r", 0) > 0, f"Zero resistors in RC PEX: {rc_audit}"
        assert rc_audit.get("n_c", 0) > 0, f"Zero capacitors in RC PEX: {rc_audit}"


if __name__ == "__main__":
    main()
