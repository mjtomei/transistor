#!/usr/bin/env python3
"""Generalized Full-Chip Physical SkyWater SKY130A 130nm GDSII + Magic DRC + Netgen LVS
+ True 3D R+C+Cc PEX Generator for ANY 2-Layer Wave-19 Analog CMOS MLP
(mlp32, mlp64, mlp128, mlp256, mlp512).

Key Hardened Physical Features:
  1. 100% Manhattan, zero-crossing packed-column 2D crossbar + dynamic column pitch.
  2. Low-IR-drop M5 Power Distribution Network:
       - Wide vertical M5 VDD & VSS trunks (4.0-6.0 um) every 12 columns + left & right edges
       - Multi-via3 + wide via4 stacks at every M3/M4/M5 power intersection
       - Wide top VDD & bottom VSS M5 collector buses (40-60 um) with distributed perimeter ports
       - 1.20 um wide horizontal M3 neuron VDD/VSS rails + distributed ptap/ntap every column
  3. True Magic 3D R+C+Cc PEX (`extresist` + `ext2spice rthresh 0` + `cthresh 0` + `extresist on`)
     with automated assertions verifying 0 DRC, 100% Netgen LVS, X == N_FETs, R > 0, and C > 0.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

import numpy as np

from sim.ekv import get_pdk
from sim.cuda_conv_sim import CudaConvNet, ConvSpec


def run_in_eda(cmd: str, work_sub: str, timeout: int = 3600) -> subprocess.CompletedProcess:
    return subprocess.run(
        [
            "docker", "run", "--rm", "--user", f"{os.getuid()}:{os.getgid()}",
            "-v", f"{REPO_ROOT}:/work",
            "-w", f"/work/{work_sub}",
            "hpretl/iic-osic-tools:latest", "--skip", "bash", "-lc", cmd,
        ],
        capture_output=True, text=True, timeout=timeout,
    )


def legal_sky130(w_um: float, l_um: float, is_p: bool) -> tuple[float, float]:
    l_min = 0.35 if is_p else 0.15
    l_s = max(l_min, min(4.0, round(l_um / 0.01) * 0.01))
    w_s = max(0.42, min(20.0, round(w_um / 0.01) * 0.01))
    return w_s, l_s


def pack_signals_into_columns(
    rows_by_sig: dict[int, set[int]], max_tracks: int = 4
) -> tuple[list[list[int]], dict[int, tuple[int, int]]]:
    """Greedy set packing: zero row overlap within each physical column, <= max_tracks M4 wires/col."""
    cols: list[tuple[set[int], list[int]]] = []
    for sig, rset in sorted(rows_by_sig.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        placed = False
        for c_rows, c_sigs in cols:
            if len(c_sigs) < max_tracks and not (c_rows & rset):
                c_rows |= rset
                c_sigs.append(sig)
                placed = True
                break
        if not placed:
            cols.append((set(rset), [sig]))
    sig_map: dict[int, tuple[int, int]] = {}
    col_lists: list[list[int]] = []
    for ci, (_, sigs) in enumerate(cols):
        col_lists.append(sigs)
        for ti, s in enumerate(sigs):
            sig_map[s] = (ci, ti)
    return col_lists, sig_map


def pack_horizontal_channel(segments: list[tuple[str, float, float]]) -> tuple[int, dict[str, int]]:
    """Left-edge horizontal M3 channel router: packs non-overlapping [x1, x2] nets onto min M3 tracks."""
    tracks: list[list[tuple[float, float]]] = []
    net_track: dict[str, int] = {}
    margin = 1.05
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

    layers = []
    for li, d in enumerate(net.descs):
        sp = 2 * d.fan_in + 2
        inv_wp, inv_lp = legal_sky130(float(w_all[d.inv_param_off]), float(l_all[d.inv_param_off]), True)
        inv_wn, inv_ln = legal_sky130(float(w_all[d.inv_param_off + 1]), float(l_all[d.inv_param_off + 1]), False)
        neurons = []
        used_p_in: set[int] = set()
        used_n_in: set[int] = set()
        for co in range(d.c_out):
            base = d.xbar_param_off + co * sp
            pmos, nmos = [], []
            for f in range(d.fan_in):
                mp = base + 2 * f
                if net.active[mp]:
                    ws, ls = legal_sky130(float(w_all[mp]), float(l_all[mp]), True)
                    pmos.append({"f": f, "w": ws, "l": ls})
                    used_p_in.add(f)
                mn = base + 2 * f + 1
                if net.active[mn]:
                    ws, ls = legal_sky130(float(w_all[mn]), float(l_all[mn]), False)
                    nmos.append({"f": f, "w": ws, "l": ls})
                    used_n_in.add(f)
            bp = base + 2 * d.fan_in
            bn = base + 2 * d.fan_in + 1
            bp_wl = legal_sky130(float(w_all[bp]), float(l_all[bp]), True) if net.active[bp] else None
            bn_wl = legal_sky130(float(w_all[bn]), float(l_all[bn]), False) if net.active[bn] else None
            neurons.append({"co": co, "pmos": pmos, "nmos": nmos, "bp": bp_wl, "bn": bn_wl})
        layers.append({
            "li": li, "din": d.fan_in, "cout": d.c_out,
            "inv_wp": inv_wp, "inv_lp": inv_lp, "inv_wn": inv_wn, "inv_ln": inv_ln,
            "used_p_in": sorted(used_p_in), "used_n_in": sorted(used_n_in),
            "neurons": neurons,
            "sim_inv_wire_um": float(d.inv_wire_um), "sim_out_wire_um": float(d.out_wire_um),
        })
    return {"vdd": vdd, "dims": dims, "layers": layers}


def build_magic_tcl_and_sch(
    spec: dict,
    cell_base: str,
    layer1_only: bool = False,
    extresist_tol: float = 10.0,
    skip_rc_pex: bool = False,
) -> tuple[str, str, dict]:
    """Generate 100% DRC-clean, LVS-clean SKY130A Magic Tcl + golden SPICE schematic with hardened PDN."""
    H = spec["dims"][1]
    cell_name = f"{cell_base}_l1" if layer1_only else cell_base

    # Pre-pack both layers to size column pitch & PDN trunks cleanly
    max_xbar_tracks = 2 if H >= 512 else 4
    packed_layers = []
    max_inv_rows = 1
    for L in ([spec["layers"][1]] if layer1_only else spec["layers"]):
        nr_sig: dict[int, set[int]] = {}
        pr_sig: dict[int, set[int]] = {}
        for nr in L["neurons"]:
            co = nr["co"]
            for d in nr["nmos"]:
                nr_sig.setdefault(d["f"], set()).add(co)
            for d in nr["pmos"]:
                pr_sig.setdefault(d["f"], set()).add(co)
        nc, nm = pack_signals_into_columns(nr_sig, max_tracks=max_xbar_tracks)
        pc, pm = pack_signals_into_columns(pr_sig, max_tracks=max_xbar_tracks)
        n_sig_cols = max(len(nc), len(pc), 1)
        inv_cols_per_row = max(1, min(len(L["used_p_in"]), n_sig_cols))
        n_inv_rows = max(1, int(math.ceil(len(L["used_p_in"]) / inv_cols_per_row))) if L["used_p_in"] else 0
        max_inv_rows = max(max_inv_rows, n_inv_rows)
        packed_layers.append((nc, nm, pc, pm, n_sig_cols, inv_cols_per_row, n_inv_rows))

    # Dynamic M4 tracks per column: [0..T-1] N, [T..2T-1] P, [2T..2T+2*n_inv_rows-1] inverters
    TRACK_PITCH = 0.86
    n_tracks_per_col = 2 * max_xbar_tracks + 2 * max_inv_rows
    COL_W = max(9.6, round(1.80 + (n_tracks_per_col - 1) * TRACK_PITCH + 0.90, 2))

    # Hardened M5 PDN parameters (wider trunks & buses for large H)
    M5_TRUNK_W = 6.0 if H >= 256 else 4.0
    M5_BUS_W = 60.0 if H >= 256 else 40.0
    M5_GAP = 2.0  # > 1.60 um met5.2
    PWR_ALLEY_EVERY = 12
    PWR_ALLEY_W = round(2 * M5_TRUNK_W + M5_GAP + 2.4, 2)  # 14.4 um (4um trunks) or 18.4 um (6um trunks)
    LEFT_MARGIN = round(1.0 + PWR_ALLEY_W, 2)

    def col_x_left(ci: int) -> float:
        n_alleys = ci // PWR_ALLEY_EVERY
        return LEFT_MARGIN + ci * COL_W + n_alleys * PWR_ALLEY_W

    def track_x(ci: int, ti: int) -> float:
        return col_x_left(ci) + 0.90 + ti * TRACK_PITCH

    # Unique PCells cache
    pcell_defs: dict[tuple[bool, float, float], str] = {}

    def reg_pcell(is_p: bool, w: float, l: float) -> str:
        key = (is_p, round(w, 2), round(l, 2))
        if key not in pcell_defs:
            pcell_defs[key] = f"pc_{'p' if is_p else 'n'}_{int(round(w*100)):04d}_{int(round(l*100)):03d}"
        return pcell_defs[key]

    target_layers = [spec["layers"][1]] if layer1_only else spec["layers"]
    for L in target_layers:
        reg_pcell(True, L["inv_wp"], L["inv_lp"])
        reg_pcell(False, L["inv_wn"], L["inv_ln"])
        for nr in L["neurons"]:
            for d in nr["pmos"]:
                reg_pcell(True, d["w"], d["l"])
            for d in nr["nmos"]:
                reg_pcell(False, d["w"], d["l"])
            if nr["bp"]:
                reg_pcell(True, nr["bp"][0], nr["bp"][1])
            if nr["bn"]:
                reg_pcell(False, nr["bn"][0], nr["bn"][1])

    half_m5 = M5_TRUNK_W / 2.0
    # 2 side-by-side via4 pads on 4um trunk (at +/-0.95 -> pad +/-0.90 merges cleanly to 3.70 um < 4.0 um!),
    # or 3 side-by-side via4 pads on 6um trunk (at -1.90, 0, +1.90 -> 5.60 um < 6.0 um!)
    via4_offs = [-1.90, 0.0, 1.90] if M5_TRUNK_W >= 6.0 else [-0.95, 0.95]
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
        "# --- Reusable DRC-proven SKY130A metal/via/tap helpers ---",
        "proc bridge_m1_h {x1 x2 cy} {",
        "    set xlo [expr {min($x1, $x2) - 0.08}]; set xhi [expr {max($x1, $x2) + 0.08}]",
        "    box $xlo [expr {$cy - 0.16}] $xhi [expr {$cy + 0.16}]; paint m1",
        "}",
        "proc bridge_m1_v {cx y1 y2} {",
        "    set ylo [expr {min($y1, $y2)}]; set yhi [expr {max($y1, $y2) + 0.07}]",
        "    box [expr {$cx - 0.07}] $ylo [expr {$cx + 0.07}] $yhi; paint m1",
        "}",
        "proc place_via1 {cx cy} {",
        "    box [expr {$cx - 0.19}] [expr {$cy - 0.19}] [expr {$cx + 0.19}] [expr {$cy + 0.19}]; paint m1; paint m2",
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
        "# --- Build cached PCell subcells (1 magic::gencell per unique W,L) ---",
        "array set PC_SX {}; array set PC_SY {}; array set PC_DX {}; array set PC_DY {}; array set PC_GX {}; array set PC_GY {}; array set PC_W {}; array set PC_H {}",
    ]

    for (is_p, w, l), cname in sorted(pcell_defs.items()):
        dev_type = "sky130::sky130_fd_pr__pfet_01v8_lvt" if is_p else "sky130::sky130_fd_pr__nfet_01v8_lvt"
        tcl += [
            f"load {cname} -silent",
            "units microns",
            "box 0 0 0 0",
            f"magic::gencell {dev_type} m0 w {w:.2f} l {l:.2f} nf 1 guard 0 full_metal 1 topc 1 botc 0 conn_gates 1 doports 1",
            "select cell m0; set tcb [box values]; pushstack; units microns; select top cell; set scb [box values]",
            "set ox [expr {[lindex $tcb 0] - [lindex $scb 0]}]; set oy [expr {[lindex $tcb 1] - [lindex $scb 1]}]",
            "goto S; set pb [box values]; set PC_SX(" + cname + ") [expr {$ox + 0.5*([lindex $pb 0]+[lindex $pb 2])}]; set PC_SY(" + cname + ") [expr {$oy + 0.5*([lindex $pb 1]+[lindex $pb 3])}]",
            "goto D; set pb [box values]; set PC_DX(" + cname + ") [expr {$ox + 0.5*([lindex $pb 0]+[lindex $pb 2])}]; set PC_DY(" + cname + ") [expr {$oy + 0.5*([lindex $pb 1]+[lindex $pb 3])}]",
            "goto G; set pb [box values]; set PC_GX(" + cname + ") [expr {$ox + 0.5*([lindex $pb 0]+[lindex $pb 2])}]; set PC_GY(" + cname + ") [expr {$oy + 0.5*([lindex $pb 1]+[lindex $pb 3])}]",
            "popstack; units microns",
            "set PC_W(" + cname + ") [expr {[lindex $tcb 2] - [lindex $tcb 0]}]; set PC_H(" + cname + ") [expr {[lindex $tcb 3] - [lindex $tcb 1]}]",
            f"save {cname}.mag",
        ]

    tcl += [
        "",
        f"load {cell_name} -silent",
        "units microns",
        "",
        "proc place_fet {cname x0 y0 y_src y_drn y_gate_stub x_m4_trk is_bias_vdd is_bias_vss} {",
        "    global PC_SX PC_SY PC_DX PC_DY PC_GX PC_GY",
        "    box $x0 $y0 $x0 $y0",
        "    getcell $cname",
        "    set sx [expr {$x0 + $PC_SX($cname)}]; set sy [expr {$y0 + $PC_SY($cname)}]",
        "    set dx [expr {$x0 + $PC_DX($cname)}]; set dy [expr {$y0 + $PC_DY($cname)}]",
        "    set gx [expr {$x0 + $PC_GX($cname)}]; set gy [expr {$y0 + $PC_GY($cname)}]",
        "    set sxv [expr {$sx + 0.55}]; set dxv [expr {$dx - 0.55}]",
        "    bridge_m1_h $sx $sxv $sy; place_via1 $sxv $sy; route_m2_v $sxv $sy $y_src; place_via2 $sxv $y_src",
        "    bridge_m1_h $dx $dxv $dy; place_via1 $dxv $dy; route_m2_v $dxv $dy $y_drn; place_via2 $dxv $y_drn",
        "    if {$is_bias_vdd || $is_bias_vss} {",
        "        set gyv [expr {$gy + 0.45}]",
        "        bridge_m1_v $gx $gy $gyv; place_via1 $gx $gyv; route_m2_v $gx $gyv $y_gate_stub; place_via2 $gx $y_gate_stub",
        "    } else {",
        "        bridge_m1_v $gx $gy $y_gate_stub; place_via1 $gx $y_gate_stub; place_via2 $gx $y_gate_stub",
        "        route_m3_h $gx $x_m4_trk $y_gate_stub",
        "        place_via3 $x_m4_trk $y_gate_stub",
        "    }",
        "}",
        "",
        "proc place_inv {cn_n cn_p x0 y_vss y_n y_out y_p y_vdd x_in_m4 x_out_m4} {",
        "    global PC_SX PC_SY PC_DX PC_DY PC_GX PC_GY",
        "    box $x0 $y_n $x0 $y_n; getcell $cn_n",
        "    set nsx [expr {$x0 + $PC_SX($cn_n)}]; set nsy [expr {$y_n + $PC_SY($cn_n)}]",
        "    set ndx [expr {$x0 + $PC_DX($cn_n)}]; set ndy [expr {$y_n + $PC_DY($cn_n)}]",
        "    set ngx [expr {$x0 + $PC_GX($cn_n)}]; set ngy [expr {$y_n + $PC_GY($cn_n)}]",
        "    box $x0 $y_p $x0 $y_p; getcell $cn_p",
        "    set psx [expr {$x0 + $PC_SX($cn_p)}]; set psy [expr {$y_p + $PC_SY($cn_p)}]",
        "    set pdx [expr {$x0 + $PC_DX($cn_p)}]; set pdy [expr {$y_p + $PC_DY($cn_p)}]",
        "    set pgx [expr {$x0 + $PC_GX($cn_p)}]; set pgy [expr {$y_p + $PC_GY($cn_p)}]",
        "    set nsxv [expr {$nsx + 0.55}]; bridge_m1_h $nsx $nsxv $nsy; place_via1 $nsxv $nsy; route_m2_v $nsxv $nsy $y_vss; place_via2 $nsxv $y_vss",
        "    set psxv [expr {$psx + 0.55}]; bridge_m1_h $psx $psxv $psy; place_via1 $psxv $psy; route_m2_v $psxv $psy $y_vdd; place_via2 $psxv $y_vdd",
        "    set ndxv [expr {$ndx - 0.55}]; set pdxv [expr {$pdx - 0.55}]",
        "    bridge_m1_h $ndx $ndxv $ndy; place_via1 $ndxv $ndy; route_m2_v $ndxv $ndy $y_out; place_via2 $ndxv $y_out",
        "    bridge_m1_h $pdx $pdxv $pdy; place_via1 $pdxv $pdy; route_m2_v $pdxv $pdy $y_out; place_via2 $pdxv $y_out",
        "    route_m3_h $ndxv $pdxv $y_out; route_m3_h $ndxv $x_out_m4 $y_out; place_via3 $x_out_m4 $y_out",
        "    set y_in_g [expr {$y_out - 1.1}]",
        "    bridge_m1_v $ngx $ngy $y_in_g; place_via1 $ngx $y_in_g",
        "    set pgyv [expr {$pgy + 0.45}]; bridge_m1_v $pgx $pgy $pgyv; place_via1 $pgx $pgyv",
        "    route_m2_v $ngx $y_in_g $pgyv",
        "    if {abs($pgx - $ngx) > 0.01} { box [expr {min($ngx,$pgx)-0.16}] [expr {$pgyv-0.16}] [expr {max($ngx,$pgx)+0.16}] [expr {$pgyv+0.16}]; paint m2 }",
        "    place_via2 $ngx $y_in_g; route_m3_h $ngx $x_in_m4 $y_in_g; place_via3 $x_in_m4 $y_in_g",
        "}",
        "",
    ]

    sch_devs: list[str] = []
    vdd_rails: list[tuple[float, float, float]] = []
    vss_rails: list[tuple[float, float, float]] = []
    meta_blocks: dict[str, dict] = {}

    def emit_xbar_and_invs(
        L: dict,
        pack_info: tuple,
        y_start: float,
        in_pfx: str,
        inb_pfx: str,
        out_pfx: str,
        add_in_ports: bool,
        add_out_ports: bool,
    ):
        nonlocal tcl
        n_cols, n_map, p_cols, p_map, n_sig_cols, inv_cols_per_row, n_inv_rows = pack_info
        bias_col_n = n_sig_cols
        bias_col_p = n_sig_cols + 1
        total_cols = n_sig_cols + 2
        x_left = 1.0
        x_right = col_x_left(total_cols - 1) + COL_W + 2.0

        x_trk_n: dict[int, float] = {f: track_x(ci, ti) for f, (ci, ti) in n_map.items()}
        x_trk_p: dict[int, float] = {f: track_x(ci, max_xbar_tracks + ti) for f, (ci, ti) in p_map.items()}

        used_p = L["used_p_in"]
        cn_inv_n = reg_pcell(False, L["inv_wn"], L["inv_ln"])
        cn_inv_p = reg_pcell(True, L["inv_wp"], L["inv_lp"])
        inv_hn = L["inv_wn"] + 2.2
        inv_hp = L["inv_wp"] + 2.2

        inv_in_x: dict[int, float] = {}
        inv_out_x: dict[int, float] = {}
        inv_in_y: dict[int, float] = {}
        inv_out_y: dict[int, float] = {}

        y_cur = y_start
        for ir in range(n_inv_rows):
            y_vss = y_cur + 1.6
            y_n = y_vss + 2.4
            y_out = y_n + inv_hn + 2.4
            y_p = y_out + 2.4
            y_vdd = y_p + inv_hp + 2.4
            tcl += [
                f"# Layer {L['li']} Inverter Row {ir}",
                f"box {x_left:.3f} {y_vss-0.60:.3f} {x_right:.3f} {y_vss+0.60:.3f}; paint m3",
                f"box {x_left:.3f} {y_vdd-0.60:.3f} {x_right:.3f} {y_vdd+0.60:.3f}; paint m3",
                f"box {x_left-0.4:.3f} {y_p-1.0:.3f} {x_right+0.4:.3f} {y_vdd+1.2:.3f}; paint nwell",
            ]
            vss_rails.append((x_left, x_right, y_vss))
            vdd_rails.append((x_left, x_right, y_vdd))
            for ci in range(total_cols):
                tx = col_x_left(ci) + 0.50
                tcl += [f"place_ptap {tx:.3f} {y_vss:.3f}", f"place_ntap {tx:.3f} {y_vdd:.3f}"]
                if L["inv_wn"] > 8.0:
                    for y_pt2 in (y_n + 0.35 * L["inv_wn"], y_n + 0.70 * L["inv_wn"]):
                        tcl += [
                            f"box {tx-0.40:.3f} {y_pt2-0.40:.3f} {tx+0.40:.3f} {y_pt2+0.40:.3f}; paint psd",
                            f"box {tx-0.15:.3f} {y_pt2-0.15:.3f} {tx+0.15:.3f} {y_pt2+0.15:.3f}; paint psc",
                            f"box {tx-0.26:.3f} {y_pt2-0.26:.3f} {tx+0.26:.3f} {y_pt2+0.26:.3f}; paint li1",
                            f"box {tx-0.11:.3f} {y_pt2-0.11:.3f} {tx+0.11:.3f} {y_pt2+0.11:.3f}; paint mcon",
                            f"box {tx-0.24:.3f} {y_pt2-0.24:.3f} {tx+0.24:.3f} {y_pt2+0.24:.3f}; paint m1",
                            f"place_via1 {tx:.3f} {y_pt2:.3f}; route_m2_v {tx:.3f} {y_vss:.3f} {y_pt2:.3f}",
                        ]
                if L["inv_wp"] > 8.0:
                    for y_nt2 in (y_p + 0.35 * L["inv_wp"], y_p + 0.70 * L["inv_wp"]):
                        tcl += [
                            f"box {tx-0.40:.3f} {y_nt2-0.40:.3f} {tx+0.40:.3f} {y_nt2+0.40:.3f}; paint nsd",
                            f"box {tx-0.15:.3f} {y_nt2-0.15:.3f} {tx+0.15:.3f} {y_nt2+0.15:.3f}; paint nsc",
                            f"box {tx-0.26:.3f} {y_nt2-0.26:.3f} {tx+0.26:.3f} {y_nt2+0.26:.3f}; paint li1",
                            f"box {tx-0.11:.3f} {y_nt2-0.11:.3f} {tx+0.11:.3f} {y_nt2+0.11:.3f}; paint mcon",
                            f"box {tx-0.24:.3f} {y_nt2-0.24:.3f} {tx+0.24:.3f} {y_nt2+0.24:.3f}; paint m1",
                            f"place_via1 {tx:.3f} {y_nt2:.3f}; route_m2_v {tx:.3f} {y_nt2:.3f} {y_vdd:.3f}",
                        ]

            chunk = used_p[ir * inv_cols_per_row : (ir + 1) * inv_cols_per_row]
            for idx_in_row, f in enumerate(chunk):
                ci = idx_in_row
                x0 = col_x_left(ci) + 2.2
                t_in = 2 * max_xbar_tracks + 2 * ir
                t_out = t_in + 1
                xi_m4 = track_x(ci, t_in)
                xo_m4 = track_x(ci, t_out)
                tcl.append(
                    f"place_inv {cn_inv_n} {cn_inv_p} {x0:.3f} {y_vss:.3f} {y_n:.3f} {y_out:.3f} {y_p:.3f} {y_vdd:.3f} {xi_m4:.3f} {xo_m4:.3f}"
                )
                inv_in_x[f] = xi_m4
                inv_out_x[f] = xo_m4
                inv_in_y[f] = y_out - 1.1
                inv_out_y[f] = y_out
                sch_devs.append(f"Xinv_p_l{L['li']}_{f} {inb_pfx}{f} {in_pfx}{f} vdd vdd sky130_fd_pr__pfet_01v8_lvt w={L['inv_wp']:.2f} l={L['inv_lp']:.2f}")
                sch_devs.append(f"Xinv_n_l{L['li']}_{f} {inb_pfx}{f} {in_pfx}{f} vss vss sky130_fd_pr__nfet_01v8_lvt w={L['inv_wn']:.2f} l={L['inv_ln']:.2f}")
            y_cur = y_vdd + 3.4

        # Zero-crossing horizontal M3 channel
        chan_segs: list[tuple[str, float, float]] = []
        for f in used_p:
            chan_segs.append((f"xb_{f}", inv_out_x[f], x_trk_p[f]))
        both_in = sorted(set(used_p) & set(L["used_n_in"]))
        for f in both_in:
            chan_segs.append((f"x_{f}", inv_in_x[f], x_trk_n[f]))
        n_chan_trks, chan_trk_map = pack_horizontal_channel(chan_segs)
        y_chan_bot = y_cur + 2.0
        CHAN_PITCH = 0.92
        y_chan_top = y_chan_bot + max(1, n_chan_trks) * CHAN_PITCH + 2.4

        xbar_y_bot = y_chan_top + 1.5
        for f in used_p:
            yt = y_chan_bot + chan_trk_map[f"xb_{f}"] * CHAN_PITCH
            tcl += [
                f"route_m4_v {inv_out_x[f]:.3f} {inv_out_y[f]:.3f} {yt:.3f}",
                f"place_via3 {inv_out_x[f]:.3f} {yt:.3f}",
                f"route_m3_h {inv_out_x[f]:.3f} {x_trk_p[f]:.3f} {yt:.3f}",
                f"place_via3 {x_trk_p[f]:.3f} {yt:.3f}",
            ]
        for f in both_in:
            yt = y_chan_bot + chan_trk_map[f"x_{f}"] * CHAN_PITCH
            tcl += [
                f"route_m4_v {inv_in_x[f]:.3f} {inv_in_y[f]:.3f} {yt:.3f}",
                f"place_via3 {inv_in_x[f]:.3f} {yt:.3f}",
                f"route_m3_h {inv_in_x[f]:.3f} {x_trk_n[f]:.3f} {yt:.3f}",
                f"place_via3 {x_trk_n[f]:.3f} {yt:.3f}",
            ]

        all_active_in = sorted(set(L["used_p_in"]) | set(L["used_n_in"]))
        in_pin_x: dict[int, float] = {f: (x_trk_n[f] if f in x_trk_n else inv_in_x[f]) for f in all_active_in}

        # Crossbar rows
        y_cur = xbar_y_bot
        n_m4_ymax: dict[int, float] = {}
        p_m4_ymax: dict[int, float] = {}
        out_rail_map: dict[int, tuple[float, float]] = {}

        for nr in L["neurons"]:
            co = nr["co"]
            max_wn = max([d["w"] for d in nr["nmos"]] + ([nr["bn"][0]] if nr["bn"] else [0.5]))
            max_wp = max([d["w"] for d in nr["pmos"]] + ([nr["bp"][0]] if nr["bp"] else [0.5]))
            hn = max_wn + 1.2
            hp = max_wp + 1.2

            y_vss = y_cur + 1.6
            y_n = y_vss + 2.4
            y_gn = y_n + hn + 0.9
            y_vout = y_gn + 1.8
            y_p = y_vout + 2.2
            y_gp = y_p + hp + 0.9
            y_vdd = y_gp + 2.0

            tcl += [
                f"# Layer {L['li']} Neuron {co} (max_wn={max_wn:.2f}, max_wp={max_wp:.2f})",
                f"box {x_left:.3f} {y_vss-0.60:.3f} {x_right:.3f} {y_vss+0.60:.3f}; paint m3",
                f"box {x_left:.3f} {y_vout-0.40:.3f} {x_right:.3f} {y_vout+0.40:.3f}; paint m3",
                f"box {x_left:.3f} {y_vdd-0.60:.3f} {x_right:.3f} {y_vdd+0.60:.3f}; paint m3",
                f"box {x_left-0.4:.3f} {y_p-1.0:.3f} {x_right+0.4:.3f} {y_vdd+1.2:.3f}; paint nwell",
            ]
            vss_rails.append((x_left, x_right, y_vss))
            vdd_rails.append((x_left, x_right, y_vdd))
            for ci in range(total_cols):
                tx = col_x_left(ci) + 0.50
                tcl += [f"place_ptap {tx:.3f} {y_vss:.3f}", f"place_ntap {tx:.3f} {y_vdd:.3f}"]
                if L["inv_wn"] > 8.0:
                    for y_pt2 in (y_n + 0.35 * L["inv_wn"], y_n + 0.70 * L["inv_wn"]):
                        tcl += [
                            f"box {tx-0.40:.3f} {y_pt2-0.40:.3f} {tx+0.40:.3f} {y_pt2+0.40:.3f}; paint psd",
                            f"box {tx-0.15:.3f} {y_pt2-0.15:.3f} {tx+0.15:.3f} {y_pt2+0.15:.3f}; paint psc",
                            f"box {tx-0.26:.3f} {y_pt2-0.26:.3f} {tx+0.26:.3f} {y_pt2+0.26:.3f}; paint li1",
                            f"box {tx-0.11:.3f} {y_pt2-0.11:.3f} {tx+0.11:.3f} {y_pt2+0.11:.3f}; paint mcon",
                            f"box {tx-0.24:.3f} {y_pt2-0.24:.3f} {tx+0.24:.3f} {y_pt2+0.24:.3f}; paint m1",
                            f"place_via1 {tx:.3f} {y_pt2:.3f}; route_m2_v {tx:.3f} {y_vss:.3f} {y_pt2:.3f}",
                        ]
                if L["inv_wp"] > 8.0:
                    for y_nt2 in (y_p + 0.35 * L["inv_wp"], y_p + 0.70 * L["inv_wp"]):
                        tcl += [
                            f"box {tx-0.40:.3f} {y_nt2-0.40:.3f} {tx+0.40:.3f} {y_nt2+0.40:.3f}; paint nsd",
                            f"box {tx-0.15:.3f} {y_nt2-0.15:.3f} {tx+0.15:.3f} {y_nt2+0.15:.3f}; paint nsc",
                            f"box {tx-0.26:.3f} {y_nt2-0.26:.3f} {tx+0.26:.3f} {y_nt2+0.26:.3f}; paint li1",
                            f"box {tx-0.11:.3f} {y_nt2-0.11:.3f} {tx+0.11:.3f} {y_nt2+0.11:.3f}; paint mcon",
                            f"box {tx-0.24:.3f} {y_nt2-0.24:.3f} {tx+0.24:.3f} {y_nt2+0.24:.3f}; paint m1",
                            f"place_via1 {tx:.3f} {y_nt2:.3f}; route_m2_v {tx:.3f} {y_nt2:.3f} {y_vdd:.3f}",
                        ]
                if max_wn > 8.0:
                    y_pt2 = y_n + 0.5 * max_wn
                    tcl += [
                        f"box {tx-0.40:.3f} {y_pt2-0.40:.3f} {tx+0.40:.3f} {y_pt2+0.40:.3f}; paint psd",
                        f"box {tx-0.15:.3f} {y_pt2-0.15:.3f} {tx+0.15:.3f} {y_pt2+0.15:.3f}; paint psc",
                        f"box {tx-0.26:.3f} {y_pt2-0.26:.3f} {tx+0.26:.3f} {y_pt2+0.26:.3f}; paint li1",
                        f"box {tx-0.11:.3f} {y_pt2-0.11:.3f} {tx+0.11:.3f} {y_pt2+0.11:.3f}; paint mcon",
                        f"box {tx-0.24:.3f} {y_pt2-0.24:.3f} {tx+0.24:.3f} {y_pt2+0.24:.3f}; paint m1",
                        f"place_via1 {tx:.3f} {y_pt2:.3f}; route_m2_v {tx:.3f} {y_vss:.3f} {y_pt2:.3f}",
                    ]
                if max_wp > 8.0:
                    y_nt2 = y_p + 0.5 * max_wp
                    tcl += [
                        f"box {tx-0.40:.3f} {y_nt2-0.40:.3f} {tx+0.40:.3f} {y_nt2+0.40:.3f}; paint nsd",
                        f"box {tx-0.15:.3f} {y_nt2-0.15:.3f} {tx+0.15:.3f} {y_nt2+0.15:.3f}; paint nsc",
                        f"box {tx-0.26:.3f} {y_nt2-0.26:.3f} {tx+0.26:.3f} {y_nt2+0.26:.3f}; paint li1",
                        f"box {tx-0.11:.3f} {y_nt2-0.11:.3f} {tx+0.11:.3f} {y_nt2+0.11:.3f}; paint mcon",
                        f"box {tx-0.24:.3f} {y_nt2-0.24:.3f} {tx+0.24:.3f} {y_nt2+0.24:.3f}; paint m1",
                        f"place_via1 {tx:.3f} {y_nt2:.3f}; route_m2_v {tx:.3f} {y_nt2:.3f} {y_vdd:.3f}",
                    ]

            for d in nr["nmos"]:
                f = d["f"]
                ci, _ = n_map[f]
                x0 = col_x_left(ci) + 2.0
                cn = reg_pcell(False, d["w"], d["l"])
                tcl.append(f"place_fet {cn} {x0:.3f} {y_n:.3f} {y_vss:.3f} {y_vout:.3f} {y_gn:.3f} {x_trk_n[f]:.3f} 0 0")
                n_m4_ymax[f] = max(n_m4_ymax.get(f, y_gn), y_gn)
                sch_devs.append(f"Xn_l{L['li']}_c{co}_f{f} {out_pfx}{co} {in_pfx}{f} vss vss sky130_fd_pr__nfet_01v8_lvt w={d['w']:.2f} l={d['l']:.2f}")

            for d in nr["pmos"]:
                f = d["f"]
                ci, _ = p_map[f]
                x0 = col_x_left(ci) + 2.0
                cn = reg_pcell(True, d["w"], d["l"])
                tcl.append(f"place_fet {cn} {x0:.3f} {y_p:.3f} {y_vdd:.3f} {y_vout:.3f} {y_gp:.3f} {x_trk_p[f]:.3f} 0 0")
                p_m4_ymax[f] = max(p_m4_ymax.get(f, y_gp), y_gp)
                sch_devs.append(f"Xp_l{L['li']}_c{co}_f{f} {out_pfx}{co} {inb_pfx}{f} vdd vdd sky130_fd_pr__pfet_01v8_lvt w={d['w']:.2f} l={d['l']:.2f}")

            if nr["bn"]:
                xb_n = col_x_left(bias_col_n) + 2.0
                cn = reg_pcell(False, nr["bn"][0], nr["bn"][1])
                tcl.append(f"place_fet {cn} {xb_n:.3f} {y_n:.3f} {y_vss:.3f} {y_vout:.3f} {y_vdd:.3f} 0.0 1 0")
                sch_devs.append(f"Xbn_l{L['li']}_c{co} {out_pfx}{co} vdd vss vss sky130_fd_pr__nfet_01v8_lvt w={nr['bn'][0]:.2f} l={nr['bn'][1]:.2f}")
            if nr["bp"]:
                xb_p = col_x_left(bias_col_p) + 2.0
                cn = reg_pcell(True, nr["bp"][0], nr["bp"][1])
                tcl.append(f"place_fet {cn} {xb_p:.3f} {y_p:.3f} {y_vdd:.3f} {y_vout:.3f} {y_vss:.3f} 0.0 0 1")
                sch_devs.append(f"Xbp_l{L['li']}_c{co} {out_pfx}{co} vss vdd vdd sky130_fd_pr__pfet_01v8_lvt w={nr['bp'][0]:.2f} l={nr['bp'][1]:.2f}")

            if add_out_ports:
                tcl.append(f"box {x_right-0.8:.3f} {y_vout-0.25:.3f} {x_right-0.2:.3f} {y_vout+0.25:.3f}; label {out_pfx}{co} c m3; port make")
            out_rail_map[co] = (x_right, y_vout)
            y_cur = y_vdd + 3.4

        for f, xt in x_trk_n.items():
            y_lo = (y_chan_bot + chan_trk_map[f"x_{f}"] * CHAN_PITCH) if f in both_in else xbar_y_bot
            y_hi = n_m4_ymax[f]
            tcl.append(f"route_m4_v {xt:.3f} {y_lo:.3f} {y_hi:.3f}")
            if add_in_ports:
                tcl.append(f"box {xt-0.14:.3f} {y_lo-0.14:.3f} {xt+0.14:.3f} {y_lo+0.14:.3f}; label {in_pfx}{f} c m4; port make")
        for f, xt in x_trk_p.items():
            y_lo = y_chan_bot + chan_trk_map[f"xb_{f}"] * CHAN_PITCH
            y_hi = p_m4_ymax[f]
            tcl.append(f"route_m4_v {xt:.3f} {y_lo:.3f} {y_hi:.3f}")
        if add_in_ports:
            for f in sorted(set(used_p) - set(L["used_n_in"])):
                xi, yi = inv_in_x[f], inv_in_y[f]
                tcl.append(f"box {xi-0.14:.3f} {yi-0.14:.3f} {xi+0.14:.3f} {yi+0.14:.3f}; label {in_pfx}{f} c m4; port make")

        meta_blocks[f"layer_{L['li']}"] = {
            "n_sig_cols": n_sig_cols, "n_inv_rows": n_inv_rows,
            "n_chan_tracks": n_chan_trks, "x_right_um": x_right,
            "y_bot_um": y_start, "y_top_um": y_cur,
        }
        return y_cur, in_pin_x, out_rail_map, x_right, total_cols, y_chan_bot, chan_trk_map, inv_in_y, xbar_y_bot

    if layer1_only:
        L1 = spec["layers"][1]
        y_top, in_pin_x, out_rails, x_right_max, max_cols, _, _, _, _ = emit_xbar_and_invs(
            L1, packed_layers[0], 0.0, "h", "hb", "vo", add_in_ports=True, add_out_ports=True
        )
        ports = ["vdd", "vss"] + [f"h{f}" for f in sorted(set(L1["used_p_in"]) | set(L1["used_n_in"]))] + [f"vo{c}" for c in range(10)]
    else:
        L0, L1 = spec["layers"][0], spec["layers"][1]
        y_l0_top, l0_in_x, l0_out_rails, x_r0, c0, _, _, _, _ = emit_xbar_and_invs(
            L0, packed_layers[0], 0.0, "x", "xb", "h", add_in_ports=True, add_out_ports=False
        )
        active_h = sorted(set(L1["used_p_in"]) | set(L1["used_n_in"]))
        y_bridge_bot = y_l0_top + 2.4
        y_l1_start = y_bridge_bot + max(1, len(active_h)) * 0.92 + 4.0
        y_top, l1_in_x, l1_out_rails, x_r1, c1, l1_chan_bot, l1_chan_map, l1_inv_in_y, l1_xbar_y_bot = emit_xbar_and_invs(
            L1, packed_layers[1], y_l1_start, "h", "hb", "vo", add_in_ports=False, add_out_ports=True
        )
        x_right_max = max(x_r0, x_r1)
        max_cols = max(c0, c1)

        tcl.append(f"# --- Inter-Layer L0 -> L1 Bus ({len(active_h)} active h_c nets) ---")
        for idx_h, c in enumerate(active_h):
            xr, yv = l0_out_rails[c]
            xb_m4 = x_r0 + 1.5 + idx_h * 0.90
            yb_m3 = y_bridge_bot + idx_h * 0.92
            xl1_m4 = l1_in_x[c]
            if f"x_{c}" in l1_chan_map:
                yl1_dst = l1_chan_bot + l1_chan_map[f"x_{c}"] * 0.92
            elif c in l1_inv_in_y:
                yl1_dst = l1_inv_in_y[c]
            else:
                yl1_dst = l1_xbar_y_bot
            tcl += [
                f"route_m3_h {xr:.3f} {xb_m4:.3f} {yv:.3f}",
                f"place_via3 {xb_m4:.3f} {yv:.3f}",
                f"route_m4_v {xb_m4:.3f} {yv:.3f} {yb_m3:.3f}",
                f"place_via3 {xb_m4:.3f} {yb_m3:.3f}",
                f"route_m3_h {xb_m4:.3f} {xl1_m4:.3f} {yb_m3:.3f}",
                f"place_via3 {xl1_m4:.3f} {yb_m3:.3f}",
                f"route_m4_v {xl1_m4:.3f} {yb_m3:.3f} {yl1_dst:.3f}",
            ]
        ports = ["vdd", "vss"] + [f"x{f}" for f in sorted(set(L0["used_p_in"]) | set(L0["used_n_in"]))] + [f"vo{c}" for c in range(10)]

    # --- Hardened Global M5 Power Distribution Network ---
    # Left edge alley: xvdd = 1.0 + 1.0 + half_m5, xvss = xvdd + M5_TRUNK_W + M5_GAP
    alley_xs = [2.0 + half_m5]
    for ci in range(PWR_ALLEY_EVERY, max_cols, PWR_ALLEY_EVERY):
        alley_left = col_x_left(ci) - PWR_ALLEY_W
        alley_xs.append(alley_left + 1.2 + half_m5)

    tcl.append(f"# --- Hardened Global M5 PDN ({len(alley_xs)} trunks, W_trunk={M5_TRUNK_W}um, W_bus={M5_BUS_W}um) ---")
    y_vdd_bus_lo = y_top + 2.0
    y_vdd_bus_hi = y_vdd_bus_lo + M5_BUS_W
    y_vss_bus_hi = -2.0
    y_vss_bus_lo = y_vss_bus_hi - M5_BUS_W

    for ax in alley_xs:
        xvdd = ax
        xvss = ax + M5_TRUNK_W + M5_GAP
        tcl += [
            f"box {xvdd-half_m5:.3f} 1.0 {xvdd+half_m5:.3f} {y_vdd_bus_lo+1.0:.3f}; paint m5",
            f"box {xvss-half_m5:.3f} {y_vss_bus_hi-1.0:.3f} {xvss+half_m5:.3f} {y_top-1.0:.3f}; paint m5",
        ]
        for xlo, xhi, yv in vdd_rails:
            if xlo + half_m5 <= xvdd <= xhi - half_m5:
                tcl.append(f"place_pwr_stack {xvdd:.3f} {yv:.3f}")
        for xlo, xhi, ys in vss_rails:
            if xlo + half_m5 <= xvss <= xhi - half_m5:
                tcl.append(f"place_pwr_stack {xvss:.3f} {ys:.3f}")

    # Wide top VDD & bottom VSS collector buses + center port (plus distributed edge labels along top/bottom!)
    x0_vdd = alley_xs[0] - half_m5
    x1_vdd = alley_xs[-1] + half_m5
    x0_vss = alley_xs[0] + M5_TRUNK_W + M5_GAP - half_m5
    x1_vss = alley_xs[-1] + M5_TRUNK_W + M5_GAP + half_m5
    xc_vdd = 0.5 * (x0_vdd + x1_vdd)
    xc_vss = 0.5 * (x0_vss + x1_vss)
    tcl += [
        f"box {x0_vdd:.3f} {y_vdd_bus_lo:.3f} {x1_vdd:.3f} {y_vdd_bus_hi:.3f}; paint m5",
        f"box {x0_vss:.3f} {y_vss_bus_lo:.3f} {x1_vss:.3f} {y_vss_bus_hi:.3f}; paint m5",
        # Place primary power ports at center of the wide collector buses (minimizes worst-case path by 4x even on 1-pin feed!)
        f"box {xc_vdd-2.0:.3f} {y_vdd_bus_hi-4.0:.3f} {xc_vdd+2.0:.3f} {y_vdd_bus_hi-1.0:.3f}; label vdd c m5; port make",
        f"box {xc_vss-2.0:.3f} {y_vss_bus_lo+1.0:.3f} {xc_vss+2.0:.3f} {y_vss_bus_lo+4.0:.3f}; label vss c m5; port make",
    ]

    tcl += [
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
    ]
    if not skip_rc_pex:
        tcl += [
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
        ]
    tcl.append("quit -noprompt")

    sch = [
        f"* Golden Schematic for {cell_name} ({len(sch_devs)} physical MOSFETs)",
        f".subckt {cell_name} {' '.join(ports)}",
        *sch_devs,
        ".ends",
    ]
    meta = {
        "cell_name": cell_name, "layer1_only": layer1_only,
        "dims": spec["dims"], "vdd": spec["vdd"],
        "n_physical_mosfets": len(sch_devs), "n_unique_pcells": len(pcell_defs),
        "n_ports": len(ports), "blocks": meta_blocks,
        "col_w_um": COL_W, "n_m5_trunks": len(alley_xs),
        "m5_trunk_w_um": M5_TRUNK_W, "m5_bus_w_um": M5_BUS_W,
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
    ap.add_argument("--layer1-only", action="store_true")
    ap.add_argument("--extresist-tol", type=float, default=10.0)
    ap.add_argument("--skip-rc-pex", action="store_true")
    ap.add_argument("--timeout", type=int, default=3600)
    args = ap.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    work_sub = str(out_dir.relative_to(REPO_ROOT))
    spec = extract_mlp_spec(args.ckpt)
    cell_base = args.cell_name or f"sky130_mlp{spec['dims'][1]}_chip"
    tcl_str, sch_str, meta = build_magic_tcl_and_sch(
        spec, cell_base, layer1_only=args.layer1_only,
        extresist_tol=args.extresist_tol, skip_rc_pex=args.skip_rc_pex,
    )
    cname = meta["cell_name"]
    (out_dir / f"build_{cname}.tcl").write_text(tcl_str)
    (out_dir / f"{cname}_sch.spice").write_text(sch_str)
    (out_dir / f"{cname}_meta.json").write_text(json.dumps(meta, indent=2))
    print(
        f"Generated {cname}: {meta['n_physical_mosfets']} FETs ({meta['n_unique_pcells']} PCells), "
        f"COL_W={meta['col_w_um']}um, {meta['n_m5_trunks']} M5 trunks ({meta['m5_trunk_w_um']}um wide, "
        f"{meta['m5_bus_w_um']}um bus)",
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
    r = run_in_eda(cmd, work_sub=work_sub, timeout=args.timeout)
    dt = time.perf_counter() - t0
    print(f"\n=== [{cname}] Magic GDSII + DRC + 3D R+C+Cc PEX + Netgen LVS ({dt:.1f}s, rc={r.returncode}) ===", flush=True)
    bbox_um = None
    drc_total = None
    for line in r.stdout.splitlines():
        if "FINAL_BBOX_UM=" in line:
            bbox_um = line.split("FINAL_BBOX_UM=")[1].strip()
        if "Total DRC errors found:" in line:
            drc_total = int(line.split("Total DRC errors found:")[1].strip())
        if any(k in line for k in ("FINAL_BBOX_UM", "MAGIC_DRC", "DRC_CAT", "Total DRC", "match", "Match", "devices", "nets", "MISMATCH", "Unique", "unique", "Final result", "===", "Error", "error", "Nets extracted", "Nets output")):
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
    if drc_total != 0 or not lvs_ok:
        raise SystemExit(2)
    if not args.skip_rc_pex:
        assert rc_audit.get("n_x") == meta["n_physical_mosfets"], f"FET count mismatch in RC PEX: {rc_audit}"
        assert rc_audit.get("n_r", 0) > 0, f"Zero resistors in RC PEX: {rc_audit}"
        assert rc_audit.get("n_c", 0) > 0, f"Zero capacitors in RC PEX: {rc_audit}"


if __name__ == "__main__":
    main()
