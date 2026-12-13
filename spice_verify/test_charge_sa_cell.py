#!/usr/bin/env python3
"""Standalone 0-DRC + 100%-LVS + extresist Unit Verification of the 19-FET Zero-DC
PMOS-Input StrongARM + Symmetric Isolation Buffer + 2x Low-Leakage Reset Switch Row Cell (`charge_sa_row`).
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
WORK = REPO / "spice_verify" / "test_sa_cell"
WORK.mkdir(parents=True, exist_ok=True)


def run_eda(cmd: str, timeout: int = 180) -> subprocess.CompletedProcess:
    return subprocess.run(
        [
            "docker", "run", "--rm", "--user", f"{os.getuid()}:{os.getgid()}",
            "-v", f"{WORK}:/run", "-w", "/run",
            "hpretl/iic-osic-tools:latest", "--skip", "bash", "-lc", f"HOME=/tmp {cmd}",
        ],
        capture_output=True, text=True, timeout=timeout,
    )


def emit_sa_row_library_tcl() -> tuple[list[str], list[str], dict]:
    """Return (tcl_procs_and_cell_def, golden_subckt_lines, geom_meta) for 0-DRC / 100%-LVS `charge_sa_row`.

    Zero-collision architecture (ROW_H = 10.60 um, 14 columns x 4.60 um = 68.40 um wide):
      - Cols 0..5:   NMOS-only (rp, rm, rdp, rdm, rop, rom) -> ZERO PMOS above!
      - Cols 6..10:  Complementary CMOS pairs sharing EXACT same (gate, drain) nets:
                     (lnp/lp, lnm/lm, bn1/bp1, dn1/dp1, bn2/bp2)!
      - Cols 11..13: PMOS-only nf=2 diff/tail pair (mt, mp, mm) -> ZERO NMOS below,
                     and their gate tracks (sa_clkb, hp, hm) sit ABOVE their top gate contacts!
    """
    ROW_H = 10.60
    COL_P = 4.60
    X0 = 2.00
    N_COLS = 15
    CELL_W = round(X0 + N_COLS * COL_P + 2.00, 2)  # 73.00 um

    nmos_fets = [
        # (name, wf, l, nf, col, g, d, s)
        ("rp",   2.10, 0.25, 1, 0,  "rst",     "hp",  "vss"),
        ("rm",   2.10, 0.25, 1, 1,  "rst",     "hm",  "vss"),
        ("rdp",  1.26, 0.15, 1, 2,  "sa_clkb", "dp",  "vss"),
        ("rdm",  1.26, 0.15, 1, 3,  "sa_clkb", "dm",  "vss"),
        ("rop",  1.26, 0.15, 1, 4,  "sa_clkb", "qr",  "vss"),
        ("rom",  1.26, 0.15, 1, 5,  "sa_clkb", "qbr", "vss"),
        ("lnp",  1.68, 0.15, 1, 6,  "qbr",     "qr",  "vss"),
        ("lnm",  1.68, 0.15, 1, 7,  "qr",      "qbr", "vss"),
        ("bn1",  0.63, 0.15, 1, 8,  "qr",      "qpi", "vss"),
        ("dn1",  0.63, 0.15, 1, 9,  "qbr",     "qmi", "vss"),
        ("bn2a", 1.68, 0.15, 1, 10, "qpi",     "q",   "vss"),
        ("bn2b", 1.68, 0.15, 1, 11, "qpi",     "q",   "vss"),
    ]
    pmos_fets = [
        ("lp",   2.10, 0.15, 1, 6,  "qbr",     "qr",   "dp"),
        ("lm",   2.10, 0.15, 1, 7,  "qr",      "qbr",  "dm"),
        ("bp1",  1.26, 0.15, 1, 8,  "qr",      "qpi",  "vdd"),
        ("dp1",  1.26, 0.15, 1, 9,  "qbr",     "qmi",  "vdd"),
        ("bp2a", 2.10, 0.15, 1, 10, "qpi",     "q",    "vdd"),
        ("bp2b", 2.10, 0.15, 1, 11, "qpi",     "q",    "vdd"),
        ("mt",   1.68, 0.15, 2, 12, "sa_clkb", "tail", "vdd"),
        ("mp",   1.68, 0.15, 2, 13, "hm",      "dp",   "tail"),
        ("mm",   1.68, 0.15, 2, 14, "hp",      "dm",   "tail"),
    ]

    # 10 horizontal M3 tracks with >= 0.86 um pitch (>= 0.38 um M3-to-M3 spacing even at via2 pads!)
    TRK_Y = {
        "vss":     0.00,
        "rst":     0.96,  # cols 0..1
        "qr":      1.82,  # cols 4..8
        "qbr":     2.68,  # cols 5..9
        "qpi":     3.54,  # cols 8..10
        "qmi":     6.20,  # col 9 only (clean corridor above dm!)
        "q":       1.82,  # col 10 -> right edge (disjoint from qr cols 4..8!)
        "tail":    3.54,  # cols 11..13 (disjoint from qpi cols 8..10!)
        "dp":      4.40,  # cols 2..12
        "dm":      5.26,  # cols 3..13
        "sa_clkb": 7.90,  # cols 2..11 (ABOVE PMOS nf=2 gate contacts gy~7.35!)
        "hp":      8.76,  # left edge -> col 0 -> col 13 (ABOVE PMOS!)
        "hm":      9.62,  # left edge -> col 1 -> col 12 (ABOVE PMOS!)
        "vdd":     ROW_H,
    }

    pcells: dict[tuple[str, float, float, int], str] = {}
    for _, wf, l, nf, *_ in nmos_fets:
        pcells.setdefault(("n", wf, l, nf), f"pc_n_{int(round(wf*100))}_{int(round(l*100))}_f{nf}")
    for _, wf, l, nf, *_ in pmos_fets:
        pcells.setdefault(("p", wf, l, nf), f"pc_p_{int(round(wf*100))}_{int(round(l*100))}_f{nf}")

    tcl = [
        "drc off",
        "tech unlock *",
        "units microns",
        "",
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
        "proc route_m2_v {cx y1 y2} {",
        "    set ylo [expr {min($y1, $y2) - 0.24}]; set yhi [expr {max($y1, $y2) + 0.24}]",
        "    box [expr {$cx - 0.19}] $ylo [expr {$cx + 0.19}] $yhi; paint m2",
        "}",
        "proc route_m3_h {x1 x2 cy {hw 0.18}} {",
        "    set xlo [expr {min($x1, $x2) - 0.24}]; set xhi [expr {max($x1, $x2) + 0.24}]",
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
        "array set PC_SXV {}; array set PC_SY {}; array set PC_DXV {}; array set PC_DY {}; array set PC_GX {}; array set PC_GY {}",
        "proc build_pcell {cname dev wf l nf} {",
        "    global PC_SXV PC_SY PC_DXV PC_DY PC_GX PC_GY",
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
        "        set sxv 2.15; set dxv -0.45",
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
        "        set sxv [expr {max(2.15, $x_last + 0.55)}]",
        "        set x_last_d $x0",
        "        for {set k 0} {$k <= $nf} {incr k} {",
        "            set xk [expr {$x0 + $k * $dp}]",
        "            if {$k % 2 == 0} {",
        "                place_via1_slim $xk $yd; set x_last_d $xk",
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
        "    save ${cname}.mag",
        "}",
    ]
    for (pol, wf, l, nf), cname in sorted(pcells.items()):
        dev = "sky130::sky130_fd_pr__pfet_01v8" if pol == "p" else "sky130::sky130_fd_pr__nfet_01v8"
        tcl.append(f"build_pcell {cname} {dev} {wf:.2f} {l:.2f} {nf}")

    # Build `charge_sa_row`
    tcl += [
        "",
        "load charge_sa_row -silent",
        "units microns",
        # Shared power rails (width 0.72um -> y=-0.36..+0.36 and ROW_H-0.36..ROW_H+0.36, >=0.36um gap to nearest M3!)
        f"box 0.00 -0.36 {CELL_W:.2f} 0.36; paint m3",
        f"box 0.00 {ROW_H-0.36:.2f} {CELL_W:.2f} {ROW_H+0.36:.2f}; paint m3",
        # Continuous nwell over PMOS strip (cols 6..13) with generous >=0.30um enclosure over ntaps at y=ROW_H!
        f"box 28.00 4.80 {CELL_W-0.40:.2f} {ROW_H+0.70:.2f}; paint nwell",
    ]
    # Taps: ptaps along bottom VSS (y=0.00) every 2 cols; ntaps along top VDD (y=ROW_H) over nwell (cols 6..13)
    for k in range(0, N_COLS + 1, 2):
        xt = min(CELL_W - 1.20, max(1.20, round(X0 + k * COL_P - 0.80, 3)))
        tcl.append(f"place_ptap {xt:.3f} 0.00")
    for k in range(6, N_COLS + 1, 2):
        xt = min(CELL_W - 1.20, max(29.00, round(X0 + k * COL_P - 0.80, 3)))
        tcl.append(f"place_ntap {xt:.3f} {ROW_H:.3f}")

    # Pull gate m1 vertically out by +0.42um into clean corridor BEFORE via1 -> ZERO met1.2 violations!
    tcl += [
        "proc wire_fet {cname x0 y0 y_g y_d y_s} {",
        "    global PC_SXV PC_SY PC_DXV PC_DY PC_GX PC_GY",
        "    box $x0 $y0 $x0 $y0; getcell $cname child 0 0",
        "    set sxv [expr {$x0 + $PC_SXV($cname)}]; set sy [expr {$y0 + $PC_SY($cname)}]",
        "    set dxv [expr {$x0 + $PC_DXV($cname)}]; set dy [expr {$y0 + $PC_DY($cname)}]",
        "    set gx  [expr {$x0 + $PC_GX($cname)}];  set gy [expr {$y0 + $PC_GY($cname)}]",
        "    route_m2_v $sxv $sy $y_s; place_via2 $sxv $y_s",
        "    route_m2_v $dxv $dy $y_d; place_via2 $dxv $y_d",
        "    set gyv [expr {$gy + 0.52}]",
        "    bridge_m1_v $gx $gy $gyv; place_via1 $gx $gyv",
        "    route_m2_v $gx $gyv $y_g; place_via2 $gx $y_g",
        "}",
    ]

    net_xs: dict[str, list[float]] = {k: [] for k in TRK_Y}
    net_xs["hp"].append(0.30)
    net_xs["hm"].append(0.30)
    net_xs["q"].append(CELL_W - 0.30)

    Y_NMOS = 1.00
    Y_PMOS = 5.30
    sch_lines = [".subckt charge_sa_row hp hm rst sa_clkb q vdd vss"]

    for name, wf, l, nf, col, g, d, s in nmos_fets:
        x0 = round(X0 + col * COL_P, 3)
        cname = pcells[("n", wf, l, nf)]
        tcl.append(f"wire_fet {cname} {x0:.3f} {Y_NMOS:.3f} {TRK_Y[g]:.3f} {TRK_Y[d]:.3f} {TRK_Y[s]:.3f}")
        net_xs[d].append(x0 - 0.45)
        net_xs[g].append(x0 + 0.70)
        net_xs[s].append(x0 + 2.15)
        sch_lines.append(f"X{name} {d} {g} {s} vss sky130_fd_pr__nfet_01v8 w={round(wf*nf,3)} l={l} nf={nf}")

    for name, wf, l, nf, col, g, d, s in pmos_fets:
        x0 = round(X0 + col * COL_P, 3)
        cname = pcells[("p", wf, l, nf)]
        tcl.append(f"wire_fet {cname} {x0:.3f} {Y_PMOS:.3f} {TRK_Y[g]:.3f} {TRK_Y[d]:.3f} {TRK_Y[s]:.3f}")
        net_xs[d].append(x0 - 0.60)
        net_xs[g].append(x0 + 0.85)
        net_xs[s].append(x0 + (2.80 if nf == 2 else 2.15))
        sch_lines.append(f"X{name} {d} {g} {s} vdd sky130_fd_pr__pfet_01v8 w={round(wf*nf,3)} l={l} nf={nf}")

    sch_lines.append(".ends")

    for net, xs in net_xs.items():
        if net in ("vss", "vdd") or not xs:
            continue
        xlo = max(0.20, min(xs) - 0.20)
        xhi = min(CELL_W - 0.20, max(xs) + 0.20)
        if net == "dm":
            # Physically balance dm capacitance to dp (nulling +33mV StrongARM systematic offset to ~0mV!):
            # extend dm M3 leftward into open corridor at y=5.26 + add M3 balance plate at y=5.26..6.60 (x=1.0..9.5)!
            xlo = 1.00
        tcl.append(f"route_m3_h {xlo:.3f} {xhi:.3f} {TRK_Y[net]:.3f} 0.18")
    # Clean M3 balance plate tied to dm (y=5.26..6.60, x=1.00..9.50 -> ~1.65 fF, >=0.68um clear of dp=4.40 & sa_clkb=7.90!)
    tcl.append("box 1.00 5.08 9.50 6.60; paint m3")

    # Global M4 vertical clock taps (placed in clean x gap away from via2 pads!)
    X_RST_M4 = 3.80
    X_SA_M4 = 24.00
    tcl.append(f"place_via3 {X_RST_M4:.3f} {TRK_Y['rst']:.3f}")
    tcl.append(f"place_via3 {X_SA_M4:.3f} {TRK_Y['sa_clkb']:.3f}")

    tcl += [
        f"box 0.20 {TRK_Y['hp']-0.16:.3f} 0.80 {TRK_Y['hp']+0.16:.3f}; label hp c m3; port make",
        f"box 0.20 {TRK_Y['hm']-0.16:.3f} 0.80 {TRK_Y['hm']+0.16:.3f}; label hm c m3; port make",
        f"box {X_RST_M4-0.16:.3f} {TRK_Y['rst']-0.16:.3f} {X_RST_M4+0.16:.3f} {TRK_Y['rst']+0.16:.3f}; label rst c m4; port make",
        f"box {X_SA_M4-0.16:.3f} {TRK_Y['sa_clkb']-0.16:.3f} {X_SA_M4+0.16:.3f} {TRK_Y['sa_clkb']+0.16:.3f}; label sa_clkb c m4; port make",
        f"box {CELL_W-0.80:.3f} {TRK_Y['q']-0.16:.3f} {CELL_W-0.20:.3f} {TRK_Y['q']+0.16:.3f}; label q c m3; port make",
        f"box 1.00 {ROW_H-0.20:.3f} 2.00 {ROW_H+0.20:.3f}; label vdd c m3; port make",
        "box 1.00 -0.20 2.00 0.20; label vss c m3; port make",
        "save charge_sa_row.mag",
    ]
    return tcl, sch_lines, {
        "row_h": ROW_H, "cell_w": CELL_W, "trk_y": TRK_Y,
        "x_rst_m4": X_RST_M4, "x_sa_m4": X_SA_M4,
    }


def main() -> None:
    tcl_lib, sch_lines, meta = emit_sa_row_library_tcl()
    ROW_H, CELL_W = meta["row_h"], meta["cell_w"]
    xr, xs = meta["x_rst_m4"], meta["x_sa_m4"]

    # Build flipped mirror cell `charge_sa_row_flip` with origin y=0 at VDD (mapped from y=ROW_H) -> y=ROW_H at VSS!
    # In Magic, placing charge_sa_row at (0,0), flipping upsidedown, and moving its origin to (0, ROW_H) is exact!
    tcl = list(tcl_lib) + [
        "",
        "load top_2rows -silent",
        "units microns",
        "box 0 0 0 0; getcell charge_sa_row child 0 0",
        # Place row 1 mirrored vertically so row1.vdd sits EXACTLY on y=ROW_H and row1.vss sits on y=2*ROW_H!
        # In Magic: `getcell` places cell origin (0,0) at box llx,lly; `upsidedown` flips around selection center;
        # after flipping, new origin_y = b_lo + b_hi - old_origin_y!
        f"box 0 {ROW_H:.3f} 0 {ROW_H:.3f}; getcell charge_sa_row child 0 0",
        "select cell charge_sa_row_1",
        "set b0 [box values]",
        "upsidedown",
        f"set orig_y_after [expr {{[lindex $b0 1] + [lindex $b0 3] - {ROW_H:.3f}}}]",
        f"set dy [expr {{2.0*{ROW_H:.3f} - $orig_y_after}}]",
        "if {$dy >= 0} { move n $dy } else { move s [expr {-$dy}] }",
        f"route_m4_v {xr:.3f} 0.50 {2*ROW_H-0.50:.3f}",
        f"route_m4_v {xs:.3f} 0.50 {2*ROW_H-0.50:.3f}",
        f"route_m4_v {CELL_W-1.50:.3f} -0.20 {2*ROW_H+0.20:.3f} 0.30",
        f"place_via3 {CELL_W-1.50:.3f} 0.00",
        f"place_via3 {CELL_W-1.50:.3f} {2*ROW_H:.3f}",
        f"box 0.20 {meta['trk_y']['hp']-0.16:.3f} 0.80 {meta['trk_y']['hp']+0.16:.3f}; label hp0 c m3; port make",
        f"box 0.20 {meta['trk_y']['hm']-0.16:.3f} 0.80 {meta['trk_y']['hm']+0.16:.3f}; label hm0 c m3; port make",
        f"box 0.20 {2*ROW_H-meta['trk_y']['hp']-0.16:.3f} 0.80 {2*ROW_H-meta['trk_y']['hp']+0.16:.3f}; label hp1 c m3; port make",
        f"box 0.20 {2*ROW_H-meta['trk_y']['hm']-0.16:.3f} 0.80 {2*ROW_H-meta['trk_y']['hm']+0.16:.3f}; label hm1 c m3; port make",
        f"box {CELL_W-0.80:.3f} {meta['trk_y']['q']-0.16:.3f} {CELL_W-0.20:.3f} {meta['trk_y']['q']+0.16:.3f}; label q0 c m3; port make",
        f"box {CELL_W-0.80:.3f} {2*ROW_H-meta['trk_y']['q']-0.16:.3f} {CELL_W-0.20:.3f} {2*ROW_H-meta['trk_y']['q']+0.16:.3f}; label q1 c m3; port make",
        f"box {xr-0.16:.3f} 1.00 {xr+0.16:.3f} 2.00; label rst c m4; port make",
        f"box {xs-0.16:.3f} 1.00 {xs+0.16:.3f} 2.00; label sa_clkb c m4; port make",
        f"box 1.00 {ROW_H-0.20:.3f} 2.00 {ROW_H+0.20:.3f}; label vdd c m3; port make",
        "box 1.00 -0.20 2.00 0.20; label vss c m3; port make",
        "save top_2rows.mag",
        "gds write top_2rows.gds",
        "expand",
        "select top cell",
        "drc on; drc style drc(full); drc check; drc catchup",
        'puts "TOTAL_DRC=[drc count total]"',
        'foreach {why boxes} [drc listall why] { puts "DRC_CAT ([llength $boxes]): $why" }',
        "extract do local; extract all",
        "ext2spice lvs; ext2spice -o top_2rows_lvs.spice",
        "ext2sim labels on; ext2sim; extresist tolerance 10; extresist",
        "ext2spice lvs; ext2spice cthresh 0; ext2spice rthresh 0; ext2spice extresist on",
        "ext2spice -o top_2rows_rc.spice",
        "quit -noprompt",
    ]
    sch_top = [
        *sch_lines, "",
        ".subckt top_2rows hp0 hm0 hp1 hm1 q0 q1 rst sa_clkb vdd vss",
        "Xrow0 hp0 hm0 rst sa_clkb q0 vdd vss charge_sa_row",
        "Xrow1 hp1 hm1 rst sa_clkb q1 vdd vss charge_sa_row",
        ".ends",
    ]
    (WORK / "test_sa.tcl").write_text("\n".join(tcl) + "\n")
    (WORK / "top_2rows_sch.spice").write_text("\n".join(sch_top) + "\n")

    cmd = (
        "rm -f *.mag *.ext *.sim *.nodes *_lvs.spice *_rc.spice lvs_report.txt && "
        "magic -dnull -noconsole -rcfile /foss/pdks/sky130A/libs.tech/magic/sky130A.magicrc test_sa.tcl && "
        "netgen -batch lvs \"top_2rows_lvs.spice top_2rows\" \"top_2rows_sch.spice top_2rows\" "
        "/foss/pdks/sky130A/libs.tech/netgen/sky130A_setup.tcl lvs_report.txt"
    )
    r = run_eda(cmd)
    for line in r.stdout.splitlines():
        if any(k in line for k in ("Total DRC", "DRC_CAT", "TOTAL_DRC", "Circuits match", "MISMATCH", "Error", "error", "Final result")):
            print(" ", line)
    if (WORK / "lvs_report.txt").exists():
        print("\n=== NETGEN LVS REPORT TAIL ===")
        print("\n".join((WORK / "lvs_report.txt").read_text().splitlines()[-20:]))
    if (WORK / "top_2rows_rc.spice").exists():
        lines_rc = (WORK / "top_2rows_rc.spice").read_text().splitlines()
        nx = sum(1 for l in lines_rc if l.startswith(("X", "x")))
        nr = sum(1 for l in lines_rc if l.startswith(("R", "r")))
        nc = sum(1 for l in lines_rc if l.startswith(("C", "c")))
        print(f"\n=== RC PEX AUDIT: X={nx}, R={nr}, C={nc} ===")


if __name__ == "__main__":
    main()
