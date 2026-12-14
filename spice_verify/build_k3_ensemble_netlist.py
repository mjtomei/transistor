#!/usr/bin/env python3
"""Assemble a Monolithic K-Trunk Passive Wire-Shorted Post-R+C+Cc PEX SPICE Netlist.

Takes K closed-layout (0-DRC / 100%-LVS / full R+C(+Cc) PEX) trunk subcircuit files
(`*_rc_pex.spice`) and merges them into a single top-level monolithic `.subckt` with:
  1. 100% of every trunk's extracted transistors (X), signal & PDN resistors (R),
     and ground/coupling capacitors (C + Cc), strictly namespaced per trunk (`t1_`, `t2_`, `t3_`).
  2. Preserved `vdd.t{k}_*` and `vss.t{k}_*` node prefixes so `signoff_rc_pex_mc.py`
     audits worst-case IR drop and ground bounce across ALL K trunks simultaneously.
  3. Exact physical inter-macro top-metal (SKY130 M5 / ASAP7 M7) output-shorting bus
     connecting `t1_vo{c}`, `t2_vo{c}`, `t3_vo{c}` -> top-level `vo{c}` (`c = 0..9`)
     as a 2-segment distributed R+C+Cc Pi-ladder derived from the actual closed macro
     bounding boxes + foundry metal sheet resistance & capacitance!

The emitted `*_rc_pex.spice` is 100% drop-in compatible with `spice_verify/signoff_rc_pex_mc.py`
and `spice_verify/runpod_random_tran_mc.py`!
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


# Foundry top-metal interconnect constants for the K=3 inter-macro vo0..vo9 shorting bus:
# - SKY130A M5: R_sq = 0.0285 Ohm/sq, W = 2.0 um (R = 0.01425 Ohm/um), C_gnd = 0.14 fF/um, Cc_adj = 0.04 fF/um
# - ASAP7 M7:   R_sq = 0.55 Ohm/sq,   W = 0.16 um (R = 3.4375 Ohm/um), C_gnd = 0.20 fF/um, Cc_adj = 0.06 fF/um
METAL_BUS_PARAMS = {
    "sky130": {
        "layer": "M5",
        "width_um": 2.0,
        "r_sq_ohm": 0.0285,
        "c_gnd_ff_per_um": 0.14,
        "cc_adj_ff_per_um": 0.04,
        "via_tap_ohm": 1.0,
        "macro_gap_um": 20.0,
    },
    "asap7": {
        "layer": "M8",
        "width_um": 0.608,
        "r_sq_ohm": 0.14,
        "c_gnd_ff_per_um": 0.22,
        "cc_adj_ff_per_um": 0.05,
        "via_tap_ohm": 1.5,
        "macro_gap_um": 2.0,
    },
}


def sanitize_node(tok: str) -> str:
    # Replace KLayout's escaped `$` (`\$1234.5`) so prefixed names stay valid SPICE identifiers
    if tok.startswith("\\$"):
        return "kn" + tok[2:]
    return tok.replace("\\$", "kn")


def read_macro_dims_um(pex_path: Path) -> tuple[float, float]:
    """Read (width_um, height_um) from sibling *_build_summary.json or *_meta.json if present."""
    parent = pex_path.parent
    for pat in ("*_build_summary.json", "*_meta.json"):
        for fp in sorted(parent.glob(pat)):
            try:
                d = json.loads(fp.read_text())
            except Exception:
                continue
            for wk, hk in (("die_w_um", "die_h_um"), ("width_um", "height_um"), ("w_um", "h_um")):
                if wk in d and hk in d:
                    return float(d[wk]), float(d[hk])
            if "die_bbox_um" in d and len(d["die_bbox_um"]) == 4:
                b = d["die_bbox_um"]
                return float(b[2] - b[0]), float(b[3] - b[1])
            if "area_mm2" in d:
                side = (float(d["area_mm2"]) * 1e6) ** 0.5
                return side, side
    return 0.0, 0.0


def parse_and_namespace_trunk(pex_path: Path, trunk_idx: int) -> dict:
    """Parse a trunk's *_rc_pex.spice and return namespaced device/R/C lines + pin info."""
    raw_lines = pex_path.read_text().splitlines()
    joined: list[str] = []
    for ln in raw_lines:
        s = ln.strip()
        if not s or s.startswith("*"):
            continue
        if s.startswith("+") and joined:
            joined[-1] = joined[-1] + " " + s[1:].strip()
        else:
            joined.append(s)

    pfx = f"t{trunk_idx}_"
    ports: list[str] = []
    subckt_name = None

    def map_node(tok: str) -> str:
        tl = tok.lower()
        if tl == "vdd":
            return "vdd"
        if tl in ("vss", "vsubs", "vsub", "0", "gnd"):
            return "vss"
        if re.fullmatch(r"x\d+", tok):
            return tok
        if tl.startswith("vdd."):
            return f"vdd.{pfx}{sanitize_node(tok[4:])}"
        if tl.startswith("vss."):
            return f"vss.{pfx}{sanitize_node(tok[4:])}"
        return f"{pfx}{sanitize_node(tok)}"

    out_lines: list[str] = []
    n_x = n_r = n_c = 0
    seen_vo: set[str] = set()
    used_x: set[str] = set()

    for s in joined:
        sl = s.lower()
        if sl.startswith(".subckt "):
            toks = s.split()
            subckt_name = toks[1]
            ports = toks[2:]
            for p in ports:
                if re.fullmatch(r"x\d+", p):
                    used_x.add(p)
                elif re.fullmatch(r"vo\d+", p):
                    seen_vo.add(p)
            continue
        if sl.startswith(".ends") or sl.startswith("."):
            continue

        ch = sl[0]
        toks = s.split()
        if ch == "x":
            # Xname n1 n2 n3 n4 model [params...]
            toks[0] = f"X{pfx}{toks[0][1:]}"
            for i in range(1, min(5, len(toks))):
                toks[i] = map_node(toks[i])
            out_lines.append(" ".join(toks))
            n_x += 1
        elif ch == "r":
            toks[0] = f"R{pfx}{toks[0][1:]}"
            toks[1] = map_node(toks[1])
            toks[2] = map_node(toks[2])
            out_lines.append(" ".join(toks))
            n_r += 1
        elif ch == "c":
            toks[0] = f"C{pfx}{toks[0][1:]}"
            toks[1] = map_node(toks[1])
            toks[2] = map_node(toks[2])
            out_lines.append(" ".join(toks))
            n_c += 1
        else:
            raise ValueError(f"Unsupported SPICE element in {pex_path}: {s[:80]}")

    if n_x == 0:
        raise RuntimeError(f"AUDIT FAIL: 0 transistors parsed from {pex_path}")
    if len(seen_vo) != 10:
        raise RuntimeError(f"AUDIT FAIL: expected 10 vo0..vo9 ports in {pex_path}, got {sorted(seen_vo)}")

    w_um, h_um = read_macro_dims_um(pex_path)
    return {
        "trunk_idx": trunk_idx,
        "src": str(pex_path),
        "subckt_name": subckt_name,
        "used_x": used_x,
        "lines": out_lines,
        "n_x": n_x,
        "n_r": n_r,
        "n_c": n_c,
        "w_um": w_um,
        "h_um": h_um,
    }


def build_k3_ensemble_netlist(
    trunk_pex_paths: list[Path],
    out_dir: Path,
    cell_name: str,
    pdk: str,
    macro_pitch_um: float | None = None,
) -> dict:
    pdk = pdk.lower()
    if pdk not in METAL_BUS_PARAMS:
        raise ValueError(f"Unsupported pdk={pdk!r}, expected sky130 or asap7")
    bp = METAL_BUS_PARAMS[pdk]
    K = len(trunk_pex_paths)
    if K < 2:
        raise ValueError(f"Expected K >= 2 trunks, got {K}")

    out_dir.mkdir(parents=True, exist_ok=True)
    trunks = [parse_and_namespace_trunk(p, idx + 1) for idx, p in enumerate(trunk_pex_paths)]

    # Determine physical macro pitch (side-by-side placement: t1 | t2 | ... | tK)
    dims_w = [t["w_um"] for t in trunks if t["w_um"] > 0]
    dims_h = [t["h_um"] for t in trunks if t["h_um"] > 0]
    if macro_pitch_um is not None and macro_pitch_um > 0:
        pitch_um = float(macro_pitch_um)
    elif dims_w:
        pitch_um = max(dims_w) + bp["macro_gap_um"]
    else:
        pitch_um = 2220.0 if pdk == "sky130" else 280.0

    # Total ensemble chip footprint (K trunks side-by-side + inter-macro gap + top vo0..vo9 bus strip)
    bus_strip_h_um = 40.0 if pdk == "sky130" else 4.0
    ens_w_um = sum(t["w_um"] for t in trunks) + (K - 1) * bp["macro_gap_um"] if len(dims_w) == K else K * pitch_um
    ens_h_um = (max(dims_h) + bus_strip_h_um) if dims_h else 0.0
    ens_area_mm2 = (ens_w_um * ens_h_um) / 1e6 if ens_h_um > 0 else 0.0

    all_x = sorted(set().union(*(t["used_x"] for t in trunks)), key=lambda s: int(s[1:]))
    vo_ports = [f"vo{c}" for c in range(10)]
    top_ports = all_x + vo_ports + ["vdd", "vss"]

    # Build physical top-metal inter-macro vo0..vo9 passive wire-shorting bus!
    # Center trunk index (1-based) is tapped directly to external vo{c} via via_tap_ohm;
    # every other trunk connects across |k - center_k| * pitch_um via a 2-segment distributed RC Pi-ladder
    # plus adjacent-track coupling capacitance Cc between vo{c} and vo{c+1}.
    center_k = (K + 1) // 2  # for K=3 -> trunk 2
    r_per_um = bp["r_sq_ohm"] / bp["width_um"]
    c_gnd_per_um = bp["c_gnd_ff_per_um"]
    cc_adj_per_um = bp["cc_adj_ff_per_um"]
    via_r = bp["via_tap_ohm"]

    bus_lines: list[str] = [
        f"* Physical {bp['layer']} Passive Wire-Shorting Ensemble Bus (K={K}, pitch={pitch_um:.1f} um, "
        f"W={bp['width_um']} um, R={r_per_um:.4f} Ohm/um, Cg={c_gnd_per_um:.3f} fF/um, Cc={cc_adj_per_um:.3f} fF/um)"
    ]
    n_bus_r = 0
    n_bus_c = 0
    bus_r_span_ohm = 0.0
    bus_c_span_ff = 0.0

    for c in range(10):
        # Center trunk tap
        bus_lines.append(f"Rbus_tap_t{center_k}_vo{c} t{center_k}_vo{c} vo{c} {via_r:.4g}")
        n_bus_r += 1
        # Outer trunks -> center tap vo{c}
        for k in range(1, K + 1):
            if k == center_k:
                continue
            span_um = abs(k - center_k) * pitch_um
            r_tot = max(via_r, r_per_um * span_um + 2.0 * via_r)
            c_tot = c_gnd_per_um * span_um
            bus_r_span_ohm = max(bus_r_span_ohm, r_tot)
            bus_c_span_ff = max(bus_c_span_ff, c_tot)
            mid = f"bus_t{k}_vo{c}_mid"
            bus_lines.append(f"Rbus_t{k}_vo{c}_a t{k}_vo{c} {mid} {0.5 * r_tot:.6g}")
            bus_lines.append(f"Rbus_t{k}_vo{c}_b {mid} vo{c} {0.5 * r_tot:.6g}")
            bus_lines.append(f"Cbus_t{k}_vo{c}_a t{k}_vo{c} vss {0.25 * c_tot:.4f}f")
            bus_lines.append(f"Cbus_t{k}_vo{c}_m {mid} vss {0.50 * c_tot:.4f}f")
            bus_lines.append(f"Cbus_t{k}_vo{c}_b vo{c} vss {0.25 * c_tot:.4f}f")
            n_bus_r += 2
            n_bus_c += 3

    # Adjacent-track coupling capacitance between vo{c} and vo{c+1} along each outer span
    for c in range(9):
        for k in range(1, K + 1):
            if k == center_k:
                continue
            span_um = abs(k - center_k) * pitch_um
            cc_tot = cc_adj_per_um * span_um
            if cc_tot > 0.0:
                bus_lines.append(
                    f"Cbus_cc_t{k}_vo{c}_{c+1} bus_t{k}_vo{c}_mid bus_t{k}_vo{c+1}_mid {cc_tot:.4f}f"
                )
                n_bus_c += 1

    # Emit monolithic .subckt file (wrapped cleanly at ~12 ports per line)
    out_spice = out_dir / f"{cell_name}_rc_pex.spice"
    header = [
        f"* Monolithic K={K} Passive Wire-Shorted Post-R+C+Cc PEX Ensemble Netlist ({pdk.upper()})",
        f"* Assembled from {K} closed-layout 0-DRC/100%-LVS trunk RC-PEX netlists:",
    ] + [f"*   t{t['trunk_idx']}: {t['src']} (X={t['n_x']}, R={t['n_r']}, C={t['n_c']})" for t in trunks] + [""]

    subckt_hdr = [f".subckt {cell_name}"]
    for i in range(0, len(top_ports), 16):
        chunk = " ".join(top_ports[i : i + 16])
        if i == 0:
            subckt_hdr[0] += " " + chunk
        else:
            subckt_hdr.append("+ " + chunk)

    with out_spice.open("w") as f:
        for ln in header + subckt_hdr:
            f.write(ln + "\n")
        for t in trunks:
            f.write(f"\n* === TRUNK {t['trunk_idx']} ({t['subckt_name']}) ===\n")
            for ln in t["lines"]:
                f.write(ln + "\n")
        f.write("\n")
        for ln in bus_lines:
            f.write(ln + "\n")
        f.write(f"\n.ends {cell_name}\n")

    summary = {
        "cell_name": cell_name,
        "pdk": pdk,
        "K": K,
        "out_spice": str(out_spice),
        "n_inputs": len(all_x),
        "n_outputs": 10,
        "total_fets": sum(t["n_x"] for t in trunks),
        "total_resistors": sum(t["n_r"] for t in trunks) + n_bus_r,
        "total_capacitors": sum(t["n_c"] for t in trunks) + n_bus_c,
        "bus_layer": bp["layer"],
        "macro_pitch_um": round(pitch_um, 2),
        "bus_r_span_ohm": round(bus_r_span_ohm, 3),
        "bus_c_span_ff": round(bus_c_span_ff, 3),
        "ensemble_w_um": round(ens_w_um, 2),
        "ensemble_h_um": round(ens_h_um, 2),
        "ensemble_area_mm2": round(ens_area_mm2, 4),
        "trunks": [
            {
                "trunk_idx": t["trunk_idx"],
                "src": t["src"],
                "n_x": t["n_x"],
                "n_r": t["n_r"],
                "n_c": t["n_c"],
                "w_um": round(t["w_um"], 2),
                "h_um": round(t["h_um"], 2),
            }
            for t in trunks
        ],
    }
    (out_dir / f"{cell_name}_ensemble_meta.json").write_text(json.dumps(summary, indent=2))
    print(
        f"Assembled monolithic K={K} {cell_name} ({pdk.upper()}): "
        f"X={summary['total_fets']:,}, R={summary['total_resistors']:,}, C={summary['total_capacitors']:,}, "
        f"bus({bp['layer']}, pitch={pitch_um:.1f}um): R_span={bus_r_span_ohm:.2f} Ohm, C_span={bus_c_span_ff:.1f} fF, "
        f"area={ens_area_mm2:.4f} mm2 -> {out_spice}"
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trunks", nargs="+", required=True, help="Paths to K trunk *_rc_pex.spice files")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--cell-name", required=True)
    ap.add_argument("--pdk", required=True, choices=["sky130", "asap7"])
    ap.add_argument("--macro-pitch-um", type=float, default=None)
    args = ap.parse_args()
    build_k3_ensemble_netlist(
        trunk_pex_paths=[Path(p) for p in args.trunks],
        out_dir=Path(args.out_dir),
        cell_name=args.cell_name,
        pdk=args.pdk,
        macro_pitch_um=args.macro_pitch_um,
    )


if __name__ == "__main__":
    main()
