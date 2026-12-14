#!/usr/bin/env python3
"""Full-Chip Physical ASAP7 7 nm FinFET GDSII + KLayout DRC (`asap7.lydrc`)
+ KLayout LVS (`asap7.lvs -rd body=true`) + True OpenRCX R+C PEX (`-rd pex_res=true`)
Generator for ANY 2-Layer Wave-19 Analog CMOS MLP (mlp32, mlp64, mlp128, mlp256, mlp512).

Architecture (100% Unidirectional EUV-Compliant Manhattan M1-M9):
  - Native `asap7_layout.draw_mos` 20 nm FinFETs (`nmos_rvt`/`pmos_rvt`) with exact integer fin counts
    (zero quantization error; primes >12 split cleanly into 2 abutted parallel FinFETs).
  - Distributed substrate & N-well taps (`tap=True`) every column.
  - M1/M2/M3: Local FinFET S/D/G/Tap hookups.
  - M4 (H, 24 nm grid): Neuron VSS, VOUT, VDD rails + gate jumpers.
  - M5 (V, 24 nm grid): Crossbar vertical input tracks (`x_f`, `xb_f`) + inverter risers.
  - M6 (H, 32 nm grid): Zero-crossing horizontal channel & L0->L1 bridge.
  - M7 (V, 32 nm grid): Inter-layer risers + power-alley vertical vias.
  - M8 (H, 400 nm) + M9 (V, 960 nm): Low-IR-drop 2-layer top-metal 7 nm power mesh!
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parent.parent


def run_self_in_docker(argv: list[str]) -> None:
    cmd_args = " ".join(f'"{a}"' for a in argv)
    cmd = (
        f"PYTHONPATH=/work:/foss/pdks/asap7/libs.tech/klayout/python:$PYTHONPATH "
        f"python3 /work/spice_verify/build_asap7_mlp_fullchip.py {cmd_args}"
    )
    r = subprocess.run(
        [
            "docker", "run", "--rm", "--user", f"{os.getuid()}:{os.getgid()}",
            "-v", f"{REPO_ROOT}:/work",
            "-w", "/work",
            "hpretl/iic-osic-tools:latest", "--skip", "bash", "-lc",
            f"HOME=/tmp {cmd}",
        ]
    )
    raise SystemExit(r.returncode)


# Layer numbers in ASAP7 PDK
L_NWELL = 1
L_M1, L_M2, L_M3, L_M4, L_M5, L_M6, L_M7, L_M8, L_M9 = 19, 20, 30, 40, 50, 60, 70, 80, 90
L_V1, L_V2, L_V3, L_V4, L_V5, L_V6, L_V7, L_V8 = 21, 25, 35, 45, 55, 65, 75, 85


def floor_grid(v: int, g: int) -> int:
    return (v // g) * g


def ceil_grid(v: int, g: int) -> int:
    return ((v + g - 1) // g) * g


def decompose_fins(total_fins: int) -> list[tuple[int, int]]:
    """Decompose exact total fin count into 1 or 2 FinFETs (nfin, nf) with nfin <= 11, nf <= 6."""
    t = max(1, int(total_fins))
    if t <= 8 or t == 11:
        return [(t, 1)]
    # Try single multi-finger device with nfin <= 8
    best = None
    for nfin in range(8, 1, -1):
        if t % nfin == 0:
            nf = t // nfin
            if nf <= 6:
                best = (nfin, nf)
                break
    if best is not None:
        return [best]
    # Prime > 12 (e.g., 13, 17, 19, 23): exact 2-device parallel sum
    if t <= 12:
        return [(t, 1)]
    a = t - 1
    parts_a = decompose_fins(a)
    return parts_a + [(1, 1)]


def pack_signals_into_columns(
    rows_by_sig: dict[int, set[int]], max_tracks: int = 4
) -> tuple[list[list[int]], dict[int, tuple[int, int]]]:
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


def pack_horizontal_channel(segments: list[tuple[str, int, int]], margin_nm: int = 128) -> tuple[int, dict[str, int]]:
    tracks: list[list[tuple[int, int]]] = []
    net_track: dict[str, int] = {}
    for name, x1, x2 in sorted(segments, key=lambda s: (min(s[1], s[2]), max(s[1], s[2]))):
        lo, hi = min(x1, x2), max(x1, x2)
        placed = False
        for ti, segs in enumerate(tracks):
            if all(hi + margin_nm <= s_lo or lo >= s_hi + margin_nm for s_lo, s_hi in segs):
                segs.append((lo, hi))
                net_track[name] = ti
                placed = True
                break
        if not placed:
            tracks.append([(lo, hi)])
            net_track[name] = len(tracks) - 1
    return len(tracks), net_track


def extract_asap7_spec(ckpt_path: str) -> dict:
    ck = np.load(ckpt_path, allow_pickle=True)
    vdd = float(ck["vdd_nom"])

    def to_fins_l(w_um: float, l_um: float) -> tuple[int, int]:
        nfin = max(1, int(round(w_um / 0.072)))
        l_nm = int(round(l_um * 1000.0))
        legal = [20, 24, 28, 36, 60, 80]
        l_s = min(legal, key=lambda x: abs(x - l_nm))
        return nfin, l_s

    if "layer_specs_json" in ck:
        # 2-Layer Locally-Connected (`LC -> FC10`) checkpoint!
        from spice_verify.verify_t6_conv_spice import decode_t6_npz
        dec = decode_t6_npz(Path(ckpt_path))
        if len(dec["layers"]) != 2:
            raise ValueError(f"Expected 2-layer LC checkpoint, got {len(dec['layers'])} layers")
        L0_raw, L1_raw = dec["layers"][0], dec["layers"][1]
        default_vt = str(ck["vt"]) if "vt" in ck else "rvt"

        # Sort alive L0 neurons spatially by (r, c, ch) to minimize vertical wire span!
        h_out, w_out = int(L0_raw["h_out"]), int(L0_raw["w_out"])
        hw = h_out * w_out
        alive_l0 = [
            i for i, n in enumerate(L0_raw["neurons"])
            if n.get("alive", True) and (len(n["pmos"]) + len(n["nmos"]) > 0)
        ]
        alive_l0.sort(key=lambda idx: ((idx % hw) // w_out, idx % w_out, idx // hw))
        old_to_new = {orig: new_i for new_i, orig in enumerate(alive_l0)}
        H = len(alive_l0)

        (wp0, lp0), (wn0, ln0) = L0_raw["inv_per_ch"][0]
        inv_pf0, inv_pl0 = to_fins_l(float(wp0), float(lp0))
        inv_nf0, inv_nl0 = to_fins_l(float(wn0), float(ln0))
        n0_list, up0, un0 = [], set(), set()
        for new_co, orig_co in enumerate(alive_l0):
            nr = L0_raw["neurons"][orig_co]
            pm, nm = [], []
            for f, w_u, l_u in nr["pmos"]:
                nf_t, l_nm = to_fins_l(float(w_u), float(l_u))
                pm.append({"f": int(f), "fins": nf_t, "l_nm": l_nm})
                up0.add(int(f))
            for f, w_u, l_u in nr["nmos"]:
                nf_t, l_nm = to_fins_l(float(w_u), float(l_u))
                nm.append({"f": int(f), "fins": nf_t, "l_nm": l_nm})
                un0.add(int(f))
            bp_fl = to_fins_l(float(nr["bp"][0]), float(nr["bp"][1])) if nr.get("bp") is not None else None
            bn_fl = to_fins_l(float(nr["bn"][0]), float(nr["bn"][1])) if nr.get("bn") is not None else None
            n0_list.append({
                "co": new_co, "vt_n": default_vt, "vt_p": default_vt,
                "pmos": pm, "nmos": nm, "bp": bp_fl, "bn": bn_fl,
            })

        (wp1, lp1), (wn1, ln1) = L1_raw["inv_per_ch"][0]
        inv_pf1, inv_pl1 = to_fins_l(float(wp1), float(lp1))
        inv_nf1, inv_nl1 = to_fins_l(float(wn1), float(ln1))
        n1_list, up1, un1 = [], set(), set()
        for co, nr in enumerate(L1_raw["neurons"]):
            pm, nm = [], []
            for f, w_u, l_u in nr["pmos"]:
                if int(f) not in old_to_new:
                    continue
                nf = old_to_new[int(f)]
                nf_t, l_nm = to_fins_l(float(w_u), float(l_u))
                pm.append({"f": nf, "fins": nf_t, "l_nm": l_nm})
                up1.add(nf)
            for f, w_u, l_u in nr["nmos"]:
                if int(f) not in old_to_new:
                    continue
                nf = old_to_new[int(f)]
                nf_t, l_nm = to_fins_l(float(w_u), float(l_u))
                nm.append({"f": nf, "fins": nf_t, "l_nm": l_nm})
                un1.add(nf)
            bp_fl = to_fins_l(float(nr["bp"][0]), float(nr["bp"][1])) if nr.get("bp") is not None else None
            bn_fl = to_fins_l(float(nr["bn"][0]), float(nr["bn"][1])) if nr.get("bn") is not None else None
            n1_list.append({
                "co": co, "vt_n": default_vt, "vt_p": default_vt,
                "pmos": pm, "nmos": nm, "bp": bp_fl, "bn": bn_fl,
            })

        dims = [int(L0_raw["n_in"]), H, int(L1_raw["n_out"])]
        layers = [
            {
                "li": 0, "din": dims[0], "cout": H,
                "inv_vt_n": default_vt, "inv_vt_p": default_vt,
                "inv_pf": inv_pf0, "inv_pl": inv_pl0, "inv_nf": inv_nf0, "inv_nl": inv_nl0,
                "used_p_in": sorted(up0), "used_n_in": sorted(un0),
                "neurons": n0_list,
            },
            {
                "li": 1, "din": H, "cout": dims[2],
                "inv_vt_n": default_vt, "inv_vt_p": default_vt,
                "inv_pf": inv_pf1, "inv_pl": inv_pl1, "inv_nf": inv_nf1, "inv_nl": inv_nl1,
                "used_p_in": sorted(up1), "used_n_in": sorted(un1),
                "neurons": n1_list,
            },
        ]
        return {"vdd": vdd, "dims": dims, "layers": layers}

    dims = [int(x) for x in ck["dims"]]
    if len(dims) != 3:
        raise ValueError(f"Expected 2-layer MLP dims [784, H, 10], got {dims}")
    act = ck["active"].astype(bool)
    w_all = np.exp(ck["log_w"].astype(np.float64))
    l_all = np.exp(ck["log_l"].astype(np.float64))

    inv_vt_n = [str(x) for x in ck["inv_vt_n"].tolist()] if "inv_vt_n" in ck else ["rvt", "rvt"]
    inv_vt_p = [str(x) for x in ck["inv_vt_p"].tolist()] if "inv_vt_p" in ck else ["rvt", "rvt"]
    layers = []
    off = 0
    for li in range(2):
        din, cout = dims[li], dims[li + 1]
        inv_off = off
        # Layer 0 has 1 shared inverter pair (2 FETs); Layer 1 has H per-neuron inverter pairs (2*din FETs)!
        xbar_off = off + (2 if li == 0 else 2 * din)
        sp = 2 * din + 2
        off = xbar_off + cout * sp

        inv_pf, inv_pl = to_fins_l(float(w_all[inv_off]), float(l_all[inv_off]))
        inv_nf, inv_nl = to_fins_l(float(w_all[inv_off + 1]), float(l_all[inv_off + 1]))
        nr_vt_n = [str(x) for x in ck[f"neuron_vt_n_l{li}"].tolist()] if f"neuron_vt_n_l{li}" in ck else ["rvt"] * cout
        nr_vt_p = [str(x) for x in ck[f"neuron_vt_p_l{li}"].tolist()] if f"neuron_vt_p_l{li}" in ck else ["rvt"] * cout
        neurons = []
        used_p_in: set[int] = set()
        used_n_in: set[int] = set()
        for co in range(cout):
            base = xbar_off + co * sp
            pmos, nmos = [], []
            for f in range(din):
                mp = base + 2 * f
                if act[mp]:
                    nf_t, l_nm = to_fins_l(float(w_all[mp]), float(l_all[mp]))
                    pmos.append({"f": f, "fins": nf_t, "l_nm": l_nm})
                    used_p_in.add(f)
                mn = base + 2 * f + 1
                if act[mn]:
                    nf_t, l_nm = to_fins_l(float(w_all[mn]), float(l_all[mn]))
                    nmos.append({"f": f, "fins": nf_t, "l_nm": l_nm})
                    used_n_in.add(f)
            bp = base + 2 * din
            bn = base + 2 * din + 1
            bp_fl = to_fins_l(float(w_all[bp]), float(l_all[bp])) if act[bp] else None
            bn_fl = to_fins_l(float(w_all[bn]), float(l_all[bn])) if act[bn] else None
            neurons.append({"co": co, "vt_n": nr_vt_n[co], "vt_p": nr_vt_p[co], "pmos": pmos, "nmos": nmos, "bp": bp_fl, "bn": bn_fl})
        layers.append({
            "li": li, "din": din, "cout": cout,
            "inv_vt_n": inv_vt_n[li], "inv_vt_p": inv_vt_p[li],
            "inv_pf": inv_pf, "inv_pl": inv_pl, "inv_nf": inv_nf, "inv_nl": inv_nl,
            "used_p_in": sorted(used_p_in), "used_n_in": sorted(used_n_in),
            "neurons": neurons,
        })
    return {"vdd": vdd, "dims": dims, "layers": layers}


class ASAP7Builder:
    """Clean integer-nm wrapper around asap7_layout.Cell enforcing every M1-M9/V1-V8 DRC rule."""

    def __init__(self, cell_name: str):
        import asap7_layout as gen
        self.gen = gen
        self.par = gen.load_parameters()
        self.c = gen.Cell(cell_name)

    def box_nm(self, layer: int, x1: int, y1: int, x2: int, y2: int) -> None:
        if x1 > x2:
            x1, x2 = x2, x1
        if y1 > y2:
            y1, y2 = y2, y1
        self.c.box(layer, x1 / 1000.0, y1 / 1000.0, x2 / 1000.0, y2 / 1000.0)

    def label_nm(self, layer: int, text: str, x: int, y: int) -> None:
        self.c.label(layer, text, x / 1000.0, y / 1000.0)

    def draw_mos_nm(self, x: int, y: int, kind: str, nfin: int, nf: int, l_nm: int = 20, strap: bool = True, tap: bool = False, vt: str = "rvt") -> None:
        self.gen.draw_mos(self.par, self.c.at(x / 1000.0, y / 1000.0), kind, vt, nfin, nf, strap=strap, tap=tap, l=l_nm)

    # Strict unidirectional metal & via helpers (all coords in integer nm!)
    def m1_v(self, x: int, y1: int, y2: int) -> None:
        self.box_nm(L_M1, x, min(y1, y2), x + 18, max(y1, y2))

    def m2_h(self, x1: int, x2: int, y: int) -> None:
        self.box_nm(L_M2, min(x1, x2), y, max(x1, x2), y + 18)

    def m3_v(self, x: int, y1: int, y2: int) -> None:
        self.box_nm(L_M3, x, min(y1, y2), x + 18, max(y1, y2))

    def m4_h(self, x1: int, x2: int, y: int) -> None:
        assert y % 24 == 0, f"M4 y={y} not on 24nm grid"
        lo = floor_grid(min(x1, x2), 24)
        hi = ceil_grid(max(x1, x2), 24)
        if hi - lo < 48:
            hi = lo + 48
        self.box_nm(L_M4, lo, y, hi, y + 24)

    def m5_v(self, x: int, y1: int, y2: int) -> None:
        assert x % 24 == 0, f"M5 x={x} not on 24nm grid"
        lo = floor_grid(min(y1, y2), 24)
        hi = ceil_grid(max(y1, y2), 24)
        if hi - lo < 48:
            hi = lo + 48
        self.box_nm(L_M5, x, lo, x + 24, hi)

    def m6_h(self, x1: int, x2: int, y: int) -> None:
        assert y % 32 == 0, f"M6 y={y} not on 32nm grid"
        lo = floor_grid(min(x1, x2), 32)
        hi = ceil_grid(max(x1, x2), 32)
        if hi - lo < 64:
            hi = lo + 64
        self.box_nm(L_M6, lo, y, hi, y + 32)

    def m7_v(self, x: int, y1: int, y2: int) -> None:
        assert x % 32 == 0, f"M7 x={x} not on 32nm grid"
        lo = floor_grid(min(y1, y2), 32)
        hi = ceil_grid(max(y1, y2), 32)
        if hi - lo < 64:
            hi = lo + 64
        self.box_nm(L_M7, x, lo, x + 32, hi)

    def via1(self, x: int, y: int) -> None:
        self.box_nm(L_V1, x, y, x + 18, y + 18)
        self.m1_v(x, y - 6, y + 24)
        self.m2_h(x - 6, x + 24, y)

    def via2(self, x: int, y: int) -> None:
        self.box_nm(L_V2, x, y, x + 18, y + 18)
        self.m2_h(x - 6, x + 24, y)
        self.m3_v(x, y - 6, y + 24)

    def via3(self, x: int, y: int) -> None:
        assert y % 24 == 0
        self.box_nm(L_V3, x, y, x + 18, y + 24)
        self.m3_v(x, y - 6, y + 30)
        self.m4_h(x - 12, x + 30, y)

    def via4(self, x: int, y: int) -> None:
        assert x % 24 == 0 and y % 24 == 0
        self.box_nm(L_V4, x, y, x + 24, y + 24)
        self.m4_h(x - 24, x + 48, y)
        self.m5_v(x, y - 24, y + 48)

    def via5(self, x: int, y: int) -> None:
        assert x % 24 == 0 and y % 32 == 0
        self.box_nm(L_V5, x, y, x + 24, y + 32)
        self.m5_v(x, floor_grid(y - 12, 24), ceil_grid(y + 44, 24))
        self.m6_h(floor_grid(x - 12, 32), ceil_grid(x + 36, 32), y)

    def via5_wide_m6(self, x_m5: int, y_m6: int, w_m6: int) -> None:
        # V5 flush with wide horizontal M6 (height == w_m6, satisfies V5.M6.AUX.2!) and 24nm M5!
        assert x_m5 % 24 == 0 and y_m6 % 32 == 0 and w_m6 % 32 == 0
        self.box_nm(L_V5, x_m5, y_m6, x_m5 + 24, y_m6 + w_m6)
        self.m5_v(x_m5, floor_grid(y_m6 - 16, 24), ceil_grid(y_m6 + w_m6 + 16, 24))

    def strap_m4_to_wide_m6(self, x_m5: int, y_m4: int, y_m6: int, w_m6: int) -> None:
        # Drop from wide horizontal M6 bar down to M4 rail via V5_wide + M5 + V4
        self.via4(x_m5, y_m4)
        self.via5_wide_m6(x_m5, y_m6, w_m6)
        y_lo = min(y_m4 - 24, floor_grid(y_m6 - 16, 24))
        y_hi = max(y_m4 + 48, ceil_grid(y_m6 + w_m6 + 16, 24))
        self.m5_v(x_m5, y_lo, y_hi)

    def via6_wide_bar(self, x_m7: int, w_m7: int, y_m6: int, w_m6: int) -> None:
        # Dual 608x32 nm V6 bars connecting wide horizontal M6 directly to wide vertical M7!
        assert x_m7 % 32 == 0 and y_m6 % 32 == 0 and w_m7 % 32 == 0 and w_m6 >= 160
        for vy in (y_m6 + 32, y_m6 + w_m6 - 64):
            self.box_nm(L_V6, x_m7, vy, x_m7 + w_m7, vy + 32)
        self.box_nm(L_M7, x_m7, y_m6 - 32, x_m7 + w_m7, y_m6 + w_m6 + 32)

    def via6(self, x: int, y: int) -> None:
        assert x % 32 == 0 and y % 32 == 0
        self.box_nm(L_V6, x, y, x + 32, y + 32)
        self.m6_h(x - 32, x + 64, y)
        self.m7_v(x, y - 32, y + 64)

    def via1_on_gate_m1(self, x: int, y: int) -> None:
        # Gate M1 in draw_mos is a horizontal 18nm strip enclosing V0/V1 on left/right by >=9nm.
        # Do NOT paint vertical M1 here (preserves V0.M1.AUX.3 = 0 errors!).
        self.box_nm(L_V1, x, y, x + 18, y + 18)
        self.m2_h(x - 6, x + 24, y)

    def via6_wide(self, x_m7: int, w_m7: int, y_m6: int) -> None:
        assert x_m7 % 32 == 0 and y_m6 % 32 == 0 and w_m7 % 32 == 0
        self.box_nm(L_V6, x_m7, y_m6, x_m7 + w_m7, y_m6 + 32)
        self.m6_h(x_m7 - 32, x_m7 + w_m7 + 32, y_m6)
        self.box_nm(L_M7, x_m7, y_m6 - 32, x_m7 + w_m7, y_m6 + 64)

    def via7_vert_m8(self, x_m7: int, w_m7: int, y_v7: int) -> None:
        # V7 flush with vertical M7 and vertical M8 of exact same width w_m7 (satisfies V7.M8.AUX.2!)
        assert x_m7 % 32 == 0 and w_m7 % 32 == 0
        self.box_nm(L_V7, x_m7, y_v7, x_m7 + w_m7, y_v7 + 64)
        self.box_nm(L_M7, x_m7, y_v7 - 32, x_m7 + w_m7, y_v7 + 96)

    def via8_grid(self, x_m8: int, w_m8: int, y_m9: int, h_m9: int) -> None:
        # Legal 120x40 nm V8 bar vias (V8.W.1 allows 40x120 / 120x40 nm): 3x area per cut -> 4x fewer OpenRCX nodes!
        # Enclosures >= 48nm > 20nm, spacings >= 272nm > 57nm (V8.S.1-2, V8.M8/M9.EN clean!)
        if w_m8 >= 560 and h_m9 >= 1600:
            xs = [x_m8 + 48, x_m8 + w_m8 - 168]
            ys = [y_m9 + 120, y_m9 + 600, y_m9 + 1080, y_m9 + h_m9 - 160]
            for vx in xs:
                for vy in ys:
                    self.box_nm(L_V8, vx, vy, vx + 120, vy + 40)
        else:
            xs = list(range(x_m8 + 24, x_m8 + w_m8 - 64 + 1, 160))
            ys = list(range(y_m9 + 24, y_m9 + h_m9 - 64 + 1, 240))
            for vx in xs:
                for vy in ys:
                    self.box_nm(L_V8, vx, vy, vx + 40, vy + 40)


def build_asap7_chip(
    spec: dict,
    cell_name: str,
    out_dir: Path,
    layer1_only: bool = False,
) -> dict:
    H = spec["dims"][1]
    max_xbar_tracks = 2 if H >= 512 else 4
    target_layers = [spec["layers"][1]] if layer1_only else spec["layers"]

    packed_layers = []
    max_inv_rows = 1
    for L in target_layers:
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

    # Column pitch must be multiple of 54 nm (gate pitch) AND 24 nm -> LCM(54, 24) = 216 nm!
    # Also must fit: tap (108nm) + 108nm gap + FET (up to 432nm) + 108nm gap = 756nm,
    # AND n_tracks M5 wires at 72nm pitch (24nm wire + 48nm space -> safe V4/V5 spacing!).
    TRACK_PITCH_NM = 72  # multiple of 24nm!
    n_tracks_per_col = 2 * max_xbar_tracks + 2 * max_inv_rows
    min_col_for_tracks = n_tracks_per_col * TRACK_PITCH_NM + 144
    COL_W = ceil_grid(max(864, min_col_for_tracks), 216)  # exact multiple of 216 nm!

    # Dedicated high-current power alleys every 6 columns (2592 nm = 12*216 nm -> fits 608nm VDD & VSS M7/M8 trunks 1120nm > 1000nm apart!)
    PWR_ALLEY_EVERY = 6
    PWR_ALLEY_W = 2592
    LEFT_MARGIN = 2592  # 12 * 216 nm!

    def col_x_left(ci: int) -> int:
        n_alleys = ci // PWR_ALLEY_EVERY
        return LEFT_MARGIN + ci * COL_W + n_alleys * PWR_ALLEY_W

    def track_x(ci: int, ti: int) -> int:
        # M5 vertical tracks on 24nm grid inside column
        return col_x_left(ci) + 72 + ti * TRACK_PITCH_NM

    B = ASAP7Builder(cell_name)
    sch_devs: list[str] = []
    dev_idx = 0
    W_M6_PWR = 224  # 7 * 32nm (odd mult <= 640nm M6.W.2/W.3!) -> 7x lower row PDN resistance!
    W_M6_SIG = 480  # 15 * 32nm (odd mult <= 640nm!) -> 23x lower analog summing-rail resistance (4873 -> ~210 Ohm)!
    vdd_rails: list[tuple[int, int, int, int]] = []  # (x_lo, x_hi, y_m4, y_m6)
    vss_rails: list[tuple[int, int, int, int]] = []
    meta_blocks: dict[str, dict] = {}

    def place_fet_unit(
        x_fet: int,
        y_mos: int,
        kind: str,
        fins: int,
        l_nm: int,
        y_src_m4: int,
        y_drn_m4: int,
        y_gate_m4: int | None,
        x_m5_trk: int | None,
        y_bias_m4: int | None = None,
        vt: str = "rvt",
    ) -> None:
        """Place 1 (or 2 abutted for prime>12) FinFET(s) and wire S->y_src_m4, D->y_drn_m4, G->M5/bias."""
        parts = decompose_fins(fins)
        cur_x = x_fet
        m3_s_x = cur_x + 42
        m3_d_x = cur_x + 96
        m3_g_x = cur_x + 150
        prev_bar_right = cur_x + 72
        for pi, (nfin, nf) in enumerate(parts):
            B.draw_mos_nm(cur_x, y_mos, kind, nfin, nf, l_nm=l_nm, strap=True, vt=vt)
            top = 27 * (nfin + 1)
            bar_right = cur_x + 42 + 54 * nf + 30
            if pi == 0:
                B.via2(m3_s_x, y_mos - 36)
                B.m3_v(m3_s_x, min(y_mos - 36, y_src_m4) - 6, max(y_mos - 18, y_src_m4 + 24) + 6)
                B.via3(m3_s_x, y_src_m4)
                B.via2(m3_d_x, y_mos)
                B.m3_v(m3_d_x, min(y_mos, y_drn_m4) - 6, max(y_mos + 18, y_drn_m4 + 24) + 6)
                B.via3(m3_d_x, y_drn_m4)
                gx = cur_x + 55
                gy = y_mos + top + 18
                B.via1_on_gate_m1(gx, gy)
                B.m2_h(gx - 6, m3_g_x + 24, gy)
                B.via2(m3_g_x, gy)
                if y_bias_m4 is not None:
                    B.m3_v(m3_g_x, min(gy, y_bias_m4) - 6, max(gy + 18, y_bias_m4 + 24) + 6)
                    B.via3(m3_g_x, y_bias_m4)
                else:
                    assert y_gate_m4 is not None and x_m5_trk is not None
                    B.m3_v(m3_g_x, min(gy, y_gate_m4) - 6, max(gy + 18, y_gate_m4 + 24) + 6)
                    B.via3(m3_g_x, y_gate_m4)
                    B.m4_h(min(m3_g_x - 12, x_m5_trk - 24), max(m3_g_x + 30, x_m5_trk + 48), y_gate_m4)
                    B.via4(x_m5_trk, y_gate_m4)
            else:
                # Bridge part 1's S & D M2 bars cleanly to part 0's M2 bars!
                B.m2_h(prev_bar_right - 24, cur_x + 54, y_mos - 36)
                B.m2_h(prev_bar_right - 24, cur_x + 54, y_mos)
                gx1 = cur_x + 55
                gy1 = y_mos + top + 18
                B.via1_on_gate_m1(gx1, gy1)
                m3_g1 = cur_x + 150
                B.m2_h(gx1 - 6, m3_g1 + 24, gy1)
                B.via2(m3_g1, gy1)
                target_y = y_bias_m4 if y_bias_m4 is not None else y_gate_m4
                assert target_y is not None
                B.m3_v(m3_g1, min(gy1, target_y) - 6, max(gy1 + 18, target_y + 24) + 6)
                B.via3(m3_g1, target_y)
                if y_bias_m4 is None:
                    B.m4_h(min(m3_g_x - 12, m3_g1 + 30), max(m3_g_x + 30, m3_g1 + 30), target_y)
            prev_bar_right = bar_right
            cur_x += 54 * (nf + 2) + 108  # >= 142nm > 100nm gate spacing (GATE.S.1 = 0 errors!)

    def place_tap(x_col: int, y_mos: int, kind: str, nfin_tap: int, y_rail_m4: int) -> None:
        # ASAP7 ACTIVE.A.1A requires active area > 864 nm2 -> tap needs >= 3 fins (16*81 = 1296 nm2)!
        nt = max(3, int(nfin_tap))
        B.draw_mos_nm(x_col, y_mos, kind, nt, 1, l_nm=20, strap=False, tap=True)
        tx = x_col + 45
        ty = y_mos + 6
        B.m1_v(tx, y_mos, y_mos + max(30, 27 * (nt + 1) - 9))
        B.via1(tx, ty)
        B.via2(tx, ty)
        B.m3_v(tx, min(ty, y_rail_m4) - 6, max(ty + 18, y_rail_m4 + 24) + 6)
        B.via3(tx, y_rail_m4)

    def emit_layer(
        L: dict,
        pack_info: tuple,
        y_start: int,
        in_pfx: str,
        inb_pfx: str,
        out_pfx: str,
        add_in_ports: bool,
        add_out_ports: bool,
    ):
        nonlocal dev_idx
        n_cols, n_map, p_cols, p_map, n_sig_cols, inv_cols_per_row, n_inv_rows = pack_info
        bias_col_n = n_sig_cols
        bias_col_p = n_sig_cols + 1
        total_cols = n_sig_cols + 2
        x_left = 288  # multiple of 24 & 32? Use 288 (24*12, 32*9 = 288!)
        x_right = ceil_grid(col_x_left(total_cols - 1) + COL_W + 288, 96)

        x_trk_n = {f: track_x(ci, ti) for f, (ci, ti) in n_map.items()}
        x_trk_p = {f: track_x(ci, max_xbar_tracks + ti) for f, (ci, ti) in p_map.items()}

        used_p = L["used_p_in"]
        inv_n_max = max(3, max(n for n, _ in decompose_fins(L["inv_nf"])))
        inv_p_max = max(3, max(n for n, _ in decompose_fins(L["inv_pf"])))

        inv_in_x: dict[int, int] = {}
        inv_out_x: dict[int, int] = {}
        inv_in_y: dict[int, int] = {}
        inv_out_y: dict[int, int] = {}

        y_cur = ceil_grid(y_start, 216)  # LCM(24, 27) = 216 nm!
        for ir in range(n_inv_rows):
            y_vss = ceil_grid(y_cur + 48, 24)
            y_n = ceil_grid(y_vss + 162, 27)
            n_top = 27 * (inv_n_max + 1)
            n_y1 = n_top + 76
            y_gn = ceil_grid(y_n + n_y1 + 48, 24)
            y_out_m4 = y_gn + 96
            y_p = ceil_grid(y_out_m4 + 162, 27)
            p_top = 27 * (inv_p_max + 1)
            p_y1 = p_top + 76
            y_gp = ceil_grid(y_p + p_y1 + 48, 24)
            y_vdd = y_gp + 96

            # Continuous NWELL over PMOS inverter row
            B.box_nm(L_NWELL, x_left, y_p, x_right, y_p + p_y1)
            # Continuous M4 VSS & VDD rails + wide M6 power rails strapped at every column!
            B.m4_h(x_left, x_right, y_vss)
            B.m4_h(x_left, x_right, y_vdd)
            y_vss_m6 = floor_grid(y_vss - (W_M6_PWR // 2) + 12, 32)
            y_vdd_m6 = floor_grid(y_vdd - (W_M6_PWR // 2) + 12, 32)
            vss_rails.append((x_left, x_right, y_vss, y_vss_m6))
            vdd_rails.append((x_left, x_right, y_vdd, y_vdd_m6))

            for ci in range(total_cols):
                place_tap(col_x_left(ci), y_n, "n", inv_n_max, y_vss)
                place_tap(col_x_left(ci), y_p, "p", inv_p_max, y_vdd)
                if ci % 6 == 0 or ci == total_cols - 1:
                    B.strap_m4_to_wide_m6(col_x_left(ci), y_vss, y_vss_m6, W_M6_PWR)
                    B.strap_m4_to_wide_m6(col_x_left(ci), y_vdd, y_vdd_m6, W_M6_PWR)

            chunk = used_p[ir * inv_cols_per_row : (ir + 1) * inv_cols_per_row]
            for idx_in_row, f in enumerate(chunk):
                ci = idx_in_row
                x_fet = col_x_left(ci) + 216
                t_in = 2 * max_xbar_tracks + 2 * ir
                t_out = t_in + 1
                xi_m5 = track_x(ci, t_in)
                xo_m5 = track_x(ci, t_out)

                # Local M4 drain jumper at y_out_m4 connecting NMOS drain & PMOS drain -> V4 -> xo_m5
                # Place NMOS & PMOS with drain to y_out_m4, gate to xi_m5 (via y_gn and y_gp!)
                place_fet_unit(x_fet, y_n, "n", L["inv_nf"], L["inv_nl"], y_vss, y_out_m4, y_gn, xi_m5, vt=L["inv_vt_n"])
                place_fet_unit(x_fet, y_p, "p", L["inv_pf"], L["inv_pl"], y_vdd, y_out_m4, y_gp, xi_m5, vt=L["inv_vt_p"])
                # Join NMOS & PMOS gate M4 jumpers onto xi_m5!
                B.m5_v(xi_m5, y_gn - 24, y_gp + 48)
                # Join drain M4 bar to xo_m5!
                m3_d_x = x_fet + 96
                B.m4_h(min(m3_d_x - 12, xo_m5 - 24), max(m3_d_x + 30, xo_m5 + 48), y_out_m4)
                B.via4(xo_m5, y_out_m4)

                inv_in_x[f] = xi_m5
                inv_out_x[f] = xo_m5
                inv_in_y[f] = y_gp
                inv_out_y[f] = y_out_m4

                for nfin, nf in decompose_fins(L["inv_pf"]):
                    dev_idx += 1
                    sch_devs.append(f"X{dev_idx} {inb_pfx}{f} {in_pfx}{f} vdd vdd pmos_{L['inv_vt_p']} l={L['inv_pl']}n nfin={nfin*nf}")
                for nfin, nf in decompose_fins(L["inv_nf"]):
                    dev_idx += 1
                    sch_devs.append(f"X{dev_idx} {inb_pfx}{f} {in_pfx}{f} vss vss nmos_{L['inv_vt_n']} l={L['inv_nl']}n nfin={nfin*nf}")

            y_cur = ceil_grid(y_vdd + 360, 216)

        # --- Zero-Crossing Horizontal M6 Channel (32 nm grid!) ---
        chan_segs: list[tuple[str, int, int]] = []
        for f in used_p:
            chan_segs.append((f"xb_{f}", inv_out_x[f], x_trk_p[f]))
        both_in = sorted(set(used_p) & set(L["used_n_in"]))
        for f in both_in:
            chan_segs.append((f"x_{f}", inv_in_x[f], x_trk_n[f]))
        n_chan_trks, chan_trk_map = pack_horizontal_channel(chan_segs, margin_nm=256)
        y_chan_bot = ceil_grid(y_cur + 128, 32)
        CHAN_PITCH = 96  # 32nm M6 + 64nm space (multiple of 32nm!)
        y_chan_top = ceil_grid(y_chan_bot + max(1, n_chan_trks) * CHAN_PITCH + 128, 216)

        for f in used_p:
            yt = y_chan_bot + chan_trk_map[f"xb_{f}"] * CHAN_PITCH
            B.m5_v(inv_out_x[f], inv_out_y[f] - 24, ceil_grid(yt + 44, 24))
            B.via5(inv_out_x[f], yt)
            B.m6_h(min(inv_out_x[f], x_trk_p[f]) - 32, max(inv_out_x[f], x_trk_p[f]) + 64, yt)
            B.via5(x_trk_p[f], yt)
        for f in both_in:
            yt = y_chan_bot + chan_trk_map[f"x_{f}"] * CHAN_PITCH
            B.m5_v(inv_in_x[f], inv_in_y[f] - 24, ceil_grid(yt + 44, 24))
            B.via5(inv_in_x[f], yt)
            B.m6_h(min(inv_in_x[f], x_trk_n[f]) - 32, max(inv_in_x[f], x_trk_n[f]) + 64, yt)
            B.via5(x_trk_n[f], yt)

        all_active_in = sorted(set(L["used_p_in"]) | set(L["used_n_in"]))
        in_pin_x = {f: (x_trk_n[f] if f in x_trk_n else inv_in_x[f]) for f in all_active_in}

        # --- Crossbar Neuron Rows ---
        xbar_y_bot = y_chan_top + 216
        y_cur = xbar_y_bot
        n_m5_ymax: dict[int, int] = {}
        p_m5_ymax: dict[int, int] = {}
        out_rail_map: dict[int, tuple[int, int]] = {}

        for nr in L["neurons"]:
            co = nr["co"]
            n_nfins = [n for d in nr["nmos"] for n, _ in decompose_fins(d["fins"])]
            if nr["bn"]:
                n_nfins += [n for n, _ in decompose_fins(nr["bn"][0])]
            p_nfins = [n for d in nr["pmos"] for n, _ in decompose_fins(d["fins"])]
            if nr["bp"]:
                p_nfins += [n for n, _ in decompose_fins(nr["bp"][0])]
            max_nn = max(3, max(n_nfins) if n_nfins else 3)
            max_np = max(3, max(p_nfins) if p_nfins else 3)

            y_vss = ceil_grid(y_cur + 48, 24)
            y_n = ceil_grid(y_vss + 162, 27)
            n_y1 = 27 * (max_nn + 1) + 76
            y_gn = ceil_grid(y_n + n_y1 + 48, 24)
            y_vout = y_gn + 96
            y_p = ceil_grid(y_vout + 162, 27)
            p_y1 = 27 * (max_np + 1) + 76
            y_gp = ceil_grid(y_p + p_y1 + 48, 24)
            y_vdd = y_gp + 96

            B.box_nm(L_NWELL, x_left, y_p, x_right, y_p + p_y1)
            B.m4_h(x_left, x_right, y_vss)
            B.m4_h(x_left, x_right, y_vout)
            B.m4_h(x_left, x_right, y_vdd)
            y_vss_m6 = floor_grid(y_vss - (W_M6_PWR // 2) + 12, 32)
            y_vout_m6 = floor_grid(y_vout - (W_M6_SIG // 2) + 12, 32)
            y_vdd_m6 = floor_grid(y_vdd - (W_M6_PWR // 2) + 12, 32)
            # Wide 480nm M6 analog neuron summing bar (23x lower resistance than 24nm M4!)
            B.box_nm(L_M6, floor_grid(x_left, 32), y_vout_m6, ceil_grid(x_right, 32), y_vout_m6 + W_M6_SIG)
            vss_rails.append((x_left, x_right, y_vss, y_vss_m6))
            vdd_rails.append((x_left, x_right, y_vdd, y_vdd_m6))

            for ci in range(total_cols):
                if ci % 4 == 0 or ci == total_cols - 1:
                    place_tap(col_x_left(ci), y_n, "n", max_nn, y_vss)
                    place_tap(col_x_left(ci), y_p, "p", max_np, y_vdd)
                if ci % 6 == 0 or ci == total_cols - 1:
                    B.strap_m4_to_wide_m6(col_x_left(ci), y_vss, y_vss_m6, W_M6_PWR)
                    B.strap_m4_to_wide_m6(col_x_left(ci), y_vout, y_vout_m6, W_M6_SIG)
                    B.strap_m4_to_wide_m6(col_x_left(ci), y_vdd, y_vdd_m6, W_M6_PWR)

            vtn, vtp = nr["vt_n"], nr["vt_p"]
            for d in nr["nmos"]:
                f = d["f"]
                ci, _ = n_map[f]
                x_fet = col_x_left(ci) + 216
                place_fet_unit(x_fet, y_n, "n", d["fins"], d["l_nm"], y_vss, y_vout, y_gn, x_trk_n[f], vt=vtn)
                n_m5_ymax[f] = max(n_m5_ymax.get(f, y_gn), y_gn)
                for nfin, nf in decompose_fins(d["fins"]):
                    dev_idx += 1
                    sch_devs.append(f"X{dev_idx} {out_pfx}{co} {in_pfx}{f} vss vss nmos_{vtn} l={d['l_nm']}n nfin={nfin*nf}")

            for d in nr["pmos"]:
                f = d["f"]
                ci, _ = p_map[f]
                x_fet = col_x_left(ci) + 216
                place_fet_unit(x_fet, y_p, "p", d["fins"], d["l_nm"], y_vdd, y_vout, y_gp, x_trk_p[f], vt=vtp)
                p_m5_ymax[f] = max(p_m5_ymax.get(f, y_gp), y_gp)
                for nfin, nf in decompose_fins(d["fins"]):
                    dev_idx += 1
                    sch_devs.append(f"X{dev_idx} {out_pfx}{co} {inb_pfx}{f} vdd vdd pmos_{vtp} l={d['l_nm']}n nfin={nfin*nf}")

            if nr["bn"]:
                x_bn = col_x_left(bias_col_n) + 216
                place_fet_unit(x_bn, y_n, "n", nr["bn"][0], nr["bn"][1], y_vss, y_vout, None, None, y_bias_m4=y_vdd, vt=vtn)
                for nfin, nf in decompose_fins(nr["bn"][0]):
                    dev_idx += 1
                    sch_devs.append(f"X{dev_idx} {out_pfx}{co} vdd vss vss nmos_{vtn} l={nr['bn'][1]}n nfin={nfin*nf}")

            if nr["bp"]:
                x_bp = col_x_left(bias_col_p) + 216
                place_fet_unit(x_bp, y_p, "p", nr["bp"][0], nr["bp"][1], y_vdd, y_vout, None, None, y_bias_m4=y_vss, vt=vtp)
                for nfin, nf in decompose_fins(nr["bp"][0]):
                    dev_idx += 1
                    sch_devs.append(f"X{dev_idx} {out_pfx}{co} vss vdd vdd pmos_{vtp} l={nr['bp'][1]}n nfin={nfin*nf}")

            if add_out_ports:
                B.label_nm(L_M6, f"{out_pfx}{co}", ceil_grid(x_right, 32) - 64, y_vout_m6 + W_M6_SIG // 2)
            out_rail_map[co] = (x_right, y_vout)
            y_cur = ceil_grid(y_vdd + 360, 216)

        # Draw vertical M5 signal wires for every x_f and xb_f!
        for f, xt in x_trk_n.items():
            y_lo = floor_grid((y_chan_bot + chan_trk_map[f"x_{f}"] * CHAN_PITCH) - 12, 24) if f in both_in else floor_grid(xbar_y_bot, 24)
            y_hi = n_m5_ymax[f] + 48
            B.m5_v(xt, y_lo, y_hi)
            if add_in_ports:
                B.label_nm(L_M5, f"{in_pfx}{f}", xt + 12, y_lo + 24)
        for f, xt in x_trk_p.items():
            y_lo = floor_grid((y_chan_bot + chan_trk_map[f"xb_{f}"] * CHAN_PITCH) - 12, 24)
            y_hi = p_m5_ymax[f] + 48
            B.m5_v(xt, y_lo, y_hi)
        if add_in_ports:
            for f in sorted(set(used_p) - set(L["used_n_in"])):
                B.label_nm(L_M5, f"{in_pfx}{f}", inv_in_x[f] + 12, inv_in_y[f] + 12)

        meta_blocks[f"layer_{L['li']}"] = {
            "n_sig_cols": n_sig_cols, "n_inv_rows": n_inv_rows,
            "n_chan_tracks": n_chan_trks, "x_right_nm": x_right,
            "y_bot_nm": y_start, "y_top_nm": y_cur,
        }
        return y_cur, in_pin_x, out_rail_map, x_right, total_cols, y_chan_bot, chan_trk_map, inv_in_y, xbar_y_bot

    if layer1_only:
        L1 = spec["layers"][1]
        y_top, in_pin_x, out_rails, x_right_max, max_cols, _, _, _, _ = emit_layer(
            L1, packed_layers[0], 0, "h", "hb", "vo", add_in_ports=True, add_out_ports=True
        )
        ports = ["vdd", "vss"] + [f"h{f}" for f in sorted(set(L1["used_p_in"]) | set(L1["used_n_in"]))] + [f"vo{c}" for c in range(10)]
    else:
        L0, L1 = spec["layers"][0], spec["layers"][1]
        y_l0_top, l0_in_x, l0_out_rails, x_r0, c0, _, _, _, _ = emit_layer(
            L0, packed_layers[0], 0, "x", "xb", "h", add_in_ports=True, add_out_ports=False
        )
        active_h = sorted(set(L1["used_p_in"]) | set(L1["used_n_in"]))
        y_bridge_bot = ceil_grid(y_l0_top + 192, 32)
        BRIDGE_PITCH = 96
        y_l1_start = ceil_grid(y_bridge_bot + max(1, len(active_h)) * BRIDGE_PITCH + 256, 216)
        y_top, l1_in_x, l1_out_rails, x_r1, c1, l1_chan_bot, l1_chan_map, l1_inv_in_y, l1_xbar_y_bot = emit_layer(
            L1, packed_layers[1], y_l1_start, "h", "hb", "vo", add_in_ports=False, add_out_ports=True
        )
        x_right_max = max(x_r0, x_r1)
        max_cols = max(c0, c1)

        # Inter-layer L0 -> L1 bus using M4 -> V4 -> M5 -> V5 -> M6 (bridge) -> V5 -> M5 (L1 input)!
        # Put vertical M5 risers strictly right of max(x_r0, x_r1) so L0 risers NEVER collide with L1 M5 drops!
        for idx_h, c in enumerate(active_h):
            xr, yv = l0_out_rails[c]
            xb_m5 = ceil_grid(x_right_max + 96 + idx_h * 72, 24)
            yb_m6 = y_bridge_bot + idx_h * BRIDGE_PITCH
            xl1_m5 = l1_in_x[c]
            if f"x_{c}" in l1_chan_map:
                yl1_dst = floor_grid(l1_chan_bot + l1_chan_map[f"x_{c}"] * 96, 24)
            elif c in l1_inv_in_y:
                yl1_dst = l1_inv_in_y[c]
            else:
                yl1_dst = floor_grid(l1_xbar_y_bot, 24)
            B.m4_h(xr - 24, xb_m5 + 48, yv)
            B.via4(xb_m5, yv)
            B.m5_v(xb_m5, yv - 24, ceil_grid(yb_m6 + 44, 24))
            B.via5(xb_m5, yb_m6)
            B.m6_h(min(xb_m5, xl1_m5) - 32, max(xb_m5, xl1_m5) + 64, yb_m6)
            B.via5(xl1_m5, yb_m6)
            B.m5_v(xl1_m5, floor_grid(yb_m6 - 12, 24), yl1_dst + 48)

        ports = ["vdd", "vss"] + [f"x{f}" for f in sorted(set(L0["used_p_in"]) | set(L0["used_n_in"]))] + [f"vo{c}" for c in range(10)]

    # --- Full Hardened 2D M7/M8 (V, 608nm) + M9 (H, 1920nm) Top-Metal 7 nm Power Mesh! ---
    # Inside each 2592 nm alley (every 6 columns):
    #   VDD vertical trunk (M5 + M7 608nm + M8 608nm) at xvdd (mult of 96; 608nm = 19*32nm odd mult <= 640nm M7.W.2!)
    #   VSS vertical trunk (M5 + M7 608nm + M8 608nm) at xvss = xvdd + 1728 -> gap = 1120 nm > 1000 nm (M8.S.8 clean!)
    # Full-die horizontal M9 power stripes (H_M9 = 1920nm <= 2000nm M9.W.5!) on 6144nm pitch (1152nm gap > 1000nm M9.S.8!)
    # with centered VDD/VSS pins for ~30x lower IR drop (<50 mV at 40 mA)!
    W_M78 = 608   # 19 * 32nm (max legal odd mult of M7 32nm <= 640nm!)
    H_M9 = 1920   # 60 * 32nm (<= 2000nm M9.W.5 max width!)
    alley_bases = [192]  # Left margin [0..2592]: xvdd=[192,800], xvss=[1920,2528] (gap=1120nm > 1000nm!)
    for ci in range(PWR_ALLEY_EVERY, max_cols, PWR_ALLEY_EVERY):
        alley_left = col_x_left(ci) - PWR_ALLEY_W
        alley_bases.append(ceil_grid(alley_left + 32, 96))

    y_m9_vss_bot = floor_grid(-512 - H_M9, 32)
    y_m9_vdd_top = ceil_grid(y_top + 512, 32)
    m9_vdd_ys = [y_m9_vdd_top]
    m9_vss_ys = [y_m9_vss_bot]
    y_s = 1536
    while y_s + 3072 + H_M9 < y_m9_vdd_top - 1280:
        m9_vdd_ys.append(y_s)
        m9_vss_ys.append(y_s + 3072)  # gap = 3072 - 1920 = 1152nm > 1000nm M9.S.8!
        y_s += 6144

    vdd_xs = [ab for ab in alley_bases]
    vss_xs = [ab + 1728 for ab in alley_bases]  # 1728 = 18*96 -> gap = 1728-608 = 1120nm > 1000nm!

    # Horizontal M9 collector buses (covering all M8 vertical trunks with >= 64nm overhang!)
    x_m9_lo = vdd_xs[0] - 64
    x_m9_hi = vss_xs[-1] + W_M78 + 64
    for ym in m9_vdd_ys + m9_vss_ys:
        B.box_nm(L_M9, x_m9_lo, ym, x_m9_hi, ym + H_M9)

    y_m8_vdd_lo = min(0, min(m9_vdd_ys)) - 32
    y_m8_vdd_hi = max(y_top, max(m9_vdd_ys) + H_M9) + 32
    y_m8_vss_lo = min(0, min(m9_vss_ys)) - 32
    y_m8_vss_hi = max(y_top, max(m9_vss_ys) + H_M9) + 32

    # Continuous wide 224nm M6 horizontal power bars over every row (spanning all M7/M8 trunks!)
    x_m6_pwr_lo = floor_grid(min(288, x_m9_lo), 32)
    x_m6_pwr_hi = ceil_grid(max(x_right_max, x_m9_hi), 32)
    for _, _, _, ym6 in vdd_rails:
        B.box_nm(L_M6, x_m6_pwr_lo, ym6, x_m6_pwr_hi, ym6 + W_M6_PWR)
    for _, _, _, ym6 in vss_rails:
        B.box_nm(L_M6, x_m6_pwr_lo, ym6, x_m6_pwr_hi, ym6 + W_M6_PWR)

    for xv in vdd_xs:
        B.box_nm(L_M7, xv, -64, xv + W_M78, ceil_grid(y_top + 192, 32))
        B.box_nm(L_M8, xv, y_m8_vdd_lo, xv + W_M78, y_m8_vdd_hi)
        for _, _, _, ym6 in vdd_rails:
            B.via6_wide_bar(xv, W_M78, ym6, W_M6_PWR)
            B.via7_vert_m8(xv, W_M78, ym6 + 64)
        for ym in m9_vdd_ys:
            B.via8_grid(xv, W_M78, ym, H_M9)

    for xs in vss_xs:
        B.box_nm(L_M7, xs, -192, xs + W_M78, ceil_grid(y_top + 192, 32))
        B.box_nm(L_M8, xs, y_m8_vss_lo, xs + W_M78, y_m8_vss_hi)
        for _, _, _, ym6 in vss_rails:
            B.via6_wide_bar(xs, W_M78, ym6, W_M6_PWR)
            B.via7_vert_m8(xs, W_M78, ym6 + 64)
        for ym in m9_vss_ys:
            B.via8_grid(xs, W_M78, ym, H_M9)

    xc_m9 = (x_m9_lo + x_m9_hi) // 2
    m9_vdd_sorted = sorted(m9_vdd_ys)
    m9_vss_sorted = sorted(m9_vss_ys)
    B.label_nm(L_M9, "vdd", xc_m9, m9_vdd_sorted[len(m9_vdd_sorted) // 2] + H_M9 // 2)
    B.label_nm(L_M9, "vss", xc_m9, m9_vss_sorted[len(m9_vss_sorted) // 2] + H_M9 // 2)

    out_dir.mkdir(parents=True, exist_ok=True)
    gds_path = out_dir / f"{cell_name}.gds"
    cdl_path = out_dir / f"{cell_name}.cdl"
    B.c.write(str(gds_path))

    cdl_lines = [
        f"* Golden Schematic for {cell_name} ({len(sch_devs)} ASAP7 7nm FinFETs)",
        f".subckt {cell_name} {' '.join(ports)}",
        *sch_devs,
        ".ends",
    ]
    cdl_path.write_text("\n".join(cdl_lines) + "\n")

    bb = B.c.cell.bbox()
    w_um = bb.width() * B.c.layout.dbu
    h_um = bb.height() * B.c.layout.dbu
    meta = {
        "cell_name": cell_name, "layer1_only": layer1_only,
        "dims": spec["dims"], "vdd": spec["vdd"],
        "n_physical_finfets": len(sch_devs), "n_ports": len(ports),
        "col_w_nm": COL_W, "n_pwr_alleys": len(alley_bases),
        "width_um": round(w_um, 3), "height_um": round(h_um, 3),
        "area_um2": round(w_um * h_um, 2), "area_mm2": round((w_um * h_um) / 1e6, 6),
        "blocks": meta_blocks,
    }
    (out_dir / f"{cell_name}_meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def audit_spice_counts(p: Path) -> dict:
    if not p.exists():
        return {"exists": False}
    nx = nr = nc = 0
    for ln in p.read_text().splitlines():
        if not ln:
            continue
        c0 = ln[0]
        if c0 in ("X", "x"):
            nx += 1
        elif c0 in ("R", "r"):
            nr += 1
        elif c0 in ("C", "c"):
            nc += 1
    return {"exists": True, "n_x": nx, "n_r": nr, "n_c": nc}


def main() -> None:
    try:
        import asap7_layout  # noqa: F401
    except ImportError:
        run_self_in_docker(sys.argv[1:])
        return

    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--cell-name", type=str, default=None)
    ap.add_argument("--layer1-only", action="store_true")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--skip-drc", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir).resolve()
    spec = extract_asap7_spec(args.ckpt)
    cname = args.cell_name or f"asap7_mlp{spec['dims'][1]}_chip"
    if args.layer1_only and not cname.endswith("_l1"):
        cname += "_l1"

    t0 = time.perf_counter()
    meta = build_asap7_chip(spec, cname, out_dir, layer1_only=args.layer1_only)
    t_gen = time.perf_counter() - t0
    print(
        f"Generated {cname}: {meta['n_physical_finfets']} FinFETs | "
        f"{meta['width_um']:.2f} x {meta['height_um']:.2f} um ({meta['area_mm2']:.5f} mm2) | gen={t_gen:.1f}s",
        flush=True,
    )

    gds = out_dir / f"{cname}.gds"
    cdl = out_dir / f"{cname}.cdl"
    lyrdb = out_dir / f"{cname}.lyrdb"
    lvsdb = out_dir / f"{cname}.lvsdb"
    pex_rc = out_dir / f"{cname}_rc_pex.spice"

    drc_total = None
    drc_cats: dict[str, int] = {}
    if not args.skip_drc:
        t_d0 = time.perf_counter()
        r_drc = subprocess.run(
            [
                "klayout", "-b", "-r", "/foss/pdks/asap7/libs.tech/klayout/drc/asap7.lydrc",
                "-rd", f"input={gds}", "-rd", f"topcell={cname}", "-rd", f"report={lyrdb}",
                "-rd", f"thr={args.threads}",
            ],
            capture_output=True, text=True,
        )
        t_drc = time.perf_counter() - t_d0
        if lyrdb.exists():
            import xml.etree.ElementTree as ET
            tree = ET.parse(lyrdb)
            root = tree.getroot()
            items = root.findall(".//item")
            drc_total = len(items)
            for it in items:
                cat = it.findtext("category", "unknown").strip("'")
                drc_cats[cat] = drc_cats.get(cat, 0) + 1
        print(f"  [DRC {t_drc:.1f}s] total={drc_total} | top_cats={sorted(drc_cats.items(), key=lambda kv: -kv[1])[:10]}", flush=True)

    t_l0 = time.perf_counter()
    r_lvs = subprocess.run(
        [
            "klayout", "-b", "-r", "/foss/pdks/asap7/libs.tech/klayout/lvs/asap7.lvs",
            "-rd", f"input={gds}", "-rd", f"topcell={cname}", "-rd", f"schematic={cdl}",
            "-rd", f"report={lvsdb}", "-rd", f"threads={args.threads}",
            "-rd", "body=true", "-rd", f"pex={pex_rc}", "-rd", "pex_res=true",
        ],
        capture_output=True, text=True,
    )
    t_lvs = time.perf_counter() - t_l0
    lvs_ok = "Congratulations! Netlists match." in r_lvs.stdout
    for ln in r_lvs.stdout.splitlines():
        if any(k in ln for k in ("[INFO]", "INFO :", "ERROR", "Mismatch", "match")):
            print(" ", ln[:240], flush=True)
    if r_lvs.returncode != 0:
        print("LVS STDERR:", r_lvs.stderr[-1200:], flush=True)

    rc_audit = audit_spice_counts(pex_rc)
    summary = {
        **meta,
        "drc_total": drc_total,
        "drc_cats": drc_cats,
        "lvs_match": lvs_ok,
        "rc_pex_audit": rc_audit,
        "lvs_pex_s": round(t_lvs, 1),
    }
    (out_dir / f"{cname}_build_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"AUDIT [{cname}]: DRC={drc_total} | LVS={lvs_ok} | RC_PEX={rc_audit}", flush=True)
    if (drc_total is not None and drc_total != 0) or not lvs_ok:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
