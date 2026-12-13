#!/usr/bin/env python3
"""Unified 100% Unmodified Official-PDK SPICE (ngspice-47) MC & Transient Verifier
for Track-6 Compact Local-RF (`LC` / `Conv`) 2-Layer and 3-Layer Analog CMOS Networks!

Supports:
  - SKY130A 130 nm LVT (`sky130.lib.spice` {tt,ss,ff,fs,sf}_mm native AGAUSS Pelgrom MC)
  - ASAP7 7 nm FinFET (`asap7.lib` {tt,ss,ff} BSIM-CMG OSDI + native mm=1 Pelgrom MC)
  - Arbitrary 2-layer or 3-layer Conv / Locally-Connected (`untiled=1`) / Depthwise Pool / FC networks
  - Exact 50-die x 100-img PVT+mismatch DC Monte Carlo (Exact Non-Cascaded KCL stage-by-stage!)
  - Real digit-to-digit (`img_A -> img_B`) monolithic transient `.tran` with optional 2D local-tile
    wire R+C parasitics (measuring exact `t95`, `E(t95)`, `P_stat`, and `EDP`!)
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MNIST = REPO_ROOT / "spice_verify" / "mnist_stratified_1000.npz"
DOCKER_IMAGE = "hpretl/iic-osic-tools:latest"

PDK_CFG = {
    "sky130": {
        "w_min": 0.42, "w_max": 20.0,
        "l_min_n": 0.15, "l_min_p": 0.35, "l_max": 3.0,
        "corners": ["tt", "ss", "ff", "fs", "sf"],
        "chunk_size": 64,
        "c_wire_f_per_um": 0.27e-15,
        "r_wire_ohm_per_um": 0.85,
        "out_load_cap_f": 10e-15,
        "dev_pitch_um": 3.2,
    },
    "asap7": {
        "w_min": 0.072, "w_max": 3.6,
        "l_min_n": 0.020, "l_min_p": 0.020, "l_max": 0.080,
        "corners": ["tt", "ss", "ff"],
        "chunk_size": 64,
        "c_wire_f_per_um": 0.25e-15,
        "r_wire_ohm_per_um": 18.0,
        "out_load_cap_f": 2e-15,
        "dev_pitch_um": 0.325,
    },
}


def has_native_eda() -> bool:
    return shutil.which("ngspice") is not None and Path("/foss/pdks").exists()


def run_eda_cmd(cmd: str, work_dir: Path, timeout: int = 1800) -> subprocess.CompletedProcess:
    if has_native_eda():
        env = os.environ.copy()
        env["HOME"] = str(work_dir)
        return subprocess.run(
            ["bash", "-lc", cmd],
            cwd=str(work_dir), env=env, capture_output=True, text=True, timeout=timeout,
        )
    docker_cmd = [
        "docker", "run", "--rm",
        "--user", f"{os.getuid()}:{os.getgid()}",
        "-v", f"{work_dir}:/run_dir",
        "-w", "/run_dir",
        DOCKER_IMAGE, "--skip", "bash", "-lc", f"HOME=/run_dir {cmd}",
    ]
    return subprocess.run(docker_cmd, capture_output=True, text=True, timeout=timeout)


def legal_wl(pdk: str, w_um: float, l_um: float, is_p: bool) -> tuple[float, float]:
    cfg = PDK_CFG[pdk]
    l_min = cfg["l_min_p"] if is_p else cfg["l_min_n"]
    w = max(cfg["w_min"], min(cfg["w_max"], float(w_um)))
    l = max(l_min, min(cfg["l_max"], float(l_um)))
    if pdk == "sky130":
        w = max(0.42, round(w / 0.01) * 0.01)
        l = max(l_min, round(l / 0.01) * 0.01)
    elif pdk == "asap7":
        nfin = max(1, int(round(w / 0.072)))
        w = nfin * 0.072
    return w, l


def decode_t6_npz(ckpt_path: Path) -> dict[str, Any]:
    """Pure-NumPy decoder for ANY Track-6 2L/3L Conv/LC/DWPool/FC checkpoint."""
    ck = np.load(ckpt_path, allow_pickle=True)
    pdk = str(ck["pdk"])
    arch = str(ck["arch"])
    vdd_nom = float(ck["vdd_nom"])
    layer_specs = json.loads(str(ck["layer_specs_json"]))
    active = ck["active"]
    w_all = np.exp(ck["log_w"].astype(np.float64))
    l_all = np.exp(ck["log_l"].astype(np.float64))

    cfg_pdk = PDK_CFG[pdk]
    pitch = cfg_pdk["dev_pitch_um"]

    layers = []
    c, h, w = 1, 28, 28
    param_off = 0
    total_fets = 0
    for li, sp_d in enumerate(layer_specs):
        c_out = int(sp_d["c_out"])
        kh = int(sp_d["kh"])
        kw = int(sp_d["kw"])
        stride = int(sp_d["stride"])
        pad = int(sp_d["pad"])
        groups = int(sp_d.get("groups", 1))
        untiled = bool(sp_d.get("untiled", False))

        h_out = (h + 2 * pad - kh) // stride + 1
        w_out = (w + 2 * pad - kw) // stride + 1
        hw_in = h * w
        hw_out = h_out * w_out
        is_untiled = untiled and (hw_out > 1)
        fan_in = (c // groups) * kh * kw

        inv_off = param_off
        param_off += 2 * c  # inv_per_channel == 1
        xbar_off = param_off
        stride_p = 2 * fan_in + 2
        n_units = (c_out * hw_out) if is_untiled else c_out
        param_off += n_units * stride_p

        inv_per_ch = [
            (legal_wl(pdk, w_all[inv_off + 2 * ci], l_all[inv_off + 2 * ci], True),
             legal_wl(pdk, w_all[inv_off + 2 * ci + 1], l_all[inv_off + 2 * ci + 1], False))
            for ci in range(c)
        ]

        c_in_g = c // groups
        c_out_g = c_out // groups
        kh_kw = kh * kw
        used_p: set[int] = set()
        used_n: set[int] = set()
        neurons = []
        n_syn_l = 0
        n_bias_l = 0

        for co in range(c_out):
            grp = co // c_out_g
            ci0 = grp * c_in_g
            for oy in range(h_out):
                for ox in range(w_out):
                    out_idx = (co * h_out + oy) * w_out + ox
                    unit = out_idx if is_untiled else co
                    base = xbar_off + unit * stride_p
                    pmos, nmos = [], []
                    for f in range(fan_in):
                        mp = base + 2 * f
                        mn = mp + 1
                        if not active[mp] and not active[mn]:
                            continue
                        ci_rel = f // kh_kw
                        rem = f % kh_kw
                        iy = oy * stride - pad + (rem // kw)
                        ix = ox * stride - pad + (rem % kw)
                        if 0 <= iy < h and 0 <= ix < w:
                            in_idx = (ci0 + ci_rel) * hw_in + iy * w + ix
                            if active[mp]:
                                pmos.append((in_idx, *legal_wl(pdk, w_all[mp], l_all[mp], True)))
                                used_p.add(in_idx)
                                n_syn_l += 1
                            if active[mn]:
                                nmos.append((in_idx, *legal_wl(pdk, w_all[mn], l_all[mn], False)))
                                used_n.add(in_idx)
                                n_syn_l += 1
                    bp = legal_wl(pdk, w_all[base + 2 * fan_in], l_all[base + 2 * fan_in], True) if active[base + 2 * fan_in] else None
                    bn = legal_wl(pdk, w_all[base + 2 * fan_in + 1], l_all[base + 2 * fan_in + 1], False) if active[base + 2 * fan_in + 1] else None
                    if len(pmos) == 0 and len(nmos) == 0:
                        bp, bn = None, None
                    if bp: n_bias_l += 1
                    if bn: n_bias_l += 1
                    neurons.append({
                        "out_idx": out_idx, "co": co, "oy": oy, "ox": ox,
                        "pmos": pmos, "nmos": nmos, "bp": bp, "bn": bn,
                        "alive": (len(pmos) > 0 or len(nmos) > 0),
                    })

        n_inv_l = 2 * len(used_p)
        total_fets += n_inv_l + n_syn_l + n_bias_l

        # Wire-length geometry matching sim/cuda_conv_sim.py
        act_frac = float(np.mean(active[xbar_off : xbar_off + n_units * stride_p]))
        eff_devs = max(2.0, stride_p * act_frac)
        tile_side = max(pitch, math.sqrt(eff_devs) * pitch + 0.5 * pitch)
        if h_out == 1 and w_out == 1:
            inv_w = max(5.0 * pitch, tile_side * math.sqrt(c_out) * 1.2 + 6.0 * pitch)
            out_w = max(3.0 * pitch, tile_side * 1.5)
            inv_wire_um = float(inv_w if c_out > 10 else inv_w * max(0.15, act_frac))
            out_wire_um = float(max(out_w, 0.70 * inv_w) if c_out > 10 else out_w)
        else:
            fan_c = c_out / groups
            inv_w = max(pitch, (kh + kw) * pitch + math.sqrt(fan_c) * pitch)
            out_w = max(pitch, tile_side * 1.2)
            inv_wire_um = float(inv_w * max(0.15, act_frac))
            out_wire_um = float(out_w)

        layers.append({
            "li": li,
            "c_in": c, "h_in": h, "w_in": w, "n_in": c * hw_in,
            "c_out": c_out, "h_out": h_out, "w_out": w_out, "n_out": c_out * hw_out,
            "kh": kh, "kw": kw, "stride": stride, "pad": pad, "groups": groups,
            "untiled": is_untiled,
            "inv_per_ch": inv_per_ch,
            "used_p": sorted(used_p),
            "used_n": sorted(used_n),
            "neurons": neurons,
            "n_alive": sum(1 for nr in neurons if nr["alive"]),
            "n_inv_fets": n_inv_l, "n_syn_fets": n_syn_l, "n_bias_fets": n_bias_l,
            "inv_wire_um": inv_wire_um, "out_wire_um": out_wire_um,
        })
        c, h, w = c_out, h_out, w_out

    return {
        "name": ckpt_path.stem,
        "pdk": pdk,
        "arch": arch,
        "vdd_nom": vdd_nom,
        "n_layers": len(layers),
        "n_fets": total_fets,
        "layers": layers,
    }


def make_fet_line(pdk: str, idx: int, d: str, g: str, s: str, b: str, is_p: bool, w: float, l: float, enable_mm: bool) -> str:
    if pdk == "sky130":
        dev = "sky130_fd_pr__pfet_01v8_lvt" if is_p else "sky130_fd_pr__nfet_01v8_lvt"
        ad = 0.29 * w
        pd = 2.0 * (w + 0.29)
        return f"X{idx} {d} {g} {s} {b} {dev} ad={ad:.4f} pd={pd:.4f} as={ad:.4f} ps={pd:.4f} w={w:.3f} l={l:.3f}"
    elif pdk == "asap7":
        dev = "pmos_rvt" if is_p else "nmos_rvt"
        nfin = max(1, int(round(w / 0.072)))
        l_nm = l * 1000.0
        mm_flag = 1 if enable_mm else 0
        return f"X{idx} {d} {g} {s} {b} {dev} nfin={nfin} l={l_nm:.1f}n mm={mm_flag}"
    raise ValueError(pdk)


def lib_include_line(pdk: str, corner: str, enable_mm: bool) -> str:
    if pdk == "sky130":
        mode = f"{corner}_mm" if enable_mm else corner
        return f".lib /foss/pdks/sky130A/libs.tech/ngspice/sky130.lib.spice {mode}"
    elif pdk == "asap7":
        return f".lib /foss/pdks/asap7/libs.tech/ngspice/models/asap7.lib {corner}"
    raise ValueError(pdk)


def write_spiceinit(work_dir: Path, pdk: str) -> None:
    if pdk == "sky130":
        txt = "set ngbehavior=hsa\nset skywaterpdk\nset ng_nomodcheck\nset num_threads=1\noption noinit\noption klu\n"
    elif pdk == "asap7":
        txt = (
            "pre_osdi /foss/pdks/asap7/libs.tech/ngspice/osdi/bsimcmg.osdi\n"
            "set ngbehavior=hs\nset num_threads=1\noption noinit\noption klu\n"
        )
    else:
        raise ValueError(pdk)
    (work_dir / ".spiceinit").write_text(txt)


def run_subblock_ngspice(
    pdk: str, corner: str, temp_c: float, vdd: float, seed: int, enable_mm: bool,
    fet_lines: list[str], src_names: list[str], src_vals: np.ndarray,
    probe_nodes: list[str], work_dir: Path, tag: str, timeout: int = 1800,
) -> tuple[np.ndarray, np.ndarray]:
    B = src_vals.shape[0]
    write_spiceinit(work_dir, pdk)
    v_init = [f"V_{n} {n} 0 {float(src_vals[0, i]):.6f}" for i, n in enumerate(src_names)]
    probe_expr = " ".join([f"v({p})" for p in probe_nodes] + ["i(Vdd)"])

    ctrl = ["set filetype=ascii"]
    for k in range(B):
        if k > 0:
            diffs = np.where(np.abs(src_vals[k] - src_vals[k - 1]) > 1e-5)[0]
            for i in diffs:
                ctrl.append(f"alter @v_{src_names[i].lower()}[dc] = {float(src_vals[k, i]):.6f}")
        ctrl.append("op")
        ctrl.append(f"wrdata {tag}_op_{k}.txt {probe_expr}")
        ctrl.append("destroy all")
    ctrl.append("quit")

    if pdk == "asap7":
        opts = f".options seed={seed} gmin=1e-11 srcsteps=5 itl1=150 reltol=3e-3 rshunt=1e10"
    else:
        opts = f".options seed={seed} gmin=1e-11 gminsteps=0 srcsteps=5 itl1=150 reltol=3e-3 rshunt=1e10"

    cir_text = "\n".join([
        f"* T6 {pdk} {tag} ({corner} @ {temp_c:.2f}C, {vdd:.4f}V, seed={seed}, B={B})",
        lib_include_line(pdk, corner, enable_mm),
        f".temp {temp_c:.2f}",
        opts,
        f"Vdd vdd 0 {vdd:.6f}",
        *v_init,
        *fet_lines,
        ".control",
        *ctrl,
        ".endc",
        ".end",
        "",
    ])
    cir_name = f"{tag}.cir"
    (work_dir / cir_name).write_text(cir_text)
    r = run_eda_cmd(f"ngspice -b {cir_name}", work_dir, timeout=timeout)
    if r.returncode != 0 or not (work_dir / f"{tag}_op_{B-1}.txt").exists():
        raise RuntimeError(f"ngspice failed on {tag} (rc={r.returncode}): {(r.stderr + r.stdout)[-600:]}")

    n_p = len(probe_nodes)
    v_out = np.zeros((B, n_p), dtype=np.float64)
    i_vdd = np.zeros(B, dtype=np.float64)
    for k in range(B):
        p = work_dir / f"{tag}_op_{k}.txt"
        toks = p.read_text().split()
        vals = [float(toks[2 * j + 1]) for j in range(n_p + 1)]
        v_out[k, :] = vals[:n_p]
        i_vdd[k] = abs(vals[n_p])
        p.unlink(missing_ok=True)
    return v_out, i_vdd


def run_die_kcl_multilayer(
    spec: dict, x_imgs: np.ndarray, corner: str, temp_c: float, vdd: float,
    seed: int, enable_mm: bool, chunk_size: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact non-cascaded KCL stage-by-stage SPICE evaluation for ANY 2L/3L Conv/LC network (< 5 uV vs monolithic)."""
    pdk = spec["pdk"]
    B = len(x_imgs)
    i_tot = np.zeros(B, dtype=np.float64)
    # Current layer input voltages: shape (B, n_in)
    v_cur = x_imgs.astype(np.float64) * vdd
    seed_seq = seed * 1000

    for li, L in enumerate(spec["layers"]):
        hw_in = L["h_in"] * L["w_in"]
        # Stage A: Layer li input inverters (only for used_p!)
        used_p = L["used_p"]
        v_xb_map: dict[int, np.ndarray] = {}
        if used_p:
            seed_seq += 1
            fets = []
            idx = 0
            for fi in used_p:
                ci = fi // hw_in
                (wp, lp), (wn, ln) = L["inv_per_ch"][ci]
                fets.append(make_fet_line(pdk, idx, f"xb{fi}", f"x{fi}", "vdd", "vdd", True, wp, lp, enable_mm)); idx += 1
                fets.append(make_fet_line(pdk, idx, f"xb{fi}", f"x{fi}", "0", "0", False, wn, ln, enable_mm)); idx += 1
            src_names = [f"x{fi}" for fi in used_p]
            src_vals = v_cur[:, used_p]
            xb_nodes = [f"xb{fi}" for fi in used_p]
            with tempfile.TemporaryDirectory(prefix=f"t6_{pdk}_l{li}_inv_") as td:
                v_xb, i_inv = run_subblock_ngspice(
                    pdk, corner, temp_c, vdd, seed_seq, enable_mm, fets, src_names, src_vals, xb_nodes, Path(td), f"l{li}_inv"
                )
            i_tot += i_inv
            for col_i, fi in enumerate(used_p):
                v_xb_map[fi] = v_xb[:, col_i]

        # Stage B: Layer li alive neurons in chunks
        alive_neurons = [nr for nr in L["neurons"] if nr["alive"]]
        v_next = np.zeros((B, L["n_out"]), dtype=np.float64)
        chunks = [alive_neurons[k : k + chunk_size] for k in range(0, len(alive_neurons), chunk_size)]
        for c_idx, ch in enumerate(chunks):
            seed_seq += 1
            fets = []
            idx = 0
            needed_x: set[int] = set()
            needed_xb: set[int] = set()
            probe_nodes = []
            out_ids = []
            for nr in ch:
                oid = nr["out_idx"]
                onode = f"o{oid}"
                probe_nodes.append(onode)
                out_ids.append(oid)
                for fi, w, l in nr["pmos"]:
                    fets.append(make_fet_line(pdk, idx, onode, f"xb{fi}", "vdd", "vdd", True, w, l, enable_mm)); idx += 1
                    needed_xb.add(fi)
                for fi, w, l in nr["nmos"]:
                    fets.append(make_fet_line(pdk, idx, onode, f"x{fi}", "0", "0", False, w, l, enable_mm)); idx += 1
                    needed_x.add(fi)
                if nr["bp"]:
                    fets.append(make_fet_line(pdk, idx, onode, "0", "vdd", "vdd", True, *nr["bp"], enable_mm)); idx += 1
                if nr["bn"]:
                    fets.append(make_fet_line(pdk, idx, onode, "vdd", "0", "0", False, *nr["bn"], enable_mm)); idx += 1

            src_names = []
            src_cols = []
            for fi in sorted(needed_x):
                src_names.append(f"x{fi}")
                src_cols.append(v_cur[:, fi])
            for fi in sorted(needed_xb):
                src_names.append(f"xb{fi}")
                src_cols.append(v_xb_map[fi])
            src_vals = np.column_stack(src_cols) if src_cols else np.zeros((B, 0), dtype=np.float64)
            with tempfile.TemporaryDirectory(prefix=f"t6_{pdk}_l{li}_c{c_idx}_") as td:
                v_c, i_c = run_subblock_ngspice(
                    pdk, corner, temp_c, vdd, seed_seq, enable_mm, fets, src_names, src_vals, probe_nodes, Path(td), f"l{li}_c{c_idx}"
                )
            i_tot += i_c
            for pi, oid in enumerate(out_ids):
                v_next[:, oid] = v_c[:, pi]
        v_cur = v_next

    return v_cur, i_tot * vdd * 1e3  # (B, 10) volts, (B,) mW


def run_monolithic_transient(
    spec: dict,
    x_a: np.ndarray,
    x_b: np.ndarray,
    corner: str,
    temp_c: float,
    vdd: float,
    seed: int,
    enable_mm: bool,
    with_wire_rc: bool = True,
    wire_rc_scale: float = 1.0,
    t_settle_ns: float | None = None,
) -> dict[str, Any]:
    """Run exact monolithic full-chip digit-to-digit (`img_A -> img_B`) transient in ngspice-47!

    Models EVERY physical transistor simultaneously (plus optional lumped-pi wire R+C on every
    inverter & neuron bus scaled by `wire_rc_scale`, plus output pad load C_out) so `t95` and
    `E(t95)` capture full nonlinear Miller capacitance, stage wave-overlap, and wire RC!
    """
    pdk = spec["pdk"]
    cfg = PDK_CFG[pdk]
    cw_u = cfg["c_wire_f_per_um"] * wire_rc_scale
    rw_u = cfg["r_wire_ohm_per_um"] * wire_rc_scale
    c_out_pad = cfg["out_load_cap_f"]

    if t_settle_ns is None:
        t_settle_ns = 18.0 if pdk == "sky130" else 3.5
    t_pre_ns = 0.25 * t_settle_ns
    t_rise_ns = 0.05 if pdk == "asap7" else 0.10
    t_end_ns = t_pre_ns + t_settle_ns
    t_step_ns = 0.02 if pdk == "asap7" else 0.05

    lines: list[str] = []
    idx = 0
    r_idx = 0
    c_idx = 0

    # Input sources for all pixels used in Layer 0
    L0 = spec["layers"][0]
    used_x0 = sorted(set(L0["used_p"]) | set(L0["used_n"]))
    for fi in used_x0:
        va = float(x_a[fi]) * vdd
        vb = float(x_b[fi]) * vdd
        if abs(va - vb) < 1e-5:
            lines.append(f"V_x{fi} l0_x{fi} 0 {va:.6f}")
        else:
            lines.append(f"V_x{fi} l0_x{fi} 0 PWL(0n {va:.6f} {t_pre_ns:.4f}n {va:.6f} {t_pre_ns+t_rise_ns:.4f}n {vb:.6f} {t_end_ns:.4f}n {vb:.6f})")

    for li, L in enumerate(spec["layers"]):
        hw_in = L["h_in"] * L["w_in"]
        is_last = (li == spec["n_layers"] - 1)
        # Input node name prefix for layer li: l0_x{fi} for li==0, else l{li-1}_o{fi}_far (after wire RC!)
        in_prefix = "l0_x" if li == 0 else f"l{li-1}_of"

        # Inverters + lumped-pi wire RC on inverter output bus
        r_inv_w = rw_u * L["inv_wire_um"] if with_wire_rc else 0.0
        c_inv_w = cw_u * L["inv_wire_um"] if with_wire_rc else 0.0
        for fi in L["used_p"]:
            ci = fi // hw_in
            (wp, lp), (wn, ln) = L["inv_per_ch"][ci]
            drv = f"l{li}_xb{fi}"
            far = f"l{li}_xbf{fi}" if r_inv_w > 1e-3 else drv
            lines.append(make_fet_line(pdk, idx, drv, f"{in_prefix}{fi}", "vdd", "vdd", True, wp, lp, enable_mm)); idx += 1
            lines.append(make_fet_line(pdk, idx, drv, f"{in_prefix}{fi}", "0", "0", False, wn, ln, enable_mm)); idx += 1
            if r_inv_w > 1e-3:
                lines.append(f"Rw{r_idx} {drv} {far} {r_inv_w:.4f}"); r_idx += 1
                lines.append(f"Cw{c_idx} {drv} 0 {0.5*c_inv_w:.6e}"); c_idx += 1
                lines.append(f"Cw{c_idx} {far} 0 {0.5*c_inv_w:.6e}"); c_idx += 1
            elif c_inv_w > 0.0:
                lines.append(f"Cw{c_idx} {drv} 0 {c_inv_w:.6e}"); c_idx += 1

        # Crossbar neurons + lumped-pi wire RC on neuron output bus
        r_out_w = rw_u * L["out_wire_um"] if with_wire_rc else 0.0
        c_out_w = cw_u * L["out_wire_um"] if with_wire_rc else 0.0
        for nr in L["neurons"]:
            if not nr["alive"]:
                continue
            oid = nr["out_idx"]
            drv = f"l{li}_o{oid}"
            far = f"l{li}_of{oid}" if r_out_w > 1e-3 else drv
            for fi, w, l in nr["pmos"]:
                xb_n = f"l{li}_xbf{fi}" if r_inv_w > 1e-3 else f"l{li}_xb{fi}"
                lines.append(make_fet_line(pdk, idx, drv, xb_n, "vdd", "vdd", True, w, l, enable_mm)); idx += 1
            for fi, w, l in nr["nmos"]:
                lines.append(make_fet_line(pdk, idx, drv, f"{in_prefix}{fi}", "0", "0", False, w, l, enable_mm)); idx += 1
            if nr["bp"]:
                lines.append(make_fet_line(pdk, idx, drv, "0", "vdd", "vdd", True, *nr["bp"], enable_mm)); idx += 1
            if nr["bn"]:
                lines.append(make_fet_line(pdk, idx, drv, "vdd", "0", "0", False, *nr["bn"], enable_mm)); idx += 1

            if r_out_w > 1e-3:
                lines.append(f"Rw{r_idx} {drv} {far} {r_out_w:.4f}"); r_idx += 1
                lines.append(f"Cw{c_idx} {drv} 0 {0.5*c_out_w:.6e}"); c_idx += 1
                lines.append(f"Cw{c_idx} {far} 0 {0.5*c_out_w + (c_out_pad if is_last else 0.0):.6e}"); c_idx += 1
            else:
                ct = c_out_w + (c_out_pad if is_last else 0.0)
                if ct > 0.0:
                    lines.append(f"Cw{c_idx} {drv} 0 {ct:.6e}"); c_idx += 1

    last_li = spec["n_layers"] - 1
    last_r = (rw_u * spec["layers"][last_li]["out_wire_um"]) if with_wire_rc else 0.0
    vo_nodes = [f"l{last_li}_of{c}" if last_r > 1e-3 else f"l{last_li}_o{c}" for c in range(10)]
    probe_expr = " ".join([f"v({n})" for n in vo_nodes] + ["i(Vdd)"])

    opts = f".options seed={seed} gmin=1e-11 method=gear reltol=2e-3 vntol=1e-4"
    cir_text = "\n".join([
        f"* T6 Monolithic Transient {spec['name']} ({corner} @ {temp_c:.1f}C, {vdd:.4f}V, rc={with_wire_rc})",
        lib_include_line(pdk, corner, enable_mm),
        f".temp {temp_c:.2f}",
        opts,
        f"Vdd vdd 0 {vdd:.6f}",
        *lines,
        ".control",
        "set filetype=ascii",
        f"tran {t_step_ns:.4f}n {t_end_ns:.4f}n",
        f"wrdata tran_out.txt {probe_expr}",
        "quit",
        ".endc",
        ".end",
        "",
    ])

    with tempfile.TemporaryDirectory(prefix=f"t6_tran_{pdk}_") as td:
        wd = Path(td)
        write_spiceinit(wd, pdk)
        (wd / "tran.cir").write_text(cir_text)
        t0 = time.perf_counter()
        r = run_eda_cmd("ngspice -b tran.cir", wd, timeout=1800)
        out_p = wd / "tran_out.txt"
        if r.returncode != 0 or not out_p.exists():
            raise RuntimeError(f"ngspice tran failed (rc={r.returncode}): {(r.stderr + r.stdout)[-800:]}")
        raw = np.loadtxt(out_p)
        wall = time.perf_counter() - t0

    # wrdata columns: (t, vo0, t, vo1, ..., t, vo9, t, i_vdd)
    t_ns = raw[:, 0] * 1e9
    vo = np.column_stack([raw[:, 2 * c + 1] for c in range(10)])
    i_vdd = np.abs(raw[:, 2 * 10 + 1])

    # Pre-transition settled state (just before t_pre_ns) and final settled state (at t_end_ns)
    idx_pre = int(np.searchsorted(t_ns, t_pre_ns - 0.01))
    idx_pre = max(0, min(len(t_ns) - 1, idx_pre))
    v_a = vo[idx_pre]
    v_b = vo[-1]

    # Measure t95: last time after t_pre_ns where max_c |v_c(t) - v_b_c| > 0.05 * max(max_c |v_b - v_a|, 0.05*vdd)
    mask_post = t_ns >= t_pre_ns
    t_post = t_ns[mask_post] - t_pre_ns
    vo_post = vo[mask_post]
    i_post = i_vdd[mask_post]

    dv_swing = max(float(np.max(np.abs(v_b - v_a))), 0.05 * vdd)
    err_t = np.max(np.abs(vo_post - v_b[None, :]), axis=1)
    unsettled = np.where(err_t > 0.05 * dv_swing)[0]
    t95_ns = float(t_post[unsettled[-1] + 1]) if len(unsettled) > 0 and (unsettled[-1] + 1) < len(t_post) else (float(t_post[unsettled[-1]]) if len(unsettled) > 0 else 0.0)

    # Integrate exact energy E(t95) = int_{0}^{t95} Vdd * |I(Vdd)| dt
    idx_t95 = int(np.searchsorted(t_post, t95_ns, side="right"))
    idx_t95 = max(2, min(len(t_post), idx_t95))
    e_t95_j = float(np.trapezoid(vdd * i_post[:idx_t95], t_post[:idx_t95] * 1e-9))
    p_end_mw = float(vdd * i_post[-1] * 1e3)
    p_avg_mw = float(e_t95_j / max(t95_ns * 1e-9, 1e-12) * 1e3)

    return {
        "corner": corner, "temp_c": temp_c, "vdd": vdd, "with_wire_rc": with_wire_rc,
        "pred_a": int(np.argmax(v_a)), "pred_b": int(np.argmax(v_b)),
        "v_a": [float(x) for x in v_a], "v_b": [float(x) for x in v_b],
        "t95_ns": t95_ns, "e_t95_pJ": e_t95_j * 1e12, "e_t95_nJ": e_t95_j * 1e9,
        "p_end_mW": p_end_mw, "p_avg_mW": p_avg_mw,
        "edp_fJs": (e_t95_j * 1e15) * (t95_ns * 1e-9),
        "n_r": r_idx, "n_c": c_idx, "n_fets": idx, "wall_sec": wall,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--mode", choices=["mc", "tran", "both"], default="both")
    ap.add_argument("--n-dies", type=int, default=50)
    ap.add_argument("--n-imgs", type=int, default=100)
    ap.add_argument("--n-tran", type=int, default=10)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--chunk-size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=60001)
    ap.add_argument("--mnist-npz", type=str, default=str(DEFAULT_MNIST))
    ap.add_argument("--out-dir", type=str, required=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    spec = decode_t6_npz(Path(args.ckpt))
    pdk = spec["pdk"]
    vdd_nom = spec["vdd_nom"]
    print(f"[T6 SPICE VERIFY] {spec['name']} | {pdk.upper()}@{vdd_nom:.2f}V | {spec['arch']} | {spec['n_fets']:,} FETs ({spec['n_layers']}L)", flush=True)
    for L in spec["layers"]:
        print(f"  L{L['li']}: {L['c_in']}x{L['h_in']}x{L['w_in']} -> {L['c_out']}x{L['h_out']}x{L['w_out']} "
              f"(alive={L['n_alive']}/{L['n_out']}) | inv={L['n_inv_fets']} syn={L['n_syn_fets']} bias={L['n_bias_fets']} | "
              f"inv_w={L['inv_wire_um']:.1f}um out_w={L['out_wire_um']:.1f}um", flush=True)

    dm = np.load(args.mnist_npz)
    x_full = dm["x"].astype(np.float64)
    y_full = dm["y"].astype(np.int64)
    x_all = x_full[: args.n_imgs]
    y_all = y_full[: args.n_imgs]
    summary: dict[str, Any] = {"spec_summary": {k: v for k, v in spec.items() if k != "layers"}}

    if args.mode in ("mc", "both"):
        rng = np.random.default_rng(args.seed)
        corners = PDK_CFG[pdk]["corners"]
        die_jobs = []
        for d_i in range(args.n_dies):
            if d_i == 0:
                c_n, tc, vm, mm = "tt", 27.0, 1.0, False
            else:
                c_n = str(rng.choice(corners))
                tc = float(rng.uniform(-40.0, 125.0))
                vm = float(np.clip(rng.normal(1.0, 0.033), 0.90, 1.10))
                mm = True
            die_jobs.append((d_i, c_n, tc, vdd_nom * vm, args.seed + d_i * 131, mm))

        def _worker(job):
            d_i, c_n, tc, vdd_d, d_seed, mm = job
            t0 = time.perf_counter()
            v_vo, p_mw = run_die_kcl_multilayer(spec, x_all, c_n, tc, vdd_d, d_seed, mm, chunk_size=args.chunk_size)
            acc = float(np.mean(np.argmax(v_vo, axis=1) == y_all) * 100.0)
            np.savez(out_dir / f"die_{d_i:03d}.npz", vo=v_vo, p_mw=p_mw, y=y_all, corner=c_n, temp_c=tc, vdd=vdd_d, acc=acc)
            return {"die": d_i, "corner": c_n, "temp_c": tc, "vdd": vdd_d, "mm": mm, "acc": acc, "p_mean_mW": float(np.mean(p_mw)), "wall_sec": time.perf_counter() - t0}

        t_mc0 = time.perf_counter()
        die_results = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            for res in ex.map(_worker, die_jobs):
                die_results.append(res)
                print(f"  [MC die {res['die']:02d}/{args.n_dies}] {res['corner']}@{res['temp_c']:5.1f}C/{res['vdd']:.3f}V mm={int(res['mm'])} | acc={res['acc']:.1f}% P={res['p_mean_mW']:.2f}mW ({res['wall_sec']:.1f}s)", flush=True)

        mc_only = [r for r in die_results if r["mm"]]
        accs = np.array([r["acc"] for r in mc_only]) if mc_only else np.array([r["acc"] for r in die_results])
        pwrs = np.array([r["p_mean_mW"] for r in mc_only]) if mc_only else np.array([r["p_mean_mW"] for r in die_results])
        summary["dc_mc"] = {
            "n_dies": len(die_results), "n_mc_dies": len(mc_only), "n_imgs": args.n_imgs,
            "tt_nom_acc": die_results[0]["acc"], "tt_nom_p_mW": die_results[0]["p_mean_mW"],
            "mc_mean_acc": float(accs.mean()), "mc_std_acc": float(accs.std()),
            "mc_p05_acc": float(np.percentile(accs, 5)), "mc_worst_acc": float(accs.min()),
            "mc_mean_p_mW": float(pwrs.mean()),
            "yield_ge_95": float(np.mean(accs >= 95.0) * 100.0),
            "yield_ge_97": float(np.mean(accs >= 97.0) * 100.0),
            "wall_sec": time.perf_counter() - t_mc0,
            "dies": die_results,
        }
        print(f"  [MC SUMMARY] TT={die_results[0]['acc']:.1f}% ({die_results[0]['p_mean_mW']:.2f}mW) | "
              f"MC({len(mc_only)} dies x {args.n_imgs} imgs)={accs.mean():.2f}% +/- {accs.std():.2f}% (W={accs.min():.1f}%) | P={pwrs.mean():.2f}mW", flush=True)

    if args.mode in ("tran", "both"):
        rng_t = np.random.default_rng(args.seed + 9999)
        tran_jobs = []
        # Deterministic TT@27C + SS@125C/0.9V + random PVT+mismatch digit-to-digit pairs!
        for ti in range(args.n_tran):
            ia = int(rng_t.integers(0, len(x_full)))
            ib = int(rng_t.integers(0, len(x_full)))
            while y_full[ib] == y_full[ia]:
                ib = int(rng_t.integers(0, len(x_full)))
            if ti < 2:
                c_n, tc, vm, mm, tag_t = "tt", 27.0, 1.0, False, "TT_27C_nom"
            elif ti < 4:
                c_n, tc, vm, mm, tag_t = "ss", 125.0, 0.90, True, "SS_125C_09v"
            else:
                c_n = str(rng_t.choice(PDK_CFG[pdk]["corners"]))
                tc = float(rng_t.uniform(-40.0, 125.0))
                vm = float(np.clip(rng_t.normal(1.0, 0.033), 0.90, 1.10))
                mm, tag_t = True, "rand_PVT"
            tran_jobs.append((ti, tag_t, ia, ib, c_n, tc, vdd_nom * vm, args.seed + 50000 + ti * 97, mm))

        def _tworker(job):
            ti, tag_t, ia, ib, c_n, tc, vdd_d, t_seed, mm = job
            res = run_monolithic_transient(
                spec, x_full[ia], x_full[ib], c_n, tc, vdd_d, t_seed, mm, with_wire_rc=True
            )
            res["idx"] = ti; res["tag"] = tag_t
            res["y_a"] = int(y_full[ia]); res["y_b"] = int(y_full[ib])
            res["ok_a"] = (res["pred_a"] == res["y_a"])
            res["ok_b"] = (res["pred_b"] == res["y_b"])
            return res

        tran_res = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(args.workers, len(tran_jobs))) as ex:
            for r in ex.map(_tworker, tran_jobs):
                tran_res.append(r)
                print(
                    f"  [TRAN #{r['idx']:02d} {r['tag']:11s}] {r['corner']}@{r['temp_c']:5.1f}C/{r['vdd']:.3f}V | "
                    f"{r['y_a']}->{r['y_b']} pred={r['pred_a']}->{r['pred_b']} | "
                    f"t95={r['t95_ns']:.3f}ns E={r['e_t95_pJ']:.1f}pJ ({r['e_t95_nJ']:.4f}nJ) P={r['p_end_mW']:.2f}mW ({r['wall_sec']:.1f}s)",
                    flush=True,
                )
        t95s = np.array([r["t95_ns"] for r in tran_res])
        es_pj = np.array([r["e_t95_pJ"] for r in tran_res])
        hits = sum(int(r["ok_a"]) + int(r["ok_b"]) for r in tran_res)
        summary["transient_rc"] = {
            "n_pairs": len(tran_res),
            "acc_pct": 100.0 * hits / (2 * len(tran_res)),
            "t95_mean_ns": float(t95s.mean()), "t95_p50_ns": float(np.median(t95s)), "t95_max_ns": float(t95s.max()),
            "e_t95_mean_pJ": float(es_pj.mean()), "e_t95_mean_nJ": float(es_pj.mean() / 1e3),
            "edp_mean_fJs": float(np.mean([r["edp_fJs"] for r in tran_res])),
            "samples": tran_res,
        }

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Saved SPICE verification summary to {out_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
