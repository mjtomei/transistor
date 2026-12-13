#!/usr/bin/env python3
"""100% Unmodified Official-PDK Full-Chip Multi-VT SPICE Verification (DC + Transient + PVT/Mismatch MC).

Works identically on BOTH legacy Wave-19 single-VT checkpoints and Track-8 Multi-VT (Level 1 & Level 2)
checkpoints for SKY130A (sky130.lib.spice) and ASAP7 (asap7.lib + bsimcmg.osdi).

Measures in ngspice-47:
  1. Multi-corner DC accuracy + static power (TT@27C, SS@125C/0.9V, FF@-40C/1.1V, FS@-40C/0.9V, SF@125C/0.9V)
  2. Full-chip Transient step (img_A -> img_B) settling time t95, dynamic+static energy E(t95), and EDP = E * t95
     with physical interconnect load capacitance from the checkpoint's wire model!
  3. Native foundry Pelgrom mismatch + PVT Monte Carlo (SKY130 `{corner}_mm` AGAUSS; ASAP7 `mm=1`)!
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
import os
from pathlib import Path
import subprocess
import time
from typing import Any
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MNIST = REPO_ROOT / "spice_verify" / "mnist_stratified_1000.npz"
DOCKER_IMAGE = "hpretl/iic-osic-tools:latest"

SPICE_SUBCKT = {
    "sky130": {
        ("n", "lvt"): "sky130_fd_pr__nfet_01v8_lvt",
        ("n", "rvt"): "sky130_fd_pr__nfet_01v8",
        ("n", "hvt"): "sky130_fd_pr__nfet_01v8",
        ("p", "lvt"): "sky130_fd_pr__pfet_01v8_lvt",
        ("p", "rvt"): "sky130_fd_pr__pfet_01v8",
        ("p", "hvt"): "sky130_fd_pr__pfet_01v8_hvt",
    },
    "asap7": {
        ("n", "slvt"): "nmos_slvt", ("n", "lvt"): "nmos_lvt", ("n", "rvt"): "nmos_rvt", ("n", "sram"): "nmos_sram",
        ("p", "slvt"): "pmos_slvt", ("p", "lvt"): "pmos_lvt", ("p", "rvt"): "pmos_rvt", ("p", "sram"): "pmos_sram",
    },
}

L_MIN_MAP = {
    "sky130": {("n", "lvt"): 0.15, ("n", "rvt"): 0.15, ("p", "lvt"): 0.35, ("p", "rvt"): 0.15, ("p", "hvt"): 0.15},
    "asap7": {("n", v): 0.020 for v in ("slvt", "lvt", "rvt", "sram")} | {("p", v): 0.020 for v in ("slvt", "lvt", "rvt", "sram")},
}


def run_eda_cmd(cmd: str, work_dir: Path, timeout: int = 1800) -> subprocess.CompletedProcess:
    return subprocess.run(
        [
            "docker", "run", "--rm",
            "--user", f"{os.getuid()}:{os.getgid()}",
            "-v", f"{work_dir}:/run_dir",
            "-w", "/run_dir",
            DOCKER_IMAGE, "--skip", "bash", "-lc",
            f"HOME=/run_dir {cmd}",
        ],
        capture_output=True, text=True, timeout=timeout,
    )


def write_spiceinit(work_dir: Path, pdk: str) -> None:
    if pdk == "sky130":
        txt = "set ngbehavior=hsa\nset skywaterpdk\nset ng_nomodcheck\nset num_threads=1\noption noinit\noption klu\n"
    else:
        txt = (
            "pre_osdi /foss/pdks/asap7/libs.tech/ngspice/osdi/bsimcmg.osdi\n"
            "set ngbehavior=hs\nset num_threads=1\noption noinit\noption klu\n"
        )
    (work_dir / ".spiceinit").write_text(txt)


def legal_wl_vt(pdk: str, is_p: bool, vt: str, w_um: float, l_um: float) -> tuple[float, float]:
    lmin = L_MIN_MAP[pdk][("p" if is_p else "n", vt)]
    if pdk == "sky130":
        w = max(0.42, min(20.0, round(float(w_um) / 0.01) * 0.01))
        l = max(lmin, min(4.0, round(float(l_um) / 0.01) * 0.01))
        return w, l
    else:
        nfin = max(1, int(round(float(w_um) / 0.072)))
        w = nfin * 0.072
        legal = [0.020, 0.024, 0.028, 0.036, 0.060, 0.080]
        l = min(legal, key=lambda x: abs(x - float(l_um)))
        return w, l


def decode_multivt_ckpt(ckpt_path: Path) -> dict[str, Any]:
    ck = np.load(ckpt_path, allow_pickle=True)
    pdk = str(ck["pdk"])
    vdd_nom = float(ck["vdd_nom"])
    dims = [int(x) for x in ck["dims"]]
    assert len(dims) == 3 and dims[0] == 784 and dims[2] == 10, f"Expected [784,H,10], got {dims}"
    H = dims[1]
    default_vt = "lvt" if pdk == "sky130" else "rvt"
    inv_vt_n = [str(x) for x in ck["inv_vt_n"].tolist()] if "inv_vt_n" in ck else [default_vt, default_vt]
    inv_vt_p = [str(x) for x in ck["inv_vt_p"].tolist()] if "inv_vt_p" in ck else [default_vt, default_vt]
    nr_vt_n0 = [str(x) for x in ck["neuron_vt_n_l0"].tolist()] if "neuron_vt_n_l0" in ck else [default_vt] * H
    nr_vt_p0 = [str(x) for x in ck["neuron_vt_p_l0"].tolist()] if "neuron_vt_p_l0" in ck else [default_vt] * H
    nr_vt_n1 = [str(x) for x in ck["neuron_vt_n_l1"].tolist()] if "neuron_vt_n_l1" in ck else [default_vt] * 10
    nr_vt_p1 = [str(x) for x in ck["neuron_vt_p_l1"].tolist()] if "neuron_vt_p_l1" in ck else [default_vt] * 10

    active = ck["active"].astype(bool)
    w_all = np.exp(ck["log_w"].astype(np.float64))
    l_all = np.exp(ck["log_l"].astype(np.float64))

    l0_inv_p = legal_wl_vt(pdk, True, inv_vt_p[0], w_all[0], l_all[0])
    l0_inv_n = legal_wl_vt(pdk, False, inv_vt_n[0], w_all[1], l_all[1])
    sp0 = 2 * 784 + 2
    l0_neurons = []
    l0_used_p, l0_used_n = set(), set()
    n_fets = 0
    for j in range(H):
        base = 2 + j * sp0
        vtp, vtn = nr_vt_p0[j], nr_vt_n0[j]
        pmos, nmos = [], []
        for f in range(784):
            mp = base + 2 * f
            if active[mp]:
                pmos.append((f, *legal_wl_vt(pdk, True, vtp, w_all[mp], l_all[mp])))
                l0_used_p.add(f); n_fets += 1
            mn = base + 2 * f + 1
            if active[mn]:
                nmos.append((f, *legal_wl_vt(pdk, False, vtn, w_all[mn], l_all[mn])))
                l0_used_n.add(f); n_fets += 1
        bp = legal_wl_vt(pdk, True, vtp, w_all[base + 2 * 784], l_all[base + 2 * 784]) if active[base + 2 * 784] else None
        bn = legal_wl_vt(pdk, False, vtn, w_all[base + 2 * 784 + 1], l_all[base + 2 * 784 + 1]) if active[base + 2 * 784 + 1] else None
        if bp: n_fets += 1
        if bn: n_fets += 1
        l0_neurons.append({"j": j, "vt_p": vtp, "vt_n": vtn, "pmos": pmos, "nmos": nmos, "bp": bp, "bn": bn})
    n_fets += 2 * len(l0_used_p)

    l1_inv_off = 2 + H * sp0
    l1_xbar_off = l1_inv_off + 2 * H
    sp1 = 2 * H + 2
    l1_invs = [
        (legal_wl_vt(pdk, True, inv_vt_p[1], w_all[l1_inv_off + 2 * j], l_all[l1_inv_off + 2 * j]),
         legal_wl_vt(pdk, False, inv_vt_n[1], w_all[l1_inv_off + 2 * j + 1], l_all[l1_inv_off + 2 * j + 1]))
        for j in range(H)
    ]
    l1_neurons = []
    l1_used_p, l1_used_n = set(), set()
    for c in range(10):
        base = l1_xbar_off + c * sp1
        vtp, vtn = nr_vt_p1[c], nr_vt_n1[c]
        pmos, nmos = [], []
        for j in range(H):
            mp = base + 2 * j
            if active[mp]:
                pmos.append((j, *legal_wl_vt(pdk, True, vtp, w_all[mp], l_all[mp])))
                l1_used_p.add(j); n_fets += 1
            mn = base + 2 * j + 1
            if active[mn]:
                nmos.append((j, *legal_wl_vt(pdk, False, vtn, w_all[mn], l_all[mn])))
                l1_used_n.add(j); n_fets += 1
        bp = legal_wl_vt(pdk, True, vtp, w_all[base + 2 * H], l_all[base + 2 * H]) if active[base + 2 * H] else None
        bn = legal_wl_vt(pdk, False, vtn, w_all[base + 2 * H + 1], l_all[base + 2 * H + 1]) if active[base + 2 * H + 1] else None
        if bp: n_fets += 1
        if bn: n_fets += 1
        l1_neurons.append({"c": c, "vt_p": vtp, "vt_n": vtn, "pmos": pmos, "nmos": nmos, "bp": bp, "bn": bn})
    n_fets += 2 * len(l1_used_p)

    # Wire capacitances matching sim/ekv.py & train_bsim_mlp_gpu.py
    from sim.ekv import get_pdk
    tech = get_pdk(pdk, vdd_nom=vdd_nom)
    if "inv_wire_um" in ck and "out_wire_um" in ck:
        inv_wire_um = [float(x) for x in ck["inv_wire_um"].tolist()]
        out_wire_um = [float(x) for x in ck["out_wire_um"].tolist()]
    else:
        dev_pitch = max(4.5 * tech.w_min, 12.0 * tech.l_min)
        inv_wire_um, out_wire_um = [], []
        for li, (din, dout, kf) in enumerate([(784, H, 0.12), (H, 10, 0.90)]):
            act_f = 0.5 * kf
            eff_devs = max(2.0, (2 * din + 2) * act_f)
            tile_side = max(dev_pitch, math.sqrt(eff_devs) * dev_pitch + 0.5 * dev_pitch)
            iw = max(5.0 * dev_pitch, tile_side * math.sqrt(dout) * 1.2 + 6.0 * dev_pitch)
            ow = max(3.0 * dev_pitch, tile_side * 1.5)
            inv_wire_um.append(float(iw if dout > 10 else iw * max(0.15, act_f)))
            out_wire_um.append(float(max(ow, 0.70 * iw) if dout > 10 else ow))

    return {
        "name": ckpt_path.stem, "pdk": pdk, "vdd_nom": vdd_nom, "H": H, "n_fets": n_fets,
        "inv_vt_n": inv_vt_n, "inv_vt_p": inv_vt_p,
        "l0_inv_p": l0_inv_p, "l0_inv_n": l0_inv_n,
        "l0_used_p": sorted(l0_used_p), "l0_used_n": sorted(l0_used_n),
        "l0_neurons": l0_neurons,
        "l1_invs": l1_invs, "l1_used_p": sorted(l1_used_p), "l1_used_n": sorted(l1_used_n),
        "l1_neurons": l1_neurons,
        "c_wire_inv_f": [inv_wire_um[0] * tech.c_wire_f_per_um, inv_wire_um[1] * tech.c_wire_f_per_um],
        "c_wire_out_f": [out_wire_um[0] * tech.c_wire_f_per_um, out_wire_um[1] * tech.c_wire_f_per_um],
        "out_load_cap_f": tech.out_load_cap_f,
    }


def make_fet_line_vt(
    pdk: str, idx: int, d: str, g: str, s: str, b: str,
    is_p: bool, vt: str, w: float, l: float, enable_mm: bool,
) -> str:
    dev = SPICE_SUBCKT[pdk][("p" if is_p else "n", vt)]
    if pdk == "sky130":
        # Unit-finger instantiation (nf = round(w / 0.50)) matches LUT W_unit=0.50um!
        nf = max(1, int(round(w / 0.50)))
        w_tot = nf * 0.50
        ad = 0.29 * w_tot
        pd = 2.0 * w_tot + 0.58 * nf
        return f"X{idx} {d} {g} {s} {b} {dev} w={w_tot:.4f} l={l:.4f} nf={nf} ad={ad:.4f} as={ad:.4f} pd={pd:.4f} ps={pd:.4f}"
    else:
        nfin = max(1, int(round(w / 0.072)))
        l_nm = l * 1000.0
        mm_flag = 1 if enable_mm else 0
        return f"X{idx} {d} {g} {s} {b} {dev} nfin={nfin} l={l_nm:.1f}n mm={mm_flag}"


def build_fullchip_netlist_lines(spec: dict[str, Any], enable_mm: bool, add_wire_caps: bool) -> tuple[list[str], list[str]]:
    """Build monolithic 2-layer multi-VT SPICE netlist lines & active input node list."""
    pdk = spec["pdk"]
    lines: list[str] = []
    idx = 0

    # Layer 0 inverters
    for f in spec["l0_used_p"]:
        idx += 1
        lines.append(make_fet_line_vt(pdk, idx, f"xb0_{f}", f"x_{f}", "vdd", "vdd", True, spec["inv_vt_p"][0], *spec["l0_inv_p"], enable_mm))
        idx += 1
        lines.append(make_fet_line_vt(pdk, idx, f"xb0_{f}", f"x_{f}", "0", "0", False, spec["inv_vt_n"][0], *spec["l0_inv_n"], enable_mm))
        if add_wire_caps:
            lines.append(f"C_wi0_{f} xb0_{f} 0 {spec['c_wire_inv_f'][0]:.4e}")

    # Layer 0 crossbar neurons
    for nr in spec["l0_neurons"]:
        j = nr["j"]
        vtp, vtn = nr["vt_p"], nr["vt_n"]
        for f, w, l in nr["pmos"]:
            idx += 1
            lines.append(make_fet_line_vt(pdk, idx, f"h_{j}", f"xb0_{f}", "vdd", "vdd", True, vtp, w, l, enable_mm))
        for f, w, l in nr["nmos"]:
            idx += 1
            lines.append(make_fet_line_vt(pdk, idx, f"h_{j}", f"x_{f}", "0", "0", False, vtn, w, l, enable_mm))
        if nr["bp"]:
            idx += 1
            lines.append(make_fet_line_vt(pdk, idx, f"h_{j}", "0", "vdd", "vdd", True, vtp, *nr["bp"], enable_mm))
        if nr["bn"]:
            idx += 1
            lines.append(make_fet_line_vt(pdk, idx, f"h_{j}", "vdd", "0", "0", False, vtn, *nr["bn"], enable_mm))
        if add_wire_caps:
            lines.append(f"C_wo0_{j} h_{j} 0 {spec['c_wire_out_f'][0]:.4e}")

    # Layer 1 inverters
    for j in spec["l1_used_p"]:
        wp_lp, wn_ln = spec["l1_invs"][j]
        idx += 1
        lines.append(make_fet_line_vt(pdk, idx, f"hb_{j}", f"h_{j}", "vdd", "vdd", True, spec["inv_vt_p"][1], *wp_lp, enable_mm))
        idx += 1
        lines.append(make_fet_line_vt(pdk, idx, f"hb_{j}", f"h_{j}", "0", "0", False, spec["inv_vt_n"][1], *wn_ln, enable_mm))
        if add_wire_caps:
            lines.append(f"C_wi1_{j} hb_{j} 0 {spec['c_wire_inv_f'][1]:.4e}")

    # Layer 1 output neurons
    for nr in spec["l1_neurons"]:
        c = nr["c"]
        vtp, vtn = nr["vt_p"], nr["vt_n"]
        for j, w, l in nr["pmos"]:
            idx += 1
            lines.append(make_fet_line_vt(pdk, idx, f"vo_{c}", f"hb_{j}", "vdd", "vdd", True, vtp, w, l, enable_mm))
        for j, w, l in nr["nmos"]:
            idx += 1
            lines.append(make_fet_line_vt(pdk, idx, f"vo_{c}", f"h_{j}", "0", "0", False, vtn, w, l, enable_mm))
        if nr["bp"]:
            idx += 1
            lines.append(make_fet_line_vt(pdk, idx, f"vo_{c}", "0", "vdd", "vdd", True, vtp, *nr["bp"], enable_mm))
        if nr["bn"]:
            idx += 1
            lines.append(make_fet_line_vt(pdk, idx, f"vo_{c}", "vdd", "0", "0", False, vtn, *nr["bn"], enable_mm))
        if add_wire_caps:
            lines.append(f"C_wo1_{c} vo_{c} 0 {spec['c_wire_out_f'][1] + spec['out_load_cap_f']:.4e}")

    active_inputs = sorted(set(spec["l0_used_p"]) | set(spec["l0_used_n"]))
    return lines, [f"x_{f}" for f in active_inputs], active_inputs


def lib_line(pdk: str, corner: str, enable_mm: bool) -> str:
    if pdk == "sky130":
        mode = f"{corner}_mm" if enable_mm else corner
        return f".lib /foss/pdks/sky130A/libs.tech/ngspice/sky130.lib.spice {mode}"
    return f".lib /foss/pdks/asap7/libs.tech/ngspice/models/asap7.lib {corner}"


def run_dc_eval(
    spec: dict[str, Any], corner: str, temp_c: float, vdd: float,
    enable_mm: bool, seed: int, imgs: np.ndarray, labels: np.ndarray,
    work_dir: Path, tag: str,
) -> dict[str, Any]:
    pdk = spec["pdk"]
    work_dir.mkdir(parents=True, exist_ok=True)
    write_spiceinit(work_dir, pdk)
    fet_lines, src_names, active_f = build_fullchip_netlist_lines(spec, enable_mm=enable_mm, add_wire_caps=False)
    B = len(imgs)
    src_vals = imgs[:, active_f] * vdd

    v_init = [f"V_{n} {n} 0 {float(src_vals[0, i]):.6f}" for i, n in enumerate(src_names)]
    probes = " ".join([f"v(vo_{c})" for c in range(10)] + ["i(Vdd)"])
    ctrl = ["set filetype=ascii"]
    for k in range(B):
        if k > 0:
            diffs = np.where(np.abs(src_vals[k] - src_vals[k - 1]) > 1e-5)[0]
            for i in diffs:
                ctrl.append(f"alter @v_{src_names[i].lower()}[dc] = {float(src_vals[k, i]):.6f}")
        ctrl.append("op")
        ctrl.append(f"wrdata {tag}_op_{k}.txt {probes}")
        ctrl.append("destroy all")
    ctrl.append("quit")

    opts = f".options seed={seed} gmin=1e-11 srcsteps=5 itl1=150 reltol=3e-3 rshunt=1e10"
    if pdk == "sky130":
        opts += " gminsteps=0"
    cir = "\n".join([
        f"* Multi-VT DC {spec['name']} {tag} ({corner} {temp_c}C {vdd:.4f}V)",
        lib_line(pdk, corner, enable_mm),
        f".temp {temp_c:.2f}",
        opts,
        f"Vdd vdd 0 {vdd:.6f}",
        *v_init,
        *fet_lines,
        ".control", *ctrl, ".endc", ".end", "",
    ])
    fn = f"{tag}.cir"
    (work_dir / fn).write_text(cir)
    t0 = time.perf_counter()
    r = run_eda_cmd(f"ngspice -b {fn}", work_dir, timeout=900)
    if r.returncode != 0 or not (work_dir / f"{tag}_op_{B-1}.txt").exists():
        raise RuntimeError(f"DC failed {tag}: {(r.stderr + r.stdout)[-500:]}")

    vo = np.zeros((B, 10), dtype=np.float64)
    ivdd = np.zeros(B, dtype=np.float64)
    for k in range(B):
        p = work_dir / f"{tag}_op_{k}.txt"
        toks = p.read_text().split()
        vals = [float(toks[2 * j + 1]) for j in range(11)]
        vo[k] = vals[:10]
        ivdd[k] = abs(vals[10])
        p.unlink(missing_ok=True)
    acc = float((vo.argmax(axis=1) == labels).mean() * 100.0)
    p_mw = float(ivdd.mean() * vdd * 1e3)
    return {"tag": tag, "corner": corner, "temp_c": temp_c, "vdd": vdd, "acc": acc, "power_mW": p_mw, "wall_s": time.perf_counter() - t0}


def run_tran_pair(
    spec: dict[str, Any], corner: str, temp_c: float, vdd: float,
    enable_mm: bool, seed: int, img_a: np.ndarray, lbl_a: int, img_b: np.ndarray, lbl_b: int,
    work_dir: Path, tag: str,
) -> dict[str, Any]:
    """Full-chip transient step img_A -> img_B with wire caps; returns t95, E(t95), EDP, and accuracy."""
    pdk = spec["pdk"]
    work_dir.mkdir(parents=True, exist_ok=True)
    write_spiceinit(work_dir, pdk)
    fet_lines, src_names, active_f = build_fullchip_netlist_lines(spec, enable_mm=enable_mm, add_wire_caps=True)

    va = img_a[active_f] * vdd
    vb = img_b[active_f] * vdd
    t_step = 0.5e-9 if pdk == "sky130" else 0.05e-9
    t_rise = 0.05e-9 if pdk == "sky130" else 0.01e-9
    t_end = (45.0e-9 if corner == "ss" else 30.0e-9) if pdk == "sky130" else (4.0e-9 if corner == "ss" else 2.5e-9)
    t_dt = t_end / 400.0

    v_srcs = [
        f"V_{n} {n} 0 PWL(0 {va[i]:.6f} {t_step:.4e} {va[i]:.6f} {t_step+t_rise:.4e} {vb[i]:.6f} {t_end:.4e} {vb[i]:.6f})"
        for i, n in enumerate(src_names)
    ]
    probes = " ".join([f"v(vo_{c})" for c in range(10)] + ["i(Vdd)"])
    opts = f".options seed={seed} gmin=1e-11 srcsteps=5 itl1=150 reltol=3e-3 rshunt=1e10"
    if pdk == "sky130":
        opts += " gminsteps=0"
    cir = "\n".join([
        f"* Multi-VT Tran {spec['name']} {tag} ({corner} {temp_c}C {vdd:.4f}V)",
        lib_line(pdk, corner, enable_mm),
        f".temp {temp_c:.2f}",
        opts,
        f"Vdd vdd 0 {vdd:.6f}",
        *v_srcs,
        *fet_lines,
        ".control",
        "set filetype=ascii",
        f"tran {t_dt:.4e} {t_end:.4e}",
        f"wrdata {tag}_tr.txt {probes}",
        "quit",
        ".endc", ".end", "",
    ])
    fn = f"{tag}.cir"
    (work_dir / fn).write_text(cir)
    t0 = time.perf_counter()
    r = run_eda_cmd(f"ngspice -b {fn}", work_dir, timeout=900)
    out_txt = work_dir / f"{tag}_tr.txt"
    if r.returncode != 0 or not out_txt.exists():
        raise RuntimeError(f"Tran failed {tag}: {(r.stderr + r.stdout)[-500:]}")

    dat = np.loadtxt(out_txt)
    out_txt.unlink(missing_ok=True)
    tt = dat[:, 0]
    vo_t = np.column_stack([dat[:, 2 * c + 1] for c in range(10)])
    ivdd_t = np.abs(dat[:, 21])

    # Pre-step (A) and final settled (B) voltages
    idx_a = int(np.searchsorted(tt, t_step * 0.95))
    vo_a = vo_t[max(0, idx_a - 1)]
    vo_b = vo_t[-1]
    hit_a = int(vo_a.argmax() == lbl_a)
    hit_b = int(vo_b.argmax() == lbl_b)

    # Settling time t95: last time ANY output deviates > 5% of max output swing from final vo_b
    mask_post = tt >= t_step
    tt_p = tt[mask_post] - t_step
    vo_p = vo_t[mask_post]
    iv_p = ivdd_t[mask_post]

    max_swing = max(float(np.max(np.abs(vo_b - vo_a))), 0.05 * vdd)
    err_t = np.max(np.abs(vo_p - vo_b[None, :]), axis=1)
    unsettled = np.where(err_t > 0.05 * max_swing)[0]
    if len(unsettled) == 0:
        t95 = float(tt_p[0])
    elif unsettled[-1] + 1 < len(tt_p):
        t95 = float(tt_p[unsettled[-1] + 1])
    else:
        t95 = float(tt_p[-1])

    # Exact integrated energy E(t95) = int_{0}^{t95} Vdd * |I(Vdd)| dt
    in_win = tt_p <= max(t95, tt_p[1])
    e_t95 = float(np.trapezoid(iv_p[in_win] * vdd, tt_p[in_win]))
    p_dc_b = float(iv_p[-1] * vdd)
    return {
        "tag": tag, "corner": corner, "temp_c": temp_c, "vdd": vdd,
        "hit_a": hit_a, "hit_b": hit_b,
        "t95_ns": t95 * 1e9,
        "e_t95_pJ": e_t95 * 1e12,
        "edp_fJs": (e_t95 * 1e9) * (t95 * 1e9) * 1e-3,
        "p_dc_mW": p_dc_b * 1e3,
        "wall_s": time.perf_counter() - t0,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--n-dc-imgs", type=int, default=50)
    ap.add_argument("--n-tran-pairs", type=int, default=6)
    ap.add_argument("--n-mc-dies", type=int, default=10)
    ap.add_argument("--n-mc-imgs", type=int, default=20)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out-json", type=str, required=True)
    args = ap.parse_args()

    ckpt = Path(args.ckpt).resolve()
    spec = decode_multivt_ckpt(ckpt)
    pdk = spec["pdk"]
    vdd_nom = spec["vdd_nom"]
    d_mn = np.load(DEFAULT_MNIST)
    imgs_all = d_mn["x"].astype(np.float64)
    lbls_all = d_mn["y"].astype(np.int64)

    work_root = REPO_ROOT / "spice_verify" / f"multivt_spice_work_{spec['name']}"
    work_root.mkdir(parents=True, exist_ok=True)
    print(f"=== [SPICE SIGN-OFF] {spec['name']} ({pdk.upper()}@{vdd_nom:.2f}V, {spec['n_fets']:,} FETs, inv_vt={list(zip(spec['inv_vt_n'], spec['inv_vt_p']))}) ===", flush=True)

    # 1) Corner DC sweeps (TT, SS, FF; plus FS/SF on SKY130)
    corners_dc = [
        ("tt_27C", "tt", 27.0, vdd_nom),
        ("ss_125C_09v", "ss", 125.0, vdd_nom * 0.90),
        ("ff_m40C_11v", "ff", -40.0, vdd_nom * 1.10),
    ]
    if pdk == "sky130":
        corners_dc += [
            ("fs_m40C_09v", "fs", -40.0, vdd_nom * 0.90),
            ("sf_125C_09v", "sf", 125.0, vdd_nom * 0.90),
        ]

    dc_results = {}
    tran_tt_results = []
    tran_ss_results = []
    mc_results = []

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {}
        for cname, proc, tc, vdd_c in corners_dc:
            fut = ex.submit(
                run_dc_eval, spec, proc, tc, vdd_c, False, 1001,
                imgs_all[:args.n_dc_imgs], lbls_all[:args.n_dc_imgs],
                work_root / f"dc_{cname}", f"dc_{cname}",
            )
            futs[fut] = ("dc", cname)

        for k in range(args.n_tran_pairs):
            ia, ib = 2 * k, 2 * k + 1
            fut_tt = ex.submit(
                run_tran_pair, spec, "tt", 27.0, vdd_nom, False, 2000 + k,
                imgs_all[ia], int(lbls_all[ia]), imgs_all[ib], int(lbls_all[ib]),
                work_root / f"tr_tt_{k}", f"tr_tt_{k}",
            )
            futs[fut_tt] = ("tr_tt", k)
            fut_ss = ex.submit(
                run_tran_pair, spec, "ss", 125.0, vdd_nom * 0.90, False, 3000 + k,
                imgs_all[ia], int(lbls_all[ia]), imgs_all[ib], int(lbls_all[ib]),
                work_root / f"tr_ss_{k}", f"tr_ss_{k}",
            )
            futs[fut_ss] = ("tr_ss", k)

        rng = np.random.default_rng(8080)
        mc_procs = ["tt", "tt", "ss", "ff", "fs", "sf"] if pdk == "sky130" else ["tt", "tt", "ss", "ff"]
        for d_idx in range(args.n_mc_dies):
            pr = str(mc_procs[int(rng.integers(0, len(mc_procs)))])
            tc = float(rng.uniform(-40.0, 125.0))
            vm = float(rng.uniform(0.90, 1.10))
            fut_mc = ex.submit(
                run_dc_eval, spec, pr, tc, vdd_nom * vm, True, 4000 + d_idx,
                imgs_all[:args.n_mc_imgs], lbls_all[:args.n_mc_imgs],
                work_root / f"mc_{d_idx:02d}", f"mc_{d_idx:02d}",
            )
            futs[fut_mc] = ("mc", d_idx)

        for fut in as_completed(futs):
            kind, key = futs[fut]
            res = fut.result()
            if kind == "dc":
                dc_results[key] = res
                print(f"  [SPICE DC] {key:14s} | acc={res['acc']:6.2f}% | P={res['power_mW']:7.2f} mW ({res['wall_s']:.1f}s)", flush=True)
            elif kind == "tr_tt":
                tran_tt_results.append(res)
            elif kind == "tr_ss":
                tran_ss_results.append(res)
            elif kind == "mc":
                mc_results.append(res)

    def agg_tran(lst: list[dict]) -> dict[str, float]:
        hits = sum(r["hit_a"] + r["hit_b"] for r in lst)
        tot = 2 * len(lst)
        t95s = [r["t95_ns"] for r in lst]
        es = [r["e_t95_pJ"] for r in lst]
        edps = [r["edp_fJs"] for r in lst]
        ps = [r["p_dc_mW"] for r in lst]
        return {
            "n_digits": tot,
            "acc": hits / max(1, tot) * 100.0,
            "t95_mean_ns": float(np.mean(t95s)),
            "t95_max_ns": float(np.max(t95s)),
            "e_t95_mean_pJ": float(np.mean(es)),
            "edp_mean_fJs": float(np.mean(edps)),
            "p_dc_mean_mW": float(np.mean(ps)),
        }

    tr_tt_agg = agg_tran(tran_tt_results)
    tr_ss_agg = agg_tran(tran_ss_results)
    mc_accs = [r["acc"] for r in mc_results]
    mc_ps = [r["power_mW"] for r in mc_results]
    mc_agg = {
        "n_dies": len(mc_results), "n_imgs_per_die": args.n_mc_imgs,
        "mean_acc": float(np.mean(mc_accs)) if mc_accs else 0.0,
        "min_acc": float(np.min(mc_accs)) if mc_accs else 0.0,
        "mean_power_mW": float(np.mean(mc_ps)) if mc_ps else 0.0,
    }
    print(f"  [SPICE TRAN TT] acc={tr_tt_agg['acc']:.1f}% | t95={tr_tt_agg['t95_mean_ns']:.3f}ns (max={tr_tt_agg['t95_max_ns']:.3f}ns) | E={tr_tt_agg['e_t95_mean_pJ']:.2f}pJ | EDP={tr_tt_agg['edp_mean_fJs']:.6f} fJ*s | P={tr_tt_agg['p_dc_mean_mW']:.2f}mW", flush=True)
    print(f"  [SPICE TRAN SS] acc={tr_ss_agg['acc']:.1f}% | t95={tr_ss_agg['t95_mean_ns']:.3f}ns (max={tr_ss_agg['t95_max_ns']:.3f}ns) | E={tr_ss_agg['e_t95_mean_pJ']:.2f}pJ | EDP={tr_ss_agg['edp_mean_fJs']:.6f} fJ*s | P={tr_ss_agg['p_dc_mean_mW']:.2f}mW", flush=True)
    print(f"  [SPICE MC  PVT] {mc_agg['n_dies']} dies x {mc_agg['n_imgs_per_die']} imgs | mean_acc={mc_agg['mean_acc']:.2f}% (min={mc_agg['min_acc']:.2f}%) | mean_P={mc_agg['mean_power_mW']:.2f}mW", flush=True)

    out = {
        "name": spec["name"], "pdk": pdk, "vdd_nom": vdd_nom, "n_fets": spec["n_fets"],
        "inv_vt_n": spec["inv_vt_n"], "inv_vt_p": spec["inv_vt_p"],
        "dc_corners": dc_results,
        "tran_tt": tr_tt_agg,
        "tran_ss": tr_ss_agg,
        "mc_pvt": mc_agg,
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(out, indent=2))
    print(f"  [SAVED] {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
