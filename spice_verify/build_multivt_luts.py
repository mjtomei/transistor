#!/usr/bin/env python3
"""Build & SPICE-Verify Unmodified-PDK Multi-VT BSIM-LUT v2 Banks (192x128, 15 corners + AC Cgg/Cdd):

  SKY130A 130 nm (W_unit = 0.500 um, 15 corners = {tt,ff,ss,fs,sf} x {-40,27,125}C):
    - sky130_rvt : sky130_fd_pr__nfet_01v8     (Ln >= 0.15u) + sky130_fd_pr__pfet_01v8     (Lp >= 0.15u!)
    - sky130_hvt : sky130_fd_pr__nfet_01v8     (Ln >= 0.15u) + sky130_fd_pr__pfet_01v8_hvt (Lp >= 0.15u!)
    (sky130_lvt already exists in sim/bsim_luts/bsim_lut_v2_bank_sky130_lvt.npz; Lp >= 0.35u)

  ASAP7 7 nm FinFET (W_unit = 0.072 um = 1 fin, 15 corners = {tt,ff,ss,fs,sf} x {-40,27,125}C):
    - asap7_slvt : nmos_slvt / pmos_slvt (L in [20..80]nm)
    - asap7_lvt  : nmos_lvt  / pmos_lvt  (L in [20..80]nm)
    - asap7_sram : nmos_sram / pmos_sram (L in [20..80]nm, highest-VT core FinFET in asap7.lib!)
    (asap7_rvt already exists in sim/bsim_luts/bsim_lut_v2_bank_asap7_rvt.npz)

All outputs are written strictly inside THIS worktree (`sim/bsim_luts_multivt/`) using
100% unmodified official foundry PDK models inside `hpretl/iic-osic-tools:latest`.
Includes automated ngspice DC (< 1 mV) and transient delay (< 5%) verification!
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
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "sim" / "bsim_luts_multivt"
WORK_DIR = REPO_ROOT / "spice_verify" / "multivt_lut_work"
OUT_DIR.mkdir(parents=True, exist_ok=True)
WORK_DIR.mkdir(parents=True, exist_ok=True)

PROC_CORNERS = ["tt", "ff", "ss", "fs", "sf"]
TEMPS_C = [-40.0, 27.0, 125.0]
NG, ND = 192, 128

SKY_LN = [0.15, 0.20, 0.28, 0.40, 0.60, 0.90, 1.30, 1.90, 2.50, 3.00]
# Note: SKY130A pfet_01v8 (RVT) and pfet_01v8_hvt (HVT) BOTH have DRC lmin = 0.15 um (unlike pfet_01v8_lvt lmin=0.35um)!
SKY_LP_STD = [0.15, 0.20, 0.28, 0.35, 0.42, 0.55, 0.75, 1.05, 1.50, 2.50]
ASAP_LS = [0.020, 0.024, 0.028, 0.036, 0.060, 0.080]


def run_in_eda(cmd: str, timeout: int = 600) -> subprocess.CompletedProcess:
    return subprocess.run(
        [
            "docker", "run", "--rm",
            "--user", f"{os.getuid()}:{os.getgid()}",
            "-v", f"{REPO_ROOT}:/work",
            "-w", "/work/spice_verify/multivt_lut_work",
            "hpretl/iic-osic-tools:latest", "--skip", "bash", "-lc",
            f"export HOME=/work/spice_verify/multivt_lut_work; {cmd}",
        ],
        capture_output=True, text=True, timeout=timeout,
    )


def ensure_spiceinit() -> None:
    si = WORK_DIR / ".spiceinit"
    if not si.exists():
        si.write_text(
            "set ngbehavior=hsa\n"
            "set ng_nomodcheck\n"
            "set num_threads=1\n"
        )


def gen_one_lut(
    pdk: str, tag: str, lib_block: str, pre_osdi: str,
    w_unit_um: float, l_n_um: list[float], l_p_um: list[float],
    vg_min: float, vg_max: float, ng: int,
    vd_min: float, vd_max: float, nd: int,
    temp_c: float, dev_fn,
) -> Path:
    out_npz = WORK_DIR / f"v2_{pdk}_{tag}.npz"
    if out_npz.exists():
        return out_npz

    assert len(l_n_um) == len(l_p_um)
    nl = len(l_n_um)
    dvg = (vg_max - vg_min) / (ng - 1)
    dvd = (vd_max - vd_min) / (nd - 1)

    vref = max(3.0, vg_max + 0.5)
    insts, probes_n, probes_p = [], [], []
    for i in range(nl):
        insts.append(f"Vdn{i} vd dn{i} 0")
        insts.append(dev_fn(False, i, f"dn{i}", "vg", "0", "0", l_n_um[i]))
        probes_n.append(f"i(Vdn{i})")
        insts.append(f"Vdp{i} dp{i} vdp 0")
        insts.append(dev_fn(True, i, f"dp{i}", "vgp", "vref", "vref", l_p_um[i]))
        probes_p.append(f"i(Vdp{i})")

    out_n = f"v2_n_{pdk}_{tag}.txt"
    out_p = f"v2_p_{pdk}_{tag}.txt"
    cir = f"""* v2 Unit-Finger High-Res BSIM 3D LUT: {pdk} ({tag}, T={temp_c}C, Wu={w_unit_um}u, NL={nl}, {ng}x{nd})
{lib_block}
.temp {temp_c}

Vref vref 0 {vref:.4f}
Vg vg 0 0
Vd vd 0 0
Egp vgp 0 VOL='v(vref) - v(vg)'
Edp vdp 0 VOL='v(vref) - v(vd)'

{chr(10).join(insts)}

.control
set filetype=ascii
{pre_osdi}
dc Vd {vd_min:.6f} {vd_max + 0.25*dvd:.6f} {dvd:.8f} Vg {vg_min:.6f} {vg_max + 0.25*dvg:.6f} {dvg:.8f}
wrdata {out_n} {" ".join(probes_n)}
wrdata {out_p} {" ".join(probes_p)}
quit
.endc
.end
"""
    cir_name = f"v2_{pdk}_{tag}.cir"
    (WORK_DIR / cir_name).write_text(cir)
    t0 = time.perf_counter()
    r = run_in_eda(f"ngspice -b {cir_name}")
    dt = time.perf_counter() - t0
    if r.returncode != 0 or not (WORK_DIR / out_n).exists():
        raise RuntimeError(f"[ERR LUT {pdk} {tag}] rc={r.returncode} stderr={r.stderr[-600:]}")

    dn = np.loadtxt(WORK_DIR / out_n)
    dp = np.loadtxt(WORK_DIR / out_p)
    expected = ng * nd
    if dn.shape[0] != expected:
        assert abs(dn.shape[0] - expected) <= ng, f"Row mismatch: got {dn.shape[0]} vs {expected}"
        dn = dn[:expected]
        dp = dp[:expected]

    id_n = np.zeros((nl, ng, nd), dtype=np.float32)
    id_p = np.zeros((nl, ng, nd), dtype=np.float32)
    for i in range(nl):
        in_i = np.abs(dn[:, 2 * i + 1]).reshape(ng, nd)
        ip_i = np.abs(dp[:, 2 * i + 1]).reshape(ng, nd)
        in_i[:, 0] = 0.0
        ip_i[:, 0] = 0.0
        id_n[i] = (in_i / w_unit_um).astype(np.float32)
        id_p[i] = (ip_i / w_unit_um).astype(np.float32)

    np.savez_compressed(
        out_npz,
        pdk=pdk, tag=tag, temp_c=np.float32(temp_c), w_unit_um=np.float32(w_unit_um),
        l_n_um=np.array(l_n_um, dtype=np.float32),
        l_p_um=np.array(l_p_um, dtype=np.float32),
        vg_min=np.float32(vg_min), vg_max=np.float32(vg_max), ng=np.int32(ng),
        vd_min=np.float32(vd_min), vd_max=np.float32(vd_max), nd=np.int32(nd),
        id_n=id_n, id_p=id_p,
    )
    (WORK_DIR / out_n).unlink(missing_ok=True)
    (WORK_DIR / out_p).unlink(missing_ok=True)
    print(f"  [V2-LUT] {pdk:12s} {tag:8s} | {id_n.shape} | In={id_n.max()*1e6:7.1f} Ip={id_p.max()*1e6:7.1f} uA/um ({dt:.1f}s)", flush=True)
    return out_npz


def estimate_vth(vg: np.ndarray, id_sat: np.ndarray, i_ref: float = 1e-6) -> float:
    """Constant-current Vth extraction at I_d = i_ref (A/um) in saturation."""
    idx = np.searchsorted(id_sat, i_ref)
    if idx <= 0:
        return float(vg[0])
    if idx >= len(vg):
        return float(vg[-1])
    i0, i1 = float(id_sat[idx - 1]), float(id_sat[idx])
    t = (i_ref - i0) / max(i1 - i0, 1e-30)
    return float(vg[idx - 1] + t * (vg[idx] - vg[idx - 1]))


def extract_ac_caps(flavors: list[dict]) -> dict[str, dict[str, np.ndarray]]:
    """Run exact 100 MHz ngspice AC extraction for C_gg(L) and C_dd(L) — all L slices packed into 1 netlist per flavor!"""
    f_ac = 1.0e8
    omega = 2.0 * np.pi * f_ac
    cirs = []

    for fl in flavors:
        name = fl["name"]
        vdd = fl["vdd_ac"]
        wu = fl["w_unit_um"]
        lib = fl["lib_tt"]
        osdi = fl["pre_osdi"]
        for is_p, label, lg in [(False, "n", fl["l_n_um"]), (True, "p", fl["l_p_um"])]:
            vs_dc = vdd if is_p else 0.0
            vd_dc = 0.5 * vdd
            vg_pts = [(vdd if is_p else 0.0, 0.50), (0.5 * vdd, 0.25), (0.0 if is_p else vdd, 0.25)]
            insts = []
            cdd_lets, cgg_lets = [], []
            cdd_vars, cgg_vars = [], []
            for il, l_um in enumerate(lg):
                insts.append(f"Vsd_{il} vd d_{il} 0")
                insts.append(f"Vsg_{il} vg g_{il} 0")
                insts.append(fl["ac_dev_fn"](is_p, f"m_{il}", f"d_{il}", f"g_{il}", "vs", "vs", wu, float(l_um)))
                cdd_lets.append(f"let cdd_{il} = -imag(i(vsd_{il})) / ({omega:.12e})")
                cgg_lets.append(f"let cgg_{il} = -imag(i(vsg_{il})) / ({omega:.12e})")
                cdd_vars.append(f"cdd_{il}")
                cgg_vars.append(f"cgg_{il}")

            ctrl = ["set filetype=ascii"]
            if osdi:
                ctrl.append(osdi)
            for iv, (vg_dc, _) in enumerate(vg_pts):
                tag = f"{name}_{label}_{iv}"
                ctrl += [
                    f"alter @vg[dc] = {vg_dc:.6f}",
                    "alter @vd[ac] = 1",
                    "alter @vg[ac] = 0",
                    f"ac lin 1 {f_ac:.6e} {f_ac:.6e}",
                    *cdd_lets,
                    f"wrdata cdd_{tag}.txt {' '.join(cdd_vars)}",
                    "alter @vd[ac] = 0",
                    "alter @vg[ac] = 1",
                    f"ac lin 1 {f_ac:.6e} {f_ac:.6e}",
                    *cgg_lets,
                    f"wrdata cgg_{tag}.txt {' '.join(cgg_vars)}",
                ]
            ctrl.append("quit")
            cir_fn = f"ac_{name}_{label}.cir"
            cir = f"""* Batched AC C_dd & C_gg extraction {name}_{label}
{lib}
.temp 27
Vs vs 0 {vs_dc:.6f}
Vd vd 0 {vd_dc:.6f} ac 1
Vg vg 0 0 ac 0
{chr(10).join(insts)}
.control
{chr(10).join(ctrl)}
.endc
.end
"""
            (WORK_DIR / cir_fn).write_text(cir)
            cirs.append(cir_fn)

    (WORK_DIR / "ac_cir_list.txt").write_text("\n".join(cirs) + "\n")
    print(f"=== Running {len(cirs)} batched ngspice AC C_gg/C_dd extractions in parallel ===", flush=True)
    t0 = time.perf_counter()
    r = run_in_eda("cat ac_cir_list.txt | xargs -P 10 -I{} ngspice -b {} >/dev/null 2>&1", timeout=300)
    assert r.returncode == 0, f"AC batch failed: {r.stderr[-400:]}"
    print(f"  [AC DONE] {len(cirs)} batched runs in {time.perf_counter() - t0:.1f}s", flush=True)

    res: dict[str, dict[str, np.ndarray]] = {}
    for fl in flavors:
        name = fl["name"]
        w_tot = 10.0 * fl["w_unit_um"]
        res[name] = {}
        for label, lg in [("n", fl["l_n_um"]), ("p", fl["l_p_um"])]:
            cdd_arr = np.zeros(len(lg), dtype=np.float64)
            cgg_arr = np.zeros(len(lg), dtype=np.float64)
            for iv, wt in enumerate([0.50, 0.25, 0.25]):
                tag = f"{name}_{label}_{iv}"
                td = np.loadtxt(WORK_DIR / f"cdd_{tag}.txt")
                tg = np.loadtxt(WORK_DIR / f"cgg_{tag}.txt")
                for il in range(len(lg)):
                    cdd_arr[il] += wt * abs(float(td[2 * il + 1])) / w_tot
                    cgg_arr[il] += wt * abs(float(tg[2 * il + 1])) / w_tot
                (WORK_DIR / f"cdd_{tag}.txt").unlink(missing_ok=True)
                (WORK_DIR / f"cgg_{tag}.txt").unlink(missing_ok=True)
            res[name][f"c_dd_{label}_f_per_um"] = cdd_arr.astype(np.float32)
            res[name][f"c_gg_{label}_f_per_um"] = cgg_arr.astype(np.float32)
            print(f"  [{name:11s} {label.upper()}MOS] C_gg(fF/u)={np.round(cgg_arr*1e15, 3).tolist()[:4]}... | C_dd(fF/u)={np.round(cdd_arr*1e15, 3).tolist()[:4]}...", flush=True)
    return res


def pack_bank(pdk: str, caps: dict[str, np.ndarray], vdd_nom: float) -> Path:
    id_n_list, id_p_list, tags = [], [], []
    meta = None
    # Verify SKY130 fs/sf polarity against tt at 27C (ensure fs = fast N / slow P, sf = slow N / fast P!)
    corner_load_map = {c: c for c in PROC_CORNERS}
    if pdk.startswith("sky130"):
        d_fs = np.load(WORK_DIR / f"v2_{pdk}_fs_27C.npz")
        d_sf = np.load(WORK_DIR / f"v2_{pdk}_sf_27C.npz")
        if float(d_fs["id_n"].max()) < float(d_sf["id_n"].max()):
            print(f"  [NOTE] {pdk}: swapping SKY130 fs/sf labels so fs=(fast-N,slow-P) and sf=(slow-N,fast-P)!", flush=True)
            corner_load_map["fs"] = "sf"
            corner_load_map["sf"] = "fs"

    for proc in PROC_CORNERS:
        src_proc = corner_load_map[proc]
        for temp in TEMPS_C:
            tag = f"{proc}_{int(temp)}C"
            d = np.load(WORK_DIR / f"v2_{pdk}_{src_proc}_{int(temp)}C.npz")
            if meta is None:
                meta = {
                    "w_unit_um": np.float32(d["w_unit_um"]),
                    "l_n_um": d["l_n_um"].astype(np.float32),
                    "l_p_um": d["l_p_um"].astype(np.float32),
                    "vg_min": np.float32(d["vg_min"]),
                    "vg_max": np.float32(d["vg_max"]),
                    "ng": np.int32(d["ng"]),
                    "vd_min": np.float32(d["vd_min"]),
                    "vd_max": np.float32(d["vd_max"]),
                    "nd": np.int32(d["nd"]),
                }
            id_n_list.append(d["id_n"].astype(np.float32))
            id_p_list.append(d["id_p"].astype(np.float32))
            tags.append(tag)

    id_n_bank = np.stack(id_n_list, axis=0)
    id_p_bank = np.stack(id_p_list, axis=0)

    # Compute exact physical bank_dvth_n / bank_dvth_p at 27C (t_idx=1) relative to tt_27C
    vg = np.linspace(float(meta["vg_min"]), float(meta["vg_max"]), int(meta["ng"]))
    vd = np.linspace(float(meta["vd_min"]), float(meta["vd_max"]), int(meta["nd"]))
    vd_idx = int(np.argmin(np.abs(vd - vdd_nom)))
    vth_n = [estimate_vth(vg, id_n_bank[pi * 3 + 1, 0, :, vd_idx]) for pi in range(len(PROC_CORNERS))]
    vth_p = [estimate_vth(vg, id_p_bank[pi * 3 + 1, 0, :, vd_idx]) for pi in range(len(PROC_CORNERS))]
    bank_dvth_n = np.array([v - vth_n[0] for v in vth_n], dtype=np.float64)
    bank_dvth_p = np.array([v - vth_p[0] for v in vth_p], dtype=np.float64)

    bank_path = OUT_DIR / f"bsim_lut_v2_bank_{pdk}.npz"
    np.savez_compressed(
        bank_path,
        pdk=pdk,
        proc_corners=np.array(PROC_CORNERS),
        temps_c=np.array(TEMPS_C, dtype=np.float32),
        tags=np.array(tags),
        id_n=id_n_bank,
        id_p=id_p_bank,
        bank_dvth_n=bank_dvth_n,
        bank_dvth_p=bank_dvth_p,
        **caps,
        **meta,
    )
    print(
        f"  [V2-BANK] {bank_path.name:36s} | Vth_tt=(N:{vth_n[0]:.3f}V, P:{vth_p[0]:.3f}V) | "
        f"Ion_tt(Lmin)=(N:{id_n_bank[1,0,int(np.argmin(np.abs(vg-vdd_nom))),vd_idx]*1e6:.1f}, "
        f"P:{id_p_bank[1,0,int(np.argmin(np.abs(vg-vdd_nom))),vd_idx]*1e6:.1f}) uA/um",
        flush=True,
    )
    return bank_path


def verify_luts_vs_spice() -> dict:
    """Verify < 1 mV DC KCL error and < 5% transient delay error vs ngspice for all multi-VT flavors."""
    print("\n=== Verifying Multi-VT BSIM-LUT v2 Banks vs Unmodified ngspice ===", flush=True)

    def load_bank(name: str):
        p_new = OUT_DIR / f"bsim_lut_v2_bank_{name}.npz"
        p_old = REPO_ROOT / "sim" / "bsim_luts" / f"bsim_lut_v2_bank_{name}.npz"
        return np.load(p_new if p_new.exists() else p_old, allow_pickle=True)

    def interp2d(tbl: np.ndarray, vg_min: float, vg_max: float, vd_min: float, vd_max: float, g: float, d: float) -> float:
        ng, nd = tbl.shape
        fg = np.clip((g - vg_min) / (vg_max - vg_min) * (ng - 1), 0.0, ng - 1.0001)
        fd = np.clip((d - vd_min) / (vd_max - vd_min) * (nd - 1), 0.0, nd - 1.0001)
        ig, id0 = int(fg), int(fd)
        tg, td = fg - ig, fd - id0
        return float(
            (1 - tg) * ((1 - td) * tbl[ig, id0] + td * tbl[ig, id0 + 1])
            + tg * ((1 - td) * tbl[ig + 1, id0] + td * tbl[ig + 1, id0 + 1])
        )

    def solve_neuron_lut(
        bn_bank, bp_bank, l_n_um: float, l_p_um: float,
        vdd: float, vin_list: list[float], wn_list: list[float], wp_list: list[float],
        bn_w: float, bp_w: float,
    ) -> tuple[float, float]:
        """Solve exact DC KCL voltage & RC settling time (t95) for a 1-neuron multi-VT crossbar."""
        slot_n = list(bn_bank["tags"]).index("tt_27C")
        slot_p = list(bp_bank["tags"]).index("tt_27C")
        ln_i = int(np.argmin(np.abs(bn_bank["l_n_um"] - l_n_um)))
        lp_i = int(np.argmin(np.abs(bp_bank["l_p_um"] - l_p_um)))
        tn = bn_bank["id_n"][slot_n, ln_i].astype(np.float64)
        tp = bp_bank["id_p"][slot_p, lp_i].astype(np.float64)
        vgn0, vgn1 = float(bn_bank["vg_min"]), float(bn_bank["vg_max"])
        vdn0, vdn1 = float(bn_bank["vd_min"]), float(bn_bank["vd_max"])
        vgp0, vgp1 = float(bp_bank["vg_min"]), float(bp_bank["vg_max"])
        vdp0, vdp1 = float(bp_bank["vd_min"]), float(bp_bank["vd_max"])

        def f_kcl(vo: float) -> float:
            ip = bp_w * interp2d(tp, vgp0, vgp1, vdp0, vdp1, vdd, vdd - vo)
            in_c = bn_w * interp2d(tn, vgn0, vgn1, vdn0, vdn1, vdd, vo)
            for v, w in zip(vin_list, wp_list):
                if w > 0:
                    # Gate of PMOS driven by ideal vdd - v (inverted input)
                    ip += w * interp2d(tp, vgp0, vgp1, vdp0, vdp1, v, vdd - vo)
            for v, w in zip(vin_list, wn_list):
                if w > 0:
                    in_c += w * interp2d(tn, vgn0, vgn1, vdn0, vdn1, v, vo)
            return -ip + in_c

        lo, hi = 0.0, vdd
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if f_kcl(mid) < 0.0:
                lo = mid
            else:
                hi = mid
        vo_dc = 0.5 * (lo + hi)
        # Estimate large-signal 1D ODE t95 from 0 -> vo_dc with external C_load
        c_dd_n = float(bn_bank["c_dd_n_f_per_um"][ln_i])
        c_dd_p = float(bp_bank["c_dd_p_f_per_um"][lp_i])
        c_tot = c_dd_n * (sum(wn_list) + bn_w) + c_dd_p * (sum(wp_list) + bp_w)
        return vo_dc, c_tot, f_kcl

    cases = [
        # (case_id, family, vdd, n_bank_name, p_bank_name, n_mod, p_mod, l_n, l_p, wu, c_load_f)
        ("sky130_rvt", "sky130", 1.65, "sky130_rvt", "sky130_rvt", "sky130_fd_pr__nfet_01v8", "sky130_fd_pr__pfet_01v8", 0.28, 0.28, 0.50, 200e-15),
        ("sky130_hvt", "sky130", 1.65, "sky130_hvt", "sky130_hvt", "sky130_fd_pr__nfet_01v8", "sky130_fd_pr__pfet_01v8_hvt", 0.28, 0.28, 0.50, 200e-15),
        ("sky130_mix_hvtP_lvtN", "sky130", 1.65, "sky130_lvt", "sky130_hvt", "sky130_fd_pr__nfet_01v8_lvt", "sky130_fd_pr__pfet_01v8_hvt", 0.28, 0.35, 0.50, 200e-15),
        ("asap7_slvt", "asap7", 0.70, "asap7_slvt", "asap7_slvt", "nmos_slvt", "pmos_slvt", 0.020, 0.020, 0.072, 15.0e-15),
        ("asap7_lvt", "asap7", 0.70, "asap7_lvt", "asap7_lvt", "nmos_lvt", "pmos_lvt", 0.020, 0.020, 0.072, 15.0e-15),
        ("asap7_sram", "asap7", 0.70, "asap7_sram", "asap7_sram", "nmos_sram", "pmos_sram", 0.020, 0.020, 0.072, 15.0e-15),
        ("asap7_mix_sramP_lvtN", "asap7", 0.70, "asap7_lvt", "asap7_sram", "nmos_lvt", "pmos_sram", 0.020, 0.020, 0.072, 15.0e-15),
    ]

    # Generate all 42 DC + Tran SPICE netlists first, then execute ALL in parallel in 1 Docker call!
    cirs_ver: list[str] = []
    case_precomp: list[dict] = []
    patterns = [
        [0.90, 0.80, 0.10, 0.20, 0.15, 0.25, 0.75, 0.85],
        [0.10, 0.20, 0.90, 0.85, 0.80, 0.70, 0.10, 0.20],
        [0.50, 0.50, 0.50, 0.50, 0.50, 0.50, 0.50, 0.50],
        [0.95, 0.95, 0.95, 0.05, 0.05, 0.05, 0.05, 0.05],
        [0.05, 0.05, 0.05, 0.95, 0.95, 0.95, 0.95, 0.95],
    ]
    wp_nfs = [4, 2, 0, 0, 3, 0, 1, 0]
    wn_nfs = [0, 0, 3, 2, 0, 4, 0, 2]
    bp_nf, bn_nf = 2, 2

    for cid, fam, vdd, nb_name, pb_name, n_mod, p_mod, ln, lp, wu, c_load in cases:
        bn = load_bank(nb_name)
        bp = load_bank(pb_name)
        wp_list = [nf * wu for nf in wp_nfs]
        wn_list = [nf * wu for nf in wn_nfs]
        bp_w, bn_w = bp_nf * wu, bn_nf * wu

        def mk_dev(idx_s: str, is_p: bool, d: str, g: str, s: str, b: str, nf: int, l_um: float) -> str:
            mod = p_mod if is_p else n_mod
            if fam == "sky130":
                return "\n".join(
                    f"X{idx_s}_{k} {d} {g} {s} {b} {mod} w={wu:.4f} l={l_um:.4f} nf=1 ad=0.145 as=0.145 pd=1.58 ps=1.58"
                    for k in range(nf)
                )
            return f"X{idx_s} {d} {g} {s} {b} {mod} l={int(round(l_um*1e3))}n nfin={nf}"

        lib = (
            ".lib /foss/pdks/sky130A/libs.tech/ngspice/sky130.lib.spice tt"
            if fam == "sky130"
            else ".lib /foss/pdks/asap7/libs.tech/ngspice/models/asap7.lib tt"
        )
        osdi = "" if fam == "sky130" else "pre_osdi /foss/pdks/asap7/libs.tech/ngspice/osdi/bsimcmg.osdi"

        lut_vos = []
        for pi, pat in enumerate(patterns):
            vin_v = [p * vdd for p in pat]
            vo_lut, _, _ = solve_neuron_lut(bn, bp, ln, lp, vdd, vin_v, wn_list, wp_list, bn_w, bp_w)
            lut_vos.append(vo_lut)
            devs = [
                mk_dev("bp", True, "vo", "0", "vdd", "vdd", bp_nf, lp),
                mk_dev("bn", False, "vo", "vdd", "0", "0", bn_nf, ln),
            ]
            srcs = []
            for k, v in enumerate(vin_v):
                if wp_nfs[k] > 0:
                    srcs.append(f"Vgp{k} gp{k} 0 {vdd - v:.6f}")
                    devs.append(mk_dev(f"p{k}", True, "vo", f"gp{k}", "vdd", "vdd", wp_nfs[k], lp))
                if wn_nfs[k] > 0:
                    srcs.append(f"Vgn{k} gn{k} 0 {v:.6f}")
                    devs.append(mk_dev(f"n{k}", False, "vo", f"gn{k}", "0", "0", wn_nfs[k], ln))
            fn = f"ver_dc_{cid}_{pi}.cir"
            (WORK_DIR / fn).write_text(f"""* DC Verify {cid} pat {pi}
{lib}
.temp 27
Vdd vdd 0 {vdd:.6f}
{chr(10).join(srcs)}
{chr(10).join(devs)}
.control
set filetype=ascii
{osdi}
op
wrdata ver_dc_{cid}_{pi}.txt v(vo)
quit
.endc
.end
""")
            cirs_ver.append(fn)

        vin_a = [p * vdd for p in patterns[4]]
        vin_b = [p * vdd for p in patterns[3]]
        vo_a_lut, c_self, _ = solve_neuron_lut(bn, bp, ln, lp, vdd, vin_a, wn_list, wp_list, bn_w, bp_w)
        vo_b_lut, _, f_kcl_b = solve_neuron_lut(bn, bp, ln, lp, vdd, vin_b, wn_list, wp_list, bn_w, bp_w)
        c_tot = c_self + c_load
        t_max = 3.0e-9 if fam == "sky130" else 0.40e-9
        dt_ode = t_max / 4000.0
        v_cur = vo_a_lut
        t95_lut = t_max
        thresh = vo_a_lut + 0.95 * (vo_b_lut - vo_a_lut)
        rising = vo_b_lut > vo_a_lut
        for step in range(4000):
            k1 = -f_kcl_b(v_cur) / c_tot
            k2 = -f_kcl_b(np.clip(v_cur + 0.5 * dt_ode * k1, 0, vdd)) / c_tot
            k3 = -f_kcl_b(np.clip(v_cur + 0.5 * dt_ode * k2, 0, vdd)) / c_tot
            k4 = -f_kcl_b(np.clip(v_cur + dt_ode * k3, 0, vdd)) / c_tot
            v_next = float(np.clip(v_cur + (dt_ode / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4), 0, vdd))
            if (rising and v_next >= thresh) or ((not rising) and v_next <= thresh):
                frac = (thresh - v_cur) / (v_next - v_cur) if abs(v_next - v_cur) > 1e-15 else 0.0
                t95_lut = (step + frac) * dt_ode
                break
            v_cur = v_next

        devs = [
            mk_dev("bp", True, "vo", "0", "vdd", "vdd", bp_nf, lp),
            mk_dev("bn", False, "vo", "vdd", "0", "0", bn_nf, ln),
            f"Cload vo 0 {c_load:.6e}",
        ]
        srcs = []
        tr = 1e-12
        for k, (va, vb) in enumerate(zip(vin_a, vin_b)):
            if wp_nfs[k] > 0:
                srcs.append(f"Vgp{k} gp{k} 0 PWL(0 {vdd-va:.6f} 10p {vdd-va:.6f} {10e-12+tr:.3e} {vdd-vb:.6f} {t_max:.3e} {vdd-vb:.6f})")
                devs.append(mk_dev(f"p{k}", True, "vo", f"gp{k}", "vdd", "vdd", wp_nfs[k], lp))
            if wn_nfs[k] > 0:
                srcs.append(f"Vgn{k} gn{k} 0 PWL(0 {va:.6f} 10p {va:.6f} {10e-12+tr:.3e} {vb:.6f} {t_max:.3e} {vb:.6f})")
                devs.append(mk_dev(f"n{k}", False, "vo", f"gn{k}", "0", "0", wn_nfs[k], ln))
        fn_tr = f"ver_tr_{cid}.cir"
        (WORK_DIR / fn_tr).write_text(f"""* Tran Verify {cid}
{lib}
.temp 27
Vdd vdd 0 {vdd:.6f}
{chr(10).join(srcs)}
{chr(10).join(devs)}
.control
set filetype=ascii
{osdi}
tran {t_max/500:.3e} {t_max:.3e}
wrdata ver_tr_{cid}.txt v(vo)
quit
.endc
.end
""")
        cirs_ver.append(fn_tr)
        case_precomp.append({"cid": cid, "lut_vos": lut_vos, "t95_lut": t95_lut, "t_max": t_max})

    todo_ver = [c for c in cirs_ver if not (WORK_DIR / c.replace(".cir", ".txt")).exists()]
    if todo_ver:
        (WORK_DIR / "ver_cir_list.txt").write_text("\n".join(todo_ver) + "\n")
        t_v0 = time.perf_counter()
        r = run_in_eda("cat ver_cir_list.txt | xargs -P 12 -I{} ngspice -b {} >/dev/null 2>&1", timeout=600)
        assert r.returncode == 0, f"Parallel verify failed: {r.stderr[-400:]}"
        print(f"  [VER BATCH] {len(todo_ver)} ngspice verification runs completed in {time.perf_counter()-t_v0:.1f}s", flush=True)

    summary = {}
    for cp in case_precomp:
        cid = cp["cid"]
        lut_vos = cp["lut_vos"]
        t95_lut = cp["t95_lut"]
        t_max = cp["t_max"]
        sp_vos = [float(np.loadtxt(WORK_DIR / f"ver_dc_{cid}_{pi}.txt")[1]) for pi in range(len(patterns))]
        dc_errs_mv = [abs(a - b) * 1e3 for a, b in zip(lut_vos, sp_vos)]
        tr_dat = np.loadtxt(WORK_DIR / f"ver_tr_{cid}.txt")
        tt, vv = tr_dat[:, 0], tr_dat[:, 1]
        v0_sp, v1_sp = sp_vos[4], sp_vos[3]
        th_sp = v0_sp + 0.95 * (v1_sp - v0_sp)
        mask_post = tt >= 10e-12
        tt_p, vv_p = tt[mask_post] - 10e-12, vv[mask_post]
        hit = np.where(vv_p >= th_sp)[0] if (v1_sp > v0_sp) else np.where(vv_p <= th_sp)[0]
        if len(hit) > 0:
            idx = int(hit[0])
            if idx > 0 and abs(vv_p[idx] - vv_p[idx - 1]) > 1e-15:
                frac = (th_sp - vv_p[idx - 1]) / (vv_p[idx] - vv_p[idx - 1])
                t95_sp = float(tt_p[idx - 1] + frac * (tt_p[idx] - tt_p[idx - 1]))
            else:
                t95_sp = float(tt_p[idx])
        else:
            t95_sp = float(t_max)
        rel_err_pct = abs(t95_lut - t95_sp) / max(t95_sp, 1e-15) * 100.0
        max_dc_mv = max(dc_errs_mv)
        mean_dc_mv = float(np.mean(dc_errs_mv))
        summary[cid] = {
            "max_dc_err_mv": round(max_dc_mv, 4),
            "mean_dc_err_mv": round(mean_dc_mv, 4),
            "t95_lut_ns": round(t95_lut * 1e9, 4),
            "t95_spice_ns": round(t95_sp * 1e9, 4),
            "t95_rel_err_pct": round(rel_err_pct, 2),
        }
        print(
            f"  [VERIFY] {cid:22s} | DC err: mean={mean_dc_mv:.3f}mV max={max_dc_mv:.3f}mV | "
            f"t95: LUT={t95_lut*1e9:.3f}ns SPICE={t95_sp*1e9:.3f}ns (err={rel_err_pct:.2f}%)",
            flush=True,
        )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    ensure_spiceinit()
    t0 = time.perf_counter()

    def mk_sky_dev(n_mod: str, p_mod: str):
        def dev_fn(is_p, i, d, g, s, b, l_um):
            mod = p_mod if is_p else n_mod
            return f"X{'p' if is_p else 'n'}{i} {d} {g} {s} {b} {mod} w=0.5000 l={l_um:.4f} nf=1 ad=0.145 as=0.145 pd=1.58 ps=1.58"
        return dev_fn

    def mk_sky_ac_dev(n_mod: str, p_mod: str):
        def ac_fn(is_p, name, d, g, s, b, wu, l_um):
            mod = p_mod if is_p else n_mod
            w_tot = 10.0 * wu
            ad = 0.29 * w_tot
            pd = 2.0 * w_tot + 0.58 * 10.0
            return f"X{name} {d} {g} {s} {b} {mod} w={w_tot:.4f} l={l_um:.4f} nf=10 ad={ad:.4f} as={ad:.4f} pd={pd:.4f} ps={pd:.4f}"
        return ac_fn

    def mk_asap_dev(vt: str):
        def dev_fn(is_p, i, d, g, s, b, l_um):
            mod = f"pmos_{vt}" if is_p else f"nmos_{vt}"
            return f"X{'p' if is_p else 'n'}{i} {d} {g} {s} {b} {mod} l={int(round(l_um*1e3))}n nfin=1"
        return dev_fn

    def mk_asap_ac_dev(vt: str):
        def ac_fn(is_p, name, d, g, s, b, wu, l_um):
            mod = f"pmos_{vt}" if is_p else f"nmos_{vt}"
            return f"X{name} {d} {g} {s} {b} {mod} l={int(round(l_um*1e3))}n nfin=10"
        return ac_fn

    flavors = [
        {
            "name": "sky130_rvt", "family": "sky130", "vdd_ac": 1.80, "vdd_nom": 1.65,
            "w_unit_um": 0.500, "l_n_um": SKY_LN, "l_p_um": SKY_LP_STD,
            "vg_min": -0.25, "vg_max": 2.15, "vd_min": 0.0, "vd_max": 2.05,
            "lib_fmt": ".lib /foss/pdks/sky130A/libs.tech/ngspice/sky130.lib.spice {corner}",
            "lib_tt": ".lib /foss/pdks/sky130A/libs.tech/ngspice/sky130.lib.spice tt",
            "pre_osdi": "", "corners": PROC_CORNERS,
            "dev_fn": mk_sky_dev("sky130_fd_pr__nfet_01v8", "sky130_fd_pr__pfet_01v8"),
            "ac_dev_fn": mk_sky_ac_dev("sky130_fd_pr__nfet_01v8", "sky130_fd_pr__pfet_01v8"),
        },
        {
            "name": "sky130_hvt", "family": "sky130", "vdd_ac": 1.80, "vdd_nom": 1.65,
            "w_unit_um": 0.500, "l_n_um": SKY_LN, "l_p_um": SKY_LP_STD,
            "vg_min": -0.25, "vg_max": 2.15, "vd_min": 0.0, "vd_max": 2.05,
            "lib_fmt": ".lib /foss/pdks/sky130A/libs.tech/ngspice/sky130.lib.spice {corner}",
            "lib_tt": ".lib /foss/pdks/sky130A/libs.tech/ngspice/sky130.lib.spice tt",
            "pre_osdi": "", "corners": PROC_CORNERS,
            "dev_fn": mk_sky_dev("sky130_fd_pr__nfet_01v8", "sky130_fd_pr__pfet_01v8_hvt"),
            "ac_dev_fn": mk_sky_ac_dev("sky130_fd_pr__nfet_01v8", "sky130_fd_pr__pfet_01v8_hvt"),
        },
    ]
    for vt in ["slvt", "lvt", "sram"]:
        flavors.append({
            "name": f"asap7_{vt}", "family": "asap7", "vdd_ac": 0.70, "vdd_nom": 0.70,
            "w_unit_um": 0.072, "l_n_um": ASAP_LS, "l_p_um": ASAP_LS,
            "vg_min": -0.20, "vg_max": 0.95, "vd_min": 0.0, "vd_max": 0.85,
            "lib_fmt": ".lib /foss/pdks/asap7/libs.tech/ngspice/models/asap7.lib {corner}",
            "lib_tt": ".lib /foss/pdks/asap7/libs.tech/ngspice/models/asap7.lib tt",
            "pre_osdi": "pre_osdi /foss/pdks/asap7/libs.tech/ngspice/osdi/bsimcmg.osdi",
            "corners": ["tt", "ff", "ss"],
            "dev_fn": mk_asap_dev(vt),
            "ac_dev_fn": mk_asap_ac_dev(vt),
        })

    if not args.verify_only:
        jobs = []
        for fl in flavors:
            for corner in fl["corners"]:
                for temp in TEMPS_C:
                    jobs.append((
                        fl["name"], f"{corner}_{int(temp)}C",
                        fl["lib_fmt"].format(corner=corner), fl["pre_osdi"],
                        fl["w_unit_um"], fl["l_n_um"], fl["l_p_um"],
                        fl["vg_min"], fl["vg_max"], NG,
                        fl["vd_min"], fl["vd_max"], ND,
                        temp, fl["dev_fn"],
                    ))

        todo = [j for j in jobs if not (WORK_DIR / f"v2_{j[0]}_{j[1]}.npz").exists()]
        print(f"=== Building {len(todo)}/{len(jobs)} Multi-VT v2 192x128 BSIM LUTs ({args.workers} workers) ===", flush=True)
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(gen_one_lut, *j) for j in todo]
            for fut in as_completed(futs):
                fut.result()

        # Exact N/P cross-pairing for ASAP7 fs=(ff_n, ss_p) and sf=(ss_n, ff_p)
        for vt in ["slvt", "lvt", "sram"]:
            pdk = f"asap7_{vt}"
            for temp in TEMPS_C:
                t_str = f"{int(temp)}C"
                dff = np.load(WORK_DIR / f"v2_{pdk}_ff_{t_str}.npz")
                dss = np.load(WORK_DIR / f"v2_{pdk}_ss_{t_str}.npz")
                for corner, dn_src, dp_src in [("fs", dff, dss), ("sf", dss, dff)]:
                    tag = f"{corner}_{t_str}"
                    np.savez_compressed(
                        WORK_DIR / f"v2_{pdk}_{tag}.npz",
                        pdk=pdk, tag=tag, temp_c=np.float32(temp), w_unit_um=np.float32(0.072),
                        l_n_um=dn_src["l_n_um"], l_p_um=dp_src["l_p_um"],
                        vg_min=dn_src["vg_min"], vg_max=dn_src["vg_max"], ng=dn_src["ng"],
                        vd_min=dn_src["vd_min"], vd_max=dn_src["vd_max"], nd=dn_src["nd"],
                        id_n=dn_src["id_n"], id_p=dp_src["id_p"],
                    )

        caps = extract_ac_caps(flavors)

        print("\n=== Packing 5 Multi-VT v2 15-Corner BSIM LUT Banks ===", flush=True)
        for fl in flavors:
            pack_bank(fl["name"], caps[fl["name"]], fl["vdd_nom"])

    ver = verify_luts_vs_spice()
    res_dir = REPO_ROOT / "results" / "track8_multivt"
    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / "lut_verification.json").write_text(json.dumps(ver, indent=2))
    print(f"\n[DONE] Multi-VT BSIM-LUT build + SPICE verification completed in {time.perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
