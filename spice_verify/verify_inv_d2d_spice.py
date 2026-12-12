#!/usr/bin/env python3
"""Exact real ngspice digit-to-digit transient t95 of the 2T input inverters (L0..L4) WITH their exact
real multi-channel fanout load (inv_load_cap + inv_wire_um Rw/Cw)!
Compares real ngspice INV t95 directly against GPU inv_grid_kernel tau!
"""
from __future__ import annotations

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

sys.path.insert(0, "/home/matt/transistor")
from sim.cuda_conv_sim import CudaConvNet
from sim.ekv import get_pdk
from run_sota_mnist import ARCH_ZOO

WDIR = Path("/home/matt/transistor/spice_verify/inv_d2d_work")
WDIR.mkdir(parents=True, exist_ok=True)
(WDIR / ".spiceinit").write_text(Path("/home/matt/transistor/spice_verify/lut_work_v2/.spiceinit").read_text())

CASES = [
    ("asap7_v070_ew30", "asap7", 0.70, "sim/bsim_luts/bsim_lut_v2_bank_asap7_rvt.npz", "results/runpod_wave17/w17_asap7_s1_v070_ew30_dw30.npz"),
    ("ptm65_ew04",      "ptm65", 1.15, "sim/bsim_luts/bsim_lut_v2_bank_ptm65.npz",     "results/runpod_wave17/w17_ptm65_s1_ew04_dw04.npz"),
    ("ptm65_ew65",      "ptm65", 1.15, "sim/bsim_luts/bsim_lut_v2_bank_ptm65.npz",     "results/runpod_wave17/w17_ptm65_s1_ew65_dw20.npz"),
    ("sky130_ew10",     "sky130", 1.65, "sim/bsim_luts/bsim_lut_v2_bank_sky130_lvt.npz","results/runpod_wave17/w17_sky130_s1_ew10_dw10.npz"),
    ("sky130_ew48",     "sky130", 1.65, "sim/bsim_luts/bsim_lut_v2_bank_sky130_lvt.npz","results/runpod_wave17/w17_sky130_s1_ew48_dw48.npz"),
]
LNAMES = ["Conv1", "Pool1", "Conv2", "Pool2", "Readout"]


def snap(w_raw: float, l_raw: float, wu: float, lg: np.ndarray) -> tuple[int, float]:
    return max(1, int(round(w_raw / wu))), float(lg[int(np.argmin(np.abs(lg - l_raw)))])


def dev_line(pdk: str, name: str, dr: str, ga: str, sr: str, bk: str, is_p: bool, nf: int, wu: float, lu: float) -> str:
    if pdk == "asap7":
        return f"X{name} {dr} {ga} {sr} {bk} {'pmos_rvt' if is_p else 'nmos_rvt'} l={int(round(lu*1e3))}n nfin={nf}"
    elif pdk == "ptm65":
        ad, pd = 0.20 * wu, 2.0 * wu + 0.40
        return f"M{name} {dr} {ga} {sr} {bk} {'pmos' if is_p else 'nmos'} w={wu:.4f}u l={lu:.4f}u ad={ad:.4f}p as={ad:.4f}p pd={pd:.4f}u ps={pd:.4f}u m={nf}"
    else:
        wt = nf * wu
        ad, pd = 0.29 * wt, 2.0 * wt + 0.58 * nf
        return f"X{name} {dr} {ga} {sr} {bk} {'sky130_fd_pr__pfet_01v8_lvt' if is_p else 'sky130_fd_pr__nfet_01v8_lvt'} w={wt:.4f} l={lu:.4f} nf={nf} ad={ad:.4f} as={ad:.4f} pd={pd:.4f} ps={pd:.4f}"


def pdk_hdr(pdk: str) -> tuple[str, str]:
    if pdk == "asap7":
        return ".lib /foss/pdks/asap7/libs.tech/ngspice/models/asap7.lib tt", "pre_osdi /foss/pdks/asap7/libs.tech/ngspice/osdi/bsimcmg.osdi"
    elif pdk == "ptm65":
        return ".include ../lut_work_v2/ptm65_tt.pm", ""
    return ".lib /foss/pdks/sky130A/libs.tech/ngspice/sky130.lib.spice tt", ""


def run_layer_invs(tag: str, pdk: str, vdd: float, tech, net: CudaConvNet, li: int, x_in_seq: np.ndarray, wu: float, ln_g: np.ndarray, lp_g: np.ndarray) -> dict:
    d = net.descs[li]
    w_all = np.exp(net.log_w.astype(np.float64))
    l_all = np.exp(net.log_l.astype(np.float64))
    n_seq, n_in = x_in_seq.shape
    hw_in = d.h_in * d.w_in

    # Pick 6 representative/worst-case active pixels in this layer:
    # 2 with largest mean swing, 2 with transitions landing nearest 0.5*Vdd (mid-rail!), 2 with max single swing
    sw = np.abs(np.diff(x_in_seq, axis=0))  # (10, n_in)
    active_px = np.where(sw.max(axis=0) > 0.08)[0]
    if len(active_px) == 0:
        active_px = np.array([0])
    # Score 1: largest mean swing
    s_mean = active_px[np.argsort(-sw[:, active_px].mean(axis=0))[:2]]
    # Score 2: lands closest to mid-rail (0.45..0.55) while swinging >= 0.15
    mid_dist = np.where(sw[:, active_px] > 0.15, np.abs(x_in_seq[1:, active_px] - 0.5), 9.9).min(axis=0)
    s_mid = active_px[np.argsort(mid_dist)[:2]]
    # Score 3: largest single-step swing
    s_max = active_px[np.argsort(-sw[:, active_px].max(axis=0))[:2]]
    chosen = list(dict.fromkeys(list(s_mean) + list(s_mid) + list(s_max)))

    t_slot = 5.0e-9 if pdk == "asap7" else (30.0e-9 if pdk == "ptm65" else 60.0e-9)
    t_dt = 0.01e-9 if pdk == "asap7" else (0.05e-9 if pdk == "ptm65" else 0.10e-9)
    t_rise = 0.05e-9
    lib, osdi = pdk_hdr(pdk)

    # Also test a synthetic rail-to-rail 0->Vdd->0 pulse on inv0 (so we see both real D2D and full-swing!)
    rw = max(1e-3, float(tech.r_wire_ohm_per_um * d.inv_wire_um))
    c_ext = max(1e-18, float(d.inv_load_cap + tech.c_wire_f_per_um * d.inv_wire_um))

    lines = [f"* INV D2D {tag} L{li}", lib, ".temp 27", f"Vvdd vdd 0 {vdd:.6f}"]
    probe_nodes = []
    for k, flat_i in enumerate(chosen):
        c = int(flat_i) // hw_in
        inv_p = d.inv_param_off + 2 * (c if d.inv_per_channel else int(flat_i))
        inv_n = inv_p + 1
        nf_p, lu_p = snap(float(w_all[inv_p]), float(l_all[inv_p]), wu, lp_g)
        nf_n, lu_n = snap(float(w_all[inv_n]), float(l_all[inv_n]), wu, ln_g)
        pts = [f"0 {x_in_seq[0, flat_i]*vdd:.5f}"]
        for s in range(1, n_seq):
            t0 = s * t_slot
            pts.append(f"{t0:.4e} {x_in_seq[s-1, flat_i]*vdd:.5f}")
            pts.append(f"{t0+t_rise:.4e} {x_in_seq[s, flat_i]*vdd:.5f}")
        lines.append(f"Vx{k} vx{k} 0 PWL(" + " ".join(pts) + ")")
        lines.append(dev_line(pdk, f"ip{k}", f"vxi{k}", f"vx{k}", "vdd", "vdd", True, nf_p, wu, lu_p))
        lines.append(dev_line(pdk, f"in{k}", f"vxi{k}", f"vx{k}", "0", "0", False, nf_n, wu, lu_n))
        lines.append(f"Rw{k} vxi{k} vxo{k} {rw:.6f}")
        lines.append(f"Cl{k} vxo{k} 0 {c_ext:.6e}")
        probe_nodes.append(f"v(vxo{k})")

    out_txt = f"inv_{tag}_L{li}.txt"
    ctrl = ["set filetype=ascii"] + ([osdi] if osdi else []) + [
        f"tran {t_dt:.4e} {n_seq*t_slot:.4e}",
        f"wrdata {out_txt} " + " ".join(probe_nodes),
        "quit",
    ]
    lines.append(".control\n" + "\n".join(ctrl) + "\n.endc\n.end\n")
    cir = f"tb_inv_{tag}_L{li}.cir"
    (WDIR / cir).write_text("\n".join(lines))
    r = subprocess.run(
        ["docker", "run", "--rm", "--user", "1000:1000", "-v", "/home/matt/transistor:/work",
         "-w", "/work/spice_verify/inv_d2d_work", "hpretl/iic-osic-tools:latest", "--skip", "bash", "-lc", f"ngspice -b {cir}"],
        capture_output=True, text=True, timeout=180,
    )
    assert r.returncode == 0, f"ngspice fail {cir}: {r.stderr[-300:]}"
    arr = np.loadtxt(WDIR / out_txt)
    t_arr = arr[:, 0]
    t95_per_trans = np.zeros(n_seq - 1)
    for s in range(1, n_seq):
        t0, t1 = s * t_slot, (s + 1) * t_slot
        m = (t_arr >= t0) & (t_arr <= t1)
        ts = t_arr[m] - t0
        for k in range(len(chosen)):
            vs = arr[m, 1 + 2 * k]
            v0, vf = float(vs[0]), float(vs[-1])
            dv = abs(vf - v0)
            if dv > 0.02 * vdd:
                ab = np.where(np.abs(vs - vf) > 0.05 * dv)[0]
                t95 = 0.0 if len(ab) == 0 else float(ts[min(int(ab[-1]) + 1, len(ts) - 1)] * 1e9)
                t95_per_trans[s - 1] = max(t95_per_trans[s - 1], t95)
    return {
        "tag": tag, "li": li, "c_ext_fF": c_ext * 1e15, "rw_ohm": rw,
        "t95_mean_ns": float(t95_per_trans.mean()), "t95_max_ns": float(t95_per_trans.max()),
        "t95_per_trans_ns": t95_per_trans.tolist(),
    }


def main() -> None:
    acts = np.load("/home/matt/transistor/spice_verify/lenet5_d2d_acts.npz")
    x11 = acts["x11"]
    d2d = json.loads(Path("/home/matt/transistor/spice_verify/lenet5_d2d_spice_summary.json").read_text())

    # Use exact bank C_gg when refreshing wire parasitics!
    import sim.cuda_conv_sim as ccs
    all_jobs = []
    nets = {}
    for tag, pdk, vdd, bank, ckpt in CASES:
        tech = get_pdk(pdk, vdd_nom=vdd)
        ck = np.load("/home/matt/transistor/" + ckpt)
        b = np.load("/home/matt/transistor/" + bank, allow_pickle=True)
        # Populate _lut_bank_meta so refresh_wire_parasitics uses exact BSIM C_gg(L)!
        ccs._lut_bank_meta = {
            "l_n_um": b["l_n_um"].astype(np.float64), "l_p_um": b["l_p_um"].astype(np.float64),
            "c_gg_n": b["c_gg_n_f_per_um"].astype(np.float64), "c_gg_p": b["c_gg_p_f_per_um"].astype(np.float64),
            "w_unit_um": float(b["w_unit_um"]), "snap_l": True,
        }
        net = CudaConvNet.create(tag, (1, 28, 28), ARCH_ZOO["lenet16_64"], np.random.default_rng(1), tech=tech)
        net.active[:] = ck["active"]; net.log_w[:] = ck["log_w"]; net.log_l[:] = ck["log_l"]
        net.refresh_wire_parasitics()
        nets[tag] = net
        x_layers = [x11] + [acts[f"{tag}_L{l}"] for l in range(1, 5)]
        for li in range(5):
            all_jobs.append((tag, pdk, vdd, tech, net, li, x_layers[li], float(b["w_unit_um"]), b["l_n_um"].astype(np.float64), b["l_p_um"].astype(np.float64)))

    with ThreadPoolExecutor(max_workers=15) as ex:
        res = list(ex.map(lambda a: run_layer_invs(*a), all_jobs))

    by_tag: dict[str, dict[int, dict]] = {}
    for r in res:
        by_tag.setdefault(r["tag"], {})[r["li"]] = r

    out = {}
    for tag, pdk, vdd, _, _ in CASES:
        print(f"\n=== [{tag}] REAL ngspice INV (with exact C_gg fanout!) + XBAR D2D ===", flush=True)
        inv_sum = 0.0
        inv_max_arr = np.zeros(10)
        xbar_sum = d2d[tag]["total_d2d_t95_mean_ns"]
        for li in range(5):
            ri = by_tag[tag][li]
            rx = d2d[tag]["layer_t95_mean_ns"][LNAMES[li]]
            inv_sum += ri["t95_mean_ns"]
            inv_max_arr += np.array(ri["t95_per_trans_ns"])
            print(f"  {LNAMES[li]:8s} | C_inv={ri['c_ext_fF']:7.1f}fF | SPICE INV={ri['t95_mean_ns']:5.2f}ns (max {ri['t95_max_ns']:5.2f}ns) | SPICE XBAR={rx:5.2f}ns | SUM={ri['t95_mean_ns']+rx:5.2f}ns", flush=True)
        tot_sp = inv_sum + xbar_sum
        tot_sp_max = float((inv_max_arr + np.array(d2d[tag]["total_d2d_t95_per_trans_ns"])).max())
        d_m3 = d2d[tag]["sim_meta"]["d_sim_m3_11img_ns"]
        d_cal = d2d[tag]["sim_meta"]["d_sim_cal_11img_ns"]
        print(f"  --> TOTAL REAL SPICE (INV+XBAR): mean={tot_sp:.2f}ns | max={tot_sp_max:.2f}ns | GPU(m=3.0)={d_m3:.2f}ns ({d_m3/tot_sp:.2f}x) | GPU(cal)={d_cal:.2f}ns ({d_cal/tot_sp:.2f}x)", flush=True)
        out[tag] = {
            "inv_sum_mean_ns": inv_sum, "xbar_sum_mean_ns": xbar_sum,
            "total_spice_inv_plus_xbar_mean_ns": tot_sp,
            "total_spice_inv_plus_xbar_max_ns": tot_sp_max,
            "gpu_m3_ns": d_m3, "gpu_cal_ns": d_cal,
            "ratio_m3": d_m3 / tot_sp, "ratio_cal": d_cal / tot_sp,
            "layers": {LNAMES[i]: by_tag[tag][i] for i in range(5)},
        }
    Path("/home/matt/transistor/spice_verify/lenet5_inv_plus_xbar_d2d.json").write_text(json.dumps(out, indent=2))
    print("\nSaved spice_verify/lenet5_inv_plus_xbar_d2d.json", flush=True)


if __name__ == "__main__":
    main()
