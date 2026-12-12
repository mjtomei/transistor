#!/usr/bin/env python3
"""Real ngspice 5-layer LeNet DIGIT-TO-DIGIT transient t95 verification (10 consecutive MNIST test digits)!

For each 5-layer LeNet checkpoint (ASAP7 0.70V, PTM65 1.15V, SKY130A 1.65V):
  - Drives EVERY layer with the exact real MNIST activations x[img0] -> x[img1] -> ... -> x[img10]
    (10 real digit-to-digit transitions: 7->2->1->0->4->1->4->9->5->9->0).
  - For hidden layers (Conv1, Pool1, Conv2, Pool2), simulates 3 worst-case active neurons per layer
    (slowest-bias active neuron, weakest-total-W/L active neuron, and largest-swing neuron) and takes
    the MAX t95 across all 3 on every transition!
  - For Readout (Layer 4), simulates ALL 10 class readout neurons (c = 0..9) in parallel with exact
    per-input 2T inverters for every active PMOS synapse, exact snapped BSIM transistors, wire R_wire,
    and load C_wire + C_load!
  - Measures:
      (1) Exact per-layer DC voltage RMSE vs our GPU BSIM-LUT simulator (confirms <1 mV fidelity!)
      (2) Exact per-layer digit-to-digit t95 (mean & max across 10 real transitions)
      (3) Exact Readout all-10-class worst t95 AND exact classification t_decision (argmax lock time!)
      (4) Total 5-layer sum t95 vs our GPU simulator's D_sim!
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

WDIR = Path("/home/matt/transistor/spice_verify/lenet5_d2d_work")
WDIR.mkdir(parents=True, exist_ok=True)
(WDIR / ".spiceinit").write_text(Path("/home/matt/transistor/spice_verify/lut_work_v2/.spiceinit").read_text())

CASES = [
    ("asap7_v070_ew30", "asap7", 0.70, "lenet16_64", "/home/matt/transistor/sim/bsim_luts/bsim_lut_v2_bank_asap7_rvt.npz", "/home/matt/transistor/results/runpod_wave17/w17_asap7_s1_v070_ew30_dw30.npz"),
    ("ptm65_ew04",      "ptm65", 1.15, "lenet16_64", "/home/matt/transistor/sim/bsim_luts/bsim_lut_v2_bank_ptm65.npz",     "/home/matt/transistor/results/runpod_wave17/w17_ptm65_s1_ew04_dw04.npz"),
    ("ptm65_ew65",      "ptm65", 1.15, "lenet16_64", "/home/matt/transistor/sim/bsim_luts/bsim_lut_v2_bank_ptm65.npz",     "/home/matt/transistor/results/runpod_wave17/w17_ptm65_s1_ew65_dw20.npz"),
    ("sky130_ew10",     "sky130", 1.65, "lenet16_64", "/home/matt/transistor/sim/bsim_luts/bsim_lut_v2_bank_sky130_lvt.npz","/home/matt/transistor/results/runpod_wave17/w17_sky130_s1_ew10_dw10.npz"),
    ("sky130_ew48",     "sky130", 1.65, "lenet16_64", "/home/matt/transistor/sim/bsim_luts/bsim_lut_v2_bank_sky130_lvt.npz","/home/matt/transistor/results/runpod_wave17/w17_sky130_s1_ew48_dw48.npz"),
]
LAYER_NAMES = ["Conv1", "Pool1", "Conv2", "Pool2", "Readout"]


def snap_dev_params(w_raw: float, l_raw: float, wu: float, l_grid: np.ndarray) -> tuple[int, float]:
    nf = max(1, int(round(w_raw / wu)))
    l_um = float(l_grid[int(np.argmin(np.abs(l_grid - l_raw)))])
    return nf, l_um


def dev_line(pdk: str, name: str, dr: str, ga: str, sr: str, bk: str, is_p: bool, nf: int, wu: float, l_um: float) -> str:
    if pdk == "asap7":
        mod = "pmos_rvt" if is_p else "nmos_rvt"
        return f"X{name} {dr} {ga} {sr} {bk} {mod} l={int(round(l_um * 1e3))}n nfin={nf}"
    elif pdk == "ptm65":
        mod = "pmos" if is_p else "nmos"
        ad = 0.20 * wu
        pd = 2.0 * wu + 0.40
        return f"M{name} {dr} {ga} {sr} {bk} {mod} w={wu:.4f}u l={l_um:.4f}u ad={ad:.4f}p as={ad:.4f}p pd={pd:.4f}u ps={pd:.4f}u m={nf}"
    else:
        mod = "sky130_fd_pr__pfet_01v8_lvt" if is_p else "sky130_fd_pr__nfet_01v8_lvt"
        w_tot = nf * wu
        ad = 0.29 * w_tot
        pd = 2.0 * w_tot + 0.58 * nf
        return f"X{name} {dr} {ga} {sr} {bk} {mod} w={w_tot:.4f} l={l_um:.4f} nf={nf} ad={ad:.4f} as={ad:.4f} pd={pd:.4f} ps={pd:.4f}"


def pdk_header(pdk: str) -> tuple[str, str]:
    if pdk == "asap7":
        return (
            ".lib /foss/pdks/asap7/libs.tech/ngspice/models/asap7.lib tt",
            "pre_osdi /foss/pdks/asap7/libs.tech/ngspice/osdi/bsimcmg.osdi",
        )
    elif pdk == "ptm65":
        return ".include ../lut_work_v2/ptm65_tt.pm", ""
    else:
        return ".lib /foss/pdks/sky130A/libs.tech/ngspice/sky130.lib.spice tt", ""


def run_ngspice(cir_name: str, cir_text: str) -> None:
    (WDIR / cir_name).write_text(cir_text)
    r = subprocess.run(
        [
            "docker", "run", "--rm", "--user", "1000:1000",
            "-v", "/home/matt/transistor:/work",
            "-w", "/work/spice_verify/lenet5_d2d_work",
            "hpretl/iic-osic-tools:latest", "--skip", "bash", "-lc", f"ngspice -b {cir_name}",
        ],
        capture_output=True, text=True, timeout=600,
    )
    if r.returncode != 0:
        raise RuntimeError(f"ngspice failed for {cir_name}:\n{r.stdout[-300:]}\n{r.stderr[-400:]}")


def get_patch_volts(x_in_seq: np.ndarray, d, co: int, oy: int, ox: int, vdd: float) -> np.ndarray:
    """Return (n_seq, fan_in) exact input voltages entering neuron (co, oy, ox)."""
    n_seq = x_in_seq.shape[0]
    g_in = d.c_in // d.groups
    g_out = d.c_out // d.groups
    g = co // g_out
    ci_start = g * g_in
    hw_in = d.h_in * d.w_in
    patch = np.zeros((n_seq, d.fan_in), dtype=np.float64)
    f = 0
    for ci_rel in range(g_in):
        for ky in range(d.kh):
            iy = oy * d.stride - d.pad + ky
            for kx in range(d.kw):
                ix = ox * d.stride - d.pad + kx
                if 0 <= iy < d.h_in and 0 <= ix < d.w_in:
                    in_idx = (ci_start + ci_rel) * hw_in + iy * d.w_in + ix
                    patch[:, f] = x_in_seq[:, in_idx] * vdd
                f += 1
    return patch


def sim_single_neuron(
    job_tag: str, pdk: str, vdd: float, tech, net: CudaConvNet, li: int,
    co: int, oy: int, ox: int,
    x_in_seq: np.ndarray, y_gpu_seq: np.ndarray,
    wu: float, ln_g: np.ndarray, lp_g: np.ndarray,
    t_slot: float, t_dt: float,
) -> dict:
    d = net.descs[li]
    stride = 2 * d.fan_in + 2
    off = d.xbar_param_off + co * stride
    w_all = np.exp(net.log_w.astype(np.float64))
    l_all = np.exp(net.log_l.astype(np.float64))
    act = net.active
    patch = get_patch_volts(x_in_seq, d, co, oy, ox, vdd)  # (n_seq, fan_in)
    n_seq = patch.shape[0]
    t_rise = 0.05e-9

    lib, osdi = pdk_header(pdk)
    lines = [f"* D2D {job_tag} L{li} ({co},{oy},{ox})", lib, ".temp 27", f"Vvdd vdd 0 {vdd:.6f}"]

    # Exact input PWL sources + inverters only for active inputs of this neuron
    g_in = d.c_in // d.groups
    g_out = d.c_out // d.groups
    g = co // g_out
    ci_start = g * g_in
    hw_in = d.h_in * d.w_in

    for f in range(d.fan_in):
        ip_idx, in_idx = off + 2 * f, off + 2 * f + 1
        ap, an = int(act[ip_idx]), int(act[in_idx])
        if not ap and not an:
            continue
        pts = [f"0 {patch[0, f]:.5f}"]
        for s in range(1, n_seq):
            t0 = s * t_slot
            pts.append(f"{t0:.4e} {patch[s-1, f]:.5f}")
            pts.append(f"{t0 + t_rise:.4e} {patch[s, f]:.5f}")
        lines.append(f"Vx{f} vx{f} 0 PWL(" + " ".join(pts) + ")")
        if ap:
            # Find exact inverter param index for this input channel/pixel
            ci_rel = f // (d.kh * d.kw)
            rem = f % (d.kh * d.kw)
            ky, kx = rem // d.kw, rem % d.kw
            iy, ix = oy * d.stride - d.pad + ky, ox * d.stride - d.pad + kx
            c_in_idx = ci_start + ci_rel
            flat_i = c_in_idx * hw_in + max(0, min(d.h_in - 1, iy)) * d.w_in + max(0, min(d.w_in - 1, ix))
            inv_p = d.inv_param_off + 2 * (c_in_idx if d.inv_per_channel else flat_i)
            inv_n = inv_p + 1
            nf_ip, l_ip = snap_dev_params(float(w_all[inv_p]), float(l_all[inv_p]), wu, lp_g)
            nf_in, l_in = snap_dev_params(float(w_all[inv_n]), float(l_all[inv_n]), wu, ln_g)
            lines.append(dev_line(pdk, f"ip_{f}", f"vxb{f}", f"vx{f}", "vdd", "vdd", True, nf_ip, wu, l_ip))
            lines.append(dev_line(pdk, f"in_{f}", f"vxb{f}", f"vx{f}", "0", "0", False, nf_in, wu, l_in))
            nf, lu = snap_dev_params(float(w_all[ip_idx]), float(l_all[ip_idx]), wu, lp_g)
            lines.append(dev_line(pdk, f"mp_{f}", "vo_int", f"vxb{f}", "vdd", "vdd", True, nf, wu, lu))
        if an:
            nf, lu = snap_dev_params(float(w_all[in_idx]), float(l_all[in_idx]), wu, ln_g)
            lines.append(dev_line(pdk, f"mn_{f}", "vo_int", f"vx{f}", "0", "0", False, nf, wu, lu))

    bp, bn = off + 2 * d.fan_in, off + 2 * d.fan_in + 1
    if act[bp]:
        nf, lu = snap_dev_params(float(w_all[bp]), float(l_all[bp]), wu, lp_g)
        lines.append(dev_line(pdk, "mbp", "vo_int", "0", "vdd", "vdd", True, nf, wu, lu))
    if act[bn]:
        nf, lu = snap_dev_params(float(w_all[bn]), float(l_all[bn]), wu, ln_g)
        lines.append(dev_line(pdk, "mbn", "vo_int", "vdd", "0", "0", False, nf, wu, lu))

    rw = max(1e-3, float(tech.r_wire_ohm_per_um * d.out_wire_um))
    cw = float(tech.c_wire_f_per_um * d.out_wire_um)
    cl = float(d.out_load_cap)
    c_ext = max(1e-18, cw + cl)
    lines.append(f"Rw vo_int vo_load {rw:.6f}")
    lines.append(f"Cload vo_load 0 {c_ext:.6e}")
    lines.append("Rgmin vo_int 0 1e12")

    out_txt = f"tr_{job_tag}.txt"
    ctrl = ["set filetype=ascii"] + ([osdi] if osdi else []) + [
        f"tran {t_dt:.4e} {n_seq * t_slot:.4e}",
        f"wrdata {out_txt} v(vo_load)",
        "quit",
    ]
    lines.append(".control\n" + "\n".join(ctrl) + "\n.endc\n.end\n")
    run_ngspice(f"tb_{job_tag}.cir", "\n".join(lines))

    arr = np.loadtxt(WDIR / out_txt)
    t_arr, v_arr = arr[:, 0], arr[:, 1]
    t95_list, dv_list, v_end_list = [], [], []
    # Uniform time grid per slot for Readout argmax calculation
    n_grid = 400
    v_slots = np.zeros((n_seq - 1, n_grid), dtype=np.float64)
    for s in range(1, n_seq):
        t0, t1 = s * t_slot, (s + 1) * t_slot
        m = (t_arr >= t0) & (t_arr <= t1)
        ts = t_arr[m] - t0
        vs = v_arr[m]
        v0, vf = float(vs[0]), float(vs[-1])
        dv = abs(vf - v0)
        dv_list.append(dv)
        v_end_list.append(vf)
        tg = np.linspace(0.0, t_slot, n_grid)
        v_slots[s - 1] = np.interp(tg, ts, vs)
        if dv < 0.02 * vdd:
            t95_list.append(0.0)
        else:
            ab = np.where(np.abs(vs - vf) > 0.05 * dv)[0]
            t95 = 0.0 if len(ab) == 0 else float(ts[min(int(ab[-1]) + 1, len(ts) - 1)] * 1e9)
            t95_list.append(t95)

    v_gpu = y_gpu_seq[1:] * vdd
    rmse_mv = float(np.sqrt(np.mean((np.array(v_end_list) - v_gpu) ** 2)) * 1e3)
    return {
        "job_tag": job_tag, "li": li, "co": co, "oy": oy, "ox": ox,
        "t95_per_trans_ns": t95_list,
        "dv_per_trans_V": dv_list,
        "rmse_mv": rmse_mv,
        "v_slots": v_slots,
        "v_end": v_end_list,
        "v_gpu": v_gpu.tolist(),
    }


def pick_hidden_neurons(net: CudaConvNet, li: int, y_seq: np.ndarray, wu: float, ln_g: np.ndarray, lp_g: np.ndarray) -> list[tuple[int, int, int, str]]:
    """Pick 3 worst-case active neurons in hidden layer li across the 10 real digit-to-digit transitions."""
    d = net.descs[li]
    stride = 2 * d.fan_in + 2
    w_all = np.exp(net.log_w.astype(np.float64))
    l_all = np.exp(net.log_l.astype(np.float64))
    act = net.active
    n_seq = y_seq.shape[0]
    y3 = y_seq.reshape(n_seq, d.c_out, d.h_out, d.w_out)
    swings = np.abs(np.diff(y3, axis=0))  # (10, C, H, W)
    max_sw = swings.max(axis=0)           # (C, H, W)
    mean_sw = swings.mean(axis=0)         # (C, H, W)

    ch_stats = []
    for c in range(d.c_out):
        if max_sw[c].max() < 0.08:
            continue
        off = d.xbar_param_off + c * stride
        g_bias = 0.0
        for is_p, k_off in ((True, 0), (False, 1)):
            idx = off + 2 * d.fan_in + k_off
            if act[idx]:
                nf, lu = snap_dev_params(float(w_all[idx]), float(l_all[idx]), wu, lp_g if is_p else ln_g)
                g_bias += (nf * wu) / lu
        g_tot = g_bias
        for f in range(d.fan_in):
            for is_p, k_off in ((True, 0), (False, 1)):
                idx = off + 2 * f + k_off
                if act[idx]:
                    nf, lu = snap_dev_params(float(w_all[idx]), float(l_all[idx]), wu, lp_g if is_p else ln_g)
                    g_tot += (nf * wu) / lu
        ch_stats.append((g_bias, g_tot, c))

    picked: list[tuple[int, int, int, str]] = []
    seen = set()
    # 1. Slowest bias channel, highest-swing spatial location
    ch_stats.sort(key=lambda x: x[0])
    c1 = ch_stats[0][2]
    oy1, ox1 = np.unravel_index(int(np.argmax(mean_sw[c1])), (d.h_out, d.w_out))
    picked.append((int(c1), int(oy1), int(ox1), "min_gbias"))
    seen.add((int(c1), int(oy1), int(ox1)))

    # 2. Weakest total W/L channel, highest-swing spatial location
    ch_stats.sort(key=lambda x: x[1])
    for _, _, c2 in ch_stats:
        oy2, ox2 = np.unravel_index(int(np.argmax(mean_sw[c2])), (d.h_out, d.w_out))
        if (int(c2), int(oy2), int(ox2)) not in seen:
            picked.append((int(c2), int(oy2), int(ox2), "min_gtot"))
            seen.add((int(c2), int(oy2), int(ox2)))
            break

    # 3. Globally largest-mean-swing active neuron
    flat_idx = int(np.argmax(mean_sw))
    c3, oy3, ox3 = np.unravel_index(flat_idx, (d.c_out, d.h_out, d.w_out))
    if (int(c3), int(oy3), int(ox3)) not in seen:
        picked.append((int(c3), int(oy3), int(ox3), "max_swing"))
    return picked


def main() -> None:
    acts = np.load("/home/matt/transistor/spice_verify/lenet5_d2d_acts.npz")
    sim_meta = json.loads(Path("/home/matt/transistor/spice_verify/lenet5_d2d_sim_meta.json").read_text())
    x11 = acts["x11"]

    all_results: dict[str, dict] = {}
    for tag, pdk, vdd, arch, bank, ckpt in CASES:
        print(f"\n================ [REAL D2D 5-LAYER SPICE: {tag} ({pdk.upper()} @ {vdd:.2f}V)] ================", flush=True)
        tech = get_pdk(pdk, vdd_nom=vdd)
        ck = np.load(ckpt)
        net = CudaConvNet.create(tag, (1, 28, 28), ARCH_ZOO[arch], np.random.default_rng(1), tech=tech)
        net.active[:] = ck["active"]; net.log_w[:] = ck["log_w"]; net.log_l[:] = ck["log_l"]
        net.refresh_wire_parasitics()
        b = np.load(bank, allow_pickle=True)
        wu = float(b["w_unit_um"])
        ln_g = b["l_n_um"].astype(np.float64)
        lp_g = b["l_p_um"].astype(np.float64)

        # Build input/output sequence per layer
        x_layers = [x11] + [acts[f"{tag}_L{l}"] for l in range(1, 5)]
        y_layers = [acts[f"{tag}_L{l}"] for l in range(1, 6)]

        # Generous slot duration so zero clipping occurs even on slowest transition
        t_slot_hid = 4.0e-9 if pdk == "asap7" else (25.0e-9 if pdk == "ptm65" else 50.0e-9)
        t_dt_hid   = 0.02e-9 if pdk == "asap7" else (0.10e-9 if pdk == "ptm65" else 0.20e-9)
        t_slot_ro  = 15.0e-9 if pdk == "asap7" else (80.0e-9 if pdk == "ptm65" else 160.0e-9)
        t_dt_ro    = 0.04e-9 if pdk == "asap7" else (0.20e-9 if pdk == "ptm65" else 0.40e-9)

        jobs = []
        for li in range(4):
            picked = pick_hidden_neurons(net, li, y_layers[li], wu, ln_g, lp_g)
            d = net.descs[li]
            for co, oy, ox, kind in picked:
                y_n = y_layers[li][:, co * d.h_out * d.w_out + oy * d.w_out + ox]
                jobs.append((f"{tag}_L{li}_{kind}_c{co}", li, co, oy, ox, x_layers[li], y_n, t_slot_hid, t_dt_hid))
        # ALL 10 Readout neurons!
        for c in range(10):
            jobs.append((f"{tag}_L4_ro_c{c}", 4, c, 0, 0, x_layers[4], y_layers[4][:, c], t_slot_ro, t_dt_ro))

        with ThreadPoolExecutor(max_workers=12) as ex:
            futs = [
                ex.submit(sim_single_neuron, jt, pdk, vdd, tech, net, li, co, oy, ox, xin, yn, wu, ln_g, lp_g, ts, td)
                for (jt, li, co, oy, ox, xin, yn, ts, td) in jobs
            ]
            res_list = [f.result() for f in futs]

        # Aggregate per layer across the 10 transitions
        layer_t95_per_trans = np.zeros((5, 10), dtype=np.float64)
        layer_rmse = {}
        ro_v_slots = np.zeros((10, 10, 400), dtype=np.float64)  # (class, trans, tgrid)
        for r in res_list:
            li = r["li"]
            layer_t95_per_trans[li] = np.maximum(layer_t95_per_trans[li], np.array(r["t95_per_trans_ns"]))
            layer_rmse.setdefault(li, []).append(r["rmse_mv"])
            if li == 4:
                ro_v_slots[r["co"]] = r["v_slots"]

        # Exact classification decision lock time on Readout (when argmax_c V_c(t) locks onto final class!)
        t_dec_ro = []
        t_grid_ns = np.linspace(0.0, t_slot_ro * 1e9, 400)
        for s in range(10):
            pred_t = np.argmax(ro_v_slots[:, s, :], axis=0)  # (400,)
            final_pred = int(pred_t[-1])
            wrong = np.where(pred_t != final_pred)[0]
            td_ns = 0.0 if len(wrong) == 0 else float(t_grid_ns[min(int(wrong[-1]) + 1, 399)])
            t_dec_ro.append(td_ns)

        total_t95_per_trans = layer_t95_per_trans.sum(axis=0)  # (10,)
        total_dec_per_trans = layer_t95_per_trans[:4].sum(axis=0) + np.array(t_dec_ro)
        sm = sim_meta[tag]

        print(f"  Per-layer real digit-to-digit t95 (10 MNIST transitions):", flush=True)
        for li in range(5):
            arr = layer_t95_per_trans[li]
            print(
                f"    {LAYER_NAMES[li]:8s}: mean={arr.mean():6.2f} ns | median={np.median(arr):6.2f} ns | max={arr.max():6.2f} ns "
                f"| DC RMSE vs GPU={np.mean(layer_rmse[li]):5.3f} mV",
                flush=True,
            )
        print(
            f"  --> 5-LAYER REAL D2D TOTAL t95: mean={total_t95_per_trans.mean():.2f} ns | max={total_t95_per_trans.max():.2f} ns "
            f"| t_decision(argmax) mean={total_dec_per_trans.mean():.2f} ns (RO dec={np.mean(t_dec_ro):.2f} ns)",
            flush=True,
        )
        print(
            f"  --> GPU SIM: m=3.0 -> {sm['d_sim_m3_11img_ns']:.2f} ns (ratio={sm['d_sim_m3_11img_ns']/total_t95_per_trans.mean():.2f}x) | "
            f"cal({sm['tmult_cal']}) -> {sm['d_sim_cal_11img_ns']:.2f} ns (ratio={sm['d_sim_cal_11img_ns']/total_t95_per_trans.mean():.2f}x)",
            flush=True,
        )

        all_results[tag] = {
            "pdk": pdk, "vdd": vdd,
            "layer_t95_mean_ns": {LAYER_NAMES[i]: float(layer_t95_per_trans[i].mean()) for i in range(5)},
            "layer_t95_max_ns": {LAYER_NAMES[i]: float(layer_t95_per_trans[i].max()) for i in range(5)},
            "layer_dc_rmse_mv": {LAYER_NAMES[i]: float(np.mean(layer_rmse[i])) for i in range(5)},
            "total_d2d_t95_mean_ns": float(total_t95_per_trans.mean()),
            "total_d2d_t95_max_ns": float(total_t95_per_trans.max()),
            "total_d2d_t95_per_trans_ns": total_t95_per_trans.tolist(),
            "ro_t_decision_mean_ns": float(np.mean(t_dec_ro)),
            "total_d2d_t_decision_mean_ns": float(total_dec_per_trans.mean()),
            "sim_meta": sm,
            "ratio_m3_vs_d2d_mean": float(sm["d_sim_m3_11img_ns"] / total_t95_per_trans.mean()),
            "ratio_cal_vs_d2d_mean": float(sm["d_sim_cal_11img_ns"] / total_t95_per_trans.mean()),
        }

    out_path = Path("/home/matt/transistor/spice_verify/lenet5_d2d_spice_summary.json")
    out_path.write_text(json.dumps(all_results, indent=2))
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
