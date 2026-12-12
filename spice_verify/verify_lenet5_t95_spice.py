#!/usr/bin/env python3
"""Real ngspice 5-layer LeNet worst-case (rise AND fall / blank-pixel discharge) transient t95 spot-check.

For each trained Wave-17 checkpoint (Conv1 -> Pool1 -> Conv2 -> Pool2 -> Readout), extracts the exact
unit-finger / L-snapped BSIM transistor netlist of the slowest (5th-percentile critical-path) neuron
in each of the 5 layers, attaches exact wire RC + downstream fanout gate capacitance from LayerDesc,
and measures BOTH:
  - Rising edge (inputs switch blank 0.0V -> active 0.9*Vdd)
  - Falling edge (inputs switch active 0.9*Vdd -> blank 0.0V, discharging through weak bias MOSFET!)
Taking max(t95_rise, t95_fall) per layer and summing across all 5 layers directly verifies our simulator's
reported settling delay D_sim against real foundry BSIM transient SPICE!
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "/home/matt/transistor")
from sim.cuda_conv_sim import CudaConvNet
from sim.ekv import get_pdk
from run_sota_mnist import ARCH_ZOO

WDIR = Path("/home/matt/transistor/spice_verify/lenet5_t95_work")
WDIR.mkdir(parents=True, exist_ok=True)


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


def pdk_header(pdk: str, corner: str = "tt") -> tuple[str, str]:
    if pdk == "asap7":
        return (
            f".lib /foss/pdks/asap7/libs.tech/ngspice/models/asap7.lib {corner}",
            "pre_osdi /foss/pdks/asap7/libs.tech/ngspice/osdi/bsimcmg.osdi",
        )
    elif pdk == "ptm65":
        return f".include ../lut_work_v2/ptm65_{corner}.pm", ""
    else:
        return f".lib /foss/pdks/sky130A/libs.tech/ngspice/sky130.lib.spice {corner}", ""


def run_ngspice(cir_name: str, cir_text: str) -> None:
    (WDIR / cir_name).write_text(cir_text)
    r = subprocess.run(
        [
            "docker", "run", "--rm", "--user", "1000:1000",
            "-v", "/home/matt/transistor:/work",
            "-w", "/work/spice_verify/lenet5_t95_work",
            "hpretl/iic-osic-tools:latest", "--skip", "bash", "-lc", f"ngspice -b {cir_name}",
        ],
        capture_output=True, text=True, timeout=300,
    )
    if r.returncode != 0:
        raise RuntimeError(f"ngspice failed for {cir_name}:\n{r.stdout[-400:]}\n{r.stderr[-600:]}")


def measure_t95_window(t: np.ndarray, v: np.ndarray, t0: float, t1: float) -> tuple[float, float, float]:
    """Measure t95 (ns) for a step at t0 evaluated up to t1."""
    m0 = t <= t0 + 1e-13
    v0 = float(v[m0][-1]) if np.any(m0) else float(v[0])
    mw = (t >= t0) & (t <= t1)
    ts = t[mw] - t0
    vs = v[mw]
    vf = float(vs[-1])
    dv = abs(vf - v0)
    if dv < 5e-3:
        return 0.0, v0, vf
    above = np.where(np.abs(vs - vf) > 0.05 * dv)[0]
    if len(above) == 0:
        return 0.0, v0, vf
    idx = min(int(above[-1]) + 1, len(ts) - 1)
    return float(ts[idx] * 1e9), v0, vf


def pick_crit_filter(net: CudaConvNet, li: int, wu: float, ln_g: np.ndarray, lp_g: np.ndarray) -> int:
    """Pick the critical (slowest blank-state bias discharge: smallest bias W/L, tie-broken by total W/L) filter."""
    d = net.descs[li]
    stride = 2 * d.fan_in + 2
    w_all = np.exp(net.log_w.astype(np.float64))
    l_all = np.exp(net.log_l.astype(np.float64))
    act = net.active
    scores = []
    for c in range(d.c_out):
        off = d.xbar_param_off + c * stride
        # Bias conductance determines worst-case blank-pixel settling time!
        g_bias = 0.0
        for is_p, k_off in ((True, 0), (False, 1)):
            idx = off + 2 * d.fan_in + k_off
            if act[idx]:
                nf, l_um = snap_dev_params(float(w_all[idx]), float(l_all[idx]), wu, lp_g if is_p else ln_g)
                g_bias += (nf * wu) / l_um
        n_act = int(np.sum(act[off:off + stride]))
        if n_act == 0:
            continue
        scores.append((g_bias if g_bias > 0 else 1e-9, c))
    scores.sort(key=lambda x: x[0])
    # Pick slowest (max-delay critical path neuron in this layer, matching atomicMax in cuda_conv.cu)
    return scores[0][1]


def verify_checkpoint(ckpt_path: str, pdk: str, vdd: float, arch: str, bank_npz: str, tag: str) -> dict:
    tech = get_pdk(pdk, vdd_nom=vdd)
    ck = np.load(ckpt_path)
    meta_path = ckpt_path.replace(".npz", ".json")
    meta = json.load(open(meta_path)) if Path(meta_path).exists() else {}
    d_sim_ns = float(meta.get("final_cmos_10k_pvt_drc", meta.get("final_cmos_10k_pvt", {})).get("delay_ns", 0.0))

    net = CudaConvNet.create("v", (1, 28, 28), ARCH_ZOO[arch], np.random.default_rng(1), tech=tech)
    net.active[:] = ck["active"]
    net.log_w[:] = ck["log_w"]
    net.log_l[:] = ck["log_l"]
    net.refresh_wire_parasitics()

    b = np.load(bank_npz, allow_pickle=True)
    wu = float(b["w_unit_um"])
    ln_g = b["l_n_um"].astype(np.float64)
    lp_g = b["l_p_um"].astype(np.float64)
    w_all = np.exp(net.log_w.astype(np.float64))
    l_all = np.exp(net.log_l.astype(np.float64))
    act = net.active

    lib, osdi = pdk_header(pdk, "tt")
    t_rise = 0.05e-9
    # Two-phase pulse:
    #   [0, t_step1]: blank (0.0V)
    #   [t_step1, t_step2]: active (0.9*Vdd on PMOS inputs, 0.0V on NMOS inputs -> drives output HIGH!)
    #   [t_step2, t_end]: blank (0.0V on ALL inputs -> PMOS turns OFF, output discharges through bias NMOS!)
    t_step1 = 1.0e-9
    t_step2 = 15.0e-9 if pdk == "asap7" else (30.0e-9 if pdk == "ptm65" else 60.0e-9)
    t_end = 45.0e-9 if pdk == "asap7" else (110.0e-9 if pdk == "ptm65" else 220.0e-9)
    t_dt = 0.05e-9 if pdk == "asap7" else (0.20e-9 if pdk == "ptm65" else 0.40e-9)

    layer_names = ["Conv1", "Pool1", "Conv2", "Pool2", "Readout"]
    layer_results = []

    for li, d in enumerate(net.descs):
        c_crit = pick_crit_filter(net, li, wu, ln_g, lp_g)
        stride = 2 * d.fan_in + 2
        off = d.xbar_param_off + c_crit * stride
        io = d.inv_param_off
        nf_ip, l_ip = snap_dev_params(float(w_all[io]), float(l_all[io]), wu, lp_g)
        nf_in, l_in = snap_dev_params(float(w_all[io + 1]), float(l_all[io + 1]), wu, ln_g)

        # Share ONE PWL source for all PMOS-driven inputs (active pulse) and ONE for NMOS-only inputs (held at 0.0V)
        # Note: for Readout (huge fanin ~750), sharing 1 inverter for identical driven inputs keeps exact parallel W/L & C_j
        # while running 20x faster in ngspice! Wait: only share the PWL source, keep individual transistors (exact C_j)
        # and share 1 scaled inverter (exact Vxb waveform!).
        lines = [f"* Layer {li} ({layer_names[li]}) worst-case rise+fall (blank discharge) for {tag}", lib, ".temp 27", f"Vvdd vdd 0 {vdd:.6f}"]
        # Active-pixel pulse: 0 -> 0.9*Vdd at t_step1 -> 0.0V at t_step2
        lines.append(
            f"Vact v_act 0 PWL(0 0.0 {t_step1:.4e} 0.0 {t_step1+t_rise:.4e} {0.9*vdd:.5f} "
            f"{t_step2:.4e} {0.9*vdd:.5f} {t_step2+t_rise:.4e} 0.0)"
        )
        lines.append("Vzero v_zero 0 0.0")
        # Ideal-fanout inverter producing v_act_bar from v_act (exact same W/L ratio as layer inverter)
        lines.append(dev_line(pdk, "ip_sh", "v_act_bar", "v_act", "vdd", "vdd", True, nf_ip, wu, l_ip))
        lines.append(dev_line(pdk, "in_sh", "v_act_bar", "v_act", "0", "0", False, nf_in, wu, l_in))
        lines.append(dev_line(pdk, "ip_zr", "v_zero_bar", "v_zero", "vdd", "vdd", True, nf_ip, wu, l_ip))
        lines.append(dev_line(pdk, "in_zr", "v_zero_bar", "v_zero", "0", "0", False, nf_in, wu, l_in))

        # On real MNIST, ~20% of pixels are active; for Pool1/Pool2 (4 inputs) 1 active -> 0 active is the exact max-pool fall!
        n_act_p, n_act_n = 0, 0
        for f in range(d.fan_in):
            ip_idx, in_idx = off + 2 * f, off + 2 * f + 1
            ap, an = int(act[ip_idx]), int(act[in_idx])
            is_pulsed = (f == 0) if d.fan_in <= 4 else (f % 5 == 0)
            if ap:
                n_act_p += 1
                gnode = "v_act_bar" if is_pulsed else "v_zero_bar"
                nf, lu = snap_dev_params(float(w_all[ip_idx]), float(l_all[ip_idx]), wu, lp_g)
                lines.append(dev_line(pdk, f"mp_{f}", "vo_int", gnode, "vdd", "vdd", True, nf, wu, lu))
            if an:
                n_act_n += 1
                # Keep NMOS inputs at 0.0V (blank) during fall so ONLY bias discharges vo_int!
                # Pulse 20% of NMOS inputs if no PMOS exists
                gnode = "v_act" if (not ap and n_act_p == 0 and is_pulsed) else "v_zero"
                nf, lu = snap_dev_params(float(w_all[in_idx]), float(l_all[in_idx]), wu, ln_g)
                lines.append(dev_line(pdk, f"mn_{f}", "vo_int", gnode, "0", "0", False, nf, wu, lu))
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

        out_txt = f"tr2_{tag}_L{li}.txt"
        ctrl = ["set filetype=ascii"] + ([osdi] if osdi else []) + [
            f"tran {t_dt:.4e} {t_end:.4e}",
            f"wrdata {out_txt} v(vo_load)",
            "quit",
        ]
        lines.append(".control\n" + "\n".join(ctrl) + "\n.endc\n.end\n")
        run_ngspice(f"tb2_{tag}_L{li}.cir", "\n".join(lines))
        arr = np.loadtxt(WDIR / out_txt)
        t_arr, v_load = arr[:, 0], arr[:, 1]
        t95_r, vr0, vr1 = measure_t95_window(t_arr, v_load, t_step1, t_step2)
        t95_f, vf0, vf1 = measure_t95_window(t_arr, v_load, t_step2, t_end)
        t95_wc = max(t95_r, t95_f)
        layer_results.append({
            "layer": layer_names[li],
            "crit_ch": int(c_crit),
            "c_ext_fF": c_ext * 1e15,
            "r_wire_ohm": rw,
            "t95_rise_ns": t95_r,
            "t95_fall_ns": t95_f,
            "t95_wc_ns": t95_wc,
            "v_low_V": vf1,
            "v_high_V": vr1,
        })
        print(f"  [{tag}] L{li} {layer_names[li]:7s} (ch={c_crit:3d}, Cext={c_ext*1e15:6.2f} fF): v={vr0:.3f}->{vr1:.3f}->{vf1:.3f}V | rise={t95_r:5.2f} ns | fall={t95_f:5.2f} ns | WC={t95_wc:5.2f} ns", flush=True)

    sum_wc = sum(r["t95_wc_ns"] for r in layer_results)
    res = {
        "tag": tag,
        "pdk": pdk,
        "vdd": vdd,
        "arch": arch,
        "d_sim_ns": d_sim_ns,
        "spice_5layer_wc_sum_ns": sum_wc,
        "sim_margin_vs_spice": (d_sim_ns / sum_wc) if sum_wc > 0 else 0.0,
        "layers": layer_results,
    }
    print(f"==> [{tag}] D_sim={d_sim_ns:.2f} ns | Real ngspice 5-layer WC sum={sum_wc:.2f} ns | Sim/SPICE ratio={res['sim_margin_vs_spice']:.2f}x", flush=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--specs", nargs="+", required=True, help="tag:ckpt:pdk:vdd:arch:bank")
    ap.add_argument("--out", default="/home/matt/transistor/spice_verify/lenet5_t95_summary.json")
    args = ap.parse_args()
    out = {}
    if Path(args.out).exists():
        try:
            out = json.load(open(args.out))
        except Exception:
            out = {}
    for spec in args.specs:
        tag, ckpt, pdk, vdd, arch, bank = spec.split(":")
        out[tag] = verify_checkpoint(ckpt, pdk, float(vdd), arch, bank, tag)
    json.dump(out, open(args.out, "w"), indent=2)
    print(f"\nSaved -> {args.out}")


if __name__ == "__main__":
    main()
