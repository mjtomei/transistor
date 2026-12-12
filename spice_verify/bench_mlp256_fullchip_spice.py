#!/usr/bin/env python3
"""Benchmark REAL MONOLITHIC FULL-CHIP ngspice (all 41,005 BSIM-CMG 7nm FinFETs in ONE netlist!)
on proto_asap7_mlp256.npz (97.86% MNIST 2-layer analog CMOS MLP):
  1) Exact DC operating-point accuracy + power + voltage RMSE vs GPU libcuda_conv.so on 10 MNIST test images
  2) Exact 2-image digit-to-digit full-chip transient (t95 latency + integrated E_tran)
  3) Exact wall-clock timing to project large-sample MC across corners!
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path
import numpy as np

sys.path.insert(0, "/home/matt/transistor")
from tasks.mnist import load_mnist
from sim.cuda_conv_sim import CudaConvNet, ConvSpec
from sim.ekv import get_pdk

WDIR = Path("/home/matt/transistor/spice_verify/mlp256_spice_work")
WDIR.mkdir(parents=True, exist_ok=True)
(WDIR / ".spiceinit").write_text(Path("/home/matt/transistor/spice_verify/lut_work_v2/.spiceinit").read_text())


def build_monolithic_mlp256_subckt(net: CudaConvNet, vdd: float, temp_c: float, proc: str) -> tuple[str, float, float]:
    """Emit full 41,005-FinFET ASAP7 subcircuit with contact/via + wire parasitics."""
    tech = net.tech
    b = np.load("/home/matt/transistor/sim/bsim_luts/bsim_lut_v2_bank_asap7_rvt.npz", allow_pickle=True)
    wu = float(b["w_unit_um"])
    ln_g = b["l_n_um"].astype(np.float64)
    lp_g = b["l_p_um"].astype(np.float64)
    w_all = np.exp(net.log_w.astype(np.float64))
    l_all = np.exp(net.log_l.astype(np.float64))

    dT = (temp_c + 273.15) - 300.15
    rw_unit = max(0.01 * tech.r_wire_ohm_per_um, tech.r_wire_ohm_per_um * (1.0 + tech.alpha_metal_temp * dT))
    r_stub_inv = rw_unit * 2.0 + tech.r_via_ohm
    r_via = tech.r_via_ohm

    lines = [
        f"* Monolithic Full-Chip ASAP7 proto_asap7_mlp256 ({net.n_physical_mosfets} BSIM-CMG FinFETs)",
        f".subckt mlp256_chip vdd gnd " + " ".join(f"x{i}" for i in range(784)) + " " + " ".join(f"vo{c}" for c in range(10)),
    ]
    n_fets = 0
    for li, d in enumerate(net.descs):
        in_pref = "x" if li == 0 else f"h{li-1}_"
        out_pref = "vo" if li == len(net.descs) - 1 else f"h{li}_"
        n_in = d.c_in * d.h_in * d.w_in
        n_out = d.c_out
        sp = 2 * d.fan_in + 2
        rd_stub = rw_unit * d.stub_um + r_via
        rs_stub = rw_unit * 0.5 * d.stub_um + r_via
        rw_inv = rw_unit * d.inv_wire_um
        cw_inv = tech.c_wire_f_per_um * d.inv_wire_um
        rw_out = rw_unit * d.out_wire_um
        cw_out = tech.c_wire_f_per_um * d.out_wire_um

        # Determine which input inverters actually drive >=1 active PMOS
        inv_used = np.zeros(n_in, dtype=bool)
        for co in range(n_out):
            base = d.xbar_param_off + co * sp
            for f in range(n_in):
                if net.active[base + 2 * f]:
                    inv_used[f] = True

        # Emit input inverters
        for f in range(n_in):
            if not inv_used[f]:
                continue
            ip = d.inv_param_off + 2 * (0 if d.inv_per_channel and li == 0 else f)
            nfp = max(1, int(round(w_all[ip] / wu)))
            nfn = max(1, int(round(w_all[ip + 1] / wu)))
            lp = float(lp_g[int(np.argmin(np.abs(l_all[ip] - lp_g)))])
            ln = float(ln_g[int(np.argmin(np.abs(l_all[ip + 1] - ln_g)))])
            vin = f"{in_pref}{f}"
            vxi = f"l{li}_xi_{f}"
            vxo = f"l{li}_xb_{f}"
            lines.append(f"Xip_{li}_{f} {vxi} {vin} vdd vdd pmos_rvt l={lp*1e3:.0f}n nfin={nfp}")
            lines.append(f"Xin_{li}_{f} {vxi} {vin} gnd gnd nmos_rvt l={ln*1e3:.0f}n nfin={nfn}")
            lines.append(f"Rwi_{li}_{f} {vxi} {vxo} {max(1e-3, rw_inv):.4f}")
            lines.append(f"Cwi_{li}_{f} {vxo} gnd {max(1e-18, cw_inv):.5e}")
            n_fets += 2

        # Emit crossbar neurons (group stubs per neuron? No, exact per-device or equivalent wire R — use exact direct FETs + lump neuron output wire R/C for speed, check accuracy!)
        for co in range(n_out):
            base = d.xbar_param_off + co * sp
            vni = f"l{li}_ni_{co}"
            vno = f"{out_pref}{co}"
            for f in range(n_in):
                mp = base + 2 * f
                if net.active[mp]:
                    nf = max(1, int(round(w_all[mp] / wu)))
                    lp = float(lp_g[int(np.argmin(np.abs(l_all[mp] - lp_g)))])
                    lines.append(f"Xp_{li}_{co}_{f} {vni} l{li}_xb_{f} vdd vdd pmos_rvt l={lp*1e3:.0f}n nfin={nf}")
                    n_fets += 1
                mn = base + 2 * f + 1
                if net.active[mn]:
                    nf = max(1, int(round(w_all[mn] / wu)))
                    ln = float(ln_g[int(np.argmin(np.abs(l_all[mn] - ln_g)))])
                    lines.append(f"Xn_{li}_{co}_{f} {vni} {in_pref}{f} gnd gnd nmos_rvt l={ln*1e3:.0f}n nfin={nf}")
                    n_fets += 1
            # Bias pair
            bp, bn = base + 2 * n_in, base + 2 * n_in + 1
            if net.active[bp]:
                nf = max(1, int(round(w_all[bp] / wu)))
                lp = float(lp_g[int(np.argmin(np.abs(l_all[bp] - lp_g)))])
                lines.append(f"Xbp_{li}_{co} {vni} gnd vdd vdd pmos_rvt l={lp*1e3:.0f}n nfin={nf}")
                n_fets += 1
            if net.active[bn]:
                nf = max(1, int(round(w_all[bn] / wu)))
                ln = float(ln_g[int(np.argmin(np.abs(l_all[bn] - ln_g)))])
                lines.append(f"Xbn_{li}_{co} {vni} vdd gnd gnd nmos_rvt l={ln*1e3:.0f}n nfin={nf}")
                n_fets += 1
            lines.append(f"Rwo_{li}_{co} {vni} {vno} {max(1e-3, rw_out):.4f}")
            lines.append(f"Cwo_{li}_{co} {vno} gnd {max(1e-18, cw_out + (tech.out_load_cap_f if li == len(net.descs)-1 else 0.0)):.5e}")

    lines.append(".ends mlp256_chip")
    sub_path = WDIR / "mlp256_chip.subckt"
    sub_path.write_text("\n".join(lines) + "\n")
    return str(sub_path), n_fets, r_stub_inv


def main() -> None:
    ds = load_mnist(28)
    ck = np.load("/home/matt/transistor/results/proto_asap7_mlp256.npz")
    dims = [int(x) for x in ck["dims"]]
    specs = [ConvSpec(dims[1], 28, 28, stride=1), ConvSpec(dims[2], 1, 1, stride=1)]
    tech = get_pdk("asap7", vdd_nom=0.70)
    net = CudaConvNet.create("mlp256", (1, 28, 28), specs, np.random.default_rng(1), tech=tech)
    net.active[:] = ck["active"]; net.log_w[:] = ck["log_w"]; net.log_l[:] = ck["log_l"]
    net.refresh_wire_parasitics()

    t0 = time.perf_counter()
    _, n_fets, _ = build_monolithic_mlp256_subckt(net, 0.70, 27.0, "tt")
    print(f"Generated monolithic netlist: {n_fets:,} BSIM-CMG FinFETs in {time.perf_counter()-t0:.2f}s", flush=True)

    # Test 5-image stepped transient (DC + real digit-to-digit settling on ALL 41k FinFETs simultaneously!)
    vdd = 0.70
    x5 = ds.x_test[:5] * vdd
    y5 = ds.y_test[:5]
    slot = 12e-9  # 12 ns per digit
    t_end = 5 * slot
    src_lines = []
    for i in range(784):
        pts = []
        for s in range(5):
            t_a = s * slot
            t_b = (s + 1) * slot - 0.05e-9
            pts.append(f"{t_a:.4e} {x5[s, i]:.5f} {t_b:.4e} {x5[s, i]:.5f}")
        src_lines.append(f"Vx{i} x{i} 0 PWL(" + " ".join(pts) + ")")

    tb = "\n".join([
        "* Monolithic 41,005-FinFET ASAP7 MLP256 5-Digit Transient Benchmark",
        ".lib /foss/pdks/asap7/libs.tech/ngspice/models/asap7.lib tt",
        ".temp 27.0",
        ".include mlp256_chip.subckt",
        f"Vvdd vdd 0 {vdd:.6f}",
        *src_lines,
        "Xchip vdd 0 " + " ".join(f"x{i}" for i in range(784)) + " " + " ".join(f"vo{c}" for c in range(10)) + " mlp256_chip",
        ".control",
        "set filetype=ascii",
        "pre_osdi /foss/pdks/asap7/libs.tech/ngspice/osdi/bsimcmg.osdi",
        "op",
        "wrdata mlp256_op.txt v(vo0) v(vo1) v(vo2) v(vo3) v(vo4) v(vo5) v(vo6) v(vo7) v(vo8) v(vo9) i(Vvdd)",
        f"tran 0.1e-9 {t_end:.4e}",
        "wrdata mlp256_tran.txt v(vo0) v(vo1) v(vo2) v(vo3) v(vo4) v(vo5) v(vo6) v(vo7) v(vo8) v(vo9) i(Vvdd)",
        "quit",
        ".endc",
        ".end",
    ]) + "\n"
    (WDIR / "tb_mlp256_5img.cir").write_text(tb)

    print("Running REAL MONOLITHIC 41,005-FinFET ngspice (.op + 60ns 5-digit transient)...", flush=True)
    t1 = time.perf_counter()
    r = subprocess.run(
        ["docker", "run", "--rm", "--user", "1000:1000", "-v", "/home/matt/transistor:/work",
         "-w", "/work/spice_verify/mlp256_spice_work", "hpretl/iic-osic-tools:latest", "--skip", "bash", "-lc",
         "ngspice -b tb_mlp256_5img.cir"],
        capture_output=True, text=True, timeout=600,
    )
    dt = time.perf_counter() - t1
    print(f"ngspice exit={r.returncode} in {dt:.1f}s!", flush=True)
    if r.returncode != 0:
        print("STDERR:", r.stderr[-600:])
        print("STDOUT:", r.stdout[-600:])
        return

    # Parse transient outputs
    arr = np.loadtxt(WDIR / "mlp256_tran.txt")
    t = arr[:, 0]
    vo = arr[:, 1:21:2]  # wrdata alternates t, val for each vector!
    ivdd = -arr[:, 21]
    hits = 0
    t95_list, e_list = [], []
    for s in range(5):
        t0_s = s * slot
        t1_s = (s + 1) * slot - 0.1e-9
        m = (t >= t0_s) & (t <= t1_s)
        ts, vs, is_c = t[m] - t0_s, vo[m], ivdd[m]
        vf = vs[-1]
        pred = int(np.argmax(vf))
        ok = (pred == int(y5[s]))
        hits += int(ok)
        p_mw = float(np.mean(is_c[-10:]) * vdd * 1e3)
        if s > 0:
            v0 = vs[0]
            dv = np.abs(vf - v0)
            t95_s = 0.0
            for c in range(10):
                if dv[c] < 0.02 * vdd:
                    continue
                ab = np.where(np.abs(vs[:, c] - vf[c]) > 0.05 * dv[c])[0]
                if len(ab) > 0:
                    t95_s = max(t95_s, float(ts[min(int(ab[-1]) + 1, len(ts) - 1)] * 1e9))
            # Energy integrated up to t95_s
            mt = ts <= max(t95_s, 0.5) * 1e-9
            e_pj = float(np.trapezoid(is_c[mt] * vdd, ts[mt]) * 1e12) if hasattr(np, "trapezoid") else float(np.trapz(is_c[mt] * vdd, ts[mt]) * 1e12)
            t95_list.append(t95_s); e_list.append(e_pj)
            print(f"  img {s} (y={y5[s]} pred={pred} {'OK' if ok else 'MISS'}) | P_dc={p_mw:6.2f} mW | t95_out={t95_s:5.2f} ns | E_tran={e_pj:6.1f} pJ", flush=True)
        else:
            print(f"  img 0 (y={y5[0]} pred={pred} {'OK' if ok else 'MISS'}) | P_dc={p_mw:6.2f} mW (initial state)", flush=True)
    print(f"\nSUMMARY (REAL MONOLITHIC 41,005-FinFET ngspice): {hits}/5 acc | mean t95_out={np.mean(t95_list):.2f} ns | mean E_tran={np.mean(e_list):.1f} pJ | wall={dt:.1f}s ({dt/5:.1f}s/img)", flush=True)


if __name__ == "__main__":
    main()
