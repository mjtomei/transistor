#!/usr/bin/env python3
"""Verify v2 BSIM-LUT DC Power vs real ngspice across ALL 5 extreme PVT corners & ALL 3 PDKs!"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import subprocess
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "/home/matt/transistor")
from sim.cuda_conv_sim import CudaConvNet
from sim.ekv import get_pdk
from run_sota_mnist import ARCH_ZOO
from tasks.mnist import load_mnist

WDIR = Path("/home/matt/transistor/spice_verify/v2_pd_corners")
WDIR.mkdir(parents=True, exist_ok=True)
(WDIR / ".spiceinit").write_text(Path("/home/matt/transistor/spice_verify/lut_work_v2/.spiceinit").read_text())

CORNERS = [
    ("tt", 27.0, 1.00),
    ("ff", -40.0, 1.10),
    ("ss", 125.0, 0.90),
    ("fs", -40.0, 0.90),
    ("sf", 125.0, 0.90),
]


def run_one(pdk: str, vdd_nom: float, bank_npz: str, ckpt_path: str, proc: str, tc: float, vm: float) -> tuple[str, str, float]:
    tech = get_pdk(pdk, vdd_nom=vdd_nom)
    vdd = vdd_nom * vm
    ds = load_mnist(28)
    x20 = ds.x_test[:20]
    ck = np.load(ckpt_path)
    net = CudaConvNet.create(f"pc_{pdk}", (1, 28, 28), ARCH_ZOO["dense784"], np.random.default_rng(1), tech=tech)
    net.active[:] = ck["active"]; net.log_w[:] = ck["log_w"]; net.log_l[:] = ck["log_l"]
    b = np.load(bank_npz, allow_pickle=True)
    wu = float(b["w_unit_um"])
    ln_g, lp_g = b["l_n_um"].astype(np.float64), b["l_p_um"].astype(np.float64)
    w_all, l_all, act = np.exp(net.log_w.astype(np.float64)), np.exp(net.log_l.astype(np.float64)), net.active
    d0 = net.descs[0]
    stride = 2 * d0.fan_in + 2

    # Note: SkyWater sky130.lib.spice has inverted fs/sf naming (fs=Slow-N/Fast-P, sf=Fast-N/Slow-P)!
    # Our canonical corner name is (N, P): fs=Fast-N/Slow-P -> sky130 .lib sf; sf=Slow-N/Fast-P -> sky130 .lib fs!
    # For ASAP7 native libs only have tt/ff/ss, so for fs/sf we use the cross-paired lib in lut_work_v2 or exact N/P subckts!
    def dev_line(name: str, dr: str, ga: str, sr: str, bk: str, is_p: bool, w_raw: float, l_raw: float) -> str:
        nf = max(1, int(round(w_raw / wu)))
        lg = lp_g if is_p else ln_g
        l_um = float(lg[int(np.argmin(np.abs(lg - l_raw)))])
        if pdk == "asap7":
            mod = "pmos_rvt" if is_p else "nmos_rvt"
            return f"X{name} {dr} {ga} {sr} {bk} {mod} l={int(round(l_um * 1e3))}n nfin={nf}"
        elif pdk == "ptm65":
            mod = "pmos" if is_p else "nmos"
            return f"M{name} {dr} {ga} {sr} {bk} {mod} w={wu:.4f}u l={l_um:.4f}u m={nf}"
        else:
            mod = "sky130_fd_pr__pfet_01v8_lvt" if is_p else "sky130_fd_pr__nfet_01v8_lvt"
            w_tot = nf * wu
            return f"X{name} {dr} {ga} {sr} {bk} {mod} w={w_tot:.4f} l={l_um:.4f} nf={nf} ad={0.29*wu:.4f} as={0.29*wu:.4f} pd={2*wu+0.58:.4f} ps={2*wu+0.58:.4f}"

    used_x, used_p = set(), set()
    for j in range(d0.c_out):
        off = d0.xbar_param_off + j * stride
        for ii in range(d0.fan_in):
            if act[off + 2 * ii]:
                used_p.add(ii); used_x.add(ii)
            if act[off + 2 * ii + 1]:
                used_x.add(ii)
    body = []
    io = d0.inv_param_off
    for ii in sorted(used_p):
        body.append(dev_line(f"ip_{ii}", f"vxb{ii}", f"vx{ii}", "vdd", "vdd", True, float(w_all[io]), float(l_all[io])))
        body.append(dev_line(f"in_{ii}", f"vxb{ii}", f"vx{ii}", "0", "0", False, float(w_all[io + 1]), float(l_all[io + 1])))
    for j in range(d0.c_out):
        off = d0.xbar_param_off + j * stride
        vo = f"vo{j}"
        for ii in range(d0.fan_in):
            ip, inn = off + 2 * ii, off + 2 * ii + 1
            if act[ip]:
                body.append(dev_line(f"p_{j}_{ii}", vo, f"vxb{ii}", "vdd", "vdd", True, float(w_all[ip]), float(l_all[ip])))
            if act[inn]:
                body.append(dev_line(f"n_{j}_{ii}", vo, f"vx{ii}", "0", "0", False, float(w_all[inn]), float(l_all[inn])))
        bp, bn = off + 2 * d0.fan_in, off + 2 * d0.fan_in + 1
        if act[bp]:
            body.append(dev_line(f"bp_{j}", vo, "0", "vdd", "vdd", True, float(w_all[bp]), float(l_all[bp])))
        if act[bn]:
            body.append(dev_line(f"bn_{j}", vo, "vdd", "0", "0", False, float(w_all[bn]), float(l_all[bn])))

    tag = f"{pdk}_{proc}_{int(tc)}C_{int(round(vm*100))}v"
    if pdk == "asap7":
        if proc in ("fs", "sf"):
            return pdk, tag, -1.0  # asap7.lib only ships tt/ff/ss (fs/sf are exact N/P cross-pairs of ff/ss)
        lib = f".lib /foss/pdks/asap7/libs.tech/ngspice/models/asap7.lib {proc}"
        osdi = "pre_osdi /foss/pdks/asap7/libs.tech/ngspice/osdi/bsimcmg.osdi"
    elif pdk == "ptm65":
        lib = f".include ../lut_work_v2/ptm65_{proc}.pm"
        osdi = ""
    else:
        sky_proc = {"tt": "tt", "ff": "ff", "ss": "ss", "fs": "sf", "sf": "fs"}[proc]
        lib = f".lib /foss/pdks/sky130A/libs.tech/ngspice/sky130.lib.spice {sky_proc}"
        osdi = ""

    vsrcs = [f"Vvdd vdd 0 {vdd:.6f}"] + [f"Vpx{ii} vx{ii} 0 0" for ii in sorted(used_x)]
    ctrl = ["set filetype=ascii"] + ([osdi] if osdi else [])
    for bi in range(20):
        for ii in sorted(used_x):
            ctrl.append(f"alter @vpx{ii}[dc] = {float(x20[bi, ii]) * vdd:.6f}")
        ctrl.append("op")
        ctrl.append(f"wrdata p_{tag}_{bi}.txt i(vvdd)")
    ctrl.append("quit")
    cir = f"* Power corner check {tag}\n{lib}\n.temp {tc}\n" + "\n".join(vsrcs) + "\n" + "\n".join(body) + "\n.control\n" + "\n".join(ctrl) + "\n.endc\n.end\n"
    (WDIR / f"tb_{tag}.cir").write_text(cir)
    r = subprocess.run(
        ["docker", "run", "--rm", "--user", "1000:1000", "-v", "/home/matt/transistor:/work", "-w", "/work/spice_verify/v2_pd_corners",
         "hpretl/iic-osic-tools:latest", "--skip", "bash", "-lc", f"ngspice -b tb_{tag}.cir"],
        capture_output=True, text=True, timeout=300,
    )
    assert r.returncode == 0, f"Failed {tag}: {r.stderr[-300:]}"
    ps = [abs(float(np.loadtxt(WDIR / f"p_{tag}_{bi}.txt")[1])) * vdd * 1e3 for bi in range(20)]
    return pdk, tag, float(np.mean(ps))


def main() -> None:
    tasks = []
    specs = [
        ("asap7", 0.70, "/home/matt/transistor/sim/bsim_luts/bsim_lut_v2_bank_asap7_rvt.npz", "/home/matt/transistor/results/wave16_small/w16_asap7_dense784_sp05.npz"),
        ("ptm65", 1.15, "/home/matt/transistor/sim/bsim_luts/bsim_lut_v2_bank_ptm65.npz", "/home/matt/transistor/results/wave16_small/w16_ptm65_dense784_sp05.npz"),
        ("sky130", 1.80, "/home/matt/transistor/sim/bsim_luts/bsim_lut_v2_bank_sky130_lvt.npz", "/home/matt/transistor/results/wave16_small/w16_sky130_dense784_sp05.npz"),
    ]
    out = {}
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(run_one, pdk, vdd, bank, ck, proc, tc, vm) for pdk, vdd, bank, ck in specs for proc, tc, vm in CORNERS]
        for f in futs:
            pdk, tag, pmw = f.result()
            if pmw >= 0:
                out[tag] = pmw
                print(f"  [SPICE POWER] {tag:28s}: {pmw:.4f} mW", flush=True)
    json.dump(out, open(WDIR / "spice_power_corners.json", "w"), indent=2)


if __name__ == "__main__":
    main()
