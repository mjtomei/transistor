#!/usr/bin/env python3
"""Verify v2 192x128 Unit-Finger + Exact L-Snap 15-Corner BSIM LUTs vs real ngspice across ALL 3 PDKs!"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import subprocess
from pathlib import Path
import numpy as np

from sim.cuda_conv_sim import CudaConvNet
from sim.ekv import get_pdk
from run_sota_mnist import ARCH_ZOO
from tasks.mnist import load_mnist

WDIR = Path("/home/matt/transistor/spice_verify/v2_verify_work")
WDIR.mkdir(parents=True, exist_ok=True)


def run_one_spice(pdk: str, vdd: float, corner: str, tc: float, body: list[str], used_x: list[int], x20: np.ndarray) -> tuple[str, str, np.ndarray]:
    tag = f"{pdk}_{corner}_{int(tc)}C"
    if pdk == "asap7":
        lib = f".lib /foss/pdks/asap7/libs.tech/ngspice/models/asap7.lib {corner}"
        osdi = "pre_osdi /foss/pdks/asap7/libs.tech/ngspice/osdi/bsimcmg.osdi"
    elif pdk == "ptm65":
        lib = f".include ../lut_work_v2/ptm65_{corner}.pm"
        osdi = ""
    else:
        lib = f".lib /foss/pdks/sky130A/libs.tech/ngspice/sky130.lib.spice {corner}"
        osdi = ""

    vsrcs = [f"Vvdd vdd 0 {vdd:.6f}"] + [f"Vpx{ii} vx{ii} 0 0" for ii in used_x]
    ctrl = ["set filetype=ascii", osdi] if osdi else ["set filetype=ascii"]
    for bi in range(len(x20)):
        for ii in used_x:
            ctrl.append(f"alter @vpx{ii}[dc] = {float(x20[bi, ii]) * vdd:.6f}")
        ctrl.append("op")
        ctrl.append(f"wrdata op_{tag}_{bi}.txt " + " ".join(f"v(vo{c})" for c in range(10)))
    ctrl.append("quit")

    cir = f"* v2 unit-finger exact L-snap check: {tag}\n{lib}\n.temp {tc}\n" + "\n".join(vsrcs) + "\n" + "\n".join(body) + "\n.control\n" + "\n".join(ctrl) + "\n.endc\n.end\n"
    (WDIR / f"tb_{tag}.cir").write_text(cir)
    r = subprocess.run(
        [
            "docker", "run", "--rm", "--user", "1000:1000",
            "-v", "/home/matt/transistor:/work",
            "-w", "/work/spice_verify/v2_verify_work",
            "hpretl/iic-osic-tools:latest", "--skip", "bash", "-lc", f"ngspice -b tb_{tag}.cir",
        ],
        capture_output=True, text=True, timeout=300,
    )
    assert r.returncode == 0, f"ngspice failed for {tag}: {r.stderr[-400:]}"
    v_sp = np.zeros((len(x20), 10), dtype=np.float64)
    for bi in range(len(x20)):
        vals = np.loadtxt(WDIR / f"op_{tag}_{bi}.txt")
        v_sp[bi] = vals[1::2][:10]
    return pdk, f"{corner}_{int(tc)}C", v_sp


def build_unit_finger_netlist(net: CudaConvNet, pdk: str, bank_npz: str) -> tuple[list[str], list[int]]:
    b = np.load(bank_npz, allow_pickle=True)
    wu = float(b["w_unit_um"])
    ln_g = b["l_n_um"].astype(np.float64)
    lp_g = b["l_p_um"].astype(np.float64)
    w_all = np.exp(net.log_w.astype(np.float64))
    l_all = np.exp(net.log_l.astype(np.float64))
    act = net.active
    d0 = net.descs[0]
    stride = 2 * d0.fan_in + 2

    def dev_line(name: str, dr: str, ga: str, sr: str, bk: str, is_p: bool, w_raw: float, l_raw: float) -> str:
        nf = max(1, int(round(w_raw / wu)))
        lg = lp_g if is_p else ln_g
        l_um = float(lg[int(np.argmin(np.abs(lg - l_raw)))])
        if pdk == "asap7":
            mod = "pmos_rvt" if is_p else "nmos_rvt"
            return f"X{name} {dr} {ga} {sr} {bk} {mod} l={int(round(l_um*1e3))}n nfin={nf}"
        elif pdk == "ptm65":
            mod = "pmos" if is_p else "nmos"
            # m=nf parallel unit fingers of exact w=wu!
            return f"M{name} {dr} {ga} {sr} {bk} {mod} w={wu:.4f}u l={l_um:.4f}u m={nf}"
        else:
            mod = "sky130_fd_pr__pfet_01v8_lvt" if is_p else "sky130_fd_pr__nfet_01v8_lvt"
            w_tot = nf * wu
            ad = 0.29 * wu
            pd = 2.0 * wu + 0.58
            return f"X{name} {dr} {ga} {sr} {bk} {mod} w={w_tot:.4f} l={l_um:.4f} nf={nf} ad={ad:.4f} as={ad:.4f} pd={pd:.4f} ps={pd:.4f}"

    body, used_x, used_p = [], set(), set()
    for j in range(d0.c_out):
        off = d0.xbar_param_off + j * stride
        for ii in range(d0.fan_in):
            if act[off + 2 * ii]:
                used_p.add(ii); used_x.add(ii)
            if act[off + 2 * ii + 1]:
                used_x.add(ii)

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
    return body, sorted(used_x)


def main() -> None:
    si = Path("/home/matt/transistor/spice_verify/.spiceinit").read_text().replace("set num_threads=8", "set num_threads=1")
    (WDIR / ".spiceinit").write_text(si)
    ds = load_mnist(28)
    x20 = ds.x_test[:20]

    jobs = []
    for pdk, vdd, bank in [
        ("asap7", 0.70, "/home/matt/transistor/sim/bsim_luts/bsim_lut_v2_bank_asap7_rvt.npz"),
        ("ptm65", 1.15, "/home/matt/transistor/sim/bsim_luts/bsim_lut_v2_bank_ptm65.npz"),
        ("sky130", 1.80, "/home/matt/transistor/sim/bsim_luts/bsim_lut_v2_bank_sky130_lvt.npz"),
    ]:
        tech = get_pdk(pdk, vdd_nom=vdd)
        ck = np.load(f"/home/matt/transistor/results/wave16_small/w16_{pdk}_dense784_sp05.npz")
        net = CudaConvNet.create(f"v2_{pdk}", (1, 28, 28), ARCH_ZOO["dense784"], np.random.default_rng(1), tech=tech)
        net.active[:] = ck["active"]; net.log_w[:] = ck["log_w"]; net.log_l[:] = ck["log_l"]
        body, used = build_unit_finger_netlist(net, pdk, bank)
        for corner, tc in [("tt", 27.0), ("ff", -40.0), ("ss", 125.0)]:
            jobs.append((pdk, vdd, corner, tc, body, used, x20))

    sp_res: dict[str, dict[str, np.ndarray]] = {"asap7": {}, "ptm65": {}, "sky130": {}}
    with ThreadPoolExecutor(max_workers=9) as ex:
        for pdk, tag, v_sp in [f.result() for f in [ex.submit(run_one_spice, *j) for j in jobs]]:
            sp_res[pdk][tag] = v_sp

    gpu = json.loads(Path("/home/matt/transistor/spice_verify/w16_small_verify/v2_gpu_check_all3.json").read_text())
    summary = {}
    for pdk in ["asap7", "ptm65", "sky130"]:
        summary[pdk] = {}
        print(f"\n=== V2 192x128 UNIT-FINGER + EXACT L-SNAP: {pdk.upper()} (20 imgs x 10 = 200 nodes) ===")
        for tag in ["tt_27C", "ff_-40C", "ss_125C"]:
            v_sp = sp_res[pdk][tag]
            v_l = np.array(gpu[pdk][tag])
            rmse = float(np.sqrt(np.mean((v_l - v_sp) ** 2)) * 1e3)
            bias = float(np.mean(v_l - v_sp) * 1e3)
            r = float(np.corrcoef(v_l.ravel(), v_sp.ravel())[0, 1])
            agr = float(np.mean(np.argmax(v_l, 1) == np.argmax(v_sp, 1)) * 100.0)
            summary[pdk][tag] = {"agree_pct": agr, "r": r, "rmse_mV": rmse, "bias_mV": bias}
            print(f"  {tag:8s} | agree={agr:5.1f}% | r={r:.7f} | RMSE={rmse:5.3f} mV | bias={bias:+6.3f} mV")
    Path("/home/matt/transistor/spice_verify/w16_small_verify/v2_all3_spice_verify.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
