#!/usr/bin/env python3
"""Exact Power & Delay diagnostic: v2 BSIM-LUT simulator vs real ngspice across ALL 3 PDKs on dense784_sp05!"""
from __future__ import annotations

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

WDIR = Path("/home/matt/transistor/spice_verify/v2_pd_diag")
WDIR.mkdir(parents=True, exist_ok=True)


def run_pd_diag(pdk: str, vdd: float, bank_npz: str, ckpt_path: str) -> dict:
    tech = get_pdk(pdk, vdd_nom=vdd)
    ds = load_mnist(28)
    x20 = ds.x_test[:20]
    ck = np.load(ckpt_path)
    net = CudaConvNet.create(f"pd_{pdk}", (1, 28, 28), ARCH_ZOO["dense784"], np.random.default_rng(1), tech=tech)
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
    d0 = net.descs[0]
    stride = 2 * d0.fan_in + 2

    def dev_line(name: str, dr: str, ga: str, sr: str, bk: str, is_p: bool, w_raw: float, l_raw: float) -> str:
        nf = max(1, int(round(w_raw / wu)))
        lg = lp_g if is_p else ln_g
        l_um = float(lg[int(np.argmin(np.abs(lg - l_raw)))])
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

    used_x, used_p = set(), set()
    for j in range(d0.c_out):
        off = d0.xbar_param_off + j * stride
        for ii in range(d0.fan_in):
            if act[off + 2 * ii]:
                used_p.add(ii); used_x.add(ii)
            if act[off + 2 * ii + 1]:
                used_x.add(ii)

    # Separate Vvdd_inv and Vvdd_xbar so we see exact inverter power vs crossbar power!
    body = []
    io = d0.inv_param_off
    for ii in sorted(used_p):
        body.append(dev_line(f"ip_{ii}", f"vxb{ii}", f"vx{ii}", "vdd_inv", "vdd_inv", True, float(w_all[io]), float(l_all[io])))
        body.append(dev_line(f"in_{ii}", f"vxb{ii}", f"vx{ii}", "0", "0", False, float(w_all[io + 1]), float(l_all[io + 1])))
    for j in range(d0.c_out):
        off = d0.xbar_param_off + j * stride
        vo = f"vo{j}"
        body.append(f"Cl{j} {vo} 0 {float(d0.out_load_cap + tech.c_wire_f_per_um * d0.out_wire_um):.6e}")
        for ii in range(d0.fan_in):
            ip, inn = off + 2 * ii, off + 2 * ii + 1
            if act[ip]:
                body.append(dev_line(f"p_{j}_{ii}", vo, f"vxb{ii}", "vdd_xbar", "vdd_xbar", True, float(w_all[ip]), float(l_all[ip])))
            if act[inn]:
                body.append(dev_line(f"n_{j}_{ii}", vo, f"vx{ii}", "0", "0", False, float(w_all[inn]), float(l_all[inn])))
        bp, bn = off + 2 * d0.fan_in, off + 2 * d0.fan_in + 1
        if act[bp]:
            body.append(dev_line(f"bp_{j}", vo, "0", "vdd_xbar", "vdd_xbar", True, float(w_all[bp]), float(l_all[bp])))
        if act[bn]:
            body.append(dev_line(f"bn_{j}", vo, "vdd_xbar", "0", "0", False, float(w_all[bn]), float(l_all[bn])))

    if pdk == "asap7":
        lib = ".lib /foss/pdks/asap7/libs.tech/ngspice/models/asap7.lib tt"
        osdi = "pre_osdi /foss/pdks/asap7/libs.tech/ngspice/osdi/bsimcmg.osdi"
    elif pdk == "ptm65":
        lib = ".include ../lut_work_v2/ptm65_tt.pm"
        osdi = ""
    else:
        lib = ".lib /foss/pdks/sky130A/libs.tech/ngspice/sky130.lib.spice tt"
        osdi = ""

    # Copy .spiceinit
    (WDIR / ".spiceinit").write_text(Path("/home/matt/transistor/spice_verify/lut_work_v2/.spiceinit").read_text())

    # 1) DC Power on 20 images (separate inv vs xbar!)
    vsrcs = [f"Vvdd_inv vdd_inv 0 {vdd:.6f}", f"Vvdd_xbar vdd_xbar 0 {vdd:.6f}"] + [f"Vpx{ii} vx{ii} 0 0" for ii in sorted(used_x)]
    ctrl = ["set filetype=ascii"] + ([osdi] if osdi else [])
    for bi in range(20):
        for ii in sorted(used_x):
            ctrl.append(f"alter @vpx{ii}[dc] = {float(x20[bi, ii]) * vdd:.6f}")
        ctrl.append("op")
        ctrl.append(f"wrdata dc_{pdk}_{bi}.txt i(vvdd_inv) i(vvdd_xbar) " + " ".join(f"v(vo{c})" for c in range(10)))
    ctrl.append("quit")
    cir = f"* DC power diag {pdk}\n{lib}\n.temp 27\n" + "\n".join(vsrcs) + "\n" + "\n".join(body) + "\n.control\n" + "\n".join(ctrl) + "\n.endc\n.end\n"
    (WDIR / f"tb_dc_{pdk}.cir").write_text(cir)
    r = subprocess.run(
        ["docker", "run", "--rm", "--user", "1000:1000", "-v", "/home/matt/transistor:/work", "-w", "/work/spice_verify/v2_pd_diag",
         "hpretl/iic-osic-tools:latest", "--skip", "bash", "-lc", f"ngspice -b tb_dc_{pdk}.cir"],
        capture_output=True, text=True, timeout=300,
    )
    assert r.returncode == 0, f"DC failed {pdk}: {r.stderr[-400:]}"

    p_inv_sp, p_xbar_sp = [], []
    for bi in range(20):
        vals = np.loadtxt(WDIR / f"dc_{pdk}_{bi}.txt")
        i_inv = abs(float(vals[1]))
        i_xbar = abs(float(vals[3]))
        p_inv_sp.append(i_inv * vdd * 1e3)
        p_xbar_sp.append(i_xbar * vdd * 1e3)

    # 2) Real digit-to-digit transient t95 & integrated transient energy (img0->img1->img2->img3->img4->img5)!
    t_slot = 5e-9 if pdk == "asap7" else (15e-9 if pdk == "ptm65" else 40e-9)
    t_rise = 0.05e-9
    t_dt = 0.02e-9 if pdk == "asap7" else (0.05e-9 if pdk == "ptm65" else 0.1e-9)
    n_seq = 6
    vsrcs_tr = [f"Vvdd_inv vdd_inv 0 {vdd:.6f}", f"Vvdd_xbar vdd_xbar 0 {vdd:.6f}"]
    for ii in sorted(used_x):
        pts = [f"0 {float(x20[0, ii])*vdd:.5f}"]
        for s in range(1, n_seq):
            t0 = s * t_slot
            pts.append(f"{t0:.4e} {float(x20[s-1, ii])*vdd:.5f}")
            pts.append(f"{t0+t_rise:.4e} {float(x20[s, ii])*vdd:.5f}")
        vsrcs_tr.append(f"Vpx{ii} vx{ii} 0 PWL(" + " ".join(pts) + ")")
    ctrl_tr = ["set filetype=ascii"] + ([osdi] if osdi else []) + [
        f"tran {t_dt:.4e} {n_seq*t_slot:.4e}",
        f"wrdata tr_{pdk}.txt i(vvdd_inv) i(vvdd_xbar) " + " ".join(f"v(vo{c})" for c in range(10)),
        "quit",
    ]
    cir_tr = f"* Tran diag {pdk}\n{lib}\n.temp 27\n" + "\n".join(vsrcs_tr) + "\n" + "\n".join(body) + "\n.control\n" + "\n".join(ctrl_tr) + "\n.endc\n.end\n"
    (WDIR / f"tb_tr_{pdk}.cir").write_text(cir_tr)
    r = subprocess.run(
        ["docker", "run", "--rm", "--user", "1000:1000", "-v", "/home/matt/transistor:/work", "-w", "/work/spice_verify/v2_pd_diag",
         "hpretl/iic-osic-tools:latest", "--skip", "bash", "-lc", f"ngspice -b tb_tr_{pdk}.cir"],
        capture_output=True, text=True, timeout=300,
    )
    assert r.returncode == 0, f"Tran failed {pdk}: {r.stderr[-400:]}"
    arr = np.loadtxt(WDIR / f"tr_{pdk}.txt")
    t_arr = arr[:, 0]
    i_tot = np.abs(arr[:, 1]) + np.abs(arr[:, 3])
    t95_list, e_tran_list = [], []
    for s in range(1, n_seq):
        t0, t1 = s * t_slot, (s + 1) * t_slot
        m = (t_arr >= t0) & (t_arr <= t1)
        ts = t_arr[m] - t0
        tmax_c = 0.0
        for c in range(10):
            vc = arr[m, 5 + 2 * c]
            v0, vf = float(vc[0]), float(vc[-1])
            dv = abs(vf - v0)
            if dv > 0.02 * vdd:
                ab = np.where(np.abs(vc - vf) > 0.05 * dv)[0]
                if len(ab):
                    tmax_c = max(tmax_c, float(ts[min(int(ab[-1]) + 1, len(ts) - 1)] * 1e9))
        t95_list.append(tmax_c)
        # Integrated transient energy from t0 to t0 + t95_wc!
        mt = (t_arr >= t0) & (t_arr <= t0 + max(tmax_c * 1e-9, 1e-12))
        e_pJ = float(np.trapezoid(i_tot[mt] * vdd, t_arr[mt]) * 1e12) if np.sum(mt) >= 2 else 0.0
        e_tran_list.append(e_pJ)

    res = {
        "pdk": pdk, "vdd": vdd,
        "spice_p_inv_mW": float(np.mean(p_inv_sp)),
        "spice_p_xbar_mW": float(np.mean(p_xbar_sp)),
        "spice_p_tot_mW": float(np.mean(p_inv_sp) + np.mean(p_xbar_sp)),
        "spice_t95_mean_ns": float(np.mean(t95_list)),
        "spice_t95_max_ns": float(np.max(t95_list)),
        "spice_t95_per_trans_ns": t95_list,
        "spice_e_tran_mean_pJ": float(np.mean(e_tran_list)),
        "n_used_p": len(used_p),
    }
    print(
        f"[{pdk.upper()}] ngspice DC: P_inv={res['spice_p_inv_mW']:.3f}mW P_xbar={res['spice_p_xbar_mW']:.3f}mW P_tot={res['spice_p_tot_mW']:.3f}mW "
        f"| Tran: t95_mean={res['spice_t95_mean_ns']:.3f}ns (max={res['spice_t95_max_ns']:.3f}ns) E_tran={res['spice_e_tran_mean_pJ']:.3f}pJ",
        flush=True,
    )
    return res


def main() -> None:
    from concurrent.futures import ThreadPoolExecutor
    specs = [
        ("asap7", 0.70, "/home/matt/transistor/sim/bsim_luts/bsim_lut_v2_bank_asap7_rvt.npz", "/home/matt/transistor/results/wave16_small/w16_asap7_dense784_sp05.npz"),
        ("ptm65", 1.15, "/home/matt/transistor/sim/bsim_luts/bsim_lut_v2_bank_ptm65.npz", "/home/matt/transistor/results/wave16_small/w16_ptm65_dense784_sp05.npz"),
        ("sky130", 1.80, "/home/matt/transistor/sim/bsim_luts/bsim_lut_v2_bank_sky130_lvt.npz", "/home/matt/transistor/results/wave16_small/w16_sky130_dense784_sp05.npz"),
    ]
    out = {}
    with ThreadPoolExecutor(max_workers=3) as ex:
        futs = [ex.submit(run_pd_diag, pdk, vdd, bank, ck) for pdk, vdd, bank, ck in specs]
        for f in futs:
            r = f.result()
            out[r["pdk"]] = r
    json.dump(out, open(WDIR / "v2_spice_pd_ref.json", "w"), indent=2)


if __name__ == "__main__":
    main()
