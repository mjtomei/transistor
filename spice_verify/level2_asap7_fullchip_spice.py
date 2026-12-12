#!/usr/bin/env python3
"""Fast Level 2C Real Foundry ASAP7 7nm BSIM-CMG Full-Chip Verification:
  1. Exports evolved ASAP7 dense784 (2,372 FinFETs @ 0.70V) to official ASU ASAP7 BSIM-CMG v107 (ngspice OSDI + KLU).
  2. Runs exact DC operating point (`op` + `alter`) on ALL 20 stratified MNIST test images inside ONE ngspice session (~15s!)
     for RVT, LVT, and SLVT FinFETs + 3-corner PVT (tt, ff, ss)!
  3. Runs full continuous transient (`tran 0.05n 12n`) on 4 representative MNIST images (3 ns window each) to measure
     true BSIM-CMG t95% settling delay and integrated transient energy integral(Vdd*Idd(t) dt) vs EKV!
"""
from __future__ import annotations

import json
import time
from pathlib import Path
import numpy as np

from sim.ekv import get_pdk
from sim.cuda_conv_sim import CudaConvNet
from run_sota_mnist import ARCH_ZOO
from tasks.mnist import load_mnist
from spice_verify.level2_fullchip_spice import eval_dense784_ekv_fast, run_in_eda

OUT_DIR = Path("/home/matt/transistor/spice_verify")


def asap7_finfet_line(inst: str, d: str, g: str, s: str, b: str, is_p: bool, w_um: float, l_um: float, flavor: str = "rvt") -> str:
    model = f"pmos_{flavor}" if is_p else f"nmos_{flavor}"
    legal_ls = [0.020, 0.024, 0.028, 0.036, 0.060, 0.080]
    l_q = min(legal_ls, key=lambda x: abs(x - l_um))
    w_adj = w_um * (l_q / max(l_um, 1e-6))
    nfin = max(1, int(round(w_adj / 0.072)))
    return f"X{inst} {d} {g} {s} {b} {model} l={int(round(l_q*1e3))}n nfin={nfin}"


def export_asap7_dense784_subckt(net: CudaConvNet, flavor: str = "rvt", use_wires: bool = True) -> tuple[str, int, int]:
    tech = net.tech
    d0 = net.descs[0]
    w_all = np.exp(net.log_w.astype(np.float64))
    l_all = np.exp(net.log_l.astype(np.float64))
    act = net.active
    n_in = d0.fan_in

    ports_in = " ".join(f"x{i}" for i in range(n_in))
    ports_out = " ".join(f"vo{c}" for c in range(d0.c_out))
    lines = [f".subckt dense784_asap7 vdd gnd {ports_in} {ports_out}"]

    io = d0.inv_param_off
    wp_i, lp_i = w_all[io], l_all[io]
    wn_i, ln_i = w_all[io + 1], l_all[io + 1]
    cw_inv_f = (tech.c_wire_f_per_um * d0.inv_wire_um if use_wires else 0.0) + d0.inv_load_cap
    rw_inv = (tech.r_wire_ohm_per_um * d0.inv_wire_um) if use_wires else 0.0

    n_mos = 0
    total_fins = 0
    for i in range(n_in):
        inv_node = f"xbi{i}" if rw_inv > 0 else f"xb{i}"
        lp_line = asap7_finfet_line(f"ip{i}", inv_node, f"x{i}", "vdd", "vdd", True, wp_i, lp_i, flavor)
        ln_line = asap7_finfet_line(f"in{i}", inv_node, f"x{i}", "gnd", "gnd", False, wn_i, ln_i, flavor)
        lines.append(lp_line); lines.append(ln_line)
        total_fins += int(lp_line.split("nfin=")[1]) + int(ln_line.split("nfin=")[1])
        n_mos += 2
        if rw_inv > 0:
            lines.append(f"Rwi{i} {inv_node} xb{i} {rw_inv:.2f}")
        lines.append(f"Cwi{i} xb{i} gnd {cw_inv_f:.4e}")

    stride_p = 2 * n_in + 2
    cw_out_f = (tech.c_wire_f_per_um * d0.out_wire_um if use_wires else 0.0) + d0.out_load_cap
    rw_out = (tech.r_wire_ohm_per_um * d0.out_wire_um) if use_wires else 0.0
    for co in range(d0.c_out):
        base = d0.xbar_param_off + co * stride_p
        sum_node = f"vsum{co}" if rw_out > 0 else f"vo{co}"
        for f in range(n_in):
            mp = base + 2 * f
            if act[mp]:
                ln = asap7_finfet_line(f"sp_{co}_{f}", sum_node, f"xb{f}", "vdd", "vdd", True, w_all[mp], l_all[mp], flavor)
                lines.append(ln); total_fins += int(ln.split("nfin=")[1]); n_mos += 1
            mn = base + 2 * f + 1
            if act[mn]:
                ln = asap7_finfet_line(f"sn_{co}_{f}", sum_node, f"x{f}", "gnd", "gnd", False, w_all[mn], l_all[mn], flavor)
                lines.append(ln); total_fins += int(ln.split("nfin=")[1]); n_mos += 1
        bp = base + 2 * n_in
        if act[bp]:
            ln = asap7_finfet_line(f"bp_{co}", sum_node, "gnd", "vdd", "vdd", True, w_all[bp], l_all[bp], flavor)
            lines.append(ln); total_fins += int(ln.split("nfin=")[1]); n_mos += 1
        bn = base + 2 * n_in + 1
        if act[bn]:
            ln = asap7_finfet_line(f"bn_{co}", sum_node, "vdd", "gnd", "gnd", False, w_all[bn], l_all[bn], flavor)
            lines.append(ln); total_fins += int(ln.split("nfin=")[1]); n_mos += 1
        if rw_out > 0:
            lines.append(f"Rwo{co} {sum_node} vo{co} {rw_out:.2f}")
        lines.append(f"Cwo{co} vo{co} gnd {cw_out_f:.4e}")

    lines.append(".ends dense784_asap7")
    return "\n".join(lines), n_mos, total_fins


def run_asap7_op_batch(subckt_file: str, x_imgs: np.ndarray, vdd: float, corner: str = "tt", temp: float = 27.0, tag: str = "asap7_rvt_tt") -> dict:
    """Fast exact DC OP across all B images in ONE ngspice session using alter + op!"""
    B = x_imgs.shape[0]
    v_srcs = [f"Vx{pi} x{pi} 0 0" for pi in range(784)]
    ctrl = [
        "set filetype=ascii",
        "pre_osdi /foss/pdks/asap7/libs.tech/ngspice/osdi/bsimcmg.osdi",
    ]
    for k in range(B):
        for pi in range(784):
            val = float(x_imgs[k, pi]) * vdd
            ctrl.append(f"alter @Vx{pi}[dc] = {val:.4f}")
        ctrl.append("op")
        ctrl.append(f"wrdata op_{tag}_{k}.txt v(vo0) v(vo1) v(vo2) v(vo3) v(vo4) v(vo5) v(vo6) v(vo7) v(vo8) v(vo9) i(Vdd)")
        ctrl.append("destroy all")
    ctrl.append("quit")

    tb = f"""* Fast Batch DC OP ASAP7 7nm BSIM-CMG ({tag}, {B} MNIST imgs)
.lib /foss/pdks/asap7/libs.tech/ngspice/models/asap7.lib {corner}
.temp {temp}
.include {subckt_file}

Vdd vdd 0 {vdd:.4f}
{chr(10).join(v_srcs)}
Xchip vdd 0 {" ".join(f"x{i}" for i in range(784))} {" ".join(f"vo{c}" for c in range(10))} dense784_asap7

.control
{chr(10).join(ctrl)}
.endc
.end
"""
    cir_name = f"tb_op_{tag}.cir"
    (OUT_DIR / cir_name).write_text(tb)
    t0 = time.perf_counter()
    r = run_in_eda(f"ngspice -b {cir_name}", timeout=240)
    dt = time.perf_counter() - t0
    if r.returncode != 0 or not (OUT_DIR / f"op_{tag}_0.txt").exists():
        print(f"[ERR OP {tag}] rc={r.returncode} stderr={r.stderr[-600:]}", flush=True)
        raise SystemExit(1)

    v_ss = np.zeros((B, 10)); p_mw = np.zeros(B)
    for k in range(B):
        d = np.loadtxt(OUT_DIR / f"op_{tag}_{k}.txt")
        v_ss[k] = [d[2 * c + 1] for c in range(10)]
        p_mw[k] = abs(float(d[21])) * vdd * 1e3
    return {"v_ss": v_ss, "p_mw": p_mw, "wall_s": dt}


def run_asap7_tran_subset(subckt_file: str, x_imgs: np.ndarray, vdd: float, corner: str = "tt", temp: float = 27.0,
                          win_ns: float = 2.5, rst_ns: float = 0.5, tag: str = "asap7_rvt_tt") -> dict:
    """Real transient BSIM-CMG on 4 MNIST images (12 ns total -> fast!) for true t95% and integral(Vdd*Idd dt)!"""
    B = x_imgs.shape[0]
    period = rst_ns + win_ns
    t_end = B * period

    v_srcs = []
    for pi in range(784):
        pts = ["0 0"]
        any_nz = False
        for k in range(B):
            val = float(x_imgs[k, pi]) * vdd
            t0 = k * period
            t_step = t0 + rst_ns
            t_hi_end = t0 + period - 0.05
            if val > 1e-4:
                any_nz = True
                pts.append(f"{t_step:.2f}n 0 {t_step+0.03:.2f}n {val:.4f} {t_hi_end:.2f}n {val:.4f} {t0+period:.2f}n 0")
        if not any_nz:
            v_srcs.append(f"Vx{pi} x{pi} 0 0")
        else:
            v_srcs.append(f"Vx{pi} x{pi} 0 PWL({' '.join(pts)})")

    out_txt = f"tr_{tag}.txt"
    tb = f"""* Fast Transient ASAP7 7nm BSIM-CMG ({tag}, {B} imgs, {t_end:.1f}ns)
.lib /foss/pdks/asap7/libs.tech/ngspice/models/asap7.lib {corner}
.temp {temp}
.include {subckt_file}

Vdd vdd 0 {vdd:.4f}
{chr(10).join(v_srcs)}
Xchip vdd 0 {" ".join(f"x{i}" for i in range(784))} {" ".join(f"vo{c}" for c in range(10))} dense784_asap7

.control
set filetype=ascii
pre_osdi /foss/pdks/asap7/libs.tech/ngspice/osdi/bsimcmg.osdi
tran 0.05n {t_end:.2f}n
wrdata {out_txt} v(vo0) v(vo1) v(vo2) v(vo3) v(vo4) v(vo5) v(vo6) v(vo7) v(vo8) v(vo9) i(Vdd)
quit
.endc
.end
"""
    cir_name = f"tb_tr_{tag}.cir"
    (OUT_DIR / cir_name).write_text(tb)
    t0 = time.perf_counter()
    r = run_in_eda(f"ngspice -b {cir_name}", timeout=240)
    dt = time.perf_counter() - t0
    if r.returncode != 0 or not (OUT_DIR / out_txt).exists():
        print(f"[ERR TR {tag}] rc={r.returncode} stderr={r.stderr[-600:]}", flush=True)
        raise SystemExit(1)

    tr = np.loadtxt(OUT_DIR / out_txt)
    t_ns = tr[:, 0] * 1e9
    v_tr = np.column_stack([tr[:, 2 * c + 1] for c in range(10)])
    i_tr = np.abs(tr[:, 21])
    t95 = np.zeros(B); e_pj = np.zeros(B)
    for k in range(B):
        t_step = k * period + rst_ns
        t_done = (k + 1) * period - 0.06
        m_win = (t_ns >= t_step) & (t_ns <= t_done)
        tw = t_ns[m_win] - t_step; vw = v_tr[m_win]; iw = i_tr[m_win]
        v_fin = vw[-1]
        err_max = np.max(np.abs(vw - v_fin[None, :]), axis=1)
        span = max(0.02, float(np.max(np.abs(vw[0] - v_fin))))
        unsettled = np.where(err_max > 0.05 * span)[0]
        t_s = float(tw[unsettled[-1]]) if len(unsettled) else 0.05
        t95[k] = max(0.05, t_s)
        m_int = tw <= max(t_s, 0.10)
        e_pj[k] = float(np.trapezoid(vdd * iw[m_int], tw[m_int] * 1e-9)) * 1e12
    return {"t95_ns": t95, "e_pj": e_pj, "wall_s": dt}


def main() -> None:
    ds = load_mnist(28)
    idxs = []
    for c in range(10):
        idxs.extend(np.where(ds.y_test == c)[0][:2].tolist())
    x_imgs = ds.x_test[idxs]
    y_true = ds.y_test[idxs]

    ckpt_path = "/home/matt/transistor/results/from_rtx3080/asap7_dense784_child_sp05_ule.npz"
    ck = np.load(ckpt_path, allow_pickle=True)
    vdd = float(ck["vdd_nom"])
    tech = get_pdk("asap7", vdd_nom=vdd)
    net = CudaConvNet.create("dense784", (1, 28, 28), ARCH_ZOO["dense784"], np.random.default_rng(0), tech=tech)
    net.active[:] = ck["active"]; net.log_w[:] = ck["log_w"]; net.log_l[:] = ck["log_l"]
    net.refresh_wire_parasitics()

    ekv_res = eval_dense784_ekv_fast(net, x_imgs, use_wires=True)
    ekv_vs = np.array([r["v_out"] for r in ekv_res])
    ekv_preds = np.array([r["pred"] for r in ekv_res])
    ekv_p = np.array([r["p_mW"] for r in ekv_res])
    ekv_t = np.array([r["delay_ns"] for r in ekv_res])
    ekv_e = np.array([r["e_stat_pJ"] for r in ekv_res])

    summary = {"ckpt": ckpt_path, "vdd": vdd, "n_imgs": len(idxs), "flavors": {}, "pvt_rvt": {}}
    for flavor in ["rvt", "lvt", "slvt"]:
        subckt_txt, n_mos, total_fins = export_asap7_dense784_subckt(net, flavor=flavor, use_wires=True)
        sc_name = f"dense784_sp05_asap7_{flavor}.subckt"
        (OUT_DIR / sc_name).write_text(subckt_txt)
        op_sp = run_asap7_op_batch(sc_name, x_imgs, vdd, corner="tt", temp=27.0, tag=f"asap7_{flavor}_tt")
        tr_sp = run_asap7_tran_subset(sc_name, x_imgs[:4], vdd, corner="tt", temp=27.0, tag=f"asap7_{flavor}_tt")
        sp_preds = np.argmax(op_sp["v_ss"], axis=1)
        corr = float(np.corrcoef(ekv_vs.ravel(), op_sp["v_ss"].ravel())[0, 1])
        rmse_mv = 1e3 * float(np.sqrt(np.mean((ekv_vs - op_sp["v_ss"]) ** 2)))
        agree = 100.0 * float(np.mean(ekv_preds == sp_preds))
        acc_ekv = 100.0 * float(np.mean(ekv_preds == y_true))
        acc_sp = 100.0 * float(np.mean(sp_preds == y_true))
        print(f"\n=== LEVEL 2C ASAP7 7nm {flavor.upper()} BSIM-CMG ({len(idxs)} imgs DC + 4 tran, {n_mos:,} FinFETs, {total_fins:,} fins, {op_sp['wall_s']+tr_sp['wall_s']:.1f}s) ===", flush=True)
        print(f"  Pred Agreement (EKV vs CMG): {agree:.1f}% | Acc(EKV)={acc_ekv:.1f}% Acc(CMG)={acc_sp:.1f}%", flush=True)
        print(f"  Output Voltage r={corr:.4f} | RMSE={rmse_mv:.1f} mV ({100*rmse_mv/(1e3*vdd):.1f}% of Vdd)", flush=True)
        print(f"  Mean Power:    EKV={ekv_p.mean():.2f} mW vs CMG={op_sp['p_mw'].mean():.2f} mW (ratio={op_sp['p_mw'].mean()/ekv_p.mean():.2f}x)", flush=True)
        print(f"  Mean t95 (4):  EKV={ekv_t[:4].mean():.2f} ns vs CMG={tr_sp['t95_ns'].mean():.2f} ns (ratio={tr_sp['t95_ns'].mean()/ekv_t[:4].mean():.2f}x)", flush=True)
        print(f"  Mean E (4):    EKV={ekv_e[:4].mean():.1f} pJ vs CMG={tr_sp['e_pj'].mean():.1f} pJ (ratio={tr_sp['e_pj'].mean()/ekv_e[:4].mean():.2f}x)", flush=True)
        summary["flavors"][flavor] = {
            "n_mos": n_mos, "total_fins": total_fins, "pred_agreement_pct": agree,
            "acc_ekv_pct": acc_ekv, "acc_bsimcmg_pct": acc_sp,
            "voltage_corr_r": corr, "voltage_rmse_mV": rmse_mv,
            "mean_power_mW": {"ekv": float(ekv_p.mean()), "bsimcmg": float(op_sp["p_mw"].mean())},
            "mean_delay_ns": {"ekv": float(ekv_t[:4].mean()), "bsimcmg": float(tr_sp["t95_ns"].mean())},
            "mean_energy_pJ": {"ekv": float(ekv_e[:4].mean()), "bsimcmg": float(tr_sp["e_pj"].mean())},
        }

    print("\n=== LEVEL 2C-PVT: REAL 3-CORNER ASAP7 7nm RVT BSIM-CMG (20 MNIST imgs DC + 4 tran) ===", flush=True)
    for corner, temp in [("tt", 27.0), ("ff", -40.0), ("ss", 125.0)]:
        op_sp = run_asap7_op_batch("dense784_sp05_asap7_rvt.subckt", x_imgs, vdd, corner=corner, temp=temp, tag=f"asap7_rvt_{corner}")
        tr_sp = run_asap7_tran_subset("dense784_sp05_asap7_rvt.subckt", x_imgs[:4], vdd, corner=corner, temp=temp, tag=f"asap7_rvt_{corner}")
        sp_preds = np.argmax(op_sp["v_ss"], axis=1)
        acc = 100.0 * float(np.mean(sp_preds == y_true))
        agree = 100.0 * float(np.mean(sp_preds == ekv_preds))
        print(f"  Corner {corner.upper():2s} @ {temp:5.0f}C : Acc={acc:5.1f}% Agree={agree:5.1f}% | P={op_sp['p_mw'].mean():5.2f}mW | t95={tr_sp['t95_ns'].mean():4.2f}ns | E={tr_sp['e_pj'].mean():5.2f}pJ", flush=True)
        summary["pvt_rvt"][f"{corner}_{int(temp)}C"] = {
            "acc_pct": acc, "agree_pct": agree, "power_mW": float(op_sp["p_mw"].mean()),
            "t95_ns": float(tr_sp["t95_ns"].mean()), "energy_pJ": float(tr_sp["e_pj"].mean()),
        }

    (OUT_DIR / "level2_asap7_summary.json").write_text(json.dumps(summary, indent=2))
    print("\n[SAVED] spice_verify/level2_asap7_summary.json", flush=True)


if __name__ == "__main__":
    main()
