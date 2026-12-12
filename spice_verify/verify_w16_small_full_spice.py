#!/usr/bin/env python3
"""LARGE-SAMPLE REAL NGSPICE VERIFICATION OF OUR NEW WAVE-16 BSIM-LUT-TRAINED SMALL MODELS!

Verifies that accuracy, MC accuracy percentiles (P95/P50/P10/P05/Worst), power, delay, and energy
predicted by our 100%-SPICE-grounded BSIM 3D LUT simulator HOLD under large-sample real foundry ngspice:
  - ASAP7 7nm BSIM-CMG (w16_asap7_dense784_sp05.npz, legal FinFET L in {20,24,28,36,60,80}nm):
      * 500 stratified MNIST test images in real ngspice BSIM-CMG TT (re-measuring exact sigma_sim after L-snapping!)
      * 20-die x 100-image (= 2,000 real ngspice mm=1 BSIM-CMG inferences across TT/FF/SS!) MC accuracy percentiles
      * 6-image real ngspice transient for exact t95% and energy vs calibrated BSIM-LUT!
  - PTM65 65nm BSIM4 (w16_ptm65_dense784_sp05.npz):
      * 200 stratified MNIST test images in real ngspice BSIM4 TT + 6-image transient!
  - SKY130A 130nm LVT BSIM4 (w16_sky130_dense784_sp05.npz, DRC-legal L_p >= 0.35um):
      * 100 stratified MNIST test images in real ngspice SKY130A LVT TT + 4-image transient!
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import subprocess
import time
from pathlib import Path
import numpy as np

from sim.ekv import get_pdk
from sim.cuda_conv_sim import CudaConvNet
from run_sota_mnist import ARCH_ZOO
from tasks.mnist import load_mnist
from spice_verify.measure_lut_sigma_sim import eval_lut_cpu_exact

BASE = Path("/home/matt/transistor/spice_verify/w16_small_verify")
BASE.mkdir(parents=True, exist_ok=True)
LUT_DIR = Path("/home/matt/transistor/sim/bsim_luts")


def run_in_eda(cmd: str, timeout: int = 1200) -> subprocess.CompletedProcess:
    return subprocess.run(
        [
            "docker", "run", "--rm", "--user", "1000:1000",
            "-v", "/home/matt/transistor:/work",
            "-w", "/work/spice_verify/w16_small_verify",
            "hpretl/iic-osic-tools:latest", "--skip", "bash", "-lc", cmd,
        ],
        capture_output=True, text=True, timeout=timeout,
    )


def ensure_spiceinit() -> None:
    src = Path("/home/matt/transistor/spice_verify/.spiceinit")
    dst = BASE / ".spiceinit"
    if src.exists() and not dst.exists():
        dst.write_text(src.read_text())


def stratified_indices(y: np.ndarray, n_total: int) -> np.ndarray:
    per_c = n_total // 10
    idxs = []
    for c in range(10):
        idxs.extend(np.where(y == c)[0][:per_c].tolist())
    return np.array(idxs, dtype=np.int64)


def emit_netlist_body(net: CudaConvNet, pdk: str, mm: bool = False) -> tuple[list[str], list[int]]:
    d0 = net.descs[0]
    w_all = np.exp(net.log_w.astype(np.float64))
    l_all = np.exp(net.log_l.astype(np.float64))
    act = net.active
    stride_p = 2 * d0.fan_in + 2
    used_p, used_x = set(), set()
    for co in range(10):
        base = d0.xbar_param_off + co * stride_p
        for f in range(d0.fan_in):
            if act[base + 2 * f]: used_p.add(f); used_x.add(f)
            if act[base + 2 * f + 1]: used_x.add(f)
    used_x_s = sorted(used_x)

    def dev_line(name: str, d: str, g: str, s: str, b: str, is_p: bool, w_um: float, l_um: float) -> str:
        if pdk == "asap7":
            nfin = max(1, int(round(w_um / 0.072)))
            lnm = min((20, 24, 28, 36, 60, 80), key=lambda x: abs(x - l_um * 1000.0))
            mod = "pmos_rvt" if is_p else "nmos_rvt"
            mm_s = " mm=1" if mm else ""
            return f"X{name} {d} {g} {s} {b} {mod} l={lnm}n nfin={nfin}{mm_s}"
        elif pdk == "ptm65":
            mod = "pmos" if is_p else "nmos"
            return f"M{name} {d} {g} {s} {b} {mod} w={w_um:.4f}u l={l_um:.4f}u ad={w_um*0.2:.4f}p as={w_um*0.2:.4f}p pd={2*w_um+0.4:.3f}u ps={2*w_um+0.4:.3f}u"
        else:
            mod = "sky130_fd_pr__pfet_01v8_lvt" if is_p else "sky130_fd_pr__nfet_01v8_lvt"
            l_use = max(0.35, l_um) if is_p else max(0.15, l_um)
            return f"X{name} {d} {g} {s} {b} {mod} w={w_um:.4f} l={l_use:.4f} nf=1 ad={w_um*0.29:.4f} as={w_um*0.29:.4f} pd={2*w_um+0.58:.3f} ps={2*w_um+0.58:.3f}"

    lines = []
    io = d0.inv_param_off
    for f in sorted(used_p):
        lines.append(dev_line(f"ip_{f}", f"xb{f}", f"x{f}", "vdd", "vdd", True, w_all[io], l_all[io]))
        lines.append(dev_line(f"in_{f}", f"xb{f}", f"x{f}", "0", "0", False, w_all[io + 1], l_all[io + 1]))
    c_load_f = net.tech.out_load_cap_f * 1e15
    for co in range(10):
        base = d0.xbar_param_off + co * stride_p
        lines.append(f"Cload{co} y{co} 0 {c_load_f:.2f}f")
        for f in range(d0.fan_in):
            if act[base + 2 * f]:
                lines.append(dev_line(f"p_{co}_{f}", f"y{co}", f"xb{f}", "vdd", "vdd", True, w_all[base + 2 * f], l_all[base + 2 * f]))
            if act[base + 2 * f + 1]:
                lines.append(dev_line(f"n_{co}_{f}", f"y{co}", f"x{f}", "0", "0", False, w_all[base + 2 * f + 1], l_all[base + 2 * f + 1]))
        if act[base + 2 * d0.fan_in]:
            lines.append(dev_line(f"bp_{co}", f"y{co}", "0", "vdd", "vdd", True, w_all[base + 2 * d0.fan_in], l_all[base + 2 * d0.fan_in]))
        if act[base + 2 * d0.fan_in + 1]:
            lines.append(dev_line(f"bn_{co}", f"y{co}", "vdd", "0", "0", False, w_all[base + 2 * d0.fan_in + 1], l_all[base + 2 * d0.fan_in + 1]))
    return lines, used_x_s


def run_op_chunk(
    pdk: str, vdd: float, body_lines: list[str], used_x: list[int],
    x_chunk: np.ndarray, corner: str, temp: float, tag: str, seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if pdk == "asap7":
        lib = f".lib /foss/pdks/asap7/libs.tech/ngspice/models/asap7.lib {corner}"
        osdi = "pre_osdi /foss/pdks/asap7/libs.tech/ngspice/osdi/bsimcmg.osdi"
    elif pdk == "ptm65":
        lib = ".include ../models/65nm_bulk.pm"
        osdi = ""
    else:
        lib = f".lib /foss/pdks/sky130A/libs.tech/ngspice/sky130.lib.spice {corner}"
        osdi = ""
    seed_line = [f".option seed={seed}"] if seed is not None else []
    lines = [f"* {tag}", *seed_line, lib, f".temp {temp}", f"Vdd vdd 0 {vdd}", *body_lines]
    for f in used_x:
        lines.append(f"Vx{f} x{f} 0 0")
    ctrl = [".control", "set filetype=ascii"]
    if seed is not None:
        ctrl.append(f"set rndseed={seed}")
    if osdi:
        ctrl.append(osdi)
    outs = " ".join(f"v(y{c})" for c in range(10))
    missing = [k for k in range(len(x_chunk)) if not (BASE / f"op_{tag}_{k}.txt").exists()]
    if missing:
        for k in missing:
            for f in used_x:
                ctrl.append(f"alter Vx{f} = {float(x_chunk[k, f]) * vdd:.5f}")
            ctrl.append("op")
            ctrl.append(f"wrdata op_{tag}_{k}.txt {outs} i(Vdd)")
        ctrl.extend(["quit", ".endc", ".end"])
        cir = f"tb_{tag}.cir"
        (BASE / cir).write_text("\n".join(lines + ctrl) + "\n")
        r = run_in_eda(f"ngspice -b {cir}")
        if r.returncode != 0:
            raise RuntimeError(f"ngspice {tag} failed: {r.stderr[-400:]}")
    V = np.zeros((len(x_chunk), 10), dtype=np.float64)
    P = np.zeros(len(x_chunk), dtype=np.float64)
    for k in range(len(x_chunk)):
        row = np.loadtxt(BASE / f"op_{tag}_{k}.txt")
        for c in range(10):
            V[k, c] = row[2 * c + 1]
        P[k] = abs(row[2 * 10 + 1]) * vdd * 1e3  # mW
    return V, P


def run_tran_batch(
    pdk: str, vdd: float, body_lines: list[str], used_x: list[int],
    x_tr: np.ndarray, tag: str, win_ns: float, dt_ns: float,
) -> dict:
    if pdk == "asap7":
        lib = ".lib /foss/pdks/asap7/libs.tech/ngspice/models/asap7.lib tt"
        osdi = "pre_osdi /foss/pdks/asap7/libs.tech/ngspice/osdi/bsimcmg.osdi"
    elif pdk == "ptm65":
        lib = ".include ../models/65nm_bulk.pm"
        osdi = ""
    else:
        lib = ".lib /foss/pdks/sky130A/libs.tech/ngspice/sky130.lib.spice tt"
        osdi = ""
    lines = [f"* tran {tag}", lib, ".temp 27", f"Vdd vdd 0 {vdd}", *body_lines]
    n = len(x_tr)
    for f in used_x:
        pts = ["0 0"]
        for k in range(n):
            t0 = k * win_ns + 0.05
            t1 = (k + 1) * win_ns
            v = float(x_tr[k, f]) * vdd
            pts.append(f"{t0:.3f}n {v:.4f}")
            pts.append(f"{t1:.3f}n {v:.4f}")
        lines.append(f"Vx{f} x{f} 0 PWL({' '.join(pts)})")
    outs = " ".join(f"v(y{c})" for c in range(10))
    lines.extend([
        ".control", "set filetype=ascii", osdi,
        f"tran {dt_ns}n {n * win_ns:.2f}n",
        f"wrdata tr_{tag}.txt {outs} i(Vdd)",
        "quit", ".endc", ".end",
    ])
    cir = f"tb_tr_{tag}.cir"
    (BASE / cir).write_text("\n".join(lines) + "\n")
    run_in_eda(f"ngspice -b {cir}")
    tr = np.loadtxt(BASE / f"tr_{tag}.txt")
    t_ns = tr[:, 0] * 1e9
    v_tr = np.column_stack([tr[:, 2 * c + 1] for c in range(10)])
    i_dd = np.abs(tr[:, 2 * 10 + 1])
    t95s, es = [], []
    for k in range(n):
        m = (t_ns >= k * win_ns) & (t_ns <= (k + 1) * win_ns)
        tw = t_ns[m] - k * win_ns
        vw = v_tr[m]; iw = i_dd[m]
        dv = np.max(np.abs(vw - vw[-1]), axis=1)
        rng = np.max(np.abs(vw[0] - vw[-1]))
        uns = np.where(dv > 0.05 * max(0.05, rng))[0]
        t95 = float(tw[uns[-1]]) if len(uns) else 0.05
        t95s.append(t95)
        ms = tw <= max(t95, 0.1)
        es.append(float(np.trapezoid(vdd * iw[ms], tw[ms] * 1e-9)) * 1e12)
    return {"t95_mean_ns": float(np.mean(t95s)), "energy_mean_pJ": float(np.mean(es))}


def verify_pdk(pdk: str, n_tt: int, n_mc_dies: int, n_mc_imgs: int, ds) -> dict:
    t0 = time.perf_counter()
    ck_path = Path(f"/home/matt/transistor/results/wave16_small/w16_{pdk}_dense784_sp05.npz")
    meta = json.loads(Path(f"/home/matt/transistor/results/wave16_small/w16_{pdk}_dense784_sp05.json").read_text())
    ck = np.load(ck_path, allow_pickle=True)
    vdd = float(ck["vdd_nom"])
    tech = get_pdk(pdk, vdd_nom=vdd)
    net = CudaConvNet.create("dense784", (1, 28, 28), ARCH_ZOO["dense784"], np.random.default_rng(0), tech=tech)
    net.active[:] = ck["active"]; net.log_w[:] = ck["log_w"]; net.log_l[:] = ck["log_l"]
    net.refresh_wire_parasitics()

    lut_map = {
        "asap7": LUT_DIR / "bsim_lut_asap7_rvt_tt_27C.npz",
        "ptm65": LUT_DIR / "bsim_lut_ptm65_tt_27C.npz",
        "sky130": LUT_DIR / "bsim_lut_sky130_lvt_tt_27C.npz",
    }
    idxs = stratified_indices(ds.y_test, n_tt)
    x_tt, y_tt = ds.x_test[idxs], ds.y_test[idxs]
    v_lut = eval_lut_cpu_exact(net, lut_map[pdk], x_tt)["v_out"]
    p_lut = np.argmax(v_lut, axis=1)

    body_tt, used_x = emit_netlist_body(net, pdk, mm=False)
    print(f"\n=== VERIFYING NEW W16 {pdk.upper()} SMALL MODEL IN REAL NGSPICE ({n_tt} TT imgs, {n_mc_dies}x{n_mc_imgs} MC) ===", flush=True)
    # Split n_tt across 5 parallel ngspice workers!
    n_workers = 5
    splits = np.array_split(np.arange(n_tt), n_workers)
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        futs = [
            ex.submit(run_op_chunk, pdk, vdd, body_tt, used_x, x_tt[sp], "tt", 27.0, f"{pdk}_tt_c{ci}")
            for ci, sp in enumerate(splits)
        ]
        res_chunks = [f.result() for f in futs]
    v_sp = np.vstack([r[0] for r in res_chunks])
    p_sp = np.concatenate([r[1] for r in res_chunks])
    pred_sp = np.argmax(v_sp, axis=1)

    acc_lut = 100.0 * float(np.mean(p_lut == y_tt))
    acc_sp = 100.0 * float(np.mean(pred_sp == y_tt))
    agr = 100.0 * float(np.mean(p_lut == pred_sp))
    diff_mv = (v_lut - v_sp) * 1e3
    r_val = float(np.corrcoef(v_lut.ravel(), v_sp.ravel())[0, 1])
    rmse_mv = float(np.sqrt(np.mean(diff_mv ** 2)))
    gbias_mv = float(np.mean(diff_mv))
    nbias_std_mv = float(np.std(np.mean(diff_mv, axis=0)))

    # Transient check (6 imgs for ASAP7/PTM65, 4 imgs for SKY130)
    win_ns, dt_ns, n_tr = (2.0, 0.01, 6) if pdk == "asap7" else ((4.0, 0.02, 6) if pdk == "ptm65" else (15.0, 0.05, 4))
    tr_res = run_tran_batch(pdk, vdd, body_tt, used_x, x_tt[:n_tr], f"{pdk}_tt", win_ns, dt_ns)

    print(
        f"  [{pdk.upper()} {n_tt}-IMG REAL NGSPICE TT]\n"
        f"    Accuracy:  BSIM-LUT={acc_lut:.2f}% vs Real ngspice={acc_sp:.2f}% | Agree={agr:.2f}% (10k LUT TT={meta['tt_acc']:.2f}%)\n"
        f"    Fidelity:  r={r_val:.6f} | sigma_sim RMSE={rmse_mv:.2f}mV | GlobalBias={gbias_mv:+.2f}mV | PerNeuronBiasStd={nbias_std_mv:.2f}mV\n"
        f"    Metrics:   Power: LUT={meta['tt_power_mW']:.2f}mW vs ngspice={p_sp.mean():.2f}mW | "
        f"Delay: LUT={meta['tt_delay_ns']:.2f}ns vs ngspice t95={tr_res['t95_mean_ns']:.2f}ns | "
        f"Energy: LUT={meta['tt_energy_pJ']:.2f}pJ vs ngspice={tr_res['energy_mean_pJ']:.2f}pJ",
        flush=True,
    )

    out = {
        "pdk": pdk, "vdd": vdd, "n_tt_imgs": n_tt,
        "lut_acc_subset": acc_lut, "spice_acc_subset": acc_sp, "agree_pct": agr,
        "lut_acc_10k": meta["tt_acc"], "r": r_val,
        "sigma_sim_rmse_mV": rmse_mv, "global_bias_mV": gbias_mv, "per_neuron_bias_std_mV": nbias_std_mv,
        "lut_power_mW": meta["tt_power_mW"], "spice_power_mW": float(p_sp.mean()),
        "lut_delay_ns": meta["tt_delay_ns"], "spice_t95_ns": tr_res["t95_mean_ns"],
        "lut_energy_pJ": meta["tt_energy_pJ"], "spice_energy_pJ": tr_res["energy_mean_pJ"],
    }

    # Large-sample Real ngspice Pelgrom MC (mm=1) for ASAP7 (native BSIM-CMG mismatch!)
    if n_mc_dies > 0 and pdk == "asap7":
        body_mm, _ = emit_netlist_body(net, pdk, mm=True)
        mc_idxs = stratified_indices(ds.y_test, n_mc_imgs)
        x_mc, y_mc = ds.x_test[mc_idxs], ds.y_test[mc_idxs]
        die_plan = [("tt", 27.0)] * (n_mc_dies - 6) + [("ff", -40.0)] * 3 + [("ss", 125.0)] * 3
        print(f"  Running {n_mc_dies}-die x {n_mc_imgs}-img ({n_mc_dies*n_mc_imgs:,} real ngspice mm=1 inferences)...", flush=True)
        def _one_die(di, c, t):
            vd, pd = run_op_chunk(pdk, vdd, body_mm, used_x, x_mc, c, t, f"{pdk}_mc2_d{di}", seed=5001 + di * 37)
            acc = 100.0 * float(np.mean(np.argmax(vd, axis=1) == y_mc))
            return {"die": di, "corner": c, "temp": t, "acc": acc, "power_mW": float(pd.mean())}
        with ThreadPoolExecutor(max_workers=10) as ex:
            futs = [ex.submit(_one_die, i, c, t) for i, (c, t) in enumerate(die_plan)]
            rows = [f.result() for f in futs]
        accs = np.array([r["acc"] for r in rows])
        mc_stat = {
            "n_dies": n_mc_dies, "n_imgs": n_mc_imgs, "total_inferences": n_mc_dies * n_mc_imgs,
            "mean": float(np.mean(accs)), "std": float(np.std(accs)),
            "p95": float(np.percentile(accs, 95)), "p50": float(np.percentile(accs, 50)),
            "p10": float(np.percentile(accs, 10)), "p05": float(np.percentile(accs, 5)),
            "worst": float(np.min(accs)), "rows": rows,
        }
        print(
            f"  [ASAP7 REAL NGSPICE {n_mc_dies}-DIE x {n_mc_imgs}-IMG MC ({n_mc_dies*n_mc_imgs:,} infs)]\n"
            f"    Real SPICE MC: Mean={mc_stat['mean']:.2f}% P95={mc_stat['p95']:.2f}% P50={mc_stat['p50']:.2f}% "
            f"P10={mc_stat['p10']:.2f}% P05={mc_stat['p05']:.2f}% Worst={mc_stat['worst']:.2f}%\n"
            f"    vs BSIM-LUT MC: Mean={meta['mc30_nominal']['mean_acc']:.2f}% P50={meta['mc30_nominal']['p50_acc']:.2f}% "
            f"P05={meta['mc30_nominal']['p05_acc']:.2f}% Worst={meta['mc30_nominal']['worst_acc']:.2f}%",
            flush=True,
        )
        out["spice_mc"] = mc_stat

    print(f"  [{pdk.upper()} verify done in {time.perf_counter()-t0:.1f}s]", flush=True)
    (BASE / f"verify_w16_{pdk}.json").write_text(json.dumps(out, indent=2))
    return out


def main() -> None:
    ensure_spiceinit()
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdks", nargs="+", default=["ptm65", "sky130", "asap7"])
    args = ap.parse_args()
    ds = load_mnist(28)
    cfgs = {
        "asap7": (500, 20, 100),   # 500 TT + 20-die x 100-img = 2,500 real ngspice BSIM-CMG inferences!
        "ptm65": (200, 0, 0),      # 200 TT real ngspice BSIM4 inferences + 6-img transient!
        "sky130": (100, 0, 0),     # 100 TT real ngspice SKY130A LVT BSIM4 inferences + 4-img transient!
    }
    all_out = {}
    for p in args.pdks:
        all_out[p] = verify_pdk(p, *cfgs[p], ds)
    (BASE / f"verify_w16_{'_'.join(args.pdks)}.json").write_text(json.dumps(all_out, indent=2))


if __name__ == "__main__":
    main()
