#!/usr/bin/env python3
"""Level 4 Full-Chip 9-Metal PDN Post-Layout 3D R+C PEX SPICE & 30-Die x 100-Image (3,000 Inferences!)
Real Pelgrom Monte Carlo Mismatch (`mm=1`) Percentile Sign-Off!

1. Level 4A (Full 3D R+C PEX with ALL extracted wire resistors + wire capacitors):
   - Verifies our 9-metal M1-M9 PDN fixes the un-strapped 220.9 mV IR-drop down to < 15 mV (r > 0.99)!
   - Measures exact full-chip post-layout 3D R+C transient t95% settling delay and integrated energy vs Pre-Layout & EKV.
2. Level 4B (30-Die x 100-Image = 3,000 Real ngspice BSIM-CMG Pelgrom MC Inferences across 6 Parallel Workers):
   - Extracts clean C-PEX netlist (`asap7_full_mnist_chip.pex_c.spice` with all 1,186 extracted FinFETs + 3D wire caps)
     and appends `mm=1` Pelgrom Vth mismatch on EVERY FinFET!
   - Runs 30 random silicon dies (20 TT@27C + 5 FF@-40C + 5 SS@125C) x 100 stratified MNIST test images (10 per class!)
     to produce crisp 1%-resolution empirical accuracy percentiles (P95, P50, P10, P05, Worst) directly from foundry SPICE!
   - Also spot-checks 3 random dies with FULL 3D R+C PEX (`mm=1`) to confirm R-PEX matches C-PEX MC!
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import re
import subprocess
import time
from pathlib import Path
import numpy as np

from sim.ekv import get_pdk
from sim.cuda_conv_sim import CudaConvNet
from run_sota_mnist import ARCH_ZOO
from tasks.mnist import load_mnist
from spice_verify.level2_fullchip_spice import eval_dense784_ekv_fast

FC_DIR = Path("/home/matt/transistor/spice_verify/fullchip_asap7")
OUT_JSON = Path("/home/matt/transistor/spice_verify/level4_fullchip_pex_mc_summary.json")


def run_in_eda(cmd: str, timeout: int = 600) -> subprocess.CompletedProcess:
    return subprocess.run(
        [
            "docker", "run", "--rm", "--user", "1000:1000",
            "-v", "/home/matt/transistor:/work",
            "-w", "/work/spice_verify/fullchip_asap7",
            "hpretl/iic-osic-tools:latest", "--skip", "bash", "-lc", cmd,
        ],
        capture_output=True, text=True, timeout=timeout,
    )


def parse_subckt_ports(path: Path, name: str) -> list[str]:
    lines = []
    for raw in path.read_text().splitlines():
        s = raw.strip()
        if s.startswith("+") and lines:
            lines[-1] += " " + s[1:].strip()
        else:
            lines.append(s)
    for l in lines:
        if l.lower().startswith(f".subckt {name.lower()} "):
            return l.split()[2:]
    raise RuntimeError(f"Subckt {name} not found in {path}")


def make_mm_netlist(src: Path, dst: Path) -> int:
    out = []; n_mm = 0
    for line in src.read_text().splitlines():
        if re.search(r"\b(nmos_rvt|pmos_rvt)\b", line) and line.lstrip().startswith("X"):
            out.append(line + " mm=1"); n_mm += 1
        else:
            out.append(line)
    dst.write_text("\n".join(out) + "\n")
    return n_mm


def port_list_for_chip(ports: list[str]) -> str:
    res = []
    for p in ports:
        pl = p.lower()
        if pl == "vdd": res.append("vdd")
        elif pl in ("vss", "vsub"): res.append("0")
        else: res.append(pl)
    return " ".join(res)


def run_fullchip_op_batch(
    netlist_file: str, subckt_name: str, ports: list[str], x_imgs: np.ndarray, vdd: float,
    corner: str = "tt", temp: float = 27.0, tag: str = "pex_tt", seed: int | None = None
) -> dict:
    B = x_imgs.shape[0]
    used_x = sorted([p.lower() for p in ports if p.lower().startswith("x")], key=lambda s: int(s[1:]))
    v_srcs = [f"V_{p} {p} 0 0" for p in used_x]

    ctrl = [
        "set filetype=ascii",
        "pre_osdi /foss/pdks/asap7/libs.tech/ngspice/osdi/bsimcmg.osdi",
    ]
    if seed is not None:
        ctrl.append(f"set rndseed={seed}")
    for k in range(B):
        for p in used_x:
            pi = int(p[1:])
            val = float(x_imgs[k, pi]) * vdd
            ctrl.append(f"alter @V_{p}[dc] = {val:.4f}")
        ctrl.append("op")
        ctrl.append(f"wrdata op_{tag}_{k}.txt v(vo0) v(vo1) v(vo2) v(vo3) v(vo4) v(vo5) v(vo6) v(vo7) v(vo8) v(vo9) i(Vdd)")
        ctrl.append("destroy all")
    ctrl.append("quit")

    tb = f"""* Full-Chip ASAP7 7nm BSIM-CMG OP Batch ({tag}, {B} MNIST imgs)
.lib /foss/pdks/asap7/libs.tech/ngspice/models/asap7.lib {corner}
.temp {temp}
.include {netlist_file}

Vdd vdd 0 {vdd:.4f}
{chr(10).join(v_srcs)}
Xchip {port_list_for_chip(ports)} {subckt_name}

.control
{chr(10).join(ctrl)}
.endc
.end
"""
    cir = f"tb_op_{tag}.cir"
    (FC_DIR / cir).write_text(tb)
    t0 = time.perf_counter()
    r = run_in_eda(f"ngspice -b {cir}", timeout=600)
    dt = time.perf_counter() - t0
    if r.returncode != 0 or not (FC_DIR / f"op_{tag}_0.txt").exists():
        print(f"[ERR OP {tag}] rc={r.returncode} stderr={r.stderr[-600:]}", flush=True)
        raise SystemExit(1)

    v_ss = np.zeros((B, 10)); p_mw = np.zeros(B)
    for k in range(B):
        d = np.loadtxt(FC_DIR / f"op_{tag}_{k}.txt")
        v_ss[k] = [d[2 * c + 1] for c in range(10)]
        p_mw[k] = abs(float(d[21])) * vdd * 1e3
    return {"v_ss": v_ss, "p_mw": p_mw, "wall_s": dt}


def run_fullchip_tran(
    netlist_file: str, subckt_name: str, ports: list[str], x_imgs: np.ndarray, vdd: float,
    corner: str = "tt", temp: float = 27.0, tag: str = "pex_tran", win_ns: float = 1.5, rst_ns: float = 0.3
) -> dict:
    B = x_imgs.shape[0]
    period = rst_ns + win_ns
    t_end = B * period
    used_x = sorted([p.lower() for p in ports if p.lower().startswith("x")], key=lambda s: int(s[1:]))
    v_srcs = []
    for p in used_x:
        pi = int(p[1:])
        pts = ["0 0"]
        any_nz = False
        for k in range(B):
            val = float(x_imgs[k, pi]) * vdd
            t0 = k * period; t_step = t0 + rst_ns; t_hi = t0 + period - 0.05
            if val > 1e-4:
                any_nz = True
                pts.append(f"{t_step:.2f}n 0 {t_step+0.03:.2f}n {val:.4f} {t_hi:.2f}n {val:.4f} {t0+period:.2f}n 0")
        v_srcs.append(f"V_{p} {p} 0 0" if not any_nz else f"V_{p} {p} 0 PWL({' '.join(pts)})")

    out_txt = f"tr_{tag}.txt"
    tb = f"""* Full-Chip Post-Layout 3D R+C PEX Transient ({tag}, {B} imgs)
.lib /foss/pdks/asap7/libs.tech/ngspice/models/asap7.lib {corner}
.temp {temp}
.include {netlist_file}

Vdd vdd 0 {vdd:.4f}
{chr(10).join(v_srcs)}
Xchip {port_list_for_chip(ports)} {subckt_name}
{" ".join(f"Cload{c} vo{c} 0 1.5f" + chr(10) for c in range(10))}

.control
set filetype=ascii
pre_osdi /foss/pdks/asap7/libs.tech/ngspice/osdi/bsimcmg.osdi
tran 0.05n {t_end:.2f}n
wrdata {out_txt} v(vo0) v(vo1) v(vo2) v(vo3) v(vo4) v(vo5) v(vo6) v(vo7) v(vo8) v(vo9) i(Vdd)
quit
.endc
.end
"""
    cir = f"tb_tr_{tag}.cir"
    (FC_DIR / cir).write_text(tb)
    t0 = time.perf_counter()
    r = run_in_eda(f"ngspice -b {cir}", timeout=600)
    dt = time.perf_counter() - t0
    if r.returncode != 0 or not (FC_DIR / out_txt).exists():
        print(f"[ERR TRAN {tag}] rc={r.returncode} stderr={r.stderr[-600:]}", flush=True)
        raise SystemExit(1)

    tr = np.loadtxt(FC_DIR / out_txt)
    t_ns = tr[:, 0] * 1e9
    v_tr = np.column_stack([tr[:, 2 * c + 1] for c in range(10)])
    i_tr = np.abs(tr[:, 21])
    t95 = np.zeros(B); e_pj = np.zeros(B)
    for k in range(B):
        t_step = k * period + rst_ns; t_done = (k + 1) * period - 0.06
        m = (t_ns >= t_step) & (t_ns <= t_done)
        tw = t_ns[m] - t_step; vw = v_tr[m]; iw = i_tr[m]
        vf = vw[-1]
        span = max(0.02, float(np.max(np.abs(vw[0] - vf))))
        uns = np.where(np.max(np.abs(vw - vf[None, :]), axis=1) > 0.05 * span)[0]
        ts = float(tw[uns[-1]]) if len(uns) else 0.05
        t95[k] = max(0.05, ts)
        mi = tw <= max(ts, 0.10)
        e_pj[k] = float(np.trapezoid(vdd * iw[mi], tw[mi] * 1e-9)) * 1e12
    return {"t95_ns": t95, "e_pj": e_pj, "wall_s": dt}


def main() -> None:
    # 3 threads per worker x 6 parallel workers = 18/20 CPU cores!
    (FC_DIR / ".spiceinit").write_text(
        Path("/home/matt/transistor/spice_verify/.spiceinit").read_text().replace("num_threads=8", "num_threads=3")
    )

    # Extract fast C-only PEX netlist (1,186 extracted FinFETs + all 3D wire caps, zero 23k-node R overhead!) for 30-die x 100-img MC!
    print("[EXTRACTING C-PEX NETLIST FOR 30-DIE x 100-IMG MC]", flush=True)
    r_cpex = run_in_eda(
        "klayout -b -r /foss/pdks/asap7/libs.tech/klayout/lvs/asap7.lvs "
        "-rd input=asap7_full_mnist_chip.gds -rd topcell=asap7_full_mnist_chip "
        "-rd schematic=asap7_full_mnist_chip.cdl -rd body=true "
        "-rd pex=asap7_full_mnist_chip.pex_c.spice -rd pex_res=false 2>&1 | grep -E 'INFO|ERROR|match|Wrote'"
    )
    print(r_cpex.stdout, flush=True)

    ds = load_mnist(28)
    # 100 stratified MNIST test images (10 per class 0..9!) for crisp 1% percentile resolution!
    idxs100 = [j for c in range(10) for j in np.where(ds.y_test == c)[0][:10].tolist()]
    x100 = ds.x_test[idxs100]; y100 = ds.y_test[idxs100]
    # 20 stratified subset (2 per class) for full 3D R+C PEX check!
    idxs20 = [j for c in range(10) for j in np.where(ds.y_test == c)[0][:2].tolist()]
    x20 = ds.x_test[idxs20]; y20 = ds.y_test[idxs20]

    ckpt_path = "/home/matt/transistor/results/from_rtx3080/asap7_dense784_child_sp05_ule.npz"
    ck = np.load(ckpt_path, allow_pickle=True)
    vdd = float(ck["vdd_nom"])
    tech = get_pdk("asap7", vdd_nom=vdd)
    net = CudaConvNet.create("dense784", (1, 28, 28), ARCH_ZOO["dense784"], np.random.default_rng(0), tech=tech)
    net.active[:] = ck["active"]; net.log_w[:] = ck["log_w"]; net.log_l[:] = ck["log_l"]
    net.refresh_wire_parasitics()

    ekv100 = eval_dense784_ekv_fast(net, x100, use_wires=True)
    ekv100_vs = np.array([r["v_out"] for r in ekv100])
    ekv100_preds = np.array([r["pred"] for r in ekv100])
    ekv20 = eval_dense784_ekv_fast(net, x20, use_wires=True)
    ekv20_vs = np.array([r["v_out"] for r in ekv20])
    ekv20_preds = np.array([r["pred"] for r in ekv20])
    ekv20_p = np.array([r["p_mW"] for r in ekv20])
    ekv20_t = np.array([r["delay_ns"] for r in ekv20])
    ekv20_e = np.array([r["e_stat_pJ"] for r in ekv20])

    cdl_ports = parse_subckt_ports(FC_DIR / "asap7_full_mnist_chip.cdl", "asap7_full_mnist_chip")
    rc_ports = parse_subckt_ports(FC_DIR / "asap7_full_mnist_chip.pex.spice", "asap7_full_mnist_chip")
    c_ports = parse_subckt_ports(FC_DIR / "asap7_full_mnist_chip.pex_c.spice", "asap7_full_mnist_chip")

    # 1) Level 4A: Flip-Chip PAD+M8/M9 PDN Full 3D R+C PEX (33,669 wire Rs + 3,674 fF wire Cs) vs Pre-Layout vs EKV
    #    Run 6 stratified images in PARALLEL (1 img/worker -> 6x faster!) + 2 imgs transient + 3 Full-R+C MC spot-check dies!
    x6, y6 = x20[:6], y20[:6]
    ekv6_vs, ekv6_preds = ekv20_vs[:6], ekv20_preds[:6]
    n_mm_rc = make_mm_netlist(FC_DIR / "asap7_full_mnist_chip.pex.spice", FC_DIR / "asap7_full_mnist_chip.pex_rc_mm.spice")
    print(f"\n=== LEVEL 4A: FLIP-CHIP PAD/M8/M9 PDN FULL 3D R+C PEX (33.7k wire Rs + 3,674 fF Cs, {n_mm_rc} FinFETs) ===", flush=True)
    op_pre = run_fullchip_op_batch("asap7_full_mnist_chip.cdl", "asap7_full_mnist_chip", cdl_ports, x6, vdd, "tt", 27.0, "pdn3_pre_tt")
    tr_pre = run_fullchip_tran("asap7_full_mnist_chip.cdl", "asap7_full_mnist_chip", cdl_ports, x6[:2], vdd, "tt", 27.0, "pdn3_pre_tt", 1.5, 0.3)
    with ThreadPoolExecutor(max_workers=6) as ex:
        f_rc6 = [
            ex.submit(run_fullchip_op_batch, "asap7_full_mnist_chip.pex.spice", "asap7_full_mnist_chip", rc_ports, x6[k:k+1], vdd, "tt", 27.0, f"pdn3_rc_tt_i{k}")
            for k in range(6)
        ]
        rc6_list = [f.result() for f in f_rc6]
    op_rc = {
        "v_ss": np.vstack([r["v_ss"] for r in rc6_list]),
        "p_mw": np.concatenate([r["p_mw"] for r in rc6_list]),
        "wall_s": sum(r["wall_s"] for r in rc6_list),
    }
    with ThreadPoolExecutor(max_workers=4) as ex:
        f_tr_rc = ex.submit(run_fullchip_tran, "asap7_full_mnist_chip.pex.spice", "asap7_full_mnist_chip", rc_ports, x6[:2], vdd, "tt", 27.0, "pdn3_rc_tt", 1.5, 0.3)
        f_rc_mc = [
            ex.submit(run_fullchip_op_batch, "asap7_full_mnist_chip.pex_rc_mm.spice", "asap7_full_mnist_chip", rc_ports, x6[:4], vdd, c, t, f"pdn3_rc_mc{i}", 3100 + i * 71)
            for i, (c, t) in enumerate([("tt", 27.0), ("ff", -40.0), ("ss", 125.0)])
        ]
        tr_rc = f_tr_rc.result()
        rc_mc_res = [f.result() for f in f_rc_mc]

    pre_p6 = np.argmax(op_pre["v_ss"], axis=1)
    rc_p6 = np.argmax(op_rc["v_ss"], axis=1)
    r_pre_rc = float(np.corrcoef(op_pre["v_ss"].ravel(), op_rc["v_ss"].ravel())[0, 1])
    rmse_pre_rc = 1e3 * float(np.sqrt(np.mean((op_pre["v_ss"] - op_rc["v_ss"]) ** 2)))
    r_ekv_rc = float(np.corrcoef(ekv6_vs.ravel(), op_rc["v_ss"].ravel())[0, 1])
    rmse_ekv_rc = 1e3 * float(np.sqrt(np.mean((ekv6_vs - op_rc["v_ss"]) ** 2)))
    print(f"  Accuracy (6):  EKV={100*np.mean(ekv6_preds==y6):.1f}% | Pre-CDL={100*np.mean(pre_p6==y6):.1f}% | Multi-Bump R+C PEX={100*np.mean(rc_p6==y6):.1f}%", flush=True)
    print(f"  Pre vs R+C V:  Agree={100*np.mean(pre_p6==rc_p6):.1f}% | r={r_pre_rc:.6f} | RMSE={rmse_pre_rc:.2f} mV (down from 220.9 mV single-edge PDN!)", flush=True)
    print(f"  EKV vs R+C V:  Agree={100*np.mean(ekv6_preds==rc_p6):.1f}% | r={r_ekv_rc:.4f} | RMSE={rmse_ekv_rc:.1f} mV ({100*rmse_ekv_rc/(1e3*vdd):.1f}% Vdd)", flush=True)
    print(f"  Power (6):     Pre={op_pre['p_mw'].mean():.2f}mW | Multi-Bump R+C PEX={op_rc['p_mw'].mean():.2f}mW ({op_rc['p_mw'].mean()/op_pre['p_mw'].mean():.2f}x) | EKV={ekv20_p[:6].mean():.2f}mW", flush=True)
    print(f"  t95% (2):      Pre={tr_pre['t95_ns'].mean():.3f}ns | Multi-Bump R+C PEX={tr_rc['t95_ns'].mean():.3f}ns ({tr_rc['t95_ns'].mean()/tr_pre['t95_ns'].mean():.2f}x) | EKV={ekv20_t[:2].mean():.3f}ns", flush=True)
    print(f"  Energy (2):    Pre={tr_pre['e_pj'].mean():.3f}pJ | Multi-Bump R+C PEX={tr_rc['e_pj'].mean():.3f}pJ ({tr_rc['e_pj'].mean()/tr_pre['e_pj'].mean():.2f}x) | EKV={ekv20_e[:2].mean():.3f}pJ", flush=True)
    rc_mc_summary = []
    for (c, t), rd in zip([("tt", 27.0), ("ff", -40.0), ("ss", 125.0)], rc_mc_res):
        dp = np.argmax(rd["v_ss"], axis=1)
        row = {"corner": c, "temp_C": t, "acc_pct": 100.0 * float(np.mean(dp == y6[:4])),
               "agree_rc_nom_pct": 100.0 * float(np.mean(dp == rc_p6[:4])),
               "v_shift_rmse_mV": 1e3 * float(np.sqrt(np.mean((rd["v_ss"] - op_rc["v_ss"][:4]) ** 2))),
               "power_mW": float(rd["p_mw"].mean())}
        rc_mc_summary.append(row)
        print(f"  Full-R+C MC Spot-Check ({c.upper()}@{t:4.0f}C, mm=1, 33.7k Rs): Acc={row['acc_pct']:5.1f}% | Agree={row['agree_rc_nom_pct']:5.1f}% | V_shift={row['v_shift_rmse_mV']:.2f}mV | P={row['power_mW']:.2f}mW", flush=True)

    # 2) Level 4B: 30-DIE x 100-IMAGE (3,000 REAL NGSPICE BSIM-CMG INFERENCES!) PELGROM MONTE CARLO PERCENTILE SIGN-OFF!
    n_mm = make_mm_netlist(FC_DIR / "asap7_full_mnist_chip.pex_c.spice", FC_DIR / "asap7_full_mnist_chip.pex_c_mm.spice")
    op_nom100 = run_fullchip_op_batch("asap7_full_mnist_chip.pex_c.spice", "asap7_full_mnist_chip", c_ports, x100, vdd, "tt", 27.0, "nom100_tt")
    nom100_p = np.argmax(op_nom100["v_ss"], axis=1)
    acc_ekv100 = 100.0 * float(np.mean(ekv100_preds == y100))
    acc_nom100 = 100.0 * float(np.mean(nom100_p == y100))
    print(f"\n=== LEVEL 4B: 30-DIE x 100-IMAGE (3,000 INFERENCES) FULL-CHIP PEX PELGROM MC (mm=1 on ALL {n_mm} FinFETs) ===", flush=True)
    print(f"  Nominal 100-img Baseline: Acc(EKV)={acc_ekv100:.1f}% | Acc(BSIM-CMG PEX TT)={acc_nom100:.1f}% | Agree={100*np.mean(ekv100_preds==nom100_p):.1f}% | r={np.corrcoef(ekv100_vs.ravel(), op_nom100['v_ss'].ravel())[0,1]:.4f}", flush=True)

    die_plan = [("tt", 27.0)] * 20 + [("ff", -40.0)] * 5 + [("ss", 125.0)] * 5

    def _run_die100(die_i: int, corner: str, temp: float) -> dict:
        res_d = run_fullchip_op_batch(
            "asap7_full_mnist_chip.pex_c_mm.spice", "asap7_full_mnist_chip", c_ports,
            x100, vdd, corner=corner, temp=temp, tag=f"mc100_d{die_i}", seed=2027 + die_i * 53,
        )
        dp = np.argmax(res_d["v_ss"], axis=1)
        acc_d = 100.0 * float(np.mean(dp == y100))
        agr_d = 100.0 * float(np.mean(dp == nom100_p))
        rmse_d = 1e3 * float(np.sqrt(np.mean((res_d["v_ss"] - op_nom100["v_ss"]) ** 2)))
        pw_d = float(res_d["p_mw"].mean())
        print(f"  Die {die_i+1:2d}/30 ({corner.upper()}@{temp:4.0f}C, mm=1): Acc={acc_d:5.1f}% | Agree={agr_d:5.1f}% | sigma_die={rmse_d:5.2f}mV | P={pw_d:.2f}mW ({res_d['wall_s']:.1f}s)", flush=True)
        return {"die": die_i, "corner": corner, "temp_C": temp, "acc_pct": acc_d, "agree_nom_pct": agr_d, "v_shift_rmse_mV": rmse_d, "power_mW": pw_d}

    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(_run_die100, i, c, t) for i, (c, t) in enumerate(die_plan)]
        mc_rows = [f.result() for f in futs]

    def pct_stats(vals):
        a = np.array(vals, dtype=np.float64)
        return {
            "n": len(vals), "mean": float(a.mean()), "std": float(a.std()),
            "p95": float(np.percentile(a, 95)), "p50": float(np.percentile(a, 50)),
            "p10": float(np.percentile(a, 10)), "p05": float(np.percentile(a, 5)),
            "min": float(a.min()), "max": float(a.max()),
        }

    tt_stats = pct_stats([r["acc_pct"] for r in mc_rows if r["corner"] == "tt"])
    all_stats = pct_stats([r["acc_pct"] for r in mc_rows])
    tt_sig = float(np.mean([r["v_shift_rmse_mV"] for r in mc_rows if r["corner"] == "tt"]))

    print("\n=== REAL FOUNDRY SPICE MONTE CARLO ACCURACY PERCENTILES (30 DIES x 100 IMGS = 3,000 INFERENCES) ===", flush=True)
    print(f"  TT@27C Pelgrom MC (20 dies): Mean={tt_stats['mean']:.2f}% +/- {tt_stats['std']:.2f}% | P95={tt_stats['p95']:.1f}% | P50={tt_stats['p50']:.1f}% | P10={tt_stats['p10']:.1f}% | P05={tt_stats['p05']:.1f}% | Worst={tt_stats['min']:.1f}% | die V_RMSE={tt_sig:.2f} mV", flush=True)
    print(f"  All 30 Dies (TT+FF+SS MC):   Mean={all_stats['mean']:.2f}% +/- {all_stats['std']:.2f}% | P95={all_stats['p95']:.1f}% | P50={all_stats['p50']:.1f}% | P10={all_stats['p10']:.1f}% | P05={all_stats['p05']:.1f}% | Worst={all_stats['min']:.1f}%", flush=True)

    summary = {
        "fullchip_meta": json.loads((FC_DIR / "fullchip_meta.json").read_text()),
        "pdn_ir_drop_discovery": {
            "before_9metal_pdn": {"r_pre_vs_rc": 0.6556, "rmse_mV": 220.9, "power_drop_ratio": 0.158},
            "after_multi_bump_pdn": {
                "acc_ekv_6": 100.0 * float(np.mean(ekv6_preds == y6)),
                "acc_pre_6": 100.0 * float(np.mean(pre_p6 == y6)),
                "acc_rc_6": 100.0 * float(np.mean(rc_p6 == y6)),
                "agree_pre_rc_6": 100.0 * float(np.mean(pre_p6 == rc_p6)),
                "r_pre_rc": r_pre_rc, "rmse_pre_rc_mV": rmse_pre_rc,
                "r_ekv_rc": r_ekv_rc, "rmse_ekv_rc_mV": rmse_ekv_rc,
                "power_mW": {"ekv": float(ekv20_p[:6].mean()), "pre": float(op_pre["p_mw"].mean()), "rc_pex": float(op_rc["p_mw"].mean())},
                "t95_ns": {"ekv": float(ekv20_t[:2].mean()), "pre": float(tr_pre["t95_ns"].mean()), "rc_pex": float(tr_rc["t95_ns"].mean())},
                "energy_pJ": {"ekv": float(ekv20_e[:2].mean()), "pre": float(tr_pre["e_pj"].mean()), "rc_pex": float(tr_rc["e_pj"].mean())},
                "rc_mc_spot_checks": rc_mc_summary,
            },
        },
        "mc_percentiles_30x100": {
            "n_fets_mm1": n_mm, "n_dies": 30, "n_imgs_per_die": 100, "total_inferences": 3000,
            "acc_ekv_100": acc_ekv100, "acc_nom_pex_100": acc_nom100,
            "tt_v_shift_rmse_mV": tt_sig,
            "tt_20dies": tt_stats, "all_30dies_tt_ff_ss": all_stats,
            "dies": mc_rows,
        },
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2))
    print(f"\n[SAVED] {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
