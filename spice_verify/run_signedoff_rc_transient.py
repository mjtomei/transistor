#!/usr/bin/env python3
"""True Post-R+C+Cc Multi-Transition Transient Signoff (SKY130A mlp32 & mlp64).

Runs unmodified Xyce KLU transient waveforms on pex_flat_nom.inc (100% of extracted
signal+PDN R and C+Cc) across multiple diverse digit-to-digit transitions (bright->dark
and dark->bright) and PVT corners. Computes exact t_arg (argmax settling), t95 (95%
full-waveform settling), integrated energy E(t95), mean dynamic power, and real IR drop.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

MNIST_NPZ = Path("/work/spice_verify/mnist_stratified_1000.npz")


def parse_ports_and_probes(pex_inc: Path) -> tuple[list[str], list[str], list[str], list[str]]:
    in_set, out_set, vdd_set, vss_set = set(), set(), set(), set()
    with pex_inc.open() as f:
        for ln in f:
            toks = ln.strip().split()
            if len(toks) < 3:
                continue
            head = toks[0][0].lower()
            nodes = toks[1:5] if head in ("x", "m") else toks[1:3]
            for n in nodes:
                nl = n.lower()
                if nl.startswith("x") and nl[1:].isdigit():
                    in_set.add(nl)
                elif nl.startswith("vo") and nl[2:].isdigit():
                    out_set.add(nl)
                elif nl.startswith("vdd."):
                    vdd_set.add(nl)
                elif nl.startswith("vss."):
                    vss_set.add(nl)
    in_ports = sorted(in_set, key=lambda s: int(s[1:]))
    out_ports = sorted(out_set, key=lambda s: int(s[2:]))

    def sample(ns: list[str], k: int = 24) -> list[str]:
        if len(ns) <= k:
            return ns
        idx = np.linspace(0, len(ns) - 1, k, dtype=int)
        return [ns[i] for i in idx]

    return in_ports, out_ports, sample(sorted(vdd_set), 24), sample(sorted(vss_set), 24)


def run_one_job(
    job_name: str,
    model: str,
    pex_inc: Path,
    out_root: Path,
    corner: str,
    temp_c: float,
    vdd: float,
    X: np.ndarray,
    Y: np.ndarray,
    n_imgs: int,
    t_init_ns: float,
    t_win_ns: float,
    t_rise_ns: float = 0.25,
    dt_step_ns: float = 0.10,
    timeout_s: int = 14400,
) -> dict:
    run_dir = out_root / job_name
    run_dir.mkdir(parents=True, exist_ok=True)
    in_ports, out_ports, vdd_probes, vss_probes = parse_ports_and_probes(pex_inc)

    # Transition start times: img 0 held [0, t_init_ns], img k held [t_init + (k-1)*t_win, t_init + k*t_win]
    t_starts = [0.0] + [t_init_ns + (k - 1) * t_win_ns for k in range(1, n_imgs)]
    t_total_ns = t_init_ns + (n_imgs - 1) * t_win_ns

    pwl_lines = []
    for p in in_ports:
        fidx = int(p[1:])
        v0 = float(X[0, fidx]) * vdd
        pts = [f"0 {v0:.5f}"]
        for k in range(1, n_imgs):
            vprev = float(X[k - 1, fidx]) * vdd
            vk = float(X[k, fidx]) * vdd
            ts = t_starts[k]
            pts.append(f"{ts:.4f}n {vprev:.5f}")
            pts.append(f"{ts + t_rise_ns:.4f}n {vk:.5f}")
        pts.append(f"{t_total_ns:.4f}n {float(X[n_imgs - 1, fidx]) * vdd:.5f}")
        pwl_lines.append(f"V_{p} {p} 0 PWL({' '.join(pts)})")

    load_lines = [f"Cload_{p} {p} 0 10.0f" for p in out_ports]
    vec_list = " ".join(
        [f"V({p})" for p in out_ports]
        + ["I(Vvdd)"]
        + [f"V({n})" for n in vdd_probes]
        + [f"V({n})" for n in vss_probes]
    )

    cir_path = run_dir / "sim.cir"
    csv_name = "tran_out.csv"
    lines = [
        f"* Xyce Signed-Off Post-R+C+Cc Transient: {job_name} ({model} {corner} {temp_c}C Vdd={vdd}V)",
        f".lib /foss/pdks/sky130A/libs.tech/ngspice/sky130.lib.spice {corner}",
        f".options device temp={temp_c}",
        ".options linsol type=klu tr_partition=0",
        ".options timeint reltol=2e-3 abstol=1e-10 method=gear",
        f"Vvdd vdd 0 DC {vdd}",
        f".include {pex_inc}",
        *pwl_lines,
        *load_lines,
        f".tran {dt_step_ns}n {t_total_ns}n",
        f".print tran format=csv file={csv_name} {vec_list}",
        ".end",
    ]
    cir_path.write_text("\n".join(lines) + "\n")

    t0_wall = time.perf_counter()
    print(f"[START] {job_name}: {model} {corner}@{temp_c}C n_imgs={n_imgs} t_total={t_total_ns}ns", flush=True)
    r = subprocess.run(
        ["Xyce", "-l", "sim.log", "sim.cir"],
        cwd=str(run_dir),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout_s,
    )
    elapsed = time.perf_counter() - t0_wall
    csv_path = run_dir / csv_name
    if r.returncode != 0 or not csv_path.exists():
        tail = (run_dir / "sim.log").read_text()[-1200:] if (run_dir / "sim.log").exists() else r.stderr[-800:]
        print(f"[FAIL] {job_name} (rc={r.returncode}, {elapsed:.1f}s): {tail}", flush=True)
        return {"job": job_name, "ok": False, "rc": r.returncode, "elapsed_s": round(elapsed, 1), "tail": tail}

    raw_lines = [ln.strip() for ln in csv_path.read_text().splitlines() if ln.strip()]
    hdr = [h.strip() for h in raw_lines[0].split(",")]
    mat = np.loadtxt(raw_lines[1:], delimiter=",")
    t_ns = mat[:, 0] * 1e9
    vo = mat[:, 1 : 1 + len(out_ports)]
    ivdd = np.abs(mat[:, 1 + len(out_ports)])
    vdd_cols = [i for i, h in enumerate(hdr) if h.upper().startswith("V(VDD.")]
    vss_cols = [i for i, h in enumerate(hdr) if h.upper().startswith("V(VSS.")]

    # Per-image & per-transition analysis
    transitions = []
    preds = []
    margins = []
    vdd_drops, vss_bounces = [], []

    # Img 0 (DCOP steady-state)
    v0_end = vo[0]
    preds.append(int(np.argmax(v0_end)))
    sv0 = np.sort(v0_end)
    margins.append(float((sv0[-1] - sv0[-2]) * 1e3))
    if vdd_cols:
        vdd_drops.append(float((vdd - mat[0, vdd_cols].min()) * 1e3))
    if vss_cols:
        vss_bounces.append(float(mat[0, vss_cols].max() * 1e3))

    for k in range(1, n_imgs):
        ts = t_starts[k]
        te = ts + t_win_ns
        mask = (t_ns >= ts - 1e-6) & (t_ns <= te + 1e-6)
        tk = t_ns[mask] - ts
        vk = vo[mask]
        ik = ivdd[mask]
        v_start = vk[0]
        v_end = vk[-1]
        pred_k = int(np.argmax(v_end))
        preds.append(pred_k)
        sv = np.sort(v_end)
        margin_k = float((sv[-1] - sv[-2]) * 1e3)
        margins.append(margin_k)

        if vdd_cols:
            vdd_drops.append(float((vdd - mat[mask][-1, vdd_cols].min()) * 1e3))
        if vss_cols:
            vss_bounces.append(float(mat[mask][-1, vss_cols].max() * 1e3))

        # t95: 95% full-waveform settling across all output channels with |dv| >= 20mV
        dv = np.abs(v_end - v_start)
        err = np.abs(vk - v_end[None, :])
        sig = dv >= 0.02
        if np.any(sig):
            rel = np.max(err[:, sig] / dv[None, sig], axis=1)
            uns = np.where(rel > 0.05)[0]
            t95 = float(tk[uns[-1]]) if len(uns) else float(tk[0])
            # Also check residual drift over last 2ns to confirm settling
            last2 = tk >= (t_win_ns - 2.0)
            drift_last2_mv = float(np.max(np.abs(vk[last2] - v_end[None, :])) * 1e3) if np.any(last2) else 0.0
        else:
            t95 = 0.0
            drift_last2_mv = 0.0

        # t_arg: time when argmax permanently locks onto final predicted class
        step_preds = np.argmax(vk, axis=1)
        wrong = np.where(step_preds != pred_k)[0]
        t_arg = float(tk[wrong[-1] + 1]) if (len(wrong) and wrong[-1] + 1 < len(tk)) else (float(tk[-1]) if len(wrong) else 0.0)

        # Integrated energy over [0, t95] and over [0, t_arg]
        em95 = tk <= max(t95, 0.2)
        e95_pj = float(np.trapezoid(ik[em95] * vdd, tk[em95] * 1e-9) * 1e12) if np.sum(em95) >= 2 else float(ik[-1] * vdd * max(t95, 0.2) * 1e-9 * 1e12)
        ema = tk <= max(t_arg, 0.2)
        earg_pj = float(np.trapezoid(ik[ema] * vdd, tk[ema] * 1e-9) * 1e12) if np.sum(ema) >= 2 else float(ik[-1] * vdd * max(t_arg, 0.2) * 1e-9 * 1e12)
        p_ss_mw = float(ik[-1] * vdd * 1e3)
        p_avg_mw = float(np.trapezoid(ik[em95] * vdd, tk[em95]) / max(tk[em95][-1], 1e-6) * 1e3) if np.sum(em95) >= 2 else p_ss_mw

        transitions.append({
            "k": k,
            "from_label": int(Y[k - 1]),
            "to_label": int(Y[k]),
            "pred": pred_k,
            "correct": bool(pred_k == int(Y[k])),
            "t_arg_ns": round(t_arg, 3),
            "t95_ns": round(t95, 3),
            "e_t95_pj": round(e95_pj, 2),
            "e_targ_pj": round(earg_pj, 2),
            "p_avg_t95_mw": round(p_avg_mw, 2),
            "p_ss_mw": round(p_ss_mw, 2),
            "margin_mv": round(margin_k, 1),
            "drift_last2ns_mv": round(drift_last2_mv, 2),
        })

    acc = float(np.mean(np.array(preds) == Y[:n_imgs]) * 100.0)
    res = {
        "job": job_name,
        "ok": True,
        "model": model,
        "corner": corner,
        "temp_c": temp_c,
        "vdd": vdd,
        "n_imgs": n_imgs,
        "n_transitions": len(transitions),
        "t_win_ns": t_win_ns,
        "acc_pct": round(acc, 2),
        "t_arg_mean_ns": round(float(np.mean([t["t_arg_ns"] for t in transitions])), 3),
        "t_arg_max_ns": round(float(np.max([t["t_arg_ns"] for t in transitions])), 3),
        "t95_mean_ns": round(float(np.mean([t["t95_ns"] for t in transitions])), 3),
        "t95_max_ns": round(float(np.max([t["t95_ns"] for t in transitions])), 3),
        "e_t95_mean_pj": round(float(np.mean([t["e_t95_pj"] for t in transitions])), 2),
        "e_t95_max_pj": round(float(np.max([t["e_t95_pj"] for t in transitions])), 2),
        "e_targ_mean_pj": round(float(np.mean([t["e_targ_pj"] for t in transitions])), 2),
        "p_avg_t95_mw": round(float(np.mean([t["p_avg_t95_mw"] for t in transitions])), 2),
        "margin_med_mv": round(float(np.median(margins)), 1),
        "vdd_drop_max_mv": round(float(max(vdd_drops)), 2) if vdd_drops else 0.0,
        "vss_bounce_max_mv": round(float(max(vss_bounces)), 2) if vss_bounces else 0.0,
        "total_ir_max_mv": round(float(max(vdd_drops) + max(vss_bounces)), 2) if (vdd_drops and vss_bounces) else 0.0,
        "max_drift_last2ns_mv": round(float(max(t["drift_last2ns_mv"] for t in transitions)), 2),
        "elapsed_s": round(elapsed, 1),
        "transitions": transitions,
    }
    (run_dir / "result.json").write_text(json.dumps(res, indent=2))
    print(
        f"[DONE] {job_name} ({elapsed:.0f}s): Acc={res['acc_pct']:.0f}% | "
        f"t_arg={res['t_arg_mean_ns']:.2f}ns | t95={res['t95_mean_ns']:.2f}ns (max {res['t95_max_ns']:.2f}ns) | "
        f"E(t95)={res['e_t95_mean_pj']:.1f}pJ | E(targ)={res['e_targ_mean_pj']:.1f}pJ | "
        f"IR={res['total_ir_max_mv']:.1f}mV | drift2ns={res['max_drift_last2ns_mv']:.2f}mV",
        flush=True,
    )
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("/work/spice_verify/rc_tran_signoff_v2"))
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    ds = np.load(MNIST_NPZ)
    X, Y = ds["x"], ds["y"]

    pex32 = Path("/work/spice_verify/fullchip_sky130_rc_mlp32/rc_tran_1v65/pex_flat_nom.inc")
    pex64 = Path("/work/spice_verify/fullchip_sky130_rc_mlp64/rc_tran_1v65/pex_flat_nom.inc")

    jobs = [
        # (job_name, model, pex_inc, corner, temp_c, vdd, n_imgs, t_init_ns, t_win_ns)
        ("mlp64_tt_27C_5img",  "sky130_mlp64", pex64, "tt",  27.0, 1.65, 5, 1.0, 18.0),
        ("mlp64_ss_125C_3img", "sky130_mlp64", pex64, "ss", 125.0, 1.65, 3, 1.0, 18.0),
        ("mlp64_sf_125C_3img", "sky130_mlp64", pex64, "sf", 125.0, 1.65, 3, 1.0, 18.0),
        ("mlp64_ff_-40C_3img", "sky130_mlp64", pex64, "ff", -40.0, 1.65, 3, 1.0, 18.0),
        ("mlp32_tt_27C_5img",  "sky130_mlp32", pex32, "tt",  27.0, 1.65, 5, 1.0, 15.0),
        ("mlp32_ss_125C_5img", "sky130_mlp32", pex32, "ss", 125.0, 1.65, 5, 1.0, 15.0),
    ]

    results = {}
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {
            ex.submit(run_one_job, j[0], j[1], j[2], args.out_dir, j[3], j[4], j[5], X, Y, j[6], j[7], j[8]): j[0]
            for j in jobs
        }
        for fut in as_completed(futs):
            jname = futs[fut]
            try:
                results[jname] = fut.result()
            except Exception as e:
                print(f"[ERROR] {jname}: {e}", flush=True)
                results[jname] = {"job": jname, "ok": False, "error": str(e)}
            (args.out_dir / "summary.json").write_text(json.dumps(results, indent=2))

    print("\n=== ALL SKY130 POST-R+C+Cc TRANSIENT JOBS COMPLETE ===", flush=True)
    for k in sorted(results):
        r = results[k]
        if r.get("ok"):
            print(f"  {k:22s}: Acc={r['acc_pct']:5.1f}% | t_arg={r['t_arg_mean_ns']:5.2f}ns | t95={r['t95_mean_ns']:5.2f}ns | E(t95)={r['e_t95_mean_pj']:6.1f}pJ | IR={r['total_ir_max_mv']:5.1f}mV")
        else:
            print(f"  {k:22s}: FAILED ({r.get('error', r.get('rc'))})")


if __name__ == "__main__":
    main()
