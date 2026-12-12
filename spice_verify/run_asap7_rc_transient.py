#!/usr/bin/env python3
"""Random (Corner, img_A -> img_B) True Post-R+C Transient Signoff for ASAP7 7nm FinFET.

Uses VACASK (OpenVAF BSIM-CMG bsimcmg.osdi + resistor.osdi + capacitor.osdi) with
unmodified foundry asap7.lib on exact Y-Delta Signal-R (`vac_sig_yd.inc`) + 100%-conserved
distributed non-input wire C+Cc (conservative 2x Miller shunt on Cc) from our 0-DRC /
100%-LVS KLayout/OpenRCX GDSII layouts (`asap7_mlp32_pdn5` and `asap7_mlp64_pdn5`).

Samples unseen random (img_A -> img_B) pairs from the full 10,000-image MNIST test set
across TT@25C (0.70V nominal & 0.65V IR-derated), SS@125C (0.665V -5% worst slow corner),
and FF@-40C (0.735V +5% worst power corner).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import rawfile

MNIST_10K = Path("/work/data/mnist.npz")


def parse_val(s: str) -> float:
    s = s.strip().lower()
    m = {"f": 1e-15, "p": 1e-12, "n": 1e-9, "u": 1e-6, "m": 1e-3, "k": 1e3, "meg": 1e6, "g": 1e9}
    for k in ("meg", "f", "p", "n", "u", "m", "k", "g"):
        if s.endswith(k):
            return float(s[:-len(k)]) * m[k]
    return float(s)


def san(n: str) -> str:
    nl = n.lower()
    if nl in ("0", "vss") or nl.startswith("vss."):
        return "0"
    if nl == "vdd" or nl.startswith("vdd."):
        return "vdd"
    s = n.replace("\\$", "ns_").replace("$", "ns_").replace(".", "_d_").replace("/", "_s_")
    s = re.sub(r"[^a-zA-Z0-9_]", "_", s)
    return ("n_" + s if s[0].isdigit() else s).lower()


def prep_yd_rc(model: str, out_dir: Path) -> tuple[Path, dict]:
    base_dir = Path(f"/work/spice_verify/fullchip_asap7_rc_{model}_pdn5/rc_v2")
    pex = base_dir / "pex_flat_nom.inc"
    yd = base_dir / "vac_sig_yd.inc"

    yd_lines = [l.strip() for l in yd.open() if l.strip()]
    base_to_nodes: dict[str, list[str]] = defaultdict(list)
    in_p, out_p = set(), set()
    n_fets = n_r = 0
    for l in yd_lines:
        if " res " in l:
            n_r += 1
        elif "nmos" in l or "pmos" in l:
            n_fets += 1
        m = re.search(r"\(([^)]+)\)", l)
        if not m:
            continue
        for nd in m.group(1).split():
            if nd in ("0", "vdd"):
                continue
            if re.fullmatch(r"x\d+", nd):
                in_p.add(nd)
            elif re.fullmatch(r"vo\d+", nd):
                out_p.add(nd)
            base_to_nodes[nd.split("_d_")[0]].append(nd)
    base_to_nodes = {b: sorted(set(v)) for b, v in base_to_nodes.items()}

    base_c: dict[str, float] = defaultdict(float)
    raw_tot = 0.0
    for l in pex.open():
        if not l.lower().startswith("c"):
            continue
        t = l.split()
        a, b = san(t[1]), san(t[2])
        cv = parse_val(t[3])
        if a == b or {a, b} == {"0", "vdd"}:
            continue
        raw_tot += cv
        ba, bb = a.split("_d_")[0], b.split("_d_")[0]
        if a in ("0", "vdd"):
            base_c[bb] += cv
        elif b in ("0", "vdd"):
            base_c[ba] += cv
        else:
            # 1.0x Cc to each side (conservative 2x Miller conservation for coupling caps!)
            base_c[ba] += cv
            base_c[bb] += cv

    cap_lines = []
    ci = 0
    c_out = 0.0
    for b, cv in sorted(base_c.items()):
        nds = base_to_nodes.get(b)
        if not nds or b.startswith("x"):
            continue
        per = cv / len(nds)
        for nd in nds:
            cap_lines.append(f"cg{ci} ({nd} 0) cap c={per:.6g}")
            ci += 1
            c_out += per

    out_inc = out_dir / f"asap7_{model}_pdn5_yd_rc.inc"
    out_inc.write_text("\n".join(yd_lines + cap_lines) + "\n")
    meta = {
        "model": f"asap7_{model}_pdn5",
        "n_fets": n_fets,
        "n_r_yd": n_r,
        "n_c_dist": ci,
        "raw_sig_c_pf": round(raw_tot * 1e12, 3),
        "mapped_non_input_c_pf": round(c_out * 1e12, 3),
        "in_ports": sorted(in_p, key=lambda s: int(s[1:])),
        "out_ports": sorted(out_p, key=lambda s: int(s[2:])),
    }
    return out_inc, meta


def run_one_sample(job: dict, inc_path: Path, meta: dict, x_test: np.ndarray, out_dir: Path) -> dict:
    sid = int(job["sample_id"])
    mtag = job["model"]
    out_json = out_dir / mtag / f"sample_{sid:03d}.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    if out_json.exists():
        return json.loads(out_json.read_text())

    run_sub = out_dir / mtag / f"_s{sid:03d}"
    run_sub.mkdir(parents=True, exist_ok=True)

    in_ports = meta["in_ports"]
    out_ports = meta["out_ports"]
    corner = job["corner"]
    temp_c = float(job["temp_c"])
    vdd = float(job["vdd"])
    ia = int(job["mnist_idx_a"])
    ib = int(job["mnist_idx_b"])
    la = int(job["label_a"])
    lb = int(job["label_b"])
    t_init = 0.20
    t_rise = 0.08
    t_win = float(job["t_win_ns"])
    t_total = t_init + t_win

    xa, xb = x_test[ia], x_test[ib]
    srcs = [
        f'v_{p} ({p} 0) vsource type="pwl" wave=[0, {xa[int(p[1:])]*vdd:.5f}, {t_init:.3f}n, {xa[int(p[1:])]*vdd:.5f}, {t_init+t_rise:.3f}n, {xb[int(p[1:])]*vdd:.5f}, {t_total:.3f}n, {xb[int(p[1:])]*vdd:.5f}]'
        for p in in_ports
    ]
    loads = [f"cl_{p} ({p} 0) cap c=2f" for p in out_ports]

    sim = [
        f"ASAP7 7nm Post-R+C {mtag} s={sid} ({job['group']} {corner}@{temp_c}C V={vdd}V)",
        "ground 0",
        f'include "/foss/pdks/asap7/libs.tech/vacask/models/asap7.lib" section={corner}',
        "model vsource vsource",
        'load "resistor.osdi"',
        "model res resistor",
        'load "capacitor.osdi"',
        "model cap capacitor",
        f"vvdd (vdd 0) vsource dc={vdd:.5f}",
        f'include "{inc_path}"',
        *srcs,
        *loads,
        "control",
        f"  options temp={temp_c:.2f} reltol=2e-3 abstol=1e-10",
        f"  analysis tr1 tran step=0.05n stop={t_total:.2f}n",
        "endc",
    ]
    sim_path = run_sub / "sim.sim"
    sim_path.write_text("\n".join(sim) + "\n")

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"

    t0 = time.perf_counter()
    r = subprocess.run(
        ["vacask", "--extra-tomlfile", "/foss/pdks/asap7/libs.tech/vacask/.vacaskrc.toml", str(sim_path)],
        cwd=str(run_sub),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=3600,
    )
    elapsed = time.perf_counter() - t0
    raw_path = run_sub / "tr1.raw"
    if r.returncode != 0 or not raw_path.exists():
        print(f"[FAIL] {mtag} s={sid:03d} ({job['group']}): rc={r.returncode} ({elapsed:.0f}s)", flush=True)
        return {"sample_id": sid, "model": mtag, "ok": False, "rc": r.returncode, "elapsed_s": round(elapsed, 1)}

    plot = rawfile.rawread(str(raw_path)).get(0)
    t_ns = np.asarray(plot["time"], dtype=np.float64) * 1e9
    vo = np.column_stack([np.asarray(plot[p], dtype=np.float64) for p in out_ports])
    iv_key = [k for k in plot.names if "vvdd" in k.lower() and ("flow" in k.lower() or "br" in k.lower())][0]
    ivdd = np.abs(np.asarray(plot[iv_key], dtype=np.float64))

    va = vo[0]
    pred_a = int(np.argmax(va))
    sva = np.sort(va)
    margin_a_mv = float((sva[-1] - sva[-2]) * 1e3)
    p_dc_a_mw = float(ivdd[0] * vdd * 1e3)

    mask = t_ns >= (t_init - 1e-6)
    tk = t_ns[mask] - t_init
    vk = vo[mask]
    ik = ivdd[mask]
    v_start, v_end = vk[0], vk[-1]
    pred_b = int(np.argmax(v_end))
    svb = np.sort(v_end)
    margin_b_mv = float((svb[-1] - svb[-2]) * 1e3)
    p_dc_b_mw = float(ik[-1] * vdd * 1e3)

    dv = np.abs(v_end - v_start)
    err = np.abs(vk - v_end[None, :])
    sig = dv >= 0.01
    if np.any(sig):
        rel = np.max(err[:, sig] / dv[None, sig], axis=1)
        uns95 = np.where(rel > 0.05)[0]
        uns90 = np.where(rel > 0.10)[0]
        t95 = float(tk[uns95[-1]]) if len(uns95) else float(tk[0])
        t90 = float(tk[uns90[-1]]) if len(uns90) else float(tk[0])
    else:
        t95, t90 = 0.0, 0.0

    last05 = tk >= (t_win - 0.5)
    drift_mv = float(np.max(np.abs(vk[last05] - v_end[None, :])) * 1e3) if np.any(last05) else 0.0

    step_preds = np.argmax(vk, axis=1)
    wrong = np.where(step_preds != pred_b)[0]
    t_arg = float(tk[wrong[-1] + 1]) if (len(wrong) and wrong[-1] + 1 < len(tk)) else (float(tk[-1]) if len(wrong) else 0.0)

    em95 = tk <= max(t95, 0.05)
    e95_pj = float(np.trapezoid(ik[em95] * vdd, tk[em95] * 1e-9) * 1e12) if np.sum(em95) >= 2 else float(ik[-1] * vdd * max(t95, 0.05) * 1e-9 * 1e12)
    ema = tk <= max(t_arg, 0.05)
    earg_pj = float(np.trapezoid(ik[ema] * vdd, tk[ema] * 1e-9) * 1e12) if np.sum(ema) >= 2 else float(ik[-1] * vdd * max(t_arg, 0.05) * 1e-9 * 1e12)
    p_avg_mw = float(np.trapezoid(ik[em95] * vdd, tk[em95]) / max(tk[em95][-1], 1e-6) * 1e3) if np.sum(em95) >= 2 else p_dc_b_mw

    raw_path.unlink(missing_ok=True)
    sim_path.unlink(missing_ok=True)

    res = {
        "sample_id": sid, "ok": True, "model": mtag, "group": job["group"],
        "corner": corner, "temp_c": temp_c, "vdd": vdd,
        "mnist_idx_a": ia, "mnist_idx_b": ib,
        "label_a": la, "label_b": lb, "pred_a": pred_a, "pred_b": pred_b,
        "correct_a": bool(pred_a == la), "correct_b": bool(pred_b == lb),
        "t_arg_ns": round(t_arg, 4), "t90_ns": round(t90, 4), "t95_ns": round(t95, 4),
        "e_t95_pj": round(e95_pj, 3), "e_targ_pj": round(earg_pj, 3),
        "p_dc_a_mw": round(p_dc_a_mw, 3), "p_dc_b_mw": round(p_dc_b_mw, 3),
        "p_avg_t95_mw": round(p_avg_mw, 3),
        "margin_a_mv": round(margin_a_mv, 1), "margin_b_mv": round(margin_b_mv, 1),
        "drift_last05ns_mv": round(drift_mv, 2),
        "elapsed_s": round(elapsed, 1),
    }
    out_json.write_text(json.dumps(res, indent=2))
    print(
        f"[DONE] {mtag} s={sid:02d} ({job['group']:9s}) {la}->{lb} ok=({int(res['correct_a'])},{int(res['correct_b'])}) | "
        f"t_arg={t_arg:.3f}ns t95={t95:.3f}ns E={e95_pj:.2f}pJ P={p_avg_mw:.2f}mW mgn={margin_b_mv:.0f}mV drift={drift_mv:.2f}mV ({elapsed:.0f}s)",
        flush=True,
    )
    return res


def summarize_model(rows: list[dict], mtag: str) -> dict:
    ok_rows = [r for r in rows if r.get("ok")]
    out = {}
    for g in ("tt_0v70", "tt_0v65", "ss_worst", "ff_fast", "ALL"):
        sub = ok_rows if g == "ALL" else [r for r in ok_rows if r["group"] == g]
        if not sub:
            continue
        t95 = np.array([r["t95_ns"] for r in sub])
        targ = np.array([r["t_arg_ns"] for r in sub])
        e95 = np.array([r["e_t95_pj"] for r in sub])
        pavg = np.array([r["p_avg_t95_mw"] for r in sub])
        acc_ab = np.mean([r["correct_a"] for r in sub] + [r["correct_b"] for r in sub]) * 100.0
        out[g] = {
            "n": len(sub),
            "acc_ab_pct": round(float(acc_ab), 2),
            "t_arg_mean_ns": round(float(targ.mean()), 3),
            "t95_mean_ns": round(float(t95.mean()), 3),
            "t95_p95_ns": round(float(np.percentile(t95, 95)), 3),
            "t95_max_ns": round(float(t95.max()), 3),
            "e_t95_mean_pj": round(float(e95.mean()), 2),
            "e_t95_max_pj": round(float(e95.max()), 2),
            "p_avg_mean_mw": round(float(pavg.mean()), 2),
            "drift_max_mv": round(float(max(r["drift_last05ns_mv"] for r in sub)), 2),
        }
        print(
            f"  [{mtag} | {g:8s} n={len(sub):2d}] Acc(A+B)={acc_ab:5.1f}% | "
            f"t_arg={targ.mean():.3f}ns | t95={t95.mean():.3f}ns (max {t95.max():.3f}ns) | "
            f"E(t95)={e95.mean():.2f}pJ (max {e95.max():.2f}pJ) | P={pavg.mean():.2f}mW",
            flush=True,
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("/work/spice_verify/asap7_rc_tran_random"))
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    ds = np.load(MNIST_10K)
    x_test = ds["x_test"].reshape(-1, 784).astype(np.float32) / 255.0
    y_test = ds["y_test"].astype(np.int64)
    n_test = len(y_test)

    rng = np.random.default_rng(202607)
    pairs = []
    for _ in range(20):
        ia = int(rng.integers(0, n_test))
        while True:
            ib = int(rng.integers(0, n_test))
            if y_test[ib] != y_test[ia]:
                break
        pairs.append((ia, ib, int(y_test[ia]), int(y_test[ib])))

    # 20 samples per model: 10 TT@25C/0.70V + 4 TT@25C/0.65V (IR-derated) + 4 SS@125C/0.665V + 2 FF@-40C/0.735V
    schedule = (
        [("tt_0v70", "tt", 25.0, 0.70, 2.5)] * 10
        + [("tt_0v65", "tt", 25.0, 0.65, 2.5)] * 4
        + [("ss_worst", "ss", 125.0, 0.665, 3.5)] * 4
        + [("ff_fast", "ff", -40.0, 0.735, 2.5)] * 2
    )

    summary = {"prep": {}, "results": {}}
    for m in ("mlp32", "mlp64"):
        inc, meta = prep_yd_rc(m, args.out_dir)
        mtag = meta["model"]
        summary["prep"][mtag] = {k: v for k, v in meta.items() if k not in ("in_ports", "out_ports")}
        print(
            f"\n[PREP] {mtag}: FETs={meta['n_fets']} | R_yd={meta['n_r_yd']} | C_dist={meta['n_c_dist']} "
            f"(raw={meta['raw_sig_c_pf']}pF -> non_in_Miller={meta['mapped_non_input_c_pf']}pF)",
            flush=True,
        )
        jobs = []
        for sid, ((ia, ib, la, lb), (grp, corner, tc, vdd, twin)) in enumerate(zip(pairs, schedule)):
            jobs.append({
                "sample_id": sid, "model": mtag, "group": grp,
                "corner": corner, "temp_c": tc, "vdd": vdd, "t_win_ns": twin,
                "mnist_idx_a": ia, "mnist_idx_b": ib, "label_a": la, "label_b": lb,
            })
        rows = []
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(run_one_sample, j, inc, meta, x_test, args.out_dir) for j in jobs]
            for fut in as_completed(futs):
                rows.append(fut.result())
        print(f"\n=== SUMMARY {mtag} ===", flush=True)
        summary["results"][mtag] = summarize_model(rows, mtag)
        (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    print("\n=== ALL ASAP7 7nm RANDOM POST-R+C TRANSIENT COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
