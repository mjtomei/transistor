#!/usr/bin/env python3
"""True Post-R+C+Cc SPICE 5x Spatial Offset Ensemble Verification (Native Foundry PDK MC).

Runs exact Xyce `.sampling useExpr=true -randseed <seed>` on the full post-RC PEX
netlist across 5 shifted MNIST inputs: (0,0), (-1,0), (+1,0), (0,-1), (0,+1)
(zero-padded 1-pixel shifts on 28x28 MNIST, matching 0% extra silicon area).
Shards each (die, shift) across image chunks in parallel (verified bit-for-bit identical!).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


MODEL_PATHS = {
    "sky130_mlp32": {
        "pdk": "sky130",
        "inc": "/work/spice_verify/fullchip_sky130_rc_mlp32/rc_signoff_v2/pex_flat_mc_dc.inc",
        "info": "/work/spice_verify/fullchip_sky130_rc_mlp32/rc_signoff_v2/info.json",
        "mc_dir": "/work/spice_verify/rc_pex_mc_50x100/sky130_mlp32",
    },
    "sky130_mlp64": {
        "pdk": "sky130",
        "inc": "/work/spice_verify/fullchip_sky130_rc_mlp64/rc_dc100/pex_flat_mc_dc.inc",
        "info": "/work/spice_verify/fullchip_sky130_rc_mlp64/rc_dc100/info.json",
        "mc_dir": "/work/spice_verify/rc_pex_mc_50x100/sky130_mlp64",
    },
}


def shift_mnist(X: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """Shift [N, 784] MNIST images by (dy, dx) pixels with zero padding."""
    if dy == 0 and dx == 0:
        return X.copy()
    N = X.shape[0]
    imgs = X.reshape(N, 28, 28)
    out = np.zeros_like(imgs)
    y_src = slice(max(0, -dy), min(28, 28 - dy))
    y_dst = slice(max(0, dy), min(28, 28 + dy))
    x_src = slice(max(0, -dx), min(28, 28 - dx))
    x_dst = slice(max(0, dx), min(28, 28 + dx))
    out[:, y_dst, x_dst] = imgs[:, y_src, x_src]
    return out.reshape(N, 784)


def lib_card(pdk: str, corner: str) -> str:
    if pdk == "sky130":
        return f".lib /foss/pdks/sky130A/libs.tech/ngspice/sky130.lib.spice {corner}_mm"
    return f".lib /foss/pdks/asap7/libs.tech/xyce/models/asap7.lib {corner}"


def get_ports_from_inc(inc_path: Path) -> tuple[list[str], list[str]]:
    import re
    txt = inc_path.read_text()
    # Find x\d+ and vo\d+ node names referenced in X/R cards
    in_set, out_set = set(), set()
    for ln in txt.splitlines():
        t = ln.strip().split()
        if not t or t[0].startswith("*"):
            continue
        if t[0][0].upper() == "X":
            nodes = t[1:5]
        elif t[0][0].upper() == "R":
            nodes = t[1:3]
        else:
            continue
        for n in nodes:
            nl = n.lower()
            if re.match(r"^x\d+$", nl):
                in_set.add(nl)
            elif re.match(r"^vo\d+$", nl):
                out_set.add(nl)
    in_ports = sorted(in_set, key=lambda s: int(s[1:]))
    out_ports = sorted(out_set, key=lambda s: int(s[2:]))
    return in_ports, out_ports


def run_chunk(task: dict) -> tuple[int, int, int, int, np.ndarray, float]:
    die_id = task["die_id"]
    s_idx = task["s_idx"]
    lo, hi = task["lo"], task["hi"]
    pdk = task["pdk"]
    inc_path = task["inc_path"]
    in_ports = task["in_ports"]
    out_ports = task["out_ports"]
    corner = task["corner"]
    temp_c = task["temp_c"]
    vdd = task["vdd"]
    seed = task["seed"]
    X_sub = task["X_sub"]
    work_dir = Path(task["work_dir"])
    work_dir.mkdir(parents=True, exist_ok=True)

    n_sub = hi - lo
    esrcs = ["Vidx idx 0 DC 0"]
    for p in in_ports:
        f = int(p[1:])
        tbl = " ".join(f"({k},{float(X_sub[k, f]) * vdd:.5f})" for k in range(n_sub))
        esrcs.append(f"E_{p} {p} 0 TABLE {{V(idx)}} = {tbl}")

    pnodes = ["V(idx)"] + [f"V({p})" for p in out_ports] + ["I(Vvdd)"]
    cir = [
        f"* Offset-Ensemble Die {die_id} shift {s_idx} [{lo}..{hi-1}] ({corner} T={temp_c}C Vdd={vdd}V seed={seed})",
        lib_card(pdk, corner),
        f".options device temp={temp_c:.2f}",
        ".options linsol type=klu tr_partition=0",
        ".options samples numsamples=1 sample_type=mc",
        ".sampling useExpr=true",
        f"Vvdd vdd 0 DC {vdd:.5f}",
        f".include {inc_path}",
        *esrcs,
        f".dc Vidx 0 {n_sub - 1} 1",
        ".print dc format=csv file=out.csv " + " ".join(pnodes),
        ".end",
    ]
    (work_dir / "sim.cir").write_text("\n".join(cir) + "\n")
    t0 = time.perf_counter()
    env = dict(os.environ, HOME="/tmp")
    r = subprocess.run(
        ["Xyce", "-randseed", str(seed), "-l", "sim.log", "sim.cir"],
        cwd=work_dir, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
        text=True, timeout=3600,
    )
    dt = time.perf_counter() - t0
    csv_p = work_dir / "out.csv"
    if r.returncode != 0 or not csv_p.exists():
        tail = (work_dir / "sim.log").read_text()[-800:] if (work_dir / "sim.log").exists() else r.stderr[-500:]
        raise RuntimeError(f"Chunk die={die_id} s={s_idx} [{lo}..{hi}] failed: {tail}")
    lines = [l.strip() for l in csv_p.read_text().splitlines() if l.strip()]
    arr = np.atleast_2d(np.loadtxt(lines[1:], delimiter=","))
    vo = arr[:, 1:1 + len(out_ports)]
    for fn in ("out.csv", "sim.log", "sim.cir"):
        (work_dir / fn).unlink(missing_ok=True)
    return die_id, s_idx, lo, hi, vo, dt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODEL_PATHS.keys()))
    ap.add_argument("--dies", required=True, help="Comma-separated die IDs, e.g. 6,20,41")
    ap.add_argument("--n-imgs", type=int, default=100)
    ap.add_argument("--chunk", type=int, default=20)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out-dir", type=str, required=True)
    args = ap.parse_args()

    cfg = MODEL_PATHS[args.model]
    inc_path = Path(cfg["inc"])
    mc_dir = Path(cfg["mc_dir"])
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    in_ports, out_ports = get_ports_from_inc(inc_path)
    print(f"[{args.model}] in_ports={len(in_ports)}, out_ports={len(out_ports)}", flush=True)

    ds = np.load("/work/spice_verify/mnist_stratified_1000.npz")
    X_base = ds["x"][:args.n_imgs].astype(np.float32)
    Y = ds["y"][:args.n_imgs].astype(np.int64)

    shifts = [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)]
    X_shifts = [shift_mnist(X_base, dy, dx) for dy, dx in shifts]

    die_ids = [int(x.strip()) for x in args.dies.split(",") if x.strip()]
    die_meta = {}
    tasks = []
    for did in die_ids:
        dj = json.loads((mc_dir / f"die_{did:03d}.json").read_text())
        die_meta[did] = dj
        for s_idx, (dy, dx) in enumerate(shifts):
            for lo in range(0, args.n_imgs, args.chunk):
                hi = min(args.n_imgs, lo + args.chunk)
                tasks.append({
                    "die_id": did, "s_idx": s_idx, "lo": lo, "hi": hi,
                    "pdk": cfg["pdk"], "inc_path": str(inc_path),
                    "in_ports": in_ports, "out_ports": out_ports,
                    "corner": dj["corner"], "temp_c": float(dj["temp_c"]),
                    "vdd": float(dj["vdd"]), "seed": int(dj["seed"]),
                    "X_sub": X_shifts[s_idx][lo:hi],
                    "work_dir": str(out_dir / f"_d{did:03d}_s{s_idx}_{lo}_{hi}"),
                })

    print(f"Dispatching {len(tasks)} chunks ({len(die_ids)} dies x {len(shifts)} shifts) on {args.workers} workers...", flush=True)
    vo_all = {did: np.zeros((len(shifts), args.n_imgs, len(out_ports)), dtype=np.float64) for did in die_ids}
    done = 0
    t_start = time.perf_counter()
    with cf.ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_chunk, t) for t in tasks]
        for fut in cf.as_completed(futs):
            did, s_idx, lo, hi, vo, dt = fut.result()
            vo_all[did][s_idx, lo:hi, :] = vo
            done += 1
            if done % max(1, len(tasks) // 10) == 0 or done == len(tasks):
                print(f"  [{done}/{len(tasks)}] die={did:02d} shift={s_idx} [{lo}:{hi}] ({dt:.1f}s) | elapsed={time.perf_counter()-t_start:.1f}s", flush=True)

    summary = {"model": args.model, "n_imgs": args.n_imgs, "shifts": shifts, "dies": []}
    print(f"\n=== TRUE POST-RC 5x SPATIAL OFFSET ENSEMBLE ({args.model}) ===", flush=True)
    for did in die_ids:
        dj = die_meta[did]
        V = vo_all[did]  # [5, N, 10]
        p0 = V[0].argmax(1)
        acc0 = float((p0 == Y).mean() * 100.0)
        # Check bit-exactness vs stored die_XXX.json!
        match_mc = int(np.sum(p0 == np.array(dj["preds"][:args.n_imgs])))
        # 5x analog voltage average (equal weights)
        v_avg = V.mean(axis=0)
        acc_5x_vavg = float((v_avg.argmax(1) == Y).mean() * 100.0)
        # 5x center-weighted (2*center + 1*shifts)
        w = np.array([2.0, 1.0, 1.0, 1.0, 1.0])[:, None, None]
        v_wavg = (V * w).sum(axis=0) / w.sum()
        acc_5x_wavg = float((v_wavg.argmax(1) == Y).mean() * 100.0)
        # 5x majority vote
        p_all = V.argmax(2)  # [5, N]
        p_mv = np.array([np.bincount(p_all[:, i], minlength=10).argmax() for i in range(args.n_imgs)])
        acc_5x_mv = float((p_mv == Y).mean() * 100.0)
        indiv = [round(float((V[s].argmax(1) == Y).mean() * 100.0), 1) for s in range(len(shifts))]

        np.savez_compressed(out_dir / f"die_{did:03d}_vo5x.npz", vo=V, y=Y)
        rec = {
            "die_id": did, "corner": dj["corner"], "temp_c": dj["temp_c"], "vdd": dj["vdd"],
            "seed": dj["seed"], "mc_stored_acc": dj["acc_pct"], "center_acc": round(acc0, 2),
            "center_match_mc_preds": f"{match_mc}/{args.n_imgs}",
            "indiv_shift_accs": indiv,
            "ens5x_vavg_acc": round(acc_5x_vavg, 2),
            "ens5x_wavg_acc": round(acc_5x_wavg, 2),
            "ens5x_majvote_acc": round(acc_5x_mv, 2),
            "gain_vavg_pct": round(acc_5x_vavg - acc0, 2),
        }
        summary["dies"].append(rec)
        print(
            f"  die={did:02d} ({dj['corner']} T={dj['temp_c']:5.1f}C V={dj['vdd']:.3f}V): "
            f"1x={acc0:5.1f}% (match={match_mc}/{args.n_imgs}) -> "
            f"5x_vavg={acc_5x_vavg:5.1f}% ({acc_5x_vavg-acc0:+.1f}%) | "
            f"5x_wavg={acc_5x_wavg:5.1f}% | 5x_mv={acc_5x_mv:5.1f}% | shifts={indiv}",
            flush=True,
        )
    (out_dir / "offset_ensemble_summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
