#!/usr/bin/env python3
"""Compact Exact-Elmore (<20 Ohm SP) Post-R+C VACASK Transient Runner for v2k3 ASAP7 Chips."""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_asap7_rc_transient import run_one_sample


def san(n: str) -> str:
    nl = n.lower()
    if nl in ("0", "vss", "vsub", "vsubs") or nl.startswith("vss.") or nl.startswith("vss$"):
        return "0"
    if nl == "vdd" or nl.startswith("vdd.") or nl.startswith("vdd$"):
        return "vdd"
    s = n.replace("\\$", "kn").replace("$", "kn").replace(".", "_d_").replace("/", "_s_")
    s = re.sub(r"[^a-zA-Z0-9_]", "_", s)
    return ("n_" + s if s[0].isdigit() else s).lower()


def parse_val(s: str) -> float:
    s = s.strip().lower()
    mult = {"f": 1e-15, "p": 1e-12, "n": 1e-9, "u": 1e-6, "m": 1e-3, "k": 1e3, "meg": 1e6}
    for k, v in sorted(mult.items(), key=lambda kv: -len(kv[0])):
        if s.endswith(k):
            return float(s[:-len(k)]) * v
    return float(s)


def build_compact_inc(src: Path, out_dir: Path, model_name: str, r_thresh: float = 20.0) -> tuple[Path, dict]:
    lines: list[str] = []
    for raw in src.read_text().splitlines():
        if raw.startswith("+") and lines:
            lines[-1] += " " + raw[1:].strip()
        else:
            lines.append(raw.strip())

    xs, rs, cs = [], [], []
    for ln in lines:
        if not ln or ln.startswith("*") or ln.startswith("."):
            continue
        t = ln.split()
        ch = t[0][0].lower()
        if ch in ("x", "m"):
            d, g, s, b = (san(x) for x in t[1:5])
            xs.append((t[0].lower(), d, g, s, b, t[5].lower(), [p.lower() for p in t[6:]]))
        elif ch == "r":
            a, b = san(t[1]), san(t[2])
            if a != b:
                rs.append((a, b, parse_val(t[3])))
        elif ch == "c":
            a, b = san(t[1]), san(t[2])
            if a != b:
                cs.append((a, b, parse_val(t[3])))

    parent: dict[str, str] = {}

    def find(x: str) -> str:
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x

    def prio(n: str) -> int:
        if n in ("0", "vdd"):
            return 0
        if re.fullmatch(r"(x\d+|vo\d+)", n):
            return 1
        return 2

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra == rb:
            return
        if prio(rb) < prio(ra):
            ra, rb = rb, ra
        parent[rb] = ra

    for a, b, v in rs:
        if v < r_thresh:
            union(a, b)

    r_par: dict[tuple[str, str], float] = defaultdict(float)
    for a, b, v in rs:
        if v < r_thresh:
            continue
        ra, rb = find(a), find(b)
        if ra == rb:
            continue
        k = (ra, rb) if ra < rb else (rb, ra)
        r_par[k] += 1.0 / v

    adj: dict[str, dict[str, float]] = defaultdict(dict)
    for (a, b), gval in r_par.items():
        rv = 1.0 / gval
        adj[a][b] = rv
        adj[b][a] = rv

    c_gnd: dict[str, float] = defaultdict(float)
    for a, b, v in cs:
        ra, rb = find(a), find(b)
        if ra == rb:
            continue
        if ra in ("0", "vdd") and rb in ("0", "vdd"):
            continue
        if ra in ("0", "vdd"):
            c_gnd[rb] += v
        elif rb in ("0", "vdd"):
            c_gnd[ra] += v
        else:
            c_gnd[ra] += v
            c_gnd[rb] += v

    pinned = {"0", "vdd"}
    xs_m = []
    for name, d, g, s, b, mod, params in xs:
        dm, gm, sm, bm = find(d), find(g), find(s), find(b)
        pinned.update((dm, gm, sm, bm))
        xs_m.append((name, dm, gm, sm, bm, mod, params))
    for n in list(adj.keys()):
        if re.fullmatch(r"(x\d+|vo\d+)", n):
            pinned.add(n)

    changed = True
    while changed:
        changed = False
        for n in list(adj.keys()):
            if n in pinned or n not in adj:
                continue
            nbrs = adj[n]
            if len(nbrs) == 0:
                del adj[n]
                changed = True
            elif len(nbrs) == 1:
                u = next(iter(nbrs))
                if n in c_gnd:
                    c_gnd[u] += c_gnd.pop(n)
                del adj[u][n]
                del adj[n]
                changed = True
            elif len(nbrs) == 2:
                (u, r1), (v, r2) = list(nbrs.items())
                if u == v:
                    continue
                rtot = r1 + r2
                if n in c_gnd:
                    cn = c_gnd.pop(n)
                    c_gnd[u] += cn * (r2 / rtot)
                    c_gnd[v] += cn * (r1 / rtot)
                del adj[u][n]
                del adj[v][n]
                del adj[n]
                if v in adj[u]:
                    adj[u][v] = 1.0 / (1.0 / adj[u][v] + 1.0 / rtot)
                    adj[v][u] = adj[u][v]
                else:
                    adj[u][v] = rtot
                    adj[v][u] = rtot
                changed = True

    vac_lines = []
    in_p, out_p = set(), set()
    for name, d, g, s, b, mod, params in xs_m:
        for nd in (d, g, s, b):
            if re.fullmatch(r"x\d+", nd):
                in_p.add(nd)
            elif re.fullmatch(r"vo\d+", nd):
                out_p.add(nd)
        vac_lines.append(f"{name} ({d} {g} {s} {b}) {mod} " + " ".join(params))

    r_seen = set()
    nr = 0
    for u, nbrs in adj.items():
        for v, rv in nbrs.items():
            k = (u, v) if u < v else (v, u)
            if k in r_seen:
                continue
            r_seen.add(k)
            nr += 1
            for nd in (u, v):
                if re.fullmatch(r"x\d+", nd):
                    in_p.add(nd)
                elif re.fullmatch(r"vo\d+", nd):
                    out_p.add(nd)
            vac_lines.append(f"r{nr} ({u} {v}) res r={rv:.6g}")

    nc = 0
    ctot = 0.0
    for u, cv in c_gnd.items():
        if u in ("0", "vdd") or re.fullmatch(r"x\d+", u) or cv <= 0:
            continue
        nc += 1
        ctot += cv
        vac_lines.append(f"c{nc} ({u} 0) cap c={cv:.6g}")

    vac_inc = out_dir / f"{model_name}_rc.inc"
    vac_inc.write_text("\n".join(vac_lines) + "\n")
    in_list = sorted(in_p, key=lambda s: int(s[1:]))
    out_list = sorted(out_p, key=lambda s: int(s[2:]))
    meta = {
        "in_ports": in_list,
        "out_ports": out_list,
        "n_fets": len(xs_m),
        "n_r": nr,
        "n_c": nc,
        "c_tot_pf": round(ctot * 1e12, 3),
    }
    print(
        f"Wrote compact {model_name} VACASK inc: X={len(xs_m):,}, R={nr:,}, C={nc:,} "
        f"({ctot*1e12:.2f}pF), in={len(in_list)}, out={len(out_list)}",
        flush=True,
    )
    return vac_inc, meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pex-spice", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--vdd", type=float, required=True)
    ap.add_argument("--t-win-tt", type=float, default=5.0)
    ap.add_argument("--t-win-ss", type=float, default=8.0)
    ap.add_argument("--t-win-ff", type=float, default=4.0)
    ap.add_argument("--r-thresh", type=float, default=20.0)
    ap.add_argument("--corners", nargs="+", default=["tt", "ss", "ff"])
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    vac_inc, meta = build_compact_inc(Path(args.pex_spice), out_dir, args.model, r_thresh=args.r_thresh)

    d = np.load("/work/data/mnist.npz")
    x_test = d["x_test"].reshape(-1, 784).astype(np.float32) / 255.0
    y_test = d["y_test"].astype(np.int64)

    spec_map = {
        "tt": (0, "tt_25C", "tt", 25.0, args.vdd, 0, 1, args.t_win_tt),
        "ss": (1, "ss_125C", "ss", 125.0, round(args.vdd * 0.95, 4), 2, 3, args.t_win_ss),
        "ff": (2, "ff_m40C", "ff", -40.0, round(args.vdd * 1.05, 4), 4, 5, args.t_win_ff),
    }
    results = []
    for c in args.corners:
        sid, grp, cname, tc, vv, ia, ib, twin = spec_map[c]
        j = {
            "sample_id": sid,
            "model": args.model,
            "group": grp,
            "corner": cname,
            "temp_c": tc,
            "vdd": vv,
            "mnist_idx_a": ia,
            "mnist_idx_b": ib,
            "label_a": int(y_test[ia]),
            "label_b": int(y_test[ib]),
            "t_win_ns": twin,
        }
        res = run_one_sample(j, vac_inc, meta, x_test, out_dir)
        print("RESULT:", res, flush=True)
        results.append(res)

    (out_dir / "summary.json").write_text(
        json.dumps({"model": args.model, "vdd_nom": args.vdd, "meta": {k: v for k, v in meta.items() if k not in ("in_ports", "out_ports")}, "results": results}, indent=2)
    )


if __name__ == "__main__":
    main()
