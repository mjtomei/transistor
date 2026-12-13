#!/usr/bin/env python3
"""Rank and summarize Track-6 Local-RF / Conv Pareto sweep results vs Wave-19 MLP64 & literature baselines."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=str, default="results/t6_conv_sweep")
    ap.add_argument("--out-json", type=str, default="results/t6_conv_pareto_summary.json")
    args = ap.parse_args()

    p = Path(args.dir)
    rows = []
    for jf in sorted(p.glob("*.json")):
        if jf.name.endswith("_state.json") or jf.name.endswith("_summary.json"):
            continue
        try:
            d = json.loads(jf.read_text())
            if "mc_10k_pvt" not in d:
                continue
        except Exception:
            continue
        mc = d["mc_10k_pvt"]
        ext = d["extreme_corners_10k"]
        e_pj = float(mc["energy_pJ"])
        d_ns = float(mc["delay_ns"])
        edp_fjs = (e_pj * 1e3) * (d_ns * 1e-9)  # fJ * s
        l0 = d["fet_breakdown"]["per_layer"][0]
        rows.append({
            "tag": d["tag"],
            "tech": d["tech"],
            "vdd": float(d["vdd_nom"]),
            "arch": d["arch"],
            "n_fets": int(d["n_spice_fets"]),
            "parity_mv": float(d.get("parity_pt_vs_cuda_mean_mv", -1.0)),
            "tt_acc": float(d["tt_27C"]["acc"]),
            "mc_acc": float(mc["mean_acc"]),
            "mc_p05": float(mc["p05_acc"]),
            "mc_worst": float(mc["worst_acc"]),
            "ss125_acc": float(ext["ss_125C_09v"]["acc"]),
            "fs40_acc": float(ext["fs_m40C_09v"]["acc"]),
            "sf125_acc": float(ext["sf_125C_09v"]["acc"]),
            "power_mw": float(mc["power_mW"]),
            "delay_ns": d_ns,
            "delay_max_ns": float(d["tt_27C"]["delay_max_1k_ns"]),
            "energy_pj": e_pj,
            "edp_fjs": edp_fjs,
            "l0_inv_wire_um": float(l0["inv_wire_um"]),
            "l0_out_wire_um": float(l0["out_wire_um"]),
            "l0_alive": f"{l0['alive_neurons']}/{l0['total_neurons']}",
        })

    by_group: dict[str, list[dict]] = {}
    for r in rows:
        gk = f"{r['tech']}@{r['vdd']:.2f}V"
        by_group.setdefault(gk, []).append(r)

    for gk, grp in sorted(by_group.items()):
        print(f"\n==================== {gk} ({len(grp)} models) ====================")
        print(f"{'Tag':30s} | {'FETs':>6s} | {'TT%':>6s} | {'MC%':>6s} | {'P05%':>6s} | {'SS%':>6s} | {'FS%':>6s} | {'P(mW)':>6s} | {'D(ns)':>5s} | {'E(pJ)':>7s} | {'EDP(fJs)':>8s} | {'L0w(um)':>9s}")
        print("-" * 128)
        for r in sorted(grp, key=lambda x: -x["mc_acc"]):
            print(
                f"{r['tag']:30s} | {r['n_fets']:6,d} | {r['tt_acc']:6.2f} | {r['mc_acc']:6.2f} | {r['mc_p05']:6.2f} | "
                f"{r['ss125_acc']:6.2f} | {r['fs40_acc']:6.2f} | {r['power_mw']:6.1f} | {r['delay_ns']:5.2f} | "
                f"{r['energy_pj']:7.1f} | {r['edp_fjs']:8.5f} | {r['l0_inv_wire_um']:4.1f}/{r['l0_out_wire_um']:4.1f}"
            )

    Path(args.out_json).write_text(json.dumps({"groups": by_group}, indent=2))
    print(f"\nWrote {args.out_json}")


if __name__ == "__main__":
    main()
