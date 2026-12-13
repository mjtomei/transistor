#!/usr/bin/env python3
"""Analyze Track 3 Low-Vdd x Longer-L Pareto Sweep Results (SKY130A & ASAP7)."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SWEEP_DIR = ROOT / "results" / "t3_lowvdd_sweep"
BASE_DIR = ROOT / "results" / "runpod_wave19_mlp"


def load_rows(pdk: str) -> list[dict]:
    rows = []
    # Include baseline v1 reference points
    for bname in [f"w19_{pdk}_mlp64_ed05.json", f"w19_{pdk}_mlp64_lp_ed15.json"]:
        bp = BASE_DIR / bname
        if bp.exists():
            d = json.loads(bp.read_text())
            d["_is_baseline"] = True
            rows.append(d)
    for p in sorted(SWEEP_DIR.glob(f"t3_{pdk}_*.json")):
        d = json.loads(p.read_text())
        d["_is_baseline"] = False
        rows.append(d)
    return rows


def summarize_pdk(pdk: str) -> list[dict]:
    rows = load_rows(pdk)
    if not rows:
        print(f"\nNo results found for {pdk}.")
        return []
    print(f"\n==================== TRACK 3 PARETO TABLE: {pdk.upper()} ({len(rows)} trunks) ====================")
    hdr = (
        f"{'TAG':34s} | {'Vdd':4s} | {'Ln/Lp':9s} | {'FETs':5s} | "
        f"{'TT%':5s} | {'MC%':5s} | {'W_MC%':5s} | {'SS%':5s} | {'FS%':5s} | {'SF%':5s} | "
        f"{'P_tt':6s} | {'D_tt':5s} | {'D_ss':5s} | {'E_mc':6s} | {'EstRC_E':7s} | {'EDP':6s}"
    )
    print(hdr)
    print("-" * len(hdr))

    # Empirical SKY130 post-R+C+Cc scaling ratio from signed-off w19_sky130_mlp64_ed05:
    # pre-layout E_mc=349.8 pJ -> post-layout E(t95)=839 pJ (2.40x)
    # pre-layout D_ss=5.57 ns  -> post-layout SS125 t95=10.29 ns (1.85x)
    # And die area / wire C scales ~ linearly with n_physical_mosfets / 8180!
    summary = []
    for d in sorted(rows, key=lambda x: (x["vdd_nom"], x["l_syn_n_um"], x["l_syn_p_um"], x["tag"])):
        tt = d["tt_27C"]
        mc = d["mc_10k_pvt"]
        ext = d["extreme_corners_10k"]
        ss = ext["ss_125C_09v"]
        fs = ext["fs_m40C_09v"]
        sf = ext["sf_125C_09v"]
        fets = d["n_physical_mosfets"]
        e_mc = mc["energy_pJ"]
        d_mc = mc["delay_ns"]
        edp_fjs = (e_mc / 1e3) * d_mc / 1e3
        # Rough post-RC estimate scaled by FET count ratio (for SKY130)
        rc_scale = 2.40 * (fets / 8180.0) if pdk == "sky130" else 1.0
        est_rc_e = e_mc * rc_scale
        mark = "*" if d["_is_baseline"] else " "
        print(
            f"{mark}{d['tag']:33s} | {d['vdd_nom']:4.2f} | {d['l_syn_n_um']:.2f}/{d['l_syn_p_um']:.2f} | {fets:5d} | "
            f"{tt['acc']:5.2f} | {mc['mean_acc']:5.2f} | {mc['worst_acc']:5.2f} | "
            f"{ss['acc']:5.2f} | {fs['acc']:5.2f} | {sf['acc']:5.2f} | "
            f"{tt['power_mW']:5.1f}m | {tt['delay_ns']:5.2f} | {ss['delay_ns']:5.2f} | "
            f"{e_mc:5.1f}p | {est_rc_e:6.1f}p | {edp_fjs:.4f}"
        )
        summary.append({
            "tag": d["tag"],
            "is_baseline": d["_is_baseline"],
            "vdd_nom": d["vdd_nom"],
            "l_syn_n_um": round(d["l_syn_n_um"], 3),
            "l_syn_p_um": round(d["l_syn_p_um"], 3),
            "keep": d["keep"],
            "energy_weight": d["energy_weight"],
            "delay_weight": d["delay_weight"],
            "n_physical_mosfets": fets,
            "tt_acc": round(tt["acc"], 2),
            "mc_acc": round(mc["mean_acc"], 2),
            "mc_worst_acc": round(mc["worst_acc"], 2),
            "mc_p05_acc": round(mc["p05_acc"], 2),
            "ss125_acc": round(ss["acc"], 2),
            "fs40_acc": round(fs["acc"], 2),
            "sf125_acc": round(sf["acc"], 2),
            "tt_power_mw": round(tt["power_mW"], 2),
            "tt_delay_ns": round(tt["delay_ns"], 2),
            "ss125_delay_ns": round(ss["delay_ns"], 2),
            "mc_energy_pj": round(e_mc, 2),
            "est_rc_energy_pj": round(est_rc_e, 1),
            "edp_fjs": round(edp_fjs, 5),
        })

    # Highlight Pareto winners meeting Acc >= 96.8% & SS125 delay < 11 ns (for SKY130)
    if pdk == "sky130":
        cands = [r for r in summary if not r["is_baseline"] and r["mc_acc"] >= 96.80 and r["ss125_delay_ns"] <= 12.0]
        cands.sort(key=lambda x: x["est_rc_energy_pj"])
        print("\n>>> TOP SKY130A SIGNOFF CANDIDATES (MC >= 96.80% & Pre-layout SS125 D <= 12 ns):")
        for r in cands[:8]:
            print(
                f"  {r['tag']:34s} | Vdd={r['vdd_nom']:.2f}V L=({r['l_syn_n_um']:.2f}/{r['l_syn_p_um']:.2f}) | "
                f"TT={r['tt_acc']:.2f}% MC={r['mc_acc']:.2f}% (W={r['mc_worst_acc']:.2f}%) | "
                f"P={r['tt_power_mw']:.1f}mW D_ss={r['ss125_delay_ns']:.2f}ns | "
                f"E_mc={r['mc_energy_pj']:.1f}pJ (EstPostRC={r['est_rc_energy_pj']:.0f}pJ)"
            )
    return summary


def main() -> None:
    sky = summarize_pdk("sky130")
    asap = summarize_pdk("asap7")
    out = ROOT / "results" / "t3_lowvdd_pareto_summary.json"
    out.write_text(json.dumps({"sky130": sky, "asap7": asap}, indent=2))
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
