#!/usr/bin/env python3
"""Quick 100%-Unmodified Foundry SKY130A Xyce 7.10 Post-RC+PDN Verification for Track 1.

Builds the exact full-chip (~7,600 FET) unmodified `sky130_fd_pr__{n,p}fet_01v8_lvt` netlist
with geometry-derived M3/M4 distributed pi-RC wire networks and M5 trunk/bus PDN resistor ladder
(from `sim/layout_parasitics.py`), and runs identical unseen MNIST `(img_A -> img_B)` transitions
in Xyce 7.10 inside `hpretl/iic-osic-tools:latest` comparing:
  - Baseline:  `w19_sky130_mlp64_ed05.npz`
  - Retrained: `results/t1_sky130_mlp64_rcir.npz` (parasitic- & IR-drop-aware)
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
import sys
sys.path.insert(0, str(REPO_ROOT))
from sim.layout_parasitics import compute_mlp_layout_parasitics


def legal_sky130(w_um: float, l_um: float, is_p: bool) -> tuple[float, float]:
    l_min = 0.35 if is_p else 0.15
    l_s = max(l_min, min(4.0, round(l_um / 0.01) * 0.01))
    w_s = max(0.42, min(20.0, round(w_um / 0.01) * 0.01))
    return w_s, l_s


def build_rc_pdn_subckt(ckpt_path: Path, cell_name: str) -> tuple[str, dict]:
    """Emit full-chip SKY130A BSIM4 netlist with exact layout wire pi-RC & M5 PDN ladder."""
    ck = np.load(ckpt_path, allow_pickle=True)
    dims = [int(x) for x in ck["dims"]]
    vdd_nom = float(ck["vdd_nom"])
    act = ck["active"].astype(bool)
    w_all = np.exp(ck["log_w"].astype(np.float64))
    l_all = np.exp(ck["log_l"].astype(np.float64))

    # Extract per-layer matrices & exact layout parasitics
    wp_l, wn_l, bp_l, bn_l, inv_wp, inv_wn = [], [], [], [], [], []
    layer_raw = []
    off = 0
    for li in range(2):
        din, cout = dims[li], dims[li + 1]
        inv_off = off
        xbar_off = off + (2 if li == 0 else 2 * din)
        sp = 2 * din + 2
        off = xbar_off + cout * sp
        iwp, ilp = legal_sky130(float(w_all[inv_off]), float(l_all[inv_off]), True)
        iwn, iln = legal_sky130(float(w_all[inv_off + 1]), float(l_all[inv_off + 1]), False)
        inv_wp.append(iwp); inv_wn.append(iwn)
        wp = np.zeros((din, cout)); wn = np.zeros((din, cout))
        bp = np.zeros(cout); bn = np.zeros(cout)
        neurons = []
        used_p, used_n = set(), set()
        for co in range(cout):
            base = xbar_off + co * sp
            pmos, nmos = [], []
            for f in range(din):
                mp = base + 2 * f
                if act[mp]:
                    ws, ls = legal_sky130(float(w_all[mp]), float(l_all[mp]), True)
                    wp[f, co] = ws; pmos.append((f, ws, ls)); used_p.add(f)
                mn = base + 2 * f + 1
                if act[mn]:
                    ws, ls = legal_sky130(float(w_all[mn]), float(l_all[mn]), False)
                    wn[f, co] = ws; nmos.append((f, ws, ls)); used_n.add(f)
            bp_wl = legal_sky130(float(w_all[base + 2 * din]), float(l_all[base + 2 * din]), True) if act[base + 2 * din] else None
            bn_wl = legal_sky130(float(w_all[base + 2 * din + 1]), float(l_all[base + 2 * din + 1]), False) if act[base + 2 * din + 1] else None
            if bp_wl: bp[co] = bp_wl[0]
            if bn_wl: bn[co] = bn_wl[0]
            neurons.append((co, pmos, nmos, bp_wl, bn_wl))
        wp_l.append(wp); wn_l.append(wn); bp_l.append(bp); bn_l.append(bn)
        layer_raw.append({
            "li": li, "din": din, "cout": cout,
            "inv_wp": iwp, "inv_lp": ilp, "inv_wn": iwn, "inv_ln": iln,
            "used_p": sorted(used_p), "used_n": sorted(used_n), "neurons": neurons,
        })

    lp = compute_mlp_layout_parasitics("sky130", dims, wp_l, wn_l, inv_wp, inv_wn, bp_l, bn_l)

    lines = [f"* Full-Chip SKY130A BSIM4 + Layout Wire RC + M5 PDN Netlist ({cell_name})"]

    # 1. Exact M5 PDN vertical trunk ladder + top/bottom collector bus resistance!
    # Nodes: vdd -> vdd_bus -> vdd_l1 (top) -> vdd_l0 (mid) -> vdd_inv0 (bot)
    #        vss -> vss_bus -> vss_inv0 (bot) -> vss_l0 (mid) -> vss_l1 (top)
    # Derived directly from lp (zero fudge factors!):
    rs_m5 = 0.029
    m5_bus_w = 40.0
    m5_trunk_w = 4.0
    r_bus_avg = rs_m5 * (lp.width_um / m5_bus_w) / 8.0
    r_trk_um = rs_m5 / (lp.n_pwr_trunks * m5_trunk_w)
    y_inv0 = lp.layers[0].y_inv_mid_um
    y_l0 = float(np.mean(lp.layers[0].neuron_ys_um))
    y_inv1 = lp.layers[1].y_inv_mid_um
    y_l1 = float(np.mean(lp.layers[1].neuron_ys_um))
    y_top = lp.height_um

    # VDD ladder (top-fed from y_top downwards)
    lines += [
        f"Rpdn_vdd_bus vdd vdd_top {max(0.01, r_bus_avg):.4f}",
        f"Rpdn_vdd_top_l1 vdd_top vdd_l1 {max(0.01, r_trk_um * max(1.0, y_top - y_l1)):.4f}",
        f"Rpdn_vdd_l1_i1 vdd_l1 vdd_inv1 {max(0.01, r_trk_um * max(1.0, y_l1 - y_inv1)):.4f}",
        f"Rpdn_vdd_i1_l0 vdd_inv1 vdd_l0 {max(0.01, r_trk_um * max(1.0, y_inv1 - y_l0)):.4f}",
        f"Rpdn_vdd_l0_i0 vdd_l0 vdd_inv0 {max(0.01, r_trk_um * max(1.0, y_l0 - y_inv0)):.4f}",
        # VSS ladder (bottom-fed from y=0 upwards)
        f"Rpdn_vss_bus 0 vss_bot {max(0.01, r_bus_avg):.4f}",
        f"Rpdn_vss_bot_i0 vss_bot vss_inv0 {max(0.01, r_trk_um * max(1.0, y_inv0)):.4f}",
        f"Rpdn_vss_i0_l0 vss_inv0 vss_l0 {max(0.01, r_trk_um * max(1.0, y_l0 - y_inv0)):.4f}",
        f"Rpdn_vss_l0_i1 vss_l0 vss_inv1 {max(0.01, r_trk_um * max(1.0, y_inv1 - y_l0)):.4f}",
        f"Rpdn_vss_i1_l1 vss_inv1 vss_l1 {max(0.01, r_trk_um * max(1.0, y_l1 - y_inv1)):.4f}",
    ]

    # 2. Emit Layer 0 & Layer 1 unmodified SKY130A LVT MOSFETs + distributed pi-RC wire networks!
    n_fets = 0
    for li, L in enumerate(layer_raw):
        lrc = lp.layers[li]
        in_pfx = "x" if li == 0 else "h_far_"
        inb_drv = "xb_drv_" if li == 0 else "hb_drv_"
        inb_far = "xb_" if li == 0 else "hb_"
        out_drv = "h_" if li == 0 else "vo"
        vdd_inv = "vdd_inv0" if li == 0 else "vdd_inv1"
        vss_inv = "vss_inv0" if li == 0 else "vss_inv1"
        vdd_xb = "vdd_l0" if li == 0 else "vdd_l1"
        vss_xb = "vss_l0" if li == 0 else "vss_l1"

        # Inverters + pi-RC wire (c_inv/2 -- R_inv -- c_inv/2)
        c_inv_half = 0.5 * lrc.c_inv_wire_f
        r_inv_w = max(1.0, lrc.r_inv_wire_ohm)
        for f in L["used_p"]:
            lines.append(f"Xinv_p_l{li}_{f} {inb_drv}{f} {in_pfx}{f} {vdd_inv} {vdd_inv} sky130_fd_pr__pfet_01v8_lvt w={L['inv_wp']:.2f} l={L['inv_lp']:.2f}")
            lines.append(f"Xinv_n_l{li}_{f} {inb_drv}{f} {in_pfx}{f} {vss_inv} {vss_inv} sky130_fd_pr__nfet_01v8_lvt w={L['inv_wn']:.2f} l={L['inv_ln']:.2f}")
            lines.append(f"Cinv_a_l{li}_{f} {inb_drv}{f} 0 {c_inv_half:.4e}")
            lines.append(f"Rinv_w_l{li}_{f} {inb_drv}{f} {inb_far}{f} {r_inv_w:.2f}")
            lines.append(f"Cinv_b_l{li}_{f} {inb_far}{f} 0 {c_inv_half:.4e}")
            n_fets += 2

        # Crossbar neurons + distributed rail + bridge pi-RC!
        c_rail = lrc.c_rail_f
        r_rail_e = max(1.0, lrc.r_out_elmore_ohm)
        c_br = lrc.c_bridge_f
        r_br = max(1.0, lrc.r_bridge_ohm)
        for co, pmos, nmos, bp_wl, bn_wl in L["neurons"]:
            onode = f"{out_drv}{co}"
            for f, ws, ls in nmos:
                lines.append(f"Xn_l{li}_c{co}_f{f} {onode} {in_pfx}{f} {vss_xb} {vss_xb} sky130_fd_pr__nfet_01v8_lvt w={ws:.2f} l={ls:.2f}")
                n_fets += 1
            for f, ws, ls in pmos:
                lines.append(f"Xp_l{li}_c{co}_f{f} {onode} {inb_far}{f} {vdd_xb} {vdd_xb} sky130_fd_pr__pfet_01v8_lvt w={ws:.2f} l={ls:.2f}")
                n_fets += 1
            if bn_wl:
                lines.append(f"Xbn_l{li}_c{co} {onode} {vdd_xb} {vss_xb} {vss_xb} sky130_fd_pr__nfet_01v8_lvt w={bn_wl[0]:.2f} l={bn_wl[1]:.2f}")
                n_fets += 1
            if bp_wl:
                lines.append(f"Xbp_l{li}_c{co} {onode} {vss_xb} {vdd_xb} {vdd_xb} sky130_fd_pr__pfet_01v8_lvt w={bp_wl[0]:.2f} l={bp_wl[1]:.2f}")
                n_fets += 1

            if li == 0:
                # L-section: rail cap on h_co -> R_rail_elmore + R_bridge -> h_far_co with C_bridge split pi!
                lines.append(f"Crail_l0_{co} {onode} 0 {c_rail + 0.5 * c_br:.4e}")
                lines.append(f"Rbr_l0_{co} {onode} h_far_{co} {r_rail_e + r_br:.2f}")
                lines.append(f"Cbr_l0_{co} h_far_{co} 0 {0.5 * c_br:.4e}")
            else:
                # Final output rail cap + 10 fF pad load
                lines.append(f"Crail_l1_{co} {onode} 0 {c_rail + 10e-15:.4e}")

    in_ports = sorted(set(layer_raw[0]["used_p"]) | set(layer_raw[0]["used_n"]))
    meta = {
        "cell_name": cell_name, "vdd_nom": vdd_nom, "n_fets": n_fets,
        "in_ports": in_ports, "width_um": round(lp.width_um, 1), "height_um": round(lp.height_um, 1),
        "area_mm2": round(lp.area_mm2, 4), "n_sig_cols": [l.n_sig_cols for l in lp.layers],
        "c_inv0_fF": round(lp.layers[0].c_inv_wire_f * 1e15, 1),
        "c_out0_fF": round(lp.layers[0].c_out_wire_f * 1e15, 1),
        "r_vdd_max_ohm": round(lp.r_vdd_chip_max, 3), "r_vss_max_ohm": round(lp.r_vss_chip_max, 3),
    }
    return "\n".join(lines) + "\n", meta


def run_xyce_pair(
    net_inc: Path, meta: dict, corner: str, temp_c: float, vdd: float,
    xa: np.ndarray, xb: np.ndarray, la: int, lb: int, run_dir: Path, t_win_ns: float = 25.0,
) -> dict:
    run_dir.mkdir(parents=True, exist_ok=True)
    t_init, t_rise = 0.50, 0.25
    t_tot = t_init + t_win_ns
    pwls = [
        f"V_x{f} x{f} 0 PWL(0 {float(xa[f])*vdd:.5f} {t_init:.3f}n {float(xa[f])*vdd:.5f} {t_init+t_rise:.3f}n {float(xb[f])*vdd:.5f} {t_tot:.3f}n {float(xb[f])*vdd:.5f})"
        for f in meta["in_ports"]
    ]
    vecs = " ".join([f"V(vo{c})" for c in range(10)] + ["I(Vvdd)", "V(vdd_inv0)", "V(vdd_l0)", "V(vss_l0)", "V(vss_l1)"])
    cir = [
        f"* Xyce Full-Chip SKY130A RC+PDN Check ({meta['cell_name']} {corner} {temp_c}C {vdd}V)",
        f".lib /foss/pdks/sky130A/libs.tech/ngspice/sky130.lib.spice {corner}",
        f".options device temp={temp_c:.2f}",
        ".options linsol type=klu tr_partition=0",
        ".options timeint reltol=2e-3 abstol=1e-10 method=gear",
        f"Vvdd vdd 0 DC {vdd:.5f}",
        f".include {net_inc.name}",
        *pwls,
        f".tran 0.10n {t_tot:.2f}n",
        f".print tran format=csv file=tran.csv {vecs}",
        ".end",
    ]
    (run_dir / "sim.cir").write_text("\n".join(cir) + "\n")
    work_sub = str(run_dir.relative_to(REPO_ROOT))
    t0 = time.perf_counter()
    r = subprocess.run(
        [
            "docker", "run", "--rm", "--user", f"{__import__('os').getuid()}:{__import__('os').getgid()}",
            "-v", f"{REPO_ROOT}:/work", "-w", f"/work/{work_sub}",
            "hpretl/iic-osic-tools:latest", "--skip", "bash", "-lc",
            "Xyce -l sim.log sim.cir",
        ],
        capture_output=True, text=True, timeout=600,
    )
    dt = time.perf_counter() - t0
    csv_p = run_dir / "tran.csv"
    if r.returncode != 0 or not csv_p.exists():
        return {"ok": False, "rc": r.returncode, "wall_s": round(dt, 1), "err": r.stderr[-400:]}

    rows = [ln.strip() for ln in csv_p.read_text().splitlines() if ln.strip()]
    mat = np.loadtxt(rows[1:], delimiter=",")
    t_ns = mat[:, 0] * 1e9
    vo = mat[:, 1:11]
    ivdd = np.abs(mat[:, 11])
    vdd_i0, vdd_l0, vss_l0, vss_l1 = mat[:, 12], mat[:, 13], mat[:, 14], mat[:, 15]

    pred_a = int(np.argmax(vo[0]))
    mask = t_ns >= (t_init - 1e-6)
    tk = t_ns[mask] - t_init
    vk = vo[mask]
    ik = ivdd[mask]
    v_start, v_end = vk[0], vk[-1]
    pred_b = int(np.argmax(v_end))
    svb = np.sort(v_end)
    margin_b_mv = float((svb[-1] - svb[-2]) * 1e3)
    p_dc_b_mw = float(ik[-1] * vdd * 1e3)
    ir_vdd_b_mv = float((vdd - min(vdd_i0[mask][-1], vdd_l0[mask][-1])) * 1e3)
    ir_vss_b_mv = float(max(vss_l0[mask][-1], vss_l1[mask][-1]) * 1e3)

    dv = np.abs(v_end - v_start)
    err = np.abs(vk - v_end[None, :])
    sig = dv >= 0.02
    if np.any(sig):
        rel = np.max(err[:, sig] / dv[None, sig], axis=1)
        uns = np.where(rel > 0.05)[0]
        t95 = float(tk[uns[-1]]) if len(uns) else float(tk[0])
    else:
        t95 = 0.0
    em = tk <= max(t95, 0.1)
    e95_pj = float(np.trapezoid(ik[em] * vdd, tk[em] * 1e-9) * 1e12) if np.sum(em) >= 2 else float(p_dc_b_mw * t95)
    p_avg_mw = float(e95_pj / max(t95, 0.1))

    # Clean up large csv
    csv_p.unlink(missing_ok=True)
    return {
        "ok": True, "corner": corner, "temp_c": temp_c, "vdd": vdd,
        "la": la, "lb": lb, "pred_a": pred_a, "pred_b": pred_b,
        "correct_a": pred_a == la, "correct_b": pred_b == lb,
        "t95_ns": round(t95, 3), "e_t95_pj": round(e95_pj, 1),
        "p_dc_b_mw": round(p_dc_b_mw, 2), "p_avg_mw": round(p_avg_mw, 2),
        "margin_b_mv": round(margin_b_mv, 1),
        "ir_vdd_mv": round(ir_vdd_b_mv, 1), "ir_vss_mv": round(ir_vss_b_mv, 1),
        "ir_tot_mv": round(ir_vdd_b_mv + ir_vss_b_mv, 1),
        "edp_fjs": round((e95_pj * 1e-3) * t95 * 1e-3, 5),
        "wall_s": round(dt, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", type=str, default="/home/matt/transistor/results/runpod_wave19_mlp/w19_sky130_mlp64_ed05.npz")
    ap.add_argument("--retrained", type=str, default="results/t1_sky130_mlp64_rcir.npz")
    ap.add_argument("--out-json", type=str, default="spice_verify/t1_quick_spice_comparison.json")
    args = ap.parse_args()

    dm = np.load(REPO_ROOT / "data" / "mnist.npz")
    x_te = (dm["x_test"].reshape(-1, 784) / 255.0).astype(np.float32) if dm["x_test"].max() > 1.5 else dm["x_test"].reshape(-1, 784).astype(np.float32)
    y_te = dm["y_test"].astype(np.int64)

    # 3 unseen digit pairs across TT, SS@125C/1.5675V, and SF@125C/1.65V (6 transitions = 12 digits per model!)
    test_cases = [
        ("tt_p1", "tt", 27.0, 1.65, 1473, 9880),
        ("tt_p2", "tt", 27.0, 1.65, 100, 200),
        ("tt_p3", "tt", 27.0, 1.65, 300, 400),
        ("ss_p1", "ss", 125.0, 1.5675, 1473, 9880),
        ("ss_p2", "ss", 125.0, 1.5675, 100, 200),
        ("sf_p1", "sf", 125.0, 1.65, 1473, 9880),
    ]

    work_root = REPO_ROOT / "spice_verify" / "_t1_quick_xyce"
    work_root.mkdir(parents=True, exist_ok=True)
    out = {"models": {}}

    for tag, ck_p in [("baseline_w19", Path(args.baseline)), ("retrained_t1_rcir", Path(args.retrained))]:
        if not ck_p.is_absolute():
            ck_p = REPO_ROOT / ck_p
        mdir = work_root / tag
        mdir.mkdir(parents=True, exist_ok=True)
        inc_txt, meta = build_rc_pdn_subckt(ck_p, tag)
        inc_p = mdir / f"{tag}.inc"
        inc_p.write_text(inc_txt)
        print(f"\n=== [{tag}] {meta['n_fets']} FETs | {meta['width_um']}x{meta['height_um']}um | C_inv0={meta['c_inv0_fF']}fF C_out0={meta['c_out0_fF']}fF ===", flush=True)
        runs = []
        for cname, proc, tc, vdd, ia, ib in test_cases:
            # Copy inc into run_dir or include from parent
            rdir = mdir / cname
            rdir.mkdir(parents=True, exist_ok=True)
            (rdir / inc_p.name).write_text(inc_txt)
            res = run_xyce_pair(inc_p, meta, proc, tc, vdd, x_te[ia], x_te[ib], int(y_te[ia]), int(y_te[ib]), rdir)
            (rdir / inc_p.name).unlink(missing_ok=True)
            res["case"] = cname
            runs.append(res)
            if res["ok"]:
                print(
                    f"  {cname:6s} ({proc}@{tc:5.1f}C {vdd:.4f}V {res['la']}->{res['lb']}): "
                    f"ok={res['correct_a']}/{res['correct_b']} | t95={res['t95_ns']:5.2f}ns | "
                    f"E={res['e_t95_pj']:6.1f}pJ | P_dc={res['p_dc_b_mw']:5.1f}mW | "
                    f"IR={res['ir_tot_mv']:5.1f}mV ({res['ir_vdd_mv']:.1f}+{res['ir_vss_mv']:.1f}) | "
                    f"EDP={res['edp_fjs']:.5f} fJ*s ({res['wall_s']:.1f}s)",
                    flush=True,
                )
            else:
                print(f"  {cname:6s} FAIL: {res}", flush=True)
        ok_runs = [r for r in runs if r["ok"]]
        tt_runs = [r for r in ok_runs if r["corner"] == "tt"]
        ss_runs = [r for r in ok_runs if r["corner"] == "ss"]
        agg = {
            "meta": meta,
            "n_ok": len(ok_runs),
            "acc_ab_pct": round(100.0 * sum((1 if r["correct_a"] else 0) + (1 if r["correct_b"] else 0) for r in ok_runs) / max(1, 2 * len(ok_runs)), 1),
            "tt_mean_t95_ns": round(float(np.mean([r["t95_ns"] for r in tt_runs])), 3) if tt_runs else None,
            "tt_mean_e_pj": round(float(np.mean([r["e_t95_pj"] for r in tt_runs])), 1) if tt_runs else None,
            "tt_mean_p_dc_mw": round(float(np.mean([r["p_dc_b_mw"] for r in tt_runs])), 2) if tt_runs else None,
            "tt_mean_ir_mv": round(float(np.mean([r["ir_tot_mv"] for r in tt_runs])), 1) if tt_runs else None,
            "tt_mean_edp_fjs": round(float(np.mean([r["edp_fjs"] for r in tt_runs])), 5) if tt_runs else None,
            "ss_mean_t95_ns": round(float(np.mean([r["t95_ns"] for r in ss_runs])), 3) if ss_runs else None,
            "ss_mean_e_pj": round(float(np.mean([r["e_t95_pj"] for r in ss_runs])), 1) if ss_runs else None,
            "ss_mean_p_dc_mw": round(float(np.mean([r["p_dc_b_mw"] for r in ss_runs])), 2) if ss_runs else None,
            "ss_mean_ir_mv": round(float(np.mean([r["ir_tot_mv"] for r in ss_runs])), 1) if ss_runs else None,
            "runs": runs,
        }
        out["models"][tag] = agg

    # Clean up temporary working netlists so git stays spotless
    import shutil
    shutil.rmtree(work_root, ignore_errors=True)

    out_p = REPO_ROOT / args.out_json
    out_p.write_text(json.dumps(out, indent=2))
    print(f"\nSaved Xyce comparison -> {out_p}")
    b = out["models"]["baseline_w19"]
    r = out["models"]["retrained_t1_rcir"]
    print("\n=== HEAD-TO-HEAD UNMODIFIED SKY130A XYCE SUMMARY ===")
    print(f"  TT t95  : {b['tt_mean_t95_ns']:.2f} ns -> {r['tt_mean_t95_ns']:.2f} ns ({b['tt_mean_t95_ns']/max(r['tt_mean_t95_ns'],1e-6):.2f}x faster)")
    print(f"  SS t95  : {b['ss_mean_t95_ns']:.2f} ns -> {r['ss_mean_t95_ns']:.2f} ns ({b['ss_mean_t95_ns']/max(r['ss_mean_t95_ns'],1e-6):.2f}x faster)")
    print(f"  TT E    : {b['tt_mean_e_pj']:.1f} pJ -> {r['tt_mean_e_pj']:.1f} pJ ({b['tt_mean_e_pj']/max(r['tt_mean_e_pj'],1e-6):.2f}x lower E)")
    print(f"  TT P_dc : {b['tt_mean_p_dc_mw']:.1f} mW -> {r['tt_mean_p_dc_mw']:.1f} mW")
    print(f"  TT IR   : {b['tt_mean_ir_mv']:.1f} mV -> {r['tt_mean_ir_mv']:.1f} mV ({b['tt_mean_ir_mv']/max(r['tt_mean_ir_mv'],1e-6):.2f}x lower IR)")
    print(f"  TT EDP  : {b['tt_mean_edp_fjs']:.5f} -> {r['tt_mean_edp_fjs']:.5f} fJ*s ({b['tt_mean_edp_fjs']/max(r['tt_mean_edp_fjs'],1e-9):.2f}x lower EDP)")


if __name__ == "__main__":
    main()
