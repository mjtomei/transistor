#!/usr/bin/env python3
"""Ultra-fast verification of BSIM-LUT v2 bank accuracy vs unmodified ngspice at low Vdd & longer L.

Groups all (Vdd, L_syn) test neurons into ONE ngspice netlist per (pdk, corner, temp)
so sky130.lib.spice is only loaded 5 times total (8 ngspice processes in parallel -> ~15s!).
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "spice_verify" / "t3_lut_verify"
WORK.mkdir(parents=True, exist_ok=True)


def run_batch_in_eda(cir_files: list[str], workers: int = 8, timeout: int = 360) -> None:
    list_file = WORK / "cir_list.txt"
    list_file.write_text("\n".join(cir_files) + "\n")
    cmd = f"xargs -a cir_list.txt -P {workers} -I{{}} sh -c 'ngspice -b \"{{}}\" >/dev/null 2>&1 || echo FAIL:{{}}'"
    r = subprocess.run(
        [
            "docker", "run", "--rm", "--user", f"{os.getuid()}:{os.getgid()}",
            "-v", f"{ROOT}:/work",
            "-w", "/work/spice_verify/t3_lut_verify",
            "hpretl/iic-osic-tools:latest", "--skip", "bash", "-lc", cmd,
        ],
        capture_output=True, text=True, timeout=timeout,
    )
    if r.returncode != 0 or any(ln.startswith("FAIL:") for ln in r.stdout.splitlines()):
        raise RuntimeError(f"Batch ngspice failed: rc={r.returncode} out={r.stdout[-400:]} err={r.stderr[-400:]}")


def interp_lut_2d(tbl: np.ndarray, vg_min: float, vg_max: float, vd_min: float, vd_max: float, vg: np.ndarray, vd: np.ndarray) -> np.ndarray:
    ng, nd = tbl.shape
    fg = np.clip((vg - vg_min) / (vg_max - vg_min) * (ng - 1), 0.0, ng - 1.00001)
    fd = np.clip((vd - vd_min) / (vd_max - vd_min) * (nd - 1), 0.0, nd - 1.00001)
    ig = fg.astype(np.int64)
    id0 = fd.astype(np.int64)
    tg = fg - ig
    td = fd - id0
    return (
        (1 - tg) * ((1 - td) * tbl[ig, id0] + td * tbl[ig, id0 + 1])
        + tg * ((1 - td) * tbl[ig + 1, id0] + td * tbl[ig + 1, id0 + 1])
    )


def check_svd_error(b: np.lib.npyio.NpzFile, corner_tag: str, l_idx: int, vdd: float, is_p: bool, rank: int = 4) -> dict:
    tags = [str(x) for x in b["tags"].tolist()]
    slot = tags.index(corner_tag)
    tbl = b["id_p" if is_p else "id_n"][slot, l_idx].astype(np.float64)
    vg_raw = np.linspace(float(b["vg_min"]), float(b["vg_max"]), tbl.shape[0])
    vd_raw = np.linspace(float(b["vd_min"]), float(b["vd_max"]), tbl.shape[1])
    vg_grid = np.linspace(0.0, vdd, 129)
    vd_grid = np.linspace(0.0, vdd, 129)
    out = np.empty((129, 129), dtype=np.float64)
    for i, g in enumerate(vg_grid):
        ig = int(np.clip(np.searchsorted(vg_raw, g) - 1, 0, len(vg_raw) - 2))
        tg = (g - vg_raw[ig]) / (vg_raw[ig + 1] - vg_raw[ig])
        row = (1.0 - tg) * tbl[ig] + tg * tbl[ig + 1]
        out[i] = np.interp(vd_grid, vd_raw, row)
    U, S, Vt = np.linalg.svd(out, full_matrices=False)
    rec = (U[:, :rank] * S[:rank]) @ Vt[:rank, :]
    imax = float(out.max())
    max_err_pct = float(np.max(np.abs(rec - out)) / max(imax, 1e-12) * 100.0)
    return {"imax_uA_per_um": round(imax * 1e6, 3), "svd4_max_err_pct": round(max_err_pct, 4)}


def main() -> None:
    t0 = time.perf_counter()
    for f in WORK.glob("*.cir"):
        f.unlink(missing_ok=True)
    for f in WORK.glob("*.txt"):
        f.unlink(missing_ok=True)
    (WORK / ".spiceinit").write_text("set ngbehavior=hsa\nset ng_nomodcheck\nset skywaterpdk\nset num_threads=1\n")

    b_sky = np.load(ROOT / "sim/bsim_luts/bsim_lut_v2_bank_sky130_lvt.npz", allow_pickle=True)
    b_asap = np.load(ROOT / "sim/bsim_luts/bsim_lut_v2_bank_asap7_rvt.npz", allow_pickle=True)

    rng = np.random.default_rng(1234)
    n_cases = 6
    p_nf = rng.integers(1, 7, size=(n_cases, 4))
    n_nf = rng.integers(1, 7, size=(n_cases, 4))
    p_vin = rng.uniform(0.0, 1.0, size=(n_cases, 4))
    n_vin = rng.uniform(0.0, 1.0, size=(n_cases, 4))

    cir_files: list[str] = []
    # 1) SKY130A: 5 corner files (each contains all 4 L_pairs x 4 Vdds x 12 neurons = 192 neurons!)
    ln_arr = b_sky["l_n_um"].astype(np.float64)
    lp_arr = b_sky["l_p_um"].astype(np.float64)
    l_pairs = [(0.20, 0.35), (0.28, 0.35), (0.40, 0.42), (0.60, 0.55), (0.60, 0.75)]
    vdds_sky = [1.00, 1.10, 1.20, 1.35]
    corners_sky = [("tt", 27.0, 1.0), ("ss", 125.0, 0.90), ("ff", -40.0, 1.10), ("fs", -40.0, 0.90), ("sf", 125.0, 0.90)]

    sky_groups = []
    for proc, temp_c, vmult in corners_sky:
        ctag = f"{proc}_{int(temp_c)}C"
        cir_name = f"batch_sky130_{ctag}.cir"
        out_name = f"batch_sky130_{ctag}.txt"
        insts: list[str] = []
        probes: list[str] = []
        entries = []
        uid = 0
        for vi, vdd_nom in enumerate(vdds_sky):
            vdd = round(vdd_nom * vmult, 4)
            vnode = f"vdd_{vi}"
            insts.append(f"V_{vnode} {vnode} 0 {vdd:.6f}")
            for ln_req, lp_req in l_pairs:
                idx_n = int(np.argmin(np.abs(ln_arr - ln_req)))
                idx_p = int(np.argmin(np.abs(lp_arr - lp_req)))
                ln_val, lp_val = float(ln_arr[idx_n]), float(lp_arr[idx_p])
                key = f"sky130_V{vdd_nom:.2f}_Ln{ln_val:.2f}_Lp{lp_val:.2f}"
                start_col = len(probes)
                for c in range(n_cases):
                    vo = f"vo_{uid}"
                    probes.append(f"v({vo})")
                    insts.append(f"Xbp_{uid} {vo} 0 {vnode} {vnode} sky130_fd_pr__pfet_01v8_lvt w=0.5000 l={lp_val:.4f} nf=1 ad=0.145 as=0.145 pd=1.58 ps=1.58")
                    insts.append(f"Xbn_{uid} {vo} {vnode} 0 0 sky130_fd_pr__nfet_01v8_lvt w=0.5000 l={ln_val:.4f} nf=1 ad=0.145 as=0.145 pd=1.58 ps=1.58")
                    for j in range(4):
                        vgp = (1.0 - p_vin[c, j]) * vdd
                        insts.append(f"Vgp_{uid}_{j} gp_{uid}_{j} 0 {vgp:.6f}")
                        insts.append(f"Xp_{uid}_{j} {vo} gp_{uid}_{j} {vnode} {vnode} sky130_fd_pr__pfet_01v8_lvt w={0.5*int(p_nf[c,j]):.4f} l={lp_val:.4f} nf={int(p_nf[c,j])} ad=0.145 as=0.145 pd=1.58 ps=1.58")
                        vgn = n_vin[c, j] * vdd
                        insts.append(f"Vgn_{uid}_{j} gn_{uid}_{j} 0 {vgn:.6f}")
                        insts.append(f"Xn_{uid}_{j} {vo} gn_{uid}_{j} 0 0 sky130_fd_pr__nfet_01v8_lvt w={0.5*int(n_nf[c,j]):.4f} l={ln_val:.4f} nf={int(n_nf[c,j])} ad=0.145 as=0.145 pd=1.58 ps=1.58")
                    uid += 1
                entries.append((key, idx_n, idx_p, vdd, start_col))
        cir = f"* SKY130 {ctag}\n.lib /foss/pdks/sky130A/libs.tech/ngspice/sky130.lib.spice {proc}\n.temp {temp_c}\n" + "\n".join(insts) + f"\n.control\nset filetype=ascii\nop\nwrdata {out_name} {' '.join(probes)}\nquit\n.endc\n.end\n"
        (WORK / cir_name).write_text(cir)
        cir_files.append(cir_name)
        sky_groups.append((ctag, out_name, entries))

    # 2) ASAP7: 3 corner files
    ls_arr = b_asap["l_n_um"].astype(np.float64)
    asap_groups = []
    for proc, temp_c, vmult in [("tt", 27.0, 1.0), ("ss", 125.0, 0.90), ("ff", -40.0, 1.10)]:
        ctag = f"{proc}_{int(temp_c)}C"
        cir_name = f"batch_asap7_{ctag}.cir"
        out_name = f"batch_asap7_{ctag}.txt"
        insts = []
        probes = []
        entries = []
        uid = 0
        for vi, vdd_nom in enumerate([0.50, 0.55, 0.60, 0.70]):
            vdd = round(vdd_nom * vmult, 4)
            vnode = f"vdd_{vi}"
            insts.append(f"V_{vnode} {vnode} 0 {vdd:.6f}")
            for l_req in [0.020, 0.024, 0.028]:
                idx = int(np.argmin(np.abs(ls_arr - l_req)))
                l_val = float(ls_arr[idx])
                l_nm = int(round(l_val * 1e3))
                key = f"asap7_V{vdd_nom:.2f}_L{l_nm}n"
                start_col = len(probes)
                for c in range(n_cases):
                    vo = f"vo_{uid}"
                    probes.append(f"v({vo})")
                    insts.append(f"Xbp_{uid} {vo} 0 {vnode} {vnode} pmos_rvt l={l_nm}n nfin=1")
                    insts.append(f"Xbn_{uid} {vo} {vnode} 0 0 nmos_rvt l={l_nm}n nfin=1")
                    for j in range(4):
                        vgp = (1.0 - p_vin[c, j]) * vdd
                        insts.append(f"Vgp_{uid}_{j} gp_{uid}_{j} 0 {vgp:.6f}")
                        insts.append(f"Xp_{uid}_{j} {vo} gp_{uid}_{j} {vnode} {vnode} pmos_rvt l={l_nm}n nfin={int(p_nf[c, j])}")
                        vgn = n_vin[c, j] * vdd
                        insts.append(f"Vgn_{uid}_{j} gn_{uid}_{j} 0 {vgn:.6f}")
                        insts.append(f"Xn_{uid}_{j} {vo} gn_{uid}_{j} 0 0 nmos_rvt l={l_nm}n nfin={int(n_nf[c, j])}")
                    uid += 1
                entries.append((key, idx, idx, vdd, start_col))
        cir = f"* ASAP7 {ctag}\n.lib /foss/pdks/asap7/libs.tech/ngspice/models/asap7.lib {proc}\n.temp {temp_c}\n" + "\n".join(insts) + f"\n.control\nset filetype=ascii\npre_osdi /foss/pdks/asap7/libs.tech/ngspice/osdi/bsimcmg.osdi\nop\nwrdata {out_name} {' '.join(probes)}\nquit\n.endc\n.end\n"
        (WORK / cir_name).write_text(cir)
        cir_files.append(cir_name)
        asap_groups.append((ctag, out_name, entries))

    print(f"Running {len(cir_files)} grouped ngspice DCOP jobs in parallel...", flush=True)
    run_batch_in_eda(cir_files, workers=8)
    print(f"All {len(cir_files)} grouped ngspice runs finished in {time.perf_counter()-t0:.1f}s!", flush=True)

    def analyze(b, groups, title):
        tags = [str(x) for x in b["tags"].tolist()]
        wu = float(b["w_unit_um"])
        vg_min, vg_max = float(b["vg_min"]), float(b["vg_max"])
        vd_min, vd_max = float(b["vd_min"]), float(b["vd_max"])
        res = {}
        for ctag, out_name, entries in groups:
            slot = tags.index(ctag)
            raw = np.loadtxt(WORK / out_name)
            for key, idx_n, idx_p, vdd, start_col in entries:
                tbl_n = b["id_n"][slot, idx_n].astype(np.float64)
                tbl_p = b["id_p"][slot, idx_p].astype(np.float64)
                v_spice = np.array([raw[2 * (start_col + c) + 1] for c in range(n_cases)], dtype=np.float64)
                v_lut = np.zeros(n_cases, dtype=np.float64)
                p_lut_uw = np.zeros(n_cases, dtype=np.float64)
                for c in range(n_cases):
                    lo, hi = 0.0, vdd
                    vgp_arr = np.concatenate(([vdd], p_vin[c] * vdd))
                    wp_arr = np.concatenate(([wu], p_nf[c] * wu))
                    vgn_arr = np.concatenate(([vdd], n_vin[c] * vdd))
                    wn_arr = np.concatenate(([wu], n_nf[c] * wu))
                    for _ in range(36):
                        mid = 0.5 * (lo + hi)
                        ip = np.sum(wp_arr * interp_lut_2d(tbl_p, vg_min, vg_max, vd_min, vd_max, vgp_arr, np.full_like(vgp_arr, vdd - mid)))
                        in_c = np.sum(wn_arr * interp_lut_2d(tbl_n, vg_min, vg_max, vd_min, vd_max, vgn_arr, np.full_like(vgn_arr, mid)))
                        if (-ip + in_c) < 0.0:
                            lo = mid
                        else:
                            hi = mid
                    v_lut[c] = 0.5 * (lo + hi)
                    ip_f = np.sum(wp_arr * interp_lut_2d(tbl_p, vg_min, vg_max, vd_min, vd_max, vgp_arr, np.full_like(vgp_arr, vdd - v_lut[c])))
                    p_lut_uw[c] = ip_f * vdd * 1e6
                err_mv = np.abs(v_lut - v_spice) * 1e3
                svd_n = check_svd_error(b, ctag, idx_n, vdd, False, rank=4)
                svd_p = check_svd_error(b, ctag, idx_p, vdd, True, rank=4)
                res.setdefault(key, {})[ctag] = {
                    "vdd": vdd,
                    "vout_rmse_mv": round(float(np.sqrt(np.mean(err_mv ** 2))), 3),
                    "vout_max_err_mv": round(float(np.max(err_mv)), 3),
                    "mean_neuron_p_uW": round(float(np.mean(p_lut_uw)), 2),
                    "svd4_n_max_pct": svd_n["svd4_max_err_pct"],
                    "svd4_p_max_pct": svd_p["svd4_max_err_pct"],
                }
        print(f"\n=== {title} ===")
        for key in sorted(res.keys()):
            d = res[key]
            t = d["tt_27C"]
            s = d["ss_125C"]
            worst_rmse = max(v["vout_rmse_mv"] for v in d.values())
            worst_max = max(v["vout_max_err_mv"] for v in d.values())
            worst_svd = max(max(v["svd4_n_max_pct"], v["svd4_p_max_pct"]) for v in d.values())
            print(
                f"  {key:30s} | TT rmse={t['vout_rmse_mv']:4.2f}mV P={t['mean_neuron_p_uW']:6.1f}uW | "
                f"SS125 rmse={s['vout_rmse_mv']:4.2f}mV | All-Corner worst_rmse={worst_rmse:4.2f}mV max={worst_max:4.2f}mV | svd4_max={worst_svd:.3f}%"
            )
        return res

    sky_res = analyze(b_sky, sky_groups, "SKY130A LVT BSIM-LUT v2 vs ngspice (5 Corners)")
    asap_res = analyze(b_asap, asap_groups, "ASAP7 RVT BSIM-LUT v2 vs ngspice (3 Corners)")
    out = WORK / "lut_lowvdd_verify_summary.json"
    out.write_text(json.dumps({"sky130": sky_res, "asap7": asap_res}, indent=2))
    print(f"\nSaved {out} ({time.perf_counter()-t0:.1f}s total)")


if __name__ == "__main__":
    main()
