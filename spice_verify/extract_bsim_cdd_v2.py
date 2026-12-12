#!/usr/bin/env python3
"""Extract exact per-L BSIM drain capacitance C_dd(L) and gate capacitance C_gg(L) (F/um)
directly from ngspice AC analysis across all discrete L slices of all 3 v2 BSIM LUT banks,
and embed c_dd_n, c_dd_p, c_gg_n, c_gg_p directly into bsim_lut_v2_bank_*.npz!
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
import numpy as np

WDIR = Path("/home/matt/transistor/spice_verify/cdd_extract_work")
WDIR.mkdir(parents=True, exist_ok=True)
(WDIR / ".spiceinit").write_text(Path("/home/matt/transistor/spice_verify/lut_work_v2/.spiceinit").read_text())

BANKS = [
    ("asap7", 0.70, "/home/matt/transistor/sim/bsim_luts/bsim_lut_v2_bank_asap7_rvt.npz"),
    ("ptm65", 1.15, "/home/matt/transistor/sim/bsim_luts/bsim_lut_v2_bank_ptm65.npz"),
    ("sky130", 1.80, "/home/matt/transistor/sim/bsim_luts/bsim_lut_v2_bank_sky130_lvt.npz"),
]


def dev_line(pdk: str, name: str, is_p: bool, wu: float, l_um: float) -> str:
    if pdk == "asap7":
        mod = "pmos_rvt" if is_p else "nmos_rvt"
        return f"X{name} vd vg vs vs {mod} l={int(round(l_um * 1e3))}n nfin=10"
    elif pdk == "ptm65":
        mod = "pmos" if is_p else "nmos"
        # Include standard 65nm S/D diffusion area/perimeter per unit finger (0.20 um diffusion length)
        ad = 0.20 * wu
        pd = 2.0 * wu + 0.40
        return f"M{name} vd vg vs vs {mod} w={wu:.4f}u l={l_um:.4f}u ad={ad:.4f}p as={ad:.4f}p pd={pd:.4f}u ps={pd:.4f}u m=10"
    else:
        mod = "sky130_fd_pr__pfet_01v8_lvt" if is_p else "sky130_fd_pr__nfet_01v8_lvt"
        # SkyWater subckt expects TOTAL ad/as/pd/ps across all nf fingers (or nf=1 per unit finger)
        w_tot = 10.0 * wu
        ad = 0.29 * w_tot
        pd = 2.0 * w_tot + 0.58 * 10.0
        return f"X{name} vd vg vs vs {mod} w={w_tot:.4f} l={l_um:.4f} nf=10 ad={ad:.4f} as={ad:.4f} pd={pd:.4f} ps={pd:.4f}"


def main() -> None:
    f_ac = 1.0e8  # 100 MHz small-signal AC extraction
    omega = 2.0 * np.pi * f_ac
    cirs = []
    meta_jobs = []

    for pdk, vdd, bank_path in BANKS:
        d = dict(np.load(bank_path, allow_pickle=True))
        wu = float(d["w_unit_um"])
        ln_g = d["l_n_um"].astype(np.float64)
        lp_g = d["l_p_um"].astype(np.float64)

        if pdk == "asap7":
            lib = ".lib /foss/pdks/asap7/libs.tech/ngspice/models/asap7.lib tt"
            osdi = "pre_osdi /foss/pdks/asap7/libs.tech/ngspice/osdi/bsimcmg.osdi"
        elif pdk == "ptm65":
            lib = ".include ../lut_work_v2/ptm65_tt.pm"
            osdi = ""
        else:
            lib = ".lib /foss/pdks/sky130A/libs.tech/ngspice/sky130.lib.spice tt"
            osdi = ""

        for is_p, label, lg in [(False, "n", ln_g), (True, "p", lp_g)]:
            vs_dc = vdd if is_p else 0.0
            vd_dc = 0.5 * vdd
            vg_pts = [(vdd if is_p else 0.0, 0.50), (0.5 * vdd, 0.25), (0.0 if is_p else vdd, 0.25)]
            for il, l_um in enumerate(lg):
                for iv, (vg_dc, wt) in enumerate(vg_pts):
                    tag = f"{pdk}_{label}_{il}_{iv}"
                    cir_fn = f"tb_{tag}.cir"
                    cir = f"""* C_dd and C_gg AC extraction {tag}
{lib}
.temp 27
Vs vs 0 {vs_dc:.6f}
Vd vd 0 {vd_dc:.6f} ac 1
Vg vg 0 {vg_dc:.6f} ac 0
{dev_line(pdk, 'm1', is_p, wu, float(l_um))}
.control
set filetype=ascii
{osdi}
ac lin 1 {f_ac:.6e} {f_ac:.6e}
let cdd = -imag(i(vd)) / ({omega:.12e})
wrdata cdd_{tag}.txt cdd
alter @vd[ac] = 0
alter @vg[ac] = 1
ac lin 1 {f_ac:.6e} {f_ac:.6e}
let cgg = -imag(i(vg)) / ({omega:.12e})
wrdata cgg_{tag}.txt cgg
quit
.endc
.end
"""
                    (WDIR / cir_fn).write_text(cir)
                    cirs.append(cir_fn)
                    meta_jobs.append((pdk, label, il, wt, tag))

    (WDIR / "cir_list.txt").write_text("\n".join(cirs) + "\n")
    print(f"Running {len(cirs)} ngspice AC extractions in parallel inside 1 Docker container...", flush=True)
    r = subprocess.run(
        [
            "docker", "run", "--rm", "--user", "1000:1000",
            "-v", "/home/matt/transistor:/work", "-w", "/work/spice_verify/cdd_extract_work",
            "hpretl/iic-osic-tools:latest", "--skip", "bash", "-lc",
            "cat cir_list.txt | xargs -P 12 -I{} ngspice -b {} >/dev/null 2>&1",
        ],
        capture_output=True, text=True, timeout=180,
    )
    assert r.returncode == 0, f"Batch AC failed: {r.stderr[-400:]}"

    out = {}
    for pdk, vdd, bank_path in BANKS:
        d = dict(np.load(bank_path, allow_pickle=True))
        wu = float(d["w_unit_um"])
        w_tot_um = 10.0 * wu
        out[pdk] = {}
        for label, key_l in [("n", "l_n_um"), ("p", "l_p_um")]:
            lg = d[key_l].astype(np.float64)
            cdd_arr = np.zeros(len(lg), dtype=np.float64)
            cgg_arr = np.zeros(len(lg), dtype=np.float64)
            for jpdk, jlab, il, wt, tag in meta_jobs:
                if jpdk == pdk and jlab == label:
                    cdd_val = abs(float(np.loadtxt(WDIR / f"cdd_{tag}.txt")[1])) / w_tot_um
                    cgg_val = abs(float(np.loadtxt(WDIR / f"cgg_{tag}.txt")[1])) / w_tot_um
                    cdd_arr[il] += wt * cdd_val
                    cgg_arr[il] += wt * cgg_val
            d[f"c_dd_{label}_f_per_um"] = cdd_arr.astype(np.float32)
            d[f"c_gg_{label}_f_per_um"] = cgg_arr.astype(np.float32)
            out[pdk][label] = {
                "l_um": lg.tolist(),
                "c_dd_fF_per_um": (cdd_arr * 1e15).tolist(),
                "c_gg_fF_per_um": (cgg_arr * 1e15).tolist(),
            }
            print(f"  [{pdk.upper()} {label.upper()}MOS] C_dd(fF/um): {np.round(cdd_arr*1e15, 3).tolist()} | C_gg(fF/um): {np.round(cgg_arr*1e15, 3).tolist()}", flush=True)
        np.savez(bank_path, **d)
        print(f"  [UPDATED BANK] {bank_path}", flush=True)

    json.dump(out, open(WDIR / "bsim_cdd_cgg_summary.json", "w"), indent=2)


if __name__ == "__main__":
    main()
