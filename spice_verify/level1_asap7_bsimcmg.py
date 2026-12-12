#!/usr/bin/env python3
"""Level 1 ASAP7 7nm BSIM-CMG vs EKV Device & 2T-Inverter Calibration."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
import numpy as np

from sim.ekv import get_pdk, ekv_currents_and_derivs

OUT_DIR = Path("/home/matt/transistor/spice_verify")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def run_in_eda(cmd: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [
            "docker", "run", "--rm", "--user", "1000:1000",
            "-v", "/home/matt/transistor:/work",
            "-w", "/work/spice_verify",
            "hpretl/iic-osic-tools:latest", "--skip", "bash", "-lc", cmd,
        ],
        capture_output=True, text=True, timeout=180,
    )


def main() -> None:
    cir = """* Level 1 ASAP7 7nm BSIM-CMG Calibration (RVT, LVT, SLVT)
.lib /foss/pdks/asap7/libs.tech/ngspice/models/asap7.lib tt
.temp 27

Vdd vdd 0 0.7
Vg vg 0 0.0

* 1-fin L=20n NMOS & PMOS for RVT, LVT, SLVT
Vd_nr dn_r 0 0.7
Xnr dn_r vg 0 0 nmos_rvt l=20n nfin=1
Vd_nl dn_l 0 0.7
Xnl dn_l vg 0 0 nmos_lvt l=20n nfin=1
Vd_ns dn_s 0 0.7
Xns dn_s vg 0 0 nmos_slvt l=20n nfin=1

Vd_pr dp_r 0 0.0
Xpr dp_r vg vdd vdd pmos_rvt l=20n nfin=1
Vd_pl dp_l 0 0.0
Xpl dp_l vg vdd vdd pmos_lvt l=20n nfin=1
Vd_ps dp_s 0 0.0
Xps dp_s vg vdd vdd pmos_slvt l=20n nfin=1

* 2T Inverters (1-fin N, 1-fin P, L=20n)
Vdd_ir vdd_ir 0 0.7
Xirp vor vg vdd_ir vdd_ir pmos_rvt l=20n nfin=1
Xirn vor vg 0 0 nmos_rvt l=20n nfin=1

Vdd_il vdd_il 0 0.7
Xilp vol vg vdd_il vdd_il pmos_lvt l=20n nfin=1
Xiln vol vg 0 0 nmos_lvt l=20n nfin=1

Vdd_is vdd_is 0 0.7
Xisp vos vg vdd_is vdd_is pmos_slvt l=20n nfin=1
Xisn vos vg 0 0 nmos_slvt l=20n nfin=1

.control
set filetype=ascii
pre_osdi /foss/pdks/asap7/libs.tech/ngspice/osdi/bsimcmg.osdi
dc Vg 0 0.7 0.01
wrdata asap7_nmos.txt i(Vd_nr) i(Vd_nl) i(Vd_ns)
wrdata asap7_pmos.txt i(Vd_pr) i(Vd_pl) i(Vd_ps)
wrdata asap7_inv.txt v(vor) i(Vdd_ir) v(vol) i(Vdd_il) v(vos) i(Vdd_is)
quit
.endc
.end
"""
    (OUT_DIR / "level1_asap7.cir").write_text(cir)
    r = run_in_eda("ngspice -b level1_asap7.cir")
    if r.returncode != 0:
        print("STDOUT:", r.stdout[-1000:])
        print("STDERR:", r.stderr[-1000:])
        raise SystemExit(1)

    dn = np.loadtxt(OUT_DIR / "asap7_nmos.txt")
    dp = np.loadtxt(OUT_DIR / "asap7_pmos.txt")
    di = np.loadtxt(OUT_DIR / "asap7_inv.txt")
    vg = dn[:, 0]

    # In ASAP7 BSIM-CMG, 1 fin has effective width W_eff = 2*Hfin + Tfin = 2*32nm + 6.5nm = 70.5nm, L_eff = 20nm -> W/L = 3.525
    # In our EKV asap7 preset, W_min = 27nm (fin pitch), L_min = 7nm -> W/L = 3.857 (almost identical W/L per minimum fin!)
    tech = get_pdk("asap7", vdd_nom=0.7)
    ut = 0.025852
    w_ekv, l_ekv = tech.w_min, tech.l_min  # 0.027um, 0.007um -> W/L = 3.857

    isp_n = tech.kp_n * (w_ekv / l_ekv) * 2.0 * tech.n_slope_n * ut * ut
    isp_p = tech.kp_p * (w_ekv / l_ekv) * 2.0 * tech.n_slope_p * ut * ut

    eff_n = {"is_pmos": np.array([False]), "vth": np.array([tech.vth_n0]), "n_slope": np.array([tech.n_slope_n]),
             "i_spec": np.array([isp_n]), "lam": np.array([tech.lambda_n0]), "ut": np.array([ut]), "vdd": np.array([0.7])}
    eff_p = {"is_pmos": np.array([True]), "vth": np.array([tech.vth_p0]), "n_slope": np.array([tech.n_slope_p]),
             "i_spec": np.array([isp_p]), "lam": np.array([tech.lambda_p0]), "ut": np.array([ut]), "vdd": np.array([0.7])}

    id_n_ekv = np.array([abs(float(ekv_currents_and_derivs(np.array([v]), np.array([0.7]), np.array([0.0]), eff_n)[0][0])) for v in vg])
    id_p_ekv = np.array([abs(float(ekv_currents_and_derivs(np.array([v]), np.array([0.0]), np.array([0.7]), eff_p)[0][0])) for v in vg])

    # Solve EKV 2T inverter (1 fin N, 1 fin P)
    vo_ekv, idd_ekv = [], []
    for v in vg:
        lo, hi = 0.0, 0.7
        for _ in range(34):
            m = 0.5 * (lo + hi)
            ip = float(ekv_currents_and_derivs(np.array([v]), np.array([m]), np.array([0.7]), eff_p)[0][0])
            in_ = float(ekv_currents_and_derivs(np.array([v]), np.array([m]), np.array([0.0]), eff_n)[0][0])
            if ip + in_ < 0.0:
                lo = m
            else:
                hi = m
        vm = 0.5 * (lo + hi)
        ip = float(ekv_currents_and_derivs(np.array([v]), np.array([vm]), np.array([0.7]), eff_p)[0][0])
        vo_ekv.append(vm); idd_ekv.append(abs(ip))
    vo_ekv = np.array(vo_ekv); idd_ekv = np.array(idd_ekv)

    idx35 = int(np.argmin(np.abs(vg - 0.35)))
    idx70 = int(np.argmin(np.abs(vg - 0.70)))
    idx00 = int(np.argmin(np.abs(vg - 0.00)))

    print(f"=== LEVEL 1: ASAP7 7nm BSIM-CMG (1-fin, L=20nm) vs EKV (W={w_ekv*1e3:.0f}nm, L={l_ekv*1e3:.0f}nm, W/L={w_ekv/l_ekv:.2f}) ===")
    print(f"  EKV  : NMOS Id(0.35V)={id_n_ekv[idx35]*1e6:6.2f}uA Id(0.70V)={id_n_ekv[idx70]*1e6:6.2f}uA | PMOS Id(0.35V)={id_p_ekv[idx35]*1e6:6.2f}uA Id(0V)={id_p_ekv[idx00]*1e6:6.2f}uA")
    summary = {"ekv": {
        "nmos_035_uA": float(id_n_ekv[idx35]*1e6), "nmos_070_uA": float(id_n_ekv[idx70]*1e6),
        "pmos_035_uA": float(id_p_ekv[idx35]*1e6), "pmos_000_uA": float(id_p_ekv[idx00]*1e6),
        "inv_vm_V": float(vg[int(np.argmin(np.abs(vo_ekv - vg)))]),
        "inv_peak_idd_uA": float(np.max(idd_ekv)*1e6),
    }}
    for k, name in enumerate(["RVT", "LVT", "SLVT"]):
        in_sp = np.abs(dn[:, 2 * k + 1])
        ip_sp = np.abs(dp[:, 2 * k + 1])
        vo_sp = di[:, 4 * k + 1]
        idd_sp = np.abs(di[:, 4 * k + 3])
        vm_sp = float(vg[int(np.argmin(np.abs(vo_sp - vg)))])
        pk_sp = float(np.max(idd_sp) * 1e6)
        vtc_rmse = 1e3 * float(np.sqrt(np.mean((vo_sp - vo_ekv) ** 2)))
        print(
            f"  {name:4s} : NMOS Id(0.35V)={in_sp[idx35]*1e6:6.2f}uA Id(0.70V)={in_sp[idx70]*1e6:6.2f}uA | "
            f"PMOS Id(0.35V)={ip_sp[idx35]*1e6:6.2f}uA Id(0V)={ip_sp[idx00]*1e6:6.2f}uA | "
            f"Inv Vm={vm_sp:.3f}V (EKV {summary['ekv']['inv_vm_V']:.3f}V) PeakIdd={pk_sp:5.2f}uA (EKV {summary['ekv']['inv_peak_idd_uA']:5.2f}uA) VTC_RMSE={vtc_rmse:4.1f}mV"
        )
        summary[name] = {
            "nmos_035_uA": float(in_sp[idx35]*1e6), "nmos_070_uA": float(in_sp[idx70]*1e6),
            "pmos_035_uA": float(ip_sp[idx35]*1e6), "pmos_000_uA": float(ip_sp[idx00]*1e6),
            "inv_vm_V": vm_sp, "inv_peak_idd_uA": pk_sp, "vtc_rmse_mV": vtc_rmse,
        }
    (OUT_DIR / "level1_asap7_summary.json").write_text(json.dumps(summary, indent=2))
    print("[SAVED] spice_verify/level1_asap7_summary.json")


if __name__ == "__main__":
    main()
