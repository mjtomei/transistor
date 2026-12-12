#!/usr/bin/env python3
"""Quick 15s re-check: (1) ptm65_sf_125C_90v with unclipped 250ns slot; (2) ASAP7 FF/TT/SS with r_stub & C_dd check!"""
from __future__ import annotations
import subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

sys.path.insert(0, "/home/matt/transistor")
from spice_verify.verify_exact_winning_inv_spice import lut_ids, exact_per_pixel_inv_cap, dev_line
from spice_verify.verify_delay_all13_corners import ng_lib_header
from sim.cuda_conv_sim import CudaConvNet
from sim.ekv import get_pdk
from run_sota_mnist import ARCH_ZOO
import sim.cuda_conv_sim as ccs

WDIR = Path("/home/matt/transistor/spice_verify/inv_corners_work")
LN20 = float(np.log(20.0))


def run_ng_unclipped(args):
    tag, pdk, proc, temp_c, vdd, li, s, nf_p, lu_p, nf_n, lu_n, wu, v_in0, v_in1, c_ext, rw, t_slot = args
    t_dt = t_slot / 1200.0
    lib, osdi = ng_lib_header(pdk, proc)
    t0 = max(1e-9, 0.02 * t_slot)
    cir = f"""* Unclipped corner INV {tag} {proc}_{int(temp_c)}C L{li} s{s}
{lib}
.temp {temp_c:.1f}
Vvdd vdd 0 {vdd:.6f}
Vin vx 0 PWL(0 {v_in0:.6f} {t0:.4e} {v_in0:.6f} {t0+0.05e-9:.4e} {v_in1:.6f})
{dev_line(pdk, 'ip', 'vxi', 'vx', 'vdd', 'vdd', True, nf_p, wu, lu_p)}
{dev_line(pdk, 'in', 'vxi', 'vx', '0', '0', False, nf_n, wu, lu_n)}
Rw vxi vxo {max(1e-3, rw):.6f}
Cl vxo 0 {max(1e-18, c_ext):.6e}
.control
set filetype=ascii
{osdi}
tran {t_dt:.4e} {t0 + t_slot:.4e}
wrdata u_{tag}_{proc}_{int(temp_c)}_L{li}_s{s}.txt v(vxo)
quit
.endc
.end
"""
    cfn = f"tb_u_{tag}_{proc}_{int(temp_c)}_L{li}_s{s}.cir"
    (WDIR / cfn).write_text(cir)
    r = subprocess.run(
        ["docker", "run", "--rm", "--user", "1000:1000", "-v", "/home/matt/transistor:/work",
         "-w", "/work/spice_verify/inv_corners_work", "hpretl/iic-osic-tools:latest", "--skip", "bash", "-lc", f"ngspice -b {cfn}"],
        capture_output=True, text=True, timeout=120,
    )
    assert r.returncode == 0, r.stderr[-300:]
    arr = np.loadtxt(WDIR / f"u_{tag}_{proc}_{int(temp_c)}_L{li}_s{s}.txt")
    t, v = arr[:, 0], arr[:, 1]
    m = t >= t0; ts, vs = t[m] - t0, v[m]
    v0, vf = float(vs[0]), float(vs[-1]); dv = abs(vf - v0)
    if dv < 0.02 * vdd: return 0.0
    ab = np.where(np.abs(vs - vf) > 0.05 * dv)[0]
    return 0.0 if len(ab) == 0 else float(ts[min(int(ab[-1]) + 1, len(ts) - 1)] * 1e9)


def main() -> None:
    acts = np.load("/home/matt/transistor/spice_verify/lenet5_d2d_acts.npz")
    x11 = acts["x11"].astype(np.float64)
    # 1. Re-run ptm65_sf_125C_90v with 300ns slot (unclipped!)
    tag, pdk, vdd_nom = "ptm65_ew04", "ptm65", 1.15
    tech = get_pdk(pdk, vdd_nom=vdd_nom)
    ck = np.load("/home/matt/transistor/results/runpod_wave17/w17_ptm65_s1_ew04_dw04.npz")
    b = np.load("/home/matt/transistor/sim/bsim_luts/bsim_lut_v2_bank_ptm65.npz", allow_pickle=True)
    tags_b = [str(x) for x in b["tags"].tolist()]
    ln_g = b["l_n_um"].astype(np.float64); lp_g = b["l_p_um"].astype(np.float64)
    cdd_n = b["c_dd_n_f_per_um"].astype(np.float64); cdd_p = b["c_dd_p_f_per_um"].astype(np.float64)
    cgg_p = b["c_gg_p_f_per_um"].astype(np.float64); wu = float(b["w_unit_um"])
    vg_min, vg_max, vd_min, vd_max = float(b["vg_min"]), float(b["vg_max"]), float(b["vd_min"]), float(b["vd_max"])
    ccs._lut_bank_meta = {"l_n_um": ln_g, "l_p_um": lp_g, "c_gg_n": b["c_gg_n_f_per_um"].astype(np.float64), "c_gg_p": cgg_p, "w_unit_um": wu, "snap_l": True}
    net = CudaConvNet.create(tag, (1, 28, 28), ARCH_ZOO["lenet16_64"], np.random.default_rng(1), tech=tech)
    net.active[:] = ck["active"]; net.log_w[:] = ck["log_w"]; net.log_l[:] = ck["log_l"]
    net.refresh_wire_parasitics()
    w_all = np.exp(net.log_w.astype(np.float64)); l_all = np.exp(net.log_l.astype(np.float64))
    x_layers = [x11] + [acts[f"{tag}_L{l}"].astype(np.float64) for l in range(1, 5)]

    proc, tc, vm = "sf", 125.0, 0.90
    vdd = vdd_nom * vm
    slot = tags_b.index("sf_125C")
    id_n = b["id_n"][slot].astype(np.float64); id_p = b["id_p"][slot].astype(np.float64)
    rw_mult = max(0.01, 1.0 + tech.alpha_metal_temp * ((tc + 273.15) - 300.15))
    tot_sp, tot_s5 = 0.0, 0.0
    for li, d in enumerate(net.descs):
        xin = x_layers[li][:5]; n_in = xin.shape[1]; hw_in = d.h_in * d.w_in
        c_idx = np.arange(n_in) // hw_in
        inv_p = d.inv_param_off + 2 * (c_idx if d.inv_per_channel else np.arange(n_in))
        inv_n = inv_p + 1
        nfp = np.maximum(1, np.round(w_all[inv_p]/wu)).astype(int); nfn = np.maximum(1, np.round(w_all[inv_n]/wu)).astype(int)
        wp = nfp*wu; wn = nfn*wu
        lpi = np.argmin(np.abs(l_all[inv_p][:,None]-lp_g[None,:]), axis=1); lni = np.argmin(np.abs(l_all[inv_n][:,None]-ln_g[None,:]), axis=1)
        c_px = exact_per_pixel_inv_cap(net, li, wu, lp_g, cgg_p)
        c_ext = c_px + tech.c_wire_f_per_um * d.inv_wire_um
        c_tot = cdd_p[lpi]*wp + cdd_n[lni]*wn + c_ext
        rw = tech.r_wire_ohm_per_um * rw_mult * d.inv_wire_um
        used = c_px > 0.0
        vxb = np.zeros((5, n_in)); gout = np.zeros((5, n_in))
        for s in range(5):
            vg = xin[s]*vdd; lo, hi = np.zeros(n_in), np.full(n_in, vdd)
            for _ in range(22):
                mid = 0.5*(lo+hi)
                F = lut_ids(id_p, lpi, vdd-vg, vdd-mid, vg_min, vg_max, vd_min, vd_max, wp, True) + lut_ids(id_n, lni, vg, mid, vg_min, vg_max, vd_min, vd_max, wn, False)
                lo = np.where(F<0, mid, lo); hi = np.where(F>=0, mid, hi)
            vo = 0.5*(lo+hi); vxb[s] = vo
            vp, vm2 = np.minimum(vdd, vo+1e-3), np.maximum(0.0, vo-1e-3)
            Fp = lut_ids(id_p, lpi, vdd-vg, vdd-vp, vg_min, vg_max, vd_min, vd_max, wp, True) + lut_ids(id_n, lni, vg, vp, vg_min, vg_max, vd_min, vd_max, wn, False)
            Fm = lut_ids(id_p, lpi, vdd-vg, vdd-vm2, vg_min, vg_max, vd_min, vd_max, wp, True) + lut_ids(id_n, lni, vg, vm2, vg_min, vg_max, vd_min, vd_max, wn, False)
            gout[s] = np.maximum((Fp-Fm)/np.maximum(vp-vm2, 1e-6), 1e-12)
        moving = (np.abs(np.diff(vxb, axis=0)) > 0.02*vdd) & (np.abs(np.diff(xin, axis=0)) > 0.01) & used[None,:]
        jobs, s5_l = [], []
        for s in range(1, 5):
            mv = np.where(moving[s-1])[0]
            v0 = vxb[s-1, mv]; vo = vxb[s, mv]; vg = xin[s, mv]*vdd; du0 = v0 - vo
            sum_h = 1.0 / gout[s, mv]
            for ex, wt in [(1.0,1.0),(0.4728708,4.0),(0.2236068,2.0),(0.1057371,4.0)]:
                uq = du0*ex; vq = vo+uq
                Fq = np.abs(lut_ids(id_p, lpi[mv], vdd-vg, vdd-vq, vg_min, vg_max, vd_min, vd_max, wp[mv], True) + lut_ids(id_n, lni[mv], vg, vq, vg_min, vg_max, vd_min, vd_max, wn[mv], False))
                sum_h += wt * np.abs(uq) / np.maximum(Fq, 1e-15)
            tau_s5 = ((LN20/12.0)*sum_h + LN20*rw) * c_tot[mv] * 1e9
            kb = int(np.argmax(tau_s5)); ii = int(mv[kb])
            s5_l.append(float(tau_s5[kb]))
            jobs.append((tag, pdk, proc, tc, vdd, li, s, int(nfp[ii]), float(lp_g[lpi[ii]]), int(nfn[ii]), float(ln_g[lni[ii]]), wu,
                         float(xin[s-1, ii]*vdd), float(xin[s, ii]*vdd), float(c_ext[ii]), float(rw), 350e-9))
        with ThreadPoolExecutor(max_workers=4) as ex:
            sp_l = list(ex.map(run_ng_unclipped, jobs))
        print(f"  ptm65_sf_125C L{li}: SPICE={np.mean(sp_l):6.2f}ns | SIM={np.mean(s5_l):6.2f}ns ({(np.mean(s5_l)/np.mean(sp_l)-1)*100:+.1f}%)", flush=True)
        tot_sp += float(np.mean(sp_l)); tot_s5 += float(np.mean(s5_l))
    print(f"--> UNCLIPPED ptm65_sf_125C_90v: real ngspice={tot_sp:.2f}ns | SIM={tot_s5:.2f}ns | err={(tot_s5/tot_sp-1)*100:+.2f}%", flush=True)

    # 2. Check ASAP7 per-layer on ff_-40C_110v to see why -12.84% (which layer?)
    b2 = np.load("/home/matt/transistor/sim/bsim_luts/bsim_lut_v2_bank_asap7_rvt.npz", allow_pickle=True)
    # Quick inspect c_dd on ASAP7 at FF -40C 1.1V vs TT 27C 1.0V!
    cir_c = """* ASAP7 C_dd at FF -40C vs TT 27C
.lib /foss/pdks/asap7/libs.tech/ngspice/models/asap7.lib ff
.temp -40
Vs vs 0 0
Vd vd 0 0.385 ac 1
Vg vg 0 0.385 ac 0
Xm1 vd vg vs vs nmos_rvt l=20n nfin=10
.control
set filetype=ascii
pre_osdi /foss/pdks/asap7/libs.tech/ngspice/osdi/bsimcmg.osdi
ac lin 1 1e8 1e8
let cdd = -imag(i(vd)) / (2*pi*1e8)
wrdata asap7_ff_cdd.txt cdd
quit
.endc
.end
"""
    (WDIR / "tb_asap7_ff_cdd.cir").write_text(cir_c)
    subprocess.run(["docker", "run", "--rm", "--user", "1000:1000", "-v", "/home/matt/transistor:/work",
                    "-w", "/work/spice_verify/inv_corners_work", "hpretl/iic-osic-tools:latest", "--skip", "bash", "-lc", "ngspice -b tb_asap7_ff_cdd.cir"],
                   check=True, capture_output=True)
    c_ff = float(np.loadtxt(WDIR / "asap7_ff_cdd.txt")[1]) / (10 * 0.072) * 1e15
    c_tt = float(b2["c_dd_n_f_per_um"][0]) * 1e15
    print(f"ASAP7 L=20n C_dd_n: TT@27C={c_tt:.3f} fF/um | FF@-40C={c_ff:.3f} fF/um (ratio={c_ff/c_tt:.2f}x)", flush=True)


if __name__ == "__main__":
    main()
