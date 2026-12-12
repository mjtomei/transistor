#!/usr/bin/env python3
"""IC-Grade Final Sign-Off Monte Carlo + 45-Corner Deterministic Foundry PVT Audit!

Evaluates saved mask-level CMOS checkpoints (.npz, tiled OR Hybrid untiled) under:
  1. Large-N Monte Carlo Yield Audit:
       - N_full unseen random dies x ALL 10,000 official MNIST test images (default N=100 -> 1,000,000 solves/chip!)
       - Reports Mean, Median, Std, P05, P01, Worst-Die, Best-Die, Yield% (>=90/93/95/96%), E, P, D, Area!
  2. High-N Tail Histogram Check:
       - N_tail=500 fresh unseen dies x 1,000 test images for 3-sigma tail confidence!
  3. Deterministic 45-Corner Foundry Extreme-Corner Matrix:
       - 5 Process Corners: TT (0,0), FF (-3s,-3s), SS (+3s,+3s), FS/FNSP (-3s,+3s), SF/SNFP (+3s,-3s)
         (scaled using PDK global sigma_vth and sigma_beta)
       - 3 Temperatures: -20 C, +27 C, +100 C
       - 3 Supply Rails: 0.90, 1.00, 1.10 x Vdd_nom
       - Plus independent per-MOSFET Pelgrom local mismatch on every physical spatial transistor!
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from run_hybrid_compact import measure_layout_area_mm2
from run_sota_mnist import ARCH_ZOO
from sim.cuda_conv_sim import CudaConvNet, CudaConvRunner
from sim.ekv import K_B, Q_E, PVTSample, ProcessTech, get_pdk, sample_pvt
from tasks.mnist import load_mnist


def load_net_from_ckpt(ckpt_path: str) -> tuple[CudaConvNet, str, str, float]:
    ck = np.load(ckpt_path, allow_pickle=True)
    pdk_name = str(ck["pdk"])
    arch_name = str(ck["arch"])
    vdd_nom = float(ck["vdd_nom"])
    untiled = int(ck["untiled"]) if "untiled" in ck else 0
    inv_untiled = int(ck["inv_untiled"]) if "inv_untiled" in ck else 0
    tech = get_pdk(pdk_name, vdd_nom=vdd_nom)
    net = CudaConvNet.create(arch_name, (1, 28, 28), ARCH_ZOO[arch_name], rng=np.random.default_rng(0), tech=tech)
    if untiled:
        net = net.untile_conv_layers(untile_invs=bool(inv_untiled))
    net.active[:] = ck["active"]
    net.log_w[:] = ck["log_w"]
    net.log_l[:] = ck["log_l"]
    net.refresh_wire_parasitics()
    return net, pdk_name, arch_name, vdd_nom


def eval_single_corner(
    runner: CudaConvRunner,
    x_eval: np.ndarray,
    y_eval: np.ndarray,
    pvt_1: PVTSample,
    pvt_seed: int,
    logit_scale: float,
    chunk_size: int = 500,
) -> dict[str, float]:
    N = len(y_eval)
    acc_s = ce_s = e_s = p_s = d_s = c_s = 0.0
    for s0 in range(0, N, chunk_size):
        s1 = min(N, s0 + chunk_size)
        w = float(s1 - s0)
        o = runner.eval_batch(
            x_eval[s0:s1], y_eval[s0:s1], pvt_1,
            n_pert_pairs=0, es_sigma=0.0, es_seed=0,
            pvt_seed=pvt_seed, pvt_scale=1.0, use_wires=True, logit_scale=logit_scale,
        )
        acc_s += w * float(o["acc"][0])
        ce_s += w * float(o["ce"][0])
        e_s += w * float(o["energy_fJ"][0])
        p_s += w * float(o["power_uW"][0])
        d_s += w * float(o["delay_ns"][0])
        c_s += w * float(o["conv"][0])
    return {
        "acc": 100.0 * acc_s / N,
        "ce": ce_s / N,
        "energy_pJ": (e_s / N) / 1e3,
        "power_mW": (p_s / N) / 1e3,
        "delay_ns": d_s / N,
        "conv": 100.0 * c_s / N,
    }


def make_foundry_corner_pvt(
    tech: ProcessTech,
    vdd_nom: float,
    n_sigma: float,
    p_sigma: float,
    temp_c: float,
    vdd_mult: float,
) -> PVTSample:
    """Construct an exact deterministic foundry corner (TT/FF/SS/FS/SF at +/-3sigma, T, Vdd)."""
    # Standard foundry global 1-sigma matches sample_pvt: sigma_vth_g ~ 0.025*Vth0 (or 0.015V), sigma_beta_g ~ 0.04
    sv_n = 0.015 * (tech.vth_n0 / 0.45)
    sv_p = 0.015 * (tech.vth_p0 / 0.48)
    sb = 0.04
    tk = float(temp_c) + 273.15
    ut = K_B * tk / Q_E
    vdd = float(vdd_nom) * float(vdd_mult)
    # Slow = higher Vth (+sigma), lower beta (-sigma); Fast = lower Vth (-sigma), higher beta (+sigma)
    return PVTSample(
        temp_k=np.array([tk], dtype=np.float64),
        vdd=np.array([vdd], dtype=np.float64),
        ut=np.array([ut], dtype=np.float64),
        dvth_global_n=np.array([n_sigma * sv_n], dtype=np.float64),
        dvth_global_p=np.array([p_sigma * sv_p], dtype=np.float64),
        dbeta_global_n=np.array([-n_sigma * sb], dtype=np.float64),
        dbeta_global_p=np.array([-p_sigma * sb], dtype=np.float64),
        z_vth_local=np.zeros((1, 1), dtype=np.float64),
        z_beta_local=np.zeros((1, 1), dtype=np.float64),
        rho_wire=np.array([1.0 + 0.03 * (n_sigma + p_sigma) / 2.0], dtype=np.float64),
        cap_wire_mult=np.array([1.0 + 0.03 * (n_sigma + p_sigma) / 2.0], dtype=np.float64),
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpts", nargs="+", required=True, help="One or more .npz checkpoint paths")
    p.add_argument("--n-mc-full", type=int, default=100, help="Unseen random MC dies over ALL 10,000 test imgs")
    p.add_argument("--n-mc-tail", type=int, default=500, help="Unseen random MC dies over 1,000 test imgs")
    p.add_argument("--logit-scale", type=float, default=11.5)
    p.add_argument("--seed", type=int, default=20261206, help="Brand-new unseen sign-off seed")
    p.add_argument("--out-json", type=str, default="")
    args = p.parse_args()

    ds = load_mnist(img_size=28)
    all_reports = []

    for ckpt_path in args.ckpts:
        t0 = time.perf_counter()
        net, pdk_name, arch_name, vdd_nom = load_net_from_ckpt(ckpt_path)
        gate_mm2, lay_mm2 = measure_layout_area_mm2(net)
        tag = os.path.basename(ckpt_path).replace(".npz", "")
        print(
            f"\n================================================================================\n"
            f"  SIGN-OFF AUDIT: {tag} [{pdk_name.upper()} / {arch_name} @ Vdd={vdd_nom:.2f}V]\n"
            f"  physT={net.n_physical_mosfets:,} | gate={gate_mm2:.5f}mm2 | est_layout(6x)={lay_mm2:.5f}mm2\n"
            f"================================================================================",
            flush=True,
        )

        with CudaConvRunner(net) as runner:
            wire_mm = runner.total_wire_um / 1e3
            # 1. Full 10,000-img x N_mc_full Monte Carlo
            pvt_full = sample_pvt(np.random.default_rng(args.seed), n_corners=args.n_mc_full, n_devices=1, tech=net.tech)
            mc_accs, mc_ces, mc_es, mc_ps, mc_ds, mc_convs = [], [], [], [], [], []
            for k in range(args.n_mc_full):
                pvt_1 = PVTSample(
                    temp_k=pvt_full.temp_k[k : k + 1], vdd=pvt_full.vdd[k : k + 1], ut=pvt_full.ut[k : k + 1],
                    dvth_global_n=pvt_full.dvth_global_n[k : k + 1], dvth_global_p=pvt_full.dvth_global_p[k : k + 1],
                    dbeta_global_n=pvt_full.dbeta_global_n[k : k + 1], dbeta_global_p=pvt_full.dbeta_global_p[k : k + 1],
                    z_vth_local=pvt_full.z_vth_local[k : k + 1], z_beta_local=pvt_full.z_beta_local[k : k + 1],
                    rho_wire=pvt_full.rho_wire[k : k + 1], cap_wire_mult=pvt_full.cap_wire_mult[k : k + 1],
                )
                r = eval_single_corner(runner, ds.x_test, ds.y_test, pvt_1, pvt_seed=777000 + k * 9973 + args.seed, logit_scale=args.logit_scale)
                mc_accs.append(r["acc"]); mc_ces.append(r["ce"]); mc_es.append(r["energy_pJ"])
                mc_ps.append(r["power_mW"]); mc_ds.append(r["delay_ns"]); mc_convs.append(r["conv"])
            mc_accs_a = np.array(mc_accs)
            print(
                f"  [MC-{args.n_mc_full} x 10k Imgs] Mean={mc_accs_a.mean():.2f}% +/- {mc_accs_a.std():.2f}% | "
                f"Med={np.median(mc_accs_a):.2f}% | P05={np.percentile(mc_accs_a, 5):.2f}% | "
                f"P01={np.percentile(mc_accs_a, 1):.2f}% | Worst={mc_accs_a.min():.2f}% | Best={mc_accs_a.max():.2f}%\n"
                f"    Yield >=90%: {100*(mc_accs_a>=90).mean():.1f}% | >=93%: {100*(mc_accs_a>=93).mean():.1f}% | "
                f">=95%: {100*(mc_accs_a>=95).mean():.1f}% | >=96%: {100*(mc_accs_a>=96).mean():.1f}%\n"
                f"    E={np.mean(mc_es):.2f}pJ (P95={np.percentile(mc_es,95):.2f}pJ) | D={np.mean(mc_ds):.2f}ns (P95={np.percentile(mc_ds,95):.2f}ns) | Conv={np.mean(mc_convs):.2f}%",
                flush=True,
            )

            # 2. High-N Tail Check (N_mc_tail dies x 1,000 test imgs)
            tail_accs = []
            if args.n_mc_tail > 0:
                pvt_t = sample_pvt(np.random.default_rng(args.seed + 77), n_corners=args.n_mc_tail, n_devices=1, tech=net.tech)
                for k in range(args.n_mc_tail):
                    pvt_1 = PVTSample(
                        temp_k=pvt_t.temp_k[k : k + 1], vdd=pvt_t.vdd[k : k + 1], ut=pvt_t.ut[k : k + 1],
                        dvth_global_n=pvt_t.dvth_global_n[k : k + 1], dvth_global_p=pvt_t.dvth_global_p[k : k + 1],
                        dbeta_global_n=pvt_t.dbeta_global_n[k : k + 1], dbeta_global_p=pvt_t.dbeta_global_p[k : k + 1],
                        z_vth_local=pvt_t.z_vth_local[k : k + 1], z_beta_local=pvt_t.z_beta_local[k : k + 1],
                        rho_wire=pvt_t.rho_wire[k : k + 1], cap_wire_mult=pvt_t.cap_wire_mult[k : k + 1],
                    )
                    r = eval_single_corner(runner, ds.x_test[:1000], ds.y_test[:1000], pvt_1, pvt_seed=999000 + k * 7919 + args.seed, logit_scale=args.logit_scale)
                    tail_accs.append(r["acc"])
                ta = np.array(tail_accs)
                print(
                    f"  [MC-{args.n_mc_tail} Tail x 1k Imgs] Mean={ta.mean():.2f}% +/- {ta.std():.2f}% | "
                    f"P05={np.percentile(ta, 5):.2f}% | P01={np.percentile(ta, 1):.2f}% | Worst-of-{args.n_mc_tail}={ta.min():.2f}%",
                    flush=True,
                )

            # 3. Deterministic 45-Corner Foundry Matrix (TT/FF/SS/FS/SF at +/-3sigma x {-20,27,100C} x {0.9,1.0,1.1 Vdd})
            proc_corners = [
                ("TT", 0.0, 0.0),
                ("FF", -3.0, -3.0),
                ("SS", +3.0, +3.0),
                ("FS(FNSP)", -3.0, +3.0),
                ("SF(SNFP)", +3.0, -3.0),
            ]
            corner_res = []
            c_idx = 0
            for pname, ns, ps in proc_corners:
                for tc in (-20.0, 27.0, 100.0):
                    for vm in (0.90, 1.00, 1.10):
                        p1 = make_foundry_corner_pvt(net.tech, vdd_nom, ns, ps, tc, vm)
                        r = eval_single_corner(runner, ds.x_test[:2000], ds.y_test[:2000], p1, pvt_seed=333000 + c_idx * 1009, logit_scale=args.logit_scale)
                        corner_res.append({"corner": f"{pname}@{int(tc)}C@{vm:.2f}Vdd", **r})
                        c_idx += 1
            corner_res.sort(key=lambda z: z["acc"])
            worst3 = corner_res[:3]
            tt27 = [z for z in corner_res if z["corner"] == "TT@27C@1.00Vdd"][0]
            print(
                f"  [45 Foundry 3-Sigma Corners (2k imgs)] TT@27C={tt27['acc']:.2f}% | "
                f"Worst-3: " + ", ".join(f"{z['corner']}={z['acc']:.2f}%" for z in worst3) +
                f" | wall={time.perf_counter()-t0:.1f}s",
                flush=True,
            )

        all_reports.append({
            "tag": tag, "ckpt": ckpt_path, "pdk": pdk_name, "arch": arch_name, "vdd_nom": vdd_nom,
            "physT": net.n_physical_mosfets, "gate_mm2": gate_mm2, "layout_6x_mm2": lay_mm2, "wire_mm": wire_mm,
            "mc_full_n": args.n_mc_full,
            "mc_mean": float(mc_accs_a.mean()), "mc_std": float(mc_accs_a.std()),
            "mc_p05": float(np.percentile(mc_accs_a, 5)), "mc_p01": float(np.percentile(mc_accs_a, 1)),
            "mc_worst": float(mc_accs_a.min()), "mc_best": float(mc_accs_a.max()),
            "mc_energy_pJ": float(np.mean(mc_es)), "mc_delay_ns": float(np.mean(mc_ds)),
            "mc_conv": float(np.mean(mc_convs)),
            "yield_95": float(100 * (mc_accs_a >= 95).mean()),
            "yield_96": float(100 * (mc_accs_a >= 96).mean()),
            "foundry_tt27": tt27["acc"],
            "foundry_worst3": worst3,
        })

    if args.out_json:
        os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
        with open(args.out_json, "w") as f:
            json.dump(all_reports, f, indent=2)
        print(f"\n[SAVED SIGN-OFF REPORT] {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
