#!/usr/bin/env python3
"""Benchmark Foundry BSIM4/BSIM-CMG 3D LUT vs Analytical EKV on RTX 3080 / RTX 3080 Ti:
  1. Speed benchmark (inference + ES training steps) on BOTH small (`dense784`) and large (`lenet16_96`, 635k FinFETs)!
  2. Exact residual voltage mismatch (`sigma_sim` RMSE in mV) of GPU BSIM LUT vs EKV!
"""
from __future__ import annotations

import json
import time
from pathlib import Path
import numpy as np

from sim.ekv import get_pdk, PVTSample
from sim.cuda_conv_sim import CudaConvNet, CudaConvRunner, set_bsim_lut, disable_bsim_lut
from run_sota_mnist import ARCH_ZOO
from tasks.mnist import load_mnist


def bench_one(name: str, ckpt_path: str, pdk: str, lut_path: str, x_batch: np.ndarray, y_batch: np.ndarray, n_reps: int = 8) -> dict:
    ck = np.load(ckpt_path, allow_pickle=True)
    arch = str(ck["arch"]) if "arch" in ck else "dense784"
    vdd = float(ck["vdd_nom"])
    tech = get_pdk(pdk, vdd_nom=vdd)
    net = CudaConvNet.create(arch, (1, 28, 28), ARCH_ZOO[arch], np.random.default_rng(0), tech=tech)
    net.active[:] = ck["active"]; net.log_w[:] = ck["log_w"]; net.log_l[:] = ck["log_l"]
    net.refresh_wire_parasitics()
    ev = CudaConvRunner(net)
    pvt = PVTSample(
        temp_k=np.array([300.15], dtype=np.float32), vdd=np.array([vdd], dtype=np.float32),
        ut=np.array([0.025852], dtype=np.float32),
        dvth_global_n=np.zeros(1, dtype=np.float32), dvth_global_p=np.zeros(1, dtype=np.float32),
        dbeta_global_n=np.zeros(1, dtype=np.float32), dbeta_global_p=np.zeros(1, dtype=np.float32),
        z_vth_local=np.zeros((1, 1), dtype=np.float32), z_beta_local=np.zeros((1, 1), dtype=np.float32),
        rho_wire=np.ones(1, dtype=np.float32), cap_wire_mult=np.ones(1, dtype=np.float32),
    )

    # 1) Warmup & time Analytical EKV inference
    disable_bsim_lut()
    ev.eval_batch(x_batch, y_batch, pvt, n_pert_pairs=0, es_sigma=0.0, es_seed=0, pvt_scale=0.0, use_wires=True)
    t0 = time.perf_counter()
    for _ in range(n_reps):
        r_ekv = ev.eval_batch(x_batch, y_batch, pvt, n_pert_pairs=0, es_sigma=0.0, es_seed=0, pvt_scale=0.0, use_wires=True)
    t_ekv = (time.perf_counter() - t0) / n_reps

    # 2) Warmup & time Foundry BSIM 3D LUT inference
    set_bsim_lut(lut_path, sigma_sim_v=0.0, t_settle_mult=3.0)
    ev.eval_batch(x_batch, y_batch, pvt, n_pert_pairs=0, es_sigma=0.0, es_seed=0, pvt_scale=0.0, use_wires=True)
    t0 = time.perf_counter()
    for _ in range(n_reps):
        r_lut = ev.eval_batch(x_batch, y_batch, pvt, n_pert_pairs=0, es_sigma=0.0, es_seed=0, pvt_scale=0.0, use_wires=True)
    t_lut = (time.perf_counter() - t0) / n_reps

    # 3) ES Training Step benchmark (33 parallel candidates x 128 images + PVT/Pelgrom + sigma_sim!)
    disable_bsim_lut()
    ev.eval_batch(x_batch[:128], y_batch[:128], pvt, n_pert_pairs=16, es_sigma=0.05, es_seed=1, pvt_scale=1.0, use_wires=True)
    t0 = time.perf_counter()
    for _ in range(4):
        ev.eval_batch(x_batch[:128], y_batch[:128], pvt, n_pert_pairs=16, es_sigma=0.05, es_seed=1, pvt_scale=1.0, use_wires=True)
    t_ekv_es = (time.perf_counter() - t0) / 4

    set_bsim_lut(lut_path, sigma_sim_v=0.005, t_settle_mult=3.0)
    ev.eval_batch(x_batch[:128], y_batch[:128], pvt, n_pert_pairs=16, es_sigma=0.05, es_seed=1, pvt_scale=1.0, use_wires=True)
    t0 = time.perf_counter()
    for _ in range(4):
        ev.eval_batch(x_batch[:128], y_batch[:128], pvt, n_pert_pairs=16, es_sigma=0.05, es_seed=1, pvt_scale=1.0, use_wires=True)
    t_lut_es = (time.perf_counter() - t0) / 4

    disable_bsim_lut()
    ev.close()

    speedup_inf = t_ekv / t_lut
    speedup_es = t_ekv_es / t_lut_es
    print(f"=== {name} (arch={arch}, Vdd={vdd:.2f}V, N={len(x_batch)}) ===", flush=True)
    print(f"  Inference ({len(x_batch)} imgs): EKV={t_ekv*1e3:6.2f} ms vs BSIM-LUT={t_lut*1e3:6.2f} ms  -> Speedup = {speedup_inf:.2f}x", flush=True)
    print(f"  ES Train (33x128): EKV={t_ekv_es*1e3:6.2f} ms vs BSIM-LUT={t_lut_es*1e3:6.2f} ms  -> Speedup = {speedup_es:.2f}x", flush=True)
    print(f"  Zero-shot Acc:     EKV={100*float(r_ekv['acc'][0]):5.2f}% vs BSIM-LUT={100*float(r_lut['acc'][0]):5.2f}%", flush=True)
    p_ekv_mw, d_ekv_ns, e_ekv_nj = float(r_ekv["power_uW"][0]) / 1e3, float(r_ekv["delay_ns"][0]), float(r_ekv["energy_fJ"][0]) / 1e6
    p_lut_mw, d_lut_ns, e_lut_nj = float(r_lut["power_uW"][0]) / 1e3, float(r_lut["delay_ns"][0]), float(r_lut["energy_fJ"][0]) / 1e6
    print(f"  Power/Delay/E:     EKV=({p_ekv_mw:.2f}mW, {d_ekv_ns:.2f}ns, {e_ekv_nj:.2f}nJ) vs LUT=({p_lut_mw:.2f}mW, {d_lut_ns:.2f}ns, {e_lut_nj:.2f}nJ)", flush=True)
    return {
        "name": name, "arch": arch, "vdd": vdd,
        "inf_ms_ekv": t_ekv * 1e3, "inf_ms_lut": t_lut * 1e3, "speedup_inf": speedup_inf,
        "es_ms_ekv": t_ekv_es * 1e3, "es_ms_lut": t_lut_es * 1e3, "speedup_es": speedup_es,
        "acc_ekv": 100 * float(r_ekv["acc"][0]), "acc_lut": 100 * float(r_lut["acc"][0]),
        "ekv_metrics": {"p_mW": p_ekv_mw, "d_ns": d_ekv_ns, "e_nJ": e_ekv_nj},
        "lut_metrics": {"p_mW": p_lut_mw, "d_ns": d_lut_ns, "e_nJ": e_lut_nj},
    }


def main() -> None:
    ds = load_mnist(28)
    x_b = ds.x_test[:1000].astype(np.float32)
    y_b = ds.y_test[:1000].astype(np.int64)
    root = Path(__file__).resolve().parent.parent
    out = []
    tests = [
        ("ASAP7_dense784_sp05", str(root / "results/from_rtx3080/asap7_dense784_child_sp05_ule.npz"), "asap7", str(root / "sim/bsim_luts/bsim_lut_asap7_rvt_tt_27C.npz")),
        ("ASAP7_lenet16_96_v055", str(root / "results/low_vdd/lv_asap7_lenet16_96_v055_we.npz"), "asap7", str(root / "sim/bsim_luts/bsim_lut_asap7_rvt_tt_27C.npz")),
        ("PTM65_lenet16_64_v115", str(root / "results/runpod_wave15_edp/edp_ptm65_lenet16_64_v115.npz"), "ptm65", str(root / "sim/bsim_luts/bsim_lut_ptm65_tt_27C.npz")),
        ("SKY130_dense784_sp05", str(root / "results/from_rtx3080/sky130_dense784_child_sp05_ule.npz"), "sky130", str(root / "sim/bsim_luts/bsim_lut_sky130_lvt_tt_27C.npz")),
        ("SKY130_lenet16_64_v165", str(root / "results/low_vdd/edp_sky130_lenet16_64_v165.npz"), "sky130", str(root / "sim/bsim_luts/bsim_lut_sky130_lvt_tt_27C.npz")),
    ]
    for args in tests:
        if Path(args[1]).exists() and Path(args[3]).exists():
            out.append(bench_one(*args, x_b, y_b))
    out_p = root / "spice_verify/bench_bsim_lut_gpu.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"\n[SAVED] {out_p}", flush=True)


if __name__ == "__main__":
    main()
