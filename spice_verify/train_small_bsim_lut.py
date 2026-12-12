#!/usr/bin/env python3
"""Train new small-model `dense784_sp05` (~784 synapses = 5% of 15,680) directly on 100% SPICE/PEX-grounded
Foundry BSIM 3D LUT + measured sigma_sim + SPICE-calibrated AC caps / PEX wires / t_settle_mult
across ALL 3 nodes (ASAP7 7nm @ 0.70V, PTM65 65nm @ 1.15V, SKY130A 130nm LVT @ 1.80V).

Includes:
  1. Strict foundry DRC geometry enforcement (ASAP7 integer fins + legal L {20,24,28,36,60,80}nm;
     SKY130A LVT pfet_01v8_lvt L_p >= 0.35um).
  2. Full 10,000-image x 30-die PVT+Pelgrom+sigma_sim Monte Carlo accuracy percentiles (P95/P50/P10/P05/Worst).
  3. Full sigma_sim robustness sweep (0x, 1x, 2x, 3x, 5x) proving margin-to-failure!
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
import numpy as np

from sim.ekv import get_pdk, sample_pvt
from sim.cuda_conv_sim import CudaConvNet, CudaConvRunner, set_bsim_lut
from run_sota_mnist import ARCH_ZOO, train_conv_stage, _make_anchor_pvt
from tasks.mnist import load_mnist


ASAP7_LEGAL_L = np.array([0.020, 0.024, 0.028, 0.036, 0.060, 0.080], dtype=np.float32)


def enforce_foundry_drc(net: CudaConvNet, pdk: str) -> None:
    w = np.exp(net.log_w.astype(np.float64))
    l = np.exp(net.log_l.astype(np.float64))
    if pdk == "asap7":
        w = np.maximum(1.0, np.round(w / 0.072)) * 0.072
        idx = np.argmin(np.abs(l[:, None] - ASAP7_LEGAL_L[None, :]), axis=1)
        l = ASAP7_LEGAL_L[idx].astype(np.float64)
    elif pdk == "sky130":
        p_mask = np.zeros_like(net.active, dtype=bool)
        p_mask[0::2] = True
        short_p = p_mask & (l < 0.35)
        l[short_p] = 0.35
    w = np.clip(w, net.tech.w_min, net.tech.w_max)
    l = np.clip(l, net.tech.l_min, net.tech.l_max)
    net.log_w[:] = np.log(w).astype(np.float32)
    net.log_l[:] = np.log(l).astype(np.float32)
    net.refresh_wire_parasitics()


def eval_mc_percentiles(
    runner: CudaConvRunner, x_te: np.ndarray, y_te: np.ndarray,
    n_dies: int = 30, seed: int = 2026,
) -> dict:
    rng = np.random.default_rng(seed)
    accs, es, ds, ps = [], [], [], []
    N = len(x_te)
    for di in range(n_dies):
        pvt = sample_pvt(rng, n_corners=1, n_devices=1, tech=runner.net.tech)
        pseed = 800001 + di * 1009
        hits = 0.0; e_s = d_s = p_s = 0.0; n_b = 0
        for s0 in range(0, N, 1000):
            s1 = min(N, s0 + 1000)
            o = runner.eval_batch(x_te[s0:s1], y_te[s0:s1], pvt, pvt_seed=pseed, pvt_scale=1.0, use_wires=True, logit_scale=13.0)
            hits += float(o["acc"][0]) * (s1 - s0)
            e_s += float(o["energy_fJ"][0]) / 1e3
            d_s += float(o["delay_ns"][0])
            p_s += float(o["power_uW"][0]) / 1e3
            n_b += 1
        accs.append(100.0 * hits / N)
        es.append(e_s / n_b); ds.append(d_s / n_b); ps.append(p_s / n_b)
    a = np.array(accs)
    return {
        "n_dies": n_dies,
        "mean_acc": float(np.mean(a)), "std_acc": float(np.std(a)),
        "p95_acc": float(np.percentile(a, 95)), "p50_acc": float(np.percentile(a, 50)),
        "p10_acc": float(np.percentile(a, 10)), "p05_acc": float(np.percentile(a, 5)),
        "worst_acc": float(np.min(a)),
        "mean_power_mW": float(np.mean(ps)), "mean_delay_ns": float(np.mean(ds)), "mean_energy_pJ": float(np.mean(es)),
    }


def train_one_pdk(pdk: str, vdd: float, lut_path: str, sigma_sim_mv: float, t_settle_mult: float, ds) -> dict:
    t0 = time.perf_counter()
    print(f"\n=====================================================================", flush=True)
    print(f"=== TRAIN NEW SMALL MODEL dense784_sp05: {pdk.upper()} @ {vdd:.2f}V ===", flush=True)
    print(f"    BSIM-LUT={lut_path} | sigma_sim={sigma_sim_mv:.2f}mV | t_settle_mult={t_settle_mult:.2f}", flush=True)
    print(f"=====================================================================", flush=True)
    set_bsim_lut(lut_path, sigma_sim_v=sigma_sim_mv * 1e-3, t_settle_mult=t_settle_mult)

    tech = get_pdk(pdk, vdd_nom=vdd)
    rng = np.random.default_rng(42)
    net = CudaConvNet.create(f"w16_{pdk}_dense784_sp05", (1, 28, 28), ARCH_ZOO["dense784"], rng, tech=tech)

    # 1) Ridge-guided CMOS initialization via exact `net.apply_readout_weights(..., keep_frac=0.30)`
    #    followed by fast dense BSIM-LUT warm-up -> `prune_synapses(0.05)` (~784 synapses = ~1,186 FETs!) -> fine-tune!
    #    Wait: keep input inverter balanced (Vm ~ Vdd/2) for crisp complementary `xb`!
    io = net.descs[0].inv_param_off
    p_inv_ratio = 2.6 if pdk == "sky130" else (2.2 if pdk == "ptm65" else 1.15)
    net.log_w[io] = np.float32(np.log(np.clip(tech.w_min * 3.0 * p_inv_ratio, tech.w_min, tech.w_max)))
    net.log_l[io] = np.float32(np.log(max(0.35 if pdk == "sky130" else tech.l_min, tech.l_min)))
    net.log_w[io + 1] = np.float32(np.log(np.clip(tech.w_min * 3.0, tech.w_min, tech.w_max)))
    net.log_l[io + 1] = np.float32(np.log(tech.l_min))

    X_tr = ds.x_train.astype(np.float32)
    Y_oh = np.eye(10, dtype=np.float32)[ds.y_train]
    X_b = np.hstack([X_tr, np.ones((len(X_tr), 1), dtype=np.float32)])
    A = (X_b.T @ X_b).astype(np.float64) + 5.0 * np.eye(785, dtype=np.float64)
    W_full = np.linalg.solve(A, (X_b.T @ Y_oh).astype(np.float64))
    net.apply_readout_weights(W_full[:-1], W_full[-1], keep_frac=0.35)
    enforce_foundry_drc(net, pdk)
    print(f"  Phase 1 (35% Ridge-init dense784): {net.n_params_active} active params, {net.n_physical_mosfets} physical MOSFETs", flush=True)

    runner = CudaConvRunner(net)
    def batch_fn(b_rng: np.random.Generator):
        idx = np.concatenate([b_rng.choice(np.where(ds.y_train == c)[0], size=16, replace=False) for c in range(10)])
        return ds.x_train[idx], ds.y_train[idx]

    # Phase 1: Quick dense BSIM-LUT warm-up (200 steps -> ~88-90%!)
    train_conv_stage(
        runner, batch_fn,
        n_steps=200, n_pairs=128, k_pvt=2,
        sigma_start=0.08, sigma_end=0.025,
        lr_start=0.06, lr_end=0.020,
        logit_start=9.0, logit_end=12.0,
        energy_weight=0.002, delay_weight=0.002,
        use_wires=True, seed=42, log_every=100,
        shift_aug=0, vdd_nom=vdd, per_class_es=True,
        freeze_prefix_layers=True, corner_anchor_pvt=False, std_weight=0.35,
    )
    # Phase 2: Prune to exact 5% of 15,680 (= ~784 synapses -> ~1,186-1,300 MOSFETs, full-chip GDSII size!)
    net.prune_synapses(0.05)
    enforce_foundry_drc(net, pdk)
    runner.sync_to_gpu(reset_adam=True)
    print(f"  Phase 2 (Pruned to 5% sparse sp05): {net.n_params_active} active params, {net.n_physical_mosfets} physical MOSFETs", flush=True)

    train_conv_stage(
        runner, batch_fn,
        n_steps=350, n_pairs=128, k_pvt=2,
        sigma_start=0.07, sigma_end=0.012,
        lr_start=0.05, lr_end=0.008,
        logit_start=9.5, logit_end=13.0,
        energy_weight=0.004, delay_weight=0.004,
        use_wires=True, seed=142, log_every=100,
        shift_aug=0, vdd_nom=vdd, per_class_es=True,
        freeze_prefix_layers=True, corner_anchor_pvt=False, std_weight=0.35,
    )
    enforce_foundry_drc(net, pdk)
    runner.sync_to_gpu(reset_adam=False)

    # 3) Evaluate TT@27C + 30-die x 10k-img MC percentiles at nominal sigma_sim
    pvt_tt = _make_anchor_pvt(tech, 0.0, 0.0, 27.0, 1.0)
    hits_tt = 0.0; e_tt = d_tt = p_tt = 0.0; nb = 0
    for s0 in range(0, len(ds.x_test), 1000):
        s1 = min(len(ds.x_test), s0 + 1000)
        o = runner.eval_batch(ds.x_test[s0:s1], ds.y_test[s0:s1], pvt_tt, pvt_seed=777, pvt_scale=0.0, use_wires=True, logit_scale=13.0)
        hits_tt += float(o["acc"][0]) * (s1 - s0)
        e_tt += float(o["energy_fJ"][0]) / 1e3; d_tt += float(o["delay_ns"][0]); p_tt += float(o["power_uW"][0]) / 1e3; nb += 1
    acc_tt = 100.0 * hits_tt / len(ds.x_test)
    mc_nom = eval_mc_percentiles(runner, ds.x_test, ds.y_test, n_dies=30, seed=2026)
    print(
        f"  [TRAINED {pdk.upper()} dense784_sp05] TT={acc_tt:.2f}% | "
        f"30-Die MC (10k imgs, sigma_sim={sigma_sim_mv:.2f}mV): "
        f"Mean={mc_nom['mean_acc']:.2f}% P95={mc_nom['p95_acc']:.2f}% P50={mc_nom['p50_acc']:.2f}% "
        f"P10={mc_nom['p10_acc']:.2f}% P05={mc_nom['p05_acc']:.2f}% Worst={mc_nom['worst_acc']:.2f}% | "
        f"P={mc_nom['mean_power_mW']:.2f}mW D={mc_nom['mean_delay_ns']:.2f}ns E={mc_nom['mean_energy_pJ']:.2f}pJ ({time.perf_counter()-t0:.1f}s)",
        flush=True,
    )

    # 4) Sweep sigma_sim higher (0x, 1x, 2x, 3x, 5x) -> accuracy robustness margin-to-failure!
    sweep = {}
    print(f"  [sigma_sim ROBUSTNESS SWEEP (10k imgs x 20 PVT dies)]", flush=True)
    base_mv = max(sigma_sim_mv, 5.0)
    for mult in [0.0, 1.0, 2.0, 3.0, 5.0]:
        s_mv = sigma_sim_mv if mult == 1.0 else (base_mv * mult)
        set_bsim_lut(lut_path, sigma_sim_v=s_mv * 1e-3, t_settle_mult=t_settle_mult)
        r_sw = eval_mc_percentiles(runner, ds.x_test, ds.y_test, n_dies=20, seed=3030)
        sweep[f"{mult:.0f}x_{s_mv:.1f}mV"] = {"sigma_sim_mV": s_mv, **r_sw}
        print(
            f"    sigma_sim={s_mv:5.1f} mV ({mult:.0f}x) | Mean={r_sw['mean_acc']:.2f}% P50={r_sw['p50_acc']:.2f}% "
            f"P05={r_sw['p05_acc']:.2f}% Worst={r_sw['worst_acc']:.2f}%",
            flush=True,
        )

    out_dir = Path("results/wave16_small")
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"w16_{pdk}_dense784_sp05.npz"
    np.savez(
        ckpt_path,
        pdk=pdk, arch="dense784", vdd_nom=float(vdd),
        bsim_lut=lut_path, sigma_sim_mv=float(sigma_sim_mv), t_settle_mult=float(t_settle_mult),
        active=net.active, log_w=net.log_w, log_l=net.log_l,
    )
    runner.close()
    res = {
        "pdk": pdk, "vdd": vdd, "n_mosfets": int(net.n_physical_mosfets),
        "sigma_sim_mv": sigma_sim_mv, "t_settle_mult": t_settle_mult,
        "tt_acc": acc_tt, "tt_power_mW": p_tt / nb, "tt_delay_ns": d_tt / nb, "tt_energy_pJ": e_tt / nb,
        "mc30_nominal": mc_nom, "sigma_sim_sweep": sweep, "ckpt": str(ckpt_path),
    }
    (out_dir / f"w16_{pdk}_dense784_sp05.json").write_text(json.dumps(res, indent=2))
    return res


def main() -> None:
    import math as _m  # ensure module available
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdks", nargs="+", default=["asap7", "ptm65", "sky130"])
    args = ap.parse_args()
    ds = load_mnist(28)
    cfgs = {
        "asap7": ("asap7", 0.70, "sim/bsim_luts/bsim_lut_asap7_rvt_tt_27C.npz", 14.5, 3.3),
        "ptm65": ("ptm65", 1.15, "sim/bsim_luts/bsim_lut_ptm65_tt_27C.npz", 5.0, 2.8),
        "sky130": ("sky130", 1.80, "sim/bsim_luts/bsim_lut_sky130_lvt_tt_27C.npz", 9.4, 3.4),
    }
    res = {}
    for p in args.pdks:
        res[p] = train_one_pdk(*cfgs[p], ds)
    out_dir = Path("results/wave16_small")
    (out_dir / f"small_bsim_lut_{'_'.join(args.pdks)}.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    import math
    main()
