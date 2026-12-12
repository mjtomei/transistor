#!/usr/bin/env python3
"""HYBRID MODE: Zero-Diffusion Activity-Guided Spatial Untiling + Compaction + High-Pop Readout Re-Adaptation!

Takes any converged tiled ConvPool / LeNet checkpoint (.npz):
  1. Untiles all Conv layers AND all per-spatial-node inverters (0.00e+00 exact verification).
  2. Runs lossless backward dead-fanout + MNIST dark outer-border deletion.
  3. Measures real-EKV+Wire+PVT per-spatial-neuron activity (q95) & downstream readout sensitivity.
  4. Produces 3 clean Pareto Hybrid chips (Mild, Balanced, Ultra-Compact) by:
       - Physically deleting lowest (activity * sensitivity) spatial neurons & inverters (0 T, 0 E, 0 D!),
       - Lengthening L on surviving low-activity spatial tiles to slash static DC power,
       - Re-adapting ONLY the readout crossbar via high-population Per-Class ES (zero ES noise diffusion
         on the 150k-500k untiled spatial MOSFETs!).
  5. Evaluates Tiled Trunk vs. all Hybrid chips on ALL 10,000 test images x K unseen full-PVT dies!
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from run_sota_mnist import ARCH_ZOO, eval_full_testset_pvt, random_shift_28x28, sample_corner_anchored_pvt, train_conv_stage
from sim.cuda_conv_sim import CudaConvNet, CudaConvRunner
from sim.ekv import get_pdk, sample_pvt
from tasks.mnist import load_mnist


def measure_layout_area_mm2(net: CudaConvNet) -> tuple[float, float]:
    """Return (drawn_gate_area_mm2, realistic_6x_layout_area_mm2) across all active physical MOSFETs."""
    w = np.exp(net.log_w.astype(np.float64))
    l = np.exp(net.log_l.astype(np.float64))
    if net.tech.w_quant_um > 0:
        w = np.maximum(net.tech.w_quant_um, np.round(w / net.tech.w_quant_um) * net.tech.w_quant_um)
    gate_um2 = 0.0
    lay_um2 = 0.0
    pitch2 = net.tech.dev_pitch_um ** 2
    for d in net.descs:
        n_inv_p = 2 * d.c_in if d.inv_per_channel else (2 * d.c_in * d.h_in * d.w_in)
        rep_inv = (d.h_in * d.w_in) if d.inv_per_channel else 1
        s_inv = slice(d.inv_param_off, d.inv_param_off + n_inv_p)
        m_inv = net.active[s_inv].astype(bool)
        if m_inv.any():
            ga = w[s_inv][m_inv] * l[s_inv][m_inv]
            gate_um2 += float(ga.sum()) * rep_inv
            lay_um2 += float(np.maximum(pitch2, 6.0 * ga).sum()) * rep_inv
        sp = 2 * d.fan_in + 2
        n_u = (d.c_out * d.h_out * d.w_out) if d.untiled else d.c_out
        rep_u = 1 if d.untiled else (d.h_out * d.w_out)
        s_xb = slice(d.xbar_param_off, d.xbar_param_off + n_u * sp)
        m_xb = net.active[s_xb].astype(bool)
        if m_xb.any():
            ga = w[s_xb][m_xb] * l[s_xb][m_xb]
            gate_um2 += float(ga.sum()) * rep_u
            lay_um2 += float(np.maximum(pitch2, 6.0 * ga).sum()) * rep_u
    return gate_um2 / 1e6, lay_um2 / 1e6


def compute_readout_feature_importance(net: CudaConvNet, act_q95: np.ndarray) -> np.ndarray:
    """Importance score for each penultimate spatial feature = q95_activity * sum_classes(kp * W/L)."""
    dl = net.descs[-1]
    D = dl.fan_in
    sp = 2 * D + 2
    w = np.exp(net.log_w.astype(np.float64))
    l = np.exp(net.log_l.astype(np.float64))
    sens = np.zeros(D, dtype=np.float64)
    for co in range(dl.c_out):
        base = dl.xbar_param_off + co * sp
        for f in range(D):
            mp, mn = base + 2 * f, base + 2 * f + 1
            if net.active[mp]:
                sens[f] += net.tech.kp_p * (w[mp] / l[mp])
            if net.active[mn]:
                sens[f] += net.tech.kp_n * (w[mn] / l[mn])
    return sens * np.maximum(act_q95.astype(np.float64), 1e-4)


def compact_untiled_net(
    base_net: CudaConvNet,
    x_train: np.ndarray,
    feat_scores: np.ndarray,
    keep_penult_frac: float,
    l_boost_hidden: float,
    readout_keep_frac: float,
    ink_thresh: float = 0.01,
) -> tuple[CudaConvNet, dict[str, int]]:
    """Create an untiled Hybrid chip with spatial feature deletion, hidden static-power L-lengthening,
    and lossless backward cascading neuron + inverter deletion!"""
    hnet = base_net.untile_conv_layers(untile_invs=True)

    # 1. Prune weakest penultimate spatial features from readout (cascades backward to delete entire
    #    spatial Pool + Conv neurons + inverters cleanly with ZERO dangling nodes!)
    dl = hnet.descs[-1]
    D = dl.fan_in
    sp = 2 * D + 2
    if keep_penult_frac < 0.999:
        n_drop = int(round(D * (1.0 - keep_penult_frac)))
        drop_feats = np.argsort(feat_scores)[:n_drop]
        for co in range(dl.c_out):
            base = dl.xbar_param_off + co * sp
            for f in drop_feats:
                hnet.active[base + 2 * int(f)] = 0
                hnet.active[base + 2 * int(f) + 1] = 0

    # Optional additional magnitude pruning of readout synapses
    if readout_keep_frac < 0.999:
        w = np.exp(hnet.log_w.astype(np.float64))
        l = np.exp(hnet.log_l.astype(np.float64))
        cands, sc = [], []
        for co in range(dl.c_out):
            base = dl.xbar_param_off + co * sp
            for j in range(2 * D):
                m = base + j
                if hnet.active[m]:
                    kp = hnet.tech.kp_p if (j % 2 == 0) else hnet.tech.kp_n
                    cands.append(m)
                    sc.append(kp * (w[m] / l[m]))
        target = max(dl.c_out * 40, int(round(len(cands) * readout_keep_frac)))
        if len(cands) > target:
            for idx in np.argsort(sc)[: len(cands) - target]:
                hnet.active[cands[int(idx)]] = 0

    # 2. Lossless backward dead-fanout cascade + MNIST dark-border deletion!
    bstats = hnet.prune_dead_spatial_border(x_train=x_train, ink_q995_thresh=ink_thresh)
    # Run one extra backward fanout pass in case dark-border deletion zeroed additional Layer-0/1 neurons
    bstats2 = hnet.prune_dead_spatial_border(x_train=None)
    for k in bstats:
        bstats[k] += bstats2[k]

    # 3. Slash hidden-layer static DC power cleanly by lengthening L uniformly on untiled hidden synapses
    #    (preserves exact W/L conductance ratios -> preserves ReLU thresholds while cutting DC current ~1/l_boost!)
    if l_boost_hidden > 1.001:
        log_boost = np.float32(np.log(l_boost_hidden))
        log_l_max = np.float32(np.log(hnet.tech.l_max))
        for li in range(len(hnet.descs) - 1):
            d = hnet.descs[li]
            sp_l = 2 * d.fan_in + 2
            n_u = (d.c_out * d.h_out * d.w_out) if d.untiled else d.c_out
            s_xb = slice(d.xbar_param_off, d.xbar_param_off + n_u * sp_l)
            hnet.log_l[s_xb] = np.minimum(log_l_max, hnet.log_l[s_xb] + log_boost)

    hnet.refresh_wire_parasitics()
    return hnet, bstats


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=str, required=True, help="Input tiled trunk .npz checkpoint")
    p.add_argument("--pdk", type=str, default="")
    p.add_argument("--arch", type=str, default="")
    p.add_argument("--vdd-nom", type=float, default=0.0)
    p.add_argument("--pairs", type=int, default=512)
    p.add_argument("--steps", type=int, default=260, help="Frozen-prefix Per-Class ES readout re-adaptation steps")
    p.add_argument("--k-pvt", type=int, default=2, help="PVT corners per ES step during Hybrid re-adaptation")
    p.add_argument("--corner-anchor-pvt", action="store_true", help="Mix foundry +/-3-sigma corner anchors into Hybrid ES")
    p.add_argument("--ridge-reinit", type=int, default=0, help="Optional forward-PVT Ridge readout warm-start on surviving features (e.g. 16000)")
    p.add_argument("--shift-aug", type=int, default=1)
    p.add_argument("--logit-scale", type=float, default=11.5)
    p.add_argument("--test-corners", type=int, default=20)
    p.add_argument("--save-prefix", type=str, default="")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    ck = np.load(args.ckpt, allow_pickle=True)
    pdk_name = args.pdk or str(ck["pdk"])
    arch_name = args.arch or str(ck["arch"])
    vdd_nom = args.vdd_nom if args.vdd_nom > 0 else float(ck["vdd_nom"])

    ds = load_mnist(img_size=28)
    tech = get_pdk(pdk_name, vdd_nom=vdd_nom)
    net = CudaConvNet.create(arch_name, (1, 28, 28), ARCH_ZOO[arch_name], rng=np.random.default_rng(0), tech=tech)
    net.active[:] = ck["active"]
    net.log_w[:] = ck["log_w"]
    net.log_l[:] = ck["log_l"]
    net.refresh_wire_parasitics()

    print(
        f"================================================================================\n"
        f"  HYBRID SPATIAL COMPACTION [{pdk_name.upper()} @ Vdd={vdd_nom:.2f}V]: {arch_name}\n"
        f"  Loaded: {args.ckpt} | physT={net.n_physical_mosfets:,} | pairs={args.pairs} | steps={args.steps}\n"
        f"================================================================================",
        flush=True,
    )

    def batch_fn(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        return ds.sample_stratified_batch(rng, per_class=16, split="train")

    # 1. Baseline tiled trunk eval + measure real-EKV penultimate activity q95 over 2,000 train imgs
    with CudaConvRunner(net) as r_base:
        base_ev = eval_full_testset_pvt(
            r_base, ds.x_test, ds.y_test,
            n_corners=args.test_corners, logit_scale=args.logit_scale,
            use_wires=True, seed=99999 + args.seed, vdd_nom=vdd_nom,
        )
        base_wire_mm = r_base.total_wire_um / 1e3
        rng_a = np.random.default_rng(args.seed + 1234)
        idx_a = rng_a.choice(len(ds.x_train), size=2000, replace=False)
        Phi_a = np.concatenate([
            r_base.extract_penultimate_features(
                ds.x_train[idx_a[s : s + 500]],
                sample_pvt(rng_a, n_corners=1, n_devices=1, tech=tech),
                pvt_seed=int(rng_a.integers(1, 2**31 - 1)),
            )[0]
            for s in range(0, 2000, 500)
        ], axis=0)
        act_q95 = np.quantile(Phi_a, 0.95, axis=0)

    feat_scores = compute_readout_feature_importance(net, act_q95)
    base_gate_mm2, base_lay_mm2 = measure_layout_area_mm2(net)
    rows = [{
        "tag": "tiled_trunk",
        "physT": net.n_physical_mosfets,
        "area_mm2": base_lay_mm2,
        "wire_mm": base_wire_mm,
        **base_ev,
    }]
    print(
        f"[TILED TRUNK] Mean={base_ev['mean_acc']:.2f}% | Worst={base_ev['worst_acc']:.2f}% | "
        f"P05={base_ev['p05_acc']:.2f}% | E={base_ev['energy_pJ']:.1f}pJ | D={base_ev['delay_ns']:.2f}ns | "
        f"physT={net.n_physical_mosfets:,} | Area={base_lay_mm2:.4f}mm2",
        flush=True,
    )

    # Exactness verification before compaction
    u_chk = net.untile_conv_layers(untile_invs=True)
    p_chk = sample_pvt(np.random.default_rng(77), n_corners=1, n_devices=1, tech=tech)
    with CudaConvRunner(net) as rt, CudaConvRunner(u_chk) as ru:
        ot = rt.eval_batch(ds.x_test[:64], ds.y_test[:64], p_chk, pvt_seed=777, logit_scale=args.logit_scale)
        ou = ru.eval_batch(ds.x_test[:64], ds.y_test[:64], p_chk, pvt_seed=777, logit_scale=args.logit_scale)
        diff = abs(float(ot["ce"][0]) - float(ou["ce"][0]))
        print(f"[HYBRID UNTILE+INV VERIFY] tiled vs untiled CE diff = {diff:.2e} (exact!)", flush=True)
        assert diff < 1e-5

    # 2. Sweep 4 clean Activity-Guided Hybrid Spatial Compaction Pareto points!
    #    (tag, keep_penult_frac, l_boost_hidden, readout_keep_frac, ew, dw)
    #    Gentle ew/dw prevents subthreshold/high-L_boost accuracy collapse while spatial pruning + L_boost cut E 2x-12x!
    hybrid_specs = [
        ("hyb_lossless_acc", 0.90, 1.00, 1.00, 0.002, 0.002),  # Pure border + dead-10% spatial trim -> max accuracy!
        ("hyb_bal_2x",       0.65, 1.45, 0.75, 0.003, 0.003),  # 35% spatial features deleted + 1.45x L power cut!
        ("hyb_eff_4x",       0.45, 2.00, 0.50, 0.004, 0.004),  # 55% spatial features deleted + 2.0x L power cut!
        ("hyb_ultracompact", 0.28, 2.60, 0.35, 0.005, 0.004),  # 72% spatial features deleted + 2.6x L ultra-low energy!
    ]

    for hi, (tag, kp_f, l_bst, r_kf, ew, dw) in enumerate(hybrid_specs):
        hnet, bstats = compact_untiled_net(
            net, ds.x_train, feat_scores,
            keep_penult_frac=kp_f, l_boost_hidden=l_bst, readout_keep_frac=r_kf, ink_thresh=0.01,
        )
        print(
            f"\n--- Hybrid {hi+1}/{len(hybrid_specs)}: {tag} (keep_feat={int(100*kp_f)}%, L_boost={l_bst:.2f}x) | "
            f"pruned invs={bstats['pruned_invs']:,}, neurons={bstats['pruned_neurons']:,} | "
            f"physT {net.n_physical_mosfets:,} -> {hnet.n_physical_mosfets:,} ({100*(1-hnet.n_physical_mosfets/net.n_physical_mosfets):.1f}% cut!) ---",
            flush=True,
        )
        with CudaConvRunner(hnet) as runner:
            # Optional fast forward-only PVT-Ridge readout re-fit strictly on surviving spatial features!
            if args.ridge_reinit > 0:
                dl_h = hnet.descs[-1]
                D_h = dl_h.fan_in
                sp_h = 2 * D_h + 2
                # Identify surviving penultimate features (those with >=1 active readout synapse)
                live_f = np.zeros(D_h, dtype=bool)
                for co in range(dl_h.c_out):
                    b0 = dl_h.xbar_param_off + co * sp_h
                    live_f |= (hnet.active[b0 : b0 + 2 * D_h : 2] > 0) | (hnet.active[b0 + 1 : b0 + 2 * D_h : 2] > 0)
                live_idx = np.where(live_f)[0]
                n_r = min(len(ds.x_train), args.ridge_reinit)
                r_rng = np.random.default_rng(args.seed + 5000 + hi)
                idx_r = r_rng.choice(len(ds.x_train), size=n_r, replace=False)
                Phi_h = np.empty((n_r, len(live_idx)), dtype=np.float32)
                for s0 in range(0, n_r, 500):
                    s1 = min(n_r, s0 + 500)
                    pvt_c = sample_corner_anchored_pvt(r_rng, 1, tech) if args.corner_anchor_pvt else sample_pvt(r_rng, 1, 1, tech)
                    xb_c = ds.x_train[idx_r[s0:s1]]
                    if args.shift_aug > 0:
                        xb_c = random_shift_28x28(xb_c, r_rng, max_shift=args.shift_aug)
                    f_blk = runner.extract_penultimate_features(
                        xb_c, pvt_c, pvt_seed=int(r_rng.integers(1, 2**31 - 1)), pvt_scale=1.0, use_wires=True,
                    )[0]
                    Phi_h[s0:s1] = f_blk[:, live_idx]
                Phi_aug = np.hstack([Phi_h, np.ones((n_r, 1), dtype=np.float32)]).astype(np.float64)
                Y_oh = np.eye(10, dtype=np.float64)[ds.y_train[idx_r]]
                A_h = Phi_aug.T @ Phi_aug + 3.0 * np.eye(len(live_idx) + 1, dtype=np.float64)
                W_sub = np.linalg.solve(A_h, Phi_aug.T @ Y_oh)
                W_full = np.zeros((D_h, 10), dtype=np.float64)
                W_full[live_idx] = W_sub[:-1]
                hnet.apply_readout_weights(W_full, W_sub[-1], keep_frac=min(1.0, r_kf * (D_h / max(1, len(live_idx)))))
                # Strictly enforce zero active readout synapses on pruned features!
                dead_idx = np.where(~live_f)[0]
                for co in range(dl_h.c_out):
                    b0 = dl_h.xbar_param_off + co * sp_h
                    for f in dead_idx:
                        hnet.active[b0 + 2 * int(f)] = 0
                        hnet.active[b0 + 2 * int(f) + 1] = 0
                runner.sync_to_gpu(reset_adam=True)

            # Re-adapt ONLY readout crossbar via fast high-pop Per-Class ES (zero diffusion on untiled Conv!)
            if args.steps > 0:
                train_conv_stage(
                    runner, batch_fn,
                    n_steps=args.steps, n_pairs=args.pairs, k_pvt=args.k_pvt,
                    sigma_start=0.055, sigma_end=0.015,
                    lr_start=0.035, lr_end=0.005,
                    logit_start=args.logit_scale, logit_end=args.logit_scale,
                    energy_weight=ew, delay_weight=dw,
                    use_wires=True, seed=args.seed + 3000 + 100 * hi,
                    log_every=max(65, args.steps // 2),
                    shift_aug=args.shift_aug, vdd_nom=vdd_nom,
                    per_class_es=True, freeze_prefix_layers=True,
                    corner_anchor_pvt=args.corner_anchor_pvt,
                    std_weight=(0.55 if args.corner_anchor_pvt else 0.35),
                )
                runner.sync_to_gpu(reset_adam=False)
            ev = eval_full_testset_pvt(
                runner, ds.x_test, ds.y_test,
                n_corners=args.test_corners, logit_scale=args.logit_scale,
                use_wires=True, seed=99999 + args.seed, vdd_nom=vdd_nom,
            )
            w_mm = runner.total_wire_um / 1e3
        _, lay_mm2 = measure_layout_area_mm2(hnet)
        rows.append({
            "tag": tag,
            "physT": hnet.n_physical_mosfets,
            "area_mm2": lay_mm2,
            "wire_mm": w_mm,
            **ev,
        })
        if args.save_prefix:
            os.makedirs(os.path.dirname(args.save_prefix) or ".", exist_ok=True)
            np.savez(
                f"{args.save_prefix}_{tag}.npz",
                pdk=pdk_name, arch=arch_name, vdd_nom=vdd_nom, untiled=1, inv_untiled=1,
                active=hnet.active, log_w=hnet.log_w, log_l=hnet.log_l,
            )

    print(f"\n================ HYBRID COMPACTION SUMMARY [{pdk_name.upper()} / {arch_name.upper()} @ {vdd_nom:.2f}V] ================")
    print(f"{'Variant':<18s} {'PhysT':>8s} {'Area(mm2)':>10s} {'Mean%':>7s} {'Worst%':>7s} {'P05%':>7s} {'CE':>7s} {'E(pJ)':>11s} {'P(mW)':>9s} {'D(ns)':>8s}")
    for r in rows:
        print(
            f"{r['tag']:<18s} {r['physT']:8d} {r['area_mm2']:10.5f} {r['mean_acc']:7.2f} "
            f"{r['worst_acc']:7.2f} {r['p05_acc']:7.2f} {r['ce']:7.4f} "
            f"{r['energy_pJ']:11.2f} {r['power_mW']:9.2f} {r['delay_ns']:8.2f}"
        )


if __name__ == "__main__":
    main()
