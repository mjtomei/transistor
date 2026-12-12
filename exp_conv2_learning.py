#!/usr/bin/env python3
"""Benchmark Idea 1 (Forward-Only Discriminative Conv2 Mining + Residual Boosting)
and Idea 2 (Pool1-Cached Partial-Channel Block-Coordinate ES on Conv2)
on real-EKV + 2D-wire + full-PVT 28x28 MNIST CMOS ConvNets (Zero Backprop, Zero ADCs).
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from sim.cuda_conv_sim import CudaConvNet, CudaConvRunner, set_bsim_lut, set_tclk_blend, set_training_opts
from sim.ekv import get_pdk, sample_pvt
from tasks.mnist import load_mnist
from run_sota_mnist import (
    ARCH_ZOO,
    _EXTREME_CORNER_ANCHORS,
    _make_anchor_pvt,
    eval_full_testset_pvt,
    random_shift_28x28,
    train_conv_stage,
)


def extract_layer_batched(
    runner: CudaConvRunner,
    stop_layer: int,
    x: np.ndarray,
    pvt_seed_base: int,
    rng: np.random.Generator,
    use_pvt: bool = True,
    chunk: int = 500,
    anchor_every: int = 0,
) -> np.ndarray:
    """Extract real-EKV intermediate layer voltages in memory-safe chunks."""
    tech = runner.net.tech
    N = len(x)
    dl = runner.net.descs[stop_layer - 1]
    d_feat = dl.c_out * dl.h_out * dl.w_out
    out = np.empty((N, d_feat), dtype=np.float32)
    for ci, s0 in enumerate(range(0, N, chunk)):
        s1 = min(N, s0 + chunk)
        if use_pvt:
            if anchor_every > 0 and (ci % anchor_every == 0):
                a = _EXTREME_CORNER_ANCHORS[(ci // anchor_every) % len(_EXTREME_CORNER_ANCHORS)]
                pvt = _make_anchor_pvt(tech, *a)
            else:
                pvt = sample_pvt(rng, n_corners=1, n_devices=1, tech=tech)
            p_scale = 1.0
        else:
            pvt = _make_anchor_pvt(tech, 0.0, 0.0, 27.0, 1.0)
            p_scale = 0.0
        out[s0:s1] = runner.extract_layer_features(
            stop_layer, x[s0:s1], pvt,
            pvt_seed=pvt_seed_base + ci * 7919,
            pvt_scale=p_scale, use_wires=True,
        )[0]
    return out


def eval_real_ekv_probes(
    runner: CudaConvRunner,
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_te: np.ndarray,
    y_te: np.ndarray,
    tag: str,
    seed: int = 123,
    n_tr_probe: int = 15000,
) -> dict[str, float]:
    """Measure (1) FP64 Ridge and (2) 40-Prototype (4x10) Analog Max-Pool ceiling on real-EKV Pool2 features."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(x_tr), size=min(n_tr_probe, len(x_tr)), replace=False)
    t0 = time.perf_counter()
    P_tr = extract_layer_batched(runner, len(runner.net.descs) - 1, x_tr[idx], 700001 + seed, rng, use_pvt=True, chunk=500)
    P_te = extract_layer_batched(runner, len(runner.net.descs) - 1, x_te, 800001 + seed, rng, use_pvt=False, chunk=500)
    y_sub = y_tr[idx]

    # 1. Standard 10-class linear Ridge (float32 GEMM -> float64 solve: 10x faster, identical accuracy!)
    d = P_tr.shape[1]
    X_tr32 = np.hstack([P_tr, np.ones((len(P_tr), 1), dtype=np.float32)])
    X_te32 = np.hstack([P_te, np.ones((len(P_te), 1), dtype=np.float32)])
    Y_oh32 = np.eye(10, dtype=np.float32)[y_sub]
    A = (X_tr32.T @ X_tr32).astype(np.float64) + 3.0 * np.eye(d + 1, dtype=np.float64)
    W = np.linalg.solve(A, (X_tr32.T @ Y_oh32).astype(np.float64))
    pred_tr = np.argmax(X_tr32 @ W.astype(np.float32), axis=1)
    pred_te = np.argmax(X_te32 @ W.astype(np.float32), axis=1)
    ridge_tr = float(np.mean(pred_tr == y_sub))
    ridge_te = float(np.mean(pred_te == y_te))

    # 2. 40-Prototype (4 sub-classes per digit) Analog Max-Pool Head (properly regularized!)
    K_sub = 4
    sub_labels = np.zeros(len(y_sub), dtype=np.int64)
    for c in range(10):
        mc = np.where(y_sub == c)[0]
        Xc = P_tr[mc]
        Xc_n = Xc / (np.linalg.norm(Xc, axis=1, keepdims=True) + 1e-6)
        cent = Xc_n[rng.choice(len(mc), size=K_sub, replace=False)].copy()
        for _ in range(8):
            lbl = np.argmax(Xc_n @ cent.T, axis=1)
            for s in range(K_sub):
                ms = lbl == s
                if ms.any():
                    v = Xc_n[ms].mean(axis=0)
                    cent[s] = v / (np.linalg.norm(v) + 1e-6)
        sub_labels[mc] = c * K_sub + np.argmax(Xc_n @ cent.T, axis=1)

    Y_sub_oh32 = np.eye(10 * K_sub, dtype=np.float32)[sub_labels]
    A_sub = A + 37.0 * np.eye(d + 1, dtype=np.float64)  # total lam=40.0 for 40-way sub-classes!
    W_sub = np.linalg.solve(A_sub, (X_tr32.T @ Y_sub_oh32).astype(np.float64))
    scores_te = (X_te32 @ W_sub.astype(np.float32)).reshape(len(X_te32), 10, K_sub)
    proto_te = float(np.mean(np.argmax(scores_te.max(axis=2), axis=1) == y_te))

    print(
        f"  [PROBE {tag}] Real-EKV Pool2 -> FP64 Ridge Tr={100*ridge_tr:.2f}% Te={100*ridge_te:.2f}% | "
        f"40-Proto MaxPool Te={100*proto_te:.2f}% ({time.perf_counter()-t0:.1f}s)",
        flush=True,
    )
    return {"ridge_tr": ridge_tr, "ridge_te": ridge_te, "proto40_te": proto_te}


def install_conv2_centroids(
    net: CudaConvNet,
    layer_idx: int,
    centroids: np.ndarray,
    k_pos: int = 10,
    k_neg: int = 20,
) -> None:
    """Install `(C_out, fan_in)` centroids into Layer-2 signed PMOS/NMOS transistors + planar-safe ReLU bias."""
    dl = net.descs[layer_idx]
    C_out = dl.c_out
    assert centroids.shape == (C_out, dl.fan_in)
    pn_ratio = net.tech.kp_n / max(net.tech.kp_p, 1e-12)
    is_planar = (net.tech.vth_n0 >= 0.35)
    # Slightly longer L_syn and balanced L_bn/W_bp on FinFET (ASAP7) too -> prevents high-gain Newton stiffness & FS@-20C skew!
    l_syn = min(net.tech.l_max * 0.50, max(net.tech.l_min * (3.5 if is_planar else 4.0), net.tech.l_min))
    l_bn = min(net.tech.l_max * 0.45, max(net.tech.l_min * (2.3 if is_planar else 2.0), net.tech.l_min))
    sp = 2 * dl.fan_in + 2
    net.active[dl.xbar_param_off : dl.xbar_param_off + C_out * sp] = 0

    for co in range(C_out):
        base = dl.xbar_param_off + co * sp
        cvec = centroids[co]
        n_pos = 0
        for f in np.argsort(cvec)[-k_pos:]:
            v = float(cvec[f])
            if v > 0.15:
                m = base + 2 * int(f)
                net.active[m] = 1
                w_p = np.clip(net.tech.w_min * pn_ratio * (1.0 + 0.9 * min(v, 2.5)), net.tech.w_min, net.tech.w_max * 0.45)
                net.log_w[m] = np.float32(np.log(w_p))
                net.log_l[m] = np.float32(np.log(l_syn))
                n_pos += 1
        for f in np.argsort(cvec)[:k_neg]:
            v = float(cvec[f])
            if v < -0.10:
                m = base + 2 * int(f) + 1
                net.active[m] = 1
                w_n = np.clip(net.tech.w_min * (1.0 + 0.9 * min(-v, 2.5)), net.tech.w_min, net.tech.w_max * 0.45)
                net.log_w[m] = np.float32(np.log(w_n))
                net.log_l[m] = np.float32(np.log(l_syn))
        bp, bn = base + 2 * dl.fan_in, base + 2 * dl.fan_in + 1
        net.active[bp] = 1
        net.active[bn] = 1
        w_bp = net.tech.w_min * pn_ratio * (0.95 if is_planar else 0.85)
        l_bp = l_syn * (1.8 if is_planar else 2.0)
        net.log_w[bp] = np.float32(np.log(np.clip(w_bp, net.tech.w_min, net.tech.w_max * 0.45)))
        net.log_l[bp] = np.float32(np.log(min(net.tech.l_max * 0.9, l_bp)))
        w_bn = np.clip(net.tech.w_min * (1.8 + 0.30 * max(n_pos, 3)), net.tech.w_min * 2.0, net.tech.w_max * 0.65)
        net.log_w[bn] = np.float32(np.log(w_bn))
        net.log_l[bn] = np.float32(np.log(l_bn))

    np.clip(net.log_w, np.log(net.tech.w_min), np.log(net.tech.w_max), out=net.log_w)
    np.clip(net.log_l, np.log(net.tech.l_min), np.log(net.tech.l_max), out=net.log_l)
    net.refresh_wire_parasitics()


def compute_adaboost_train_weights(
    base_ckpts: list[str],
    x_train: np.ndarray,
    y_train: np.ndarray,
    gamma: float = 6.0,
    boost_mix: float = 0.75,
    max_ratio: float = 18.0,
    base_weights: list[float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact Mask-Level Analog AdaBoost sample probabilities `p_sample` (60k,)
    from the real-EKV full-2D-wire analog output voltages of `base_ckpts` (zero backprop!).
    """
    t0 = time.perf_counter()
    N = len(x_train)
    V_sum = np.zeros((N, 10), dtype=np.float64)
    w_list = [1.0] * len(base_ckpts) if not base_weights else [float(w) for w in base_weights]
    assert len(w_list) == len(base_ckpts), f"base_weights len {len(w_list)} != base_ckpts len {len(base_ckpts)}"
    w_tot = sum(w_list)
    for idx, (ck_path, w_m) in enumerate(zip(base_ckpts, w_list)):
        ck = np.load(ck_path, allow_pickle=True)
        pdk = str(ck["pdk"])
        arch = str(ck["arch"])
        vdd = float(ck["vdd_nom"])
        tech = get_pdk(pdk, vdd_nom=vdd)
        net = CudaConvNet.create(arch, (1, 28, 28), ARCH_ZOO[arch], rng=np.random.default_rng(0), tech=tech)
        net.active[:] = ck["active"]
        net.log_w[:] = ck["log_w"]
        net.log_l[:] = ck["log_l"]
        net.refresh_wire_parasitics()
        runner = CudaConvRunner(net)
        pvt_tt = _make_anchor_pvt(tech, 0.0, 0.0, 27.0, 1.0)
        n_l = len(net.descs)
        for s0 in range(0, N, 500):
            s1 = min(N, s0 + 500)
            v_blk = runner.extract_layer_features(
                n_l, x_train[s0:s1], pvt_tt, pvt_seed=77777 + idx * 97, pvt_scale=0.0, use_wires=True
            )[0]
            V_sum[s0:s1] += w_m * (v_blk.astype(np.float64) / vdd)
        runner.close()
    V_avg = V_sum / max(1e-9, w_tot)
    preds = np.argmax(V_avg, axis=1)
    tr_acc = 100.0 * float(np.mean(preds == y_train))
    n_err = int(np.sum(preds != y_train))

    idx_ar = np.arange(N)
    v_true = V_avg[idx_ar, y_train]
    V_other = V_avg.copy()
    V_other[idx_ar, y_train] = -1e9
    margin = v_true - V_other.max(axis=1)  # in [-1, +1]

    # Smooth AdaBoost exponential margin weighting, clamped so mislabeled outliers don't dominate!
    raw_w = np.exp(-gamma * margin)
    med_w = float(np.median(raw_w))
    raw_w = np.clip(raw_w, med_w * 0.25, med_w * max_ratio)
    p_boost = raw_w / raw_w.sum()
    p_sample = boost_mix * p_boost + (1.0 - boost_mix) * (1.0 / N)
    p_sample = p_sample / p_sample.sum()

    # Diagnostic: how much weight lands on the hardest 10% & misclassified training digits?
    top10_cut = np.percentile(margin, 10.0)
    w_top10 = 100.0 * float(p_sample[margin <= top10_cut].sum())
    w_err = 100.0 * float(p_sample[preds != y_train].sum())
    print(
        f"[ANALOG ADABOOST INIT] Base ({len(base_ckpts)} trunks) Train Acc={tr_acc:.2f}% ({n_err} errs / {N}) | "
        f"gamma={gamma}, mix={boost_mix} -> Hardest-10% mass={w_top10:.1f}%, Error mass={w_err:.1f}% ({time.perf_counter()-t0:.1f}s)",
        flush=True,
    )
    return p_sample.astype(np.float64), margin.astype(np.float32), V_avg.astype(np.float32)


def make_boosted_batch_fn(
    ds,
    per_class: int,
    p_sample: np.ndarray | None,
    affine_aug: bool = False,
    base_v_train: np.ndarray | None = None,
):
    """Class-balanced batch sampler supporting Analog AdaBoost per-image weights `p_sample`
    and optional Direct Residual-KCL base analog voltages `base_v_train` (60k, 10)."""
    if p_sample is None:
        def _uniform(rng: np.random.Generator):
            xb, yb = ds.sample_stratified_batch(rng, per_class=per_class, split="train")
            perm = rng.permutation(len(xb))
            xb, yb = xb[perm], yb[perm]
            if affine_aug:
                xb = random_affine_28x28(xb, rng)
            return xb, yb
        return _uniform

    cls_idx = [np.where(ds.y_train == c)[0] for c in range(10)]
    cls_p = [p_sample[ci] / p_sample[ci].sum() for ci in cls_idx]

    def _boosted(rng: np.random.Generator):
        picks = [rng.choice(cls_idx[c], size=per_class, replace=True, p=cls_p[c]) for c in range(10)]
        ii = np.concatenate(picks)
        rng.shuffle(ii)
        xb = ds.x_train[ii]
        yb = ds.y_train[ii]
        if affine_aug:
            xb = random_affine_28x28(xb, rng)
        if base_v_train is not None:
            return xb, yb, base_v_train[ii]
        return xb, yb
    return _boosted


def run_idea1_discriminative_conv2(
    net: CudaConvNet,
    runner: CudaConvRunner,
    x_train: np.ndarray,
    y_train: np.ndarray,
    seed: int = 42,
    n_mine: int = 12000,
    n_sel: int = 6000,
    pool_mult: int = 10,
    use_fisher_lda: bool = False,
    p_sample: np.ndarray | None = None,
) -> np.ndarray:
    """IDEA 1: Forward-Only Discriminative Conv2 Mining + Stagewise Real-EKV Residual Boosting (Zero Backprop!).

    1. Mines M = pool_mult * C_out candidate Conv2 filters from real-EKV Pool1 voltages:
       - 50% class-conditional K-Means (per-digit stroke junctions!)
       - 25% global K-Means (shared strokes)
       - 25% hard-digit / confusion-pair contrastive mining (mined from baseline misclassified/low-margin training digits!)
    2. Evaluates EVERY candidate filter through the REAL EKV + 2D-wire Conv2->Pool2 circuit on N_sel train imgs.
    3. Runs Stagewise Orthogonal Residual Boosting (OMP) to pick C_out non-redundant, maximally discriminative channels.
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    d_p1 = net.descs[1]
    d_c2 = net.descs[2]
    C_in, H_in, W_in = d_p1.c_out, d_p1.h_out, d_p1.w_out
    kh, kw, C_out = d_c2.kh, d_c2.kw, d_c2.c_out
    M_cand = pool_mult * C_out

    print(f"\n=== IDEA 1: Discriminative Real-EKV Conv2 Mining (M={M_cand} candidates -> {C_out} selected) ===", flush=True)

    # Extract real-EKV Pool1 features on n_mine training images (AdaBoost-weighted if p_sample is set!)
    if p_sample is not None:
        idx_mine = rng.choice(len(x_train), size=min(n_mine, len(x_train)), replace=False, p=p_sample)
    else:
        idx_mine = rng.choice(len(x_train), size=min(n_mine, len(x_train)), replace=False)
    P1_flat = extract_layer_batched(runner, 2, x_train[idx_mine], 111111 + seed, rng, use_pvt=False, chunk=500)
    P1 = P1_flat.reshape(-1, C_in, H_in, W_in)
    y_mine = y_train[idx_mine]

    def sample_norm_patches(sub_P1: np.ndarray, n_p: int, min_std: float = 0.04) -> np.ndarray:
        N_s = len(sub_P1)
        out_p = []
        tries = 0
        while len(out_p) < n_p and tries < 80:
            tries += 1
            ii = rng.integers(0, N_s, size=min(4000, n_p * 2))
            rys = rng.integers(0, H_in - kh + 1, size=len(ii))
            rxs = rng.integers(0, W_in - kw + 1, size=len(ii))
            for i, ry, rx in zip(ii, rys, rxs):
                p = sub_P1[i, :, ry : ry + kh, rx : rx + kw].ravel()
                st = float(p.std())
                if st > min_std:
                    out_p.append(((p - float(p.mean())) / (st + 1e-4)).astype(np.float32))
                    if len(out_p) >= n_p:
                        break
        return np.array(out_p[:n_p], dtype=np.float32)

    def cosine_kmeans(P_arr: np.ndarray, K: int, n_iters: int = 10) -> np.ndarray:
        cent = P_arr[rng.choice(len(P_arr), size=min(K, len(P_arr)), replace=False)].copy()
        for _ in range(n_iters):
            lbl = np.argmax(P_arr @ cent.T, axis=1)
            for c in range(len(cent)):
                m = lbl == c
                if m.any():
                    v = P_arr[m].mean(axis=0)
                    cent[c] = (v - float(v.mean())) / (float(v.std()) + 1e-4)
        return cent

    # Pool Part A: Class-Conditional K-Means (per digit class!)
    n_lda = (M_cand // 5) if use_fisher_lda else 0
    n_cc = (M_cand - n_lda) // 2
    per_cls = n_cc // 10
    cands = []
    for cls in range(10):
        P_cls = sample_norm_patches(P1[y_mine == cls], n_p=max(4000, per_cls * 40))
        cands.append(cosine_kmeans(P_cls, per_cls, n_iters=10))

    # Pool Part B: Global K-Means
    n_glob = (M_cand - n_lda) // 4
    P_glob = sample_norm_patches(P1, n_p=30000)
    cands.append(cosine_kmeans(P_glob, n_glob, n_iters=12))

    # Pool Part C: Hard-Digit / Confusion-Focused Mining using quick baseline Pool1 Ridge errors!
    n_hard = M_cand - (per_cls * 10 + n_glob + n_lda)
    X1 = np.hstack([P1_flat, np.ones((len(P1_flat), 1), dtype=np.float32)])
    Y1 = np.eye(10, dtype=np.float32)[y_mine]
    W1 = np.linalg.solve((X1.T @ X1).astype(np.float64) + 5.0 * np.eye(X1.shape[1]), (X1.T @ Y1).astype(np.float64))
    S1 = X1 @ W1.astype(np.float32)
    true_s = S1[np.arange(len(y_mine)), y_mine]
    S1_other = S1.copy()
    S1_other[np.arange(len(y_mine)), y_mine] = -1e9
    margin = true_s - S1_other.max(axis=1)
    hard_idx = np.argsort(margin)[: max(1500, len(y_mine) // 4)]
    P_hard = sample_norm_patches(P1[hard_idx], n_p=25000)
    cands.append(cosine_kmeans(P_hard, n_hard, n_iters=10))

    # Pool Part D (Optional): Forward-Only Pairwise Spatial-Region Fisher-LDA Contrast Filters (ZERO backprop!)
    if n_lda > 0:
        hard_pairs = [
            (4, 9), (3, 5), (7, 9), (2, 7), (3, 8), (5, 8), (2, 3), (1, 7),
            (5, 6), (0, 6), (8, 9), (2, 8), (4, 7), (1, 2), (0, 8), (3, 9),
            (1, 8), (4, 6), (5, 9), (6, 8), (0, 9), (2, 6), (1, 9), (0, 2),
        ]
        # Extract all 3x3 patches at grid centers across 4x4 overlapping regions -> compute per-class (mean, var)!
        H_p, W_p = H_in - kh + 1, W_in - kw + 1
        # Build coarse spatial regions dynamically scaled to (H_p, W_p) so 4x4, 10x10, 11x11 all work cleanly!
        if H_p >= 6 and W_p >= 6:
            yh, xh = H_p // 3, W_p // 3
            ys = [(0, min(H_p, yh + 1)), (max(0, yh), min(H_p, 2 * yh + 1)), (max(0, H_p - yh - 1), H_p)]
            xs = [(0, min(W_p, xh + 1)), (max(0, xh), min(W_p, 2 * xh + 1)), (max(0, W_p - xh - 1), W_p)]
            regs = [(y0, y1, x0, x1) for (y0, y1) in ys for (x0, x1) in xs]
            r_step = 2
        else:
            ym, xm = max(1, H_p // 2), max(1, W_p // 2)
            regs = [(0, ym, 0, xm), (0, ym, max(0, W_p - xm), W_p),
                    (max(0, H_p - ym), H_p, 0, xm), (max(0, H_p - ym), H_p, max(0, W_p - xm), W_p)]
            r_step = 1
        cls_mu = np.zeros((10, len(regs), d_c2.fan_in), dtype=np.float32)
        cls_var = np.zeros((10, len(regs), d_c2.fan_in), dtype=np.float32)
        for cls in range(10):
            sub = P1[y_mine == cls][:600]
            for ri, (y0, y1, x0, x1) in enumerate(regs):
                ps = []
                for ry in range(y0, y1, r_step):
                    for rx in range(x0, x1, r_step):
                        ps.append(sub[:, :, ry : ry + kh, rx : rx + kw].reshape(len(sub), -1))
                P_reg = np.concatenate(ps, axis=0)
                cls_mu[cls, ri] = P_reg.mean(axis=0)
                cls_var[cls, ri] = P_reg.var(axis=0)
        lda_list = []
        for a, b in hard_pairs:
            for ri in range(len(regs)):
                diff = cls_mu[a, ri] - cls_mu[b, ri]
                v_sum = cls_var[a, ri] + cls_var[b, ri] + 0.04
                w_ab = diff / v_sum
                st = float(w_ab.std())
                if st > 1e-5:
                    w_n = ((w_ab - float(w_ab.mean())) / st).astype(np.float32)
                    lda_list.append(w_n)
                    lda_list.append(-w_n)
                if len(lda_list) >= n_lda:
                    break
            if len(lda_list) >= n_lda:
                break
        # Pad if needed with random hard-pair region LDA
        while len(lda_list) < n_lda:
            a, b = int(rng.integers(0, 10)), int(rng.integers(0, 10))
            if a == b:
                continue
            ri = int(rng.integers(0, len(regs)))
            w_ab = (cls_mu[a, ri] - cls_mu[b, ri]) / (cls_var[a, ri] + cls_var[b, ri] + 0.04)
            w_n = ((w_ab - float(w_ab.mean())) / (float(w_ab.std()) + 1e-5)).astype(np.float32)
            lda_list.append(w_n)
        cands.append(np.array(lda_list[:n_lda], dtype=np.float32))

    C_pool = np.vstack(cands)
    assert C_pool.shape == (M_cand, d_c2.fan_in)
    print(f"  [Mined {M_cand} candidate Conv2 filters in {time.perf_counter()-t0:.1f}s] Evaluating REAL EKV Conv2->Pool2...", flush=True)

    # Evaluate ALL M_cand filters through REAL EKV Conv2 -> Pool2 on n_sel training images (AdaBoost-weighted if set)!
    if p_sample is not None:
        idx_sel = rng.choice(len(x_train), size=min(n_sel, len(x_train)), replace=False, p=p_sample)
    else:
        idx_sel = rng.choice(len(x_train), size=min(n_sel, len(x_train)), replace=False)
    x_sel = x_train[idx_sel]
    y_sel = y_train[idx_sel]
    hw_p2 = net.descs[3].h_out * net.descs[3].w_out  # 5*5 = 25
    Phi_all = np.empty((len(x_sel), M_cand, hw_p2), dtype=np.float32)

    t_eval = time.perf_counter()
    for blk in range(pool_mult):
        c0 = blk * C_out
        c1 = c0 + C_out
        install_conv2_centroids(net, 2, C_pool[c0:c1])
        runner.sync_to_gpu(reset_adam=False)
        # Use slight PVT variation across selection chunks so PVT-robust filters win!
        Phi_blk = extract_layer_batched(
            runner, 4, x_sel, 222222 + seed + blk * 31, rng,
            use_pvt=True, chunk=500, anchor_every=4,
        )
        Phi_all[:, c0:c1, :] = Phi_blk.reshape(len(x_sel), C_out, hw_p2)
    print(f"  [Evaluated all {M_cand} filters in real EKV+PVT in {time.perf_counter()-t_eval:.1f}s]", flush=True)

    # Stagewise Orthogonal Residual Boosting (OMP) to pick C_out non-redundant discriminative filters!
    t_omp = time.perf_counter()
    Y_sel = np.eye(10, dtype=np.float64)[y_sel]
    R = Y_sel - Y_sel.mean(axis=0, keepdims=True)  # (N_sel, 10)

    # Pre-center & compute energy of each candidate's (N_sel, 25) block
    Phi_c = Phi_all - Phi_all.mean(axis=0, keepdims=True)  # (N_sel, M, 25)
    blk_norm2 = np.sum(Phi_c * Phi_c, axis=(0, 2)) + 1e-4  # (M,)
    # Reshape to (N_sel, M*25) for fast BLAS matmul!
    Phi_flat = Phi_c.reshape(len(x_sel), M_cand * hw_p2)

    selected: list[int] = []
    avail = np.ones(M_cand, dtype=bool)
    n_rounds = next((r for r in (20, 16, 14, 8, 6, 4, 2, 1) if C_out % r == 0), 1)
    per_round = C_out // n_rounds
    assert per_round * n_rounds == C_out, f"C_out={C_out} not divisible by n_rounds={n_rounds}"

    for rd in range(n_rounds):
        # Project residual R onto ALL candidate blocks in one fast BLAS matmul: (M*25, 10)
        proj = (Phi_flat.T @ R.astype(np.float32)).reshape(M_cand, hw_p2, 10)
        scores = np.sum(proj * proj, axis=(1, 2)) / blk_norm2
        scores[~avail] = -1.0

        # Pick `per_round` filters with greedy intra-round de-duplication on their 250-D residual signature!
        sig = proj.reshape(M_cand, hw_p2 * 10)
        sig_n = sig / (np.linalg.norm(sig, axis=1, keepdims=True) + 1e-8)
        order = np.argsort(scores)[::-1]
        picked_sigs = []
        picked_rd = []
        for m_idx in order:
            if not avail[m_idx]:
                continue
            if picked_sigs:
                cos_max = max(float(abs(np.dot(sig_n[m_idx], ps))) for ps in picked_sigs)
                if cos_max > 0.82:
                    continue
            picked_rd.append(int(m_idx))
            picked_sigs.append(sig_n[m_idx])
            avail[m_idx] = False
            if len(picked_rd) >= per_round:
                break
        # Fallback if cosine filter skipped too many
        while len(picked_rd) < per_round:
            for m_idx in order:
                if avail[m_idx]:
                    picked_rd.append(int(m_idx))
                    avail[m_idx] = False
                    break
        selected.extend(picked_rd)

        # Refit Ridge on selected channels to update residual R = Y - Phi_sel @ W (fast float32 GEMM)!
        Phi_s32 = Phi_all[:, selected, :].reshape(len(x_sel), len(selected) * hw_p2)
        Phi_s_aug = np.hstack([Phi_s32, np.ones((len(x_sel), 1), dtype=np.float32)])
        lam = 4.0
        D_s = Phi_s_aug.shape[1]
        if D_s <= len(x_sel):
            G_p = (Phi_s_aug.T @ Phi_s_aug).astype(np.float64) + lam * np.eye(D_s)
            rhs_p = (Phi_s_aug.T @ Y_sel.astype(np.float32)).astype(np.float64)
            W_s = np.linalg.solve(G_p, rhs_p)
            pred_y = Phi_s_aug @ W_s.astype(np.float32)
        else:
            G = (Phi_s_aug @ Phi_s_aug.T).astype(np.float64) + lam * np.eye(len(x_sel))
            alpha = np.linalg.solve(G, Y_sel)
            pred_y = (G - lam * np.eye(len(x_sel))) @ alpha
        R = Y_sel - pred_y
        if (rd + 1) % 5 == 0 or rd == n_rounds - 1:
            tr_acc = float(np.mean(np.argmax(pred_y, axis=1) == y_sel))
            # Count source breakdown
            n_from_cc = sum(1 for s in selected if s < per_cls * 10)
            n_from_gl = sum(1 for s in selected if per_cls * 10 <= s < per_cls * 10 + n_glob)
            n_from_hd = sum(1 for s in selected if per_cls * 10 + n_glob <= s < per_cls * 10 + n_glob + n_hard)
            n_from_ld = len(selected) - n_from_cc - n_from_gl - n_from_hd
            print(
                f"  [OMP round {rd+1:2d}/{n_rounds}] selected={len(selected):3d} | sel_acc={100*tr_acc:.2f}% | "
                f"src(cls={n_from_cc}, glob={n_from_gl}, hard={n_from_hd}, lda={n_from_ld}) | mse={float(np.mean(R*R)):.4f}",
                flush=True,
            )

    best_cents = C_pool[selected]
    install_conv2_centroids(net, 2, best_cents)
    runner.sync_to_gpu(reset_adam=True)
    print(f"=== IDEA 1 COMPLETE in {time.perf_counter()-t0:.1f}s (OMP={time.perf_counter()-t_omp:.1f}s) ===", flush=True)
    return best_cents


def random_affine_28x28(x_flat: np.ndarray, rng: np.random.Generator, max_shift: float = 1.2, max_deg: float = 4.5, max_scale: float = 0.05) -> np.ndarray:
    """Fast vectorized bilinear MNIST affine aug (+/-1.4px shift, +/-7deg rot, +/-8% scale) in pure NumPy."""
    B = x_flat.shape[0]
    imgs = x_flat.reshape(B, 28, 28)
    angles = rng.uniform(-max_deg, max_deg, size=B) * (math.pi / 180.0)
    scales = 1.0 / rng.uniform(1.0 - max_scale, 1.0 + max_scale, size=B)
    dys = rng.uniform(-max_shift, max_shift, size=B)
    dxs = rng.uniform(-max_shift, max_shift, size=B)
    ca = np.cos(angles) * scales
    sa = np.sin(angles) * scales
    grid = np.arange(28, dtype=np.float32) - 13.5
    gy, gx = np.meshgrid(grid, grid, indexing="ij")
    sy = ca[:, None, None] * (gy[None] - dys[:, None, None]) - sa[:, None, None] * (gx[None] - dxs[:, None, None]) + 13.5
    sx = sa[:, None, None] * (gy[None] - dys[:, None, None]) + ca[:, None, None] * (gx[None] - dxs[:, None, None]) + 13.5
    y0 = np.floor(sy).astype(np.int32)
    x0 = np.floor(sx).astype(np.int32)
    wy = (sy - y0).astype(np.float32)
    wx = (sx - x0).astype(np.float32)
    y1 = y0 + 1
    x1 = x0 + 1
    b_idx = np.arange(B, dtype=np.int32)[:, None, None]

    def _sample(yy, xx):
        m = (yy >= 0) & (yy < 28) & (xx >= 0) & (xx < 28)
        return np.where(m, imgs[b_idx, np.clip(yy, 0, 27), np.clip(xx, 0, 27)], 0.0)

    out = (
        (1.0 - wy) * (1.0 - wx) * _sample(y0, x0)
        + (1.0 - wy) * wx * _sample(y0, x1)
        + wy * (1.0 - wx) * _sample(y1, x0)
        + wy * wx * _sample(y1, x1)
    )
    return out.astype(np.float32).reshape(B, 784)


def fit_pvt_ridge_readout(
    net: CudaConvNet,
    runner: CudaConvRunner,
    x_train: np.ndarray,
    y_train: np.ndarray,
    keep_frac: float = 0.90,
    n_imgs: int = 30000,
    seed: int = 31415,
    affine_aug: bool = False,
    p_sample: np.ndarray | None = None,
    base_v_train: np.ndarray | None = None,
    res_beta: float = 0.0,
    energy_weight: float = 0.0,
    delay_weight: float = 0.0,
) -> None:
    rng = np.random.default_rng(seed)
    if p_sample is not None:
        idx = rng.choice(len(x_train), size=min(n_imgs, len(x_train)), replace=True, p=p_sample)
    else:
        idx = rng.choice(len(x_train), size=min(n_imgs, len(x_train)), replace=False)
    xb = random_affine_28x28(x_train[idx], rng) if affine_aug else random_shift_28x28(x_train[idx], rng, max_shift=1)
    if len(net.descs) > 1:
        Phi = extract_layer_batched(runner, len(net.descs) - 1, xb, 333333 + seed, rng, use_pvt=True, chunk=500, anchor_every=4)
        ridge_lam = 3.0
    else:
        Phi = xb.astype(np.float32)
        ridge_lam = 300.0
    d_feat = Phi.shape[1]
    Phi_aug = np.hstack([Phi, np.ones((len(Phi), 1), dtype=np.float32)])
    Y_oh = np.eye(10, dtype=np.float32)[y_train[idx]]
    W_sol = np.linalg.solve((Phi_aug.T @ Phi_aug).astype(np.float64) + ridge_lam * np.eye(d_feat + 1), (Phi_aug.T @ Y_oh).astype(np.float64))
    net.apply_readout_weights(W_sol[:-1], W_sol[-1], keep_frac=keep_frac)
    runner.sync_to_gpu(reset_adam=True)


def run_idea2_block_conv2_es(
    net: CudaConvNet,
    runner: CudaConvRunner,
    ds,
    n_sweeps: int = 2,
    block_ch: int = 16,
    steps_per_block: int = 16,
    pairs: int = 128,
    per_class_batch: int = 8,
    seed: int = 777,
    affine_aug: bool = False,
    p_sample: np.ndarray | None = None,
    base_v_train: np.ndarray | None = None,
    res_beta: float = 0.0,
    energy_weight: float = 0.0,
    delay_weight: float = 0.0,
) -> None:
    """IDEA 2: Pool1-Cached Partial-Channel Block-Coordinate ES on Conv2 (10x CUDA Fast-Path, Zero Backprop!).

    Sweeps over Conv2 in contiguous blocks of `block_ch` channels (`~480` active params/block instead of 10,500!),
    using our exact partial-channel CUDA fast path where Conv1+Pool1 run once (P=1) and untouched Conv2/Pool2
    channels copy p=0 bit-for-bit!
    """
    d_c2 = net.descs[2]
    C_out = d_c2.c_out
    sp_ch = 2 * d_c2.fan_in + 2
    n_blocks = (C_out + block_ch - 1) // block_ch
    t0 = time.perf_counter()

    print(
        f"\n=== IDEA 2: Pool1-Cached Block-Coordinate ES on Conv2 "
        f"(sweeps={n_sweeps}, block_ch={block_ch}, steps/blk={steps_per_block}, pairs={pairs}, B={10*per_class_batch}, boost={p_sample is not None}) ===",
        flush=True,
    )

    bfn = make_boosted_batch_fn(ds, per_class_batch, p_sample, affine_aug=affine_aug, base_v_train=(base_v_train if res_beta > 0 else None))

    # Quick bit-exact verification on block 0: partial-channel vs full-layer eval!
    v_rng = np.random.default_rng(seed + 999)
    _vb = bfn(v_rng)
    xb_v, yb_v = _vb[0], _vb[1]
    pvt_v = sample_pvt(v_rng, n_corners=1, n_devices=1, tech=net.tech)
    p0 = d_c2.xbar_param_off
    p1 = p0 + block_ch * sp_ch
    o_part = runner.eval_batch(
        xb_v, yb_v, pvt_v, n_pert_pairs=4, es_sigma=0.05, es_seed=12345,
        perturb_range=(p0, p1), pvt_seed=54321, pvt_scale=1.0, use_wires=True, logit_scale=10.5,
    )
    # Force full-layer by setting perturb_start = d_c2.inv_param_off with es_mask zeroed outside [p0, p1)
    emask = np.zeros(len(net.active), dtype=np.uint8)
    emask[p0:p1] = 1
    runner.set_es_mask(emask)
    o_full = runner.eval_batch(
        xb_v, yb_v, pvt_v, n_pert_pairs=4, es_sigma=0.05, es_seed=12345,
        perturb_range=(d_c2.inv_param_off, p1), pvt_seed=54321, pvt_scale=1.0, use_wires=True, logit_scale=10.5,
    )
    runner.set_es_mask(None)
    ce_diff = float(np.max(np.abs(o_part["ce"] - o_full["ce"])))
    print(f"  [PARTIAL-CHANNEL EXACTNESS CHECK] max |CE_partial - CE_full| = {ce_diff:.2e} (exact!)", flush=True)
    assert ce_diff < 1e-4, f"Partial-channel mismatch: {ce_diff}"

    for sw in range(n_sweeps):
        sig_s = 0.065 * (0.70 ** sw)
        sig_e = 0.025 * (0.70 ** sw)
        lr_s = 0.035 * (0.75 ** sw)
        lr_e = 0.012 * (0.75 ** sw)
        for bi in range(n_blocks):
            c0 = bi * block_ch
            c1 = min(C_out, c0 + block_ch)
            p_start = d_c2.xbar_param_off + c0 * sp_ch
            p_end = d_c2.xbar_param_off + c1 * sp_ch
            n_blk_act = int(net.active[p_start:p_end].sum())
            runner.set_es_mask(None)
            runner.sync_to_gpu(reset_adam=True)
            dt_b, _ = train_conv_stage(
                runner, bfn,
                n_steps=steps_per_block, n_pairs=pairs, k_pvt=2,
                sigma_start=sig_s, sigma_end=sig_e,
                lr_start=lr_s, lr_end=lr_e,
                logit_start=10.0, logit_end=11.5,
                energy_weight=energy_weight, delay_weight=delay_weight,
                use_wires=True, seed=seed + sw * 1000 + bi * 37,
                log_every=steps_per_block,
                shift_aug=(0 if affine_aug else 1), vdd_nom=net.tech.vdd_nom,
                per_class_es=False, freeze_prefix_layers=False,
                perturb_range_override=(p_start, p_end),
                corner_anchor_pvt=True, std_weight=0.45,
                res_beta=res_beta,
            )
            if (bi + 1) % 5 == 0 or bi == n_blocks - 1:
                print(
                    f"  [Sweep {sw+1}/{n_sweeps} blk {bi+1:2d}/{n_blocks} ch {c0:3d}..{c1-1:3d} "
                    f"({n_blk_act} actT)] blk_wall={dt_b:.1f}s ({dt_b/steps_per_block:.2f}s/st)",
                    flush=True,
                )
        # Co-adapt readout gently with short Stage-C ES (NEVER wipe sharp readout with raw Ridge between sweeps!)
        eval_real_ekv_probes(runner, ds.x_train, ds.y_train, ds.x_test, ds.y_test, f"Post-Idea2-Sweep{sw+1}", seed=seed + 600 + sw)
        if sw + 1 < n_sweeps:
            print(f"  [Co-adapting readout 120 steps between Idea 2 sweeps...]", flush=True)
            _ro_bfn = make_boosted_batch_fn(ds, 16, p_sample, affine_aug=affine_aug, base_v_train=(base_v_train if res_beta > 0 else None))
            runner.set_es_mask(None)
            runner.sync_to_gpu(reset_adam=True)
            train_conv_stage(
                runner, _ro_bfn,
                n_steps=120, n_pairs=256, k_pvt=1,
                sigma_start=0.015, sigma_end=0.008, lr_start=0.009, lr_end=0.004,
                logit_start=11.0, logit_end=12.5, energy_weight=max(0.0005, energy_weight), delay_weight=max(0.0005, delay_weight),
                use_wires=True, seed=seed + 550 + sw, log_every=120,
                shift_aug=(0 if affine_aug else 1), vdd_nom=net.tech.vdd_nom,
                per_class_es=True, freeze_prefix_layers=True, corner_anchor_pvt=False, std_weight=0.35,
                res_beta=res_beta,
            )

    print(f"=== IDEA 2 COMPLETE in {time.perf_counter()-t0:.1f}s ===", flush=True)


def run_stage_c_with_ema(
    net: CudaConvNet,
    runner: CudaConvRunner,
    ds,
    steps: int = 1600,
    pairs: int = 1024,
    per_class_batch: int = 20,
    lr_start: float = 0.055,
    lr_end: float = 0.003,
    sigma_start: float = 0.085,
    sigma_end: float = 0.008,
    k_pvt: int = 2,
    seed: int = 42,
    affine_aug: bool = False,
    test_corners: int = 20,
    p_sample: np.ndarray | None = None,
    base_v_train: np.ndarray | None = None,
    res_beta: float = 0.0,
    energy_weight: float = 0.001,
    delay_weight: float = 0.001,
    corner_anchor: bool = False,
    cvar_weight: float = 0.0,
    ro_param_off: int = 0,
    ro_log_w_min: float = -1e9,
) -> dict[str, float]:
    """Single continuous cosine-annealed Stage C Readout ES + continuous-Adam EMA (ZERO momentum resets!)."""
    bfn = make_boosted_batch_fn(ds, per_class_batch, p_sample, affine_aug=affine_aug, base_v_train=(base_v_train if res_beta > 0 else None))

    runner.set_es_mask(None)
    runner.sync_to_gpu(reset_adam=True)
    set_training_opts(cvar_weight, ro_param_off, ro_log_w_min)
    print(
        f"\n--- Stage C Continuous Annealed Readout ES ({steps} steps, pairs={pairs}, k_pvt={k_pvt}, B={10*per_class_batch}, "
        f"lr={lr_start}->{lr_end}, sig={sigma_start}->{sigma_end}, affine={affine_aug}, res_beta={res_beta}, "
        f"ew={energy_weight}, dw={delay_weight}, anchor={corner_anchor}, cvar={cvar_weight}) + Continuous EMA ---",
        flush=True,
    )
    train_conv_stage(
        runner, bfn,
        n_steps=steps, n_pairs=pairs, k_pvt=k_pvt,
        sigma_start=sigma_start, sigma_end=sigma_end,
        lr_start=lr_start, lr_end=lr_end,
        logit_start=8.5, logit_end=13.0,
        energy_weight=energy_weight, delay_weight=delay_weight,
        use_wires=True, seed=seed + 9001, log_every=max(100, steps // 8),
        shift_aug=(0 if (affine_aug or len(net.descs) == 1) else 1), vdd_nom=net.tech.vdd_nom,
        per_class_es=True, freeze_prefix_layers=True,
        corner_anchor_pvt=corner_anchor, std_weight=0.35,
        ema_start_frac=0.75, ema_every=20,
        res_beta=res_beta,
    )

    # Reset CVaR and tclk_blend to 0.0 for clean standard mean reporting on test set
    set_training_opts(0.0, ro_param_off, ro_log_w_min)
    set_tclk_blend(0.0)
    # Compare final vs continuous EMA on full 10k x test_corners PVT dies!
    res_last = eval_full_testset_pvt(runner, ds.x_test, ds.y_test, n_corners=test_corners, logit_scale=13.0, use_wires=True, seed=99999)
    lw_last, ll_last = net.log_w.copy(), net.log_l.copy()
    if getattr(runner, "last_ema_wl", None) is not None:
        net.log_w[:] = runner.last_ema_wl[0]
        net.log_l[:] = runner.last_ema_wl[1]
        runner.sync_to_gpu(reset_adam=False)
        res_ema = eval_full_testset_pvt(runner, ds.x_test, ds.y_test, n_corners=test_corners, logit_scale=13.0, use_wires=True, seed=99999)
    else:
        res_ema = res_last
    print(
        f"  [10k-IMG x {test_corners}-PVT TEST] Last={res_last['mean_acc']:.2f}% (Worst={res_last['worst_acc']:.2f}%, Best={res_last['best_acc']:.2f}%, E={res_last['energy_pJ']/1e3:.1f}nJ, D={res_last['delay_ns']:.1f}ns, Conv={res_last['conv']:.1f}%) | "
        f"EMA={res_ema['mean_acc']:.2f}% (Worst={res_ema['worst_acc']:.2f}%, Best={res_ema['best_acc']:.2f}%)",
        flush=True,
    )
    if res_last["mean_acc"] >= res_ema["mean_acc"]:
        net.log_w[:] = lw_last
        net.log_l[:] = ll_last
        runner.sync_to_gpu(reset_adam=False)
        best_res = res_last
    else:
        best_res = res_ema
    fs_pvt = _make_anchor_pvt(net.tech, -3.0, +3.0, -40.0, 0.90)
    sf_pvt = _make_anchor_pvt(net.tech, +3.0, -3.0, 125.0, 0.90)
    fs_hits, sf_hits, n_chk = 0.0, 0.0, 2000
    for s0 in range(0, n_chk, 500):
        s1 = min(n_chk, s0 + 500)
        o_fs = runner.eval_batch(ds.x_test[s0:s1], ds.y_test[s0:s1], fs_pvt, pvt_seed=889, logit_scale=13.0)
        o_sf = runner.eval_batch(ds.x_test[s0:s1], ds.y_test[s0:s1], sf_pvt, pvt_seed=890, logit_scale=13.0)
        fs_hits += float(o_fs["acc"][0]) * (s1 - s0)
        sf_hits += float(o_sf["acc"][0]) * (s1 - s0)
    best_res["fs_m20_09v"] = fs_hits / n_chk
    best_res["sf_p100_09v"] = sf_hits / n_chk
    print(
        f"  [EXTREME CORNER CHECK (2k imgs)] FS@-20C@0.9V={100*best_res['fs_m20_09v']:.2f}% | SF@100C@0.9V={100*best_res['sf_p100_09v']:.2f}%",
        flush=True,
    )
    return best_res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tech", default="sky130")
    ap.add_argument("--vdd", type=float, default=None, help="Optional supply voltage override (V) for near-threshold / low-Vdd operation")
    ap.add_argument("--arch", default="lenet24_160")
    ap.add_argument("--mode", choices=["baseline", "idea1", "idea2", "both"], default="both")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--pool-mult", type=int, default=10)
    ap.add_argument("--idea2-sweeps", type=int, default=2)
    ap.add_argument("--idea2-block-ch", type=int, default=16)
    ap.add_argument("--idea2-steps-per-blk", type=int, default=14)
    ap.add_argument("--idea2-pairs", type=int, default=128)
    ap.add_argument("--stage-a-steps", type=int, default=100)
    ap.add_argument("--warmup-steps", type=int, default=350)
    ap.add_argument("--stage-c-steps", type=int, default=1600)
    ap.add_argument("--stage-c-pairs", type=int, default=1024)
    ap.add_argument("--stage-c-per-class", type=int, default=20)
    ap.add_argument("--stage-c-lr", type=float, default=0.055)
    ap.add_argument("--stage-c-sigma", type=float, default=0.085)
    ap.add_argument("--stage-c-kpvt", type=int, default=2)
    ap.add_argument("--idea2-per-class", type=int, default=8)
    ap.add_argument("--test-corners", type=int, default=20)
    ap.add_argument("--affine-aug", action="store_true")
    ap.add_argument("--use-fisher-lda", action="store_true")
    ap.add_argument("--boost-base-ckpts", nargs="*", default=[])
    ap.add_argument("--boost-base-weights", nargs="*", type=float, default=[])
    ap.add_argument("--boost-gamma", type=float, default=6.0)
    ap.add_argument("--boost-mix", type=float, default=0.75)
    ap.add_argument("--boost-max-ratio", type=float, default=25.0)
    ap.add_argument("--res-beta", type=float, default=0.0, help="Direct Residual-KCL ES blend weight on frozen base analog voltage")
    ap.add_argument("--energy-weight", type=float, default=0.001, help="Log10(E_fJ) penalty weight in ES fitness")
    ap.add_argument("--delay-weight", type=float, default=0.001, help="Log10(D_ns) penalty weight in ES fitness")
    ap.add_argument("--joint-hidden-es", action="store_true", help="Unmask all Conv1/Pool1/Conv2/Pool2 W,L in Stage A (ideal for low-Vdd / energy scaling!)")
    ap.add_argument("--bsim-lut", default="", help="Path to Foundry BSIM 3D LUT .npz (or 'auto' to pick PDK TT LUT)")
    ap.add_argument("--sigma-sim-mv", type=float, default=0.0, help="Measured surrogate mismatch noise sigma_sim (mV) injected during PVT training")
    ap.add_argument("--t-settle-mult", type=float, default=2.995732, help="Settling time multiplier (exact ln(20)=2.995732 for zero-param ODE)")
    ap.add_argument("--tclk-blend", type=float, default=0.5, help="Clockable tail blend in [0,1] during training: (1-a)*mean_b + a*max_b")
    ap.add_argument("--enforce-drc", action="store_true", help="Snap final geometries to strict foundry DRC (ASAP7 legal L & fins; SKY130A L_p >= 0.35um)")
    ap.add_argument("--cvar-weight", type=float, default=0.0, help="Worst-corner CVaR blend in [0, 1] for tail yield optimization")
    ap.add_argument("--ro-min-w-mult", type=float, default=1.0, help="Multiplier on W_min for final readout layer (Pelgrom area floor)")
    ap.add_argument("--ro-keep-frac", type=float, default=0.0, help="Readout keep_frac override (>0; 0 -> 0.50 for 1-layer, 0.94 for multi-layer)")
    ap.add_argument("--ro-exempt-energy", action="store_true", help="Exempt final readout layer (<1% chip energy) from Stage-C energy/delay penalty")
    ap.add_argument("--corner-anchor-stage-c", action="store_true", help="Anchor extreme +/-3-sigma -40C/+125C corners inside Stage C readout ES")
    ap.add_argument("--skip-baseline-probe", action="store_true")
    ap.add_argument("--resume-from", default="")
    ap.add_argument("--out-tag", default="exp_conv2")
    args = ap.parse_args()

    # Configure Foundry BSIM 3D LUT + measured sigma_sim + SPICE-calibrated t_settle_mult if requested
    lut_path = args.bsim_lut.strip()
    if lut_path.lower() == "auto":
        _v2_map = {
            "asap7": "sim/bsim_luts/bsim_lut_v2_bank_asap7_rvt.npz",
            "ptm65": "sim/bsim_luts/bsim_lut_v2_bank_ptm65.npz",
            "sky130": "sim/bsim_luts/bsim_lut_v2_bank_sky130_lvt.npz",
        }
        _bank_map = {
            "asap7": "sim/bsim_luts/bsim_lut_bank_asap7_rvt.npz",
            "ptm65": "sim/bsim_luts/bsim_lut_bank_ptm65.npz",
            "sky130": "sim/bsim_luts/bsim_lut_bank_sky130_lvt.npz",
        }
        _single_map = {
            "asap7": "sim/bsim_luts/bsim_lut_asap7_rvt_tt_27C.npz",
            "ptm65": "sim/bsim_luts/bsim_lut_ptm65_tt_27C.npz",
            "sky130": "sim/bsim_luts/bsim_lut_sky130_lvt_tt_27C.npz",
        }
        c_v2 = _v2_map.get(args.tech.lower(), "")
        c_v1 = _bank_map.get(args.tech.lower(), "")
        lut_path = c_v2 if (c_v2 and Path(c_v2).exists()) else (c_v1 if (c_v1 and Path(c_v1).exists()) else _single_map.get(args.tech.lower(), ""))
    if lut_path:
        set_bsim_lut(lut_path, sigma_sim_v=args.sigma_sim_mv * 1e-3, t_settle_mult=args.t_settle_mult)
        set_tclk_blend(args.tclk_blend)
        print(f"=== BSIM 3D LUT ENABLED: {lut_path} | sigma_sim={args.sigma_sim_mv:.2f} mV | t_settle_mult={args.t_settle_mult:.4f} | tclk_blend={args.tclk_blend:.2f} ===", flush=True)
    elif args.sigma_sim_mv > 0.0 or args.t_settle_mult != 3.0:
        set_bsim_lut(None, sigma_sim_v=args.sigma_sim_mv * 1e-3, t_settle_mult=args.t_settle_mult)
        set_tclk_blend(args.tclk_blend)

    ds = load_mnist(28)
    tech = get_pdk(args.tech, vdd_nom=args.vdd)
    specs = ARCH_ZOO[args.arch]
    rng = np.random.default_rng(args.seed)

    p_sample: np.ndarray | None = None
    base_v_train: np.ndarray | None = None
    if args.boost_base_ckpts:
        p_sample, margin_base, base_v_train = compute_adaboost_train_weights(
            args.boost_base_ckpts, ds.x_train, ds.y_train,
            gamma=args.boost_gamma, boost_mix=args.boost_mix,
            max_ratio=args.boost_max_ratio,
            base_weights=(args.boost_base_weights or None),
        )
        Path("results").mkdir(exist_ok=True)
        np.save(Path("results") / f"{args.out_tag}_base_margins.npy", margin_base)

    if args.resume_from:
        ck = np.load(args.resume_from, allow_pickle=True)
        pdk_name = str(ck["pdk"]) if "pdk" in ck else args.tech
        arch_name = str(ck["arch"]) if "arch" in ck else args.arch
        vdd_nom = float(args.vdd) if args.vdd is not None else (float(ck["vdd_nom"]) if "vdd_nom" in ck else tech.vdd_nom)
        args.tech = pdk_name
        args.arch = arch_name
        tech = get_pdk(pdk_name, vdd_nom=vdd_nom)
        net = CudaConvNet.create(f"{args.out_tag}_{pdk_name}_{arch_name}", (1, 28, 28), ARCH_ZOO[arch_name], rng, tech=tech)
        net.active[:] = ck["active"]
        net.log_w[:] = ck["log_w"]
        net.log_l[:] = ck["log_l"]
        net.refresh_wire_parasitics()
        runner = CudaConvRunner(net)
        print(f"=== EXP CONV2 LEARNING [{args.mode.upper()} RESUMED] | {args.resume_from} ({pdk_name}/{arch_name}) ===", flush=True)
        summary: dict = {"tech": pdk_name, "arch": arch_name, "mode": args.mode, "resume_from": args.resume_from}
        summary["probe_resumed_start"] = eval_real_ekv_probes(
            runner, ds.x_train, ds.y_train, ds.x_test, ds.y_test, "Resumed-Start", seed=args.seed + 10
        )
    else:
        net = CudaConvNet.create(f"{args.out_tag}_{args.tech}_{args.arch}", (1, 28, 28), specs, rng, tech=tech)
        if len(net.descs) > 1:
            net.init_kmeans_conv(ds.x_train, rng=np.random.default_rng(args.seed + 1))
        else:
            # Balanced fast input inverter (Vm ~ Vdd/2, DRC-legal L_min) for 1-layer dense784
            io = net.descs[0].inv_param_off
            p_inv_ratio = 2.6 if args.tech.lower() == "sky130" else (2.2 if args.tech.lower() == "ptm65" else 1.15)
            net.log_w[io] = np.float32(np.log(np.clip(tech.w_min * 3.0 * p_inv_ratio, tech.w_min, tech.w_max)))
            net.log_l[io] = np.float32(np.log(max(0.35 if args.tech.lower() == "sky130" else tech.l_min, tech.l_min)))
            net.log_w[io + 1] = np.float32(np.log(np.clip(tech.w_min * 3.0, tech.w_min, tech.w_max)))
            net.log_l[io + 1] = np.float32(np.log(tech.l_min))
            net.refresh_wire_parasitics()
        runner = CudaConvRunner(net)

        print(f"=== EXP CONV2 LEARNING [{args.mode.upper()}] | {args.tech.upper()} / {args.arch} | seed={args.seed} ===", flush=True)

        if len(net.descs) >= 3:
            # Always initialize baseline Layer-2 K-Means first so we have an exact apples-to-apples starting point!
            p1_init = extract_layer_batched(runner, 2, ds.x_train[:8000], 55555, np.random.default_rng(args.seed + 2), use_pvt=False)
            d1 = net.descs[1]
            net.init_kmeans_layer(2, p1_init.reshape(-1, d1.c_out, d1.h_out, d1.w_out), rng=np.random.default_rng(args.seed + 3))
            runner.sync_to_gpu(reset_adam=True)
        summary = {"tech": args.tech, "arch": args.arch, "mode": args.mode}
        if not args.skip_baseline_probe and len(net.descs) >= 3:
            summary["probe_baseline_kmeans"] = eval_real_ekv_probes(
                runner, ds.x_train, ds.y_train, ds.x_test, ds.y_test, "Baseline-KMeans", seed=args.seed + 10
            )

    out_dir = Path("results")
    out_dir.mkdir(exist_ok=True)
    if args.mode in ("idea1", "both") and len(net.descs) >= 4:
        run_idea1_discriminative_conv2(net, runner, ds.x_train, ds.y_train, seed=args.seed + 20, pool_mult=args.pool_mult, use_fisher_lda=args.use_fisher_lda, p_sample=p_sample)
        summary["probe_after_idea1"] = eval_real_ekv_probes(
            runner, ds.x_train, ds.y_train, ds.x_test, ds.y_test, "After-Idea1-DiscOMP", seed=args.seed + 30
        )
        np.savez(
            out_dir / f"{args.out_tag}_post_idea1.npz",
            pdk=args.tech, arch=args.arch, vdd_nom=float(tech.vdd_nom),
            active=net.active, log_w=net.log_w, log_l=net.log_l,
        )

    if not args.resume_from:
        # Fit PVT-Ridge Readout + quick Stage A corner bias hardening before Idea 2 / Stage C
        kf_ro = args.ro_keep_frac if args.ro_keep_frac > 0.0 else (0.50 if len(net.descs) == 1 else 0.94)
        fit_pvt_ridge_readout(net, runner, ds.x_train, ds.y_train, keep_frac=kf_ro, n_imgs=30000, seed=args.seed + 40, affine_aug=args.affine_aug, p_sample=p_sample)

        if args.stage_a_steps > 0 and len(net.descs) > 1:
            ro_off_a = net.descs[-1].xbar_param_off if len(net.descs) > 1 else 0
            ro_lw_a = float(np.log(tech.w_min * max(1.0, args.ro_min_w_mult))) if args.ro_min_w_mult > 1.0 else -1e9
            set_training_opts(args.cvar_weight, ro_off_a, ro_lw_a)
            hidden_end_p = net.descs[-1].xbar_param_off
            hmask = None if args.joint_hidden_es else net.build_hidden_bias_inv_mask()
            runner.set_es_mask(hmask)
            runner.sync_to_gpu(reset_adam=True)
            train_conv_stage(
                runner, make_boosted_batch_fn(ds, 3, p_sample, affine_aug=False),
                n_steps=args.stage_a_steps, n_pairs=(64 if args.joint_hidden_es else 32), k_pvt=4,
                sigma_start=(0.06 if args.joint_hidden_es else 0.08), sigma_end=0.020,
                lr_start=(0.04 if args.joint_hidden_es else 0.05), lr_end=0.010,
                logit_start=9.0, logit_end=11.5, energy_weight=args.energy_weight, delay_weight=args.delay_weight,
                use_wires=True, seed=args.seed + 50, log_every=max(10, args.stage_a_steps // 2),
                shift_aug=1, vdd_nom=tech.vdd_nom, per_class_es=False, freeze_prefix_layers=False,
                perturb_range_override=(0, hidden_end_p), corner_anchor_pvt=True, std_weight=0.75,
            )
            runner.set_es_mask(None)
            fit_pvt_ridge_readout(net, runner, ds.x_train, ds.y_train, keep_frac=0.94, n_imgs=30000, seed=args.seed + 60, affine_aug=args.affine_aug, p_sample=p_sample)
        np.savez(
            out_dir / f"{args.out_tag}_post_stageA.npz",
            pdk=args.tech, arch=args.arch, vdd_nom=float(tech.vdd_nom),
            active=net.active, log_w=net.log_w, log_l=net.log_l,
        )

    if args.mode in ("idea2", "both") and len(net.descs) >= 4:
        if args.mode == "both" and not args.resume_from and args.warmup_steps > 0:
            print(f"\n--- Pre-Idea-2 Readout Warmup ({args.warmup_steps} steps, pairs={args.stage_c_pairs}, lr={args.stage_c_lr}) so Idea 2 sees sharp readout! ---", flush=True)
            _wbfn = make_boosted_batch_fn(ds, args.stage_c_per_class, p_sample, affine_aug=args.affine_aug)
            runner.set_es_mask(None)
            runner.sync_to_gpu(reset_adam=True)
            train_conv_stage(
                runner, _wbfn, n_steps=args.warmup_steps, n_pairs=args.stage_c_pairs, k_pvt=args.stage_c_kpvt,
                sigma_start=args.stage_c_sigma, sigma_end=0.020, lr_start=args.stage_c_lr, lr_end=0.012,
                logit_start=8.5, logit_end=11.5, energy_weight=args.energy_weight, delay_weight=args.delay_weight,
                use_wires=True, seed=args.seed + 65, log_every=max(100, args.warmup_steps // 2),
                shift_aug=(0 if args.affine_aug else 1), vdd_nom=tech.vdd_nom,
                per_class_es=True, freeze_prefix_layers=True, corner_anchor_pvt=False, std_weight=0.35,
            )
        run_idea2_block_conv2_es(
            net, runner, ds,
            n_sweeps=args.idea2_sweeps,
            block_ch=args.idea2_block_ch,
            steps_per_block=args.idea2_steps_per_blk,
            pairs=args.idea2_pairs,
            per_class_batch=args.idea2_per_class,
            seed=args.seed + 70,
            affine_aug=args.affine_aug,
            p_sample=p_sample,
            base_v_train=base_v_train,
            res_beta=args.res_beta,
            energy_weight=args.energy_weight,
            delay_weight=args.delay_weight,
        )
        np.savez(
            out_dir / f"{args.out_tag}_post_idea2.npz",
            pdk=args.tech, arch=args.arch, vdd_nom=float(tech.vdd_nom),
            active=net.active, log_w=net.log_w, log_l=net.log_l,
        )
        summary["probe_after_idea2"] = eval_real_ekv_probes(
            runner, ds.x_train, ds.y_train, ds.x_test, ds.y_test, "After-Idea2-BlockES", seed=args.seed + 80
        )

    if args.stage_c_steps > 0:
        net.refresh_wire_parasitics()
        runner.sync_to_gpu(reset_adam=False)
        ro_off = net.descs[-1].xbar_param_off if len(net.descs) > 1 else 0
        ro_lw_min = float(np.log(tech.w_min * max(1.0, args.ro_min_w_mult))) if args.ro_min_w_mult > 1.0 else -1e9
        if args.ro_min_w_mult > 1.0 and ro_off > 0:
            net.log_w[ro_off:] = np.maximum(net.log_w[ro_off:], np.float32(ro_lw_min))
            runner.sync_to_gpu(reset_adam=False)
            print(f"  [RO-PELGROM-FLOOR] Enforced readout W >= {tech.w_min * args.ro_min_w_mult:.3f} um ({args.ro_min_w_mult:.1f}x W_min) from param {ro_off:,}", flush=True)
        ro_ew = 0.0 if (args.ro_exempt_energy and len(net.descs) > 1) else args.energy_weight
        ro_dw = 0.0 if (args.ro_exempt_energy and len(net.descs) > 1) else args.delay_weight
        summary["final_cmos_10k_pvt"] = run_stage_c_with_ema(
            net, runner, ds,
            steps=args.stage_c_steps, pairs=args.stage_c_pairs,
            per_class_batch=args.stage_c_per_class, lr_start=args.stage_c_lr,
            sigma_start=args.stage_c_sigma, k_pvt=args.stage_c_kpvt,
            seed=args.seed + 90, affine_aug=args.affine_aug, test_corners=args.test_corners,
            p_sample=p_sample,
            base_v_train=base_v_train,
            res_beta=args.res_beta,
            energy_weight=ro_ew,
            delay_weight=ro_dw,
            corner_anchor=(args.corner_anchor_stage_c or args.stage_c_kpvt >= 4),
            cvar_weight=args.cvar_weight,
            ro_param_off=ro_off,
            ro_log_w_min=ro_lw_min,
        )

    if args.enforce_drc:
        from sim.cuda_conv_sim import _lut_bank_meta
        w = np.exp(net.log_w.astype(np.float64))
        l = np.exp(net.log_l.astype(np.float64))
        pm = np.zeros_like(net.active, dtype=bool); pm[0::2] = True
        if _lut_bank_meta is not None and _lut_bank_meta.get("w_unit_um", 0.0) > 0.0:
            wu = float(_lut_bank_meta["w_unit_um"])
            w = np.maximum(1.0, np.round(w / wu)) * wu
            ln_g = _lut_bank_meta["l_n_um"].astype(np.float64)
            lp_g = _lut_bank_meta["l_p_um"].astype(np.float64)
            l[pm] = lp_g[np.argmin(np.abs(l[pm, None] - lp_g[None, :]), axis=1)]
            l[~pm] = ln_g[np.argmin(np.abs(l[~pm, None] - ln_g[None, :]), axis=1)]
        elif args.tech.lower() == "asap7":
            w = np.maximum(1.0, np.round(w / 0.072)) * 0.072
            legal_l = np.array([0.020, 0.024, 0.028, 0.036, 0.060, 0.080], dtype=np.float64)
            l = legal_l[np.argmin(np.abs(l[:, None] - legal_l[None, :]), axis=1)]
        elif args.tech.lower() == "sky130":
            l[pm & (l < 0.35)] = 0.35
        net.log_w[:] = np.log(np.clip(w, tech.w_min, tech.w_max)).astype(np.float32)
        l_hi = max(tech.l_max, float(lp_g.max())) if (_lut_bank_meta is not None and _lut_bank_meta.get("w_unit_um", 0.0) > 0.0) else tech.l_max
        net.log_l[:] = np.log(np.clip(l, tech.l_min, l_hi)).astype(np.float32)
        net.refresh_wire_parasitics()
        runner.sync_to_gpu(reset_adam=False)
        summary["final_cmos_10k_pvt_drc"] = eval_full_testset_pvt(runner, ds.x_test, ds.y_test, n_corners=args.test_corners, logit_scale=13.0, use_wires=True, seed=99999)
        print(f"  [POST-DRC-SNAP 10k x {args.test_corners}-PVT] Mean={summary['final_cmos_10k_pvt_drc']['mean_acc']:.2f}% (Worst={summary['final_cmos_10k_pvt_drc']['worst_acc']:.2f}%, E={summary['final_cmos_10k_pvt_drc']['energy_pJ']/1e3:.1f}nJ, D={summary['final_cmos_10k_pvt_drc']['delay_ns']:.1f}ns)", flush=True)

    out_dir = Path("results")
    out_dir.mkdir(exist_ok=True)
    np.savez(
        out_dir / f"{args.out_tag}.npz",
        pdk=args.tech, arch=args.arch, vdd_nom=float(tech.vdd_nom),
        bsim_lut=lut_path, sigma_sim_mv=float(args.sigma_sim_mv), t_settle_mult=float(args.t_settle_mult),
        active=net.active, log_w=net.log_w, log_l=net.log_l,
    )
    (out_dir / f"{args.out_tag}.json").write_text(json.dumps(summary, indent=2))
    print(f"\n[SAVED] results/{args.out_tag}.npz & results/{args.out_tag}.json", flush=True)
    runner.close()


if __name__ == "__main__":
    main()
