#!/usr/bin/env python3
"""SOTA Full 28x28 MNIST Mask-Level CMOS ConvNet Trainer on RTX 3080!

Features:
  - 100% real EKV MOSFET physics + implicit series wire resistance + independent per-instance
    Pelgrom mismatch on every physical spatial MOSFET + 2D local/global wire R/C + Elmore delay!
  - Annealed logit_scale (smooth early gradients -> sharp late rail-to-rail PVT margins)
  - Optional annealed sparsity during trunk training + Multi-Sparsity Forked Pareto Children
    (specializing separate children across Max-Accuracy, Balanced, Efficient, Ultra-Fast regimes!)
  - Official FULL 10,000-image MNIST test set evaluation across unseen random full-PVT dies/temps!
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from evo.pareto import compute_hypervolume_3d, dead_error_threshold
from sim.cuda_conv_sim import ConvSpec, CudaConvNet, CudaConvRunner
from sim.ekv import K_B, Q_E, PVTSample, ProcessTech, get_pdk, sample_pvt
from tasks.mnist import load_mnist


ARCH_ZOO: dict[str, list[ConvSpec]] = {
    "dense784": [
        ConvSpec(10, 28, 28, stride=1),
    ],
    "mlp64": [
        ConvSpec(64, 28, 28, stride=1),              # -> 64 x 1 x 1 (2-layer Sparse CMOS MLP!)
        ConvSpec(10, 1, 1, stride=1),                # -> 10
    ],
    "mlp96": [
        ConvSpec(96, 28, 28, stride=1),              # -> 96 x 1 x 1 (wide 2-layer Sparse CMOS MLP!)
        ConvSpec(10, 1, 1, stride=1),                # -> 10
    ],
    "mlp128": [
        ConvSpec(128, 28, 28, stride=1),             # -> 128 x 1 x 1 (ultra-wide 2-layer Sparse CMOS MLP!)
        ConvSpec(10, 1, 1, stride=1),                # -> 10
    ],
    "patch256": [
        ConvSpec(256, 28, 28, stride=1),             # -> 256 local stroke-patch CMOS neurons
        ConvSpec(10, 1, 1, stride=1),                # -> 10
    ],
    "patch512": [
        ConvSpec(512, 28, 28, stride=1),             # -> 512 local stroke-patch CMOS neurons
        ConvSpec(10, 1, 1, stride=1),                # -> 10
    ],
    "patch768": [
        ConvSpec(768, 28, 28, stride=1),             # -> 768 local stroke-patch CMOS neurons
        ConvSpec(10, 1, 1, stride=1),                # -> 10
    ],
    "patch1024": [
        ConvSpec(1024, 28, 28, stride=1),            # -> 1024 local stroke-patch CMOS neurons
        ConvSpec(10, 1, 1, stride=1),                # -> 10
    ],
    "convpool12_s3": [
        ConvSpec(12, 5, 5, stride=3),                # -> 12 x 8 x 8
        ConvSpec(12, 2, 2, stride=2, groups=12),     # -> 12 x 4 x 4 = 192
        ConvSpec(10, 4, 4, stride=1),                # -> 10 (only 4,630 params total!)
    ],
    "conv16_s3": [
        ConvSpec(16, 5, 5, stride=3),   # -> 16 x 8 x 8 = 1024
        ConvSpec(10, 8, 8, stride=1),   # -> 10
    ],
    "conv24_s3": [
        ConvSpec(24, 5, 5, stride=3),   # -> 24 x 8 x 8 = 1536
        ConvSpec(10, 8, 8, stride=1),   # -> 10
    ],
    "convpool16_s2": [
        ConvSpec(16, 5, 5, stride=2),                # -> 16 x 12 x 12
        ConvSpec(16, 2, 2, stride=2, groups=16),     # -> 16 x 6 x 6 = 576
        ConvSpec(10, 6, 6, stride=1),                # -> 10
    ],
    "convpool24_s2": [
        ConvSpec(24, 5, 5, stride=2),                # -> 24 x 12 x 12
        ConvSpec(24, 2, 2, stride=2, groups=24),     # -> 24 x 6 x 6 = 864
        ConvSpec(10, 6, 6, stride=1),                # -> 10
    ],
    "convpool32_s2": [
        ConvSpec(32, 5, 5, stride=2),                # -> 32 x 12 x 12
        ConvSpec(32, 2, 2, stride=2, groups=32),     # -> 32 x 6 x 6 = 1152
        ConvSpec(10, 6, 6, stride=1),                # -> 10
    ],
    "convpool48_s2": [
        ConvSpec(48, 5, 5, stride=2),                # -> 48 x 12 x 12
        ConvSpec(48, 2, 2, stride=2, groups=48),     # -> 48 x 6 x 6 = 1728
        ConvSpec(10, 6, 6, stride=1),                # -> 10
    ],
    "convpool64_s2": [
        ConvSpec(64, 5, 5, stride=2),                # -> 64 x 12 x 12
        ConvSpec(64, 2, 2, stride=2, groups=64),     # -> 64 x 6 x 6 = 2304
        ConvSpec(10, 6, 6, stride=1),                # -> 10
    ],
    "deepconv16_24": [
        ConvSpec(16, 5, 5, stride=2),                # -> 16 x 12 x 12
        ConvSpec(24, 3, 3, stride=3),                # -> 24 x 4 x 4 = 384 (exact 12/3 coverage!)
        ConvSpec(10, 4, 4, stride=1),                # -> 10
    ],
    "lenet12_24": [
        ConvSpec(12, 5, 5, stride=2),                # -> 12 x 12 x 12
        ConvSpec(12, 2, 2, stride=2, groups=12),     # -> 12 x 6 x 6
        ConvSpec(24, 3, 3, stride=2),                # -> 24 x 2 x 2 = 96
        ConvSpec(10, 2, 2, stride=1),                # -> 10
    ],
    "lenet16_24p": [
        ConvSpec(16, 5, 5, stride=2),                # -> 16 x 12 x 12
        ConvSpec(16, 2, 2, stride=2, groups=16),     # -> 16 x 6 x 6
        ConvSpec(24, 3, 3, stride=2, pad=1),         # -> 24 x 3 x 3 = 216 (symmetric full coverage!)
        ConvSpec(10, 3, 3, stride=1),                # -> 10
    ],
    "lenet16_32": [
        ConvSpec(16, 5, 5, stride=2),                # -> 16 x 12 x 12
        ConvSpec(16, 2, 2, stride=2, groups=16),     # -> 16 x 6 x 6
        ConvSpec(32, 3, 3, stride=2),                # -> 32 x 2 x 2 = 128
        ConvSpec(10, 2, 2, stride=1),                # -> 10
    ],
    "lenet4_12_s2": [
        ConvSpec(4, 5, 5, stride=2),                 # -> 4 x 12 x 12 = 576 (micro 5-layer S1! ~18k active T)
        ConvSpec(4, 2, 2, stride=2, groups=4),       # -> 4 x 6 x 6 = 144
        ConvSpec(12, 3, 3, stride=1),                # -> 12 x 4 x 4 = 192 (fan_in=36)
        ConvSpec(12, 2, 2, stride=2, groups=12),     # -> 12 x 2 x 2 = 48
        ConvSpec(10, 2, 2, stride=1),                # -> 10
    ],
    "lenet8_24_s2": [
        ConvSpec(8, 5, 5, stride=2),                 # -> 8 x 12 x 12 = 1,152 (ultra-tiny 5-layer S1!)
        ConvSpec(8, 2, 2, stride=2, groups=8),       # -> 8 x 6 x 6 = 288
        ConvSpec(24, 3, 3, stride=1),                # -> 24 x 4 x 4 = 384 (fan_in=72)
        ConvSpec(24, 2, 2, stride=2, groups=24),     # -> 24 x 2 x 2 = 96
        ConvSpec(10, 2, 2, stride=1),                # -> 10
    ],
    "lenet12_32_s2": [
        ConvSpec(12, 5, 5, stride=2),                # -> 12 x 12 x 12 = 1,728 (compact 5-layer S1!)
        ConvSpec(12, 2, 2, stride=2, groups=12),     # -> 12 x 6 x 6 = 432
        ConvSpec(32, 3, 3, stride=1),                # -> 32 x 4 x 4 = 512 (fan_in=108)
        ConvSpec(32, 2, 2, stride=2, groups=32),     # -> 32 x 2 x 2 = 128
        ConvSpec(10, 2, 2, stride=1),                # -> 10
    ],
    "lenet16_64": [
        ConvSpec(16, 5, 5, stride=1),                # -> 16 x 24 x 24 = 9,216
        ConvSpec(16, 2, 2, stride=2, groups=16),     # -> 16 x 12 x 12 = 2,304
        ConvSpec(64, 3, 3, stride=1),                # -> 64 x 10 x 10 = 6,400 (fan_in=144 <= 160)
        ConvSpec(64, 2, 2, stride=2, groups=64),     # -> 64 x 5 x 5 = 1,600
        ConvSpec(10, 5, 5, stride=1),                # -> 10
    ],
    "lenet16_96": [
        ConvSpec(16, 5, 5, stride=1),                # -> 16 x 24 x 24 = 9,216
        ConvSpec(16, 2, 2, stride=2, groups=16),     # -> 16 x 12 x 12 = 2,304
        ConvSpec(96, 3, 3, stride=1),                # -> 96 x 10 x 10 = 9,600 (fan_in=144 <= 160)
        ConvSpec(96, 2, 2, stride=2, groups=96),     # -> 96 x 5 x 5 = 2,400
        ConvSpec(10, 5, 5, stride=1),                # -> 10
    ],
    "lenet24_128": [
        ConvSpec(24, 5, 5, stride=1),                # -> 24 x 24 x 24 = 13,824
        ConvSpec(24, 2, 2, stride=2, groups=24),     # -> 24 x 12 x 12 = 3,456
        ConvSpec(128, 3, 3, stride=1),               # -> 128 x 10 x 10 = 12,800 (fan_in=216)
        ConvSpec(128, 2, 2, stride=2, groups=128),   # -> 128 x 5 x 5 = 3,200
        ConvSpec(10, 5, 5, stride=1),                # -> 10
    ],
    "lenet24_160": [
        ConvSpec(24, 5, 5, stride=1),                # -> 24 x 24 x 24 = 13,824
        ConvSpec(24, 2, 2, stride=2, groups=24),     # -> 24 x 12 x 12 = 3,456
        ConvSpec(160, 3, 3, stride=1),               # -> 160 x 10 x 10 = 16,000 (fan_in=216)
        ConvSpec(160, 2, 2, stride=2, groups=160),   # -> 160 x 5 x 5 = 4,000
        ConvSpec(10, 5, 5, stride=1),                # -> 10
    ],
    "lenet24_160_k3": [
        ConvSpec(24, 3, 3, stride=1, pad=0),         # -> 24 x 26 x 26 (sharp-corner 3x3 Conv1!)
        ConvSpec(24, 2, 2, stride=2, groups=24),     # -> 24 x 13 x 13 = 4,056
        ConvSpec(160, 3, 3, stride=1),               # -> 160 x 11 x 11 = 19,360 (fan_in=216)
        ConvSpec(160, 2, 2, stride=2, groups=160),   # -> 160 x 5 x 5 = 4,000
        ConvSpec(10, 5, 5, stride=1),                # -> 10
    ],
    "lenet32_160": [
        ConvSpec(32, 5, 5, stride=1),                # -> 32 x 24 x 24 = 18,432
        ConvSpec(32, 2, 2, stride=2, groups=32),     # -> 32 x 12 x 12 = 4,608
        ConvSpec(160, 3, 3, stride=1),               # -> 160 x 10 x 10 = 16,000 (fan_in=288)
        ConvSpec(160, 2, 2, stride=2, groups=160),   # -> 160 x 5 x 5 = 4,000
        ConvSpec(10, 5, 5, stride=1),                # -> 10
    ],
    "lenet32_224": [
        ConvSpec(32, 5, 5, stride=1),                # -> 32 x 24 x 24 = 18,432
        ConvSpec(32, 2, 2, stride=2, groups=32),     # -> 32 x 12 x 12 = 4,608
        ConvSpec(224, 3, 3, stride=1),               # -> 224 x 10 x 10 = 22,400 (fan_in=288)
        ConvSpec(224, 2, 2, stride=2, groups=224),   # -> 224 x 5 x 5 = 5,600
        ConvSpec(10, 5, 5, stride=1),                # -> 10
    ],
    "lenet32_224_k7": [
        ConvSpec(32, 7, 7, stride=1, pad=1),         # -> 32 x 24 x 24 (wide-stroke 7x7 Conv1!)
        ConvSpec(32, 2, 2, stride=2, groups=32),     # -> 32 x 12 x 12 = 4,608
        ConvSpec(224, 3, 3, stride=1),               # -> 224 x 10 x 10 = 22,400 (fan_in=288)
        ConvSpec(224, 2, 2, stride=2, groups=224),   # -> 224 x 5 x 5 = 5,600
        ConvSpec(10, 5, 5, stride=1),                # -> 10
    ],
    "lenet32_224_k3": [
        ConvSpec(32, 3, 3, stride=1, pad=0),         # -> 32 x 26 x 26 (sharp-corner 3x3 Conv1!)
        ConvSpec(32, 2, 2, stride=2, groups=32),     # -> 32 x 13 x 13 = 5,408
        ConvSpec(224, 3, 3, stride=1),               # -> 224 x 11 x 11 = 27,104 (fan_in=288)
        ConvSpec(224, 2, 2, stride=2, groups=224),   # -> 224 x 5 x 5 = 5,600
        ConvSpec(10, 5, 5, stride=1),                # -> 10
    ],
    "lenet32_288": [
        ConvSpec(32, 5, 5, stride=1),                # -> 32 x 24 x 24 = 18,432
        ConvSpec(32, 2, 2, stride=2, groups=32),     # -> 32 x 12 x 12 = 4,608
        ConvSpec(288, 3, 3, stride=1),               # -> 288 x 10 x 10 = 28,800 (fan_in=288, NSLOTS=9 fast!)
        ConvSpec(288, 2, 2, stride=2, groups=288),   # -> 288 x 5 x 5 = 7,200
        ConvSpec(10, 5, 5, stride=1),                # -> 10
    ],
    "lenet32_224_k3_6x6": [
        ConvSpec(32, 3, 3, stride=1, pad=0),         # -> 32 x 26 x 26 (high-res 3x3 Conv1!)
        ConvSpec(32, 2, 2, stride=2, groups=32),     # -> 32 x 13 x 13 = 5,408
        ConvSpec(224, 3, 3, stride=1),               # -> 224 x 11 x 11 = 27,104 (fan_in=288, NSLOTS=9 fast!)
        ConvSpec(224, 2, 2, stride=2, pad=1, groups=224),  # -> 224 x 6 x 6 = 8,064 (ZERO dropped border pixels!)
        ConvSpec(10, 6, 6, stride=1),                # -> 10
    ],
    "lenet16_224_c2k4": [
        ConvSpec(16, 3, 3, stride=1, pad=0),         # -> 16 x 26 x 26
        ConvSpec(16, 2, 2, stride=2, groups=16),     # -> 16 x 13 x 13 = 2,704
        ConvSpec(224, 4, 4, stride=1),               # -> 224 x 10 x 10 (wide 4x4 Conv2! fan_in=256, NSLOTS=9 fast!)
        ConvSpec(224, 2, 2, stride=2, groups=224),   # -> 224 x 5 x 5 = 5,600
        ConvSpec(10, 5, 5, stride=1),                # -> 10
    ],
}


# Standard foundry extreme +/-3-sigma corner anchors (FS/SF/SS/FF x cold/hot x low/high Vdd).
# Used for corner-aware mask sizing (standard analog IC design practice; zero per-die calibration!).
_EXTREME_CORNER_ANCHORS: list[tuple[float, float, float, float]] = [
    (-3.0, +3.0, -40.0, 0.90),  # FS(FNSP) @ -40C @ 0.90Vdd (worst NMOS-pull-down skew!)
    (+3.0, -3.0, 125.0, 0.90),  # SF(SNFP) @ +125C @ 0.90Vdd (worst PMOS-pull-up skew!)
    (+3.0, +3.0, -40.0, 0.90),  # SS       @ -40C @ 0.90Vdd (slowest / highest Vth!)
    (-3.0, +3.0, -40.0, 1.00),  # FS(FNSP) @ -40C @ 1.00Vdd
    (+3.0, -3.0, -40.0, 0.90),  # SF(SNFP) @ -40C @ 0.90Vdd
    (-3.0, -3.0, 125.0, 1.10),  # FF       @ +125C @ 1.10Vdd (hottest / leakages!)
]


def _make_anchor_pvt(tech: ProcessTech, n_sig: float, p_sig: float, temp_c: float, vdd_mult: float) -> PVTSample:
    sv_n = 0.015 * (tech.vth_n0 / 0.45)
    sv_p = 0.015 * (tech.vth_p0 / 0.48)
    sb = 0.04
    tk = float(temp_c) + 273.15
    ut = K_B * tk / Q_E
    vdd = float(tech.vdd_nom) * float(vdd_mult)
    return PVTSample(
        temp_k=np.array([tk], dtype=np.float64),
        vdd=np.array([vdd], dtype=np.float64),
        ut=np.array([ut], dtype=np.float64),
        dvth_global_n=np.array([n_sig * sv_n], dtype=np.float64),
        dvth_global_p=np.array([p_sig * sv_p], dtype=np.float64),
        dbeta_global_n=np.array([-n_sig * sb], dtype=np.float64),
        dbeta_global_p=np.array([-p_sig * sb], dtype=np.float64),
        z_vth_local=np.zeros((1, 1), dtype=np.float64),
        z_beta_local=np.zeros((1, 1), dtype=np.float64),
        rho_wire=np.array([1.0 + 0.03 * (n_sig + p_sig) / 2.0], dtype=np.float64),
        cap_wire_mult=np.array([1.0 + 0.03 * (n_sig + p_sig) / 2.0], dtype=np.float64),
    )


def _concat_pvt(samples: list[PVTSample]) -> PVTSample:
    return PVTSample(
        temp_k=np.concatenate([s.temp_k for s in samples]),
        vdd=np.concatenate([s.vdd for s in samples]),
        ut=np.concatenate([s.ut for s in samples]),
        dvth_global_n=np.concatenate([s.dvth_global_n for s in samples]),
        dvth_global_p=np.concatenate([s.dvth_global_p for s in samples]),
        dbeta_global_n=np.concatenate([s.dbeta_global_n for s in samples]),
        dbeta_global_p=np.concatenate([s.dbeta_global_p for s in samples]),
        z_vth_local=np.concatenate([s.z_vth_local for s in samples], axis=0),
        z_beta_local=np.concatenate([s.z_beta_local for s in samples], axis=0),
        rho_wire=np.concatenate([s.rho_wire for s in samples]),
        cap_wire_mult=np.concatenate([s.cap_wire_mult for s in samples]),
    )


def sample_corner_anchored_pvt(rng: np.random.Generator, k_total: int, tech: ProcessTech) -> PVTSample:
    """Sample k_total PVT corners mixing random full-PVT dies with explicit +/-3-sigma foundry corner anchors."""
    if k_total <= 1:
        if rng.random() < 0.30:
            a = _EXTREME_CORNER_ANCHORS[int(rng.integers(0, len(_EXTREME_CORNER_ANCHORS)))]
            return _make_anchor_pvt(tech, *a)
        return sample_pvt(rng, n_corners=1, n_devices=1, tech=tech)
    if k_total >= 4:
        # Always include top-3 worst foundry corners (FS@-20C, SF@100C, SS@-20C) + (k_total-3) random dies!
        parts = [sample_pvt(rng, n_corners=k_total - 3, n_devices=1, tech=tech)]
        for a in _EXTREME_CORNER_ANCHORS[:3]:
            parts.append(_make_anchor_pvt(tech, *a))
        return _concat_pvt(parts)
    # k_total in {2, 3}: (k_total - 1) random full-PVT dies + 1 randomly picked extreme corner anchor
    a = _EXTREME_CORNER_ANCHORS[int(rng.integers(0, len(_EXTREME_CORNER_ANCHORS)))]
    return _concat_pvt([sample_pvt(rng, n_corners=k_total - 1, n_devices=1, tech=tech), _make_anchor_pvt(tech, *a)])


def random_shift_28x28(x_flat: np.ndarray, rng: np.random.Generator, max_shift: int = 1) -> np.ndarray:
    """Fast vectorized +/-1px translation augmentation on flattened 28x28 MNIST images."""
    if max_shift <= 0:
        return x_flat
    B = x_flat.shape[0]
    imgs = x_flat.reshape(B, 28, 28)
    out = np.zeros_like(imgs)
    dys = rng.integers(-max_shift, max_shift + 1, size=B)
    dxs = rng.integers(-max_shift, max_shift + 1, size=B)
    for i in range(B):
        dy, dx = int(dys[i]), int(dxs[i])
        sy0, sy1 = max(0, -dy), min(28, 28 - dy)
        sx0, sx1 = max(0, -dx), min(28, 28 - dx)
        ty0, ty1 = max(0, dy), min(28, 28 + dy)
        tx0, tx1 = max(0, dx), min(28, 28 + dx)
        out[i, ty0:ty1, tx0:tx1] = imgs[i, sy0:sy1, sx0:sx1]
    return out.reshape(B, 784)


def eval_full_testset_pvt(
    runner: CudaConvRunner,
    x_test: np.ndarray,
    y_test: np.ndarray,
    n_corners: int,
    logit_scale: float,
    use_wires: bool,
    seed: int,
    chunk_size: int = 500,
    vdd_nom: float | None = None,
) -> dict[str, float]:
    """Evaluate a mask on ALL 10,000 official MNIST test images across `n_corners` unseen full-PVT dies!

    Evaluates corner-by-corner in chunks of `chunk_size` images so GPU memory stays tiny
    while computing exact per-corner accuracy over all 10,000 images (so Worst Die is exact!).
    """
    tech = runner.net.tech if vdd_nom is None else replace(runner.net.tech, vdd_nom=float(vdd_nom))
    pvt_all = sample_pvt(np.random.default_rng(seed), n_corners=n_corners, n_devices=1, tech=tech)
    N = len(y_test)
    corner_accs = np.zeros(n_corners, dtype=np.float64)
    corner_ces = np.zeros(n_corners, dtype=np.float64)
    corner_es = np.zeros(n_corners, dtype=np.float64)
    corner_ps = np.zeros(n_corners, dtype=np.float64)
    corner_ds = np.zeros(n_corners, dtype=np.float64)
    corner_convs = np.zeros(n_corners, dtype=np.float64)

    for k in range(n_corners):
        # Single-corner PVTSample slice
        from sim.ekv import PVTSample
        pvt_1 = PVTSample(
            temp_k=pvt_all.temp_k[k : k + 1],
            vdd=pvt_all.vdd[k : k + 1],
            ut=pvt_all.ut[k : k + 1],
            dvth_global_n=pvt_all.dvth_global_n[k : k + 1],
            dvth_global_p=pvt_all.dvth_global_p[k : k + 1],
            dbeta_global_n=pvt_all.dbeta_global_n[k : k + 1],
            dbeta_global_p=pvt_all.dbeta_global_p[k : k + 1],
            z_vth_local=pvt_all.z_vth_local[k : k + 1],
            z_beta_local=pvt_all.z_beta_local[k : k + 1],
            rho_wire=pvt_all.rho_wire[k : k + 1] if pvt_all.rho_wire is not None else None,
            cap_wire_mult=pvt_all.cap_wire_mult[k : k + 1] if pvt_all.cap_wire_mult is not None else None,
        )
        acc_sum = ce_sum = e_sum = p_sum = d_sum = conv_sum = 0.0
        for start in range(0, N, chunk_size):
            end = min(N, start + chunk_size)
            w = float(end - start)
            out = runner.eval_batch(
                x_test[start:end], y_test[start:end], pvt_1,
                n_pert_pairs=0, es_sigma=0.0, es_seed=0,
                pvt_seed=555555 + k * 7919 + seed, pvt_scale=1.0,
                use_wires=use_wires, logit_scale=logit_scale,
            )
            acc_sum += w * float(out["acc"][0])
            ce_sum += w * float(out["ce"][0])
            e_sum += w * float(out["energy_fJ"][0])
            p_sum += w * float(out["power_uW"][0])
            d_sum += w * float(out["delay_ns"][0])
            conv_sum += w * float(out["conv"][0])
        corner_accs[k] = acc_sum / N
        corner_ces[k] = ce_sum / N
        corner_es[k] = e_sum / N
        corner_ps[k] = p_sum / N
        corner_ds[k] = d_sum / N
        corner_convs[k] = conv_sum / N

    return {
        "mean_acc": 100.0 * float(np.mean(corner_accs)),
        "worst_acc": 100.0 * float(np.min(corner_accs)),
        "p05_acc": 100.0 * float(np.percentile(corner_accs, 5)),
        "best_acc": 100.0 * float(np.max(corner_accs)),
        "ce": float(np.mean(corner_ces)),
        "std_ce": float(np.std(corner_ces)),
        "conv": 100.0 * float(np.mean(corner_convs)),
        "energy_pJ": float(np.mean(corner_es)) / 1e3,
        "power_mW": float(np.mean(corner_ps)) / 1e3,
        "delay_ns": float(np.mean(corner_ds)),
    }


def train_conv_stage(
    runner: CudaConvRunner,
    batch_fn,
    n_steps: int,
    n_pairs: int,
    k_pvt: int,
    sigma_start: float,
    sigma_end: float,
    lr_start: float,
    lr_end: float,
    logit_start: float,
    logit_end: float,
    energy_weight: float,
    delay_weight: float,
    use_wires: bool,
    seed: int,
    log_every: int,
    anneal_prune_schedule: list[tuple[int, float]] | None = None,
    dst_regrow_every: int = 0,
    dst_regrow_frac: float = 0.25,
    shift_aug: int = 0,
    vdd_nom: float | None = None,
    alt_layer_es: bool = False,
    freeze_skip_until: int = 0,
    per_class_es: bool = False,
    freeze_prefix_layers: bool = False,
    perturb_range_override: tuple[int, int] | None = None,
    corner_anchor_pvt: bool = False,
    std_weight: float = 0.35,
    ema_start_frac: float = 0.0,
    ema_every: int = 20,
    res_beta: float = 0.0,
) -> tuple[float, int]:
    rng = np.random.default_rng(seed)
    tech = runner.net.tech if vdd_nom is None else replace(runner.net.tech, vdd_nom=float(vdd_nom))
    beta1, beta2 = 0.90, 0.99
    t0 = time.perf_counter()
    total_solves = 0
    stride = 2 * n_pairs
    prune_map = dict(anneal_prune_schedule or [])
    n_layers = len(runner.net.descs)
    hidden_end = runner.net.descs[-1].xbar_param_off if n_layers > 1 else len(runner.net.active)
    skip_off = runner.net.descs[-1].skip_param_off if runner.net.descs[-1].skip_fan_in > 0 else len(runner.net.active)
    total_p = len(runner.net.active)
    c_out_final = runner.net.descs[-1].c_out * runner.net.descs[-1].h_out * runner.net.descs[-1].w_out
    ema_lw = None
    ema_ll = None
    ema_count = 0
    ema_start_step = int(round(ema_start_frac * n_steps)) if ema_start_frac > 0.0 else (n_steps + 1)
    runner.last_ema_wl = None

    for step in range(1, n_steps + 1):
        # Cosine annealing for lr & sigma, linear ramp for logit_scale
        prog = (step - 1) / max(1, n_steps - 1)
        cos_f = 0.5 * (1.0 + np.cos(np.pi * prog))
        cur_lr = lr_end + (lr_start - lr_end) * cos_f
        cur_sigma = sigma_end + (sigma_start - sigma_end) * cos_f
        cur_logit = logit_start + (logit_end - logit_start) * prog

        # Optional intermediate sparsity annealing step during training!
        if step in prune_map:
            runner.sync_from_gpu()
            runner.net.prune_synapses(prune_map[step])
            runner.sync_to_gpu(reset_adam=False)
            print(f"    [Sparsity Anneal @ step {step}] -> keep={int(100*prune_map[step])}% | active_params={runner.net.n_params_active:,} physT={runner.net.n_physical_mosfets:,}", flush=True)

        # Optional Dynamic Sparse Training periodic prune-and-regrow (stop regrowing in final 25% to converge!)
        if dst_regrow_every > 0 and step % dst_regrow_every == 0 and step <= int(0.75 * n_steps):
            runner.sync_from_gpu()
            regrown = runner.net.dynamic_prune_and_regrow(dst_regrow_frac, rng)
            runner.sync_to_gpu(reset_adam=False)
            runner.reset_adam_subset(regrown)
            print(f"    [DST Regrow @ step {step}] swapped={len(regrown)} | active_params={runner.net.n_params_active:,}", flush=True)

        batch_out = batch_fn(rng)
        if len(batch_out) == 3:
            x_b, y_b, base_v_b = batch_out
        else:
            x_b, y_b = batch_out
            base_v_b = None
        if shift_aug > 0:
            x_b = random_shift_28x28(x_b, rng, max_shift=shift_aug)
        if base_v_b is not None and res_beta > 0.0:
            runner.set_residual_base(base_v_b, res_beta)
        else:
            runner.set_residual_base(None, 0.0)
        pvt = sample_corner_anchored_pvt(rng, k_pvt, tech) if corner_anchor_pvt else sample_pvt(rng, n_corners=k_pvt, n_devices=1, tech=tech)
        es_seed = int(rng.integers(1, 2**31 - 1))
        pvt_seed = int(rng.integers(1, 2**31 - 1))

        # Determine active perturbation range (supports exact P=1 frozen-prefix fast path!)
        if perturb_range_override is not None:
            p_range = perturb_range_override
        elif freeze_prefix_layers and n_layers > 1:
            p_range = (hidden_end, total_p)
        else:
            upper_p = skip_off if (freeze_skip_until > 0 and step <= freeze_skip_until) else total_p
            p_range = (0, hidden_end) if (alt_layer_es and n_layers > 1 and (step % 3 == 0)) else (0, upper_p)

        res = runner.eval_batch(
            x_b, y_b, pvt,
            n_pert_pairs=n_pairs, es_sigma=cur_sigma, es_seed=es_seed,
            pvt_seed=pvt_seed, pvt_scale=1.0,
            use_wires=use_wires, logit_scale=cur_logit,
            perturb_range=p_range,
        )
        if not np.isfinite(res["ce"][0]) or (float(res["ce"][0]) == 0.0 and float(res["energy_fJ"][0]) == 0.0):
            raise RuntimeError(f"CUDA evaluation fault at step {step}: ce={res['ce'][0]}, E={res['energy_fJ'][0]}")
        total_solves += (1 + stride) * k_pvt * len(y_b)

        err = res["ce"] + std_weight * res["std_ce"] + 5.0 * (1.0 - res["conv"])
        log_e = np.log10(np.maximum(res["energy_fJ"], 0.1))
        log_d = np.log10(np.maximum(res["delay_ns"], 0.05))
        obj = err + energy_weight * log_e + delay_weight * log_d

        f_vals = -obj[1:]
        ranks_f = np.argsort(np.argsort(f_vals)).astype(np.float32)
        shaped = (ranks_f / max(1, stride - 1)) - 0.5
        diff_pairs = shaped[0::2] - shaped[1::2]

        if per_class_es:
            cls_loss = runner.get_class_loss(1 + stride, c_out_final)  # (1+2*pairs, C_out)
            obj_pc = (
                cls_loss[1:]
                + (5.0 * (1.0 - res["conv"][1:]))[:, None]
                + (energy_weight * log_e[1:] + delay_weight * log_d[1:])[:, None]
            )
            # Antithetic Z-score per class (preserves exact gradient magnitude & gives 10x SNR!)
            d_raw = obj_pc[1::2] - obj_pc[0::2]  # (pairs, C_out): positive if +eps has lower loss
            d_std = np.std(d_raw, axis=0, keepdims=True)
            diff_pc = (d_raw / np.maximum(d_std, 1e-6)).astype(np.float32)
            runner.adam_es_step_per_class(
                diff_pc, diff_pairs, cur_sigma, es_seed, cur_lr, beta1, beta2, step, perturb_range=p_range,
            )
        else:
            runner.adam_es_step(diff_pairs, cur_sigma, es_seed, cur_lr, beta1, beta2, step, perturb_range=p_range)

        if step % 50 == 0:
            runner.sync_from_gpu()
            runner.sync_to_gpu(reset_adam=False)

        if step >= ema_start_step and (step % ema_every == 0 or step == n_steps):
            runner.sync_from_gpu()
            if ema_lw is None:
                ema_lw = runner.net.log_w.astype(np.float64).copy()
                ema_ll = runner.net.log_l.astype(np.float64).copy()
            else:
                ema_lw += runner.net.log_w.astype(np.float64)
                ema_ll += runner.net.log_l.astype(np.float64)
            ema_count += 1

        if step == 1 or step % log_every == 0 or step == n_steps:
            dt = time.perf_counter() - t0
            print(
                f"  step {step:4d}/{n_steps} (ls={cur_logit:.1f}) | ce={res['ce'][0]:.4f} | "
                f"acc={100*res['acc'][0]:5.1f}% | E={res['energy_fJ'][0]/1e3:8.1f}pJ "
                f"P={res['power_uW'][0]/1e3:6.1f}mW D={res['delay_ns'][0]:5.1f}ns | "
                f"prm={runner.net.n_params_active:5d} | t={dt:.1f}s",
                flush=True,
            )

    runner.set_residual_base(None, 0.0)
    runner.sync_from_gpu()
    if ema_count > 0 and ema_lw is not None and ema_ll is not None:
        runner.last_ema_wl = ((ema_lw / ema_count).astype(np.float32), (ema_ll / ema_count).astype(np.float32))
    return time.perf_counter() - t0, total_solves


def main() -> None:
    p = argparse.ArgumentParser(description="SOTA Full 28x28 MNIST CMOS ConvNet on RTX 3080")
    p.add_argument("--pdk", choices=["generic180", "sky130", "ptm65", "freepdk45", "asap7"], default="generic180")
    p.add_argument("--arch", choices=list(ARCH_ZOO.keys()), default="convpool16_s2")
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--child-steps", type=int, default=300)
    p.add_argument("--vdd-child-steps", type=int, default=0, help="Override steps for Vdd-scaled children (0 = use child-steps)")
    p.add_argument("--pairs", type=int, default=80)
    p.add_argument("--per-class-batch", type=int, default=12)
    p.add_argument("--lr", type=float, default=0.08)
    p.add_argument("--lr-end", type=float, default=0.0, help="Override final lr (0 = 0.12*lr)")
    p.add_argument("--sigma", type=float, default=0.12)
    p.add_argument("--sigma-end", type=float, default=0.0, help="Override final sigma (0 = 0.35*sigma)")
    p.add_argument("--logit-start", type=float, default=3.5)
    p.add_argument("--logit-end", type=float, default=8.0)
    p.add_argument("--trunk-ew", type=float, default=0.002, help="Gentle energy regularization during trunk")
    p.add_argument("--trunk-dw", type=float, default=0.002, help="Gentle delay regularization during trunk")
    p.add_argument("--alt-layer-es", action="store_true", help="Alternate hidden-layer-only ES steps for higher SNR")
    p.add_argument("--per-class-es", action="store_true", help="Use Per-Class Decoupled ES (10x SNR!) on final readout")
    p.add_argument("--stroke-patch-ksz", type=int, default=0, help="Unsupervised local ksz x ksz stroke-patch Layer-0 init (e.g. 9)")
    p.add_argument("--kmeans-conv", action="store_true", help="Unsupervised K-means 5x5 Conv + 2x2 Analog CMOS Pool init (zero backprop!)")
    p.add_argument("--pvt-ridge-init", type=int, default=0, help="Forward-only PVT-measured Ridge readout init on N train imgs (e.g. 24000, zero backprop!)")
    p.add_argument("--pvt-ridge-keep", type=float, default=0.65, help="Initial sparsity keep fraction for forward-only PVT-Ridge readout")
    p.add_argument("--freeze-prefix", action="store_true", help="Freeze prefix layers during Phase 1A for exact P=1 100x speedup")
    p.add_argument("--joint-polish-steps", type=int, default=0, help="Phase 1B end-to-end joint Softmax ES steps unfreezing Layer 0")
    p.add_argument("--kcl-skip", action="store_true", help="Add direct analog KCL residual skip from Layer-0 input to output nodes")
    p.add_argument("--skip-from", type=str, default="", help="Warm-start KCL residual skip from converged dense784 .npz checkpoint")
    p.add_argument("--freeze-skip-frac", type=float, default=0.55, help="Fraction of trunk steps to freeze warm-started KCL skip")
    p.add_argument("--anneal-sparsity", action="store_true", help="Anneal sparsity 100%->60%->35% during trunk")
    p.add_argument("--relu-bias", action="store_true", help="Use Analog CMOS ReLU resting bias on hidden layers")
    p.add_argument("--dst-init", type=float, default=1.0, help="Initial sparsity keep fraction for DST (e.g. 0.25)")
    p.add_argument("--dst-regrow-every", type=int, default=0, help="DST prune-and-regrow cadence (steps)")
    p.add_argument("--dst-regrow-frac", type=float, default=0.25)
    p.add_argument("--shift-aug", type=int, default=0, help="Max +/-px random translation augmentation during training")
    p.add_argument("--vdd-nom", type=float, default=0.0, help="Override nominal Vdd (V); 0 = use PDK default")
    p.add_argument("--vdd-children", action="store_true", help="Vary fixed Vdd_nom across forked Pareto population")
    p.add_argument("--vdd-reinit", action="store_true", help="Run fast forward PVT-Ridge readout synthesis at each low-Vdd child voltage")
    p.add_argument("--k-pvt", type=int, default=1, help="Number of random full-PVT dies per ES step")
    p.add_argument("--corner-anchor-pvt", action="store_true", help="Mix +/-3-sigma foundry corner anchors (FS/SF/SS/FF) into PVT sampling")
    p.add_argument("--no-anchor-stage-c", action="store_true", help="Keep corner anchoring in Stage A/B/Ridge, but use pure random full-PVT in Stage C readout for peak typical accuracy")
    p.add_argument("--harden-pvt-steps", type=int, default=0, help="Stage A: PVT Bias & Inverter Hardening ES steps on hidden layers")
    p.add_argument("--harden-pairs", type=int, default=40, help="ES pairs for Stage A PVT Bias & Inverter Hardening")
    p.add_argument("--conv-coadapt-steps", type=int, default=0, help="Stage B: Unfrozen Conv1+Pool1+Conv2+Pool2 ES Co-Adaptation steps")
    p.add_argument("--coadapt-pairs", type=int, default=48, help="ES pairs for Stage B Conv-Filter ES Co-Adaptation")
    p.add_argument("--prefix-per-class-batch", type=int, default=4, help="Stratified per-class batch size during Stage A/B unfrozen prefix ES (keeps VRAM <3.5GB and runs 4x faster!)")
    p.add_argument("--reinit-readout-after-prefix", action="store_true", help="Re-run forward PVT-Ridge readout synthesis after Stage A/B prefix evolution")
    p.add_argument("--fork-children", action="store_true", help="Fork specialist Pareto children at different sparsities")
    p.add_argument("--hybrid-untile", action="store_true", help="Run Hybrid Spatial Untiling + Dead-Border Pruning relaxation on Conv layers")
    p.add_argument("--hybrid-steps", type=int, default=160)
    p.add_argument("--hybrid-pairs", type=int, default=48, help="ES pairs for joint untiled Hybrid evolution")
    p.add_argument("--resume-from", type=str, default="", help="Load trunk checkpoint .npz and skip trunk training")
    p.add_argument("--test-corners", type=int, default=20, help="Unseen full-PVT dies over ALL 10,000 test imgs")
    p.add_argument("--save-prefix", type=str, default="")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log-every", type=int, default=250)
    args = p.parse_args()

    ds = load_mnist(img_size=28)
    tech = get_pdk(args.pdk, vdd_nom=(args.vdd_nom if args.vdd_nom > 0 else None))
    vdd_trunk = tech.vdd_nom

    def batch_fn(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        return ds.sample_stratified_batch(rng, per_class=args.per_class_batch, split="train")

    specs = ARCH_ZOO[args.arch]
    init_rng = np.random.default_rng(args.seed)
    use_skip = args.kcl_skip or bool(args.skip_from)
    net = CudaConvNet.create(
        args.arch, (1, 28, 28), specs, rng=init_rng, tech=tech, relu_bias=args.relu_bias, kcl_skip=use_skip,
    )
    if args.resume_from:
        ck = np.load(args.resume_from)
        net.active[:] = ck["active"]
        net.log_w[:] = ck["log_w"]
        net.log_l[:] = ck["log_l"]
        net.refresh_wire_parasitics()
        print(f"[RESUMED TRUNK from {args.resume_from}]", flush=True)
    else:
        if args.kmeans_conv:
            net.init_kmeans_conv(ds.x_train, rng=init_rng)
            print(f"[KMEANS-CONV INIT] Unsupervised 2D CMOS Conv+Pool | active_params={net.n_params_active:,}, physT={net.n_physical_mosfets:,}", flush=True)
        if args.stroke_patch_ksz > 0:
            net.init_stroke_patches(ds.x_train, ksz=args.stroke_patch_ksz, rng=init_rng)
            print(f"[STROKE-PATCH INIT] Layer-0 {args.stroke_patch_ksz}x{args.stroke_patch_ksz} local patches | active_params={net.n_params_active:,}, physT={net.n_physical_mosfets:,}", flush=True)
        if args.dst_init < 0.999:
            net.init_sparse_layers(args.dst_init, init_rng)
            net.refresh_wire_parasitics()
        if args.skip_from:
            net.load_skip_from_dense784(args.skip_from, soften_branch_readout=True)
            print(f"[KCL RESIDUAL SKIP WARM-STARTED from {args.skip_from}]", flush=True)

    print(
        f"=== SOTA 28x28 MNIST CMOS [{tech.pdk_name} @ Vdd={vdd_trunk:.2f}V, fin_q={tech.w_quant_um*1e3:.0f}nm]: {args.arch} ===\n"
        f"    layers={len(specs)}, mask_params={net.n_params_active:,}, "
        f"physical_MOSFETs={net.n_physical_mosfets:,}, pairs={args.pairs}, "
        f"steps={args.steps}, logit={args.logit_start}->{args.logit_end}, "
        f"relu_bias={args.relu_bias}, dst_init={args.dst_init}, alt_es={args.alt_layer_es}, "
        f"shift_aug={args.shift_aug}, anneal={args.anneal_sparsity}, fork={args.fork_children}, vdd_ch={args.vdd_children}",
        flush=True,
    )

    anneal_sched = None
    if args.anneal_sparsity:
        anneal_sched = [
            (int(0.45 * args.steps), 0.60),
            (int(0.75 * args.steps), 0.35),
        ]

    # === PHASE 1: Converged Trunk Training ===
    t_total = 0.0
    solves_total = 0
    with CudaConvRunner(net) as runner:
        # Layer-by-layer unsupervised K-Means on REAL EKV+Wire+PVT intermediate analog voltages for 2-Conv LeNet!
        if not args.resume_from and args.kmeans_conv and len(net.descs) >= 4:
            for li in range(1, len(net.descs) - 1):
                dl = net.descs[li]
                is_pool = (dl.groups == dl.c_in) and (dl.groups > 1)
                if is_pool or (dl.h_out * dl.w_out <= 1):
                    continue
                t_k2 = time.perf_counter()
                k_rng = np.random.default_rng(args.seed + 500 + li)
                n_k2 = min(len(ds.x_train), 8000)
                idx_k2 = k_rng.choice(len(ds.x_train), size=n_k2, replace=False)
                d_prev = net.descs[li - 1]
                feat_prev = np.empty((n_k2, d_prev.c_out, d_prev.h_out, d_prev.w_out), dtype=np.float32)
                for s0 in range(0, n_k2, 500):
                    s1 = min(n_k2, s0 + 500)
                    pvt_c = sample_pvt(k_rng, n_corners=1, n_devices=1, tech=tech)
                    f_blk = runner.extract_layer_features(
                        li, ds.x_train[idx_k2[s0:s1]], pvt_c,
                        pvt_seed=int(k_rng.integers(1, 2**31 - 1)), pvt_scale=1.0, use_wires=True,
                    )[0]
                    feat_prev[s0:s1] = f_blk.reshape(s1 - s0, d_prev.c_out, d_prev.h_out, d_prev.w_out)
                net.init_kmeans_layer(li, feat_prev, rng=k_rng, n_patches=25000, keep_frac=0.28)
                runner.sync_to_gpu(reset_adam=True)
                print(
                    f"[KMEANS-LAYER-{li} REAL-EKV INIT ({n_k2} imgs, {time.perf_counter()-t_k2:.1f}s)] "
                    f"active_params={net.n_params_active:,}, physT={net.n_physical_mosfets:,}",
                    flush=True,
                )

        def _run_forward_pvt_ridge(tag: str, seed_off: int) -> None:
            t_r0 = time.perf_counter()
            n_r = min(len(ds.x_train), args.pvt_ridge_init)
            r_rng = np.random.default_rng(args.seed + seed_off)
            idx_r = r_rng.choice(len(ds.x_train), size=n_r, replace=False)
            d_feat = net.descs[-2].c_out * net.descs[-2].h_out * net.descs[-2].w_out
            Phi = np.empty((n_r, d_feat), dtype=np.float32)
            chunk = 500
            for s0 in range(0, n_r, chunk):
                s1 = min(n_r, s0 + chunk)
                if args.corner_anchor_pvt and ((s0 // chunk) % 4 == 0):
                    a = _EXTREME_CORNER_ANCHORS[(s0 // chunk // 4) % len(_EXTREME_CORNER_ANCHORS)]
                    pvt_c = _make_anchor_pvt(tech, *a)
                else:
                    pvt_c = sample_pvt(r_rng, n_corners=1, n_devices=1, tech=tech)
                xb_c = ds.x_train[idx_r[s0:s1]]
                if args.shift_aug > 0:
                    xb_c = random_shift_28x28(xb_c, r_rng, max_shift=args.shift_aug)
                Phi[s0:s1] = runner.extract_penultimate_features(
                    xb_c, pvt_c, pvt_seed=int(r_rng.integers(1, 2**31 - 1)), pvt_scale=1.0, use_wires=True,
                )[0]
            # Solve forward-only Ridge target conductance on REAL PVT-noisy hidden voltages (ZERO backprop!)
            Phi_aug = np.hstack([Phi, np.ones((n_r, 1), dtype=np.float32)]).astype(np.float64)
            Y_oh = np.eye(10, dtype=np.float64)[ds.y_train[idx_r]]
            A = Phi_aug.T @ Phi_aug + 3.0 * np.eye(d_feat + 1, dtype=np.float64)
            W_sol = np.linalg.solve(A, Phi_aug.T @ Y_oh)
            net.apply_readout_weights(W_sol[:-1], W_sol[-1], keep_frac=args.pvt_ridge_keep)
            runner.sync_to_gpu(reset_adam=True)
            chk_pvt = sample_pvt(np.random.default_rng(777), n_corners=1, n_devices=1, tech=tech)
            o_init = runner.eval_batch(ds.x_test[:1000], ds.y_test[:1000], chk_pvt, pvt_seed=888, logit_scale=args.logit_start)
            fs_pvt = _make_anchor_pvt(tech, -3.0, +3.0, -20.0, 0.90)
            o_fs = runner.eval_batch(ds.x_test[:1000], ds.y_test[:1000], fs_pvt, pvt_seed=889, logit_scale=args.logit_start)
            print(
                f"[{tag} ({n_r} imgs, {time.perf_counter()-t_r0:.1f}s)] "
                f"1k-Test RandPVT={100*o_init['acc'][0]:.2f}% | FS@-20C@0.9V={100*o_fs['acc'][0]:.2f}% | "
                f"CE={o_init['ce'][0]:.4f} E={o_init['energy_fJ'][0]/1e3:.1f}pJ D={o_init['delay_ns'][0]:.1f}ns | "
                f"active_params={net.n_params_active:,}",
                flush=True,
            )

        if not args.resume_from and args.pvt_ridge_init > 0 and len(specs) > 1:
            _run_forward_pvt_ridge("PVT-RIDGE FORWARD INIT", 31415)

        hidden_end_p = net.descs[-1].xbar_param_off if len(net.descs) > 1 else len(net.active)

        def prefix_batch_fn(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
            return ds.sample_stratified_batch(rng, per_class=args.prefix_per_class_batch, split="train")

        # === STAGE A: Corner-Aware Hidden PVT Bias & Inverter Hardening (fixes FS/SF/SS worst-die!) ===
        if args.harden_pvt_steps > 0 and len(net.descs) > 1:
            hmask = net.build_hidden_bias_inv_mask()
            print(
                f"\n--- Stage A: Corner-Aware PVT Bias & Inverter Hardening "
                f"({args.harden_pvt_steps} steps, pairs={args.harden_pairs}, k_pvt=4 anchored, "
                f"B={10*args.prefix_per_class_batch}, tuned_params={int(hmask.sum()):,}) ---",
                flush=True,
            )
            runner.set_es_mask(hmask)
            runner.sync_to_gpu(reset_adam=True)
            dt_h, sol_h = train_conv_stage(
                runner, prefix_batch_fn,
                n_steps=args.harden_pvt_steps, n_pairs=args.harden_pairs, k_pvt=4,
                sigma_start=0.09, sigma_end=0.025,
                lr_start=0.055, lr_end=0.012,
                logit_start=max(args.logit_start, 9.0), logit_end=args.logit_end,
                energy_weight=args.trunk_ew * 0.5, delay_weight=args.trunk_dw * 0.5,
                use_wires=True, seed=args.seed + 1111,
                log_every=max(20, args.harden_pvt_steps // 4),
                shift_aug=args.shift_aug, vdd_nom=vdd_trunk,
                per_class_es=False, freeze_prefix_layers=False,
                perturb_range_override=(0, hidden_end_p),
                corner_anchor_pvt=True, std_weight=0.85,
            )
            runner.set_es_mask(None)
            t_total += dt_h
            solves_total += sol_h
            fs_pvt = _make_anchor_pvt(tech, -3.0, +3.0, -20.0, 0.90)
            sf_pvt = _make_anchor_pvt(tech, +3.0, -3.0, 100.0, 0.90)
            o_fs = runner.eval_batch(ds.x_test[:1000], ds.y_test[:1000], fs_pvt, pvt_seed=889, logit_scale=args.logit_end)
            o_sf = runner.eval_batch(ds.x_test[:1000], ds.y_test[:1000], sf_pvt, pvt_seed=890, logit_scale=args.logit_end)
            print(
                f"  [Post-Stage-A Check] FS@-20C@0.9V={100*o_fs['acc'][0]:.2f}% (CE={o_fs['ce'][0]:.3f}) | "
                f"SF@100C@0.9V={100*o_sf['acc'][0]:.2f}% (CE={o_sf['ce'][0]:.3f})",
                flush=True,
            )

        # === STAGE B: Conv-Filter ES Co-Adaptation (breaks frozen unsupervised K-Means ceiling!) ===
        if args.conv_coadapt_steps > 0 and len(net.descs) > 1:
            n_hid_act = int(net.active[:hidden_end_p].sum())
            print(
                f"\n--- Stage B: Conv-Filter ES Co-Adaptation "
                f"({args.conv_coadapt_steps} steps, pairs={args.coadapt_pairs}, k_pvt=2 anchored, "
                f"B={10*args.prefix_per_class_batch}, hidden_params={n_hid_act:,}) ---",
                flush=True,
            )
            runner.set_es_mask(None)
            runner.sync_to_gpu(reset_adam=True)
            dt_c, sol_c = train_conv_stage(
                runner, prefix_batch_fn,
                n_steps=args.conv_coadapt_steps, n_pairs=args.coadapt_pairs, k_pvt=2,
                sigma_start=0.045, sigma_end=0.018,
                lr_start=0.025, lr_end=0.006,
                logit_start=max(args.logit_start, 9.5), logit_end=args.logit_end,
                energy_weight=args.trunk_ew, delay_weight=args.trunk_dw,
                use_wires=True, seed=args.seed + 2222,
                log_every=max(25, args.conv_coadapt_steps // 4),
                shift_aug=args.shift_aug, vdd_nom=vdd_trunk,
                per_class_es=False, freeze_prefix_layers=False,
                perturb_range_override=(0, hidden_end_p),
                corner_anchor_pvt=args.corner_anchor_pvt, std_weight=0.55,
            )
            t_total += dt_c
            solves_total += sol_c

        if (args.harden_pvt_steps > 0 or args.conv_coadapt_steps > 0) and args.reinit_readout_after_prefix and args.pvt_ridge_init > 0:
            _run_forward_pvt_ridge("POST-PREFIX PVT-RIDGE REINIT", 41415)

        if args.steps > 0:
            sig_end = args.sigma_end if args.sigma_end > 0 else (args.sigma * 0.35)
            lr_e = args.lr_end if args.lr_end > 0 else (args.lr * 0.12)
            runner.set_es_mask(None)
            runner.sync_to_gpu(reset_adam=True)
            dt, sol = train_conv_stage(
                runner, batch_fn,
                n_steps=args.steps, n_pairs=args.pairs, k_pvt=args.k_pvt,
                sigma_start=args.sigma, sigma_end=sig_end,
                lr_start=args.lr, lr_end=lr_e,
                logit_start=args.logit_start, logit_end=args.logit_end,
                energy_weight=args.trunk_ew, delay_weight=args.trunk_dw,
                use_wires=True, seed=args.seed, log_every=args.log_every,
                anneal_prune_schedule=anneal_sched,
                dst_regrow_every=args.dst_regrow_every,
                dst_regrow_frac=args.dst_regrow_frac,
                shift_aug=args.shift_aug,
                vdd_nom=vdd_trunk,
                alt_layer_es=args.alt_layer_es,
                freeze_skip_until=(int(args.freeze_skip_frac * args.steps) if args.skip_from else 0),
                per_class_es=args.per_class_es,
                freeze_prefix_layers=args.freeze_prefix,
                corner_anchor_pvt=(args.corner_anchor_pvt and not args.no_anchor_stage_c),
                std_weight=(0.55 if (args.corner_anchor_pvt and not args.no_anchor_stage_c) else 0.35),
            )
            t_total += dt
            solves_total += sol
            if args.joint_polish_steps > 0:
                print(f"\n--- Phase 1B: End-to-End Joint Polish ({args.joint_polish_steps} steps, Layer 0 + Layer 1 unfrozen) ---", flush=True)
                runner.sync_to_gpu(reset_adam=True)
                dt2, sol2 = train_conv_stage(
                    runner, batch_fn,
                    n_steps=args.joint_polish_steps, n_pairs=min(64, max(32, args.pairs // 4)), k_pvt=1,
                    sigma_start=args.sigma * 0.45, sigma_end=args.sigma * 0.15,
                    lr_start=args.lr * 0.35, lr_end=args.lr * 0.08,
                    logit_start=args.logit_end, logit_end=args.logit_end + 1.0,
                    energy_weight=args.trunk_ew, delay_weight=args.trunk_dw,
                    use_wires=True, seed=args.seed + 777, log_every=max(50, args.joint_polish_steps // 3),
                    shift_aug=args.shift_aug, vdd_nom=vdd_trunk,
                    per_class_es=args.per_class_es, freeze_prefix_layers=False,
                )
                t_total += dt2
                solves_total += sol2
            runner.sync_to_gpu(reset_adam=False)
        trunk_eval = eval_full_testset_pvt(
            runner, ds.x_test, ds.y_test,
            n_corners=args.test_corners, logit_scale=args.logit_end,
            use_wires=True, seed=99999 + args.seed, vdd_nom=vdd_trunk,
        )
        trunk_wire_mm = runner.total_wire_um / 1e3

    trunk_active = net.active.copy()
    trunk_lw = net.log_w.copy()
    trunk_ll = net.log_l.copy()

    rows = [
        {
            "child": "trunk(max-acc)",
            "vdd_nom": vdd_trunk,
            "params": net.n_params_active,
            "physT": net.n_physical_mosfets,
            "area_um2": net.physical_area_um2,
            "wire_mm": trunk_wire_mm,
            **trunk_eval,
        }
    ]
    print(
        f"\n[TRUNK FULL 10,000-IMG x {args.test_corners}-PVT TEST @ {tech.pdk_name} Vdd={vdd_trunk:.2f}V] "
        f"Mean={trunk_eval['mean_acc']:.2f}% | Worst={trunk_eval['worst_acc']:.2f}% | "
        f"P05={trunk_eval['p05_acc']:.2f}% | BestDie={trunk_eval['best_acc']:.2f}% | "
        f"CE={trunk_eval['ce']:.4f} | E={trunk_eval['energy_pJ']:.2f}pJ | D={trunk_eval['delay_ns']:.2f}ns",
        flush=True,
    )

    if args.save_prefix and (not args.resume_from or args.steps > 0 or args.harden_pvt_steps > 0 or args.conv_coadapt_steps > 0):
        os.makedirs(os.path.dirname(args.save_prefix) or ".", exist_ok=True)
        np.savez(
            f"{args.save_prefix}_trunk.npz",
            pdk=tech.pdk_name, arch=args.arch, vdd_nom=vdd_trunk, active=trunk_active, log_w=trunk_lw, log_l=trunk_ll,
        )

    # === PHASE 2: Fork Multi-Sparsity & Multi-Vdd Specialist Pareto Children ===
    if args.fork_children or args.vdd_children:
        child_specs: list[tuple[str, float, float, float, float, float]] = []
        if args.fork_children:
            child_specs.extend([
                ("child_sp40_acc", 0.40, 1.00, vdd_trunk, 0.005, 0.005),
                ("child_sp20_bal", 0.20, 0.75, vdd_trunk, 0.025, 0.030),
                ("child_sp10_eff", 0.10, 0.55, vdd_trunk, 0.065, 0.080),
                ("child_sp05_ule", 0.05, 0.35, vdd_trunk, 0.150, 0.160),
            ])
        if args.vdd_children:
            # Population spanning strong -> moderate -> near-threshold -> TRUE SUBTHRESHOLD (Vdd < Vth)!
            vth_ref = max(tech.vth_n0, tech.vth_p0)
            v_candidates = [
                round(vdd_trunk * 0.72, 2),          # Moderate-strong inversion
                round(vth_ref * 1.45, 2),            # Moderate inversion
                round(vth_ref * 1.05, 2),            # Near-threshold (Vdd ~ Vth)
                round(vth_ref * 0.78, 2),            # Subthreshold (Vdd < Vth!)
                round(max(0.16, vth_ref * 0.58), 2), # Deep subthreshold!
            ]
            seen_v = {round(vdd_trunk, 2)}
            v_unique = []
            for v in v_candidates:
                if v < vdd_trunk - 0.04 and v not in seen_v:
                    seen_v.add(v)
                    v_unique.append(v)
            k_grid = [0.25, 0.20, 0.16, 0.14, 0.12]
            c_grid = [0.85, 0.75, 0.65, 0.60, 0.55]
            ew_grid = [0.015, 0.030, 0.055, 0.080, 0.100]
            dw_grid = [0.020, 0.015, 0.010, 0.005, 0.002]
            for idx_v, cv in enumerate(v_unique):
                tag = "sub" if cv < vth_ref else "vdd"
                child_specs.append((
                    f"{tag}{cv:.2f}_sp{int(100*k_grid[idx_v]):02d}",
                    k_grid[idx_v], c_grid[idx_v], cv, ew_grid[idx_v], dw_grid[idx_v],
                ))
        for ci, (cname, kfrac, cfrac, cvdd, ew, dw) in enumerate(child_specs):
            net.active[:] = trunk_active
            net.log_w[:] = trunk_lw
            net.log_l[:] = trunk_ll
            net.prune_synapses(kfrac, conv_keep_frac=cfrac)
            print(
                f"\n--- Forked Child {ci+1}/{len(child_specs)}: {cname} "
                f"(Vdd={cvdd:.2f}V, keep={int(100*kfrac)}%, conv={int(100*cfrac)}%, ew={ew}, dw={dw}) | "
                f"params={net.n_params_active:,}, physT={net.n_physical_mosfets:,} ---",
                flush=True,
            )
            is_vdd_scaled = abs(cvdd - vdd_trunk) >= 1e-3
            use_fast_vdd_reinit = is_vdd_scaled and args.vdd_reinit and len(specs) > 1
            c_steps = args.vdd_child_steps if (is_vdd_scaled and args.vdd_child_steps > 0 and not use_fast_vdd_reinit) else args.child_steps
            c_pairs = min(64, max(32, args.pairs // 4)) if (is_vdd_scaled and args.freeze_prefix and not use_fast_vdd_reinit) else args.pairs
            with CudaConvRunner(net) as runner:
                if use_fast_vdd_reinit:
                    t_vr = time.perf_counter()
                    r_rng = np.random.default_rng(args.seed + 8000 + ci)
                    n_vr = min(len(ds.x_train), 12000)
                    idx_vr = r_rng.choice(len(ds.x_train), size=n_vr, replace=False)
                    d_feat = net.descs[-2].c_out * net.descs[-2].h_out * net.descs[-2].w_out
                    Phi_v = np.empty((n_vr, d_feat), dtype=np.float32)
                    tech_cv = replace(tech, vdd_nom=float(cvdd))
                    for s0 in range(0, n_vr, 500):
                        s1 = min(n_vr, s0 + 500)
                        pvt_c = sample_pvt(r_rng, n_corners=1, n_devices=1, tech=tech_cv)
                        Phi_v[s0:s1] = runner.extract_penultimate_features(
                            ds.x_train[idx_vr[s0:s1]], pvt_c, pvt_seed=int(r_rng.integers(1, 2**31 - 1)), pvt_scale=1.0, use_wires=True,
                        )[0]
                    Phi_aug = np.hstack([Phi_v, np.ones((n_vr, 1), dtype=np.float32)]).astype(np.float64)
                    Y_oh = np.eye(10, dtype=np.float64)[ds.y_train[idx_vr]]
                    A = Phi_aug.T @ Phi_aug + 4.0 * np.eye(d_feat + 1, dtype=np.float64)
                    W_sol = np.linalg.solve(A, Phi_aug.T @ Y_oh)
                    net.apply_readout_weights(W_sol[:-1], W_sol[-1], keep_frac=max(kfrac, 0.20))
                    runner.sync_to_gpu(reset_adam=True)
                    print(f"    [VDD={cvdd:.2f}V FORWARD-PVT REINIT ({n_vr} imgs, {time.perf_counter()-t_vr:.1f}s)] active_params={net.n_params_active:,}", flush=True)
                dt, sol = train_conv_stage(
                    runner, batch_fn,
                    n_steps=c_steps, n_pairs=c_pairs, k_pvt=args.k_pvt if not is_vdd_scaled else 1,
                    sigma_start=args.sigma * 0.55, sigma_end=args.sigma * 0.20,
                    lr_start=args.lr * 0.55, lr_end=args.lr * 0.10,
                    logit_start=args.logit_end, logit_end=args.logit_end,
                    energy_weight=ew, delay_weight=dw,
                    use_wires=True, seed=args.seed + 1000 + 100 * ci, log_every=max(40, c_steps // 2),
                    shift_aug=args.shift_aug, vdd_nom=cvdd,
                    per_class_es=args.per_class_es,
                    freeze_prefix_layers=(args.freeze_prefix and (not is_vdd_scaled or use_fast_vdd_reinit)),
                )
                t_total += dt
                solves_total += sol
                runner.sync_to_gpu(reset_adam=False)
                ev = eval_full_testset_pvt(
                    runner, ds.x_test, ds.y_test,
                    n_corners=args.test_corners, logit_scale=args.logit_end,
                    use_wires=True, seed=99999 + args.seed, vdd_nom=cvdd,
                )
                w_mm = runner.total_wire_um / 1e3
            rows.append(
                {
                    "child": cname,
                    "vdd_nom": cvdd,
                    "params": net.n_params_active,
                    "physT": net.n_physical_mosfets,
                    "area_um2": net.physical_area_um2,
                    "wire_mm": w_mm,
                    **ev,
                }
            )
            if args.save_prefix:
                np.savez(
                    f"{args.save_prefix}_{cname}.npz",
                    pdk=tech.pdk_name, arch=args.arch, vdd_nom=cvdd, active=net.active, log_w=net.log_w, log_l=net.log_l,
                )

    # === PHASE 3: Hybrid Mode — Spatial Untiling + Per-Node Inverter Unfreezing + Dead-Border Pruning! ===
    if args.hybrid_untile and len(specs) > 1:
        net.active[:] = trunk_active
        net.log_w[:] = trunk_lw
        net.log_l[:] = trunk_ll
        unet = net.untile_conv_layers(untile_invs=True)
        # Verify exact 0.00e+00 physical circuit equivalence before Hybrid pruning & evolution!
        chk_pvt = sample_pvt(np.random.default_rng(77), n_corners=1, n_devices=1, tech=tech)
        with CudaConvRunner(net) as r_tiled, CudaConvRunner(unet) as r_untiled:
            o_t = r_tiled.eval_batch(ds.x_test[:64], ds.y_test[:64], chk_pvt, pvt_seed=777, logit_scale=args.logit_end)
            o_u = r_untiled.eval_batch(ds.x_test[:64], ds.y_test[:64], chk_pvt, pvt_seed=777, logit_scale=args.logit_end)
            ce_diff = abs(float(o_t["ce"][0]) - float(o_u["ce"][0]))
            print(f"\n[HYBRID UNTILE+INV VERIFY] tiled vs untiled CE diff = {ce_diff:.2e} (exact!)", flush=True)
            assert ce_diff < 1e-5, f"Untile mismatch: {ce_diff}"

        # Hybrid Child 1: Lossless backward fanout + dark-border pixel deletion + high-acc per-tile ES polish!
        # Hybrid Child 2: Aggressive untiled pruning + low-energy/delay per-tile ES!
        for hi, (hname, pre_keep, pre_conv, hkeep, ew, dw) in enumerate([
            ("hybrid_border", 1.00, 1.00, 0.85, 0.015, 0.020),
            ("hybrid_unt_eff", 0.35, 0.85, 0.55, 0.060, 0.070),
            ("hybrid_unt_ule", 0.18, 0.70, 0.35, 0.140, 0.160),
        ]):
            net.active[:] = trunk_active
            net.log_w[:] = trunk_lw
            net.log_l[:] = trunk_ll
            if pre_keep < 0.999 or pre_conv < 0.999:
                net.prune_synapses(pre_keep, conv_keep_frac=pre_conv)
            hnet = net.untile_conv_layers(untile_invs=True)
            p0_phys = hnet.n_physical_mosfets
            bstats = hnet.prune_dead_spatial_border(ds.x_train, ink_q995_thresh=0.01)
            mid = max(20, args.hybrid_steps // 2)
            print(
                f"\n--- Hybrid Untiled Child {hi+1}: {hname} (border_pruned: invs={bstats['pruned_invs']:,}, "
                f"neurons={bstats['pruned_neurons']:,}, syn={bstats['pruned_syn']:,} | physT {p0_phys:,} -> {hnet.n_physical_mosfets:,}) ---",
                flush=True,
            )
            with CudaConvRunner(hnet) as runner:
                dt, sol = train_conv_stage(
                    runner, batch_fn,
                    n_steps=args.hybrid_steps, n_pairs=args.hybrid_pairs, k_pvt=1,
                    sigma_start=args.sigma * 0.40, sigma_end=args.sigma * 0.12,
                    lr_start=args.lr * 0.40, lr_end=args.lr * 0.08,
                    logit_start=args.logit_end, logit_end=args.logit_end,
                    energy_weight=ew, delay_weight=dw,
                    use_wires=True, seed=args.seed + 5000 + 100 * hi, log_every=max(40, args.hybrid_steps // 2),
                    anneal_prune_schedule=([(mid, hkeep)] if hkeep < 0.99 else None),
                    shift_aug=args.shift_aug, vdd_nom=vdd_trunk,
                    per_class_es=args.per_class_es, freeze_prefix_layers=False,
                )
                t_total += dt
                solves_total += sol
                # Final lossless dead-fanout cleanup after mid-prune!
                runner.sync_from_gpu()
                bstats2 = hnet.prune_dead_spatial_border(ds.x_train, ink_q995_thresh=0.01)
                runner.sync_to_gpu(reset_adam=False)
                print(
                    f"    [Post-Hybrid Dead-Fanout Cleanup] invs={bstats2['pruned_invs']:,}, "
                    f"neurons={bstats2['pruned_neurons']:,}, final_physT={hnet.n_physical_mosfets:,}",
                    flush=True,
                )
                ev = eval_full_testset_pvt(
                    runner, ds.x_test, ds.y_test,
                    n_corners=args.test_corners, logit_scale=args.logit_end,
                    use_wires=True, seed=99999 + args.seed, vdd_nom=vdd_trunk,
                )
                w_mm = runner.total_wire_um / 1e3
            rows.append(
                {
                    "child": hname,
                    "vdd_nom": vdd_trunk,
                    "params": hnet.n_params_active,
                    "physT": hnet.n_physical_mosfets,
                    "area_um2": hnet.physical_area_um2,
                    "wire_mm": w_mm,
                    **ev,
                }
            )
            if args.save_prefix:
                np.savez(
                    f"{args.save_prefix}_{hname}.npz",
                    pdk=tech.pdk_name, arch=args.arch, vdd_nom=vdd_trunk, untiled=1, active=hnet.active, log_w=hnet.log_w, log_l=hnet.log_l,
                )

    errs = np.array([r["ce"] + 0.5 * r["std_ce"] for r in rows])
    log_e = np.log10(np.maximum([r["energy_pJ"] * 1e3 for r in rows], 0.1))
    log_d = np.log10(np.maximum([r["delay_ns"] for r in rows], 0.05))
    hv3 = compute_hypervolume_3d(errs, log_e, log_d, ref_err=dead_error_threshold(10), ref_log_e=8.0, ref_log_d=4.5)

    print(
        f"\n================ {tech.pdk_name.upper()} / {args.arch.upper()} OFFICIAL 10,000-IMG x {args.test_corners}-PVT 3D PARETO "
        f"(HV3D={hv3:.3f} | wall={t_total:.1f}s) ================"
    )
    print(
        f"{'Child':<16s} {'Vdd':>5s} {'Params':>7s} {'PhysT':>7s} {'Mean%':>7s} {'Worst%':>7s} {'P05%':>7s} "
        f"{'CE':>7s} {'E(pJ)':>10s} {'P(mW)':>8s} {'D(ns)':>7s} {'Wire(mm)':>9s}"
    )
    for r in rows:
        print(
            f"{r['child']:<16s} {r['vdd_nom']:5.2f} {r['params']:7d} {r['physT']:7d} {r['mean_acc']:7.2f} "
            f"{r['worst_acc']:7.2f} {r['p05_acc']:7.2f} {r['ce']:7.4f} "
            f"{r['energy_pJ']:10.2f} {r['power_mW']:8.2f} {r['delay_ns']:7.2f} {r['wire_mm']:9.2f}"
        )


if __name__ == "__main__":
    main()
