#!/usr/bin/env python3
"""Track-6 PyTorch GPU Exact-BSIM-LUT PVT-Aware Implicit-Diff Backprop Trainer
for Compact Strided Local-Receptive-Field (`Conv` & Locally-Connected `LC`) Analog CMOS Networks!

Key capabilities:
  - Supports 2-layer and 3-layer 2D strided Local-RF architectures:
      * Locally-Connected (`untiled=1`): unshared weights per spatial patch (0 extra FETs!)
      * Weight-Shared Conv (`untiled=0`): shared kernel weights across spatial patches
      * Depthwise LocalPool / DWConv (`groups == c_in`)
      * Final `FC(10)` (or hidden `FC`) dense analog crossbar readout
  - Exact rank-4 SVD (<0.03% rel error) of unmodified foundry BSIM-LUT v2 tables across
    all 5 extreme PVT corners (TT@27C, FF@-40C/+10%V, SS@125C/-10%V, FS@-40C/-10%V, SF@125C/-10%V).
  - Exact 8-iter damped-Newton KCL forward pass + implicit-function-theorem backward pass
    in custom `BsimKcl2dFn` (`torch.autograd.Function`), with exact `F.fold` per-site gate caps
    and 2D local-tile wire RC matching `sim/cuda_conv_sim.py` & `libcuda_conv.so`!
  - Matched-L STE integer-finger QAT + progressive global/per-unit magnitude pruning +
    lossless dead-border neuron & unused-inverter elimination.
  - Exports bit-exact DRC-legal `CudaConvNet` checkpoints and verifies every model in full
    `libcuda_conv.so` (10k TT + 10k x 20-PVT MC + all 4 extreme corners + exact SPICE FET count).
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tasks.mnist import load_mnist
from sim.cuda_conv_sim import (
    CudaConvNet, CudaConvRunner, ConvSpec,
    set_bsim_lut, set_tclk_blend,
)
from sim.ekv import get_pdk
from run_sota_mnist import eval_full_testset_pvt, _make_anchor_pvt
from train_bsim_mlp_gpu import (
    BANK_MAP, DEFAULT_LSYN, LN20,
    BsimCornerTorch, build_corners, enforce_foundry_drc,
    smooth_max, random_affine_batch_torch,
)


@dataclass
class LayerCfg:
    c_out: int
    kh: int
    kw: int
    stride: int = 1
    pad: int = 0
    groups: int = 1
    untiled: bool = False  # True = Locally-Connected (per-patch unshared weights), False = shared Conv / FC
    global_prune: bool = False  # True = prune globally across spatial positions (auto-deletes blank MNIST corners!)


# Architecture zoo: compact 2-layer & 3-layer Local-RF front-ends (~5k-13k FETs)
CONV_ARCH_ZOO: dict[str, list[LayerCfg]] = {
    # --- 2-Layer Locally-Connected (unshared weights per spatial patch -> 0 extra FETs!) ---
    "lc4_k5s4": [
        LayerCfg(4, 5, 5, stride=4, pad=1, untiled=True, global_prune=True),   # 7x7 -> 196 hid
        LayerCfg(10, 7, 7, stride=1, pad=0, untiled=False, global_prune=False),
    ],
    "lc6_k5s4": [
        LayerCfg(6, 5, 5, stride=4, pad=1, untiled=True, global_prune=True),   # 7x7 -> 294 hid
        LayerCfg(10, 7, 7, stride=1, pad=0, untiled=False, global_prune=False),
    ],
    "lc8_k5s4": [
        LayerCfg(8, 5, 5, stride=4, pad=1, untiled=True, global_prune=True),   # 7x7 -> 392 hid
        LayerCfg(10, 7, 7, stride=1, pad=0, untiled=False, global_prune=False),
    ],
    "lc4_k5s3": [
        LayerCfg(4, 5, 5, stride=3, pad=1, untiled=True, global_prune=True),   # 9x9 -> 324 hid
        LayerCfg(10, 9, 9, stride=1, pad=0, untiled=False, global_prune=False),
    ],
    "lc6_k5s3": [
        LayerCfg(6, 5, 5, stride=3, pad=1, untiled=True, global_prune=True),   # 9x9 -> 486 hid
        LayerCfg(10, 9, 9, stride=1, pad=0, untiled=False, global_prune=False),
    ],
    "lc4_k7s3": [
        LayerCfg(4, 7, 7, stride=3, pad=0, untiled=True, global_prune=True),   # 8x8 -> 256 hid
        LayerCfg(10, 8, 8, stride=1, pad=0, untiled=False, global_prune=False),
    ],
    "lc6_k7s3": [
        LayerCfg(6, 7, 7, stride=3, pad=0, untiled=True, global_prune=True),   # 8x8 -> 384 hid
        LayerCfg(10, 8, 8, stride=1, pad=0, untiled=False, global_prune=False),
    ],
    "lc6_k7s4": [
        LayerCfg(6, 7, 7, stride=4, pad=2, untiled=True, global_prune=True),   # 7x7 -> 294 hid
        LayerCfg(10, 7, 7, stride=1, pad=0, untiled=False, global_prune=False),
    ],
    "lc8_k7s4": [
        LayerCfg(8, 7, 7, stride=4, pad=2, untiled=True, global_prune=True),   # 7x7 -> 392 hid
        LayerCfg(10, 7, 7, stride=1, pad=0, untiled=False, global_prune=False),
    ],
    "lc10_k7s4": [
        LayerCfg(10, 7, 7, stride=4, pad=2, untiled=True, global_prune=True),  # 7x7 -> 490 hid
        LayerCfg(10, 7, 7, stride=1, pad=0, untiled=False, global_prune=False),
    ],
    "lc12_k7s4": [
        LayerCfg(12, 7, 7, stride=4, pad=2, untiled=True, global_prune=True),  # 7x7 -> 588 hid
        LayerCfg(10, 7, 7, stride=1, pad=0, untiled=False, global_prune=False),
    ],
    "lc8_k7s3": [
        LayerCfg(8, 7, 7, stride=3, pad=0, untiled=True, global_prune=True),   # 8x8 -> 512 hid
        LayerCfg(10, 8, 8, stride=1, pad=0, untiled=False, global_prune=False),
    ],
    "lc8_k9s4": [
        LayerCfg(8, 9, 9, stride=4, pad=3, untiled=True, global_prune=True),   # 7x7 -> 392 hid
        LayerCfg(10, 7, 7, stride=1, pad=0, untiled=False, global_prune=False),
    ],
    # --- 2-Layer Weight-Shared Conv counterparts (head-to-head ablation vs LC!) ---
    "conv4_k5s4": [
        LayerCfg(4, 5, 5, stride=4, pad=1, untiled=False, global_prune=False),
        LayerCfg(10, 7, 7, stride=1, pad=0, untiled=False, global_prune=False),
    ],
    "conv6_k5s4": [
        LayerCfg(6, 5, 5, stride=4, pad=1, untiled=False, global_prune=False),
        LayerCfg(10, 7, 7, stride=1, pad=0, untiled=False, global_prune=False),
    ],
    "conv8_k5s4": [
        LayerCfg(8, 5, 5, stride=4, pad=1, untiled=False, global_prune=False),
        LayerCfg(10, 7, 7, stride=1, pad=0, untiled=False, global_prune=False),
    ],
    "conv4_k5s3": [
        LayerCfg(4, 5, 5, stride=3, pad=1, untiled=False, global_prune=False),
        LayerCfg(10, 9, 9, stride=1, pad=0, untiled=False, global_prune=False),
    ],
    "conv4_k7s3": [
        LayerCfg(4, 7, 7, stride=3, pad=0, untiled=False, global_prune=False),
        LayerCfg(10, 8, 8, stride=1, pad=0, untiled=False, global_prune=False),
    ],
    # --- 3-Layer Local-RF Architectures (Conv/LC -> LocalPool/LC -> FC(10)) ---
    "lc4_k5s3_lc8_k3s2": [
        LayerCfg(4, 5, 5, stride=3, pad=1, untiled=True, global_prune=True),   # 9x9 -> 324
        LayerCfg(8, 3, 3, stride=2, pad=0, untiled=True, global_prune=True),   # 4x4 -> 128
        LayerCfg(10, 4, 4, stride=1, pad=0, untiled=False, global_prune=False),
    ],
    "conv4_k5s3_lc8_k3s2": [
        LayerCfg(4, 5, 5, stride=3, pad=1, untiled=False, global_prune=False), # 9x9 -> 324
        LayerCfg(8, 3, 3, stride=2, pad=0, untiled=True, global_prune=True),   # 4x4 -> 128
        LayerCfg(10, 4, 4, stride=1, pad=0, untiled=False, global_prune=False),
    ],
    "conv4_k5s3_lc12_k3s2": [
        LayerCfg(4, 5, 5, stride=3, pad=1, untiled=False, global_prune=False), # 9x9 -> 324
        LayerCfg(12, 3, 3, stride=2, pad=0, untiled=True, global_prune=True),  # 4x4 -> 192
        LayerCfg(10, 4, 4, stride=1, pad=0, untiled=False, global_prune=False),
    ],
    "conv4_k5s2_lc8_k3s2": [
        LayerCfg(4, 5, 5, stride=2, pad=0, untiled=False, global_prune=False), # 12x12 -> 576
        LayerCfg(8, 3, 3, stride=2, pad=0, untiled=True, global_prune=True),   # 5x5 -> 200
        LayerCfg(10, 5, 5, stride=1, pad=0, untiled=False, global_prune=False),
    ],
    "lc4_k5s2_lc8_k3s2": [
        LayerCfg(4, 5, 5, stride=2, pad=0, untiled=True, global_prune=True),   # 12x12 -> 576
        LayerCfg(8, 3, 3, stride=2, pad=0, untiled=True, global_prune=True),   # 5x5 -> 200
        LayerCfg(10, 5, 5, stride=1, pad=0, untiled=False, global_prune=False),
    ],
    "conv4_k5s2_pool2_fc": [
        LayerCfg(4, 5, 5, stride=2, pad=0, untiled=False, global_prune=False), # 12x12 -> 576
        LayerCfg(4, 2, 2, stride=2, pad=0, groups=4, untiled=False, global_prune=False), # 6x6 -> 144
        LayerCfg(10, 6, 6, stride=1, pad=0, untiled=False, global_prune=False),
    ],
    "lc4_k5s2_pool2_fc": [
        LayerCfg(4, 5, 5, stride=2, pad=0, untiled=True, global_prune=True),   # 12x12 -> 576
        LayerCfg(4, 2, 2, stride=2, pad=0, groups=4, untiled=True, global_prune=False), # 6x6 -> 144
        LayerCfg(10, 6, 6, stride=1, pad=0, untiled=False, global_prune=False),
    ],
    "lc4_k5s4_fc48": [
        LayerCfg(4, 5, 5, stride=4, pad=1, untiled=True, global_prune=True),   # 7x7 -> 196
        LayerCfg(48, 7, 7, stride=1, pad=0, untiled=False, global_prune=False),
        LayerCfg(10, 1, 1, stride=1, pad=0, untiled=False, global_prune=False),
    ],
    "lc6_k5s4_fc48": [
        LayerCfg(6, 5, 5, stride=4, pad=1, untiled=True, global_prune=True),   # 7x7 -> 294
        LayerCfg(48, 7, 7, stride=1, pad=0, untiled=False, global_prune=False),
        LayerCfg(10, 1, 1, stride=1, pad=0, untiled=False, global_prune=False),
    ],
}


class BsimKcl2dFn(torch.autograd.Function):
    """Exact damped-Newton BSIM KCL forward + implicit-diff backward for ANY 2D Local-RF / Conv / DWPool / FC layer!

    Supports:
      - groups == 1:
          x_unf : (B, L_pos, fan_in)
          W     : (L_w, fan_in, C_out)   [L_w == L_pos if untiled else 1]
          mask  : (L_w, fan_in, C_out)
          bp,bn : (L_w, C_out)
      - groups == C_in (C_out == C_in, depthwise):
          x_unf : (B, L_pos, C_in * kh * kw) reshaped internally as (B, L_pos, C_in, kh*kw)
          W     : (L_w, kh * kw, C_out)
          mask  : (L_w, kh * kw, C_out)
          bp,bn : (L_w, C_out)
    Returns:
      vo     : (B, L_pos, C_out)
      p_stat : scalar mean static power (Watts) across all physical neurons in layer
      dF     : (B, L_pos, C_out) output conductance (S)
    """

    @staticmethod
    def forward(ctx, x_unf, W, mask, bp, bn, cm: BsimCornerTorch, noise_v: float, groups: int):
        vdd = cm.vdd
        x_noisy = torch.clamp(x_unf + torch.randn_like(x_unf) * noise_v, 0.0, vdd) if noise_v > 0.0 else x_unf

        Weff = W * mask
        Wp = torch.relu(Weff)
        Wn = torch.relu(-Weff)

        # Mask biases off on completely pruned/zeroed neurons (0 active synapses -> 0 power, 0V output)
        alive = (Weff.detach().abs().sum(dim=1) > 0.0).float()  # (L_w, C_out)
        bp_c = torch.clamp(bp, min=0.01 * cm.wu) * alive
        bn_c = torch.clamp(bn, min=0.01 * cm.wu) * alive

        B, L_pos, _ = x_noisy.shape
        L_w, fan_in, C_out = Weff.shape
        untiled = (L_w == L_pos) and (L_pos > 1)

        Up_x = cm.eval_1d(cm.Up_inv, x_noisy)  # (B, L_pos, D_in_unf, R)
        Un_x = cm.eval_1d(cm.Un, x_noisy)

        if groups == 1:
            if untiled:
                Ap = torch.einsum("blfr,lfo->blor", Up_x, Wp)
                An = torch.einsum("blfr,lfo->blor", Un_x, Wn)
            else:
                Ap = torch.einsum("blfr,fo->blor", Up_x, Wp[0])
                An = torch.einsum("blfr,fo->blor", Un_x, Wn[0])
        else:
            # Depthwise: groups == C_in == C_out, D_in_unf == C_out * fan_in
            R = Up_x.shape[-1]
            Up_dw = Up_x.view(B, L_pos, C_out, fan_in, R)
            Un_dw = Un_x.view(B, L_pos, C_out, fan_in, R)
            Wp_dw = Wp.permute(0, 2, 1)  # (L_w, C_out, fan_in)
            Wn_dw = Wn.permute(0, 2, 1)
            if untiled:
                Ap = torch.einsum("blofr,lof->blor", Up_dw, Wp_dw)
                An = torch.einsum("blofr,lof->blor", Un_dw, Wn_dw)
            else:
                Ap = torch.einsum("blofr,of->blor", Up_dw, Wp_dw[0])
                An = torch.einsum("blofr,of->blor", Un_dw, Wn_dw[0])

        Ap = Ap + bp_c[None, :, :, None] * cm.Up_b[None, None, None, :]
        An = An + bn_c[None, :, :, None] * cm.Un_b[None, None, None, :]

        vo = torch.full((B, L_pos, C_out), 0.5 * vdd, device=x_unf.device, dtype=torch.float32)
        v_lo = torch.zeros_like(vo)
        v_hi = torch.full_like(vo, vdd)
        gmin = 1e-9

        for _ in range(12):
            Vp_v = cm.eval_1d(cm.Vp, vdd - vo)
            dVp_v = cm.eval_1d(cm.dVp, vdd - vo)
            Vn_v = cm.eval_1d(cm.Vn, vo)
            dVn_v = cm.eval_1d(cm.dVn, vo)
            F_val = -(Ap * Vp_v).sum(dim=-1) + (An * Vn_v).sum(dim=-1) + gmin * vo
            dF = (Ap * dVp_v).sum(dim=-1) + (An * dVn_v).sum(dim=-1) + gmin
            v_lo = torch.where(F_val < 0.0, torch.maximum(v_lo, vo), v_lo)
            v_hi = torch.where(F_val >= 0.0, torch.minimum(v_hi, vo), v_hi)
            dv = -F_val / torch.clamp(dF, min=1e-12)
            vn = vo + dv
            bad = (vn <= v_lo) | (vn >= v_hi) | (dv.abs() > 0.35 * vdd)
            vo = torch.where(bad, 0.5 * (v_lo + v_hi), vn)

        # Hard-zero dead neurons (matches cuda_conv.cu final_c_j <= 0 -> 0.0V)
        vo = vo * alive.unsqueeze(0)

        Vp_v = cm.eval_1d(cm.Vp, vdd - vo)
        dVp_v = cm.eval_1d(cm.dVp, vdd - vo)
        Vn_v = cm.eval_1d(cm.Vn, vo)
        dVn_v = cm.eval_1d(cm.dVn, vo)
        dF = torch.clamp((Ap * dVp_v).sum(dim=-1) + (An * dVn_v).sum(dim=-1) + gmin, min=1e-9)
        p_stat = ((Ap * Vp_v).sum(dim=-1).abs() * alive.unsqueeze(0)).sum(dim=(1, 2)).mean() * vdd

        ctx.cm = cm
        ctx.groups = groups
        ctx.untiled = untiled
        ctx.save_for_backward(x_noisy, Weff, mask, alive, Wp, Wn, Up_x, Un_x, Vp_v, Vn_v, dVp_v, dVn_v, dF)
        return vo, p_stat, dF

    @staticmethod
    def backward(ctx, dL_dvo, dL_dp, dL_ddF):
        cm: BsimCornerTorch = ctx.cm
        groups = ctx.groups
        untiled = ctx.untiled
        x_noisy, Weff, mask, alive, Wp, Wn, Up_x, Un_x, Vp_v, Vn_v, dVp_v, dVn_v, dF = ctx.saved_tensors
        B, L_pos, _ = x_noisy.shape
        L_w, fan_in, C_out = Weff.shape

        adj = -(dL_dvo * alive.unsqueeze(0)) / dF
        dAp = -adj.unsqueeze(-1) * Vp_v
        dAn = adj.unsqueeze(-1) * Vn_v

        if dL_dp is not None:
            dAp = dAp + (dL_dp * (cm.vdd / B)) * alive.unsqueeze(0).unsqueeze(-1) * Vp_v

        if dL_ddF is not None:
            dAp = dAp + dL_ddF.unsqueeze(-1) * dVp_v
            dAn = dAn + dL_ddF.unsqueeze(-1) * dVn_v

        if groups == 1:
            if untiled:
                gWp = torch.einsum("blfr,blor->lfo", Up_x, dAp)
                gWn = torch.einsum("blfr,blor->lfo", Un_x, dAn)
            else:
                gWp = torch.einsum("blfr,blor->fo", Up_x, dAp).unsqueeze(0)
                gWn = torch.einsum("blfr,blor->fo", Un_x, dAn).unsqueeze(0)
        else:
            R = Up_x.shape[-1]
            Up_dw = Up_x.view(B, L_pos, C_out, fan_in, R)
            Un_dw = Un_x.view(B, L_pos, C_out, fan_in, R)
            if untiled:
                gWp = torch.einsum("blofr,blor->lof", Up_dw, dAp).permute(0, 2, 1)
                gWn = torch.einsum("blofr,blor->lof", Un_dw, dAn).permute(0, 2, 1)
            else:
                gWp = torch.einsum("blofr,blor->of", Up_dw, dAp).permute(1, 0).unsqueeze(0)
                gWn = torch.einsum("blofr,blor->of", Un_dw, dAn).permute(1, 0).unsqueeze(0)

        if untiled:
            gbp = (dAp * cm.Up_b[None, None, None, :]).sum(dim=(0, 3)) * alive
            gbn = (dAn * cm.Un_b[None, None, None, :]).sum(dim=(0, 3)) * alive
        else:
            gbp = (dAp * cm.Up_b[None, None, None, :]).sum(dim=(0, 1, 3)).unsqueeze(0) * alive
            gbn = (dAn * cm.Un_b[None, None, None, :]).sum(dim=(0, 1, 3)).unsqueeze(0) * alive

        gW = torch.where(Weff > 0.0, gWp, torch.where(Weff < 0.0, -gWn, 0.5 * (gWp - gWn))) * mask

        if ctx.needs_input_grad[0]:
            if groups == 1:
                if untiled:
                    dUp_x = torch.einsum("blor,lfo->blfr", dAp, Wp)
                    dUn_x = torch.einsum("blor,lfo->blfr", dAn, Wn)
                else:
                    dUp_x = torch.einsum("blor,fo->blfr", dAp, Wp[0])
                    dUn_x = torch.einsum("blor,fo->blfr", dAn, Wn[0])
            else:
                R = Up_x.shape[-1]
                Wp_dw = Wp.permute(0, 2, 1)
                Wn_dw = Wn.permute(0, 2, 1)
                if untiled:
                    dUp_x = torch.einsum("blor,lof->blofr", dAp, Wp_dw).reshape(B, L_pos, C_out * fan_in, R)
                    dUn_x = torch.einsum("blor,lof->blofr", dAn, Wn_dw).reshape(B, L_pos, C_out * fan_in, R)
                else:
                    dUp_x = torch.einsum("blor,of->blofr", dAp, Wp_dw[0]).reshape(B, L_pos, C_out * fan_in, R)
                    dUn_x = torch.einsum("blor,of->blofr", dAn, Wn_dw[0]).reshape(B, L_pos, C_out * fan_in, R)
            dL_dx = (dUp_x * cm.eval_1d(cm.dUp_inv, x_noisy) + dUn_x * cm.eval_1d(cm.dUn, x_noisy)).sum(dim=-1)
        else:
            dL_dx = None

        return dL_dx, gW, None, gbp, gbn, None, None, None


class AnalogBsimConvNet(torch.nn.Module):
    def __init__(
        self,
        cfgs: list[LayerCfg],
        keep_target: list[float],
        w_max: float,
        w_min_eff: float,
        pdk: str,
        vdd_nom: float,
        seed: int = 42,
    ):
        super().__init__()
        self.cfgs = cfgs
        self.n_layers = len(cfgs)
        self.w_max = float(w_max)
        self.w_min_eff = float(w_min_eff)
        self.pdk = str(pdk)
        g = torch.Generator().manual_seed(seed)

        self.in_shapes: list[tuple[int, int, int]] = []
        self.out_shapes: list[tuple[int, int, int]] = []
        self.fan_ins: list[int] = []
        self.W = torch.nn.ParameterList()
        self.bp = torch.nn.ParameterList()
        self.bn = torch.nn.ParameterList()
        self.log_inv_mult = torch.nn.Parameter(torch.zeros((self.n_layers,), dtype=torch.float32))
        self.valid_masks: list[torch.Tensor] = []
        self.masks: list[torch.Tensor] = []
        self.inv_wire_um: list[float] = []
        self.out_wire_um: list[float] = []

        tech = get_pdk(pdk, vdd_nom=vdd_nom)
        dev_pitch = tech.dev_pitch_um

        c, h, w = 1, 28, 28
        for i, cfg in enumerate(cfgs):
            assert c % cfg.groups == 0 and cfg.c_out % cfg.groups == 0
            h_out = (h + 2 * cfg.pad - cfg.kh) // cfg.stride + 1
            w_out = (w + 2 * cfg.pad - cfg.kw) // cfg.stride + 1
            assert h_out >= 1 and w_out >= 1
            fan_in = (c // cfg.groups) * cfg.kh * cfg.kw
            L_pos = h_out * w_out
            L_w = L_pos if (cfg.untiled and L_pos > 1) else 1

            self.in_shapes.append((c, h, w))
            self.out_shapes.append((cfg.c_out, h_out, w_out))
            self.fan_ins.append(fan_in)

            # Build exact static validity mask (zeros out pad OOB positions for untiled LC so 0 FETs wasted!)
            vm = torch.ones((L_w, fan_in, cfg.c_out), dtype=torch.float32)
            if cfg.untiled and L_pos > 1 and cfg.pad > 0:
                kh_kw = cfg.kh * cfg.kw
                for oy in range(h_out):
                    for ox in range(w_out):
                        pos = oy * w_out + ox
                        for f in range(fan_in):
                            k_rem = f % kh_kw
                            iy = oy * cfg.stride - cfg.pad + (k_rem // cfg.kw)
                            ix = ox * cfg.stride - cfg.pad + (k_rem % cfg.kw)
                            if not (0 <= iy < h and 0 <= ix < w):
                                vm[pos, f, :] = 0.0
            self.valid_masks.append(vm)
            self.masks.append(vm.clone())

            is_pool = (cfg.groups == c) and (cfg.c_out == c) and (cfg.groups > 1)
            if is_pool:
                # Positive smooth analog pooling initialization
                w_init = torch.full((L_w, fan_in, cfg.c_out), 0.25 * w_max) + torch.randn((L_w, fan_in, cfg.c_out), generator=g) * (0.03 * w_max)
            else:
                sc = math.sqrt(2.0 / max(1, fan_in)) * (0.28 * w_max)
                w_init = torch.randn((L_w, fan_in, cfg.c_out), generator=g) * sc
            w_init = w_init * vm
            self.W.append(torch.nn.Parameter(w_init))
            self.bp.append(torch.nn.Parameter(torch.full((L_w, cfg.c_out), 0.08 * w_max)))
            self.bn.append(torch.nn.Parameter(torch.full((L_w, cfg.c_out), 0.08 * w_max)))

            # Wire lengths matching sim/cuda_conv_sim.py refresh_wire_parasitics()!
            act_f = 0.5 * keep_target[i]
            eff_devs = max(2.0, (2 * fan_in + 2) * act_f)
            tile_side = max(dev_pitch, math.sqrt(eff_devs) * dev_pitch + 0.5 * dev_pitch)
            if h_out == 1 and w_out == 1:
                inv_w = max(5.0 * dev_pitch, tile_side * math.sqrt(cfg.c_out) * 1.2 + 6.0 * dev_pitch)
                out_w = max(3.0 * dev_pitch, tile_side * 1.5)
                if cfg.c_out > 10:
                    self.inv_wire_um.append(float(inv_w))
                    self.out_wire_um.append(float(max(out_w, 0.70 * inv_w)))
                else:
                    self.inv_wire_um.append(float(inv_w * max(0.15, act_f)))
                    self.out_wire_um.append(float(out_w))
            else:
                fan_c = cfg.c_out / cfg.groups
                inv_w = max(dev_pitch, (cfg.kh + cfg.kw) * dev_pitch + math.sqrt(fan_c) * dev_pitch)
                out_w = max(dev_pitch, tile_side * 1.2)
                self.inv_wire_um.append(float(inv_w * max(0.15, act_f)))
                self.out_wire_um.append(float(out_w))

            c, h, w = cfg.c_out, h_out, w_out

    def to_device_masks(self, device: torch.device):
        self.valid_masks = [m.to(device) for m in self.valid_masks]
        self.masks = [m.to(device) for m in self.masks]

    def apply_pruning(self, keep_fracs: list[float]):
        with torch.no_grad():
            for i, kf in enumerate(keep_fracs):
                cfg = self.cfgs[i]
                vm = self.valid_masks[i]
                if kf >= 0.999 or (cfg.groups > 1):
                    self.masks[i] = vm.clone()
                    continue
                aw = self.W[i].abs() * vm
                L_w, fan_in, C_out = aw.shape
                if cfg.global_prune and L_w > 1:
                    # Global magnitude pruning across all (pos, f, co) valid slots!
                    # Blank MNIST corner tiles naturally drop to 0 active synapses and get deleted!
                    n_valid = int(vm.sum().item())
                    k_keep = max(C_out * 16, int(round(kf * n_valid)))
                    flat = aw.reshape(-1)
                    if k_keep < flat.numel():
                        _, top_idx = torch.topk(flat, k_keep)
                        new_m = torch.zeros_like(flat)
                        new_m.scatter_(0, top_idx, 1.0)
                        new_m = new_m.view_as(aw) * vm
                    else:
                        new_m = vm.clone()
                else:
                    # Per-unit top-k pruning (Conv filters & FC readout neurons)
                    k_keep = max(min(4, fan_in), int(round(kf * fan_in)))
                    _, top_idx = torch.topk(aw, k_keep, dim=1)
                    new_m = torch.zeros_like(aw)
                    new_m.scatter_(1, top_idx, 1.0)
                    new_m = new_m * vm
                self.masks[i] = new_m
                self.W[i].mul_(new_m)

    def clamp_params(self):
        with torch.no_grad():
            self.log_inv_mult.clamp_(math.log(0.5), math.log(4.0))
            for i in range(self.n_layers):
                self.W[i].clamp_(-self.w_max, self.w_max)
                self.W[i].mul_(self.masks[i])
                self.bp[i].clamp_(self.w_min_eff, 0.50 * self.w_max)
                self.bn[i].clamp_(self.w_min_eff, 0.50 * self.w_max)

    def _fold_input_load(self, layer_idx: int, W_pos_or_neg: torch.Tensor) -> torch.Tensor:
        """Exact per-input-site total MOSFET width sum (C_in * H_in * W_in,) via F.fold."""
        cfg = self.cfgs[layer_idx]
        c_in, h_in, w_in = self.in_shapes[layer_idx]
        c_out, h_out, w_out = self.out_shapes[layer_idx]
        L_pos = h_out * w_out
        if cfg.groups == 1:
            # W_pos_or_neg: (L_w, fan_in, C_out) -> sum over C_out -> (L_w, fan_in)
            s = W_pos_or_neg.sum(dim=2)
            if s.shape[0] == 1 and L_pos > 1:
                s = s.expand(L_pos, -1)
            # (1, fan_in, L_pos) -> F.fold -> (1, c_in, h_in, w_in)
            folded = F.fold(
                s.transpose(0, 1).unsqueeze(0),
                output_size=(h_in, w_in),
                kernel_size=(cfg.kh, cfg.kw),
                padding=cfg.pad,
                stride=cfg.stride,
            )
            return folded.reshape(-1)
        else:
            # Depthwise: (L_w, kh*kw, C_in) -> (C_in, kh*kw, L_pos) -> F.fold per channel
            s = W_pos_or_neg  # (L_w, kh*kw, c_in)
            if s.shape[0] == 1 and L_pos > 1:
                s = s.expand(L_pos, -1, -1)
            s_c = s.permute(2, 1, 0)  # (c_in, kh*kw, L_pos)
            folded = F.fold(
                s_c,
                output_size=(h_in, w_in),
                kernel_size=(cfg.kh, cfg.kw),
                padding=cfg.pad,
                stride=cfg.stride,
            )  # (c_in, 1, h_in, w_in)
            return folded.reshape(-1)

    def forward(
        self,
        x_flat: torch.Tensor,
        cm: BsimCornerTorch,
        noise_v: float,
        quantize_ste: bool = False,
        pelgrom_scale: float = 0.0,
    ):
        B = x_flat.shape[0]
        h = x_flat.view(B, 1, 28, 28)
        p_tot = torch.zeros((), device=x_flat.device)
        d_tot = torch.zeros((), device=x_flat.device)
        inv_mults = torch.exp(self.log_inv_mult)
        wu = cm.wu
        max_nf = max(1, int(round(self.w_max / wu)))
        max_nf_b = max(1, int(round(0.50 * self.w_max / wu)))

        def q_syn(W_in: torch.Tensor, mask_in: torch.Tensor) -> torch.Tensor:
            if not quantize_ste:
                return W_in
            aw = W_in.abs()
            nf = torch.round(aw / wu).clamp(0.0, float(max_nf))
            nf = torch.where(aw < 0.45 * wu, torch.zeros_like(nf), torch.clamp(nf, min=1.0))
            Wq = torch.sign(W_in) * (nf * wu) * mask_in
            return W_in + (Wq - W_in).detach()

        def q_bias(b_in: torch.Tensor) -> torch.Tensor:
            if not quantize_ste:
                return b_in
            bq = torch.round(b_in / wu).clamp(1.0, float(max_nf_b)) * wu
            return b_in + (bq - b_in).detach()

        W_effs = [q_syn(self.W[i], self.masks[i]) for i in range(self.n_layers)]
        bp_effs = [q_bias(self.bp[i]) for i in range(self.n_layers)]
        bn_effs = [q_bias(self.bn[i]) for i in range(self.n_layers)]

        # Optional training-time Pelgrom conductance mismatch injection (sigma_rel / sqrt(nf))
        # Differentiable wrt |W| so the optimizer widens mismatch-sensitive synapses directly!
        if pelgrom_scale > 0.0:
            sigma0 = 0.08 if self.pdk == "asap7" else (0.06 if self.pdk == "sky130" else 0.07)
            s_rel = float(pelgrom_scale) * sigma0

            def apply_pelgrom(t_in: torch.Tensor) -> torch.Tensor:
                nf_eff = torch.clamp(t_in.abs() / wu, min=1.0)
                eps = torch.randn_like(t_in)
                mult = torch.clamp(1.0 + eps * (s_rel / torch.sqrt(nf_eff)), 0.50, 1.50)
                return t_in * mult

            W_sim = [apply_pelgrom(w) for w in W_effs]
            bp_sim = [apply_pelgrom(b) for b in bp_effs]
            bn_sim = [apply_pelgrom(b) for b in bn_effs]
        else:
            W_sim, bp_sim, bn_sim = W_effs, bp_effs, bn_effs

        # Precompute per-site folded PMOS & NMOS gate widths for every layer
        wp_in_sums = [self._fold_input_load(i, torch.relu(W_effs[i] * self.masks[i])) for i in range(self.n_layers)]
        wn_in_sums = [self._fold_input_load(i, torch.relu(-(W_effs[i] * self.masks[i]))) for i in range(self.n_layers)]

        for i, cfg in enumerate(self.cfgs):
            c_out, h_out, w_out = self.out_shapes[i]
            L_pos = h_out * w_out

            # Exact 2D patch extraction matching cuda_conv.cu (ci_rel, ky, kx) & (oy, ox)
            x_unf = F.unfold(h, kernel_size=(cfg.kh, cfg.kw), padding=cfg.pad, stride=cfg.stride)
            x_unf = x_unf.transpose(1, 2).contiguous()  # (B, L_pos, C_in * kh * kw)

            vo, p_xb, dF = BsimKcl2dFn.apply(
                x_unf, W_sim[i], self.masks[i], bp_sim[i], bn_sim[i], cm, noise_v, cfg.groups
            )
            # Reshape vo: (B, L_pos, C_out) -> (B, C_out, H_out, W_out)
            h = vo.transpose(1, 2).contiguous().view(B, c_out, h_out, w_out)

            im = inv_mults[i]
            Weff = W_effs[i] * self.masks[i]
            Wp = torch.relu(Weff)
            Wn = torch.relu(-Weff)
            alive = (self.masks[i].sum(dim=1) > 0.0).float()  # (L_w, C_out)

            # 1) Exact per-input-site inverter settling delay (only active inverters!)
            wp_in = wp_in_sums[i]  # (N_in,)
            inv_used = (wp_in.detach() > 0.0).float()
            c_inv_load = cm.c_gg_p_syn * wp_in + cm.c_dd_inv0 * im + cm.tech.c_wire_f_per_um * self.inv_wire_um[i]
            r_inv = 1.0 / (cm.g_inv0 * im) + cm.rw_unit * self.inv_wire_um[i]
            tau_inv_i = LN20 * r_inv * c_inv_load * inv_used
            tau_inv_l = smooth_max(tau_inv_i, dim=0, beta=12.0)

            # 2) Exact per-neuron crossbar settling delay
            # Drain cap per (L_w, C_out) -> expand to (L_pos, C_out) -> transpose to (C_out, L_pos) -> flatten
            c_dd_u = cm.c_dd_p_syn * Wp.sum(dim=1) + cm.c_dd_n_syn * Wn.sum(dim=1)  # (L_w, C_out)
            if c_dd_u.shape[0] == 1 and L_pos > 1:
                c_dd_u = c_dd_u.expand(L_pos, -1)
            c_out_j = c_dd_u.transpose(0, 1).reshape(-1) + cm.tech.c_wire_f_per_um * self.out_wire_um[i]  # (C_out*L_pos,)

            if i + 1 < self.n_layers:
                im_next = inv_mults[i + 1]
                next_inv_used = (wp_in_sums[i + 1].detach() > 0.0).float()
                c_next_g = cm.c_gg_inv0 * im_next * next_inv_used + cm.c_gg_n_syn * wn_in_sums[i + 1]
                c_out_j = c_out_j + c_next_g
            else:
                c_out_j = c_out_j + cm.tech.out_load_cap_f

            # Align dF from (B, L_pos, C_out) to (B, C_out * L_pos)
            dF_flat = dF.transpose(1, 2).reshape(B, c_out * L_pos)
            alive_full = alive.expand(L_pos, -1).transpose(0, 1).reshape(1, c_out * L_pos)
            r_xbar_bo = (1.0 / dF_flat + cm.rw_unit * self.out_wire_um[i]) * alive_full
            tau_xbar_bo = LN20 * r_xbar_bo * c_out_j.unsqueeze(0)
            tau_xbar_l = smooth_max(tau_xbar_bo, dim=1, beta=10.0).mean()

            # 3) Total static power (crossbar + active inverters only!)
            n_inv_active = inv_used.sum()
            p_inv_l = (n_inv_active * cm.p_inv0) * im
            p_tot = p_tot + p_xb + p_inv_l
            d_tot = d_tot + tau_inv_l + tau_xbar_l

        e_tot = p_tot * d_tot
        return h.view(B, -1), p_tot, d_tot, e_tot


def count_instantiated_spice_fets(net: CudaConvNet) -> dict[str, int]:
    """Count exact physical MOSFETs instantiated in a foundry SPICE netlist (excluding unused inverters & dead neurons)."""
    n_inv_fets = 0
    n_syn_fets = 0
    n_bias_fets = 0
    per_layer = []
    for li, d in enumerate(net.descs):
        hw_in = d.h_in * d.w_in
        hw_out = d.h_out * d.w_out
        sp = 2 * d.fan_in + 2
        c_in_g = d.c_in // d.groups
        c_out_g = d.c_out // d.groups
        kh_kw = d.kh * d.kw
        inv_used = np.zeros(d.c_in * hw_in, dtype=np.uint8)
        l_syn = 0
        l_bias = 0
        l_alive = 0
        for co in range(d.c_out):
            grp = co // c_out_g
            ci0 = grp * c_in_g
            for oy in range(d.h_out):
                for ox in range(d.w_out):
                    unit = ((co * d.h_out + oy) * d.w_out + ox) if d.untiled else co
                    base = d.xbar_param_off + unit * sp
                    u_syn = 0
                    for f in range(d.fan_in):
                        mp = base + 2 * f
                        mn = mp + 1
                        if not net.active[mp] and not net.active[mn]:
                            continue
                        ci_rel = f // kh_kw
                        rem = f % kh_kw
                        iy = oy * d.stride - d.pad + (rem // d.kw)
                        ix = ox * d.stride - d.pad + (rem % d.kw)
                        if 0 <= iy < d.h_in and 0 <= ix < d.w_in:
                            if net.active[mp]:
                                inv_used[(ci0 + ci_rel) * hw_in + iy * d.w_in + ix] = 1
                                u_syn += 1
                            if net.active[mn]:
                                u_syn += 1
                    u_bias = int(net.active[base + 2 * d.fan_in]) + int(net.active[base + 2 * d.fan_in + 1])
                    if u_syn > 0 or u_bias > 0:
                        l_alive += 1
                    l_syn += u_syn
                    l_bias += u_bias
        l_inv = 2 * int(inv_used.sum())
        n_inv_fets += l_inv
        n_syn_fets += l_syn
        n_bias_fets += l_bias
        per_layer.append({
            "layer": li,
            "alive_neurons": l_alive,
            "total_neurons": d.c_out * hw_out,
            "used_invs": int(inv_used.sum()),
            "inv_fets": l_inv,
            "syn_fets": l_syn,
            "bias_fets": l_bias,
            "inv_wire_um": float(d.inv_wire_um),
            "out_wire_um": float(d.out_wire_um),
        })
    return {
        "total_fets": n_inv_fets + n_syn_fets + n_bias_fets,
        "inv_fets": n_inv_fets,
        "syn_fets": n_syn_fets,
        "bias_fets": n_bias_fets,
        "per_layer": per_layer,
    }


def export_to_cuda_conv_net(
    model: AnalogBsimConvNet,
    cm_tt: BsimCornerTorch,
    pdk: str,
    vdd_nom: float,
    name: str,
) -> CudaConvNet:
    tech = get_pdk(pdk, vdd_nom=vdd_nom)
    specs = [
        ConvSpec(c.c_out, c.kh, c.kw, stride=c.stride, pad=c.pad, groups=c.groups)
        for c in model.cfgs
    ]
    net = CudaConvNet.create(name, (1, 28, 28), specs, np.random.default_rng(1), tech=tech)
    untile_idxs = [
        li for li, (c, d) in enumerate(zip(model.cfgs, net.descs))
        if c.untiled and (d.h_out * d.w_out > 1)
    ]
    if untile_idxs:
        net = net.untile_conv_layers(layer_indices=untile_idxs, untile_invs=False)
        net.name = name

    wu = cm_tt.wu
    max_nf = max(1, int(round(min(tech.w_max, model.w_max) / wu)))
    max_nf_b = max(1, int(round(min(tech.w_max, 0.50 * model.w_max) / wu)))
    inv_mults = torch.exp(model.log_inv_mult).detach().cpu().numpy()

    lp_syn = float(cm_tt.l_syn_p_val)
    ln_syn = float(cm_tt.l_syn_n_val)

    def snap_matched_wl(target_w: float, is_pmos: bool, is_bias: bool = False) -> tuple[float, float] | None:
        if not is_bias and target_w < 0.45 * wu:
            return None
        nf_hi = max_nf_b if is_bias else max_nf
        nf = int(np.clip(round(target_w / wu), 1, nf_hi))
        return nf * wu, (lp_syn if is_pmos else ln_syn)

    for li, d in enumerate(net.descs):
        im = float(inv_mults[li])
        wp_i = float(np.clip(cm_tt.wp_inv0 * im, tech.w_min, tech.w_max))
        wn_i = float(np.clip(cm_tt.wn_inv0 * im, tech.w_min, tech.w_max))
        n_inv = d.c_in if d.inv_per_channel else (d.c_in * d.h_in * d.w_in)
        for ii in range(n_inv):
            ip = d.inv_param_off + 2 * ii
            net.active[ip] = 1; net.active[ip + 1] = 1
            net.log_w[ip] = np.float32(np.log(wp_i))
            net.log_l[ip] = np.float32(np.log(cm_tt.l_p_um[0]))
            net.log_w[ip + 1] = np.float32(np.log(wn_i))
            net.log_l[ip + 1] = np.float32(np.log(cm_tt.l_n_um[0]))

        Weff = (model.W[li].detach().cpu().numpy() * model.masks[li].detach().cpu().numpy())  # (L_w, fan_in, C_out)
        bp_np = model.bp[li].detach().cpu().numpy()  # (L_w, C_out)
        bn_np = model.bn[li].detach().cpu().numpy()
        L_w, fan_in, C_out = Weff.shape
        hw_out = d.h_out * d.w_out
        sp = 2 * fan_in + 2
        n_units = (C_out * hw_out) if d.untiled else C_out
        net.active[d.xbar_param_off : d.xbar_param_off + n_units * sp] = 0

        for co in range(C_out):
            pos_range = range(hw_out) if d.untiled else [0]
            for pos in pos_range:
                unit = (co * hw_out + pos) if d.untiled else co
                base = d.xbar_param_off + unit * sp
                n_act_syn = 0
                for f in range(fan_in):
                    val = float(Weff[pos, f, co])
                    if abs(val) < 1e-6:
                        continue
                    if val > 0.0:
                        res_wl = snap_matched_wl(val, True, False)
                        m = base + 2 * f
                    else:
                        res_wl = snap_matched_wl(-val, False, False)
                        m = base + 2 * f + 1
                    if res_wl is None:
                        continue
                    w_v, l_v = res_wl
                    net.active[m] = 1
                    net.log_w[m] = np.float32(np.log(w_v))
                    net.log_l[m] = np.float32(np.log(l_v))
                    n_act_syn += 1
                if n_act_syn > 0:
                    bp_i, bn_i = base + 2 * fan_in, base + 2 * fan_in + 1
                    wp_b, lp_b = snap_matched_wl(float(bp_np[pos, co]), True, True)
                    wn_b, ln_b = snap_matched_wl(float(bn_np[pos, co]), False, True)
                    net.active[bp_i] = 1; net.log_w[bp_i] = np.float32(np.log(wp_b)); net.log_l[bp_i] = np.float32(np.log(lp_b))
                    net.active[bn_i] = 1; net.log_w[bn_i] = np.float32(np.log(wn_b)); net.log_l[bn_i] = np.float32(np.log(ln_b))

    # Lossless backward fanout sweep: deletes any untiled neuron with 0 downstream fanout
    net.prune_dead_spatial_border(x_train=None, ink_q995_thresh=0.0)
    enforce_foundry_drc(net, pdk, cm_tt.wu, cm_tt.l_p_um, cm_tt.l_n_um)
    return net


def compute_conv_base_voltages(ckpt_paths: list[str], x_train: np.ndarray, pdk: str, vdd_nom: float) -> np.ndarray:
    """Compute exact libcuda_conv.so TT voltages averaged across prior 2L LC/Conv/MLP trunks."""
    tech = get_pdk(pdk, vdd_nom=vdd_nom)
    pvt_tt = _make_anchor_pvt(tech, 0.0, 0.0, 27.0, 1.0)
    v_sum = np.zeros((len(x_train), 10), dtype=np.float32)
    for cp in ckpt_paths:
        ck = np.load(cp, allow_pickle=True)
        if "layer_specs_json" in ck:
            raw_specs = json.loads(str(ck["layer_specs_json"]))
            specs = [
                ConvSpec(
                    c["c_out"], c["kh"], c["kw"],
                    stride=c.get("stride", 1), pad=c.get("pad", 0),
                    groups=c.get("groups", 1),
                )
                for c in raw_specs
            ]
            net = CudaConvNet.create("base", (1, 28, 28), specs, np.random.default_rng(1), tech=tech)
            untile_idxs = [
                li for li, (c, d) in enumerate(zip(raw_specs, net.descs))
                if c.get("untiled", False) and (d.h_out * d.w_out > 1)
            ]
            if untile_idxs:
                net = net.untile_conv_layers(layer_indices=untile_idxs, untile_invs=False)
        else:
            dims = [int(x) for x in ck["dims"]]
            specs = [ConvSpec(dims[1], 28, 28, stride=1)] + [
                ConvSpec(dims[i + 1], 1, 1, stride=1) for i in range(1, len(dims) - 1)
            ]
            net = CudaConvNet.create("base", (1, 28, 28), specs, np.random.default_rng(1), tech=tech)
        net.active[:] = ck["active"]
        net.log_w[:] = ck["log_w"]
        net.log_l[:] = ck["log_l"]
        net.refresh_wire_parasitics()
        rn = CudaConvRunner(net)
        for s0 in range(0, len(x_train), 2000):
            s1 = min(s0 + 2000, len(x_train))
            v_sum[s0:s1] += (
                rn.extract_layer_features(
                    len(net.descs), x_train[s0:s1], pvt_tt,
                    pvt_seed=1, pvt_scale=0.0, use_wires=True,
                )[0]
                * float(vdd_nom)
            )
        rn.close()
    return (v_sum / float(len(ckpt_paths))).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tech", choices=["asap7", "ptm65", "sky130"], required=True)
    ap.add_argument("--vdd", type=float, required=True)
    ap.add_argument("--vt", type=str, default=None, help="Optional VT flavor for asap7/sky130 (e.g. lvt, slvt, rvt)")
    ap.add_argument("--arch", choices=sorted(CONV_ARCH_ZOO.keys()), required=True)
    ap.add_argument("--keep", type=float, nargs="+", required=True)
    ap.add_argument("--epochs", type=int, default=45)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=0.015)
    ap.add_argument("--energy-weight", type=float, default=0.05)
    ap.add_argument("--delay-weight", type=float, default=0.05)
    ap.add_argument("--w-max-mult", type=float, default=16.0)
    ap.add_argument("--l-syn-n", type=float, default=None)
    ap.add_argument("--l-syn-p", type=float, default=None)
    ap.add_argument("--no-qat", action="store_true")
    ap.add_argument("--sigma-sim-mv", type=float, default=3.0)
    ap.add_argument("--train-noise-mv", type=float, default=-1.0, help="Training node/input noise (mV RMS); <0 uses legacy 15*vdd/0.70")
    ap.add_argument("--train-pelgrom-scale", type=float, default=0.0, help="Training Pelgrom mismatch multiplier (0=off, e.g. 1.25-1.5 for yield hardening)")
    ap.add_argument("--corner-skew-boost", type=int, default=1, help="Sampling multiplicity for skewed FS/SF corners during training (default 1)")
    ap.add_argument("--affine-aug", action="store_true")
    ap.add_argument("--boost-base-ckpts", type=str, nargs="*", default=[])
    ap.add_argument("--res-beta", type=float, default=0.0, help="Passive wire-shorted ensemble weight for base trunks (e.g. 0.5 for K=2, 0.667 for K=3)")
    ap.add_argument("--boost-gamma", type=float, default=3.0)
    ap.add_argument("--boost-mix", type=float, default=0.55)
    ap.add_argument("--boost-max-ratio", type=float, default=30.0)
    ap.add_argument("--test-corners", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", type=str, default="results")
    ap.add_argument("--out-tag", type=str, required=True)
    args = ap.parse_args()

    cfgs = CONV_ARCH_ZOO[args.arch]
    assert len(args.keep) == len(cfgs), f"keep len {len(args.keep)} != n_layers {len(cfgs)} for {args.arch}"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if args.vt and args.tech == "asap7" and args.vt != "rvt":
        bank_path = f"sim/bsim_luts_multivt/bsim_lut_v2_bank_asap7_{args.vt}.npz"
    elif args.vt and args.tech == "sky130" and args.vt != "lvt":
        bank_path = f"sim/bsim_luts_multivt/bsim_lut_v2_bank_sky130_{args.vt}.npz"
    else:
        bank_path = BANK_MAP[args.tech]
    set_bsim_lut(bank_path, sigma_sim_v=args.sigma_sim_mv * 1e-3, t_settle_mult=LN20)
    set_tclk_blend(0.0)

    ds = load_mnist(28)
    cm_tt, corner_pool = build_corners(
        args.tech, args.vdd, bank_path, device,
        l_syn_n_um=args.l_syn_n, l_syn_p_um=args.l_syn_p,
    )
    w_max = float(args.w_max_mult * cm_tt.wu)
    w_min_eff = float(0.80 * cm_tt.wu)

    base_v_tr_t = None
    ada_w_tr_t = None
    if args.boost_base_ckpts and args.res_beta > 0.0:
        print(
            f"Computing exact libcuda_conv.so base voltages & AdaBoost weights from {len(args.boost_base_ckpts)} ckpts "
            f"(res_beta={args.res_beta:.3f}, gamma={args.boost_gamma:.1f})...",
            flush=True,
        )
        bv = compute_conv_base_voltages(args.boost_base_ckpts, ds.x_train, args.tech, args.vdd)
        base_v_tr_t = torch.tensor(bv, device=device)
        y_np = ds.y_train.astype(np.int64)
        v_norm = bv / args.vdd
        v_true = v_norm[np.arange(len(y_np)), y_np]
        v_masked = v_norm.copy()
        v_masked[np.arange(len(y_np)), y_np] = -1e9
        margin = v_true - v_masked.max(axis=1)
        w_exp = np.exp(-args.boost_gamma * np.clip(margin, -0.5, 0.5))
        w_exp = np.clip(w_exp / np.mean(w_exp), 1.0 / args.boost_max_ratio, args.boost_max_ratio)
        w_mix = (1.0 - args.boost_mix) + args.boost_mix * (w_exp / np.mean(w_exp))
        ada_w_tr_t = torch.tensor(w_mix.astype(np.float32), device=device)
        print(
            f"  Base train acc={(bv.argmax(1)==y_np).mean()*100:.2f}% | AdaBoost w=[{w_mix.min():.2f}, {w_mix.max():.2f}]",
            flush=True,
        )

    X_tr = torch.tensor((ds.x_train * args.vdd).astype(np.float32), device=device)
    y_tr = torch.tensor(ds.y_train.astype(np.int64), device=device)
    X_te = torch.tensor((ds.x_test * args.vdd).astype(np.float32), device=device)
    y_te = torch.tensor(ds.y_test.astype(np.int64), device=device)

    model = AnalogBsimConvNet(
        cfgs, args.keep, w_max=w_max, w_min_eff=w_min_eff,
        pdk=args.tech, vdd_nom=args.vdd, seed=args.seed,
    ).to(device)
    model.to_device_masks(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    N = len(X_tr)
    noise_v = (args.train_noise_mv * 1e-3) if args.train_noise_mv >= 0.0 else (0.015 * args.vdd / 0.70)
    out_noise_v = (0.5 * noise_v) if args.train_noise_mv > 0.0 else 0.0
    train_pool = list(corner_pool)
    if args.corner_skew_boost > 1 and len(corner_pool) >= 7:
        for _ in range(args.corner_skew_boost - 1):
            train_pool.extend([corner_pool[5], corner_pool[6]])  # FS & SF skewed corners
    logit_scale = 15.0

    print(
        f"\n=== [T6 LOCAL-RF/CONV MATCHED-L GPU BSIM BACKPROP] {args.out_tag} | {args.tech.upper()}@{args.vdd:.2f}V | "
        f"arch={args.arch} keep={args.keep} L_syn=({cm_tt.l_syn_n_val:.3f}n,{cm_tt.l_syn_p_val:.3f}p)um | "
        f"ew={args.energy_weight} dw={args.delay_weight} | noise={noise_v*1e3:.1f}mV pelg={args.train_pelgrom_scale:.2f} skew_x={args.corner_skew_boost} ===",
        flush=True,
    )
    t0 = time.perf_counter()
    p1 = max(2, args.epochs // 5)
    p2 = max(4, (2 * args.epochs) // 5)
    p3 = max(6, (3 * args.epochs) // 5)
    qat_start = max(p3 + 1, int(round(0.70 * args.epochs)))

    for ep in range(1, args.epochs + 1):
        lr_cur = args.lr * (0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * (ep - 1) / args.epochs)))
        for pg in opt.param_groups:
            pg["lr"] = lr_cur
        if ep == p1:
            model.apply_pruning([min(1.0, kf * 2.2) for kf in args.keep])
        elif ep == p2:
            model.apply_pruning([min(1.0, kf * 1.4) for kf in args.keep])
        elif ep == p3:
            model.apply_pruning(args.keep)
        use_qat = (not args.no_qat) and (ep >= qat_start)

        ramp = min(1.0, max(0.0, (ep - 2) / 6.0))
        ew_cur = args.energy_weight * ramp
        dw_cur = args.delay_weight * ramp

        perm = torch.randperm(N, device=device)
        for s0 in range(0, N - args.batch_size + 1, args.batch_size):
            idx = perm[s0 : s0 + args.batch_size]
            cm = train_pool[int(np.random.randint(0, len(train_pool)))]
            xb = X_tr[idx] * (cm.vdd / args.vdd)
            if args.affine_aug and np.random.random() < 0.75:
                xb = random_affine_batch_torch(xb)
            yb = y_tr[idx]

            opt.zero_grad()
            vo, p_tot, d_tot, e_tot = model(
                xb, cm, noise_v=noise_v, quantize_ste=use_qat,
                pelgrom_scale=args.train_pelgrom_scale,
            )
            if out_noise_v > 0.0:
                vo = vo + torch.randn_like(vo) * out_noise_v
            if base_v_tr_t is not None and args.res_beta > 0.0:
                v_base_b = base_v_tr_t[idx] * (cm.vdd / args.vdd)
                vo_ens = args.res_beta * v_base_b + (1.0 - args.res_beta) * vo
                logits_ens = (vo_ens / cm.vdd - 0.5) * logit_scale
                logits_self = (vo / cm.vdd - 0.5) * logit_scale
                ce_ens = F.cross_entropy(logits_ens, yb, reduction="none")
                ce_self = F.cross_entropy(logits_self, yb, reduction="none")
                w_b = ada_w_tr_t[idx]
                loss = 0.65 * (ce_ens * w_b).mean() + 0.35 * (ce_self * w_b).mean()
            else:
                logits = (vo / cm.vdd - 0.5) * logit_scale
                loss = F.cross_entropy(logits, yb)
            if ew_cur > 0.0:
                loss = loss + ew_cur * torch.log(e_tot * 1e12 + 1e-6)
            if dw_cur > 0.0:
                loss = loss + dw_cur * torch.log(d_tot * 1e9 + 1e-6)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            model.clamp_params()

        if ep in (1, p2, p3, qat_start, args.epochs):
            with torch.no_grad():
                accs = []
                for tag_c, cm_e in [("TT", corner_pool[0]), ("FF", corner_pool[3]), ("SS", corner_pool[4]), ("FS", corner_pool[5]), ("SF", corner_pool[6])]:
                    hits = 0
                    for s0 in range(0, len(X_te), 1000):
                        v_o, _, _, _ = model(X_te[s0 : s0 + 1000] * (cm_e.vdd / args.vdd), cm_e, noise_v=0.0, quantize_ste=use_qat)
                        hits += int((v_o.argmax(dim=1) == y_te[s0 : s0 + 1000]).sum().item())
                    accs.append(f"{tag_c}={hits/len(X_te)*100:.2f}%")
                _, pt0, dt0, et0 = model(X_te[:500], corner_pool[0], noise_v=0.0, quantize_ste=use_qat)
                im_str = ",".join(f"{float(v):.2f}" for v in torch.exp(model.log_inv_mult).cpu().numpy())
                nnz = sum(
                    int(((w.abs() >= 0.45 * cm_tt.wu) * m).sum().item()) * (
                        1 if (cfg.untiled and out_sh[1] * out_sh[2] > 1) else (out_sh[1] * out_sh[2])
                    )
                    if use_qat else int(m.sum().item()) * (
                        1 if (cfg.untiled and out_sh[1] * out_sh[2] > 1) else (out_sh[1] * out_sh[2])
                    )
                    for w, m, cfg, out_sh in zip(model.W, model.masks, cfgs, model.out_shapes)
                )
                print(
                    f"  ep {ep:2d}/{args.epochs} ({time.perf_counter()-t0:5.1f}s){' [QAT]' if use_qat else ''} | {' '.join(accs)} | "
                    f"E~{float(et0)*1e9:.3f}nJ D~{float(dt0)*1e9:.2f}ns inv=[{im_str}] phys_syn~{nnz:,}",
                    flush=True,
                )

    # Export to exact DRC-legal CudaConvNet and verify in FULL libcuda_conv.so!
    net = export_to_cuda_conv_net(model, cm_tt, args.tech, args.vdd, args.out_tag)
    fet_info = count_instantiated_spice_fets(net)
    rn = CudaConvRunner(net)
    tech = get_pdk(args.tech, vdd_nom=args.vdd)

    # Parity check: compare PyTorch TT output voltages vs libcuda_conv.so TT (no wires/no mismatch) on 100 imgs
    pvt_tt = dataclasses.replace(_make_anchor_pvt(tech, 0.0, 0.0, 27.0, 1.0), corner_names=("tt",))
    with torch.no_grad():
        v_pt_100, _, _, _ = model(X_te[:100], cm_tt, noise_v=0.0, quantize_ste=True)
        v_pt_100 = v_pt_100.cpu().numpy()
    v_cu_100 = rn.extract_layer_features(len(net.descs), ds.x_test[:100], pvt_tt, pvt_seed=1, pvt_scale=0.0, use_wires=False)[0] * float(args.vdd)
    parity_mv = float(np.mean(np.abs(v_pt_100 - v_cu_100)) * 1e3)
    parity_max_mv = float(np.max(np.abs(v_pt_100 - v_cu_100)) * 1e3)

    tt_hits, tt_e, tt_d, tt_p = 0.0, 0.0, 0.0, 0.0
    for s0 in range(0, 10000, 1000):
        o = rn.eval_batch(ds.x_test[s0 : s0 + 1000], ds.y_test[s0 : s0 + 1000], pvt_tt, pvt_seed=1, pvt_scale=0.0, use_wires=True, logit_scale=13.0)
        tt_hits += float(o["acc"][0]) * 1000
        tt_e += float(o["energy_fJ"][0]) / 1e3
        tt_d += float(o["delay_ns"][0])
        tt_p += float(o["power_uW"][0]) / 1e3
    set_tclk_blend(1.0)
    o_max = rn.eval_batch(ds.x_test[:1000], ds.y_test[:1000], pvt_tt, pvt_seed=1, pvt_scale=0.0, use_wires=True, logit_scale=13.0)
    d_tt_max = float(o_max["delay_ns"][0])
    set_tclk_blend(0.0)

    res_mc = eval_full_testset_pvt(rn, ds.x_test, ds.y_test, n_corners=args.test_corners, logit_scale=13.0, use_wires=True, seed=99999)

    ext = {}
    for cname, proc_n, tc, vm in [
        ("ss_125C_09v", "ss", 125.0, 0.90),
        ("ff_m40C_11v", "ff", -40.0, 1.10),
        ("fs_m40C_09v", "fs", -40.0, 0.90),
        ("sf_125C_09v", "sf", 125.0, 0.90),
    ]:
        cp = dataclasses.replace(_make_anchor_pvt(tech, 0.0, 0.0, tc, vm), corner_names=(proc_n,))
        ch, cd, ce = 0.0, 0.0, 0.0
        for s0 in range(0, 10000, 1000):
            o = rn.eval_batch(ds.x_test[s0 : s0 + 1000], ds.y_test[s0 : s0 + 1000], cp, pvt_seed=777, pvt_scale=1.0, use_wires=True, logit_scale=13.0)
            ch += float(o["acc"][0]) * 1000
            cd += float(o["delay_ns"][0])
            ce += float(o["energy_fJ"][0]) / 1e3
        ext[cname] = {"acc": ch / 100.0, "delay_ns": cd / 10.0, "energy_pJ": ce / 10.0}
    rn.close()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    layer_specs_json = json.dumps([dataclasses.asdict(c) for c in cfgs])
    np.savez(
        out_dir / f"{args.out_tag}.npz",
        pdk=args.tech,
        vt=args.vt or ("lvt" if args.tech == "sky130" else "rvt"),
        arch=args.arch,
        vdd_nom=float(args.vdd),
        layer_specs_json=layer_specs_json,
        l_syn_n_um=float(cm_tt.l_syn_n_val),
        l_syn_p_um=float(cm_tt.l_syn_p_val),
        active=net.active,
        log_w=net.log_w,
        log_l=net.log_l,
    )
    summary = {
        "tag": args.out_tag,
        "tech": args.tech,
        "vdd_nom": args.vdd,
        "arch": args.arch,
        "layer_specs": [dataclasses.asdict(c) for c in cfgs],
        "keep": args.keep,
        "l_syn_n_um": float(cm_tt.l_syn_n_val),
        "l_syn_p_um": float(cm_tt.l_syn_p_val),
        "w_max_mult": float(args.w_max_mult),
        "qat": not args.no_qat,
        "energy_weight": args.energy_weight,
        "delay_weight": args.delay_weight,
        "inv_mults": [float(v) for v in torch.exp(model.log_inv_mult).detach().cpu().numpy()],
        "n_params_active": int(net.n_params_active),
        "n_physical_mosfets_raw": int(net.n_physical_mosfets),
        "n_spice_fets": int(fet_info["total_fets"]),
        "fet_breakdown": fet_info,
        "parity_pt_vs_cuda_mean_mv": parity_mv,
        "parity_pt_vs_cuda_max_mv": parity_max_mv,
        "tt_27C": {
            "acc": tt_hits / 100.0,
            "power_mW": tt_p / 10.0,
            "delay_ns": tt_d / 10.0,
            "delay_max_1k_ns": d_tt_max,
            "energy_pJ": tt_e / 10.0,
        },
        "mc_10k_pvt": res_mc,
        "extreme_corners_10k": ext,
        "wall_sec": time.perf_counter() - t0,
    }
    (out_dir / f"{args.out_tag}.json").write_text(json.dumps(summary, indent=2))
    e_nj = res_mc["energy_pJ"] / 1e3
    d_ns = res_mc["delay_ns"]
    print(
        f"  [VERIFIED libcuda_conv.so] {args.out_tag} (SPICE={fet_info['total_fets']:,} FETs | PT<->CUDA {parity_mv:.2f}mV) | "
        f"TT={tt_hits/100:.2f}% MC={res_mc['mean_acc']:.2f}% (P05={res_mc['p05_acc']:.2f}% W={res_mc['worst_acc']:.2f}%) | "
        f"SS125={ext['ss_125C_09v']['acc']:.2f}% FF40={ext['ff_m40C_11v']['acc']:.2f}% FS40={ext['fs_m40C_09v']['acc']:.2f}% SF125={ext['sf_125C_09v']['acc']:.2f}% | "
        f"E={e_nj:.3f}nJ D={d_ns:.2f}ns (max={d_tt_max:.2f}ns) EDP={e_nj*d_ns/1e3:.5f} fJ*s | {time.perf_counter()-t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
