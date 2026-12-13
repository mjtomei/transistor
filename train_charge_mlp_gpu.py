#!/usr/bin/env python3
"""Differentiable GPU Physics Simulator & QAT Trainer for Zero-DC Charge-Domain Analog CMOS MLPs
(Option B: Balanced Differential Switched-Capacitor Crossbar + PMOS-Input StrongARM Latch).

Circuit Architecture (ZERO DC static current anywhere in the array!):
  - Layer 1 (784 -> H):
      * Each active signed weight W1[i, j] in {-K1 .. +K1} is implemented as |W1[i, j]| parallel
        official foundry unit capacitors (SKY130A: 1.8x1.8 um M1-M2 `cap_vpp_01p8x01p8_m1m2_noshield`,
        C_u = 0.7833 fF; ASAP7: `cmom_m2m4` w=0.32u l=0.32u, C_u = 0.290 fF).
      * Positive weights connect x_i -> hp_j; negative weights connect x_i -> hm_j.
      * Biases b1[j] connect global phi_eval (0 -> Vdd) -> hp_j (if b1>0) or hm_j (if b1<0).
      * Dummy balancing caps pad the lighter rail of each neuron so C_tot+(j) == C_tot-(j) == C_rail(j),
        giving EXACT signed linear charge redistribution with zero common-mode gain error:
            V_hp[j] - V_hm[j] = Vdd * (sum_i W1[i,j] * x_i + b1[j]) / (C_rail[j] + C_par1 / C_u)
      * Reset phase: low-leakage RVT NMOS reset switches pull hp_j = hm_j = 0 while x_i = 0.
      * Eval phase: inputs rise into [0, Vdd]; hp_j, hm_j settle into [0, ~0.4*Vdd].
      * Latch phase: PMOS-input StrongARM dynamic comparator (zero DC, works down to 0V common-mode!)
        resolves (hp_j, hm_j) -> rail-to-rail q_j in {0, Vdd} (automatically 0 during reset!).
  - Layer 2 (H -> 10):
      * Identical balanced differential switched-capacitor crossbar driven directly by rail-to-rail q_j!
      * Produces exact continuous linear analog class scores dV_out[k] = V_op[k] - V_om[k] for k=0..9!
      * Prediction = argmax_k (V_op[k] - V_om[k]).

Models Pelgrom comparator offset (sigma_Vos), foundry capacitor mismatch (sigma_C / sqrt(k)),
and PVT cap/wire-ratio shifts directly in the differentiable forward pass and 50-die MC evaluation.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from tasks.mnist import load_mnist

PDK_SPECS = {
    "sky130": {
        "vdd_nom": 1.65,
        "c_u_ff": 0.7833,         # sky130_fd_pr__cap_vpp_01p8x01p8_m1m2_noshield
        "c_par1_ff": 30.0,        # Layer-1 rail wire + SA input + reset switch parasitic C
        "c_par2_ff": 20.0,        # Layer-2 output rail wire + readout parasitic C
        "sigma_c_unit": 0.0156,   # Official PDK mismatch: 0.85105*sqrt(0.50527)*0.0183 = 1.11% + margin -> 1.56%
        "sigma_vos_mv": 10.0,     # PMOS StrongARM input-referred Pelgrom offset (w=4*2.5*0.42=4.2u, l=0.15u -> ~6.3mV, 10mV conservative)
        "e_sa_core_fj": 115.0,    # Single-neuron SPICE-measured StrongARM + clock dynamic energy (core)
        "e_sa_clk_fj": 74.0,      # Single-neuron SPICE-measured clock buffer energy
        "t_cyc_ns": 2.8,          # Full 2-layer pipeline/cycle time (SS@125C safe)
        "cap_cell_um2": 3.24,     # 1.8 x 1.8 um^2
    },
    "sky130_vpp02p4": {
        "vdd_nom": 1.65,
        "c_u_ff": 4.370,          # Official DRC-legal .mag cell: sky130_fd_pr__cap_vpp_02p4x04p6_m1m2_noshield (2.42x4.59um)
        "c0_par_ff": 0.270,       # Foundry c0 bottom-plate substrate parasitic per unit cap (capc0_m1 = 0.27 fF)
        "c_par1_ff": 65.0,        # Post-layout M3 shielded rail + SA gate + reset switch parasitic C
        "c_par2_ff": 40.0,        # Post-layout L2 output M3 rail + readout parasitic C
        "sigma_c_unit": 0.0080,   # Official PDK mismatch: 0.0283/sqrt(4.38*2.69*2) = 0.58% + margin -> 0.80%
        "sigma_vos_mv": 10.0,     # PMOS StrongARM input-referred Pelgrom offset (w=3.36u, l=0.15u -> ~7mV, 10mV conservative)
        "e_sa_core_fj": 105.0,    # SPICE-measured StrongARM + symmetric buffer core energy
        "e_sa_clk_fj": 65.0,      # SPICE-measured clock tree energy per neuron
        "t_cyc_ns": 3.0,          # Full 2-layer cycle time (SS@125C safe)
        "cap_cell_um2": 11.11,    # 2.42 x 4.59 um^2
    },
    "asap7": {
        "vdd_nom": 0.70,
        "c_u_ff": 0.290,          # cmom_m2m4 w=0.32u l=0.32u
        "c_par1_ff": 3.0,         # Layer-1 rail wire + SA input parasitic C
        "c_par2_ff": 2.0,         # Layer-2 output rail wire + readout parasitic C
        "sigma_c_unit": 0.010,    # 1.0% unit MOM cap mismatch
        "sigma_vos_mv": 6.0,      # FinFET StrongARM input-referred offset (conservative)
        "e_sa_core_fj": 1.7,      # Single-neuron SPICE-measured StrongARM core energy
        "e_sa_clk_fj": 1.1,       # Single-neuron SPICE-measured clock buffer energy
        "t_cyc_ns": 0.85,         # Full 2-layer cycle time (SS@125C safe)
        "cap_cell_um2": 0.1024,   # 0.32 x 0.32 um^2
    },
}


def quant_ste(w: torch.Tensor, k_max: int, mask: torch.Tensor) -> torch.Tensor:
    wq = torch.round(w.clamp(-float(k_max), float(k_max))) * mask
    return w + (wq - w).detach()


def strongarm_ste(dv: torch.Tensor, temp: float = 0.045) -> torch.Tensor:
    hard = (dv > 0.0).float()
    soft = torch.sigmoid(dv / temp)
    return hard + (soft - soft.detach())


def affine_aug(xb: torch.Tensor) -> torch.Tensor:
    b = xb.shape[0]
    imgs = xb.view(b, 1, 28, 28)
    dev = xb.device
    ang = (torch.rand(b, device=dev) * 2.0 - 1.0) * (6.5 * math.pi / 180.0)
    sc = 1.0 + (torch.rand(b, device=dev) * 2.0 - 1.0) * 0.055
    tx = (torch.rand(b, device=dev) * 2.0 - 1.0) * (1.3 / 14.0)
    ty = (torch.rand(b, device=dev) * 2.0 - 1.0) * (1.3 / 14.0)
    ca, sa = torch.cos(ang) / sc, torch.sin(ang) / sc
    th = torch.zeros((b, 2, 3), device=dev, dtype=xb.dtype)
    th[:, 0, 0] = ca; th[:, 0, 1] = -sa; th[:, 0, 2] = tx
    th[:, 1, 0] = sa; th[:, 1, 1] = ca;  th[:, 1, 2] = ty
    grid = F.affine_grid(th, imgs.size(), align_corners=False)
    return F.grid_sample(imgs, grid, mode="bilinear", padding_mode="zeros", align_corners=False).view(b, 784)


class ChargeDomainMlp(nn.Module):
    def __init__(self, h_dim: int, k1: int, k2: int, c_par1_u: float, c_par2_u: float,
                 c0_par_frac: float = 0.0, seed: int = 42):
        super().__init__()
        self.h_dim = h_dim
        self.k1 = k1
        self.k2 = k2
        self.b1_max = k1 * 4
        self.b2_max = k2 * 4
        self.c_par1_u = float(c_par1_u)
        self.c_par2_u = float(c_par2_u)
        self.c0_par_frac = float(c0_par_frac)
        g = torch.Generator().manual_seed(seed)
        self.W1 = nn.Parameter(torch.randn((784, h_dim), generator=g) * (0.28 * k1))
        self.b1 = nn.Parameter(torch.zeros(h_dim))
        self.W2 = nn.Parameter(torch.randn((h_dim, 10), generator=g) * (0.30 * k2))
        self.b2 = nn.Parameter(torch.zeros(10))
        self.register_buffer("m1", torch.ones((784, h_dim)))
        self.register_buffer("m2", torch.ones((h_dim, 10)))

    def prune_topk(self, keep1: float, keep2: float) -> None:
        with torch.no_grad():
            for w, m, kf in [(self.W1, self.m1, keep1), (self.W2, self.m2, keep2)]:
                if kf >= 0.999:
                    continue
                k = max(4, int(round(kf * w.shape[0])))
                _, idx = torch.topk(w.abs(), k, dim=0)
                m.zero_()
                m.scatter_(0, idx, 1.0)
                w.data.mul_(m)

    def clamp_params(self) -> None:
        with torch.no_grad():
            self.W1.clamp_(-self.k1, self.k1).mul_(self.m1)
            self.W2.clamp_(-self.k2, self.k2).mul_(self.m2)
            self.b1.clamp_(-self.b1_max, self.b1_max)
            self.b2.clamp_(-self.b2_max, self.b2_max)

    def forward_exact(
        self,
        x: torch.Tensor,
        vos1: torch.Tensor | float = 0.0,
        vos2: torch.Tensor | float = 0.0,
        c_scale: float = 1.0,
        dw1: torch.Tensor | None = None,
        db1: torch.Tensor | None = None,
        dw2: torch.Tensor | None = None,
        db2: torch.Tensor | None = None,
        ste: bool = True,
        temp: float = 0.045,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact charge-conservation forward pass returning (dv1, h1, dv2) in units of V/Vdd."""
        if ste:
            W1q = quant_ste(self.W1, self.k1, self.m1)
            b1q = quant_ste(self.b1, self.b1_max, torch.ones_like(self.b1))
            W2q = quant_ste(self.W2, self.k2, self.m2)
            b2q = quant_ste(self.b2, self.b2_max, torch.ones_like(self.b2))
        else:
            W1q = torch.round(self.W1.clamp(-self.k1, self.k1)) * self.m1
            b1q = torch.round(self.b1.clamp(-self.b1_max, self.b1_max))
            W2q = torch.round(self.W2.clamp(-self.k2, self.k2)) * self.m2
            b2q = torch.round(self.b2.clamp(-self.b2_max, self.b2_max))

        # Balanced rail capacitance: pad lighter rail so C_tot+(j) == C_tot-(j)
        c1_p_nom = F.relu(W1q).sum(dim=0) + F.relu(b1q)
        c1_m_nom = F.relu(-W1q).sum(dim=0) + F.relu(-b1q)
        c1_rail = torch.maximum(c1_p_nom, c1_m_nom)
        c2_p_nom = F.relu(W2q).sum(dim=0) + F.relu(b2q)
        c2_m_nom = F.relu(-W2q).sum(dim=0) + F.relu(-b2q)
        c2_rail = torch.maximum(c2_p_nom, c2_m_nom)

        W1_eff = W1q if dw1 is None else (W1q + dw1)
        b1_eff = b1q if db1 is None else (b1q + db1)
        W2_eff = W2q if dw2 is None else (W2q + dw2)
        b2_eff = b2q if db2 is None else (b2q + db2)

        # c_scale models global foundry cap process corner (e.g. +/-15% vs fixed wire C_par)
        # Include c0 bottom-plate parasitic fraction (c0_par_frac = c0_par_ff / c_u_ff, e.g. 0.27/4.37=6.18%)!
        denom1 = c1_rail * (1.0 + self.c0_par_frac) + (self.c_par1_u / c_scale)
        denom2 = c2_rail * (1.0 + self.c0_par_frac) + (self.c_par2_u / c_scale)

        dv1 = (x @ W1_eff + b1_eff) / denom1
        h1 = strongarm_ste(dv1 + vos1, temp=temp) if ste else ((dv1 + vos1) > 0.0).float()
        dv2 = (h1 @ W2_eff + b2_eff) / denom2 + vos2
        return dv1, h1, dv2


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tech", choices=["sky130", "sky130_vpp02p4", "asap7"], required=True)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--keep1", type=float, default=0.08)
    ap.add_argument("--keep2", type=float, default=0.60)
    ap.add_argument("--k1", type=int, default=4)
    ap.add_argument("--k2", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=55)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=0.25)
    ap.add_argument("--mc-dies", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-tag", type=str, required=True)
    args = ap.parse_args()

    spec = PDK_SPECS[args.tech]
    vdd = spec["vdd_nom"]
    c_u = spec["c_u_ff"]
    c_par1_u = spec["c_par1_ff"] / c_u
    c_par2_u = spec["c_par2_ff"] / c_u
    sig_vos = spec["sigma_vos_mv"] * 1e-3 / vdd
    sig_c = spec["sigma_c_unit"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    ds = load_mnist(28)
    X_tr = torch.tensor(ds.x_train, dtype=torch.float32, device=device)
    y_tr = torch.tensor(ds.y_train, dtype=torch.long, device=device)
    X_te = torch.tensor(ds.x_test, dtype=torch.float32, device=device)
    y_te = torch.tensor(ds.y_test, dtype=torch.long, device=device)

    c0_par_frac = spec.get("c0_par_ff", 0.0) / c_u
    model = ChargeDomainMlp(args.hidden, args.k1, args.k2, c_par1_u, c_par2_u, c0_par_frac=c0_par_frac, seed=args.seed).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    t0 = time.perf_counter()
    p1 = max(6, args.epochs // 5)
    p2 = max(12, (2 * args.epochs) // 5)
    p3 = max(18, (3 * args.epochs) // 5)
    print(
        f"\n=== [CHARGE-DOMAIN ZERO-DC MLP] {args.out_tag} | {args.tech.upper()}@{vdd:.2f}V | "
        f"784->{args.hidden}->10 keep=({args.keep1},{args.keep2}) K=({args.k1},{args.k2}) "
        f"Cu={c_u:.3f}fF Cpar=({spec['c_par1_ff']:.0f},{spec['c_par2_ff']:.0f})fF ===",
        flush=True,
    )

    N = len(X_tr)
    for ep in range(1, args.epochs + 1):
        lr_cur = args.lr * (0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * (ep - 1) / args.epochs)))
        for pg in opt.param_groups:
            pg["lr"] = lr_cur
        if ep == p1:
            model.prune_topk(min(1.0, args.keep1 * 2.5), min(1.0, args.keep2 * 1.5))
        elif ep == p2:
            model.prune_topk(min(1.0, args.keep1 * 1.5), min(1.0, args.keep2 * 1.2))
        elif ep == p3:
            model.prune_topk(args.keep1, args.keep2)

        temp_cur = 0.055 - 0.025 * (ep / args.epochs)
        perm = torch.randperm(N, device=device)
        for s0 in range(0, N - args.batch_size + 1, args.batch_size):
            idx = perm[s0 : s0 + args.batch_size]
            xb, yb = X_tr[idx], y_tr[idx]
            if np.random.random() < 0.80:
                xb = affine_aug(xb)
            # Random PVT cap-process corner (+/-15%) + 1.3x Pelgrom Vos noise during training!
            c_sc = float(np.random.uniform(0.85, 1.15))
            vos1 = torch.randn((xb.shape[0], args.hidden), device=device) * (sig_vos * 1.35)
            vos2 = torch.randn((xb.shape[0], 10), device=device) * (sig_vos * 0.70)
            _, _, dv2 = model.forward_exact(xb, vos1=vos1, vos2=vos2, c_scale=c_sc, ste=True, temp=temp_cur)
            loss = F.cross_entropy(dv2 * 24.0, yb)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            model.clamp_params()

        if ep in (1, p2, p3, args.epochs):
            with torch.no_grad():
                _, _, dv2_e = model.forward_exact(X_te, ste=False)
                acc = float(dv2_e.argmax(1).eq(y_te).float().mean()) * 100.0
                print(f"  ep {ep:2d}/{args.epochs} ({time.perf_counter()-t0:5.1f}s) | TT_nom={acc:.2f}%", flush=True)

    # Extract exact integer hardware matrices + balancing dummy caps
    with torch.no_grad():
        W1_i = (torch.round(model.W1.clamp(-args.k1, args.k1)) * model.m1).cpu().numpy().astype(np.int16)
        b1_i = torch.round(model.b1.clamp(-model.b1_max, model.b1_max)).cpu().numpy().astype(np.int16)
        W2_i = (torch.round(model.W2.clamp(-args.k2, args.k2)) * model.m2).cpu().numpy().astype(np.int16)
        b2_i = torch.round(model.b2.clamp(-model.b2_max, model.b2_max)).cpu().numpy().astype(np.int16)

        c1_p = np.maximum(W1_i, 0).sum(axis=0) + np.maximum(b1_i, 0)
        c1_m = np.maximum(-W1_i, 0).sum(axis=0) + np.maximum(-b1_i, 0)
        c1_rail = np.maximum(c1_p, c1_m)
        pad1_p = (c1_rail - c1_p).astype(np.int16)
        pad1_m = (c1_rail - c1_m).astype(np.int16)

        c2_p = np.maximum(W2_i, 0).sum(axis=0) + np.maximum(b2_i, 0)
        c2_m = np.maximum(-W2_i, 0).sum(axis=0) + np.maximum(-b2_i, 0)
        c2_rail = np.maximum(c2_p, c2_m)
        pad2_p = (c2_rail - c2_p).astype(np.int16)
        pad2_m = (c2_rail - c2_m).astype(np.int16)

        # Evaluate nominal + PVT cap corners (0.80x, 1.00x, 1.20x) + 50-die Pelgrom + Cap Mismatch MC!
        dv1_nom, h1_nom, dv2_nom = model.forward_exact(X_te, ste=False)
        acc_nom = float(dv2_nom.argmax(1).eq(y_te).float().mean()) * 100.0
        _, _, dv2_clo = model.forward_exact(X_te, c_scale=0.80, ste=False)
        _, _, dv2_chi = model.forward_exact(X_te, c_scale=1.20, ste=False)
        acc_clo = float(dv2_clo.argmax(1).eq(y_te).float().mean()) * 100.0
        acc_chi = float(dv2_chi.argmax(1).eq(y_te).float().mean()) * 100.0

        W1_t = torch.tensor(W1_i, dtype=torch.float32, device=device)
        b1_t = torch.tensor(b1_i, dtype=torch.float32, device=device)
        W2_t = torch.tensor(W2_i, dtype=torch.float32, device=device)
        b2_t = torch.tensor(b2_i, dtype=torch.float32, device=device)
        mc_accs = []
        for s in range(args.mc_dies):
            g = torch.Generator(device=device).manual_seed(5000 + s)
            # Random global cap corner +/-15% + per-device cap mismatch + per-comparator Pelgrom Vos
            c_sc = float(1.0 + 0.06 * torch.randn(1, generator=g, device=device).item())
            c_sc = max(0.80, min(1.20, c_sc))
            vos1 = torch.randn(args.hidden, generator=g, device=device) * sig_vos
            vos2 = torch.randn(10, generator=g, device=device) * (sig_vos * 0.5)
            dw1 = torch.randn(W1_t.shape, generator=g, device=device) * (sig_c * torch.sqrt(W1_t.abs()))
            db1 = torch.randn(b1_t.shape, generator=g, device=device) * (sig_c * torch.sqrt(b1_t.abs()))
            dw2 = torch.randn(W2_t.shape, generator=g, device=device) * (sig_c * torch.sqrt(W2_t.abs()))
            db2 = torch.randn(b2_t.shape, generator=g, device=device) * (sig_c * torch.sqrt(b2_t.abs()))
            _, _, dv2m = model.forward_exact(
                X_te, vos1=vos1, vos2=vos2, c_scale=c_sc,
                dw1=dw1, db1=db1, dw2=dw2, db2=db2, ste=False,
            )
            mc_accs.append(float(dv2m.argmax(1).eq(y_te).float().mean()) * 100.0)

        # Calibrated analytical energy breakdown (matches single-neuron SPICE measurements!)
        # Input charging energy: sum_{i,j} C_ij * E[x_i^2] * Vdd^2 (conservative non-adiabatic!)
        ex2 = (X_te ** 2).mean(dim=0).cpu().numpy()
        eh1 = h1_nom.mean(dim=0).cpu().numpy()
        c1_in_sw_ff = float(np.dot(ex2, np.abs(W1_i).sum(axis=1)) * c_u + np.abs(b1_i).sum() * c_u)
        c2_in_sw_ff = float(np.dot(eh1, np.abs(W2_i).sum(axis=1)) * c_u + np.abs(b2_i).sum() * c_u)
        e_cap_sw_pj = (c1_in_sw_ff + c2_in_sw_ff) * 1e-15 * (vdd ** 2) * 1e12
        e_sa_pj = args.hidden * (spec["e_sa_core_fj"] + spec["e_sa_clk_fj"]) * 1e-3
        e_est_tot_pj = e_cap_sw_pj + e_sa_pj

        nnz1 = int((W1_i != 0).sum())
        nnz2 = int((W2_i != 0).sum())
        tot_cu_syn = int(np.abs(W1_i).sum() + np.abs(b1_i).sum() + np.abs(W2_i).sum() + np.abs(b2_i).sum())
        tot_cu_pad = int(pad1_p.sum() + pad1_m.sum() + pad2_p.sum() + pad2_m.sum())
        tot_cu = tot_cu_syn + tot_cu_pad
        # Transistor count: H*(11 StrongARM + 2 rst) + 10*2 rst + ~48 shared clock buffers
        n_fets = args.hidden * 13 + 10 * 2 + 48
        cap_area_mm2 = tot_cu * spec["cap_cell_um2"] * 1e-6

    out_dir = Path("results/charge_domain")
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"{args.out_tag}.npz"
    np.savez(
        ckpt_path,
        pdk=args.tech,
        vdd_nom=float(vdd),
        c_u_ff=float(c_u),
        c_par1_ff=float(spec["c_par1_ff"]),
        c_par2_ff=float(spec["c_par2_ff"]),
        hidden=int(args.hidden),
        W1_int=W1_i, b1_int=b1_i,
        W2_int=W2_i, b2_int=b2_i,
        pad1_p=pad1_p, pad1_m=pad1_m,
        pad2_p=pad2_p, pad2_m=pad2_m,
    )
    summary = {
        "tag": args.out_tag,
        "pdk": args.tech,
        "vdd_nom": vdd,
        "dims": [784, args.hidden, 10],
        "keep": [args.keep1, args.keep2],
        "k_max": [args.k1, args.k2],
        "n_synapses_active": nnz1 + nnz2,
        "n_synapses_l1": nnz1,
        "n_synapses_l2": nnz2,
        "total_unit_caps_syn": tot_cu_syn,
        "total_unit_caps_pad": tot_cu_pad,
        "total_unit_caps_all": tot_cu,
        "total_array_cap_pF": round(tot_cu * c_u / 1e3, 3),
        "cap_area_mm2": round(cap_area_mm2, 5),
        "n_physical_mosfets": n_fets,
        "acc_10k_nom": round(acc_nom, 2),
        "acc_10k_cap_low_0p8x": round(acc_clo, 2),
        "acc_10k_cap_high_1p2x": round(acc_chi, 2),
        "mc_dies": args.mc_dies,
        "mc_mean_acc": round(float(np.mean(mc_accs)), 2),
        "mc_std_acc": round(float(np.std(mc_accs)), 2),
        "mc_p05_acc": round(float(np.percentile(mc_accs, 5)), 2),
        "mc_worst_acc": round(float(np.min(mc_accs)), 2),
        "est_energy_cap_pJ": round(e_cap_sw_pj, 3),
        "est_energy_sa_clk_pJ": round(e_sa_pj, 3),
        "est_energy_total_pJ": round(e_est_tot_pj, 3),
        "t_cyc_ns": spec["t_cyc_ns"],
        "wall_sec": round(time.perf_counter() - t0, 1),
    }
    json_path = out_dir / f"{args.out_tag}.json"
    json_path.write_text(json.dumps(summary, indent=2))
    print(
        f"  [DONE] {args.out_tag} ({n_fets:,} FETs, {nnz1+nnz2:,} syn, {tot_cu:,} Cu = {tot_cu*c_u/1e3:.2f}pF, cap_area={cap_area_mm2:.4f}mm^2)\n"
        f"    10k MNIST: nom={acc_nom:.2f}% | C*0.8={acc_clo:.2f}% | C*1.2={acc_chi:.2f}% | "
        f"MC{args.mc_dies}={summary['mc_mean_acc']:.2f}% +/- {summary['mc_std_acc']:.2f}% (P05={summary['mc_p05_acc']:.2f}%, worst={summary['mc_worst_acc']:.2f}%)\n"
        f"    Est Energy: E_tot={e_est_tot_pj:.2f} pJ (caps={e_cap_sw_pj:.2f}pJ + SA/clk={e_sa_pj:.2f}pJ) | T={spec['t_cyc_ns']}ns\n"
        f"  [SAVED] {ckpt_path} & {json_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
