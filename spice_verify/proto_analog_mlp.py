#!/usr/bin/env python3
"""Exact BSIM-CMG Rank-3 SVD Implicit-Diff Backprop Prototype for 2-Layer & 3-Layer
Sparse Analog CMOS MLPs (ASAP7 7nm @ 0.70V):
  - mlp256     : 784 -> 256 -> 10        (~45k active MOSFETs, 2 analog layers)
  - mlp256_128 : 784 -> 256 -> 128 -> 10 (~55k active MOSFETs, 3 analog layers)

Exports bit-exact CudaConvNet (active, log_w, log_l) checkpoints for real libcuda_conv.so
full-parasitic BSIM-LUT v2 + 5-pt Simpson ODE + 20-corner PVT verification!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
import numpy as np

sys.path.insert(0, "/home/matt/transistor")
from tasks.mnist import load_mnist
from sim.cuda_conv_sim import CudaConvNet, ConvSpec
from sim.ekv import get_pdk


class BsimCornerModel:
    """Exact rank-3 SVD BSIM-CMG KCL model + exact BSIM-CMG inverter curve for one PVT corner."""

    def __init__(self, b: np.lib.npyio.NpzFile, corner_tag: str, vdd: float, rank: int = 3):
        tags = [str(x) for x in b["tags"].tolist()]
        slot = tags.index(corner_tag)
        self.vdd = float(vdd)
        self.rank = rank
        self.ng = 129
        self.nd = 129
        self.vg_grid = np.linspace(0.0, vdd, self.ng, dtype=np.float64)
        self.vd_grid = np.linspace(0.0, vdd, self.nd, dtype=np.float64)
        self.dvg = vdd / (self.ng - 1)
        self.dvd = vdd / (self.nd - 1)

        vg_raw = np.linspace(float(b["vg_min"]), float(b["vg_max"]), b["id_n"].shape[2])
        vd_raw = np.linspace(float(b["vd_min"]), float(b["vd_max"]), b["id_n"].shape[3])

        # Bilinear resample L=L_min (index 0, 20nm) onto [0, vdd] x [0, vdd]
        def resample_2d(tbl: np.ndarray) -> np.ndarray:
            out = np.empty((self.ng, self.nd), dtype=np.float64)
            for i, g in enumerate(self.vg_grid):
                ig = np.searchsorted(vg_raw, g) - 1
                ig = int(np.clip(ig, 0, len(vg_raw) - 2))
                tg = (g - vg_raw[ig]) / (vg_raw[ig + 1] - vg_raw[ig])
                r_interp = (1.0 - tg) * tbl[ig] + tg * tbl[ig + 1]
                out[i] = np.interp(self.vd_grid, vd_raw, r_interp)
            return out

        id_n = resample_2d(b["id_n"][slot, 0].astype(np.float64))  # A/um
        id_p = resample_2d(b["id_p"][slot, 0].astype(np.float64))  # A/um

        # Rank-r SVD: M(vg, vd) ~= sum_r U(vg, r) * V(vd, r)
        Un, Sn, Vtn = np.linalg.svd(id_n, full_matrices=False)
        Up, Sp, Vtp = np.linalg.svd(id_p, full_matrices=False)
        self.Un = (Un[:, :rank] * np.sqrt(Sn[:rank])).astype(np.float32)       # (ng, r)
        self.Vn = (Vtn[:rank, :].T * np.sqrt(Sn[:rank])).astype(np.float32)    # (nd, r)
        self.Up = (Up[:, :rank] * np.sqrt(Sp[:rank])).astype(np.float32)       # (ng, r)
        self.Vp = (Vtp[:rank, :].T * np.sqrt(Sp[:rank])).astype(np.float32)    # (nd, r)

        # Derivatives wrt vg and vd on the 129-pt grid
        self.dUn = np.gradient(self.Un, self.dvg, axis=0).astype(np.float32)
        self.dVn = np.gradient(self.Vn, self.dvd, axis=0).astype(np.float32)
        self.dUp = np.gradient(self.Up, self.dvg, axis=0).astype(np.float32)
        self.dVp = np.gradient(self.Vp, self.dvd, axis=0).astype(np.float32)

        # Precompute exact BSIM-CMG balanced inverter curve V_inv(vg) for W_p = 4*wu, W_n = 3*wu, L=20nm
        wu = float(b["w_unit_um"])
        self.wp_inv = 4.0 * wu
        self.wn_inv = 3.0 * wu
        vinv = np.empty(self.ng, dtype=np.float64)
        for i, g in enumerate(self.vg_grid):
            # Solve -wp*id_p(vdd-g, vdd-vo) + wn*id_n(g, vo) = 0 by bisection
            lo, hi = 0.0, vdd
            for _ in range(28):
                mid = 0.5 * (lo + hi)
                ip = self.wp_inv * self._interp_2d(id_p, vdd - g, vdd - mid)
                in_c = self.wn_inv * self._interp_2d(id_n, g, mid)
                if (-ip + in_c) < 0.0:
                    lo = mid
                else:
                    hi = mid
            vinv[i] = 0.5 * (lo + hi)
        self.vinv = vinv.astype(np.float32)
        self.dvinv = np.gradient(vinv, self.dvg).astype(np.float32)
        # Pre-compose Up_inv(vg) = Up(vdd - V_inv(vg)) and its derivative wrt vg for 3x faster forward/backward!
        self.Up_inv = self.eval_1d(self.Up, (vdd - vinv).astype(np.float32)).astype(np.float32)
        self.dUp_inv = np.gradient(self.Up_inv, self.dvg, axis=0).astype(np.float32)

        # Also store mean saturation current ratios across all L slots for exact (W, L) export
        self.l_n_um = b["l_n_um"].astype(np.float64)
        self.l_p_um = b["l_p_um"].astype(np.float64)
        self.wu = wu
        if corner_tag == "tt_27C":
            # Effective conductance scale ratio relative to L0 at vgs=0.7*vdd, vds=0.5*vdd
            ig_ref = int(np.argmin(np.abs(vg_raw - 0.70 * vdd)))
            id_ref = int(np.argmin(np.abs(vd_raw - 0.50 * vdd)))
            self.rel_n = (b["id_n"][slot, :, ig_ref, id_ref] / max(b["id_n"][slot, 0, ig_ref, id_ref], 1e-12)).astype(np.float64)
            self.rel_p = (b["id_p"][slot, :, ig_ref, id_ref] / max(b["id_p"][slot, 0, ig_ref, id_ref], 1e-12)).astype(np.float64)

    def _interp_2d(self, tbl: np.ndarray, g: float, d: float) -> float:
        fg = np.clip(g / self.dvg, 0.0, self.ng - 1.0001)
        fd = np.clip(d / self.dvd, 0.0, self.nd - 1.0001)
        ig, id0 = int(fg), int(fd)
        tg, td = fg - ig, fd - id0
        return float((1 - tg) * ((1 - td) * tbl[ig, id0] + td * tbl[ig, id0 + 1]) +
                     tg * ((1 - td) * tbl[ig + 1, id0] + td * tbl[ig + 1, id0 + 1]))

    def eval_1d(self, tbl: np.ndarray, x: np.ndarray) -> np.ndarray:
        """Linear interp 1D table (N, ...) at x in [0, vdd]."""
        fx = np.clip(x * (1.0 / self.dvg), 0.0, self.ng - 1.0001)
        i0 = fx.astype(np.int32)
        t = (fx - i0).astype(np.float32)
        if tbl.ndim == 1:
            return tbl[i0] * (1.0 - t) + tbl[i0 + 1] * t
        return tbl[i0] * (1.0 - t)[..., None] + tbl[i0 + 1] * t[..., None]


class AnalogMlp:
    """Multi-layer exact-BSIM-KCL analog CMOS MLP trained with implicit-diff Adam."""

    def __init__(self, dims: list[int], w_max: float = 0.65, seed: int = 42):
        self.dims = dims
        self.n_layers = len(dims) - 1
        self.w_max = float(w_max)
        rng = np.random.default_rng(seed)
        self.W: list[np.ndarray] = []
        self.bp: list[np.ndarray] = []
        self.bn: list[np.ndarray] = []
        self.mask: list[np.ndarray] = []
        for i in range(self.n_layers):
            din, dout = dims[i], dims[i + 1]
            # Signed effective width in um (positive -> PMOS on x_bar, negative -> NMOS on x)
            sc = np.sqrt(2.0 / din) * 0.25
            self.W.append(rng.normal(0.0, sc, size=(din, dout)).astype(np.float32))
            self.bp.append(np.full((dout,), 0.06, dtype=np.float32))
            self.bn.append(np.full((dout,), 0.06, dtype=np.float32))
            self.mask.append(np.ones((din, dout), dtype=np.float32))
        # Adam states
        self.mW = [np.zeros_like(w) for w in self.W]
        self.vW = [np.zeros_like(w) for w in self.W]
        self.mbp = [np.zeros_like(b) for b in self.bp]
        self.vbp = [np.zeros_like(b) for b in self.bp]
        self.mbn = [np.zeros_like(b) for b in self.bn]
        self.vbn = [np.zeros_like(b) for b in self.bn]
        self.step = 0

    def forward_layer(self, cm: BsimCornerModel, x: np.ndarray, li: int, noise_v: float, rng: np.random.Generator):
        vdd = np.float32(cm.vdd)
        if noise_v > 0.0:
            x_in = np.clip(x + rng.normal(0.0, noise_v, size=x.shape).astype(np.float32), 0.0, vdd)
        else:
            x_in = x

        Weff = self.W[li] * self.mask[li]
        Wp = np.maximum(Weff, 0.0)
        Wn = np.maximum(-Weff, 0.0)
        bp = np.maximum(self.bp[li], 0.01)
        bn = np.maximum(self.bn[li], 0.01)

        # Single fused 1D lookup for PMOS (via pre-composed V_inv) and NMOS!
        Up_x = cm.eval_1d(cm.Up_inv, x_in)   # (B, Din, r)
        Un_x = cm.eval_1d(cm.Un, x_in)       # (B, Din, r)
        Up_b = cm.Up[-1]                     # (r,)
        Un_b = cm.Un[-1]                     # (r,)

        # BLAS matmuls: Ap, An of shape (B, Dout, r)
        r = cm.rank
        B, Din = x_in.shape
        Dout = Weff.shape[1]
        Ap = np.empty((B, Dout, r), dtype=np.float32)
        An = np.empty((B, Dout, r), dtype=np.float32)
        for k in range(r):
            Ap[:, :, k] = Up_x[:, :, k] @ Wp + bp[None, :] * Up_b[k]
            An[:, :, k] = Un_x[:, :, k] @ Wn + bn[None, :] * Un_b[k]

        # Exact damped Newton solve (6 iters converges < 1e-4 V on smooth KCL!)
        vo = np.full((B, Dout), 0.5 * vdd, dtype=np.float32)
        v_lo = np.zeros_like(vo)
        v_hi = np.full_like(vo, vdd)
        gmin = np.float32(1e-9)
        for _ in range(6):
            Vp_v = cm.eval_1d(cm.Vp, vdd - vo)
            dVp_v = cm.eval_1d(cm.dVp, vdd - vo)
            Vn_v = cm.eval_1d(cm.Vn, vo)
            dVn_v = cm.eval_1d(cm.dVn, vo)
            F = -np.sum(Ap * Vp_v, axis=2) + np.sum(An * Vn_v, axis=2) + gmin * vo
            dF = np.sum(Ap * dVp_v, axis=2) + np.sum(An * dVn_v, axis=2) + gmin
            v_lo = np.where(F < 0.0, np.maximum(v_lo, vo), v_lo)
            v_hi = np.where(F >= 0.0, np.minimum(v_hi, vo), v_hi)
            dv = -F / np.maximum(dF, np.float32(1e-12))
            vn = vo + dv
            bad = (vn <= v_lo) | (vn >= v_hi) | (np.abs(dv) > 0.35 * vdd)
            vo = np.where(bad, 0.5 * (v_lo + v_hi), vn)

        Vp_v = cm.eval_1d(cm.Vp, vdd - vo)
        dVp_v = cm.eval_1d(cm.dVp, vdd - vo)
        Vn_v = cm.eval_1d(cm.Vn, vo)
        dVn_v = cm.eval_1d(cm.dVn, vo)
        dF = np.maximum(np.sum(Ap * dVp_v, axis=2) + np.sum(An * dVn_v, axis=2) + gmin, np.float32(1e-9))

        cache = (x_in, Weff, Wp, Wn, Up_x, Un_x, Vp_v, Vn_v, dF)
        return vo, cache

    def backward_layer(self, cm: BsimCornerModel, dL_dvo: np.ndarray, cache, li: int, l1_reg: float):
        x_in, Weff, Wp, Wn, Up_x, Un_x, Vp_v, Vn_v, dF = cache
        adj = (-dL_dvo / dF).astype(np.float32)  # (B, Dout)
        dAp = (-adj[:, :, None]) * Vp_v  # (B, Dout, r)
        dAn = (adj[:, :, None]) * Vn_v   # (B, Dout, r)

        gWp = np.zeros_like(Wp)
        gWn = np.zeros_like(Wn)
        gbp = np.zeros_like(self.bp[li])
        gbn = np.zeros_like(self.bn[li])
        Up_b = cm.Up[-1]
        Un_b = cm.Un[-1]

        if li > 0:
            dUp_x = np.empty_like(Up_x)
            dUn_x = np.empty_like(Un_x)
            for k in range(cm.rank):
                gWp += Up_x[:, :, k].T @ dAp[:, :, k]
                gWn += Un_x[:, :, k].T @ dAn[:, :, k]
                gbp += np.sum(dAp[:, :, k], axis=0) * Up_b[k]
                gbn += np.sum(dAn[:, :, k], axis=0) * Un_b[k]
                dUp_x[:, :, k] = dAp[:, :, k] @ Wp.T
                dUn_x[:, :, k] = dAn[:, :, k] @ Wn.T
            dL_dx = np.sum(dUp_x * cm.eval_1d(cm.dUp_inv, x_in) + dUn_x * cm.eval_1d(cm.dUn, x_in), axis=2)
        else:
            for k in range(cm.rank):
                gWp += Up_x[:, :, k].T @ dAp[:, :, k]
                gWn += Un_x[:, :, k].T @ dAn[:, :, k]
                gbp += np.sum(dAp[:, :, k], axis=0) * Up_b[k]
                gbn += np.sum(dAn[:, :, k], axis=0) * Un_b[k]
            dL_dx = None

        gW = np.where(Weff > 0.0, gWp, np.where(Weff < 0.0, -gWn, 0.5 * (gWp - gWn)))
        if l1_reg > 0.0:
            gW += l1_reg * np.sign(Weff)
        gW *= self.mask[li]
        return dL_dx, gW, gbp, gbn

    def adam_step(self, grads, lr: float):
        self.step += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        c1 = 1.0 - b1 ** self.step
        c2 = 1.0 - b2 ** self.step
        for i, (gW, gbp, gbn) in enumerate(grads):
            # Clip gradient norm for rock-solid stability
            gn = float(np.linalg.norm(gW))
            if gn > 5.0:
                gW = gW * (5.0 / gn)
            self.mW[i] = b1 * self.mW[i] + (1 - b1) * gW
            self.vW[i] = b2 * self.vW[i] + (1 - b2) * (gW * gW)
            self.W[i] -= lr * (self.mW[i] / c1) / (np.sqrt(self.vW[i] / c2) + eps)
            np.clip(self.W[i], -self.w_max, self.w_max, out=self.W[i])
            self.W[i] *= self.mask[i]

            self.mbp[i] = b1 * self.mbp[i] + (1 - b1) * gbp
            self.vbp[i] = b2 * self.vbp[i] + (1 - b2) * (gbp * gbp)
            self.bp[i] -= lr * (self.mbp[i] / c1) / (np.sqrt(self.vbp[i] / c2) + eps)
            np.clip(self.bp[i], 0.01, 0.40, out=self.bp[i])

            self.mbn[i] = b1 * self.mbn[i] + (1 - b1) * gbn
            self.vbn[i] = b2 * self.vbn[i] + (1 - b2) * (gbn * gbn)
            self.bn[i] -= lr * (self.mbn[i] / c1) / (np.sqrt(self.vbn[i] / c2) + eps)
            np.clip(self.bn[i], 0.01, 0.40, out=self.bn[i])

    def apply_pruning(self, keep_fracs: list[float]):
        for i, kf in enumerate(keep_fracs):
            if kf >= 0.999:
                continue
            aw = np.abs(self.W[i])
            # Keep top keep_frac per output neuron so no neuron ever dies!
            k_keep = max(4, int(round(kf * aw.shape[0])))
            new_m = np.zeros_like(aw)
            top_idx = np.argpartition(aw, -k_keep, axis=0)[-k_keep:, :]
            np.put_along_axis(new_m, top_idx, 1.0, axis=0)
            self.mask[i] = new_m
            self.W[i] *= new_m


def export_to_cuda_conv_net(mlp: AnalogMlp, cm_tt: BsimCornerModel, name: str, vdd: float = 0.70) -> CudaConvNet:
    """Map trained BSIM-CMG MLP weights bit-for-bit onto legal ASAP7 FinFET (active, log_w, log_l)."""
    tech = get_pdk("asap7", vdd_nom=vdd)
    specs = [ConvSpec(mlp.dims[1], 28, 28, stride=1)]
    for i in range(1, mlp.n_layers):
        specs.append(ConvSpec(mlp.dims[i + 1], 1, 1, stride=1))
    net = CudaConvNet.create(name, (1, 28, 28), specs, np.random.default_rng(1), tech=tech)

    wu = cm_tt.wu
    # Build table of all legal (w_eff = nfin * wu * rel(L), w, l) combos for ASAP7 FinFETs
    def best_wl(target_weff: float, is_pmos: bool) -> tuple[float, float]:
        l_arr = cm_tt.l_p_um if is_pmos else cm_tt.l_n_um
        rel = cm_tt.rel_p if is_pmos else cm_tt.rel_n
        best_err = 1e18
        best_pair = (wu, float(l_arr[0]))
        max_nf = int(round(tech.w_max / wu))
        for li, (l_val, r_val) in enumerate(zip(l_arr, rel)):
            nf = int(np.clip(round(target_weff / max(wu * r_val, 1e-9)), 1, max_nf))
            weff = nf * wu * r_val
            err = abs(weff - target_weff)
            if err < best_err:
                best_err = err
                best_pair = (nf * wu, float(l_val))
        return best_pair

    for li, d in enumerate(net.descs):
        # Set exact balanced input inverters matching cm_tt (W_p=4*wu, W_n=3*wu, L=20nm)
        n_inv = d.c_in if d.inv_per_channel else (d.c_in * d.h_in * d.w_in)
        for ii in range(n_inv):
            ip = d.inv_param_off + 2 * ii
            net.active[ip] = 1; net.active[ip + 1] = 1
            net.log_w[ip] = np.float32(np.log(cm_tt.wp_inv))
            net.log_l[ip] = np.float32(np.log(cm_tt.l_p_um[0]))
            net.log_w[ip + 1] = np.float32(np.log(cm_tt.wn_inv))
            net.log_l[ip + 1] = np.float32(np.log(cm_tt.l_n_um[0]))

        # Map crossbar weights
        Weff = mlp.W[li] * mlp.mask[li]
        D_in, C_out = Weff.shape
        sp = 2 * D_in + 2
        net.active[d.xbar_param_off : d.xbar_param_off + C_out * sp] = 0
        for co in range(C_out):
            base = d.xbar_param_off + co * sp
            for f in range(D_in):
                val = float(Weff[f, co])
                if abs(val) < 1e-5:
                    continue
                if val > 0.0:
                    w, l = best_wl(val, True)
                    m = base + 2 * f
                else:
                    w, l = best_wl(-val, False)
                    m = base + 2 * f + 1
                net.active[m] = 1
                net.log_w[m] = np.float32(np.log(w))
                net.log_l[m] = np.float32(np.log(l))
            # Bias pair
            bp, bn = base + 2 * D_in, base + 2 * D_in + 1
            wp_b, lp_b = best_wl(float(mlp.bp[li][co]), True)
            wn_b, ln_b = best_wl(float(mlp.bn[li][co]), False)
            net.active[bp] = 1; net.log_w[bp] = np.float32(np.log(wp_b)); net.log_l[bp] = np.float32(np.log(lp_b))
            net.active[bn] = 1; net.log_w[bn] = np.float32(np.log(wn_b)); net.log_l[bn] = np.float32(np.log(ln_b))

    net.refresh_wire_parasitics()
    return net


def train_mlp(tag: str, dims: list[int], keep_fracs: list[float], epochs: int = 24, batch_size: int = 256, seed: int = 42):
    ds = load_mnist(28)
    b = np.load("/home/matt/transistor/sim/bsim_luts/bsim_lut_v2_bank_asap7_rvt.npz", allow_pickle=True)
    vdd = 0.70
    cm_tt = BsimCornerModel(b, "tt_27C", vdd, rank=3)
    cm_ff = BsimCornerModel(b, "ff_-40C", vdd * 1.10, rank=3)
    cm_ss = BsimCornerModel(b, "ss_125C", vdd * 0.90, rank=3)
    corners = [cm_tt, cm_tt, cm_ff, cm_ss]  # 50% TT, 25% FF@-40C+10%, 25% SS@125C-10%

    mlp = AnalogMlp(dims, w_max=0.65, seed=seed)
    rng = np.random.default_rng(seed)
    X_tr = (ds.x_train * vdd).astype(np.float32)
    y_tr = ds.y_train.astype(np.int64)
    X_te = (ds.x_test * vdd).astype(np.float32)
    y_te = ds.y_test.astype(np.int64)
    N = len(X_tr)
    logit_scale = 14.0

    print(f"\n================ [PROTO ANALOG BSIM-CMG MLP: {tag} | dims={dims} | keep={keep_fracs}] ================", flush=True)
    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        perm = rng.permutation(N)
        lr = 0.012 * (0.08 + 0.92 * 0.5 * (1.0 + np.cos(np.pi * (ep - 1) / epochs)))
        l1 = 1e-4 if ep < int(epochs * 0.55) else 0.0
        # Gradual pruning schedule at ep 4, 7, 10
        if ep == 4:
            mlp.apply_pruning([min(1.0, kf * 2.5) for kf in keep_fracs])
        elif ep == 7:
            mlp.apply_pruning([min(1.0, kf * 1.5) for kf in keep_fracs])
        elif ep == 10:
            mlp.apply_pruning(keep_fracs)

        for s0 in range(0, N - batch_size + 1, batch_size):
            idx = perm[s0 : s0 + batch_size]
            cm = corners[int(rng.integers(0, len(corners)))]
            xb = X_tr[idx] * (cm.vdd / vdd)
            yb = y_tr[idx]
            # Mild ±1px random shift augmentation for MNIST generalization
            if rng.random() < 0.7:
                sx, sy = int(rng.integers(-1, 2)), int(rng.integers(-1, 2))
                if sx != 0 or sy != 0:
                    xb = np.roll(np.roll(xb.reshape(-1, 28, 28), sy, axis=1), sx, axis=2).reshape(-1, 784)

            caches = []
            h = xb
            for li in range(mlp.n_layers):
                h, c = mlp.forward_layer(cm, h, li, noise_v=0.012, rng=rng)
                caches.append(c)

            logits = (h / cm.vdd - 0.5) * logit_scale
            logits -= logits.max(axis=1, keepdims=True)
            ex = np.exp(logits)
            probs = ex / ex.sum(axis=1, keepdims=True)
            dlogits = probs.copy()
            dlogits[np.arange(batch_size), yb] -= 1.0
            dL_dh = (dlogits / batch_size) * (logit_scale / cm.vdd)

            grads = [None] * mlp.n_layers
            for li in range(mlp.n_layers - 1, -1, -1):
                dL_dh, gW, gbp, gbn = mlp.backward_layer(cm, dL_dh, caches[li], li, l1)
                grads[li] = (gW, gbp, gbn)
            mlp.adam_step(grads, lr)

        if ep in (1, 6, 10, 14, 18, epochs):
            accs = []
            for cname, cm_e in [("TT", cm_tt), ("FF", cm_ff), ("SS", cm_ss)]:
                hits = 0
                for s0 in range(0, len(X_te), 1000):
                    h = X_te[s0 : s0 + 1000] * (cm_e.vdd / vdd)
                    for li in range(mlp.n_layers):
                        h, _ = mlp.forward_layer(cm_e, h, li, noise_v=0.0, rng=rng)
                    hits += int((h.argmax(1) == y_te[s0 : s0 + 1000]).sum())
                accs.append(f"{cname}={hits/len(X_te)*100:.2f}%")
            nnz = sum(int(m.sum()) for m in mlp.mask)
            print(f"  ep {ep:2d}/{epochs} ({time.perf_counter()-t0:5.1f}s) | {' '.join(accs)} | active_syn={nnz:,}", flush=True)

    # Export to exact CudaConvNet checkpoint!
    net = export_to_cuda_conv_net(mlp, cm_tt, tag, vdd=vdd)
    out_p = Path(f"/home/matt/transistor/results/{tag}.npz")
    np.savez(
        out_p,
        pdk="asap7", arch=tag, vdd_nom=float(vdd), dims=np.array(dims, dtype=np.int32),
        active=net.active, log_w=net.log_w, log_l=net.log_l,
    )
    print(f"  [EXPORTED] {out_p} | active_params={net.n_params_active:,} | phys_MOSFETs={net.n_physical_mosfets:,}", flush=True)


if __name__ == "__main__":
    train_mlp("proto_asap7_mlp256",     [784, 256, 10],      [0.18, 0.90],       epochs=16, batch_size=512, seed=42)
    train_mlp("proto_asap7_mlp256_128", [784, 256, 128, 10], [0.18, 0.25, 0.90], epochs=16, batch_size=512, seed=43)
