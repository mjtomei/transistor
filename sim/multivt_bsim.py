#!/usr/bin/env python3
"""Manufacturable Discrete Multi-VT BSIM-LUT v2 Physics Engine & Implicit-Diff GPU Layers.

Supports 100% unmodified official foundry PDK multi-VT flavors:
  - SKY130A 130 nm:
      NMOS flavors: lvt (nfet_01v8_lvt, Lmin=0.15u), rvt (nfet_01v8, Lmin=0.15u)
      PMOS flavors: lvt (pfet_01v8_lvt, Lmin=0.35u), rvt (pfet_01v8, Lmin=0.15u), hvt (pfet_01v8_hvt, Lmin=0.15u)
  - ASAP7 7 nm FinFET:
      NMOS & PMOS flavors: slvt, lvt, rvt, sram (all Lmin=20nm, 1 fin=0.072um)

Manufacturable 0-DRC-Area-Penalty Granularities (respecting SKY130A lvtn/hvtp 0.36-0.74um halos):
  - Level 1 (`layer`):     Per-layer, per-polarity (inverter_vt_n/p vs syn_vt_n/p)
  - Level 2a (`neuron`):   Per-neuron (per-row) learnable discrete paired VT via Gumbel-Softmax STE
  - Level 2b (`neuron_np`): Per-neuron independent NMOS-row & PMOS-row learnable discrete VT via Gumbel-Softmax STE
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from sim.ekv import get_pdk
from sim.layout_parasitics import compute_mlp_layout_parasitics, ChipLayoutParasitics

REPO_ROOT = Path(__file__).resolve().parent.parent
LN20 = float(math.log(20.0))

# Official unmodified foundry PDK multi-VT specifications
VT_PDK_SPEC: dict[str, dict[str, Any]] = {
    "sky130": {
        "n_vts": ["lvt", "rvt"],
        "p_vts": ["lvt", "rvt", "hvt"],
        "pair_vts": [
            ("lvt", "lvt", "lvt"),
            ("rvt", "rvt", "rvt"),
            ("hvt", "rvt", "hvt"),  # SKY130A has no nfet_01v8_hvt; highest-VT NMOS is nfet_01v8 (rvt)
        ],
        "bank_name": {
            "lvt": "sky130_lvt",
            "rvt": "sky130_rvt",
            "hvt": "sky130_hvt",
        },
        "spice_subckt": {
            ("n", "lvt"): "sky130_fd_pr__nfet_01v8_lvt",
            ("n", "rvt"): "sky130_fd_pr__nfet_01v8",
            ("n", "hvt"): "sky130_fd_pr__nfet_01v8",
            ("p", "lvt"): "sky130_fd_pr__pfet_01v8_lvt",
            ("p", "rvt"): "sky130_fd_pr__pfet_01v8",
            ("p", "hvt"): "sky130_fd_pr__pfet_01v8_hvt",
        },
        "default_l_syn": {
            ("n", "lvt"): 0.28,
            ("n", "rvt"): 0.28,
            ("p", "lvt"): 0.35,
            ("p", "rvt"): 0.28,
            ("p", "hvt"): 0.28,
        },
        "avt_n": 4.5e-3,
        "avt_p": 5.0e-3,
        "w_unit": 0.500,
    },
    "asap7": {
        "n_vts": ["slvt", "lvt", "rvt", "sram"],
        "p_vts": ["slvt", "lvt", "rvt", "sram"],
        "pair_vts": [
            ("slvt", "slvt", "slvt"),
            ("lvt", "lvt", "lvt"),
            ("rvt", "rvt", "rvt"),
            ("sram", "sram", "sram"),
        ],
        "bank_name": {
            "slvt": "asap7_slvt",
            "lvt": "asap7_lvt",
            "rvt": "asap7_rvt",
            "sram": "asap7_sram",
        },
        "spice_subckt": {
            ("n", "slvt"): "nmos_slvt",
            ("n", "lvt"): "nmos_lvt",
            ("n", "rvt"): "nmos_rvt",
            ("n", "sram"): "nmos_sram",
            ("p", "slvt"): "pmos_slvt",
            ("p", "lvt"): "pmos_lvt",
            ("p", "rvt"): "pmos_rvt",
            ("p", "sram"): "pmos_sram",
        },
        "default_l_syn": {
            ("n", "slvt"): 0.020, ("n", "lvt"): 0.020, ("n", "rvt"): 0.020, ("n", "sram"): 0.020,
            ("p", "slvt"): 0.020, ("p", "lvt"): 0.020, ("p", "rvt"): 0.020, ("p", "sram"): 0.020,
        },
        "avt_n": 1.2e-3,
        "avt_p": 1.3e-3,
        "w_unit": 0.072,
    },
}


def resolve_vt_bank_path(pdk: str, vt: str) -> Path:
    bname = VT_PDK_SPEC[pdk]["bank_name"][vt]
    fn = f"bsim_lut_v2_bank_{bname}.npz"
    for d in (REPO_ROOT / "sim" / "bsim_luts_multivt", REPO_ROOT / "sim" / "bsim_luts"):
        cand = d / fn
        if cand.exists():
            return cand
    raise FileNotFoundError(f"Could not find BSIM-LUT v2 bank '{fn}' in sim/bsim_luts_multivt or sim/bsim_luts")


def load_vt_banks(pdk: str, vts: list[str]) -> dict[str, dict[str, np.ndarray]]:
    out = {}
    for vt in sorted(set(vts)):
        p = resolve_vt_bank_path(pdk, vt)
        with np.load(p, allow_pickle=True) as z:
            out[vt] = {k: z[k] for k in z.files}
    return out


def parse_inv_vt_spec(spec_str: str, n_layers: int, pdk: str) -> list[tuple[str, str]]:
    """Parse inverter VT spec like 'lvt', 'lvt:rvt', or 'lvt:rvt,lvt:lvt' into [(vt_n, vt_p)] per layer."""
    parts = [s.strip().lower() for s in spec_str.split(",") if s.strip()]
    if len(parts) == 1:
        parts = parts * n_layers
    assert len(parts) == n_layers, f"inv_vt '{spec_str}' must have 1 or {n_layers} entries"
    res = []
    for p in parts:
        if ":" in p:
            vn, vp = [x.strip() for x in p.split(":", 1)]
        else:
            vn = "rvt" if (pdk == "sky130" and p == "hvt") else p
            vp = p
        assert vn in VT_PDK_SPEC[pdk]["n_vts"], f"Invalid NMOS VT '{vn}' for {pdk}"
        assert vp in VT_PDK_SPEC[pdk]["p_vts"], f"Invalid PMOS VT '{vp}' for {pdk}"
        res.append((vn, vp))
    return res


def parse_layer_vt_list(spec_str: str, n_layers: int, valid_vts: list[str], pdk: str, is_n: bool) -> list[str]:
    parts = [s.strip().lower() for s in spec_str.split(",") if s.strip()]
    if len(parts) == 1:
        parts = parts * n_layers
    assert len(parts) == n_layers, f"VT list '{spec_str}' must have 1 or {n_layers} entries"
    out = []
    for p in parts:
        if pdk == "sky130" and is_n and p == "hvt":
            p = "rvt"
        assert p in valid_vts, f"Invalid {'NMOS' if is_n else 'PMOS'} VT '{p}' for {pdk} (valid: {valid_vts})"
        out.append(p)
    return out


def _resample_2d_table(
    tbl: np.ndarray,
    vg_raw: np.ndarray, vd_raw: np.ndarray,
    vg_grid: np.ndarray, vd_grid: np.ndarray,
    dvth_s: float = 0.0,
) -> np.ndarray:
    ng = len(vg_grid)
    nd = len(vd_grid)
    out = np.empty((ng, nd), dtype=np.float64)
    for i, g in enumerate(vg_grid):
        ge = float(np.clip(g - dvth_s, vg_raw[0], vg_raw[-1]))
        ig = int(np.clip(np.searchsorted(vg_raw, ge) - 1, 0, len(vg_raw) - 2))
        tg = (ge - vg_raw[ig]) / (vg_raw[ig + 1] - vg_raw[ig])
        row = (1.0 - tg) * tbl[ig] + tg * tbl[ig + 1]
        out[i] = np.interp(vd_grid, vd_raw, row)
    return out


def _interp_2d_scalar(tbl: np.ndarray, inv_dvg: float, inv_dvd: float, g: float, d: float) -> float:
    ng, nd = tbl.shape
    fg = np.clip(g * inv_dvg, 0.0, ng - 1.0001)
    fd = np.clip(d * inv_dvd, 0.0, nd - 1.0001)
    ig, id0 = int(fg), int(fd)
    tg, td = fg - ig, fd - id0
    return float(
        (1.0 - tg) * ((1.0 - td) * tbl[ig, id0] + td * tbl[ig, id0 + 1])
        + tg * ((1.0 - td) * tbl[ig + 1, id0] + td * tbl[ig + 1, id0 + 1])
    )


def compute_balanced_inv_w0(
    pdk: str, wu: float, vdd: float,
    id_n_inv_tt: np.ndarray, id_p_inv_tt: np.ndarray,
    ng: int, nd: int,
) -> tuple[float, float]:
    """Choose integer-finger (wp_inv0, wn_inv0) so nominal TT inverter trip point V_M ~ Vdd/2."""
    inv_dvg = (ng - 1) / vdd
    inv_dvd = (nd - 1) / vdd
    tech = get_pdk(pdk, vdd_nom=vdd)
    wn_nf = 5
    wn_inv0 = float(np.clip(wn_nf * wu, tech.w_min, tech.w_max * 0.25))
    # Match I_p(Vdd/2, Vdd/2) * wp == I_n(Vdd/2, Vdd/2) * wn
    in_mid = _interp_2d_scalar(id_n_inv_tt, inv_dvg, inv_dvd, 0.5 * vdd, 0.5 * vdd)
    ip_mid = max(_interp_2d_scalar(id_p_inv_tt, inv_dvg, inv_dvd, 0.5 * vdd, 0.5 * vdd), 1e-12)
    ratio = in_mid / ip_mid
    wp_nf = int(np.clip(round(wn_nf * ratio), 2, 20))
    wp_inv0 = float(np.clip(wp_nf * wu, tech.w_min, tech.w_max * 0.25))
    return wp_inv0, wn_inv0


class BsimMultiVtLayerCorner:
    """Multi-VT rank-4 SVD BSIM physics tensors for ONE layer & ONE PVT corner on CUDA."""

    def __init__(
        self,
        banks: dict[str, dict[str, np.ndarray]],
        pdk: str,
        proc: str,
        temp_c: float,
        vdd: float,
        inv_vt_n: str,
        inv_vt_p: str,
        n_vts: list[str],
        p_vts: list[str],
        wp_inv0: float,
        wn_inv0: float,
        device: torch.device,
        rank: int = 4,
        l_syn_n_um: float | None = None,
        l_syn_p_um: float | None = None,
    ):
        self.pdk = pdk
        self.name = f"{proc}_{int(temp_c)}C_{vdd:.2f}V"
        self.vdd = float(vdd)
        self.rank = rank
        self.ng = 129
        self.nd = 129
        self.dvg = vdd / (self.ng - 1)
        self.dvd = vdd / (self.nd - 1)
        self.inv_dvg = (self.ng - 1) / vdd
        self.inv_dvd = (self.nd - 1) / vdd
        self.inv_vt_n = inv_vt_n
        self.inv_vt_p = inv_vt_p
        self.n_vts = list(n_vts)
        self.p_vts = list(p_vts)
        self.wp_inv0 = float(wp_inv0)
        self.wn_inv0 = float(wn_inv0)
        self.tech = get_pdk(pdk, vdd_nom=vdd)
        self.wu = float(banks[inv_vt_n]["w_unit_um"])

        c_tag = f"{proc}_{int(temp_c)}C"
        vg_grid = np.linspace(0.0, vdd, self.ng, dtype=np.float64)
        vd_grid = np.linspace(0.0, vdd, self.nd, dtype=np.float64)

        def get_slice(vt: str, is_p: bool, l_req: float | None, is_inv: bool = False):
            b = banks[vt]
            tags = [str(x) for x in b["tags"].tolist()]
            slot = tags.index(c_tag)
            l_arr = b["l_p_um" if is_p else "l_n_um"].astype(np.float64)
            if is_inv:
                l_idx = 0
            else:
                if l_req is None:
                    l_req_eff = VT_PDK_SPEC[pdk]["default_l_syn"][("p" if is_p else "n", vt)]
                else:
                    l_req_eff = float(l_req)
                l_idx = int(np.argmin(np.abs(l_arr - l_req_eff)))
            vg_raw = np.linspace(float(b["vg_min"]), float(b["vg_max"]), b["id_n"].shape[2])
            vd_raw = np.linspace(float(b["vd_min"]), float(b["vd_max"]), b["id_n"].shape[3])
            raw_tbl = b["id_p" if is_p else "id_n"][slot, l_idx].astype(np.float64)
            id_2d = _resample_2d_table(raw_tbl, vg_raw, vd_raw, vg_grid, vd_grid)
            c_gg = float(b["c_gg_p_f_per_um" if is_p else "c_gg_n_f_per_um"][l_idx])
            c_dd = float(b["c_dd_p_f_per_um" if is_p else "c_dd_n_f_per_um"][l_idx])
            return id_2d, float(l_arr[l_idx]), c_gg, c_dd

        # 1) Exact L_min BSIM inverter transfer curve V_inv(x) for (inv_vt_n, inv_vt_p)
        id_n_inv, self.l_inv_n, self.c_gg_n_inv, self.c_dd_n_inv = get_slice(inv_vt_n, False, None, is_inv=True)
        id_p_inv, self.l_inv_p, self.c_gg_p_inv, self.c_dd_p_inv = get_slice(inv_vt_p, True, None, is_inv=True)

        vinv = np.empty(self.ng, dtype=np.float64)
        for i, g in enumerate(vg_grid):
            lo, hi = 0.0, vdd
            for _ in range(28):
                mid = 0.5 * (lo + hi)
                ip = self.wp_inv0 * _interp_2d_scalar(id_p_inv, self.inv_dvg, self.inv_dvd, vdd - g, vdd - mid)
                in_c = self.wn_inv0 * _interp_2d_scalar(id_n_inv, self.inv_dvg, self.inv_dvd, g, mid)
                if (-ip + in_c) < 0.0:
                    lo = mid
                else:
                    hi = mid
            vinv[i] = 0.5 * (lo + hi)

        g_mid_idx = int(np.argmin(np.abs(vinv - 0.5 * vdd)))
        vg_m = float(vg_grid[g_mid_idx])
        vo_m = float(vinv[g_mid_idx])
        eps_v = 0.01 * vdd
        f_p = -self.wp_inv0 * _interp_2d_scalar(id_p_inv, self.inv_dvg, self.inv_dvd, vdd - vg_m, vdd - min(vdd, vo_m + eps_v)) \
              + self.wn_inv0 * _interp_2d_scalar(id_n_inv, self.inv_dvg, self.inv_dvd, vg_m, min(vdd, vo_m + eps_v))
        f_m = -self.wp_inv0 * _interp_2d_scalar(id_p_inv, self.inv_dvg, self.inv_dvd, vdd - vg_m, vdd - max(0.0, vo_m - eps_v)) \
              + self.wn_inv0 * _interp_2d_scalar(id_n_inv, self.inv_dvg, self.inv_dvd, vg_m, max(0.0, vo_m - eps_v))
        g_vm = max((f_p - f_m) / (2.0 * eps_v), 1e-9)
        g_rail = max(self.wp_inv0 * _interp_2d_scalar(id_p_inv, self.inv_dvg, self.inv_dvd, vdd, 0.5 * vdd) / (0.5 * vdd), 1e-9)
        self.g_inv0 = float(math.sqrt(g_vm * g_rail))
        self.p_inv0 = float(0.15 * self.wp_inv0 * _interp_2d_scalar(id_p_inv, self.inv_dvg, self.inv_dvd, vdd - vg_m, vdd - vo_m) * vdd)
        self.c_dd_inv0 = self.c_dd_p_inv * self.wp_inv0 + self.c_dd_n_inv * self.wn_inv0
        self.c_gg_inv0 = self.c_gg_p_inv * self.wp_inv0 + self.c_gg_n_inv * self.wn_inv0
        self.vm_inv = vg_m

        dT = (temp_c + 273.15) - 300.15
        self.temp_c = float(temp_c)
        self.temp_r_mult = max(0.25, 1.0 + self.tech.alpha_metal_temp * dT)
        self.rw_unit = max(0.01 * self.tech.r_wire_ohm_per_um, self.tech.r_wire_ohm_per_um * self.temp_r_mult)

        fx_inv = np.clip((vdd - vinv) * self.inv_dvg, 0.0, self.ng - 1.0001)
        i0_inv = fx_inv.astype(np.int64)
        t_inv = (fx_inv - i0_inv).astype(np.float32)

        # 2) Stacked rank-4 SVD tables for all allowed NMOS synapse VT flavors
        Un_list, dUn_list, Vn_list, dVn_list = [], [], [], []
        self.l_syn_n_vals, c_gg_n_list, c_dd_n_list = [], [], []
        for vt in self.n_vts:
            id_n, l_val, cgg, cdd = get_slice(vt, False, l_syn_n_um, is_inv=False)
            Un, Sn, Vtn = np.linalg.svd(id_n, full_matrices=False)
            Un_np = (Un[:, :rank] * np.sqrt(Sn[:rank])).astype(np.float32)
            Vn_np = (Vtn[:rank, :].T * np.sqrt(Sn[:rank])).astype(np.float32)
            Un_list.append(Un_np)
            dUn_list.append(np.gradient(Un_np, self.dvg, axis=0).astype(np.float32))
            Vn_list.append(Vn_np)
            dVn_list.append(np.gradient(Vn_np, self.dvd, axis=0).astype(np.float32))
            self.l_syn_n_vals.append(l_val)
            c_gg_n_list.append(cgg)
            c_dd_n_list.append(cdd)

        # 3) Stacked rank-4 SVD tables for all allowed PMOS synapse VT flavors
        Up_list, Up_inv_list, dUp_inv_list, Vp_list, dVp_list = [], [], [], [], []
        self.l_syn_p_vals, c_gg_p_list, c_dd_p_list = [], [], []
        for vt in self.p_vts:
            id_p, l_val, cgg, cdd = get_slice(vt, True, l_syn_p_um, is_inv=False)
            Up, Sp, Vtp = np.linalg.svd(id_p, full_matrices=False)
            Up_np = (Up[:, :rank] * np.sqrt(Sp[:rank])).astype(np.float32)
            Vp_np = (Vtp[:rank, :].T * np.sqrt(Sp[:rank])).astype(np.float32)
            Up_inv_np = Up_np[i0_inv] * (1.0 - t_inv)[:, None] + Up_np[i0_inv + 1] * t_inv[:, None]
            Up_list.append(Up_np)
            Up_inv_list.append(Up_inv_np)
            dUp_inv_list.append(np.gradient(Up_inv_np, self.dvg, axis=0).astype(np.float32))
            Vp_list.append(Vp_np)
            dVp_list.append(np.gradient(Vp_np, self.dvd, axis=0).astype(np.float32))
            self.l_syn_p_vals.append(l_val)
            c_gg_p_list.append(cgg)
            c_dd_p_list.append(cdd)

        # Shape: (ng, K, R) for direct fast indexing tbl[i0] -> (..., K, R)!
        self.Un = torch.tensor(np.stack(Un_list, axis=1), device=device)
        self.dUn = torch.tensor(np.stack(dUn_list, axis=1), device=device)
        self.Vn = torch.tensor(np.stack(Vn_list, axis=1), device=device)
        self.dVn = torch.tensor(np.stack(dVn_list, axis=1), device=device)
        self.Un_b = self.Un[-1]  # (Kn, R)

        self.Up = torch.tensor(np.stack(Up_list, axis=1), device=device)
        self.Up_inv = torch.tensor(np.stack(Up_inv_list, axis=1), device=device)
        self.dUp_inv = torch.tensor(np.stack(dUp_inv_list, axis=1), device=device)
        self.Vp = torch.tensor(np.stack(Vp_list, axis=1), device=device)
        self.dVp = torch.tensor(np.stack(dVp_list, axis=1), device=device)
        self.Up_b = self.Up[-1]  # (Kp, R)

        self.c_gg_n_vec = torch.tensor(c_gg_n_list, dtype=torch.float32, device=device)
        self.c_dd_n_vec = torch.tensor(c_dd_n_list, dtype=torch.float32, device=device)
        self.c_gg_p_vec = torch.tensor(c_gg_p_list, dtype=torch.float32, device=device)
        self.c_dd_p_vec = torch.tensor(c_dd_p_list, dtype=torch.float32, device=device)

    def eval_1d_multi(self, tbl: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """tbl: (ng, K, R), x: (...) -> (..., K, R)."""
        fx = torch.clamp(x * self.inv_dvg, 0.0, self.ng - 1.0001)
        i0 = fx.long()
        t = (fx - i0.float()).unsqueeze(-1).unsqueeze(-1)
        return tbl[i0] * (1.0 - t) + tbl[i0 + 1] * t


class BsimMultiVtKclLayerFn(torch.autograd.Function):
    """Exact damped-Newton Multi-VT BSIM KCL forward + exact implicit-diff backward for
    (x_in, W, bp, bn, alpha_p, alpha_n) -> (vo, p_stat, dF)!"""

    @staticmethod
    def forward(ctx, x_in, W, mask, bp, bn, alpha_p, alpha_n, cm: BsimMultiVtLayerCorner, noise_v: float):
        vdd = cm.vdd
        x_noisy = torch.clamp(x_in + torch.randn_like(x_in) * noise_v, 0.0, vdd) if noise_v > 0.0 else x_in

        Weff = W * mask
        Wp = torch.relu(Weff)
        Wn = torch.relu(-Weff)
        bp_c = torch.clamp(bp, min=0.01 * cm.wu)
        bn_c = torch.clamp(bn, min=0.01 * cm.wu)

        Up_x = cm.eval_1d_multi(cm.Up_inv, x_noisy)  # (B, Din, Kp, R)
        Un_x = cm.eval_1d_multi(cm.Un, x_noisy)      # (B, Din, Kn, R)

        # Direct cuBLAS GEMM (5-10x faster than 4D einsum on GPU!)
        Ap = Up_x.permute(0, 2, 3, 1).matmul(Wp).permute(0, 3, 1, 2) + bp_c[None, :, None, None] * cm.Up_b[None, None, :, :]
        An = Un_x.permute(0, 2, 3, 1).matmul(Wn).permute(0, 3, 1, 2) + bn_c[None, :, None, None] * cm.Un_b[None, None, :, :]

        B, Dout = x_noisy.shape[0], Weff.shape[1]
        vo = torch.full((B, Dout), 0.5 * vdd, device=x_in.device, dtype=torch.float32)
        v_lo = torch.zeros_like(vo)
        v_hi = torch.full_like(vo, vdd)
        gmin = 1e-9

        ap_b = alpha_p.unsqueeze(0)  # (1, Dout, Kp)
        an_b = alpha_n.unsqueeze(0)  # (1, Dout, Kn)

        for _ in range(14):
            Vp_v = cm.eval_1d_multi(cm.Vp, vdd - vo)
            dVp_v = cm.eval_1d_multi(cm.dVp, vdd - vo)
            Vn_v = cm.eval_1d_multi(cm.Vn, vo)
            dVn_v = cm.eval_1d_multi(cm.dVn, vo)
            Ip_k = (Ap * Vp_v).sum(dim=-1)
            In_m = (An * Vn_v).sum(dim=-1)
            gp_k = (Ap * dVp_v).sum(dim=-1)
            gn_m = (An * dVn_v).sum(dim=-1)
            F_val = -(Ip_k * ap_b).sum(dim=-1) + (In_m * an_b).sum(dim=-1) + gmin * vo
            dF = (gp_k * ap_b).sum(dim=-1) + (gn_m * an_b).sum(dim=-1) + gmin
            v_lo = torch.where(F_val < 0.0, torch.maximum(v_lo, vo), v_lo)
            v_hi = torch.where(F_val >= 0.0, torch.minimum(v_hi, vo), v_hi)
            dv = -F_val / torch.clamp(dF, min=1e-12)
            vn = torch.clamp(vo + dv, 0.0, vdd)
            converged = (dv.abs() < 1e-5 * vdd) | (F_val.abs() < 1e-12)
            bad = (~converged) & ((vn <= v_lo) | (vn >= v_hi) | (dv.abs() > 0.35 * vdd))
            vo = torch.where(converged, vn, torch.where(bad, 0.5 * (v_lo + v_hi), vn))

        Vp_v = cm.eval_1d_multi(cm.Vp, vdd - vo)
        dVp_v = cm.eval_1d_multi(cm.dVp, vdd - vo)
        Vn_v = cm.eval_1d_multi(cm.Vn, vo)
        dVn_v = cm.eval_1d_multi(cm.dVn, vo)
        Ip_k = (Ap * Vp_v).sum(dim=-1)
        In_m = (An * Vn_v).sum(dim=-1)
        gp_k = (Ap * dVp_v).sum(dim=-1)
        gn_m = (An * dVn_v).sum(dim=-1)
        gp_tot = (gp_k * ap_b).sum(dim=-1)
        gn_tot = (gn_m * an_b).sum(dim=-1)
        dF = torch.clamp(gp_tot + gn_tot + gmin, min=1e-9)
        Ip_tot = (Ip_k * ap_b).sum(dim=-1)
        p_stat = Ip_tot.abs().sum(dim=1).mean() * vdd

        ctx.cm = cm
        ctx.save_for_backward(
            x_noisy, Weff, mask, Wp, Wn, alpha_p, alpha_n,
            Up_x, Un_x, Vp_v, Vn_v, dVp_v, dVn_v,
            Ip_k, In_m, gp_k, gn_m, gp_tot, Ip_tot, dF,
        )
        return vo, p_stat, dF

    @staticmethod
    def backward(ctx, dL_dvo, dL_dp, dL_ddF):
        cm: BsimMultiVtLayerCorner = ctx.cm
        (
            x_noisy, Weff, mask, Wp, Wn, alpha_p, alpha_n,
            Up_x, Un_x, Vp_v, Vn_v, dVp_v, dVn_v,
            Ip_k, In_m, gp_k, gn_m, gp_tot, Ip_tot, dF,
        ) = ctx.saved_tensors
        B = x_noisy.shape[0]

        has_dp = (dL_dp is not None) and (float(dL_dp.abs()) > 0.0)
        if has_dp:
            c_p = (dL_dp * (cm.vdd / B)) * torch.sign(Ip_tot)  # (B, Dout)
            # Exact total derivative of p_stat wrt vo: d(Ip)/d(vo) = -gp_tot
            dL_dvo_eff = dL_dvo - c_p * gp_tot
        else:
            c_p = torch.zeros_like(Ip_tot)
            dL_dvo_eff = dL_dvo

        adj = -dL_dvo_eff / dF  # (B, Dout)
        s_p = -adj + c_p        # sensitivity wrt Ip_tot
        s_n = adj               # sensitivity wrt In_tot
        s_g = dL_ddF if dL_ddF is not None else torch.zeros_like(dF)

        g_alpha_p = (s_p.unsqueeze(-1) * Ip_k + s_g.unsqueeze(-1) * gp_k).sum(dim=0) if ctx.needs_input_grad[5] else None
        g_alpha_n = (s_n.unsqueeze(-1) * In_m + s_g.unsqueeze(-1) * gn_m).sum(dim=0) if ctx.needs_input_grad[6] else None

        ap_b = alpha_p.unsqueeze(0).unsqueeze(-1)  # (1, Dout, Kp, 1)
        an_b = alpha_n.unsqueeze(0).unsqueeze(-1)  # (1, Dout, Kn, 1)
        dAp = ap_b * (s_p.unsqueeze(-1).unsqueeze(-1) * Vp_v + s_g.unsqueeze(-1).unsqueeze(-1) * dVp_v)
        dAn = an_b * (s_n.unsqueeze(-1).unsqueeze(-1) * Vn_v + s_g.unsqueeze(-1).unsqueeze(-1) * dVn_v)

        Din, Dout = Wp.shape
        gWp = Up_x.permute(1, 0, 2, 3).reshape(Din, -1).matmul(dAp.permute(0, 2, 3, 1).reshape(-1, Dout))
        gWn = Un_x.permute(1, 0, 2, 3).reshape(Din, -1).matmul(dAn.permute(0, 2, 3, 1).reshape(-1, Dout))
        gbp = (dAp * cm.Up_b[None, None, :, :]).sum(dim=(0, 2, 3))
        gbn = (dAn * cm.Un_b[None, None, :, :]).sum(dim=(0, 2, 3))
        gW = torch.where(Weff > 0.0, gWp, torch.where(Weff < 0.0, -gWn, 0.5 * (gWp - gWn))) * mask

        if ctx.needs_input_grad[0]:
            dUp_x = dAp.permute(0, 2, 3, 1).matmul(Wp.T).permute(0, 3, 1, 2)
            dUn_x = dAn.permute(0, 2, 3, 1).matmul(Wn.T).permute(0, 3, 1, 2)
            dL_dx = (
                (dUp_x * cm.eval_1d_multi(cm.dUp_inv, x_noisy)).sum(dim=(-2, -1))
                + (dUn_x * cm.eval_1d_multi(cm.dUn, x_noisy)).sum(dim=(-2, -1))
            )
        else:
            dL_dx = None
        return dL_dx, gW, None, gbp, gbn, g_alpha_p, g_alpha_n, None, None


def smooth_max(x: torch.Tensor, dim: int = -1, beta: float = 12.0) -> torch.Tensor:
    xm = x.detach().amax(dim=dim, keepdim=True).clamp(min=1e-15)
    return xm.squeeze(dim) * (torch.logsumexp(beta * (x / xm), dim=dim) / beta)


class AnalogMultiVtBsimMlp(torch.nn.Module):
    """Multi-VT Analog CMOS MLP supporting Level 1 (per-layer/polarity) & Level 2 (per-neuron Gumbel-Softmax STE)."""

    def __init__(
        self,
        dims: list[int],
        keep_target: list[float],
        w_max: float,
        w_min_eff: float,
        pdk: str,
        vdd_nom: float,
        vt_mode: str,
        n_vts: list[str],
        p_vts: list[str],
        pair_vts: list[tuple[str, str, str]],
        fixed_syn_vt_n: list[str] | None = None,
        fixed_syn_vt_p: list[str] | None = None,
        seed: int = 42,
        layout_style: str = "standard",
    ):
        super().__init__()
        self.dims = dims
        self.n_layers = len(dims) - 1
        self.w_max = float(w_max)
        self.w_min_eff = float(w_min_eff)
        self.pdk = pdk
        self.vdd_nom = float(vdd_nom)
        self.layout_style = str(layout_style)
        self.layout_rc: ChipLayoutParasitics | None = None
        self.vt_mode = vt_mode
        self.n_vts = list(n_vts)
        self.p_vts = list(p_vts)
        self.pair_vts = list(pair_vts)  # [(label, vn, vp), ...]

        g = torch.Generator().manual_seed(seed)
        self.W = torch.nn.ParameterList()
        self.bp = torch.nn.ParameterList()
        self.bn = torch.nn.ParameterList()
        self.log_inv_mult = torch.nn.Parameter(torch.zeros((self.n_layers,), dtype=torch.float32))
        self.masks: list[torch.Tensor] = []

        # Per-layer VT assignment parameters / fixed buffers
        self.vt_logits_pair = torch.nn.ParameterList()
        self.vt_logits_p = torch.nn.ParameterList()
        self.vt_logits_n = torch.nn.ParameterList()
        self.fixed_alpha_p: list[torch.Tensor] = []
        self.fixed_alpha_n: list[torch.Tensor] = []

        # Mapping matrices for paired mode: pair_to_n (K_pair, K_n), pair_to_p (K_pair, K_p)
        p2n = np.zeros((len(self.pair_vts), len(self.n_vts)), dtype=np.float32)
        p2p = np.zeros((len(self.pair_vts), len(self.p_vts)), dtype=np.float32)
        for pi, (_, vn, vp) in enumerate(self.pair_vts):
            p2n[pi, self.n_vts.index(vn)] = 1.0
            p2p[pi, self.p_vts.index(vp)] = 1.0
        self.register_buffer("pair_to_n", torch.tensor(p2n))
        self.register_buffer("pair_to_p", torch.tensor(p2p))

        tech = get_pdk(pdk, vdd_nom=vdd_nom)
        dev_pitch = max(4.5 * tech.w_min, 12.0 * tech.l_min)
        self.inv_wire_um = []
        self.out_wire_um = []

        for i in range(self.n_layers):
            din, dout = dims[i], dims[i + 1]
            sc = math.sqrt(2.0 / din) * (0.28 * w_max)
            self.W.append(torch.nn.Parameter(torch.randn((din, dout), generator=g) * sc))
            self.bp.append(torch.nn.Parameter(torch.full((dout,), 0.08 * w_max)))
            self.bn.append(torch.nn.Parameter(torch.full((dout,), 0.08 * w_max)))
            self.masks.append(torch.ones((din, dout), dtype=torch.float32))

            if vt_mode == "layer":
                assert fixed_syn_vt_n is not None and fixed_syn_vt_p is not None
                ap = torch.zeros((dout, len(self.p_vts)), dtype=torch.float32)
                an = torch.zeros((dout, len(self.n_vts)), dtype=torch.float32)
                ap[:, self.p_vts.index(fixed_syn_vt_p[i])] = 1.0
                an[:, self.n_vts.index(fixed_syn_vt_n[i])] = 1.0
                self.fixed_alpha_p.append(ap)
                self.fixed_alpha_n.append(an)
            elif vt_mode == "neuron":
                self.vt_logits_pair.append(torch.nn.Parameter(torch.zeros((dout, len(self.pair_vts)), dtype=torch.float32)))
            elif vt_mode == "neuron_np":
                self.vt_logits_p.append(torch.nn.Parameter(torch.zeros((dout, len(self.p_vts)), dtype=torch.float32)))
                self.vt_logits_n.append(torch.nn.Parameter(torch.zeros((dout, len(self.n_vts)), dtype=torch.float32)))
            else:
                raise ValueError(f"Unknown vt_mode: {vt_mode}")

            act_f = 0.5 * keep_target[i]
            eff_devs = max(2.0, (2 * din + 2) * act_f)
            tile_side = max(dev_pitch, math.sqrt(eff_devs) * dev_pitch + 0.5 * dev_pitch)
            inv_w = max(5.0 * dev_pitch, tile_side * math.sqrt(dout) * 1.2 + 6.0 * dev_pitch)
            out_w = max(3.0 * dev_pitch, tile_side * 1.5)
            if dout > 10:
                self.inv_wire_um.append(float(inv_w))
                self.out_wire_um.append(float(max(out_w, 0.70 * inv_w)))
            else:
                self.inv_wire_um.append(float(inv_w * max(0.15, act_f)))
                self.out_wire_um.append(float(out_w))

    def to_device_buffers(self, device: torch.device):
        self.masks = [m.to(device) for m in self.masks]
        self.fixed_alpha_p = [a.to(device) for a in self.fixed_alpha_p]
        self.fixed_alpha_n = [a.to(device) for a in self.fixed_alpha_n]

    def refresh_layout_rc(
        self,
        cm_ref_list: list[BsimMultiVtLayerCorner],
        target_keep: list[float] | None = None,
    ) -> ChipLayoutParasitics:
        """Recompute exact Track-1/Track-2 layout RC + PDN parasitics for multi-VT MLP."""
        with torch.no_grad():
            im_np = torch.exp(self.log_inv_mult).detach().cpu().numpy()
            wp_l, wn_l, bp_l, bn_l, inv_wp, inv_wn = [], [], [], [], [], []
            for i in range(self.n_layers):
                weff = (self.W[i].detach() * self.masks[i].detach()).cpu().numpy()
                if target_keep is not None and float(self.masks[i].mean().item()) > target_keep[i] * 1.25:
                    aw = np.abs(weff)
                    k_keep = max(4, int(round(target_keep[i] * aw.shape[0])))
                    idx_top = np.argpartition(aw, -k_keep, axis=0)[-k_keep:]
                    proj = np.zeros_like(weff)
                    np.put_along_axis(proj, idx_top, np.take_along_axis(weff, idx_top, axis=0), axis=0)
                    weff = proj
                wp_l.append(np.maximum(weff, 0.0))
                wn_l.append(np.maximum(-weff, 0.0))
                bp_l.append(self.bp[i].detach().cpu().numpy())
                bn_l.append(self.bn[i].detach().cpu().numpy())
                inv_wp.append(float(cm_ref_list[i].wp_inv0 * im_np[i]))
                inv_wn.append(float(cm_ref_list[i].wn_inv0 * im_np[i]))
            lp = compute_mlp_layout_parasitics(
                self.pdk, self.dims, wp_l, wn_l, inv_wp, inv_wn, bp_l, bn_l,
                layout_style=self.layout_style,
            )
            self.layout_rc = lp
            return lp

    def apply_pruning(self, keep_fracs: list[float]):
        with torch.no_grad():
            for i, kf in enumerate(keep_fracs):
                if kf >= 0.999:
                    continue
                aw = self.W[i].abs()
                k_keep = max(4, int(round(kf * aw.shape[0])))
                _, top_idx = torch.topk(aw, k_keep, dim=0)
                new_m = torch.zeros_like(aw)
                new_m.scatter_(0, top_idx, 1.0)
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
            for p in list(self.vt_logits_pair) + list(self.vt_logits_p) + list(self.vt_logits_n):
                p.clamp_(-6.0, 6.0)

    def _get_alphas(self, li: int, tau: float, hard: bool, use_gumbel: bool) -> tuple[torch.Tensor, torch.Tensor]:
        if self.vt_mode == "layer":
            return self.fixed_alpha_p[li], self.fixed_alpha_n[li]
        elif self.vt_mode == "neuron":
            logits = self.vt_logits_pair[li]
            if use_gumbel:
                a_pair = F.gumbel_softmax(logits, tau=tau, hard=hard, dim=-1)
            else:
                soft = F.softmax(logits / max(tau, 1e-3), dim=-1)
                if hard:
                    idx = soft.argmax(dim=-1, keepdim=True)
                    oh = torch.zeros_like(soft).scatter_(-1, idx, 1.0)
                    a_pair = oh - soft.detach() + soft
                else:
                    a_pair = soft
            return a_pair @ self.pair_to_p, a_pair @ self.pair_to_n
        else:
            def sel(logits: torch.Tensor) -> torch.Tensor:
                if use_gumbel:
                    return F.gumbel_softmax(logits, tau=tau, hard=hard, dim=-1)
                soft = F.softmax(logits / max(tau, 1e-3), dim=-1)
                if hard:
                    idx = soft.argmax(dim=-1, keepdim=True)
                    oh = torch.zeros_like(soft).scatter_(-1, idx, 1.0)
                    return oh - soft.detach() + soft
                return soft
            return sel(self.vt_logits_p[li]), sel(self.vt_logits_n[li])

    @torch.no_grad()
    def get_discrete_neuron_vts(self) -> list[tuple[list[str], list[str]]]:
        """Return exact discrete [(vt_n_list, vt_p_list)] for each layer."""
        out = []
        for i in range(self.n_layers):
            ap, an = self._get_alphas(i, tau=0.1, hard=True, use_gumbel=False)
            p_idx = ap.argmax(dim=-1).cpu().tolist()
            n_idx = an.argmax(dim=-1).cpu().tolist()
            out.append(([self.n_vts[k] for k in n_idx], [self.p_vts[k] for k in p_idx]))
        return out

    def forward(
        self,
        x: torch.Tensor,
        layer_cms: list[BsimMultiVtLayerCorner],
        noise_v: float,
        quantize_ste: bool = False,
        vt_tau: float = 0.5,
        vt_hard: bool = True,
        vt_gumbel: bool = False,
        use_layout_rc: bool = True,
    ):
        h = x
        p_tot = torch.zeros((), device=x.device)
        d_tot = torch.zeros((), device=x.device)
        e_dyn = torch.zeros((), device=x.device)
        inv_mults = torch.exp(self.log_inv_mult)
        wu = layer_cms[0].wu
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
        alphas = [self._get_alphas(i, tau=vt_tau, hard=vt_hard, use_gumbel=vt_gumbel) for i in range(self.n_layers)]

        lp = self.layout_rc if use_layout_rc else None
        tau_stages = []

        for i in range(self.n_layers):
            cm = layer_cms[i]
            ap, an = alphas[i]  # (Dout, Kp), (Dout, Kn)
            h_in = h
            h, p_xb, dF = BsimMultiVtKclLayerFn.apply(h_in, W_effs[i], self.masks[i], bp_effs[i], bn_effs[i], ap, an, cm, noise_v)
            im = inv_mults[i]
            Weff = W_effs[i] * self.masks[i]
            Wp = torch.relu(Weff)
            Wn = torch.relu(-Weff)

            # Per-neuron effective gate & drain capacitance per um (differentiable wrt alpha_p, alpha_n!)
            c_gg_p_o = ap @ cm.c_gg_p_vec  # (Dout,)
            c_dd_p_o = ap @ cm.c_dd_p_vec  # (Dout,)
            c_gg_n_o = an @ cm.c_gg_n_vec  # (Dout,)
            c_dd_n_o = an @ cm.c_dd_n_vec  # (Dout,)

            if lp is not None:
                lrc = lp.layers[i]
                tm = cm.temp_r_mult
                c_inv_gate = (Wp * c_gg_p_o.unsqueeze(0)).sum(dim=1)
                c_inv_tot = c_inv_gate + cm.c_dd_inv0 * im + lrc.c_inv_wire_f
                r_inv_drv = 1.0 / (cm.g_inv0 * im)
                r_inv_w = lrc.r_inv_wire_ohm * tm
                tau_inv_i = r_inv_drv * c_inv_tot + r_inv_w * (0.5 * lrc.c_inv_wire_f + c_inv_gate)
                used_p_mask = (Wp > 0.0).any(dim=1)
                if used_p_mask.any():
                    tau_inv_l = smooth_max(tau_inv_i[used_p_mask], dim=0, beta=10.0)
                    e_dyn = e_dyn + (c_inv_tot[used_p_mask] * h_in[:, used_p_mask].var(dim=0, unbiased=False)).sum()
                else:
                    tau_inv_l = torch.zeros((), device=x.device)

                c_dev_out = c_dd_p_o * (Wp.sum(dim=0) + bp_effs[i]) + c_dd_n_o * (Wn.sum(dim=0) + bn_effs[i])
                if i + 1 < self.n_layers:
                    cm_next = layer_cms[i + 1]
                    im_next = inv_mults[i + 1]
                    _, an_next = alphas[i + 1]
                    c_gg_n_next_o = an_next @ cm_next.c_gg_n_vec
                    Wn_next = torch.relu(-(W_effs[i + 1] * self.masks[i + 1]))
                    c_next_g = cm_next.c_gg_inv0 * im_next + (Wn_next * c_gg_n_next_o.unsqueeze(0)).sum(dim=1)
                else:
                    c_next_g = torch.full(
                        (self.dims[i + 1],),
                        10e-15 if self.pdk == "sky130" else (2e-15 if self.pdk == "asap7" else cm.tech.out_load_cap_f),
                        device=x.device,
                    )
                c_out_tot = c_dev_out + c_next_g + lrc.c_out_wire_f
                r_rail = lrc.r_out_elmore_ohm * tm
                r_br = lrc.r_bridge_ohm * tm
                tau_xb_bo = (1.0 / dF + r_rail) * c_out_tot.unsqueeze(0) + r_br * (0.5 * lrc.c_bridge_f + c_next_g.unsqueeze(0))
                tau_xb_l = smooth_max(tau_xb_bo, dim=1, beta=12.0).mean()
                tau_stages.append(tau_inv_l)
                tau_stages.append(tau_xb_l)
                e_dyn = e_dyn + (c_out_tot * h.var(dim=0, unbiased=False)).sum()
            else:
                # Legacy heuristic wire-RC
                c_inv_load = (Wp * c_gg_p_o.unsqueeze(0)).sum(dim=1) + cm.c_dd_inv0 * im + cm.tech.c_wire_f_per_um * self.inv_wire_um[i]
                r_inv = 1.0 / (cm.g_inv0 * im) + cm.rw_unit * self.inv_wire_um[i]
                tau_inv_i = LN20 * r_inv * c_inv_load
                tau_inv_l = smooth_max(tau_inv_i, dim=0, beta=12.0)

                c_out_j = (
                    c_dd_p_o * (Wp.sum(dim=0) + bp_effs[i])
                    + c_dd_n_o * (Wn.sum(dim=0) + bn_effs[i])
                    + cm.tech.c_wire_f_per_um * self.out_wire_um[i]
                )
                if i + 1 < self.n_layers:
                    cm_next = layer_cms[i + 1]
                    im_next = inv_mults[i + 1]
                    _, an_next = alphas[i + 1]
                    c_gg_n_next_o = an_next @ cm_next.c_gg_n_vec
                    Wn_next = torch.relu(-(W_effs[i + 1] * self.masks[i + 1]))
                    c_next_g = cm_next.c_gg_inv0 * im_next + (Wn_next * c_gg_n_next_o.unsqueeze(0)).sum(dim=1)
                    c_out_j = c_out_j + c_next_g
                else:
                    c_out_j = c_out_j + cm.tech.out_load_cap_f

                r_xbar_bo = 1.0 / dF + cm.rw_unit * self.out_wire_um[i]
                tau_xbar_bo = LN20 * r_xbar_bo * c_out_j.unsqueeze(0)
                tau_xbar_l = smooth_max(tau_xbar_bo, dim=1, beta=10.0).mean()
                d_tot = d_tot + tau_inv_l + tau_xbar_l

            p_inv_l = (self.dims[i] * cm.p_inv0) * im
            p_tot = p_tot + p_xb + p_inv_l

        if lp is not None:
            s1 = sum(tau_stages)
            s2 = sum(t * t for t in tau_stages)
            d_tot = s1 + (LN20 - 1.0) * torch.sqrt(s2 + 1e-24)

        e_tot = p_tot * d_tot + e_dyn
        return h, p_tot, d_tot, e_tot


def build_multivt_corners(
    pdk: str,
    vdd_nom: float,
    inv_vts: list[tuple[str, str]],
    n_vts: list[str],
    p_vts: list[str],
    device: torch.device,
    l_syn_n_um: float | None = None,
    l_syn_p_um: float | None = None,
) -> tuple[list[BsimMultiVtLayerCorner], list[list[BsimMultiVtLayerCorner]], dict[str, dict[str, np.ndarray]]]:
    """Build 5-corner PVT training pool (TTx3, FF, SS, FS, SF) for all layers."""
    all_needed = list(n_vts) + list(p_vts) + [v for pair in inv_vts for v in pair]
    banks = load_vt_banks(pdk, all_needed)

    # Compute balanced base inverter widths (wp_inv0, wn_inv0) at nominal TT@27C per layer
    inv_w0_per_layer = []
    wu = float(banks[n_vts[0]]["w_unit_um"])
    ng_inv, nd_inv = 129, 129
    vg_g = np.linspace(0.0, vdd_nom, ng_inv, dtype=np.float64)
    vd_g = np.linspace(0.0, vdd_nom, nd_inv, dtype=np.float64)
    for vn, vp in inv_vts:
        bn, bp = banks[vn], banks[vp]
        sn = [str(x) for x in bn["tags"].tolist()].index("tt_27C")
        sp = [str(x) for x in bp["tags"].tolist()].index("tt_27C")
        vg_rn = np.linspace(float(bn["vg_min"]), float(bn["vg_max"]), bn["id_n"].shape[2])
        vd_rn = np.linspace(float(bn["vd_min"]), float(bn["vd_max"]), bn["id_n"].shape[3])
        vg_rp = np.linspace(float(bp["vg_min"]), float(bp["vg_max"]), bp["id_p"].shape[2])
        vd_rp = np.linspace(float(bp["vd_min"]), float(bp["vd_max"]), bp["id_p"].shape[3])
        idn = _resample_2d_table(bn["id_n"][sn, 0].astype(np.float64), vg_rn, vd_rn, vg_g, vd_g)
        idp = _resample_2d_table(bp["id_p"][sp, 0].astype(np.float64), vg_rp, vd_rp, vg_g, vd_g)
        inv_w0_per_layer.append(compute_balanced_inv_w0(pdk, wu, vdd_nom, idn, idp, ng_inv, nd_inv))

    def mk_corner(proc: str, tc: float, vdd: float) -> list[BsimMultiVtLayerCorner]:
        return [
            BsimMultiVtLayerCorner(
                banks, pdk, proc, tc, vdd,
                inv_vt_n=inv_vts[li][0], inv_vt_p=inv_vts[li][1],
                n_vts=n_vts, p_vts=p_vts,
                wp_inv0=inv_w0_per_layer[li][0], wn_inv0=inv_w0_per_layer[li][1],
                device=device, l_syn_n_um=l_syn_n_um, l_syn_p_um=l_syn_p_um,
            )
            for li in range(len(inv_vts))
        ]

    cm_tt = mk_corner("tt", 27.0, vdd_nom)
    cm_ff = mk_corner("ff", -40.0, vdd_nom * 1.10)
    cm_ss = mk_corner("ss", 125.0, vdd_nom * 0.90)
    cm_fs = mk_corner("fs", -40.0, vdd_nom * 0.90)
    cm_sf = mk_corner("sf", 125.0, vdd_nom * 0.90)
    pool = [cm_tt, cm_tt, cm_tt, cm_ff, cm_ss, cm_fs, cm_sf]
    return cm_tt, pool, banks


def export_multivt_checkpoint(
    mlp: AnalogMultiVtBsimMlp,
    cm_tt: list[BsimMultiVtLayerCorner],
    pdk: str,
    vdd_nom: float,
    out_npz: Path,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Export exact DRC-legal integer-finger discrete-VT checkpoint (.npz) compatible with both
    legacy decoders and multi-VT SPICE/Magic/KLayout verification!"""
    tech = get_pdk(pdk, vdd_nom=vdd_nom)
    wu = cm_tt[0].wu
    max_nf = max(1, int(round(min(tech.w_max, mlp.w_max) / wu)))
    max_nf_b = max(1, int(round(min(tech.w_max, 0.50 * mlp.w_max) / wu)))
    inv_mults = torch.exp(mlp.log_inv_mult).detach().cpu().numpy()
    disc_vts = mlp.get_discrete_neuron_vts()

    # Build packed CudaConvNet parameter layout so legacy indices match 1:1
    # Layer 0: 1 shared inverter pair (2 params), then C_out * (2*Din + 2)
    # Layer l>0: Din inverter pairs (2*Din params), then C_out * (2*Din + 2)
    total_params = 0
    for li in range(mlp.n_layers):
        din, dout = mlp.dims[li], mlp.dims[li + 1]
        n_inv = 1 if li == 0 else din
        total_params += 2 * n_inv + dout * (2 * din + 2)

    active = np.zeros(total_params, dtype=np.uint8)
    log_w = np.zeros(total_params, dtype=np.float32)
    log_l = np.zeros(total_params, dtype=np.float32)

    def snap_w(target_w: float, is_bias: bool = False) -> float | None:
        if (not is_bias) and target_w < 0.45 * wu:
            return None
        nf_hi = max_nf_b if is_bias else max_nf
        nf = int(np.clip(round(target_w / wu), 1, nf_hi))
        return float(np.clip(nf * wu, tech.w_min, tech.w_max))

    off = 0
    n_fets_phys = 0
    inv_vt_n_list, inv_vt_p_list = [], []
    inv_l_n_list, inv_l_p_list = [], []
    vt_arrays = {}

    for li in range(mlp.n_layers):
        din, dout = mlp.dims[li], mlp.dims[li + 1]
        cm = cm_tt[li]
        im = float(inv_mults[li])
        # Snap inverter width to exact integer fingers
        wp_i = float(np.clip(round(cm.wp_inv0 * im / wu) * wu, tech.w_min, tech.w_max))
        wn_i = float(np.clip(round(cm.wn_inv0 * im / wu) * wu, tech.w_min, tech.w_max))
        inv_vt_n_list.append(cm.inv_vt_n)
        inv_vt_p_list.append(cm.inv_vt_p)
        inv_l_n_list.append(cm.l_inv_n)
        inv_l_p_list.append(cm.l_inv_p)

        n_inv = 1 if li == 0 else din
        for ii in range(n_inv):
            ip = off + 2 * ii
            active[ip] = 1; active[ip + 1] = 1
            log_w[ip] = np.float32(np.log(wp_i)); log_l[ip] = np.float32(np.log(cm.l_inv_p))
            log_w[ip + 1] = np.float32(np.log(wn_i)); log_l[ip + 1] = np.float32(np.log(cm.l_inv_n))
        off += 2 * n_inv

        Weff = (mlp.W[li].detach().cpu().numpy() * mlp.masks[li].detach().cpu().numpy())
        bp_np = mlp.bp[li].detach().cpu().numpy()
        bn_np = mlp.bn[li].detach().cpu().numpy()
        vn_list, vp_list = disc_vts[li]
        ln_per_nr = [cm.l_syn_n_vals[cm.n_vts.index(v)] for v in vn_list]
        lp_per_nr = [cm.l_syn_p_vals[cm.p_vts.index(v)] for v in vp_list]
        vt_arrays[f"neuron_vt_n_l{li}"] = np.array(vn_list)
        vt_arrays[f"neuron_vt_p_l{li}"] = np.array(vp_list)
        vt_arrays[f"neuron_l_n_l{li}"] = np.array(ln_per_nr, dtype=np.float32)
        vt_arrays[f"neuron_l_p_l{li}"] = np.array(lp_per_nr, dtype=np.float32)

        sp = 2 * din + 2
        used_p_in = set()
        for co in range(dout):
            base = off + co * sp
            lp_c, ln_c = lp_per_nr[co], ln_per_nr[co]
            for f in range(din):
                val = float(Weff[f, co])
                if abs(val) < 1e-6:
                    continue
                if val > 0.0:
                    w = snap_w(val, False)
                    if w is not None:
                        m = base + 2 * f
                        active[m] = 1; log_w[m] = np.float32(np.log(w)); log_l[m] = np.float32(np.log(lp_c))
                        used_p_in.add(f); n_fets_phys += 1
                else:
                    w = snap_w(-val, False)
                    if w is not None:
                        m = base + 2 * f + 1
                        active[m] = 1; log_w[m] = np.float32(np.log(w)); log_l[m] = np.float32(np.log(ln_c))
                        n_fets_phys += 1
            bp_i, bn_i = base + 2 * din, base + 2 * din + 1
            wp_b = snap_w(float(bp_np[co]), True)
            wn_b = snap_w(float(bn_np[co]), True)
            active[bp_i] = 1; log_w[bp_i] = np.float32(np.log(wp_b)); log_l[bp_i] = np.float32(np.log(lp_c)); n_fets_phys += 1
            active[bn_i] = 1; log_w[bn_i] = np.float32(np.log(wn_b)); log_l[bn_i] = np.float32(np.log(ln_c)); n_fets_phys += 1
        n_fets_phys += 2 * len(used_p_in)
        off += dout * sp

    payload = dict(
        pdk=pdk,
        arch=f"mlp_{'_'.join(map(str, mlp.dims))}",
        vdd_nom=float(vdd_nom),
        dims=np.array(mlp.dims, dtype=np.int32),
        vt_mode=mlp.vt_mode,
        inv_vt_n=np.array(inv_vt_n_list),
        inv_vt_p=np.array(inv_vt_p_list),
        inv_l_n_um=np.array(inv_l_n_list, dtype=np.float32),
        inv_l_p_um=np.array(inv_l_p_list, dtype=np.float32),
        inv_wire_um=np.array(mlp.inv_wire_um, dtype=np.float32),
        out_wire_um=np.array(mlp.out_wire_um, dtype=np.float32),
        active=active,
        log_w=log_w,
        log_l=log_l,
        **vt_arrays,
    )
    if extra_meta:
        for k, v in extra_meta.items():
            payload[k] = v
    np.savez(out_npz, **payload)
    return {
        "n_physical_mosfets": int(n_fets_phys),
        "n_params_active": int(active.sum()),
        "inv_vt_n": inv_vt_n_list,
        "inv_vt_p": inv_vt_p_list,
        "vt_counts": [
            {
                "n": {v: disc_vts[li][0].count(v) for v in sorted(set(disc_vts[li][0]))},
                "p": {v: disc_vts[li][1].count(v) for v in sorted(set(disc_vts[li][1]))},
            }
            for li in range(mlp.n_layers)
        ],
    }


def _decode_ckpt_for_eval(ckpt_path: Path) -> dict[str, Any]:
    """Decode either a legacy Wave-19 single-VT or new Multi-VT checkpoint into exact device arrays."""
    ck = np.load(ckpt_path, allow_pickle=True)
    pdk = str(ck["pdk"])
    vdd_nom = float(ck["vdd_nom"])
    dims = [int(x) for x in ck["dims"]]
    n_layers = len(dims) - 1
    active = ck["active"].astype(bool)
    w_all = np.exp(ck["log_w"].astype(np.float64))
    l_all = np.exp(ck["log_l"].astype(np.float64))

    default_vt = "lvt" if pdk == "sky130" else "rvt"
    vt_mode = str(ck["vt_mode"]) if "vt_mode" in ck else "single"
    inv_vt_n = [str(x) for x in ck["inv_vt_n"].tolist()] if "inv_vt_n" in ck else [default_vt] * n_layers
    inv_vt_p = [str(x) for x in ck["inv_vt_p"].tolist()] if "inv_vt_p" in ck else [default_vt] * n_layers

    tech = get_pdk(pdk, vdd_nom=vdd_nom)
    dev_pitch = max(4.5 * tech.w_min, 12.0 * tech.l_min)

    layers = []
    off = 0
    for li in range(n_layers):
        din, dout = dims[li], dims[li + 1]
        n_inv = 1 if li == 0 else din
        wp_inv = float(w_all[off])
        lp_inv = float(l_all[off])
        wn_inv = float(w_all[off + 1])
        ln_inv = float(l_all[off + 1])
        off += 2 * n_inv

        sp = 2 * din + 2
        Wp = np.zeros((din, dout), dtype=np.float32)
        Wn = np.zeros((din, dout), dtype=np.float32)
        Lp = np.zeros((din, dout), dtype=np.float32)
        Ln = np.zeros((din, dout), dtype=np.float32)
        bp = np.zeros(dout, dtype=np.float32)
        bn = np.zeros(dout, dtype=np.float32)
        lp_b = np.zeros(dout, dtype=np.float32)
        ln_b = np.zeros(dout, dtype=np.float32)
        n_act_xbar = 0

        for co in range(dout):
            base = off + co * sp
            for f in range(din):
                mp = base + 2 * f
                if active[mp]:
                    Wp[f, co] = w_all[mp]; Lp[f, co] = l_all[mp]; n_act_xbar += 1
                mn = base + 2 * f + 1
                if active[mn]:
                    Wn[f, co] = w_all[mn]; Ln[f, co] = l_all[mn]; n_act_xbar += 1
            bp_i, bn_i = base + 2 * din, base + 2 * din + 1
            if active[bp_i]:
                bp[co] = w_all[bp_i]; lp_b[co] = l_all[bp_i]; n_act_xbar += 1
            if active[bn_i]:
                bn[co] = w_all[bn_i]; ln_b[co] = l_all[bn_i]; n_act_xbar += 1
        off += dout * sp

        vn_nr = [str(x) for x in ck[f"neuron_vt_n_l{li}"].tolist()] if f"neuron_vt_n_l{li}" in ck else [default_vt] * dout
        vp_nr = [str(x) for x in ck[f"neuron_vt_p_l{li}"].tolist()] if f"neuron_vt_p_l{li}" in ck else [default_vt] * dout

        if "inv_wire_um" in ck and "out_wire_um" in ck:
            inv_wire = float(ck["inv_wire_um"][li])
            out_wire = float(ck["out_wire_um"][li])
        else:
            act_f = n_act_xbar / float(dout * sp)
            eff_devs = max(2.0, sp * act_f)
            tile_side = max(dev_pitch, math.sqrt(eff_devs) * dev_pitch + 0.5 * dev_pitch)
            inv_w = max(5.0 * dev_pitch, tile_side * math.sqrt(dout) * 1.2 + 6.0 * dev_pitch)
            out_w = max(3.0 * dev_pitch, tile_side * 1.5)
            inv_wire = float(inv_w if dout > 10 else inv_w * max(0.15, act_f))
            out_wire = float(max(out_w, 0.70 * inv_w) if dout > 10 else out_w)

        layers.append({
            "li": li, "din": din, "dout": dout,
            "inv_vt_n": inv_vt_n[li], "inv_vt_p": inv_vt_p[li],
            "wp_inv": wp_inv, "lp_inv": lp_inv, "wn_inv": wn_inv, "ln_inv": ln_inv,
            "Wp": Wp, "Wn": Wn, "Lp": Lp, "Ln": Ln,
            "bp": bp, "bn": bn, "lp_b": lp_b, "ln_b": ln_b,
            "vt_n": vn_nr, "vt_p": vp_nr,
            "inv_wire_um": inv_wire, "out_wire_um": out_wire,
        })

    return {
        "pdk": pdk, "vdd_nom": vdd_nom, "dims": dims, "vt_mode": vt_mode, "layers": layers,
    }


@torch.no_grad()
def eval_multivt_ckpt_exact(
    ckpt_path: Path,
    x_test: np.ndarray,
    y_test: np.ndarray,
    device: torch.device,
    n_mc: int = 20,
    seed: int = 99999,
) -> dict[str, Any]:
    """Exact 2D bilinear 192x128 BSIM-LUT full-testset evaluator for ANY single-VT or multi-VT checkpoint.

    Evaluates:
      - TT @ 27C, 1.00*Vdd (acc, power_mW, delay_ns, delay_max_1k_ns, energy_pJ, edp_fJs)
      - All 4 extreme corners: SS@125C/0.9V, FF@-40C/1.1V, FS@-40C/0.9V, SF@125C/0.9V (with 1-die Pelgrom mismatch)
      - 20-die PVT + per-transistor Pelgrom mismatch MC across the full test set
    """
    spec = _decode_ckpt_for_eval(Path(ckpt_path))
    pdk = spec["pdk"]
    vdd_nom = spec["vdd_nom"]
    tech = get_pdk(pdk, vdd_nom=vdd_nom)
    avt_n = VT_PDK_SPEC[pdk]["avt_n"]
    avt_p = VT_PDK_SPEC[pdk]["avt_p"]

    all_vts = set()
    for L in spec["layers"]:
        all_vts.add(L["inv_vt_n"]); all_vts.add(L["inv_vt_p"])
        all_vts.update(L["vt_n"]); all_vts.update(L["vt_p"])
    banks = load_vt_banks(pdk, sorted(all_vts))

    def eval_2d_torch(tbl: torch.Tensor, vg_min: float, vg_max: float, vd_min: float, vd_max: float, g: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
        # tbl: (ng, nd) or (Dout, ng, nd)
        if tbl.ndim == 2:
            ng, nd = tbl.shape
            fg = torch.clamp((g - vg_min) / (vg_max - vg_min) * (ng - 1), 0.0, ng - 1.0001)
            fd = torch.clamp((d - vd_min) / (vd_max - vd_min) * (nd - 1), 0.0, nd - 1.0001)
            ig = fg.long(); id0 = fd.long()
            tg = fg - ig.float(); td = fd - id0.float()
            v00 = tbl[ig, id0]; v01 = tbl[ig, id0 + 1]
            v10 = tbl[ig + 1, id0]; v11 = tbl[ig + 1, id0 + 1]
            return (1.0 - tg) * ((1.0 - td) * v00 + td * v01) + tg * ((1.0 - td) * v10 + td * v11)
        else:
            # tbl: (O, ng, nd), g: (B, I, O) or (B, O), d: broadcastable to g
            ng, nd = tbl.shape[1], tbl.shape[2]
            fg = torch.clamp((g - vg_min) / (vg_max - vg_min) * (ng - 1), 0.0, ng - 1.0001)
            fd = torch.clamp((d - vd_min) / (vd_max - vd_min) * (nd - 1), 0.0, nd - 1.0001)
            ig = fg.long(); id0 = fd.long()
            tg = fg - ig.float(); td = fd - id0.float()
            o_idx = torch.arange(tbl.shape[0], device=tbl.device)
            if g.ndim == 3:
                o_idx = o_idx.view(1, 1, -1)
            else:
                o_idx = o_idx.view(1, -1)
            v00 = tbl[o_idx, ig, id0]; v01 = tbl[o_idx, ig, id0 + 1]
            v10 = tbl[o_idx, ig + 1, id0]; v11 = tbl[o_idx, ig + 1, id0 + 1]
            return (1.0 - tg) * ((1.0 - td) * v00 + td * v01) + tg * ((1.0 - td) * v10 + td * v11)

    def run_one_die(
        proc: str, temp_c: float, vdd: float,
        enable_mm: bool, rng: np.random.Generator | None,
        x_np: np.ndarray, y_np: np.ndarray,
        compute_max_d: bool = False,
    ) -> dict[str, float]:
        c_tag = f"{proc}_{int(temp_c)}C"
        dT = (temp_c + 273.15) - 300.15
        rw_unit = max(0.01 * tech.r_wire_ohm_per_um, tech.r_wire_ohm_per_um * (1.0 + tech.alpha_metal_temp * dT))

        # Prebuild per-layer exact 2D tables & Pelgrom mismatch shifts for this die
        layer_runtime = []
        for L in spec["layers"]:
            din, dout = L["din"], L["dout"]
            bn_inv = banks[L["inv_vt_n"]]
            bp_inv = banks[L["inv_vt_p"]]
            sn_i = [str(x) for x in bn_inv["tags"].tolist()].index(c_tag)
            sp_i = [str(x) for x in bp_inv["tags"].tolist()].index(c_tag)
            ln_inv_idx = int(np.argmin(np.abs(bn_inv["l_n_um"] - L["ln_inv"])))
            lp_inv_idx = int(np.argmin(np.abs(bp_inv["l_p_um"] - L["lp_inv"])))
            tn_inv = torch.tensor(bn_inv["id_n"][sn_i, ln_inv_idx], dtype=torch.float32, device=device)
            tp_inv = torch.tensor(bp_inv["id_p"][sp_i, lp_inv_idx], dtype=torch.float32, device=device)

            # Build inverter VTC on 257-pt grid for fast exact interpolation
            xg = torch.linspace(0.0, vdd, 257, device=device)
            lo = torch.zeros_like(xg); hi = torch.full_like(xg, vdd)
            vgn0, vgn1 = float(bn_inv["vg_min"]), float(bn_inv["vg_max"])
            vdn0, vdn1 = float(bn_inv["vd_min"]), float(bn_inv["vd_max"])
            vgp0, vgp1 = float(bp_inv["vg_min"]), float(bp_inv["vg_max"])
            vdp0, vdp1 = float(bp_inv["vd_min"]), float(bp_inv["vd_max"])
            for _ in range(24):
                mid = 0.5 * (lo + hi)
                ip = L["wp_inv"] * eval_2d_torch(tp_inv, vgp0, vgp1, vdp0, vdp1, vdd - xg, vdd - mid)
                in_c = L["wn_inv"] * eval_2d_torch(tn_inv, vgn0, vgn1, vdn0, vdn1, xg, mid)
                lo = torch.where((-ip + in_c) < 0.0, mid, lo)
                hi = torch.where((-ip + in_c) >= 0.0, mid, hi)
            vinv_tbl = 0.5 * (lo + hi)

            g_mid_i = int(torch.argmin((vinv_tbl - 0.5 * vdd).abs()).item())
            vg_m = float(xg[g_mid_i].item()); vo_m = float(vinv_tbl[g_mid_i].item())
            eps = 0.01 * vdd
            t_vgm = torch.tensor([vg_m], device=device)
            f_p = -L["wp_inv"] * eval_2d_torch(tp_inv, vgp0, vgp1, vdp0, vdp1, vdd - t_vgm, torch.tensor([vdd - min(vdd, vo_m + eps)], device=device)) \
                  + L["wn_inv"] * eval_2d_torch(tn_inv, vgn0, vgn1, vdn0, vdn1, t_vgm, torch.tensor([min(vdd, vo_m + eps)], device=device))
            f_m = -L["wp_inv"] * eval_2d_torch(tp_inv, vgp0, vgp1, vdp0, vdp1, vdd - t_vgm, torch.tensor([vdd - max(0.0, vo_m - eps)], device=device)) \
                  + L["wn_inv"] * eval_2d_torch(tn_inv, vgn0, vgn1, vdn0, vdn1, t_vgm, torch.tensor([max(0.0, vo_m - eps)], device=device))
            g_vm = max(float((f_p - f_m).item()) / (2.0 * eps), 1e-9)
            g_rail = max(float((L["wp_inv"] * eval_2d_torch(tp_inv, vgp0, vgp1, vdp0, vdp1, torch.tensor([vdd], device=device), torch.tensor([0.5 * vdd], device=device))).item()) / (0.5 * vdd), 1e-9)
            g_inv = math.sqrt(g_vm * g_rail)
            p_inv_each = 0.15 * float((L["wp_inv"] * eval_2d_torch(tp_inv, vgp0, vgp1, vdp0, vdp1, vdd - t_vgm, torch.tensor([vdd - vo_m], device=device))).item()) * vdd
            c_gg_inv = float(bp_inv["c_gg_p_f_per_um"][lp_inv_idx]) * L["wp_inv"] + float(bn_inv["c_gg_n_f_per_um"][ln_inv_idx]) * L["wn_inv"]
            c_dd_inv = float(bp_inv["c_dd_p_f_per_um"][lp_inv_idx]) * L["wp_inv"] + float(bn_inv["c_dd_n_f_per_um"][ln_inv_idx]) * L["wn_inv"]

            # Per-neuron exact 2D LUT tables (Dout, ng, nd)
            tp_list, tn_list = [], []
            c_gg_p_o = np.zeros(dout, dtype=np.float64)
            c_dd_p_o = np.zeros(dout, dtype=np.float64)
            c_gg_n_o = np.zeros(dout, dtype=np.float64)
            c_dd_n_o = np.zeros(dout, dtype=np.float64)
            for co in range(dout):
                bp_b = banks[L["vt_p"][co]]
                bn_b = banks[L["vt_n"][co]]
                sp_c = [str(x) for x in bp_b["tags"].tolist()].index(c_tag)
                sn_c = [str(x) for x in bn_b["tags"].tolist()].index(c_tag)
                lp_val = float(L["lp_b"][co]) if L["lp_b"][co] > 0 else float(bp_b["l_p_um"][0])
                ln_val = float(L["ln_b"][co]) if L["ln_b"][co] > 0 else float(bn_b["l_n_um"][0])
                lpi = int(np.argmin(np.abs(bp_b["l_p_um"] - lp_val)))
                lni = int(np.argmin(np.abs(bn_b["l_n_um"] - ln_val)))
                tp_list.append(bp_b["id_p"][sp_c, lpi])
                tn_list.append(bn_b["id_n"][sn_c, lni])
                c_gg_p_o[co] = float(bp_b["c_gg_p_f_per_um"][lpi])
                c_dd_p_o[co] = float(bp_b["c_dd_p_f_per_um"][lpi])
                c_gg_n_o[co] = float(bn_b["c_gg_n_f_per_um"][lni])
                c_dd_n_o[co] = float(bn_b["c_dd_n_f_per_um"][lni])

            tp_nr = torch.tensor(np.stack(tp_list, axis=0), dtype=torch.float32, device=device)
            tn_nr = torch.tensor(np.stack(tn_list, axis=0), dtype=torch.float32, device=device)

            # Sparse active synapse index lists for fast exact 2D LUT + Pelgrom mismatch!
            Wp_np, Wn_np = L["Wp"], L["Wn"]
            p_i, p_o = np.where(Wp_np > 0)
            n_i, n_o = np.where(Wn_np > 0)
            wp_vals = Wp_np[p_i, p_o].astype(np.float32)
            wn_vals = Wn_np[n_i, n_o].astype(np.float32)
            lp_vals = np.maximum(L["Lp"][p_i, p_o], 1e-3)
            ln_vals = np.maximum(L["Ln"][n_i, n_o], 1e-3)

            if enable_mm and rng is not None:
                dvt_p_syn = rng.normal(0.0, avt_p / np.sqrt(wp_vals * lp_vals)).astype(np.float32)
                dvt_n_syn = rng.normal(0.0, avt_n / np.sqrt(wn_vals * ln_vals)).astype(np.float32)
                dvt_bp = rng.normal(0.0, avt_p / np.sqrt(np.maximum(L["bp"] * L["lp_b"], 1e-4))).astype(np.float32)
                dvt_bn = rng.normal(0.0, avt_n / np.sqrt(np.maximum(L["bn"] * L["ln_b"], 1e-4))).astype(np.float32)
            else:
                dvt_p_syn = np.zeros_like(wp_vals)
                dvt_n_syn = np.zeros_like(wn_vals)
                dvt_bp = np.zeros(dout, dtype=np.float32)
                dvt_bn = np.zeros(dout, dtype=np.float32)

            # Inverter settling delay (depends only on layout & W, constant per die)
            used_p_mask = (Wp_np.sum(axis=1) > 0)
            c_inv_load = (Wp_np * c_gg_p_o[None, :]).sum(axis=1) + c_dd_inv + tech.c_wire_f_per_um * L["inv_wire_um"]
            r_inv = 1.0 / g_inv + rw_unit * L["inv_wire_um"]
            tau_inv_l = float(np.max(LN20 * r_inv * c_inv_load[used_p_mask])) if used_p_mask.any() else 0.0
            p_inv_l = int(used_p_mask.sum()) * p_inv_each

            # Crossbar node cap (completed with next layer below)
            c_out_base = c_dd_p_o * (Wp_np.sum(axis=0) + L["bp"]) + c_dd_n_o * (Wn_np.sum(axis=0) + L["bn"]) + tech.c_wire_f_per_um * L["out_wire_um"]

            layer_runtime.append({
                "din": din, "dout": dout,
                "vinv_tbl": vinv_tbl,
                "tp_nr": tp_nr, "tn_nr": tn_nr,
                "vgp0": vgp0, "vgp1": vgp1, "vdp0": vdp0, "vdp1": vdp1,
                "vgn0": vgn0, "vgn1": vgn1, "vdn0": vdn0, "vdn1": vdn1,
                "p_i": torch.tensor(p_i, dtype=torch.long, device=device),
                "p_o": torch.tensor(p_o, dtype=torch.long, device=device),
                "n_i": torch.tensor(n_i, dtype=torch.long, device=device),
                "n_o": torch.tensor(n_o, dtype=torch.long, device=device),
                "wp_v": torch.tensor(wp_vals, dtype=torch.float32, device=device),
                "wn_v": torch.tensor(wn_vals, dtype=torch.float32, device=device),
                "dvt_p": torch.tensor(dvt_p_syn, dtype=torch.float32, device=device),
                "dvt_n": torch.tensor(dvt_n_syn, dtype=torch.float32, device=device),
                "bp": torch.tensor(L["bp"], dtype=torch.float32, device=device),
                "bn": torch.tensor(L["bn"], dtype=torch.float32, device=device),
                "dvt_bp": torch.tensor(dvt_bp, dtype=torch.float32, device=device),
                "dvt_bn": torch.tensor(dvt_bn, dtype=torch.float32, device=device),
                "c_gg_inv": c_gg_inv, "c_gg_n_o": c_gg_n_o, "Wn_np": Wn_np,
                "tau_inv_l": tau_inv_l, "p_inv_l": p_inv_l,
                "c_out_base": c_out_base, "out_wire_um": L["out_wire_um"],
            })

        # Add next-stage gate loads to c_out_j
        for li, lr in enumerate(layer_runtime):
            if li + 1 < len(layer_runtime):
                nxt = layer_runtime[li + 1]
                c_next = nxt["c_gg_inv"] + (nxt["Wn_np"] * nxt["c_gg_n_o"][None, :]).sum(axis=1)
                c_out = lr["c_out_base"] + c_next
            else:
                c_out = lr["c_out_base"] + tech.out_load_cap_f
            lr["c_out_t"] = torch.tensor(c_out, dtype=torch.float32, device=device)

        def interp_vinv(tbl: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
            fx = torch.clamp(x / vdd * (len(tbl) - 1), 0.0, len(tbl) - 1.0001)
            i0 = fx.long(); t = fx - i0.float()
            return tbl[i0] * (1.0 - t) + tbl[i0 + 1] * t

        def eval_sparse_2d(tbl_o: torch.Tensor, vg0: float, vg1: float, vd0: float, vd1: float, o_idx: torch.Tensor, g: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
            # tbl_o: (O, ng, nd); o_idx: (E,); g, d: (B, E)
            ng, nd = tbl_o.shape[1], tbl_o.shape[2]
            fg = torch.clamp((g - vg0) / (vg1 - vg0) * (ng - 1), 0.0, ng - 1.0001)
            fd = torch.clamp((d - vd0) / (vd1 - vd0) * (nd - 1), 0.0, nd - 1.0001)
            ig = fg.long(); id0 = fd.long()
            tg = fg - ig.float(); td = fd - id0.float()
            oe = o_idx.unsqueeze(0)
            v00 = tbl_o[oe, ig, id0]; v01 = tbl_o[oe, ig, id0 + 1]
            v10 = tbl_o[oe, ig + 1, id0]; v11 = tbl_o[oe, ig + 1, id0 + 1]
            return (1.0 - tg) * ((1.0 - td) * v00 + td * v01) + tg * ((1.0 - td) * v10 + td * v11)

        N = len(x_np)
        bs = 1000
        hits = 0
        p_sum = 0.0
        d_mean_sum = 0.0
        d_max_1k = 0.0
        eps_d = 0.005 * vdd

        for s0 in range(0, N, bs):
            s1 = min(N, s0 + bs)
            B = s1 - s0
            h = torch.tensor(x_np[s0:s1] * vdd, dtype=torch.float32, device=device)
            yb = torch.tensor(y_np[s0:s1], dtype=torch.long, device=device)
            p_batch = torch.zeros((B,), dtype=torch.float32, device=device)
            d_batch = torch.zeros((B,), dtype=torch.float32, device=device)

            for lr in layer_runtime:
                dout = lr["dout"]
                # Gate voltages for sparse active edges
                xb_p = interp_vinv(lr["vinv_tbl"], h)
                vsg_p = (vdd - xb_p[:, lr["p_i"]]) - lr["dvt_p"].unsqueeze(0)  # (B, Ep)
                vgs_n = h[:, lr["n_i"]] - lr["dvt_n"].unsqueeze(0)             # (B, En)
                vsg_bp = (vdd - lr["dvt_bp"]).unsqueeze(0).expand(B, dout)
                vgs_bn = (vdd - lr["dvt_bn"]).unsqueeze(0).expand(B, dout)

                o_all = torch.arange(dout, device=device)
                vo = torch.full((B, dout), 0.5 * vdd, dtype=torch.float32, device=device)
                v_lo = torch.zeros_like(vo); v_hi = torch.full_like(vo, vdd)

                def eval_kcl(v_cur: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                    vsd_p = vdd - v_cur[:, lr["p_o"]]
                    ip_e = lr["wp_v"].unsqueeze(0) * eval_sparse_2d(lr["tp_nr"], lr["vgp0"], lr["vgp1"], lr["vdp0"], lr["vdp1"], lr["p_o"], vsg_p, vsd_p)
                    vds_n = v_cur[:, lr["n_o"]]
                    in_e = lr["wn_v"].unsqueeze(0) * eval_sparse_2d(lr["tn_nr"], lr["vgn0"], lr["vgn1"], lr["vdn0"], lr["vdn1"], lr["n_o"], vgs_n, vds_n)

                    ip = lr["bp"].unsqueeze(0) * eval_sparse_2d(lr["tp_nr"], lr["vgp0"], lr["vgp1"], lr["vdp0"], lr["vdp1"], o_all, vsg_bp, vdd - v_cur)
                    in_c = lr["bn"].unsqueeze(0) * eval_sparse_2d(lr["tn_nr"], lr["vgn0"], lr["vgn1"], lr["vdn0"], lr["vdn1"], o_all, vgs_bn, v_cur)
                    ip = ip.scatter_add(1, lr["p_o"].unsqueeze(0).expand(B, -1), ip_e)
                    in_c = in_c.scatter_add(1, lr["n_o"].unsqueeze(0).expand(B, -1), in_e)
                    return ip, in_c

                for _ in range(18):
                    ip, in_c = eval_kcl(vo)
                    fv = -ip + in_c + 1e-9 * vo
                    v_lo = torch.where(fv < 0.0, vo, v_lo)
                    v_hi = torch.where(fv >= 0.0, vo, v_hi)
                    vo = 0.5 * (v_lo + v_hi)

                ip0, in0 = eval_kcl(vo)
                vp_u = torch.clamp(vo + eps_d, 0.0, vdd)
                vp_d = torch.clamp(vo - eps_d, 0.0, vdd)
                ip_u, in_u = eval_kcl(vp_u)
                ip_d, in_d = eval_kcl(vp_d)
                dF = torch.clamp(((-ip_u + in_u) - (-ip_d + in_d)) / torch.clamp(vp_u - vp_d, min=1e-6), min=1e-9)

                p_batch = p_batch + ip0.sum(dim=1) * vdd + lr["p_inv_l"]
                r_xb = 1.0 / dF + rw_unit * lr["out_wire_um"]
                tau_xb = LN20 * r_xb * lr["c_out_t"].unsqueeze(0)
                d_batch = d_batch + lr["tau_inv_l"] + tau_xb.max(dim=1).values
                h = vo

            hits += int((h.argmax(dim=1) == yb).sum().item())
            p_sum += float(p_batch.sum().item())
            d_mean_sum += float(d_batch.sum().item())
            if compute_max_d and s0 == 0:
                d_max_1k = float(d_batch.max().item())

        p_mw = (p_sum / N) * 1e3
        d_ns = (d_mean_sum / N) * 1e9
        e_pj = (p_sum / N) * (d_mean_sum / N) * 1e12
        return {
            "acc": hits / N * 100.0,
            "power_mW": p_mw,
            "delay_ns": d_ns,
            "delay_max_1k_ns": d_max_1k * 1e9 if compute_max_d else d_ns,
            "energy_pJ": e_pj,
            "edp_fJs": (e_pj * 1e-3) * d_ns * 1e-3,  # (nJ * ns) / 1000 = fJ*s
        }

    tt = run_one_die("tt", 27.0, vdd_nom, False, None, x_test, y_test, compute_max_d=True)

    ext = {}
    rng_ext = np.random.default_rng(777)
    for cname, proc_n, tc, vm in [
        ("ss_125C_09v", "ss", 125.0, 0.90),
        ("ff_m40C_11v", "ff", -40.0, 1.10),
        ("fs_m40C_09v", "fs", -40.0, 0.90),
        ("sf_125C_09v", "sf", 125.0, 0.90),
    ]:
        ext[cname] = run_one_die(proc_n, tc, vdd_nom * vm, True, rng_ext, x_test, y_test)

    # 20-die PVT + Pelgrom random mismatch Monte Carlo
    rng_mc = np.random.default_rng(seed)
    procs_mc = ["tt", "tt", "ff", "ss", "fs", "sf"]
    temps_mc = [-40.0, 27.0, 125.0]
    mc_accs, mc_ps, mc_ds, mc_es = [], [], [], []
    for k in range(n_mc):
        pr = str(procs_mc[int(rng_mc.integers(0, len(procs_mc)))])
        tc = float(temps_mc[int(rng_mc.integers(0, len(temps_mc)))])
        vm = float(rng_mc.uniform(0.90, 1.10))
        r = run_one_die(pr, tc, vdd_nom * vm, True, rng_mc, x_test, y_test)
        mc_accs.append(r["acc"]); mc_ps.append(r["power_mW"]); mc_ds.append(r["delay_ns"]); mc_es.append(r["energy_pJ"])

    mc_summary = {
        "n_corners": n_mc,
        "mean_acc": float(np.mean(mc_accs)),
        "p05_acc": float(np.percentile(mc_accs, 5)),
        "worst_acc": float(np.min(mc_accs)),
        "power_mW": float(np.mean(mc_ps)),
        "delay_ns": float(np.mean(mc_ds)),
        "energy_pJ": float(np.mean(mc_es)),
        "edp_fJs": float(np.mean(mc_es) * 1e-3 * np.mean(mc_ds) * 1e-3),
    }
    return {
        "tt_27C": tt,
        "mc_10k_pvt": mc_summary,
        "extreme_corners_10k": ext,
    }
