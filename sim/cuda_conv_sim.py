"""Python ctypes wrapper for the RTX 3080 CUDA Analog CMOS ConvNet (`libcuda_conv.so`)."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import math
import os
import numpy as np

from .cuda_sim import _pf32, _pi64, _pu8
from .ekv import ProcessTech, PVTSample


class _ConvGpuTech(ctypes.Structure):
    _fields_ = [
        ("vdd_nom", ctypes.c_float),
        ("vth_n0", ctypes.c_float),
        ("vth_p0", ctypes.c_float),
        ("kp_n", ctypes.c_float),
        ("kp_p", ctypes.c_float),
        ("n_slope_n", ctypes.c_float),
        ("n_slope_p", ctypes.c_float),
        ("lambda_n0", ctypes.c_float),
        ("lambda_p0", ctypes.c_float),
        ("alpha_vt_n", ctypes.c_float),
        ("alpha_vt_p", ctypes.c_float),
        ("mu_temp_exp", ctypes.c_float),
        ("pelgrom_avt_n", ctypes.c_float),
        ("pelgrom_avt_p", ctypes.c_float),
        ("pelgrom_abeta_n", ctypes.c_float),
        ("pelgrom_abeta_p", ctypes.c_float),
        ("gmin", ctypes.c_float),
        ("r_wire_ohm_per_um", ctypes.c_float),
        ("r_via_ohm", ctypes.c_float),
        ("alpha_metal_temp", ctypes.c_float),
        ("c_wire_f_per_um", ctypes.c_float),
        ("c_ox_f_per_um2", ctypes.c_float),
        ("c_j_f_per_um", ctypes.c_float),
        ("t_clk_s", ctypes.c_float),
        ("t_settle_cap_s", ctypes.c_float),
        ("log_w_min", ctypes.c_float),
        ("log_w_max", ctypes.c_float),
        ("log_l_min", ctypes.c_float),
        ("log_l_max", ctypes.c_float),
        ("w_quant_um", ctypes.c_float),
    ]


def _to_conv_gputech(tech: ProcessTech) -> _ConvGpuTech:
    return _ConvGpuTech(
        vdd_nom=tech.vdd_nom,
        vth_n0=tech.vth_n0,
        vth_p0=tech.vth_p0,
        kp_n=tech.kp_n,
        kp_p=tech.kp_p,
        n_slope_n=tech.n_slope_n,
        n_slope_p=tech.n_slope_p,
        lambda_n0=tech.lambda_n0,
        lambda_p0=tech.lambda_p0,
        alpha_vt_n=tech.alpha_vt_n,
        alpha_vt_p=tech.alpha_vt_p,
        mu_temp_exp=tech.mu_temp_exp,
        pelgrom_avt_n=tech.pelgrom_avt_n,
        pelgrom_avt_p=tech.pelgrom_avt_p,
        pelgrom_abeta_n=tech.pelgrom_abeta_n,
        pelgrom_abeta_p=tech.pelgrom_abeta_p,
        gmin=tech.gmin,
        r_wire_ohm_per_um=tech.r_wire_ohm_per_um,
        r_via_ohm=tech.r_via_ohm,
        alpha_metal_temp=tech.alpha_metal_temp,
        c_wire_f_per_um=tech.c_wire_f_per_um,
        c_ox_f_per_um2=tech.c_ox_f_per_um2,
        c_j_f_per_um=tech.c_j_f_per_um,
        t_clk_s=tech.t_clk_s,
        t_settle_cap_s=tech.t_settle_cap_s,
        log_w_min=float(np.log(tech.w_min)),
        log_w_max=float(np.log(tech.w_max)),
        log_l_min=float(np.log(tech.l_min)),
        log_l_max=float(np.log(tech.l_max)),
        w_quant_um=float(tech.w_quant_um),
    )


class _ConvLayerDesc(ctypes.Structure):
    _fields_ = [
        ("c_in", ctypes.c_int), ("h_in", ctypes.c_int), ("w_in", ctypes.c_int),
        ("c_out", ctypes.c_int), ("h_out", ctypes.c_int), ("w_out", ctypes.c_int),
        ("kh", ctypes.c_int), ("kw", ctypes.c_int),
        ("stride", ctypes.c_int), ("pad", ctypes.c_int), ("groups", ctypes.c_int),
        ("inv_param_off", ctypes.c_int), ("inv_per_channel", ctypes.c_int),
        ("xbar_param_off", ctypes.c_int), ("fan_in", ctypes.c_int),
        ("untiled", ctypes.c_int),
        ("skip_fan_in", ctypes.c_int), ("skip_param_off", ctypes.c_int),
        ("stub_um", ctypes.c_float), ("inv_wire_um", ctypes.c_float),
        ("out_wire_um", ctypes.c_float), ("inv_load_cap", ctypes.c_float),
        ("out_load_cap", ctypes.c_float),
        ("c_inv_wire_f", ctypes.c_float), ("r_inv_wire_ohm", ctypes.c_float),
        ("c_out_wire_f", ctypes.c_float), ("r_out_rail_ohm", ctypes.c_float),
        ("c_bridge_f", ctypes.c_float), ("r_bridge_ohm", ctypes.c_float),
        ("r_pdn_vdd_ohm", ctypes.c_float), ("r_pdn_vss_ohm", ctypes.c_float),
    ]


_LIB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libcuda_conv.so")
_lib = None


def _get_lib():
    global _lib
    if _lib is not None:
        return _lib
    lib = ctypes.CDLL(_LIB_PATH)
    c_u8_p = ctypes.POINTER(ctypes.c_uint8)
    c_i64_p = ctypes.POINTER(ctypes.c_int64)
    c_f32_p = ctypes.POINTER(ctypes.c_float)

    lib.cuda_conv_create.argtypes = [
        ctypes.c_int, ctypes.POINTER(_ConvLayerDesc), ctypes.c_int, c_u8_p, c_f32_p, c_f32_p
    ]
    lib.cuda_conv_create.restype = ctypes.c_void_p

    lib.cuda_conv_sync_to_gpu.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(_ConvLayerDesc), c_u8_p, c_f32_p, c_f32_p, ctypes.c_int
    ]
    lib.cuda_conv_sync_to_gpu.restype = None

    lib.cuda_conv_download_wl.argtypes = [ctypes.c_void_p, c_f32_p, c_f32_p]
    lib.cuda_conv_download_wl.restype = None

    lib.cuda_conv_set_es_mask.argtypes = [ctypes.c_void_p, c_u8_p]
    lib.cuda_conv_set_es_mask.restype = None

    if hasattr(lib, "cuda_conv_set_residual_base"):
        lib.cuda_conv_set_residual_base.argtypes = [ctypes.c_void_p, c_f32_p, ctypes.c_int, ctypes.c_float]
        lib.cuda_conv_set_residual_base.restype = None

    lib.cuda_conv_eval.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        c_f32_p, c_i64_p,
        c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p,
        ctypes.c_int, ctypes.c_float, ctypes.c_uint32, ctypes.c_int, ctypes.c_int,
        ctypes.c_uint32, ctypes.c_float,
        ctypes.POINTER(_ConvGpuTech), ctypes.c_float,
        c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p,
    ]
    lib.cuda_conv_eval.restype = None

    lib.cuda_conv_adam_step.argtypes = [
        ctypes.c_void_p, ctypes.c_int, c_f32_p, ctypes.c_float, ctypes.c_uint32,
        ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.POINTER(_ConvGpuTech),
    ]
    lib.cuda_conv_adam_step.restype = None

    lib.cuda_conv_get_class_loss.argtypes = [ctypes.c_void_p, c_f32_p]
    lib.cuda_conv_get_class_loss.restype = None

    lib.cuda_conv_extract_features.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, c_f32_p,
        c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p,
        ctypes.c_int, ctypes.c_uint32, ctypes.c_float, ctypes.POINTER(_ConvGpuTech), c_f32_p,
    ]
    lib.cuda_conv_extract_features.restype = None

    lib.cuda_conv_extract_layer.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, c_f32_p,
        c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p,
        ctypes.c_int, ctypes.c_uint32, ctypes.c_float, ctypes.POINTER(_ConvGpuTech), c_f32_p,
    ]
    lib.cuda_conv_extract_layer.restype = None

    lib.cuda_conv_adam_step_per_class.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, c_f32_p, c_f32_p,
        ctypes.c_float, ctypes.c_uint32, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.POINTER(_ConvGpuTech),
    ]
    lib.cuda_conv_adam_step_per_class.restype = None

    lib.cuda_conv_reset_adam_subset.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int),
    ]
    lib.cuda_conv_reset_adam_subset.restype = None

    if hasattr(lib, "cuda_conv_set_bsim_lut"):
        lib.cuda_conv_set_bsim_lut.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
            c_f32_p, c_f32_p, c_f32_p, c_f32_p,
            ctypes.c_float, ctypes.c_float,
        ]
        lib.cuda_conv_set_bsim_lut.restype = None

    if hasattr(lib, "cuda_conv_set_bsim_lut_bank"):
        lib.cuda_conv_set_bsim_lut_bank.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
            c_f32_p, c_f32_p, c_f32_p, c_f32_p,
            ctypes.c_float, ctypes.c_float,
        ]
        lib.cuda_conv_set_bsim_lut_bank.restype = None

    if hasattr(lib, "cuda_conv_set_bsim_corner_map"):
        lib.cuda_conv_set_bsim_corner_map.argtypes = [
            ctypes.c_int, ctypes.POINTER(ctypes.c_int),
        ]
        lib.cuda_conv_set_bsim_corner_map.restype = None

    if hasattr(lib, "cuda_conv_set_training_opts"):
        lib.cuda_conv_set_training_opts.argtypes = [
            ctypes.c_float, ctypes.c_int, ctypes.c_float,
        ]
        lib.cuda_conv_set_training_opts.restype = None

    if hasattr(lib, "cuda_conv_set_lut_quant"):
        lib.cuda_conv_set_lut_quant.argtypes = [ctypes.c_float, ctypes.c_int]
        lib.cuda_conv_set_lut_quant.restype = None

    if hasattr(lib, "cuda_conv_set_bsim_caps_and_delay"):
        lib.cuda_conv_set_bsim_caps_and_delay.argtypes = [
            ctypes.c_int, ctypes.c_int, c_f32_p, c_f32_p,
            ctypes.c_float, ctypes.c_float,
        ]
        lib.cuda_conv_set_bsim_caps_and_delay.restype = None

    if hasattr(lib, "cuda_conv_set_bsim_cgg"):
        lib.cuda_conv_set_bsim_cgg.argtypes = [ctypes.c_int, ctypes.c_int, c_f32_p, c_f32_p]
        lib.cuda_conv_set_bsim_cgg.restype = None

    if hasattr(lib, "cuda_conv_set_tclk_blend"):
        lib.cuda_conv_set_tclk_blend.argtypes = [ctypes.c_float]
        lib.cuda_conv_set_tclk_blend.restype = None

    if hasattr(lib, "cuda_conv_set_layout_rc"):
        lib.cuda_conv_set_layout_rc.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float,
        ]
        lib.cuda_conv_set_layout_rc.restype = None

    if hasattr(lib, "cuda_conv_get_ir_drop"):
        lib.cuda_conv_get_ir_drop.argtypes = [ctypes.c_void_p, c_f32_p, c_f32_p]
        lib.cuda_conv_get_ir_drop.restype = None

    lib.cuda_conv_destroy.argtypes = [ctypes.c_void_p]
    lib.cuda_conv_destroy.restype = None
    _lib = lib
    return lib


_lut_bank_meta: dict | None = None
_PROC_Z_CENTERS = {
    "tt": (0.0, 0.0),
    "ff": (-3.0, -3.0),
    "ss": (+3.0, +3.0),
    "fs": (-3.0, +3.0),
    "sf": (+3.0, -3.0),
}


def set_bsim_lut(
    npz_path: str | None,
    sigma_sim_v: float = 0.0,
    t_settle_mult: float = 2.995732,
    k_slew: float = 2.0,
    delay_scale: float = 1.0,
) -> None:
    """Enable (or disable if npz_path is None) a single-corner or 15-corner Foundry BSIM 3D LUT bank on GPU."""
    global _lut_bank_meta
    lib = _get_lib()
    if not hasattr(lib, "cuda_conv_set_bsim_lut"):
        raise RuntimeError("libcuda_conv.so missing cuda_conv_set_bsim_lut; recompile sim/cuda_conv.cu")
    if npz_path is None:
        _lut_bank_meta = None
        lib.cuda_conv_set_bsim_lut(
            0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0, None, None, None, None,
            float(sigma_sim_v), float(t_settle_mult),
        )
        return
    d = np.load(npz_path, allow_pickle=True)
    l_n = np.ascontiguousarray(d["l_n_um"], dtype=np.float32)
    l_p = np.ascontiguousarray(d["l_p_um"], dtype=np.float32)
    id_n = np.ascontiguousarray(d["id_n"], dtype=np.float32)
    id_p = np.ascontiguousarray(d["id_p"], dtype=np.float32)
    c_dd_n = np.ascontiguousarray(d["c_dd_n_f_per_um"], dtype=np.float32) if "c_dd_n_f_per_um" in d else None
    c_dd_p = np.ascontiguousarray(d["c_dd_p_f_per_um"], dtype=np.float32) if "c_dd_p_f_per_um" in d else None
    c_gg_n = np.ascontiguousarray(d["c_gg_n_f_per_um"], dtype=np.float64) if "c_gg_n_f_per_um" in d else None
    c_gg_p = np.ascontiguousarray(d["c_gg_p_f_per_um"], dtype=np.float64) if "c_gg_p_f_per_um" in d else None
    if id_n.ndim == 4:
        if not hasattr(lib, "cuda_conv_set_bsim_lut_bank"):
            raise RuntimeError("libcuda_conv.so missing cuda_conv_set_bsim_lut_bank; recompile sim/cuda_conv.cu")
        n_corners, nl, ng, nd = id_n.shape
        lib.cuda_conv_set_bsim_lut_bank(
            1, int(n_corners), int(nl), int(ng), int(nd),
            float(d["vg_min"]), float(d["vg_max"]), float(d["vd_min"]), float(d["vd_max"]),
            _pf32(l_n), _pf32(l_p), _pf32(id_n), _pf32(id_p),
            float(sigma_sim_v), float(t_settle_mult),
        )
        procs = [str(x) for x in d["proc_corners"].tolist()]
        temps = np.array(d["temps_c"], dtype=np.float64)
        w_unit = float(d["w_unit_um"]) if "w_unit_um" in d else 0.0
        snap_l = 1 if (w_unit > 0.0) else 0
        if hasattr(lib, "cuda_conv_set_lut_quant"):
            lib.cuda_conv_set_lut_quant(ctypes.c_float(w_unit), ctypes.c_int(snap_l))
        if hasattr(lib, "cuda_conv_set_bsim_caps_and_delay"):
            has_cdd = 1 if (c_dd_n is not None and c_dd_p is not None) else 0
            lib.cuda_conv_set_bsim_caps_and_delay(
                ctypes.c_int(has_cdd), ctypes.c_int(int(nl)),
                _pf32(c_dd_n) if has_cdd else None,
                _pf32(c_dd_p) if has_cdd else None,
                ctypes.c_float(float(k_slew)), ctypes.c_float(float(delay_scale)),
            )
        if hasattr(lib, "cuda_conv_set_bsim_cgg"):
            has_cgg = 1 if (c_gg_n is not None and c_gg_p is not None) else 0
            cgg_n_f32 = np.ascontiguousarray(c_gg_n, dtype=np.float32) if has_cgg else None
            cgg_p_f32 = np.ascontiguousarray(c_gg_p, dtype=np.float32) if has_cgg else None
            lib.cuda_conv_set_bsim_cgg(
                ctypes.c_int(has_cgg), ctypes.c_int(int(nl)),
                _pf32(cgg_n_f32) if has_cgg else None,
                _pf32(cgg_p_f32) if has_cgg else None,
            )
        _lut_bank_meta = {
            "n_corners": int(n_corners),
            "proc_corners": procs,
            "temps_c": temps,
            "z_centers": np.array([_PROC_Z_CENTERS[p] for p in procs], dtype=np.float64),
            "bank_dvth_n": d["bank_dvth_n"].astype(np.float64) if "bank_dvth_n" in d else None,
            "bank_dvth_p": d["bank_dvth_p"].astype(np.float64) if "bank_dvth_p" in d else None,
            "w_unit_um": w_unit,
            "l_n_um": l_n.copy(),
            "l_p_um": l_p.copy(),
            "c_dd_n": c_dd_n.astype(np.float64) if c_dd_n is not None else None,
            "c_dd_p": c_dd_p.astype(np.float64) if c_dd_p is not None else None,
            "c_gg_n": c_gg_n,
            "c_gg_p": c_gg_p,
            "snap_l": bool(snap_l),
        }
    else:
        _lut_bank_meta = None
        nl, ng, nd = id_n.shape
        lib.cuda_conv_set_bsim_lut(
            1, int(nl), int(ng), int(nd),
            float(d["vg_min"]), float(d["vg_max"]), float(d["vd_min"]), float(d["vd_max"]),
            _pf32(l_n), _pf32(l_p), _pf32(id_n), _pf32(id_p),
            float(sigma_sim_v), float(t_settle_mult),
        )


def _prepare_pvt_for_lut_bank(
    lib, tech: ProcessTech, pvt: PVTSample
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Map each corner k to its nearest native BSIM bank slot and return exact residual (tk, dgn, dgp, bgn, bgp)
    so there is ZERO double-counting of global process or temperature shifts!"""
    K = pvt.n_corners
    tk = np.ascontiguousarray(pvt.temp_k, dtype=np.float32)
    dgn = np.ascontiguousarray(pvt.dvth_global_n, dtype=np.float32)
    dgp = np.ascontiguousarray(pvt.dvth_global_p, dtype=np.float32)
    bgn = np.ascontiguousarray(pvt.dbeta_global_n, dtype=np.float32)
    bgp = np.ascontiguousarray(pvt.dbeta_global_p, dtype=np.float32)
    if _lut_bank_meta is None or not hasattr(lib, "cuda_conv_set_bsim_corner_map"):
        return tk, dgn, dgp, bgn, bgp

    procs = _lut_bank_meta["proc_corners"]
    temps = _lut_bank_meta["temps_c"]
    z_centers = _lut_bank_meta["z_centers"]
    bdv_n = _lut_bank_meta.get("bank_dvth_n", None)
    bdv_p = _lut_bank_meta.get("bank_dvth_p", None)
    n_t = len(temps)

    sv_n = 0.015 * (tech.vth_n0 / 0.45)
    sv_p = 0.015 * (tech.vth_p0 / 0.48)
    sb = 0.04
    explicit_names = getattr(pvt, "corner_names", None)

    cmap = np.zeros(K, dtype=np.int32)
    tk_eff = np.empty(K, dtype=np.float32)
    dgn_eff = np.empty(K, dtype=np.float32)
    dgp_eff = np.empty(K, dtype=np.float32)
    bgn_eff = np.empty(K, dtype=np.float32)
    bgp_eff = np.empty(K, dtype=np.float32)

    for k in range(K):
        tc = float(pvt.temp_k[k]) - 273.15
        t_idx = int(np.argmin(np.abs(temps - tc)))
        dT_res = tc - float(temps[t_idx])
        tk_eff[k] = np.float32(300.15 + dT_res)
        if explicit_names is not None and k < len(explicit_names) and explicit_names[k] in procs:
            p_idx = procs.index(explicit_names[k])
            cmap[k] = p_idx * n_t + t_idx
            dgn_eff[k] = 0.0
            dgp_eff[k] = 0.0
            bgn_eff[k] = 0.0
            bgp_eff[k] = 0.0
        elif bdv_n is not None and bdv_p is not None:
            # Match in exact physical Volts to actual foundry corner Vth shifts (prevents fake skew jumps!)
            dn_k = float(pvt.dvth_global_n[k])
            dp_k = float(pvt.dvth_global_p[k])
            dists = (bdv_n - dn_k) ** 2 + (bdv_p - dp_k) ** 2
            p_idx = int(np.argmin(dists))
            cmap[k] = p_idx * n_t + t_idx
            dgn_eff[k] = np.float32(dn_k - float(bdv_n[p_idx]))
            dgp_eff[k] = np.float32(dp_k - float(bdv_p[p_idx]))
            # Only subtract beta shift proportional to matched bank corner fraction
            zn_c, zp_c = float(z_centers[p_idx, 0]), float(z_centers[p_idx, 1])
            bgn_eff[k] = np.float32((1.0 + float(pvt.dbeta_global_n[k])) / max(0.2, 1.0 - zn_c * sb) - 1.0)
            bgp_eff[k] = np.float32((1.0 + float(pvt.dbeta_global_p[k])) / max(0.2, 1.0 - zp_c * sb) - 1.0)
        else:
            zn = float(pvt.dvth_global_n[k]) / max(sv_n, 1e-6)
            zp = float(pvt.dvth_global_p[k]) / max(sv_p, 1e-6)
            dists = (z_centers[:, 0] - zn) ** 2 + (z_centers[:, 1] - zp) ** 2
            p_idx = int(np.argmin(dists))
            cmap[k] = p_idx * n_t + t_idx
            zn_c, zp_c = float(z_centers[p_idx, 0]), float(z_centers[p_idx, 1])
            dgn_eff[k] = np.float32(float(pvt.dvth_global_n[k]) - zn_c * sv_n)
            dgp_eff[k] = np.float32(float(pvt.dvth_global_p[k]) - zp_c * sv_p)
            bgn_eff[k] = np.float32((1.0 + float(pvt.dbeta_global_n[k])) / max(0.2, 1.0 - zn_c * sb) - 1.0)
            bgp_eff[k] = np.float32((1.0 + float(pvt.dbeta_global_p[k])) / max(0.2, 1.0 - zp_c * sb) - 1.0)

    lib.cuda_conv_set_bsim_corner_map(int(K), cmap.ctypes.data_as(ctypes.POINTER(ctypes.c_int)))
    return tk_eff, dgn_eff, dgp_eff, bgn_eff, bgp_eff


def set_tclk_blend(alpha: float = 0.0) -> None:
    """Set clockable worst-case image blend in [0, 1]: (1-alpha)*mean_b + alpha*max_b."""
    lib = _get_lib()
    if hasattr(lib, "cuda_conv_set_tclk_blend"):
        lib.cuda_conv_set_tclk_blend(ctypes.c_float(float(alpha)))


def set_layout_rc(
    enabled: bool = True,
    pdn_ir_enabled: bool = True,
    r_pdn_vdd_max: float = 0.0,
    r_pdn_vss_max: float = 0.0,
) -> None:
    """Enable/disable exact packed-column layout Elmore RC + 4-pole RSS + PDN IR-drop physics in CUDA."""
    lib = _get_lib()
    if hasattr(lib, "cuda_conv_set_layout_rc"):
        lib.cuda_conv_set_layout_rc(
            ctypes.c_int(1 if enabled else 0),
            ctypes.c_int(1 if pdn_ir_enabled else 0),
            ctypes.c_float(float(r_pdn_vdd_max)),
            ctypes.c_float(float(r_pdn_vss_max)),
        )


def disable_bsim_lut(sigma_sim_v: float = 0.0, t_settle_mult: float = 2.995732) -> None:
    set_bsim_lut(None, sigma_sim_v=sigma_sim_v, t_settle_mult=t_settle_mult)


def set_training_opts(cvar_alpha: float = 0.0, ro_param_off: int = 0, ro_log_w_min: float = -1e9) -> None:
    """Configure CUDA minimax/CVaR worst-corner loss blend and readout Pelgrom area floor."""
    lib = _get_lib()
    if hasattr(lib, "cuda_conv_set_training_opts"):
        lib.cuda_conv_set_training_opts(ctypes.c_float(float(cvar_alpha)), ctypes.c_int(int(ro_param_off)), ctypes.c_float(float(ro_log_w_min)))


@dataclass
class ConvSpec:
    c_out: int
    kh: int
    kw: int
    stride: int = 1
    pad: int = 0
    groups: int = 1  # groups == c_in for depthwise pooling!


@dataclass
class CudaConvNet:
    """Mask-level 2D Analog CMOS ConvNet (Conv / Pool / Dense layers) for RTX 3080."""

    name: str
    in_shape: tuple[int, int, int]  # (C, H, W)
    specs: list[ConvSpec]
    descs: list[_ConvLayerDesc]
    active: np.ndarray              # (total_params,) uint8
    log_w: np.ndarray               # (total_params,) float32
    log_l: np.ndarray               # (total_params,) float32
    tech: ProcessTech
    dev_pitch_um: float = 4.0

    @classmethod
    def create(
        cls,
        name: str,
        in_shape: tuple[int, int, int],
        specs: list[ConvSpec],
        rng: np.random.Generator,
        tech: ProcessTech = ProcessTech(),
        dev_pitch_um: float | None = None,
        relu_bias: bool = False,
        kcl_skip: bool = False,
    ) -> CudaConvNet:
        pitch = tech.dev_pitch_um if dev_pitch_um is None else float(dev_pitch_um)
        descs: list[_ConvLayerDesc] = []
        c, h, w = in_shape
        in0_total = c * h * w
        param_off = 0
        for li, sp in enumerate(specs):
            g = sp.groups
            assert c % g == 0 and sp.c_out % g == 0
            h_out = (h + 2 * sp.pad - sp.kh) // sp.stride + 1
            w_out = (w + 2 * sp.pad - sp.kw) // sp.stride + 1
            assert h_out >= 1 and w_out >= 1
            fan_in = (c // g) * sp.kh * sp.kw
            inv_off = param_off
            # Shared 2T inverter blueprint per channel (2 * c params)
            param_off += 2 * c
            xb_off = param_off
            param_off += sp.c_out * (2 * fan_in + 2)
            sk_fan = 0
            sk_off = 0
            if kcl_skip and li == len(specs) - 1 and len(specs) > 1 and h_out == 1 and w_out == 1:
                sk_fan = in0_total
                sk_off = param_off
                param_off += sp.c_out * (2 * sk_fan)
            descs.append(
                _ConvLayerDesc(
                    c_in=c, h_in=h, w_in=w,
                    c_out=sp.c_out, h_out=h_out, w_out=w_out,
                    kh=sp.kh, kw=sp.kw, stride=sp.stride, pad=sp.pad, groups=g,
                    inv_param_off=inv_off, inv_per_channel=1,
                    xbar_param_off=xb_off, fan_in=fan_in, untiled=0,
                    skip_fan_in=sk_fan, skip_param_off=sk_off,
                    stub_um=0.5 * pitch, inv_wire_um=2.5 * pitch, out_wire_um=2.5 * pitch,
                    inv_load_cap=1e-14, out_load_cap=tech.out_load_cap_f,
                )
            )
            c, h, w = sp.c_out, h_out, w_out

        active = np.ones(param_off, dtype=np.uint8)
        log_w = np.zeros(param_off, dtype=np.float32)
        log_l = np.zeros(param_off, dtype=np.float32)

        # PDK-scale-invariant balanced initialization (scales cleanly across 180nm, SKY130, FreePDK45, ASAP7!)
        pn_ratio = tech.kp_n / max(tech.kp_p, 1e-12)
        l_inv0 = min(tech.l_max * 0.4, max(tech.l_min * 2.5, tech.l_min))
        l_syn0 = min(tech.l_max * 0.5, max(tech.l_min * 4.5, tech.l_min))
        w_inv_n0 = min(tech.w_max * 0.4, max(tech.w_min * 2.5, tech.w_min))
        w_inv_p0 = min(tech.w_max * 0.6, w_inv_n0 * pn_ratio)

        n_layers = len(descs)
        for li, d in enumerate(descs):
            # 2T smooth analog inverters (balanced to Vdd/2 for ANY PDK!)
            io = d.inv_param_off
            log_w[io : io + 2 * d.c_in : 2] = np.log(w_inv_p0)
            log_l[io : io + 2 * d.c_in : 2] = np.log(l_inv0)
            log_w[io + 1 : io + 2 * d.c_in : 2] = np.log(w_inv_n0)
            log_l[io + 1 : io + 2 * d.c_in : 2] = np.log(l_inv0)

            scale = 1.0 / math.sqrt(max(1.0, d.fan_in / 32.0))
            w_n0 = max(tech.w_min * 1.1, tech.w_min * 1.75 * scale)
            w_p0 = min(tech.w_max * 0.5, max(tech.w_min * 1.3, w_n0 * pn_ratio))
            stride_p = 2 * d.fan_in + 2
            is_pool = (d.groups == d.c_in) and (d.c_out == d.c_in) and (d.groups > 1)
            is_hidden = (li < n_layers - 1)
            for co in range(d.c_out):
                base = d.xbar_param_off + co * stride_p
                if is_pool:
                    log_w[base : base + 2 * d.fan_in : 2] = np.log(min(tech.w_max * 0.5, tech.w_min * 3.0 * pn_ratio)) + rng.normal(0.0, 0.05, size=d.fan_in)
                    log_l[base : base + 2 * d.fan_in : 2] = np.log(l_inv0)
                    log_w[base + 1 : base + 2 * d.fan_in : 2] = np.log(tech.w_min * 1.2) + rng.normal(0.0, 0.05, size=d.fan_in)
                    log_l[base + 1 : base + 2 * d.fan_in : 2] = np.log(min(tech.l_max * 0.8, l_syn0 * 1.6))
                else:
                    p_boost = 1.25 if (relu_bias and is_hidden) else 1.0
                    log_w[base : base + 2 * d.fan_in : 2] = np.log(min(tech.w_max * 0.6, w_p0 * p_boost)) + rng.normal(0.0, 0.14, size=d.fan_in)
                    log_l[base : base + 2 * d.fan_in : 2] = np.log(l_syn0) + rng.normal(0.0, 0.10, size=d.fan_in)
                    log_w[base + 1 : base + 2 * d.fan_in : 2] = np.log(w_n0) + rng.normal(0.0, 0.14, size=d.fan_in)
                    log_l[base + 1 : base + 2 * d.fan_in : 2] = np.log(l_syn0) + rng.normal(0.0, 0.10, size=d.fan_in)
                if relu_bias and is_hidden:
                    log_w[base + 2 * d.fan_in] = np.log(max(tech.w_min, tech.w_min * 0.9 * pn_ratio))
                    log_l[base + 2 * d.fan_in] = np.log(min(tech.l_max * 0.8, l_syn0 * 1.6))
                    log_w[base + 2 * d.fan_in + 1] = np.log(tech.w_min * 2.8)
                    log_l[base + 2 * d.fan_in + 1] = np.log(l_inv0)
                else:
                    log_w[base + 2 * d.fan_in] = np.log(min(tech.w_max * 0.5, tech.w_min * 2.1 * pn_ratio))
                    log_l[base + 2 * d.fan_in] = np.log(l_syn0)
                    log_w[base + 2 * d.fan_in + 1] = np.log(tech.w_min * 2.1)
                    log_l[base + 2 * d.fan_in + 1] = np.log(l_syn0)

            if d.skip_fan_in > 0:
                sk_scale = 1.0 / math.sqrt(max(1.0, d.skip_fan_in / 32.0))
                sk_wn = max(tech.w_min * 1.1, tech.w_min * 1.75 * sk_scale)
                sk_wp = min(tech.w_max * 0.5, max(tech.w_min * 1.3, sk_wn * pn_ratio))
                n_sk = d.c_out * (2 * d.skip_fan_in)
                so = d.skip_param_off
                log_w[so : so + n_sk : 2] = np.log(sk_wp) + rng.normal(0.0, 0.14, size=n_sk // 2)
                log_l[so : so + n_sk : 2] = np.log(l_syn0) + rng.normal(0.0, 0.10, size=n_sk // 2)
                log_w[so + 1 : so + n_sk : 2] = np.log(sk_wn) + rng.normal(0.0, 0.14, size=n_sk // 2)
                log_l[so + 1 : so + n_sk : 2] = np.log(l_syn0) + rng.normal(0.0, 0.10, size=n_sk // 2)

        np.clip(log_w, np.log(tech.w_min), np.log(tech.w_max), out=log_w)
        np.clip(log_l, np.log(tech.l_min), np.log(tech.l_max), out=log_l)

        net = cls(
            name=name, in_shape=in_shape, specs=specs, descs=descs,
            active=active, log_w=log_w, log_l=log_l, tech=tech, dev_pitch_um=pitch,
        )
        net.refresh_wire_parasitics()
        return net

    @property
    def n_params_active(self) -> int:
        return int(np.sum(self.active))

    @property
    def n_physical_mosfets(self) -> int:
        tot = 0
        for d in self.descs:
            n_inv_p = (2 * d.c_in) if d.inv_per_channel else (2 * d.c_in * d.h_in * d.w_in)
            rep_inv = (d.h_in * d.w_in) if d.inv_per_channel else 1
            tot += int(np.sum(self.active[d.inv_param_off : d.inv_param_off + n_inv_p])) * rep_inv
            stride_p = 2 * d.fan_in + 2
            n_units = (d.c_out * d.h_out * d.w_out) if d.untiled else d.c_out
            n_act = int(np.sum(self.active[d.xbar_param_off : d.xbar_param_off + n_units * stride_p]))
            tot += n_act if d.untiled else (n_act * d.h_out * d.w_out)
            if d.skip_fan_in > 0:
                tot += int(np.sum(self.active[d.skip_param_off : d.skip_param_off + d.c_out * 2 * d.skip_fan_in]))
        return tot

    def _eff_w(self) -> np.ndarray:
        w = np.exp(self.log_w.astype(np.float64))
        if self.tech.w_quant_um > 0.0:
            wq = self.tech.w_quant_um
            w = np.maximum(1.0, np.round(w / wq)) * wq
        return w

    @property
    def physical_area_um2(self) -> float:
        wl = self._eff_w() * np.exp(self.log_l.astype(np.float64)) * self.active
        tot = 0.0
        for d in self.descs:
            io = d.inv_param_off
            tot += float(np.sum(wl[io : io + 2 * d.c_in])) * (d.h_in * d.w_in)
            stride_p = 2 * d.fan_in + 2
            xo = d.xbar_param_off
            n_units = (d.c_out * d.h_out * d.w_out) if d.untiled else d.c_out
            area_u = float(np.sum(wl[xo : xo + n_units * stride_p]))
            tot += area_u if d.untiled else (area_u * d.h_out * d.w_out)
            if d.skip_fan_in > 0:
                tot += float(np.sum(wl[d.skip_param_off : d.skip_param_off + d.c_out * 2 * d.skip_fan_in]))
        return tot

    def refresh_wire_parasitics(self) -> float:
        """Compute physical 2D local/global wire lengths and capacitive loads for each layer."""
        w_eff = self._eff_w()
        l_eff = np.exp(self.log_l.astype(np.float64))
        act_f = self.active.astype(np.float64)
        wl = w_eff * l_eff * act_f

        # Use exact BSIM AC-extracted per-L gate capacitance C_gg(L)*W when available!
        meta = _lut_bank_meta
        has_cgg = (meta is not None and meta.get("c_gg_n") is not None and meta.get("c_gg_p") is not None)
        if has_cgg:
            ln_g = meta["l_n_um"].astype(np.float64)
            lp_g = meta["l_p_um"].astype(np.float64)
            cgg_n = meta["c_gg_n"]
            cgg_p = meta["c_gg_p"]
            idx_n = np.argmin(np.abs(l_eff[:, None] - ln_g[None, :]), axis=1)
            idx_p = np.argmin(np.abs(l_eff[:, None] - lp_g[None, :]), axis=1)
            cg_p_arr = cgg_p[idx_p] * w_eff * act_f
            cg_n_arr = cgg_n[idx_n] * w_eff * act_f
        else:
            c_ox = self.tech.c_ox_f_per_um2
            cg_p_arr = c_ox * wl
            cg_n_arr = c_ox * wl

        total_wire_um = 0.0
        n_layers = len(self.descs)

        for l, d in enumerate(self.descs):
            stride_p = 2 * d.fan_in + 2
            xo = d.xbar_param_off
            n_units = (d.c_out * d.h_out * d.w_out) if d.untiled else d.c_out
            spatial_mult = 1 if d.untiled else (d.h_out * d.w_out)
            act_frac = float(np.mean(self.active[xo : xo + n_units * stride_p]))
            eff_devs = max(2.0, stride_p * act_frac)
            tile_side = max(self.dev_pitch_um, math.sqrt(eff_devs) * self.dev_pitch_um + 0.5 * self.dev_pitch_um)
            d.stub_um = float(max(0.5 * self.dev_pitch_um, 0.35 * tile_side))

            pmos_cg = 0.0
            for u in range(n_units):
                base = xo + u * stride_p
                pmos_cg += float(np.sum(cg_p_arr[base : base + 2 * d.fan_in : 2]))

            n_in_nodes = d.c_in * d.h_in * d.w_in
            n_out_nodes = d.c_out * d.h_out * d.w_out
            d.inv_load_cap = float(pmos_cg * spatial_mult / max(1, n_in_nodes))

            if d.h_out == 1 and d.w_out == 1:
                inv_w = max(5.0 * self.dev_pitch_um, tile_side * math.sqrt(d.c_out) * 1.2 + 6.0 * self.dev_pitch_um)
                out_w = max(3.0 * self.dev_pitch_um, tile_side * 1.5)
            else:
                fan_c = d.c_out / d.groups
                inv_w = max(self.dev_pitch_um, (d.kh + d.kw) * self.dev_pitch_um + math.sqrt(fan_c) * self.dev_pitch_um)
                out_w = max(self.dev_pitch_um, tile_side * 1.2)

            if d.h_out == 1 and d.w_out == 1 and d.c_out > 10:
                # Conservative full physical array span for hidden dense crossbars (no optimistic act_frac discount!)
                d.inv_wire_um = float(inv_w)
                d.out_wire_um = float(max(out_w, 0.70 * inv_w))
            else:
                d.inv_wire_um = float(inv_w * max(0.15, act_frac))
                d.out_wire_um = float(out_w)
            total_wire_um += d.inv_wire_um * n_in_nodes + d.out_wire_um * n_out_nodes

            if l + 1 < n_layers:
                dn = self.descs[l + 1]
                nio = dn.inv_param_off
                inv_gate_cg = float(
                    np.sum(cg_p_arr[nio : nio + 2 * dn.c_in : 2]) + np.sum(cg_n_arr[nio + 1 : nio + 2 * dn.c_in : 2])
                ) / max(1, dn.c_in)
                n_xo = dn.xbar_param_off
                n_sp = 2 * dn.fan_in + 2
                n_u_next = (dn.c_out * dn.h_out * dn.w_out) if dn.untiled else dn.c_out
                n_sm_next = 1 if dn.untiled else (dn.h_out * dn.w_out)
                next_nmos_cg = 0.0
                for u in range(n_u_next):
                    nb = n_xo + u * n_sp
                    next_nmos_cg += float(np.sum(cg_n_arr[nb + 1 : nb + 2 * dn.fan_in : 2]))
                d.out_load_cap = float(inv_gate_cg + next_nmos_cg * n_sm_next / max(1, n_out_nodes))
            else:
                d.out_load_cap = self.tech.out_load_cap_f

            # Account for direct KCL skip gate capacitance & interconnect wire on Layer 0 inverters!
            if d.skip_fan_in > 0:
                d0 = self.descs[0]
                n_in0 = d0.c_in * d0.h_in * d0.w_in
                n_sk = d.c_out * (2 * d.skip_fan_in)
                so = d.skip_param_off
                sk_pmos_cg = float(np.sum(cg_p_arr[so : so + n_sk : 2]))
                d0.inv_load_cap = float(d0.inv_load_cap + sk_pmos_cg / max(1, n_in0))
                sk_act = float(np.mean(self.active[so : so + n_sk]))
                sk_eff = max(2.0, (2 * d.skip_fan_in) * sk_act)
                sk_tile = max(self.dev_pitch_um, math.sqrt(sk_eff) * self.dev_pitch_um + 0.5 * self.dev_pitch_um)
                sk_w = max(5.0 * self.dev_pitch_um, sk_tile * math.sqrt(d.c_out) * 1.2 + 6.0 * self.dev_pitch_um) * max(0.15, sk_act)
                d0.inv_wire_um = float(d0.inv_wire_um + sk_w)
                total_wire_um += sk_w * n_in0

        return total_wire_um

    def apply_layout_parasitics(self, enable_ir: bool = True, layout_style: str = "standard"):
        """Populate exact packed-column layout RC + PDN resistances from sim/layout_parasitics.py!

        Works for any dense MLP (all layers h_out==1 and w_out==1). Returns the ChipLayoutParasitics
        object and configures `set_layout_rc(...)` on the CUDA backend.
        """
        from .layout_parasitics import compute_mlp_layout_parasitics

        if not all(d.h_out == 1 and d.w_out == 1 for d in self.descs):
            return None
        w_eff = self._eff_w()
        dims = [int(self.descs[0].fan_in)] + [int(d.c_out) for d in self.descs]
        wp_l, wn_l, bp_l, bn_l, inv_wp, inv_wn = [], [], [], [], [], []
        for d in self.descs:
            sp = 2 * d.fan_in + 2
            inv_wp.append(float(w_eff[d.inv_param_off]))
            inv_wn.append(float(w_eff[d.inv_param_off + 1]))
            wp = np.zeros((d.fan_in, d.c_out), dtype=np.float64)
            wn = np.zeros((d.fan_in, d.c_out), dtype=np.float64)
            bp = np.zeros(d.c_out, dtype=np.float64)
            bn = np.zeros(d.c_out, dtype=np.float64)
            for co in range(d.c_out):
                base = d.xbar_param_off + co * sp
                act_s = self.active[base : base + 2 * d.fan_in]
                w_s = w_eff[base : base + 2 * d.fan_in]
                wp[:, co] = w_s[0::2] * act_s[0::2]
                wn[:, co] = w_s[1::2] * act_s[1::2]
                bp[co] = w_eff[base + 2 * d.fan_in] if self.active[base + 2 * d.fan_in] else 0.0
                bn[co] = w_eff[base + 2 * d.fan_in + 1] if self.active[base + 2 * d.fan_in + 1] else 0.0
            wp_l.append(wp); wn_l.append(wn); bp_l.append(bp); bn_l.append(bn)

        lp = compute_mlp_layout_parasitics(
            self.tech.pdk_name, dims, wp_l, wn_l, inv_wp, inv_wn, bp_l, bn_l,
            layout_style=layout_style,
        )
        for li, (d, lrc) in enumerate(zip(self.descs, lp.layers)):
            d.c_inv_wire_f = float(lrc.c_inv_wire_f)
            d.r_inv_wire_ohm = float(lrc.r_inv_wire_ohm)
            d.c_out_wire_f = float(lrc.c_out_wire_f)
            d.r_out_rail_ohm = float(lrc.r_out_elmore_ohm)
            d.c_bridge_f = float(lrc.c_bridge_f)
            d.r_bridge_ohm = float(lrc.r_bridge_ohm)
            d.r_pdn_vdd_ohm = float(lp.layer_r_vdd_avg[li]) if enable_ir else 0.0
            d.r_pdn_vss_ohm = float(lp.layer_r_vss_avg[li]) if enable_ir else 0.0
            d.inv_wire_um = float(lrc.inv_wire_um)
            d.out_wire_um = float(lrc.out_wire_um)
        set_layout_rc(
            enabled=True,
            pdn_ir_enabled=enable_ir,
            r_pdn_vdd_max=lp.r_vdd_chip_max if enable_ir else 0.0,
            r_pdn_vss_max=lp.r_vss_chip_max if enable_ir else 0.0,
        )
        return lp

    def load_skip_from_dense784(self, ckpt_path: str, soften_branch_readout: bool = True) -> None:
        """Warm-start KCL residual skip directly from a converged dense784 checkpoint!"""
        d_last = self.descs[-1]
        assert d_last.skip_fan_in == 784 and d_last.c_out == 10, "Requires kcl_skip on 784->10 network"
        ck = np.load(ckpt_path)
        src_act, src_lw, src_ll = ck["active"], ck["log_w"], ck["log_l"]
        # Copy Layer-0 2T input inverters (first 2 params of dense784)
        io0 = self.descs[0].inv_param_off
        self.active[io0 : io0 + 2] = src_act[0:2]
        self.log_w[io0 : io0 + 2] = src_lw[0:2]
        self.log_l[io0 : io0 + 2] = src_ll[0:2]
        # Copy 10x(2*784) synapses into skip and 10x2 biases into output layer biases!
        src_stride = 2 * 784 + 2
        dst_stride = 2 * d_last.fan_in + 2
        for co in range(10):
            s_base = 2 + co * src_stride
            sk_base = d_last.skip_param_off + co * (2 * 784)
            self.active[sk_base : sk_base + 2 * 784] = src_act[s_base : s_base + 2 * 784]
            self.log_w[sk_base : sk_base + 2 * 784] = src_lw[s_base : s_base + 2 * 784]
            self.log_l[sk_base : sk_base + 2 * 784] = src_ll[s_base : s_base + 2 * 784]
            # Copy output bias pair
            o_base = d_last.xbar_param_off + co * dst_stride
            self.active[o_base + 2 * d_last.fan_in : o_base + 2 * d_last.fan_in + 2] = src_act[s_base + 2 * 784 : s_base + src_stride]
            self.log_w[o_base + 2 * d_last.fan_in : o_base + 2 * d_last.fan_in + 2] = src_lw[s_base + 2 * 784 : s_base + src_stride]
            self.log_l[o_base + 2 * d_last.fan_in : o_base + 2 * d_last.fan_in + 2] = src_ll[s_base + 2 * 784 : s_base + src_stride]
            if soften_branch_readout:
                # Start nonlinear branch readout gentle (high L, small W) so Step 0 preserves full ~89.4% skip!
                self.log_w[o_base : o_base + 2 * d_last.fan_in] = np.float32(np.log(self.tech.w_min * 1.15))
                self.log_l[o_base : o_base + 2 * d_last.fan_in] = np.float32(np.log(self.tech.l_max * 0.75))
        self.refresh_wire_parasitics()

    def prune_synapses(
        self,
        keep_frac: float,
        conv_keep_frac: float = 1.0,
        protect_small_layers: int = 1200,
    ) -> None:
        """Per-layer magnitude pruning by physical drive strength kp * (W / L)."""
        w = self._eff_w()
        l = np.exp(self.log_l.astype(np.float64))
        for d in self.descs:
            is_pool = (d.groups == d.c_in) and (d.groups > 1)
            if is_pool:
                continue
            n_units = (d.c_out * d.h_out * d.w_out) if d.untiled else d.c_out
            n_syn = n_units * (2 * d.fan_in)
            is_small_conv = (n_syn <= protect_small_layers) and (not d.untiled)
            kf = conv_keep_frac if is_small_conv else keep_frac
            if kf >= 0.999:
                continue
            stride_p = 2 * d.fan_in + 2
            cands, scores = [], []
            for u in range(n_units):
                base = d.xbar_param_off + u * stride_p
                for j in range(2 * d.fan_in):
                    m = base + j
                    if self.active[m]:
                        kp = self.tech.kp_p if (j % 2 == 0) else self.tech.kp_n
                        cands.append(m)
                        scores.append(kp * (w[m] / l[m]))
            min_keep = max(n_units * 4, d.c_out * 8) if is_small_conv else (d.c_out * 16 if d.untiled else max(n_units * 2, d.c_out * 16))
            # On already-sparse untiled Hybrid layers, interpret kf relative to currently active synapses!
            base_count = len(cands) if d.untiled else n_syn
            target_keep = max(min_keep, int(round(base_count * kf)))
            if len(cands) > target_keep:
                order = np.argsort(scores)
                for idx in order[: len(cands) - target_keep]:
                    self.active[cands[int(idx)]] = 0
            # Also prune skip synapses if present
            if d.skip_fan_in > 0 and keep_frac < 0.999:
                n_sk = d.c_out * (2 * d.skip_fan_in)
                so = d.skip_param_off
                scands, sscores = [], []
                for j in range(n_sk):
                    m = so + j
                    if self.active[m]:
                        kp = self.tech.kp_p if (j % 2 == 0) else self.tech.kp_n
                        scands.append(m)
                        sscores.append(kp * (w[m] / l[m]))
                tk_sk = max(d.c_out * 16, int(round(n_sk * keep_frac)))
                if len(scands) > tk_sk:
                    sord = np.argsort(sscores)
                    for idx in sord[: len(scands) - tk_sk]:
                        self.active[scands[int(idx)]] = 0

    def init_stroke_patches(
        self,
        x_train: np.ndarray,
        ksz: int = 9,
        rng: np.random.Generator | None = None,
        min_ink: float = 0.14,
        thresh: float = 0.22,
    ) -> None:
        """Unsupervised zero-backprop local-patch CMOS stroke-detector initialization for Layer 0!

        Each hidden neuron wires ONLY to a local ksz x ksz patch of the 28x28 image with signed
        single-polarity PMOS (on ink) / NMOS (on contrast surround) + Analog ReLU pull-down bias!
        """
        if rng is None:
            rng = np.random.default_rng(0)
        d0 = self.descs[0]
        assert d0.h_in == 28 and d0.w_in == 28 and d0.fan_in == 784, "StrokePatch requires 28x28 Layer-0 fan_in=784"
        imgs = x_train.reshape(-1, 28, 28)
        H = d0.c_out
        stride_p = 2 * d0.fan_in + 2
        pn_ratio = self.tech.kp_n / max(self.tech.kp_p, 1e-12)
        l_syn = min(self.tech.l_max * 0.45, max(self.tech.l_min * 3.0, self.tech.l_min))
        l_inv = min(self.tech.l_max * 0.35, max(self.tech.l_min * 2.0, self.tech.l_min))

        # Strong fast Layer-0 input inverters
        io0 = d0.inv_param_off
        w_in_n = min(self.tech.w_max * 0.5, self.tech.w_min * 4.0)
        w_in_p = min(self.tech.w_max * 0.7, w_in_n * pn_ratio)
        self.log_w[io0] = np.float32(np.log(w_in_p))
        self.log_l[io0] = np.float32(np.log(l_inv))
        self.log_w[io0 + 1] = np.float32(np.log(w_in_n))
        self.log_l[io0 + 1] = np.float32(np.log(l_inv))

        # Clear Layer-0 synapses before populating local patches
        self.active[d0.xbar_param_off : d0.xbar_param_off + H * stride_p] = 0
        h = 0
        tries = 0
        while h < H and tries < H * 40:
            tries += 1
            idx = int(rng.integers(0, len(imgs)))
            ry = int(rng.integers(0, 28 - ksz + 1))
            rx = int(rng.integers(0, 28 - ksz + 1))
            patch = imgs[idx, ry : ry + ksz, rx : rx + ksz]
            if float(patch.mean()) < min_ink:
                continue
            p_norm = (patch - float(patch.mean())) / (float(patch.std()) + 1e-4)
            base = d0.xbar_param_off + h * stride_p
            n_pos = 0
            for py in range(ksz):
                for px in range(ksz):
                    v = float(p_norm[py, px])
                    f = (ry + py) * 28 + (rx + px)
                    if v > thresh:
                        m = base + 2 * f
                        self.active[m] = 1
                        w_p = np.clip(self.tech.w_min * pn_ratio * (1.2 + 1.4 * min(v, 2.5)), self.tech.w_min, self.tech.w_max * 0.6)
                        self.log_w[m] = np.float32(np.log(w_p))
                        self.log_l[m] = np.float32(np.log(l_syn))
                        n_pos += 1
                    elif v < -thresh:
                        m = base + 2 * f + 1
                        self.active[m] = 1
                        w_n = np.clip(self.tech.w_min * (1.0 + 1.2 * min(-v, 2.5)), self.tech.w_min, self.tech.w_max * 0.5)
                        self.log_w[m] = np.float32(np.log(w_n))
                        self.log_l[m] = np.float32(np.log(l_syn))
            if n_pos < 4:
                self.active[base : base + stride_p] = 0
                continue
            # Analog CMOS ReLU pull-down bias: silent (~0.05 Vdd) unless stroke matches!
            bp = base + 2 * d0.fan_in
            bn = bp + 1
            self.active[bp] = 1
            self.active[bn] = 1
            self.log_w[bp] = np.float32(np.log(self.tech.w_min * 1.1))
            self.log_l[bp] = np.float32(np.log(min(self.tech.l_max * 0.9, l_syn * 3.0)))
            # Threshold pull-down NMOS proportional to ~35% of positive stroke drive -> crisp ReLU threshold!
            w_bn = np.clip(self.tech.w_min * (2.5 + 0.35 * n_pos) * rng.uniform(0.75, 1.35), self.tech.w_min * 2.0, self.tech.w_max * 0.85)
            self.log_w[bn] = np.float32(np.log(w_bn))
            self.log_l[bn] = np.float32(np.log(l_syn))
            h += 1

        np.clip(self.log_w, np.log(self.tech.w_min), np.log(self.tech.w_max), out=self.log_w)
        np.clip(self.log_l, np.log(self.tech.l_min), np.log(self.tech.l_max), out=self.log_l)
        self.refresh_wire_parasitics()

    def init_kmeans_conv(
        self,
        x_train: np.ndarray,
        rng: np.random.Generator | None = None,
        n_patches: int = 25000,
        n_iters: int = 12,
        thresh: float = 0.18,
    ) -> None:
        """Unsupervised zero-backprop K-means 2D Conv filter + Analog CMOS Pool initialization!

        Discovers crisp 5x5 edge/stroke/curve centroids purely from unlabeled image patches and maps
        them directly to signed PMOS (+)/NMOS (-) MOSFET geometries + Analog ReLU pull-down bias!
        """
        if rng is None:
            rng = np.random.default_rng(0)
        d0 = self.descs[0]
        kh, kw, C = d0.kh, d0.kw, d0.c_out
        assert d0.c_in == 1 and d0.h_in == 28 and d0.w_in == 28
        imgs = x_train.reshape(-1, 28, 28)

        # 1. Sample high-contrast unlabeled patches and run fast cosine K-means
        patches = []
        while len(patches) < n_patches:
            idx = rng.integers(0, len(imgs), size=4000)
            rys = rng.integers(0, 28 - kh + 1, size=4000)
            rxs = rng.integers(0, 28 - kw + 1, size=4000)
            for i, ry, rx in zip(idx, rys, rxs):
                p = imgs[i, ry : ry + kh, rx : rx + kw]
                st = float(p.std())
                if st > 0.16:
                    patches.append(((p - float(p.mean())) / (st + 1e-4)).ravel())
        P_arr = np.array(patches[:n_patches], dtype=np.float32)
        cent = P_arr[rng.choice(len(P_arr), C, replace=False)].copy()
        for _ in range(n_iters):
            lbl = np.argmax(P_arr @ cent.T, axis=1)
            for c in range(C):
                m = lbl == c
                if m.any():
                    v = P_arr[m].mean(axis=0)
                    cent[c] = (v - float(v.mean())) / (float(v.std()) + 1e-4)

        # 2. Map centroids to Layer-0 signed PMOS/NMOS geometries + Analog ReLU bias
        pn_ratio = self.tech.kp_n / max(self.tech.kp_p, 1e-12)
        l_syn = min(self.tech.l_max * 0.45, max(self.tech.l_min * 3.0, self.tech.l_min))
        l_inv = min(self.tech.l_max * 0.35, max(self.tech.l_min * 2.0, self.tech.l_min))
        io0 = d0.inv_param_off
        w_in_n = min(self.tech.w_max * 0.45, self.tech.w_min * 4.5)
        self.log_w[io0] = np.float32(np.log(min(self.tech.w_max * 0.75, w_in_n * pn_ratio)))
        self.log_l[io0] = np.float32(np.log(l_inv))
        self.log_w[io0 + 1] = np.float32(np.log(w_in_n))
        self.log_l[io0 + 1] = np.float32(np.log(l_inv))

        sp0 = 2 * d0.fan_in + 2
        self.active[d0.xbar_param_off : d0.xbar_param_off + C * sp0] = 0
        for co in range(C):
            base = d0.xbar_param_off + co * sp0
            n_pos = 0
            for f in range(d0.fan_in):
                v = float(cent[co, f])
                if v > thresh:
                    m = base + 2 * f
                    self.active[m] = 1
                    w_p = np.clip(self.tech.w_min * pn_ratio * (1.1 + 1.5 * min(v, 2.5)), self.tech.w_min, self.tech.w_max * 0.55)
                    self.log_w[m] = np.float32(np.log(w_p))
                    self.log_l[m] = np.float32(np.log(l_syn))
                    n_pos += 1
                elif v < -thresh:
                    m = base + 2 * f + 1
                    self.active[m] = 1
                    w_n = np.clip(self.tech.w_min * (1.0 + 1.3 * min(-v, 2.5)), self.tech.w_min, self.tech.w_max * 0.45)
                    self.log_w[m] = np.float32(np.log(w_n))
                    self.log_l[m] = np.float32(np.log(l_syn))
            bp = base + 2 * d0.fan_in
            bn = bp + 1
            self.active[bp] = 1
            self.active[bn] = 1
            self.log_w[bp] = np.float32(np.log(self.tech.w_min * 1.05))
            self.log_l[bp] = np.float32(np.log(min(self.tech.l_max * 0.9, l_syn * 3.0)))
            w_bn = np.clip(self.tech.w_min * (1.8 + 0.40 * max(n_pos, 3)), self.tech.w_min * 2.0, self.tech.w_max * 0.75)
            self.log_w[bn] = np.float32(np.log(w_bn))
            self.log_l[bn] = np.float32(np.log(l_syn))

        # 3. Configure Layer-1 depthwise 2x2 Analog CMOS Pool (if present) + strong fast inverters!
        for li in range(1, len(self.descs)):
            dl = self.descs[li]
            io = dl.inv_param_off
            w_inv_n = min(self.tech.w_max * 0.45, self.tech.w_min * 5.0)
            self.log_w[io : io + 2 * dl.c_in : 2] = np.float32(np.log(min(self.tech.w_max * 0.80, w_inv_n * pn_ratio)))
            self.log_l[io : io + 2 * dl.c_in : 2] = np.float32(np.log(l_inv))
            self.log_w[io + 1 : io + 2 * dl.c_in : 2] = np.float32(np.log(w_inv_n))
            self.log_l[io + 1 : io + 2 * dl.c_in : 2] = np.float32(np.log(l_inv))
            is_pool = (dl.groups == dl.c_in) and (dl.c_out == dl.c_in) and (dl.groups > 1)
            if is_pool:
                sp = 2 * dl.fan_in + 2
                for co in range(dl.c_out):
                    base = dl.xbar_param_off + co * sp
                    # Pure positive PMOS pooling (analog smooth max/sum!) + NMOS pull-down bias!
                    for f in range(dl.fan_in):
                        self.active[base + 2 * f] = 1
                        self.active[base + 2 * f + 1] = 0
                        self.log_w[base + 2 * f] = np.float32(np.log(min(self.tech.w_max * 0.55, self.tech.w_min * 2.6 * pn_ratio)))
                        self.log_l[base + 2 * f] = np.float32(np.log(l_syn))
                    bp, bn = base + 2 * dl.fan_in, base + 2 * dl.fan_in + 1
                    self.active[bp] = 1
                    self.active[bn] = 1
                    self.log_w[bp] = np.float32(np.log(self.tech.w_min * 1.05))
                    self.log_l[bp] = np.float32(np.log(min(self.tech.l_max * 0.9, l_syn * 3.0)))
                    self.log_w[bn] = np.float32(np.log(min(self.tech.w_max * 0.5, self.tech.w_min * 3.6)))
                    self.log_l[bn] = np.float32(np.log(l_syn))

        np.clip(self.log_w, np.log(self.tech.w_min), np.log(self.tech.w_max), out=self.log_w)
        np.clip(self.log_l, np.log(self.tech.l_min), np.log(self.tech.l_max), out=self.log_l)
        self.refresh_wire_parasitics()

    def init_kmeans_layer(
        self,
        layer_idx: int,
        feat_nchw: np.ndarray,
        rng: np.random.Generator | None = None,
        n_patches: int = 25000,
        n_iters: int = 12,
        keep_frac: float = 0.28,
        min_std: float = 0.04,
    ) -> None:
        """Unsupervised zero-backprop K-means initialization for a deeper Conv layer (e.g. Layer-2 of 2-Conv LeNet)
        directly from REAL EKV+Wire+PVT analog feature maps `(N, C_in, H_in, W_in)`!
        """
        if rng is None:
            rng = np.random.default_rng(layer_idx + 1)
        dl = self.descs[layer_idx]
        N, C_in, H_in, W_in = feat_nchw.shape
        assert C_in == dl.c_in and H_in == dl.h_in and W_in == dl.w_in
        kh, kw, C_out = dl.kh, dl.kw, dl.c_out
        if dl.pad > 0:
            x_p = np.pad(feat_nchw, ((0, 0), (0, 0), (dl.pad, dl.pad), (dl.pad, dl.pad)), mode="constant")
            Hp, Wp = H_in + 2 * dl.pad, W_in + 2 * dl.pad
        else:
            x_p, Hp, Wp = feat_nchw, H_in, W_in

        patches = []
        tries = 0
        while len(patches) < n_patches and tries < 200:
            tries += 1
            idx = rng.integers(0, N, size=4000)
            rys = rng.integers(0, Hp - kh + 1, size=4000)
            rxs = rng.integers(0, Wp - kw + 1, size=4000)
            for i, ry, rx in zip(idx, rys, rxs):
                p = x_p[i, :, ry : ry + kh, rx : rx + kw].ravel()
                st = float(p.std())
                if st > min_std:
                    patches.append(((p - float(p.mean())) / (st + 1e-4)).astype(np.float32))
        P_arr = np.array(patches[:n_patches], dtype=np.float32)
        cent = P_arr[rng.choice(len(P_arr), C_out, replace=False)].copy()
        for _ in range(n_iters):
            lbl = np.argmax(P_arr @ cent.T, axis=1)
            for c in range(C_out):
                m = lbl == c
                if m.any():
                    v = P_arr[m].mean(axis=0)
                    cent[c] = (v - float(v.mean())) / (float(v.std()) + 1e-4)

        pn_ratio = self.tech.kp_n / max(self.tech.kp_p, 1e-12)
        l_syn = min(self.tech.l_max * 0.50, max(self.tech.l_min * 3.5, self.tech.l_min))
        # Planar high-Vth PDKs (SKY130, FreePDK45) experience much stronger FS(FNSP)@-20C NMOS skew
        # than 7nm FinFET (ASAP7): use a longer, gentler pull-down bias L and active PMOS balancing bias
        # so Layer-2 never clips to 0V on extreme FS@-20C@0.9V corners!
        is_planar = (self.tech.vth_n0 >= 0.35)
        l_bn = min(self.tech.l_max * 0.45, max(self.tech.l_min * (2.3 if is_planar else 1.3), self.tech.l_min))
        sp = 2 * dl.fan_in + 2
        self.active[dl.xbar_param_off : dl.xbar_param_off + C_out * sp] = 0

        # Calibrated balanced top-K signed PMOS(+)/NMOS(-) + short-channel ReLU pull-down bias!
        k_pos = max(6, min(10, int(round(dl.fan_in * 0.056))))
        k_neg = max(10, min(20, int(round(dl.fan_in * 0.111))))
        for co in range(C_out):
            base = dl.xbar_param_off + co * sp
            cvec = cent[co]
            for f in np.argsort(cvec)[-k_pos:]:
                v = float(cvec[f])
                if v > 0.15:
                    m = base + 2 * int(f)
                    self.active[m] = 1
                    w_p = np.clip(self.tech.w_min * pn_ratio * (1.0 + 0.9 * min(v, 2.5)), self.tech.w_min, self.tech.w_max * 0.45)
                    self.log_w[m] = np.float32(np.log(w_p))
                    self.log_l[m] = np.float32(np.log(l_syn))
            for f in np.argsort(cvec)[:k_neg]:
                v = float(cvec[f])
                if v < -0.10:
                    m = base + 2 * int(f) + 1
                    self.active[m] = 1
                    w_n = np.clip(self.tech.w_min * (1.0 + 1.4 * min(-v, 2.5)), self.tech.w_min, self.tech.w_max * 0.45)
                    self.log_w[m] = np.float32(np.log(w_n))
                    self.log_l[m] = np.float32(np.log(l_syn))
            # Crisp Analog ReLU pull-down bias (corner-balanced on planar PDKs so FS@-20C never clips to 0V!)
            bp, bn = base + 2 * dl.fan_in, base + 2 * dl.fan_in + 1
            self.active[bp] = 1
            self.active[bn] = 1
            if is_planar:
                self.log_w[bp] = np.float32(np.log(min(self.tech.w_max * 0.40, self.tech.w_min * pn_ratio * 1.25)))
                self.log_l[bp] = np.float32(np.log(min(self.tech.l_max * 0.80, l_syn * 1.6)))
                w_bn = np.clip(self.tech.w_min * (0.65 * k_pos + 0.6), self.tech.w_min * 2.2, self.tech.w_max * 0.70)
            else:
                self.log_w[bp] = np.float32(np.log(self.tech.w_min * 1.05))
                self.log_l[bp] = np.float32(np.log(min(self.tech.l_max * 0.9, l_syn * 3.0)))
                w_bn = np.clip(self.tech.w_min * (0.85 * k_pos + 0.8), self.tech.w_min * 3.0, self.tech.w_max * 0.85)
            self.log_w[bn] = np.float32(np.log(w_bn))
            self.log_l[bn] = np.float32(np.log(l_bn))

        np.clip(self.log_w, np.log(self.tech.w_min), np.log(self.tech.w_max), out=self.log_w)
        np.clip(self.log_l, np.log(self.tech.l_min), np.log(self.tech.l_max), out=self.log_l)
        self.refresh_wire_parasitics()

    def apply_readout_weights(self, W_feat_cls: np.ndarray, b_cls: np.ndarray, keep_frac: float = 0.65) -> None:
        """Map forward-only target readout weights (D_feat, C_out) directly onto signed Layer-last MOSFET (W, L)!"""
        dl = self.descs[-1]
        D, C = W_feat_cls.shape
        assert D == dl.fan_in and C == dl.c_out
        sp = 2 * dl.fan_in + 2
        pn_ratio = self.tech.kp_n / max(self.tech.kp_p, 1e-12)
        # Full 100:1 physical conductance range G = W/L across foundry bounds (zero bias-shunt squashing!)
        l_lo = max(self.tech.l_min * 1.2, self.tech.l_min)
        l_hi = self.tech.l_max
        w_n_lo = self.tech.w_min
        w_n_hi = min(self.tech.w_max * 0.60, self.tech.w_min * 24.0)
        g_n_min = w_n_lo / l_hi
        g_n_max = w_n_hi / l_lo

        abs_w = np.abs(W_feat_cls)
        thr = float(np.quantile(abs_w, max(0.0, 1.0 - keep_frac))) if keep_frac < 0.999 else 0.0
        w_scale = float(np.quantile(abs_w, 0.995)) + 1e-6

        self.active[dl.xbar_param_off : dl.xbar_param_off + C * sp] = 0
        for co in range(C):
            base = dl.xbar_param_off + co * sp
            for f in range(D):
                val = float(W_feat_cls[f, co])
                av = abs(val)
                if av < thr or av < 1e-6:
                    continue
                frac = min(1.0, av / w_scale)
                g_target = g_n_min + (frac ** 1.15) * (g_n_max - g_n_min)
                if val > 0.0:
                    m = base + 2 * f
                    self.active[m] = 1
                    g_p = g_target * pn_ratio
                    w_try = min(self.tech.w_max * 0.80, max(self.tech.w_min, math.sqrt(g_p * l_lo * w_n_hi * pn_ratio)))
                    l_try = np.clip(w_try / max(g_p, 1e-6), self.tech.l_min, self.tech.l_max)
                    w_try = np.clip(g_p * l_try, self.tech.w_min, self.tech.w_max * 0.85)
                    self.log_w[m] = np.float32(np.log(w_try))
                    self.log_l[m] = np.float32(np.log(l_try))
                else:
                    m = base + 2 * f + 1
                    self.active[m] = 1
                    w_try = min(self.tech.w_max * 0.60, max(self.tech.w_min, math.sqrt(g_target * l_lo * w_n_hi)))
                    l_try = np.clip(w_try / max(g_target, 1e-6), self.tech.l_min, self.tech.l_max)
                    w_try = np.clip(g_target * l_try, self.tech.w_min, self.tech.w_max * 0.70)
                    self.log_w[m] = np.float32(np.log(w_try))
                    self.log_l[m] = np.float32(np.log(l_try))
            # Lightweight signed bias pair (encodes b_cls[co] cleanly WITHOUT shunting the KCL output node!)
            bp, bn = base + 2 * D, base + 2 * D + 1
            self.active[bp] = 1
            self.active[bn] = 1
            b_norm = float(b_cls[co]) / (w_scale + 1e-6)
            g_b_pos = g_n_min + min(1.0, max(0.0, b_norm)) * 0.6 * (g_n_max - g_n_min)
            g_b_neg = g_n_min + min(1.0, max(0.0, -b_norm)) * 0.6 * (g_n_max - g_n_min)
            # PMOS bias
            gp_b = g_b_pos * pn_ratio
            lp_b = np.clip(math.sqrt(self.tech.w_min * self.tech.l_max / max(gp_b, 1e-6)), self.tech.l_min, self.tech.l_max)
            wp_b = np.clip(gp_b * lp_b, self.tech.w_min, self.tech.w_max * 0.8)
            self.log_w[bp] = np.float32(np.log(wp_b))
            self.log_l[bp] = np.float32(np.log(lp_b))
            # NMOS bias
            ln_b = np.clip(math.sqrt(self.tech.w_min * self.tech.l_max / max(g_b_neg, 1e-6)), self.tech.l_min, self.tech.l_max)
            wn_b = np.clip(g_b_neg * ln_b, self.tech.w_min, self.tech.w_max * 0.6)
            self.log_w[bn] = np.float32(np.log(wn_b))
            self.log_l[bn] = np.float32(np.log(ln_b))

        np.clip(self.log_w, np.log(self.tech.w_min), np.log(self.tech.w_max), out=self.log_w)
        np.clip(self.log_l, np.log(self.tech.l_min), np.log(self.tech.l_max), out=self.log_l)
        self.refresh_wire_parasitics()

    def init_sparse_layers(self, keep_frac: float, rng: np.random.Generator, min_syn_to_sparsify: int = 3000) -> None:
        """Initialize large dense/conv layers sparsely (Dynamic Sparse Training start)."""
        if keep_frac >= 0.999:
            return
        for d in self.descs:
            is_pool = (d.groups == d.c_in) and (d.groups > 1)
            if is_pool:
                continue
            n_units = (d.c_out * d.h_out * d.w_out) if d.untiled else d.c_out
            n_syn = n_units * (2 * d.fan_in)
            if n_syn < min_syn_to_sparsify:
                continue
            stride_p = 2 * d.fan_in + 2
            for u in range(n_units):
                base = d.xbar_param_off + u * stride_p
                k_u = max(16, int(round(2 * d.fan_in * keep_frac)))
                perm = rng.permutation(2 * d.fan_in)
                self.active[base : base + 2 * d.fan_in] = 0
                self.active[base + perm[:k_u]] = 1

    def dynamic_prune_and_regrow(
        self,
        regrow_frac: float,
        rng: np.random.Generator,
        min_syn_to_regrow: int = 3000,
    ) -> np.ndarray:
        """SET-style Dynamic Sparse Training: prune weakest active synapses and regrow fresh ones."""
        w = np.exp(self.log_w.astype(np.float64))
        l = np.exp(self.log_l.astype(np.float64))
        regrown: list[int] = []
        for d in self.descs:
            is_pool = (d.groups == d.c_in) and (d.groups > 1)
            if is_pool:
                continue
            n_units = (d.c_out * d.h_out * d.w_out) if d.untiled else d.c_out
            n_syn = n_units * (2 * d.fan_in)
            if n_syn < min_syn_to_regrow:
                continue
            stride_p = 2 * d.fan_in + 2
            act_ids, act_scores, dead_ids = [], [], []
            for u in range(n_units):
                base = d.xbar_param_off + u * stride_p
                for j in range(2 * d.fan_in):
                    m = base + j
                    if self.active[m]:
                        kp = self.tech.kp_p if (j % 2 == 0) else self.tech.kp_n
                        act_ids.append(m)
                        act_scores.append(kp * (w[m] / l[m]))
                    else:
                        dead_ids.append(m)
            n_swap = min(len(dead_ids), int(round(len(act_ids) * regrow_frac)))
            if n_swap <= 0:
                continue
            order = np.argsort(act_scores)
            for idx in order[:n_swap]:
                self.active[act_ids[int(idx)]] = 0
            chosen = rng.choice(dead_ids, size=n_swap, replace=False)
            for m in chosen:
                m_i = int(m)
                self.active[m_i] = 1
                is_p = ((m_i - d.xbar_param_off) % stride_p) % 2 == 0
                pn_r = self.tech.kp_n / max(self.tech.kp_p, 1e-12)
                wn_r = self.tech.w_min * 1.5
                wp_r = min(self.tech.w_max * 0.4, wn_r * pn_r)
                ls_r = min(self.tech.l_max * 0.6, self.tech.l_min * 5.0)
                self.log_w[m_i] = np.float32(np.log(wp_r if is_p else wn_r) + rng.normal(0.0, 0.12))
                self.log_l[m_i] = np.float32(np.log(ls_r) + rng.normal(0.0, 0.10))
                regrown.append(m_i)
        np.clip(self.log_w, np.log(self.tech.w_min), np.log(self.tech.w_max), out=self.log_w)
        np.clip(self.log_l, np.log(self.tech.l_min), np.log(self.tech.l_max), out=self.log_l)
        return np.array(regrown, dtype=np.int32)

    def untile_conv_layers(
        self,
        layer_indices: list[int] | None = None,
        untile_invs: bool = False,
    ) -> CudaConvNet:
        """HYBRID MODE: Relax shared Conv weight constraints (and optionally per-channel inverters)
        into independent per-spatial-tile MOSFET masks!

        Produces an EXACT bit-for-bit identical analog circuit (0.00e+00 CE difference) before
        lossless dead-border pruning & per-tile mask fine-tuning!
        """
        new_descs: list[_ConvLayerDesc] = []
        new_act_chunks: list[np.ndarray] = []
        new_lw_chunks: list[np.ndarray] = []
        new_ll_chunks: list[np.ndarray] = []
        param_off = 0

        for li, d in enumerate(self.descs):
            can_untile = (d.h_out * d.w_out > 1) and (d.untiled == 0)
            do_untile = can_untile and (layer_indices is None or li in layer_indices)

            # Copy or untile inverter params
            inv_off = param_off
            do_untile_inv = untile_invs and (d.inv_per_channel == 1) and (d.h_in * d.w_in > 1)
            if do_untile_inv:
                hw_in = d.h_in * d.w_in
                for ci in range(d.c_in):
                    src_i = slice(d.inv_param_off + 2 * ci, d.inv_param_off + 2 * (ci + 1))
                    new_act_chunks.append(np.tile(self.active[src_i], hw_in))
                    new_lw_chunks.append(np.tile(self.log_w[src_i], hw_in))
                    new_ll_chunks.append(np.tile(self.log_l[src_i], hw_in))
                param_off += 2 * d.c_in * hw_in
                inv_pc_flag = 0
            else:
                n_inv = 2 * d.c_in if d.inv_per_channel else (2 * d.c_in * d.h_in * d.w_in)
                new_act_chunks.append(self.active[d.inv_param_off : d.inv_param_off + n_inv].copy())
                new_lw_chunks.append(self.log_w[d.inv_param_off : d.inv_param_off + n_inv].copy())
                new_ll_chunks.append(self.log_l[d.inv_param_off : d.inv_param_off + n_inv].copy())
                param_off += n_inv
                inv_pc_flag = d.inv_per_channel

            stride_p = 2 * d.fan_in + 2
            xb_off = param_off
            if do_untile:
                hw = d.h_out * d.w_out
                for co in range(d.c_out):
                    src = slice(d.xbar_param_off + co * stride_p, d.xbar_param_off + (co + 1) * stride_p)
                    new_act_chunks.append(np.tile(self.active[src], hw))
                    new_lw_chunks.append(np.tile(self.log_w[src], hw))
                    new_ll_chunks.append(np.tile(self.log_l[src], hw))
                param_off += d.c_out * hw * stride_p
                untiled_flag = 1
            else:
                n_u = (d.c_out * d.h_out * d.w_out) if d.untiled else d.c_out
                src = slice(d.xbar_param_off, d.xbar_param_off + n_u * stride_p)
                new_act_chunks.append(self.active[src].copy())
                new_lw_chunks.append(self.log_w[src].copy())
                new_ll_chunks.append(self.log_l[src].copy())
                param_off += n_u * stride_p
                untiled_flag = d.untiled

            sk_off_new = 0
            if d.skip_fan_in > 0:
                sk_off_new = param_off
                n_sk = d.c_out * (2 * d.skip_fan_in)
                new_act_chunks.append(self.active[d.skip_param_off : d.skip_param_off + n_sk].copy())
                new_lw_chunks.append(self.log_w[d.skip_param_off : d.skip_param_off + n_sk].copy())
                new_ll_chunks.append(self.log_l[d.skip_param_off : d.skip_param_off + n_sk].copy())
                param_off += n_sk

            new_descs.append(
                _ConvLayerDesc(
                    c_in=d.c_in, h_in=d.h_in, w_in=d.w_in,
                    c_out=d.c_out, h_out=d.h_out, w_out=d.w_out,
                    kh=d.kh, kw=d.kw, stride=d.stride, pad=d.pad, groups=d.groups,
                    inv_param_off=inv_off, inv_per_channel=inv_pc_flag,
                    xbar_param_off=xb_off, fan_in=d.fan_in, untiled=untiled_flag,
                    skip_fan_in=d.skip_fan_in, skip_param_off=sk_off_new,
                    stub_um=d.stub_um, inv_wire_um=d.inv_wire_um, out_wire_um=d.out_wire_um,
                    inv_load_cap=d.inv_load_cap, out_load_cap=d.out_load_cap,
                )
            )

        out = CudaConvNet(
            name=f"{self.name}_untiled",
            in_shape=self.in_shape,
            specs=list(self.specs),
            descs=new_descs,
            active=np.concatenate(new_act_chunks).astype(np.uint8),
            log_w=np.concatenate(new_lw_chunks).astype(np.float32),
            log_l=np.concatenate(new_ll_chunks).astype(np.float32),
            tech=self.tech,
            dev_pitch_um=self.dev_pitch_um,
        )
        out.refresh_wire_parasitics()
        return out

    def prune_dead_spatial_border(
        self,
        x_train: np.ndarray | None = None,
        ink_q995_thresh: float = 0.01,
    ) -> dict[str, int]:
        """HYBRID MODE: Exact dead-fanout + dead-input-border spatial MOSFET & inverter deletion!

        1. Backward lossless fanout sweep (last layer -> Layer 0): any spatial inverter or untiled
           spatial neuron with ZERO active downstream synapses reading it is physically deleted
           from silicon (active=0 -> 0.00e+00 exact CE diff, 0 power, 0 area, 0 delay!).
        2. Optional dead-pixel border sweep on MNIST: any input pixel that is dark (< ink_q995_thresh
           at 99.5th percentile across x_train) has its untiled Layer-0 synapses + spatial inverter
           pruned (and any resulting zero-synapse Layer-0 border neurons deleted).
        """
        stats = {"pruned_invs": 0, "pruned_neurons": 0, "pruned_syn": 0}
        # Pass 1: Backward lossless fanout sweep (from final layer down to Layer 0)
        for li in range(len(self.descs) - 1, -1, -1):
            d = self.descs[li]
            n_in = d.c_in * d.h_in * d.w_in
            fanout = np.zeros(n_in, dtype=np.int32)
            c_per_grp_in = d.c_in // d.groups
            c_per_grp_out = d.c_out // d.groups
            kh_kw = d.kh * d.kw
            hw_in = d.h_in * d.w_in
            hw_out = d.h_out * d.w_out
            stride_p = 2 * d.fan_in + 2

            for out_idx in range(d.c_out * hw_out):
                co = out_idx // hw_out
                rem = out_idx % hw_out
                oy, ox = rem // d.w_out, rem % d.w_out
                grp = co // c_per_grp_out
                ci_start = grp * c_per_grp_in
                base = d.xbar_param_off + (out_idx if d.untiled else co) * stride_p
                # Fast check: any active synapses at all on this unit?
                act_u = self.active[base : base + 2 * d.fan_in]
                if not act_u.any():
                    continue
                for f in range(d.fan_in):
                    if act_u[2 * f] or act_u[2 * f + 1]:
                        ci_rel = f // kh_kw
                        k_rem = f % kh_kw
                        iy = oy * d.stride - d.pad + (k_rem // d.kw)
                        ix = ox * d.stride - d.pad + (k_rem % d.kw)
                        if 0 <= iy < d.h_in and 0 <= ix < d.w_in:
                            fanout[(ci_start + ci_rel) * hw_in + iy * d.w_in + ix] += 1

            # Delete dead spatial inverters in layer `li` if untiled (`inv_per_channel == 0`)
            if d.inv_per_channel == 0:
                for i in range(n_in):
                    if fanout[i] == 0:
                        ip = d.inv_param_off + 2 * i
                        if self.active[ip] or self.active[ip + 1]:
                            self.active[ip] = 0
                            self.active[ip + 1] = 0
                            stats["pruned_invs"] += 1

            # Delete dead spatial neurons in PREVIOUS layer `li - 1` if untiled!
            if li > 0 and self.descs[li - 1].untiled == 1:
                dp = self.descs[li - 1]
                sp_p = 2 * dp.fan_in + 2
                for i in range(n_in):
                    if fanout[i] == 0:
                        base_p = dp.xbar_param_off + i * sp_p
                        n_was = int(self.active[base_p : base_p + sp_p].sum())
                        if n_was > 0:
                            self.active[base_p : base_p + sp_p] = 0
                            stats["pruned_neurons"] += 1
                            stats["pruned_syn"] += n_was

        # Pass 2: Optional MNIST dead-pixel outer border pruning on untiled Layer 0
        if x_train is not None and self.descs[0].untiled == 1 and ink_q995_thresh > 0.0:
            d0 = self.descs[0]
            q995 = np.quantile(x_train[:10000], 0.995, axis=0)
            dead_px = q995 < ink_q995_thresh  # (784,) bool
            sp0 = 2 * d0.fan_in + 2
            hw0 = d0.h_out * d0.w_out
            for out_idx in range(d0.c_out * hw0):
                rem = out_idx % hw0
                oy, ox = rem // d0.w_out, rem % d0.w_out
                base = d0.xbar_param_off + out_idx * sp0
                if not self.active[base : base + sp0].any():
                    continue
                for f in range(d0.fan_in):
                    iy = oy * d0.stride - d0.pad + (f // d0.kw)
                    ix = ox * d0.stride - d0.pad + (f % d0.kw)
                    if 0 <= iy < d0.h_in and 0 <= ix < d0.w_in and dead_px[iy * d0.w_in + ix]:
                        if self.active[base + 2 * f]:
                            self.active[base + 2 * f] = 0
                            stats["pruned_syn"] += 1
                        if self.active[base + 2 * f + 1]:
                            self.active[base + 2 * f + 1] = 0
                            stats["pruned_syn"] += 1
                # If NO live input pixels remain in this neuron's receptive field, delete the whole border neuron!
                if not self.active[base : base + 2 * d0.fan_in].any():
                    n_was = int(self.active[base : base + sp0].sum())
                    if n_was > 0:
                        self.active[base : base + sp0] = 0
                        stats["pruned_neurons"] += 1
                        stats["pruned_syn"] += n_was
            if d0.inv_per_channel == 0:
                for i in range(len(dead_px)):
                    if dead_px[i]:
                        ip = d0.inv_param_off + 2 * i
                        if self.active[ip] or self.active[ip + 1]:
                            self.active[ip] = 0
                            self.active[ip + 1] = 0
                            stats["pruned_invs"] += 1

        self.refresh_wire_parasitics()
        return stats

    def build_hidden_bias_inv_mask(self) -> np.ndarray:
        """Return uint8 ES mask selecting ONLY hidden-layer inverters, hidden-layer (bp, bn) ReLU biases,
        and depthwise Pool synapses (~400-1,500 params) for ultra-high-SNR PVT corner hardening!"""
        mask = np.zeros(len(self.active), dtype=np.uint8)
        for li in range(len(self.descs) - 1):
            d = self.descs[li]
            n_inv = (2 * d.c_in) if d.inv_per_channel else (2 * d.c_in * d.h_in * d.w_in)
            mask[d.inv_param_off : d.inv_param_off + n_inv] = 1
            sp = 2 * d.fan_in + 2
            n_u = (d.c_out * d.h_out * d.w_out) if d.untiled else d.c_out
            is_pool = (d.groups == d.c_in) and (d.c_out == d.c_in) and (d.groups > 1)
            for u in range(n_u):
                base = d.xbar_param_off + u * sp
                if is_pool:
                    mask[base : base + sp] = 1
                else:
                    mask[base + 2 * d.fan_in] = 1
                    mask[base + 2 * d.fan_in + 1] = 1
        # Also include final-layer input inverters (they buffer Pool2 -> Readout!)
        dl = self.descs[-1]
        n_inv_l = (2 * dl.c_in) if dl.inv_per_channel else (2 * dl.c_in * dl.h_in * dl.w_in)
        mask[dl.inv_param_off : dl.inv_param_off + n_inv_l] = 1
        return mask & self.active


class CudaConvRunner:
    def __init__(self, net: CudaConvNet):
        self.net = net
        self.lib = _get_lib()
        self.gtech = _to_conv_gputech(net.tech)
        self.total_wire_um = net.refresh_wire_parasitics()
        desc_arr = (_ConvLayerDesc * len(net.descs))(*net.descs)
        self.handle = self.lib.cuda_conv_create(
            len(net.descs), desc_arr, len(net.active),
            _pu8(net.active), _pf32(net.log_w), _pf32(net.log_l),
        )

    def sync_to_gpu(self, reset_adam: bool = False) -> None:
        self.total_wire_um = self.net.refresh_wire_parasitics()
        desc_arr = (_ConvLayerDesc * len(self.net.descs))(*self.net.descs)
        self.lib.cuda_conv_sync_to_gpu(
            self.handle, desc_arr, _pu8(self.net.active),
            _pf32(self.net.log_w), _pf32(self.net.log_l),
            1 if reset_adam else 0,
        )

    def sync_from_gpu(self) -> None:
        self.lib.cuda_conv_download_wl(self.handle, _pf32(self.net.log_w), _pf32(self.net.log_l))

    def set_es_mask(self, mask: np.ndarray | None) -> None:
        if mask is None:
            self.lib.cuda_conv_set_es_mask(self.handle, ctypes.POINTER(ctypes.c_uint8)())
        else:
            m = np.ascontiguousarray(mask, dtype=np.uint8)
            assert len(m) == len(self.net.active)
            self.lib.cuda_conv_set_es_mask(self.handle, _pu8(m))

    def set_residual_base(self, base_v_bc: np.ndarray | None, res_beta: float = 0.0) -> None:
        if base_v_bc is None or res_beta <= 0.0:
            if hasattr(self.lib, "cuda_conv_set_residual_base"):
                self.lib.cuda_conv_set_residual_base(self.handle, ctypes.POINTER(ctypes.c_float)(), 0, ctypes.c_float(0.0))
        else:
            arr = np.ascontiguousarray(base_v_bc, dtype=np.float32)
            self.lib.cuda_conv_set_residual_base(self.handle, _pf32(arr), arr.size, ctypes.c_float(float(res_beta)))

    def eval_batch(
        self,
        x_norm: np.ndarray,
        y_true: np.ndarray,
        pvt: PVTSample,
        n_pert_pairs: int = 0,
        es_sigma: float = 0.0,
        es_seed: int = 0,
        pvt_seed: int = 0,
        pvt_scale: float = 1.0,
        use_wires: bool = True,
        logit_scale: float = 4.5,
        perturb_range: tuple[int, int] | None = None,
    ) -> dict[str, np.ndarray]:
        P = 1 + 2 * n_pert_pairs
        K = pvt.n_corners
        B = len(y_true)
        p_start, p_end = (0, len(self.net.active)) if perturb_range is None else perturb_range
        x_volts = np.ascontiguousarray((x_norm[None, :, :] * pvt.vdd[:, None, None]).astype(np.float32))
        y_i64 = np.ascontiguousarray(y_true, dtype=np.int64)
        vdd = np.ascontiguousarray(pvt.vdd, dtype=np.float32)
        ut = np.ascontiguousarray(pvt.ut, dtype=np.float32)
        tk, dgn, dgp, bgn, bgp = _prepare_pvt_for_lut_bank(self.lib, self.net.tech, pvt)
        rw = np.ascontiguousarray(pvt.rho_wire if pvt.rho_wire is not None else np.ones(K), dtype=np.float32)
        cw = np.ascontiguousarray(pvt.cap_wire_mult if pvt.cap_wire_mult is not None else np.ones(K), dtype=np.float32)

        ce = np.empty(P, dtype=np.float32)
        std = np.empty(P, dtype=np.float32)
        acc = np.empty(P, dtype=np.float32)
        wacc = np.empty(P, dtype=np.float32)
        conv = np.empty(P, dtype=np.float32)
        en = np.empty(P, dtype=np.float32)
        pw = np.empty(P, dtype=np.float32)
        dl = np.empty(P, dtype=np.float32)

        self.lib.cuda_conv_eval(
            self.handle, P, K, B, _pf32(x_volts), _pi64(y_i64),
            _pf32(tk), _pf32(vdd), _pf32(ut),
            _pf32(dgn), _pf32(dgp), _pf32(bgn), _pf32(bgp), _pf32(rw), _pf32(cw),
            1 if use_wires else 0, float(es_sigma), int(es_seed) & 0xFFFFFFFF,
            int(p_start), int(p_end),
            int(pvt_seed) & 0xFFFFFFFF, float(pvt_scale),
            ctypes.byref(self.gtech), float(logit_scale),
            _pf32(ce), _pf32(std), _pf32(acc), _pf32(wacc),
            _pf32(conv), _pf32(en), _pf32(pw), _pf32(dl),
        )
        ir_vdd_mv = ctypes.c_float(0.0)
        ir_vss_mv = ctypes.c_float(0.0)
        if hasattr(self.lib, "cuda_conv_get_ir_drop"):
            self.lib.cuda_conv_get_ir_drop(self.handle, ctypes.byref(ir_vdd_mv), ctypes.byref(ir_vss_mv))
        return {
            "ce": ce, "std_ce": std, "acc": acc, "worst_acc": wacc,
            "conv": conv, "energy_fJ": en, "power_uW": pw, "delay_ns": dl,
            "ir_vdd_mv": float(ir_vdd_mv.value),
            "ir_vss_mv": float(ir_vss_mv.value),
            "ir_drop_mv": float(ir_vdd_mv.value + ir_vss_mv.value),
        }

    def get_class_loss(self, P: int, C_out: int = 10) -> np.ndarray:
        out = np.empty((P, C_out), dtype=np.float32)
        self.lib.cuda_conv_get_class_loss(self.handle, _pf32(out))
        return out

    def extract_layer_features(
        self,
        stop_layer: int,
        x_norm: np.ndarray,
        pvt: PVTSample,
        pvt_seed: int = 0,
        pvt_scale: float = 1.0,
        use_wires: bool = True,
    ) -> np.ndarray:
        """Forward-only physical measurement of normalized analog voltages after `stop_layer` layers (zero backprop!)."""
        K = pvt.n_corners
        B = len(x_norm)
        dp = self.net.descs[stop_layer - 1]
        d_feat = dp.c_out * dp.h_out * dp.w_out
        x_volts = np.ascontiguousarray((x_norm[None, :, :] * pvt.vdd[:, None, None]).astype(np.float32))
        vdd = np.ascontiguousarray(pvt.vdd, dtype=np.float32)
        ut = np.ascontiguousarray(pvt.ut, dtype=np.float32)
        tk, dgn, dgp, bgn, bgp = _prepare_pvt_for_lut_bank(self.lib, self.net.tech, pvt)
        rw = np.ascontiguousarray(pvt.rho_wire if pvt.rho_wire is not None else np.ones(K), dtype=np.float32)
        cw = np.ascontiguousarray(pvt.cap_wire_mult if pvt.cap_wire_mult is not None else np.ones(K), dtype=np.float32)
        out = np.empty((K, B, d_feat), dtype=np.float32)
        self.lib.cuda_conv_extract_layer(
            self.handle, int(stop_layer), K, B, _pf32(x_volts),
            _pf32(tk), _pf32(vdd), _pf32(ut),
            _pf32(dgn), _pf32(dgp), _pf32(bgn), _pf32(bgp), _pf32(rw), _pf32(cw),
            1 if use_wires else 0, int(pvt_seed) & 0xFFFFFFFF, float(pvt_scale),
            ctypes.byref(self.gtech), _pf32(out),
        )
        return out / vdd[:, None, None]

    def extract_penultimate_features(
        self,
        x_norm: np.ndarray,
        pvt: PVTSample,
        pvt_seed: int = 0,
        pvt_scale: float = 1.0,
        use_wires: bool = True,
    ) -> np.ndarray:
        """Forward-only physical measurement of normalized penultimate voltages V_penult / Vdd (zero backprop!)."""
        return self.extract_layer_features(
            len(self.net.descs) - 1, x_norm, pvt,
            pvt_seed=pvt_seed, pvt_scale=pvt_scale, use_wires=use_wires,
        )

    def adam_es_step(
        self, diff_pairs: np.ndarray, es_sigma: float, es_seed: int,
        lr: float, beta1: float, beta2: float, step_t: int,
        perturb_range: tuple[int, int] | None = None,
    ) -> None:
        dp = np.ascontiguousarray(diff_pairs, dtype=np.float32)
        p_start, p_end = (0, len(self.net.active)) if perturb_range is None else perturb_range
        self.lib.cuda_conv_adam_step(
            self.handle, len(dp), _pf32(dp),
            float(es_sigma), int(es_seed) & 0xFFFFFFFF,
            int(p_start), int(p_end),
            float(lr), float(beta1), float(beta2), int(step_t),
            ctypes.byref(self.gtech),
        )

    def adam_es_step_per_class(
        self, diff_pairs_pc: np.ndarray, diff_pairs_global: np.ndarray,
        es_sigma: float, es_seed: int,
        lr: float, beta1: float, beta2: float, step_t: int,
        perturb_range: tuple[int, int] | None = None,
    ) -> None:
        dpc = np.ascontiguousarray(diff_pairs_pc, dtype=np.float32)
        dg = np.ascontiguousarray(diff_pairs_global, dtype=np.float32)
        n_pairs, c_out = dpc.shape
        p_start, p_end = (0, len(self.net.active)) if perturb_range is None else perturb_range
        self.lib.cuda_conv_adam_step_per_class(
            self.handle, int(n_pairs), int(c_out), _pf32(dpc), _pf32(dg),
            float(es_sigma), int(es_seed) & 0xFFFFFFFF,
            int(p_start), int(p_end),
            float(lr), float(beta1), float(beta2), int(step_t),
            ctypes.byref(self.gtech),
        )

    def reset_adam_subset(self, indices: np.ndarray) -> None:
        if len(indices) == 0:
            return
        idx_c = np.ascontiguousarray(indices, dtype=np.int32)
        self.lib.cuda_conv_reset_adam_subset(
            self.handle, len(idx_c), idx_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        )

    def close(self) -> None:
        if getattr(self, "handle", None):
            self.lib.cuda_conv_destroy(self.handle)
            self.handle = None

    def __enter__(self) -> CudaConvRunner:
        return self

    def __exit__(self, *args) -> None:
        self.close()
