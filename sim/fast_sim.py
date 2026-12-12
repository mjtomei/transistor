"""ctypes Python wrapper for the compiled C+OpenMP EKV + Wire-RC solver (`libekv.so`)."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import os
import numpy as np

from .ekv import ProcessTech, PVTSample
from .fabric import BlockedGenome, compute_wire_parasitics


class _CTech(ctypes.Structure):
    _fields_ = [
        ("vdd_nom", ctypes.c_double),
        ("vth_n0", ctypes.c_double),
        ("vth_p0", ctypes.c_double),
        ("kp_n", ctypes.c_double),
        ("kp_p", ctypes.c_double),
        ("n_slope_n", ctypes.c_double),
        ("n_slope_p", ctypes.c_double),
        ("lambda_n0", ctypes.c_double),
        ("lambda_p0", ctypes.c_double),
        ("alpha_vt_n", ctypes.c_double),
        ("alpha_vt_p", ctypes.c_double),
        ("mu_temp_exp", ctypes.c_double),
        ("pelgrom_avt_n", ctypes.c_double),
        ("pelgrom_avt_p", ctypes.c_double),
        ("pelgrom_abeta_n", ctypes.c_double),
        ("pelgrom_abeta_p", ctypes.c_double),
        ("gmin", ctypes.c_double),
        ("r_wire_ohm_per_um", ctypes.c_double),
        ("r_via_ohm", ctypes.c_double),
        ("alpha_metal_temp", ctypes.c_double),
        ("c_wire_f_per_um", ctypes.c_double),
        ("c_ox_f_per_um2", ctypes.c_double),
        ("c_j_f_per_um", ctypes.c_double),
        ("t_clk_s", ctypes.c_double),
        ("t_settle_cap_s", ctypes.c_double),
    ]


def _to_ctech(tech: ProcessTech) -> _CTech:
    return _CTech(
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
    )


_LIB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libekv.so")
_lib = ctypes.CDLL(_LIB_PATH)

_c_u8_p = ctypes.POINTER(ctypes.c_uint8)
_c_i32_p = ctypes.POINTER(ctypes.c_int32)
_c_i64_p = ctypes.POINTER(ctypes.c_int64)
_c_f64_p = ctypes.POINTER(ctypes.c_double)

_lib.solve_block_dc_c.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    _c_u8_p, _c_u8_p, _c_i32_p, _c_i32_p, _c_i32_p, _c_f64_p, _c_f64_p,
    _c_f64_p, _c_f64_p, _c_f64_p, _c_f64_p, _c_u8_p, ctypes.c_int,
    ctypes.c_int, ctypes.c_int,
    _c_f64_p,
    _c_f64_p, _c_f64_p, _c_f64_p,
    _c_f64_p, _c_f64_p, _c_f64_p, _c_f64_p,
    _c_f64_p, _c_f64_p, _c_f64_p, _c_f64_p,
    ctypes.POINTER(_CTech),
    ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double,
    _c_f64_p, _c_f64_p, _c_u8_p, _c_f64_p, _c_f64_p,
]
_lib.solve_block_dc_c.restype = None

_lib.eval_population_blocked_c.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    _c_i32_p, _c_i32_p, _c_i32_p, _c_i32_p, _c_i32_p,
    _c_i32_p, _c_i32_p, _c_i32_p, _c_i32_p,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    _c_i32_p, _c_u8_p, _c_u8_p, _c_i32_p, _c_i32_p, _c_i32_p,
    _c_f64_p, _c_f64_p, _c_f64_p, _c_f64_p, _c_f64_p, _c_f64_p,
    ctypes.c_int,
    ctypes.c_int, ctypes.c_int,
    _c_f64_p, _c_i64_p, ctypes.c_int,
    _c_f64_p, _c_f64_p, _c_f64_p,
    _c_f64_p, _c_f64_p, _c_f64_p, _c_f64_p,
    _c_f64_p, _c_f64_p, _c_f64_p, _c_f64_p,
    ctypes.POINTER(_CTech),
    ctypes.c_double, ctypes.c_int,
    _c_f64_p, _c_f64_p, _c_f64_p, _c_f64_p, _c_f64_p, _c_f64_p, _c_f64_p, _c_f64_p,
    _c_f64_p,
]
_lib.eval_population_blocked_c.restype = None


def _ptr_f64(arr: np.ndarray) -> _c_f64_p:
    return arr.ctypes.data_as(_c_f64_p)


def _ptr_i32(arr: np.ndarray) -> _c_i32_p:
    return arr.ctypes.data_as(_c_i32_p)


def _ptr_i64(arr: np.ndarray) -> _c_i64_p:
    return arr.ctypes.data_as(_c_i64_p)


def _ptr_u8(arr: np.ndarray) -> _c_u8_p:
    return arr.ctypes.data_as(_c_u8_p)


@dataclass
class PopEvalResult:
    """Vectorized OpenMP evaluation metrics for a population of P circuits."""

    mean_bce: np.ndarray     # (P,)
    std_bce: np.ndarray      # (P,)
    acc: np.ndarray          # (P,)
    worst_acc: np.ndarray    # (P,)
    conv_rate: np.ndarray    # (P,)
    energy_fJ: np.ndarray    # (P,) total energy per inference (E_dyn + P_stat * T_settle) in fJ
    power_uW: np.ndarray     # (P,) static power in uW
    delay_ns: np.ndarray     # (P,) Elmore RC settling delay in ns
    wire_um: np.ndarray      # (P,) total routed signal wirelength in um
    area_um2: np.ndarray     # (P,) active silicon gate area (sum W*L) in um^2
    n_active: np.ndarray     # (P,) active MOSFET count
    ovr_loss: np.ndarray     # (P, chip_n_out) per-class balanced OVR BCE (0.693 = random)


def eval_population_fast(
    genomes: list[BlockedGenome],
    x_in: np.ndarray,
    y_true: np.ndarray,
    pvt: PVTSample,
    tech: ProcessTech = ProcessTech(),
    use_wires: bool = True,
    ratiometric_inputs: bool = True,
    logit_scale: float = 8.0,
    max_iters: int = 40,
) -> PopEvalResult:
    """Evaluate P BlockedGenomes sharing the same FabricLayout in parallel via C+OpenMP."""
    P = len(genomes)
    assert P > 0
    lay = genomes[0].layout

    x_in = np.ascontiguousarray(x_in, dtype=np.float64)
    y_true = np.ascontiguousarray(y_true, dtype=np.int64)
    B = int(x_in.shape[0])
    K = pvt.n_corners

    all_in_src = np.empty((P, lay.total_in_ports), dtype=np.int32)
    all_active = np.empty((P, lay.total_devs), dtype=np.uint8)
    all_is_pmos = np.empty((P, lay.total_devs), dtype=np.uint8)
    all_g = np.empty((P, lay.total_devs), dtype=np.int32)
    all_d = np.empty((P, lay.total_devs), dtype=np.int32)
    all_s = np.empty((P, lay.total_devs), dtype=np.int32)
    all_w = np.empty((P, lay.total_devs), dtype=np.float64)
    all_l = np.empty((P, lay.total_devs), dtype=np.float64)
    all_ld = np.empty((P, lay.total_devs), dtype=np.float64)
    all_ls = np.empty((P, lay.total_devs), dtype=np.float64)
    all_hpwl = np.empty((P, lay.total_nodes), dtype=np.float64)
    all_ecap = np.empty((P, lay.total_nodes), dtype=np.float64)

    wire_um = np.empty(P, dtype=np.float64)
    area_um2 = np.empty(P, dtype=np.float64)
    n_active = np.empty(P, dtype=np.int32)

    for p, g in enumerate(genomes):
        all_in_src[p] = g.in_src
        all_active[p] = g.active
        all_is_pmos[p] = g.is_pmos
        all_g[p] = g.g
        all_d[p] = g.d
        all_s[p] = g.s
        all_w[p] = np.exp(g.log_w)
        all_l[p] = np.exp(g.log_l)
        if use_wires:
            ld, ls, hpwl, ecap, wlen = compute_wire_parasitics(g, tech=tech)
            all_ld[p] = ld
            all_ls[p] = ls
            all_hpwl[p] = hpwl
            all_ecap[p] = ecap
            wire_um[p] = wlen
        else:
            all_ld[p].fill(0.0)
            all_ls[p].fill(0.0)
            all_hpwl[p].fill(0.0)
            all_ecap[p].fill(0.0)
            wire_um[p] = 0.0
        area_um2[p] = g.active_area_um2
        n_active[p] = g.n_active

    temp_k = np.ascontiguousarray(pvt.temp_k, dtype=np.float64)
    vdd_k = np.ascontiguousarray(pvt.vdd, dtype=np.float64)
    ut_k = np.ascontiguousarray(pvt.ut, dtype=np.float64)
    dvth_gn = np.ascontiguousarray(pvt.dvth_global_n, dtype=np.float64)
    dvth_gp = np.ascontiguousarray(pvt.dvth_global_p, dtype=np.float64)
    dbeta_gn = np.ascontiguousarray(pvt.dbeta_global_n, dtype=np.float64)
    dbeta_gp = np.ascontiguousarray(pvt.dbeta_global_p, dtype=np.float64)
    rho_wire = np.ascontiguousarray(
        pvt.rho_wire if pvt.rho_wire is not None else np.ones(K), dtype=np.float64
    )
    cap_wire = np.ascontiguousarray(
        pvt.cap_wire_mult if pvt.cap_wire_mult is not None else np.ones(K), dtype=np.float64
    )
    z_vth = np.ascontiguousarray(pvt.z_vth_local[:, : lay.total_devs], dtype=np.float64)
    z_beta = np.ascontiguousarray(pvt.z_beta_local[:, : lay.total_devs], dtype=np.float64)

    out_mean_bce = np.empty(P, dtype=np.float64)
    out_std_bce = np.empty(P, dtype=np.float64)
    out_acc = np.empty(P, dtype=np.float64)
    out_worst_acc = np.empty(P, dtype=np.float64)
    out_conv_rate = np.empty(P, dtype=np.float64)
    out_energy_fJ = np.empty(P, dtype=np.float64)
    out_power_uW = np.empty(P, dtype=np.float64)
    out_delay_ns = np.empty(P, dtype=np.float64)
    out_ovr_loss = np.full((P, lay.chip_n_out), np.log(2.0), dtype=np.float64)

    ctech = _to_ctech(tech)

    _lib.eval_population_blocked_c(
        P,
        lay.chip_n_in,
        lay.chip_n_out,
        lay.n_blocks,
        lay.n_layers,
        _ptr_i32(lay.block_layer),
        _ptr_i32(lay.block_n_in),
        _ptr_i32(lay.block_n_free),
        _ptr_i32(lay.block_n_out),
        _ptr_i32(lay.block_n_dev),
        _ptr_i32(lay.block_dev_off),
        _ptr_i32(lay.block_in_off),
        _ptr_i32(lay.block_node_off),
        _ptr_i32(lay.block_sig_off),
        lay.total_devs,
        lay.total_in_ports,
        lay.total_nodes,
        lay.total_sigs,
        _ptr_i32(all_in_src),
        _ptr_u8(all_active),
        _ptr_u8(all_is_pmos),
        _ptr_i32(all_g),
        _ptr_i32(all_d),
        _ptr_i32(all_s),
        _ptr_f64(all_w),
        _ptr_f64(all_l),
        _ptr_f64(all_ld),
        _ptr_f64(all_ls),
        _ptr_f64(all_hpwl),
        _ptr_f64(all_ecap),
        1 if use_wires else 0,
        K,
        B,
        _ptr_f64(x_in),
        _ptr_i64(y_true),
        1 if ratiometric_inputs else 0,
        _ptr_f64(temp_k),
        _ptr_f64(vdd_k),
        _ptr_f64(ut_k),
        _ptr_f64(dvth_gn),
        _ptr_f64(dvth_gp),
        _ptr_f64(dbeta_gn),
        _ptr_f64(dbeta_gp),
        _ptr_f64(rho_wire),
        _ptr_f64(cap_wire),
        _ptr_f64(z_vth),
        _ptr_f64(z_beta),
        ctypes.byref(ctech),
        float(logit_scale),
        int(max_iters),
        _ptr_f64(out_mean_bce),
        _ptr_f64(out_std_bce),
        _ptr_f64(out_acc),
        _ptr_f64(out_worst_acc),
        _ptr_f64(out_conv_rate),
        _ptr_f64(out_energy_fJ),
        _ptr_f64(out_power_uW),
        _ptr_f64(out_delay_ns),
        _ptr_f64(out_ovr_loss),
    )

    return PopEvalResult(
        mean_bce=out_mean_bce,
        std_bce=out_std_bce,
        acc=out_acc,
        worst_acc=out_worst_acc,
        conv_rate=out_conv_rate,
        energy_fJ=out_energy_fJ,
        power_uW=out_power_uW,
        delay_ns=out_delay_ns,
        wire_um=wire_um,
        area_um2=area_um2,
        n_active=n_active,
        ovr_loss=out_ovr_loss,
    )
