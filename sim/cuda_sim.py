"""Python ctypes wrapper for the RTX 3080 CUDA multi-layer transconductance CMOS solver (`libcuda_xbar.so`)."""

from __future__ import annotations

import ctypes
import math
import os
import time
from dataclasses import dataclass
from typing import Callable
import numpy as np

from .ekv import ProcessTech, PVTSample, sample_pvt


class _GpuTech(ctypes.Structure):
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
    ]


def _to_gputech(tech: ProcessTech) -> _GpuTech:
    return _GpuTech(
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
    )


_LIB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libcuda_xbar.so")
_lib = None


def _get_lib():
    global _lib
    if _lib is not None:
        return _lib
    lib = ctypes.CDLL(_LIB_PATH)
    c_u8_p = ctypes.POINTER(ctypes.c_uint8)
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_i64_p = ctypes.POINTER(ctypes.c_int64)
    c_f32_p = ctypes.POINTER(ctypes.c_float)

    lib.cuda_xbar_create.argtypes = [
        ctypes.c_int, c_i32_p, c_u8_p, c_f32_p, c_f32_p, c_f32_p,
        c_f32_p, c_f32_p, c_f32_p, c_f32_p,
    ]
    lib.cuda_xbar_create.restype = ctypes.c_void_p

    lib.cuda_xbar_update_mask_and_wires.argtypes = [
        ctypes.c_void_p, c_u8_p, c_f32_p, c_f32_p, c_f32_p,
        c_f32_p, c_f32_p, c_f32_p, c_f32_p, ctypes.c_int,
    ]
    lib.cuda_xbar_update_mask_and_wires.restype = None

    lib.cuda_xbar_download_wl.argtypes = [ctypes.c_void_p, c_f32_p, c_f32_p]
    lib.cuda_xbar_download_wl.restype = None

    lib.cuda_xbar_eval.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        c_f32_p, c_i64_p,
        c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p,
        ctypes.c_int, ctypes.c_float, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32, ctypes.c_float,
        ctypes.POINTER(_GpuTech), ctypes.c_float,
        c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p,
    ]
    lib.cuda_xbar_eval.restype = None

    lib.cuda_xbar_adam_step.argtypes = [
        ctypes.c_void_p, ctypes.c_int, c_f32_p, ctypes.c_float, ctypes.c_uint32, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.POINTER(_GpuTech),
    ]
    lib.cuda_xbar_adam_step.restype = None

    lib.cuda_xbar_reset_adam_subset.argtypes = [ctypes.c_void_p, c_u8_p]
    lib.cuda_xbar_reset_adam_subset.restype = None

    lib.cuda_xbar_destroy.argtypes = [ctypes.c_void_p]
    lib.cuda_xbar_destroy.restype = None
    _lib = lib
    return lib


def _pf32(a: np.ndarray):
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def _pi32(a: np.ndarray):
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))


def _pi64(a: np.ndarray):
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))


def _pu8(a: np.ndarray):
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))


@dataclass
class CudaXbarNet:
    """Multi-layer 1-node-per-neuron CMOS transconductance mask running on CUDA GPU."""

    dims: list[int]
    active: np.ndarray      # (total_devs,) uint8
    log_w: np.ndarray       # (total_devs,) float32
    log_l: np.ndarray       # (total_devs,) float32
    inv_dev_off: list[int]
    xbar_dev_off: list[int]
    tech: ProcessTech
    dev_pitch_um: float = 4.0

    @classmethod
    def create(
        cls,
        dims: list[int],
        rng: np.random.Generator,
        tech: ProcessTech = ProcessTech(),
        dev_pitch_um: float = 4.0,
    ) -> CudaXbarNet:
        assert len(dims) >= 2
        inv_off, xb_off = [], []
        off = 0
        for l in range(len(dims) - 1):
            inv_off.append(off)
            off += 2 * dims[l]
            xb_off.append(off)
            off += dims[l + 1] * (2 * dims[l] + 2)

        active = np.ones(off, dtype=np.uint8)
        log_w = np.zeros(off, dtype=np.float32)
        log_l = np.zeros(off, dtype=np.float32)

        for l in range(len(dims) - 1):
            d_in, d_out = dims[l], dims[l + 1]
            io = inv_off[l]
            # 2T smooth analog CMOS inverters
            log_w[io : io + 2 * d_in : 2] = np.log(1.25)
            log_l[io : io + 2 * d_in : 2] = np.log(0.50)
            log_w[io + 1 : io + 2 * d_in : 2] = np.log(0.50)
            log_l[io + 1 : io + 2 * d_in : 2] = np.log(0.50)

            # Scale initial synapse W/L gently with 1/sqrt(d_in) so large fan-in (784!) stays well-biased
            scale = 1.0 / math.sqrt(max(1.0, d_in / 64.0))
            w_p0 = max(tech.w_min * 1.5, 0.90 * scale)
            w_n0 = max(tech.w_min * 1.1, 0.38 * scale)
            xo = xb_off[l]
            stride = 2 * d_in + 2
            for i in range(d_out):
                base = xo + i * stride
                # PMOS synapses (+w)
                log_w[base : base + 2 * d_in : 2] = np.log(w_p0) + rng.normal(0.0, 0.10, size=d_in)
                log_l[base : base + 2 * d_in : 2] = np.log(1.00) + rng.normal(0.0, 0.08, size=d_in)
                # NMOS synapses (-w)
                log_w[base + 1 : base + 2 * d_in : 2] = np.log(w_n0) + rng.normal(0.0, 0.10, size=d_in)
                log_l[base + 1 : base + 2 * d_in : 2] = np.log(1.00) + rng.normal(0.0, 0.08, size=d_in)
                # Bias pair
                log_w[base + 2 * d_in] = np.log(1.20)
                log_l[base + 2 * d_in] = np.log(1.00)
                log_w[base + 2 * d_in + 1] = np.log(0.50)
                log_l[base + 2 * d_in + 1] = np.log(1.00)

        np.clip(log_w, np.log(tech.w_min), np.log(tech.w_max), out=log_w)
        np.clip(log_l, np.log(tech.l_min), np.log(tech.l_max), out=log_l)

        return cls(
            dims=list(dims),
            active=active,
            log_w=log_w,
            log_l=log_l,
            inv_dev_off=inv_off,
            xbar_dev_off=xb_off,
            tech=tech,
            dev_pitch_um=dev_pitch_um,
        )

    @property
    def n_active(self) -> int:
        return int(np.sum(self.active))

    @property
    def active_area_um2(self) -> float:
        m = self.active != 0
        return float(np.sum(np.exp(self.log_w[m].astype(np.float64) + self.log_l[m].astype(np.float64))))

    def compute_wire_arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        """Compute physical 2D wire stubs, inter-layer HPWL, and downstream gate loads."""
        n_layers = len(self.dims) - 1
        stub_len = np.full(len(self.active), 2.0, dtype=np.float32)
        w_um = np.exp(self.log_w.astype(np.float64))
        l_um = np.exp(self.log_l.astype(np.float64))

        inv_loads, inv_wires = [], []
        out_loads, out_wires = [], []
        total_wire_um = 0.0

        # Physical 2D pitch of each layer's neuron column
        for l in range(n_layers):
            d_in, d_out = self.dims[l], self.dims[l + 1]
            xo = self.xbar_dev_off[l]
            stride = 2 * d_in + 2
            tile_side = max(1.0, math.ceil(math.sqrt(stride))) * self.dev_pitch_um + 4.0
            n_rows_out = min(10, d_out)
            n_cols_out = max(1, int(math.ceil(d_out / n_rows_out)))
            out_span_y = n_rows_out * tile_side

            # Estimate per-device local drain stub length inside neuron tile (~0.35 * tile_side)
            stub_local = max(2.0, 0.35 * tile_side)
            stub_len[xo : xo + d_out * stride] = stub_local

            # For each input j: count downstream active PMOS gate cap & wirelength from inverter j
            inv_c = np.zeros(d_in, dtype=np.float32)
            inv_w = np.zeros(d_in, dtype=np.float32)
            for j in range(d_in):
                # Active PMOS synapses reading xbar_j across all d_out neurons
                idx_p = xo + np.arange(d_out) * stride + 2 * j
                act_p = self.active[idx_p] != 0
                if np.any(act_p):
                    inv_c[j] = float(np.sum(self.tech.c_ox_f_per_um2 * w_um[idx_p[act_p]] * l_um[idx_p[act_p]]))
                    # Manhattan wire spanning inverter -> active fanout neurons
                    active_neurons = np.flatnonzero(act_p)
                    ys = (active_neurons % n_rows_out) * tile_side
                    xs = (active_neurons // n_rows_out) * tile_side + 24.0
                    hpwl = float((np.max(xs) - 0.0) + (np.max(ys) - np.min(ys)) + 4.0)
                    inv_w[j] = hpwl
                    total_wire_um += hpwl

            inv_loads.append(inv_c)
            inv_wires.append(inv_w)

            # For each neuron output i: local drain bus HPWL + downstream gate cap (if hidden layer)
            out_c = np.zeros(d_out, dtype=np.float32)
            out_w = np.zeros(d_out, dtype=np.float32)
            for i in range(d_out):
                base = xo + i * stride
                n_act_i = int(np.sum(self.active[base : base + stride]))
                # Local output node wirelength scales with sqrt(active fan-in)
                local_w = max(4.0, 2.0 * math.sqrt(max(1, n_act_i)) * self.dev_pitch_um)
                # If hidden layer, also drives next layer's inverter i + next layer's NMOS synapses!
                if l + 1 < n_layers:
                    next_io = self.inv_dev_off[l + 1]
                    # Gate cap of next inverter i (2T)
                    c_next = self.tech.c_ox_f_per_um2 * (
                        w_um[next_io + 2 * i] * l_um[next_io + 2 * i]
                        + w_um[next_io + 2 * i + 1] * l_um[next_io + 2 * i + 1]
                    )
                    # Gate cap of next layer's active NMOS synapses reading h_i
                    next_xo = self.xbar_dev_off[l + 1]
                    next_stride = 2 * self.dims[l + 1] + 2
                    idx_n = next_xo + np.arange(self.dims[l + 2]) * next_stride + 2 * i + 1
                    act_n = self.active[idx_n] != 0
                    if np.any(act_n):
                        c_next += float(np.sum(self.tech.c_ox_f_per_um2 * w_um[idx_n[act_n]] * l_um[idx_n[act_n]]))
                        local_w += out_span_y * 0.5 + 24.0
                    out_c[i] = float(c_next)
                out_w[i] = local_w
                total_wire_um += local_w

            out_loads.append(out_c)
            out_wires.append(out_w)

        return (
            stub_len,
            np.concatenate(inv_loads).astype(np.float32),
            np.concatenate(inv_wires).astype(np.float32),
            np.concatenate(out_loads).astype(np.float32),
            np.concatenate(out_wires).astype(np.float32),
            total_wire_um,
        )

    def prune_synapses(self, keep_frac: float, per_layer: bool = True, protect_small_layers: int = 1024) -> None:
        """Prune weakest synapse MOSFETs by physical drive kp * (W / L).

        When per_layer=True (default), preserves each layer's own sparsity ratio and protects
        small readout layers (<= protect_small_layers synapses) from being starved!
        """
        w = np.exp(self.log_w.astype(np.float64))
        l = np.exp(self.log_l.astype(np.float64))

        if not per_layer:
            cands, scores = [], []
            total_syn = 0
            for lay in range(len(self.dims) - 1):
                d_in, d_out = self.dims[lay], self.dims[lay + 1]
                xo = self.xbar_dev_off[lay]
                stride = 2 * d_in + 2
                total_syn += d_out * (2 * d_in)
                for i in range(d_out):
                    base = xo + i * stride
                    for j in range(2 * d_in):
                        m = base + j
                        if self.active[m]:
                            kp = self.tech.kp_p if (j % 2 == 0) else self.tech.kp_n
                            cands.append(m)
                            scores.append(kp * (w[m] / l[m]))
            target_keep = max(self.dims[-1] * 8, int(round(total_syn * keep_frac)))
            if len(cands) > target_keep:
                order = np.argsort(scores)
                for idx in order[: len(cands) - target_keep]:
                    self.active[cands[int(idx)]] = 0
            return

        for lay in range(len(self.dims) - 1):
            d_in, d_out = self.dims[lay], self.dims[lay + 1]
            n_syn_lay = d_out * (2 * d_in)
            if n_syn_lay <= protect_small_layers:
                continue
            xo = self.xbar_dev_off[lay]
            stride = 2 * d_in + 2
            cands, scores = [], []
            for i in range(d_out):
                base = xo + i * stride
                for j in range(2 * d_in):
                    m = base + j
                    if self.active[m]:
                        kp = self.tech.kp_p if (j % 2 == 0) else self.tech.kp_n
                        cands.append(m)
                        scores.append(kp * (w[m] / l[m]))
            target_keep = max(d_out * 8, int(round(n_syn_lay * keep_frac)))
            if len(cands) > target_keep:
                order = np.argsort(scores)
                for idx in order[: len(cands) - target_keep]:
                    self.active[cands[int(idx)]] = 0

    def init_sparse_layer(
        self,
        layer_idx: int,
        keep_frac: float,
        rng: np.random.Generator,
        input_importance: np.ndarray | None = None,
    ) -> None:
        """Initialize one xbar layer sparsely (biased toward informative non-zero inputs if given)."""
        d_in, d_out = self.dims[layer_idx], self.dims[layer_idx + 1]
        xo = self.xbar_dev_off[layer_idx]
        stride = 2 * d_in + 2
        if input_importance is not None and len(input_importance) == d_in:
            imp = np.maximum(np.asarray(input_importance, dtype=np.float64), 1e-4)
            # Duplicate weight for PMOS and NMOS pair on each input j
            probs = np.repeat(imp, 2)
            probs /= np.sum(probs)
        else:
            probs = np.full(2 * d_in, 1.0 / (2 * d_in), dtype=np.float64)

        k_per_neuron = max(8, int(round(2 * d_in * keep_frac)))
        for i in range(d_out):
            base = xo + i * stride
            self.active[base : base + 2 * d_in] = 0
            chosen = rng.choice(2 * d_in, size=min(k_per_neuron, 2 * d_in), replace=False, p=probs)
            self.active[base + chosen] = 1

    def dynamic_prune_and_regrow(
        self,
        layer_idx: int,
        drop_frac: float,
        rng: np.random.Generator,
        input_importance: np.ndarray | None = None,
    ) -> tuple[np.ndarray, int]:
        """Dynamic Sparse Training (SET/RigL-style) step for one xbar layer:
        Preserves strong synapses, prunes weakest/stuck `drop_frac` of active synapses,
        and regrows that exact number of freed slots onto previously inactive connections
        (biased toward high-variance inputs), returning a reset_mask for selective Adam reset!
        """
        d_in, d_out = self.dims[layer_idx], self.dims[layer_idx + 1]
        xo = self.xbar_dev_off[layer_idx]
        stride = 2 * d_in + 2
        w = np.exp(self.log_w.astype(np.float64))
        l = np.exp(self.log_l.astype(np.float64))
        reset_mask = np.zeros(len(self.active), dtype=np.uint8)

        if input_importance is not None and len(input_importance) == d_in:
            imp = np.maximum(np.asarray(input_importance, dtype=np.float64), 1e-4)
            col_w = np.repeat(imp, 2)
        else:
            col_w = np.ones(2 * d_in, dtype=np.float64)

        scale = 1.0 / math.sqrt(max(1.0, (d_in * 0.25) / 64.0))
        w_p0 = max(self.tech.w_min * 1.5, 0.80 * scale)
        w_n0 = max(self.tech.w_min * 1.1, 0.35 * scale)
        total_regrown = 0

        for i in range(d_out):
            base = xo + i * stride
            act_loc = np.flatnonzero(self.active[base : base + 2 * d_in])
            inact_loc = np.flatnonzero(self.active[base : base + 2 * d_in] == 0)
            n_drop = min(len(inact_loc), max(1, int(round(len(act_loc) * drop_frac))))
            if n_drop <= 0 or len(act_loc) <= 4:
                continue

            # Rank active synapses by drive strength kp * (W / L)
            scores = np.array(
                [
                    (self.tech.kp_p if (loc % 2 == 0) else self.tech.kp_n) * (w[base + loc] / l[base + loc])
                    for loc in act_loc
                ],
                dtype=np.float64,
            )
            drop_locs = act_loc[np.argsort(scores)[:n_drop]]
            self.active[base + drop_locs] = 0
            reset_mask[base + drop_locs] = 1

            # Regrow onto previously inactive slots (biased toward informative pixels!)
            p_inact = col_w[inact_loc]
            p_inact = p_inact / np.sum(p_inact)
            grow_locs = rng.choice(inact_loc, size=n_drop, replace=False, p=p_inact)
            for loc in grow_locs:
                m = base + int(loc)
                self.active[m] = 1
                is_p = (int(loc) % 2 == 0)
                self.log_w[m] = float(np.log(w_p0 if is_p else w_n0) + rng.normal(0.0, 0.08))
                self.log_l[m] = float(np.log(1.00) + rng.normal(0.0, 0.06))
                reset_mask[m] = 1
            total_regrown += n_drop

        np.clip(self.log_w, np.log(self.tech.w_min), np.log(self.tech.w_max), out=self.log_w)
        np.clip(self.log_l, np.log(self.tech.l_min), np.log(self.tech.l_max), out=self.log_l)
        return reset_mask, total_regrown


class CudaXbarRunner:
    """Context manager wrapping a live GPU handle for fast Adam-ES training & PVT testing."""

    def __init__(self, net: CudaXbarNet):
        self.net = net
        self.lib = _get_lib()
        self.gtech = _to_gputech(net.tech)
        dims_arr = np.array(net.dims, dtype=np.int32)
        stub, ic, iw, oc, ow, self.total_wire_um = net.compute_wire_arrays()
        self.handle = self.lib.cuda_xbar_create(
            len(net.dims) - 1,
            _pi32(dims_arr),
            _pu8(net.active),
            _pf32(net.log_w),
            _pf32(net.log_l),
            _pf32(stub),
            _pf32(ic),
            _pf32(iw),
            _pf32(oc),
            _pf32(ow),
        )

    def sync_to_gpu(self, reset_adam: bool = False) -> None:
        stub, ic, iw, oc, ow, self.total_wire_um = self.net.compute_wire_arrays()
        self.lib.cuda_xbar_update_mask_and_wires(
            self.handle,
            _pu8(self.net.active),
            _pf32(self.net.log_w),
            _pf32(self.net.log_l),
            _pf32(stub),
            _pf32(ic),
            _pf32(iw),
            _pf32(oc),
            _pf32(ow),
            1 if reset_adam else 0,
        )

    def sync_from_gpu(self) -> None:
        self.lib.cuda_xbar_download_wl(self.handle, _pf32(self.net.log_w), _pf32(self.net.log_l))

    def eval_batch(
        self,
        x_norm: np.ndarray,
        y_true: np.ndarray,
        pvt: PVTSample,
        n_pert_pairs: int = 0,
        es_sigma: float = 0.0,
        es_seed: int = 0,
        es_rank: int = 0,
        pvt_seed: int = 0,
        pvt_scale: float = 1.0,
        use_wires: bool = True,
        logit_scale: float = 4.0,
    ) -> dict[str, np.ndarray]:
        P = 1 + 2 * n_pert_pairs
        K = pvt.n_corners
        B = len(y_true)
        x_volts = np.ascontiguousarray(
            (x_norm[None, :, :] * pvt.vdd[:, None, None]).astype(np.float32)
        )
        y_i64 = np.ascontiguousarray(y_true, dtype=np.int64)
        tk = np.ascontiguousarray(pvt.temp_k, dtype=np.float32)
        vdd = np.ascontiguousarray(pvt.vdd, dtype=np.float32)
        ut = np.ascontiguousarray(pvt.ut, dtype=np.float32)
        dgn = np.ascontiguousarray(pvt.dvth_global_n, dtype=np.float32)
        dgp = np.ascontiguousarray(pvt.dvth_global_p, dtype=np.float32)
        bgn = np.ascontiguousarray(pvt.dbeta_global_n, dtype=np.float32)
        bgp = np.ascontiguousarray(pvt.dbeta_global_p, dtype=np.float32)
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

        self.lib.cuda_xbar_eval(
            self.handle, P, K, B,
            _pf32(x_volts), _pi64(y_i64),
            _pf32(tk), _pf32(vdd), _pf32(ut),
            _pf32(dgn), _pf32(dgp), _pf32(bgn), _pf32(bgp), _pf32(rw), _pf32(cw),
            1 if use_wires else 0,
            float(es_sigma), int(es_seed) & 0xFFFFFFFF, int(es_rank),
            int(pvt_seed) & 0xFFFFFFFF, float(pvt_scale),
            ctypes.byref(self.gtech), float(logit_scale),
            _pf32(ce), _pf32(std), _pf32(acc), _pf32(wacc),
            _pf32(conv), _pf32(en), _pf32(pw), _pf32(dl),
        )
        return {
            "ce": ce, "std_ce": std, "acc": acc, "worst_acc": wacc,
            "conv": conv, "energy_fJ": en, "power_uW": pw, "delay_ns": dl,
        }

    def adam_es_step(
        self,
        diff_pairs: np.ndarray,
        es_sigma: float,
        es_seed: int,
        lr: float,
        beta1: float,
        beta2: float,
        step_t: int,
        es_rank: int = 0,
    ) -> None:
        dp = np.ascontiguousarray(diff_pairs, dtype=np.float32)
        self.lib.cuda_xbar_adam_step(
            self.handle, len(dp), _pf32(dp),
            float(es_sigma), int(es_seed) & 0xFFFFFFFF, int(es_rank),
            float(lr), float(beta1), float(beta2), int(step_t),
            ctypes.byref(self.gtech),
        )

    def reset_adam_subset(self, reset_mask: np.ndarray) -> None:
        rm = np.ascontiguousarray(reset_mask, dtype=np.uint8)
        self.lib.cuda_xbar_reset_adam_subset(self.handle, _pu8(rm))

    def close(self) -> None:
        if getattr(self, "handle", None):
            self.lib.cuda_xbar_destroy(self.handle)
            self.handle = None

    def __enter__(self) -> CudaXbarRunner:
        return self

    def __exit__(self, *args) -> None:
        self.close()
