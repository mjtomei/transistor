/*
 * Warp-Parallel CUDA EKV MOSFET + Physical Wire-RC Engine for Mask-Level Analog CMOS ConvNets!
 *
 * Unified layer abstraction (every layer is 100% real EKV MOSFETs + 2D wires + independent
 * per-instance Pelgrom mismatch on every single physical transistor across the silicon die!):
 *   - 2T Analog CMOS Inverter Grid: produces complementary signals xbar[C, H, W]
 *   - Generic 2D CMOS Transconductance Conv/Pool/Dense Layer:
 *       * groups == 1:       Standard 2D Conv (e.g. 5x5 stride 2) OR Dense (when Kh=Hin, Kw=Win)
 *       * groups == C_in:    Depthwise 2D CMOS Pooling (e.g. 2x2 stride 2 nonlinear analog pool)
 *   - Optional KCL residual skip: adds direct skip currents onto final output nodes (zero extra delay!)
 *   - Stateless hash RNG for both per-instance Pelgrom mismatch AND on-the-fly antithetic Adam-ES!
 */

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct {
    float vdd_nom;
    float vth_n0;
    float vth_p0;
    float kp_n;
    float kp_p;
    float n_slope_n;
    float n_slope_p;
    float lambda_n0;
    float lambda_p0;
    float alpha_vt_n;
    float alpha_vt_p;
    float mu_temp_exp;
    float pelgrom_avt_n;
    float pelgrom_avt_p;
    float pelgrom_abeta_n;
    float pelgrom_abeta_p;
    float gmin;
    float r_wire_ohm_per_um;
    float r_via_ohm;
    float alpha_metal_temp;
    float c_wire_f_per_um;
    float c_ox_f_per_um2;
    float c_j_f_per_um;
    float t_clk_s;
    float t_settle_cap_s;
    float log_w_min;
    float log_w_max;
    float log_l_min;
    float log_l_max;
    float w_quant_um; /* 0.0 = continuous planar W; >0 = FinFET integer fin quantization (e.g. 0.072 um for ASAP7) */
} ConvGpuTech;

typedef struct {
    int c_in, h_in, w_in;
    int c_out, h_out, w_out;
    int kh, kw, stride, pad, groups;
    int inv_param_off;   /* Param offset for 2*c_in shared inverter params (or 2*c_in*h_in*w_in) */
    int inv_per_channel; /* 1 = shared inverter blueprint per channel, 0 = per spatial node */
    int xbar_param_off;  /* Param offset for c_out * (2 * fan_in + 2) blueprint params */
    int fan_in;          /* (c_in / groups) * kh * kw */
    int untiled;         /* 0 = shared Conv weights across (oy,ox); 1 = per-spatial-tile Hybrid mask! */
    int skip_fan_in;     /* 0 = no skip; >0 = direct KCL residual skip from Layer-0 input onto output nodes */
    int skip_param_off;  /* Param offset for c_out * (2 * skip_fan_in) skip synapses */
    float stub_um;       /* Local drain wire stub length inside neuron tile (um) */
    float inv_wire_um;   /* Inter-stage wirelength driven by each inverter (um) */
    float out_wire_um;   /* Output node wirelength driven by each neuron (um) */
    float inv_load_cap;  /* Avg downstream gate cap on each inverter output (F) */
    float out_load_cap;  /* Avg downstream gate cap on each neuron output (F) */
    float c_inv_wire_f;  /* >0: exact layout wire C on inverter output (F) */
    float r_inv_wire_ohm;/* >0: exact end-to-end wire R on inverter output (Ohm @ 27C) */
    float c_out_wire_f;  /* >0: exact total layout wire C on neuron output (rail+bridge, F) */
    float r_out_rail_ohm;/* >0: exact Elmore summing-rail R (0.35*R_rail, Ohm @ 27C) */
    float c_bridge_f;    /* >0: inter-layer bridge wire C (F) */
    float r_bridge_ohm;  /* >0: inter-layer bridge wire R (Ohm @ 27C) */
    float r_pdn_vdd_ohm; /* >0: per-layer effective VDD PDN resistance (Ohm @ 27C) */
    float r_pdn_vss_ohm; /* >0: per-layer effective VSS PDN resistance (Ohm @ 27C) */
} ConvLayerDesc;

__device__ __forceinline__ uint32_t chash_u32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

__device__ __forceinline__ float crand_normal(uint32_t seed, uint32_t idx, uint32_t stream) {
    uint32_t h1 = chash_u32(seed ^ chash_u32(idx * 0x9e3779b9u + stream * 0x85ebca6bu));
    uint32_t h2 = chash_u32(h1 ^ 0xc2b2ae35u);
    float u1 = ((float)(h1 & 0x00ffffffu) + 0.5f) * (1.0f / 16777216.0f);
    float u2 = ((float)(h2 & 0x00ffffffu) + 0.5f) * (1.0f / 16777216.0f);
    return sqrtf(-2.0f * logf(u1)) * cosf(6.28318530718f * u2);
}

__device__ __forceinline__ void csoftplus_sig(float u, float *sp, float *sig) {
    if (u > 0.0f) {
        float e = (u > 60.0f) ? 0.0f : __expf(-u);
        *sp = u + log1pf(e);
        *sig = 1.0f / (1.0f + e);
    } else {
        float e = (u < -60.0f) ? 0.0f : __expf(u);
        *sp = log1pf(e);
        *sig = e / (1.0f + e);
    }
}

typedef struct {
    int enabled;          /* 0 = analytical EKV (legacy), 1 = Foundry BSIM4/BSIM-CMG 3D LUT (single or multi-corner bank)! */
    int n_corners;        /* 1 = single LUT, >1 = multi-corner bank [n_corners, nl, ng, nd] */
    int nl, ng, nd;
    float vg_min, inv_dvg;
    float vd_min, inv_dvd;
    float l_n[12];
    float l_p[12];
    const float *d_id_n;  /* [n_corners * nl * ng * nd] float32 (A/um) */
    const float *d_id_p;  /* [n_corners * nl * ng * nd] float32 (A/um) */
    float sigma_sim_v;    /* Surrogate-model mismatch noise (Volts rms) injected per neuron node during PVT/MC */
    float t_settle_mult;  /* Calibrated transient t95% multiplier (<= 0 -> default 3.0f) */
    float cvar_alpha;     /* Minimax/CVaR worst-corner blend in [0, 1]: (1-a)*mean_k + a*max_k */
    int ro_param_off;     /* Starting param index of final readout layer (>0 enables readout Pelgrom area floor) */
    float ro_log_w_min;   /* Minimum log(W_um) floor for readout layer (cuts readout Pelgrom mismatch!) */
    float w_unit_um;      /* Exact unit-finger width (>0 quantizes W = nf * w_unit_um during training!) */
    int snap_l;           /* 1 = snap L to exact discrete LUT L-grid during training (0 L-interp error!) */
    int corner_map[128];  /* Maps batch corner k in [0..127] -> bank slot c_idx in [0..n_corners-1] */
    int has_c_dd;         /* 1 = use per-L BSIM AC-extracted c_dd_n/p instead of scalar tech.c_j_f_per_um */
    float c_dd_n[12];     /* BSIM AC-extracted NMOS drain+Miller capacitance (F/um) per L slice */
    float c_dd_p[12];     /* BSIM AC-extracted PMOS drain+Miller capacitance (F/um) per L slice */
    int has_c_gg;         /* 1 = use per-L BSIM AC-extracted c_gg_n/p for exact per-pixel/per-neuron C_load */
    float c_gg_n[12];     /* BSIM AC-extracted NMOS gate capacitance (F/um) per L slice */
    float c_gg_p[12];     /* BSIM AC-extracted PMOS gate capacitance (F/um) per L slice */
    float k_slew;         /* Large-signal rail-to-rail slewing factor (default 2.0f for opposite-rail hyperbolic ODE) */
    float delay_scale;    /* Calibrated transient t95 / wave-overlap scale (<=0 -> 1.0f) */
    float tclk_max_alpha; /* Blend in [0, 1] between mean_b and max_b settling delay: (1-a)*mean + a*max */
    int layout_rc_mode;   /* 0 = legacy 3*sum; 1 = exact L-section Elmore + P90 switching + 4-pole RSS */
    int pdn_ir_enabled;   /* 1 = enable self-consistent PDN IR-drop feedback (Vdd_eff, Vss_eff) */
    float r_pdn_vdd_max;  /* Worst-edge VDD PDN resistance (Ohm @ 27C) for reporting IR_max */
    float r_pdn_vss_max;  /* Worst-edge VSS PDN resistance (Ohm @ 27C) for reporting IR_max */
} BsimLutConst;

__constant__ BsimLutConst c_lut;

__device__ __forceinline__ void cbsim_lut_eval_slice(
    const float *tbl, int slice_off, int ng, int nd,
    int g0, float tg, int d0, float td, float inv_dvd,
    float *val_o, float *dvd_o
) {
    int r0 = slice_off + g0 * nd + d0;
    int r1 = r0 + nd;
    float v00 = __ldg(&tbl[r0]);
    float v01 = __ldg(&tbl[r0 + 1]);
    float v10 = __ldg(&tbl[r1]);
    float v11 = __ldg(&tbl[r1 + 1]);
    float row0 = v00 + td * (v01 - v00);
    float row1 = v10 + td * (v11 - v10);
    *val_o = row0 + tg * (row1 - row0);
    float d0_s = v01 - v00;
    float d1_s = v11 - v10;
    *dvd_o = (d0_s + tg * (d1_s - d0_s)) * inv_dvd;
}

__device__ __forceinline__ void cbsim_lut_intrinsic(
    int is_pmos, float vg, float vd, float vs,
    float dvth_tot, float w_eff, float l_pos,
    float *ids, float *dd
) {
    float sgn = is_pmos ? -1.0f : 1.0f;
    float vgs = is_pmos ? (vs - vg) : (vg - vs);
    float vds = is_pmos ? (vs - vd) : (vd - vs);
    float rev_sgn = 1.0f;
    if (vds < 0.0f) {
        vgs = vgs - vds;
        vds = -vds;
        rev_sgn = -1.0f;
    }
    float vgs_e = vgs - dvth_tot;

    float fg = (vgs_e - c_lut.vg_min) * c_lut.inv_dvg;
    if (fg < 0.0f) fg = 0.0f;
    float fg_hi = (float)(c_lut.ng - 1) - 1e-4f;
    if (fg > fg_hi) fg = fg_hi;
    int g0 = (int)fg;
    float tg = fg - (float)g0;

    float fd = (vds - c_lut.vd_min) * c_lut.inv_dvd;
    if (fd < 0.0f) fd = 0.0f;
    float fd_hi = (float)(c_lut.nd - 1) - 1e-4f;
    if (fd > fd_hi) fd = fd_hi;
    int d0 = (int)fd;
    float td = fd - (float)d0;

    const float *tbl = is_pmos ? c_lut.d_id_p : c_lut.d_id_n;
    int li0 = (int)l_pos;
    float tl = l_pos - (float)li0;
    int local_li = (c_lut.n_corners > 1) ? (li0 % c_lut.nl) : li0;
    int li1 = (tl > 1e-4f && local_li + 1 < c_lut.nl) ? (li0 + 1) : li0;

    int stride_l = c_lut.ng * c_lut.nd;
    float v0, dv0;
    cbsim_lut_eval_slice(tbl, li0 * stride_l, c_lut.ng, c_lut.nd, g0, tg, d0, td, c_lut.inv_dvd, &v0, &dv0);
    if (li1 != li0) {
        float v1, dv1;
        cbsim_lut_eval_slice(tbl, li1 * stride_l, c_lut.ng, c_lut.nd, g0, tg, d0, td, c_lut.inv_dvd, &v1, &dv1);
        v0 = v0 + tl * (v1 - v0);
        dv0 = dv0 + tl * (dv1 - dv0);
    }
    *ids = sgn * rev_sgn * (v0 * w_eff);
    *dd = fmaxf(dv0 * w_eff, 0.0f);
}

__device__ __forceinline__ void cekv_intrinsic(
    int is_pmos, float vg, float vd, float vs,
    float vth, float n_slope, float i_spec, float lam, float ut, float vdd,
    float *ids, float *dd
) {
    if (c_lut.enabled) {
        cbsim_lut_intrinsic(is_pmos, vg, vd, vs, vth, i_spec, lam, ids, dd);
        return;
    }
    float sgn = is_pmos ? -1.0f : 1.0f;
    float vg_e = is_pmos ? (vdd - vg) : vg;
    float vd_e = is_pmos ? (vdd - vd) : vd;
    float vs_e = is_pmos ? (vdd - vs) : vs;

    float vp = (vg_e - vth) / n_slope;
    float inv_2ut = 0.5f / ut;
    float qf, sig_f, qr, sig_r;
    csoftplus_sig((vp - vs_e) * inv_2ut, &qf, &sig_f);
    csoftplus_sig((vp - vd_e) * inv_2ut, &qr, &sig_r);

    float i0 = i_spec * (qf * qf - qr * qr);
    float di0_dd = i_spec * (2.0f * qr * sig_r * inv_2ut);
    float vds = vd_e - vs_e;
    float clm = 1.0f + lam * fabsf(vds);
    float sgn_vds = (vds > 0.0f) ? 1.0f : ((vds < 0.0f) ? -1.0f : 0.0f);
    *ids = sgn * (i0 * clm);
    *dd = di0_dd * clm + i0 * lam * sgn_vds;
}

__device__ __forceinline__ void cekv_wire_r(
    int is_pmos, float vg, float vd, float vs, float rd, float rs,
    float vth, float n_slope, float i_spec, float lam, float ut, float vdd,
    float *ids, float *dd
) {
    if (rd <= 0.0f && rs <= 0.0f) {
        cekv_intrinsic(is_pmos, vg, vd, vs, vth, n_slope, i_spec, lam, ut, vdd, ids, dd);
        return;
    }
    float i_cur = 0.0f, gd = 0.0f, i_ekv = 0.0f, denom = 1.0f;
    float r_tot = rd + rs;
    for (int it = 0; it < 3; ++it) {
        cekv_intrinsic(is_pmos, vg, vd - i_cur * rd, vs + i_cur * rs,
                       vth, n_slope, i_spec, lam, ut, vdd, &i_ekv, &gd);
        denom = 1.0f + gd * r_tot;
        if (denom < 1.0f) denom = 1.0f;
        float di = -(i_cur - i_ekv) / denom;
        i_cur += di;
        if (fabsf(di) <= 1e-10f + 1e-5f * fabsf(i_cur)) break;
    }
    *ids = i_cur;
    *dd = gd / denom;
}

__device__ __forceinline__ void cget_wl(
    int is_pmos, int p, int param_idx,
    const float *base_lw, const float *base_ll,
    const uint8_t *es_mask,
    float es_sigma, uint32_t es_seed,
    int perturb_start, int perturb_end,
    const ConvGpuTech &tech,
    float *w, float *l
) {
    float lw = base_lw[param_idx];
    float ll = base_ll[param_idx];
    if (p > 0 && es_sigma > 0.0f && param_idx >= perturb_start && param_idx < perturb_end
        && (es_mask == NULL || es_mask[param_idx])) {
        int pair_id = (p - 1) >> 1;
        float sgn = ((p - 1) & 1) ? -1.0f : 1.0f;
        uint32_t p_seed = es_seed + (uint32_t)pair_id * 0x9e3779b1u;
        lw += sgn * es_sigma * crand_normal(p_seed, (uint32_t)param_idx, 1u);
        ll += sgn * es_sigma * crand_normal(p_seed, (uint32_t)param_idx, 2u);
        float lw_lo = (c_lut.ro_param_off > 0 && param_idx >= c_lut.ro_param_off && c_lut.ro_log_w_min > tech.log_w_min)
                          ? c_lut.ro_log_w_min : tech.log_w_min;
        if (lw < lw_lo) lw = lw_lo;
        if (lw > tech.log_w_max) lw = tech.log_w_max;
        if (ll < tech.log_l_min) ll = tech.log_l_min;
        if (ll > tech.log_l_max) ll = tech.log_l_max;
    }
    float ww = __expf(lw);
    float wu = (c_lut.enabled && c_lut.w_unit_um > 0.0f) ? c_lut.w_unit_um : tech.w_quant_um;
    if (wu > 0.0f) {
        float nf = roundf(ww / wu);
        if (nf < 1.0f) nf = 1.0f;
        ww = nf * wu;
    }
    *w = ww;
    float l_val = __expf(ll);
    if (c_lut.enabled && c_lut.snap_l) {
        const float *l_arr = is_pmos ? c_lut.l_p : c_lut.l_n;
        int nl = c_lut.nl;
        int best_i = 0;
        float best_d = fabsf(l_val - l_arr[0]);
        #pragma unroll
        for (int i = 1; i < 12; ++i) {
            if (i < nl) {
                float d = fabsf(l_val - l_arr[i]);
                if (d < best_d) { best_d = d; best_i = i; }
            }
        }
        l_val = l_arr[best_i];
    }
    *l = l_val;
}

__device__ __forceinline__ float cget_cdd(int is_pmos, float l_um, float c_j_fallback) {
    if (!c_lut.enabled || !c_lut.has_c_dd || c_lut.nl <= 0) return c_j_fallback;
    const float *l_arr = is_pmos ? c_lut.l_p : c_lut.l_n;
    const float *c_arr = is_pmos ? c_lut.c_dd_p : c_lut.c_dd_n;
    int nl = c_lut.nl;
    int best_i = 0;
    float best_d = fabsf(l_um - l_arr[0]);
    for (int i = 1; i < nl; ++i) {
        float dd = fabsf(l_um - l_arr[i]);
        if (dd < best_d) { best_d = dd; best_i = i; }
    }
    return c_arr[best_i];
}

/* Note: phys_instance_id is UNIQUE for every physical transistor on the silicon die (including every
 * spatial tile of a shared Conv filter!) so every physical MOSFET gets independent Pelgrom mismatch! */
__device__ __forceinline__ void cresolve_pvt(
    int is_pmos, float w, float l,
    int k, uint32_t phys_instance_id, uint32_t pvt_seed, float pvt_scale,
    float dT, float mu_fac, float ut, float dvth_g, float dbeta_g,
    const ConvGpuTech &tech,
    float *vth_o, float *isp_o, float *lam_o
) {
    float inv_swl = rsqrtf(w * l);
    float zv = 0.0f, zb = 0.0f;
    if (pvt_scale > 0.0f) {
        uint32_t c_seed = pvt_seed + (uint32_t)k * 0x27d4eb2du;
        zv = pvt_scale * crand_normal(c_seed, phys_instance_id, 3u);
        zb = pvt_scale * crand_normal(c_seed, phys_instance_id, 4u);
    }
    float avt_t = is_pmos ? tech.alpha_vt_p : tech.alpha_vt_n;
    float avt_p = is_pmos ? tech.pelgrom_avt_p : tech.pelgrom_avt_n;
    float ab_p = is_pmos ? tech.pelgrom_abeta_p : tech.pelgrom_abeta_n;
    float bmult = 1.0f + dbeta_g + (ab_p * inv_swl) * zb;
    if (bmult < 0.2f) bmult = 0.2f;
    if (bmult > 3.0f) bmult = 3.0f;
    if (c_lut.enabled) {
        /* Repurpose (vth_o, isp_o, lam_o) registers as (dvth_tot, w_eff, l_pos = li0 + tl)
         * Hoisting the L-bracket search out of the 24x Newton loop eliminates all inner divisions! */
        *vth_o = -avt_t * dT + dvth_g + (avt_p * inv_swl) * zv;
        *isp_o = w * mu_fac * bmult;
        const float *l_arr = is_pmos ? c_lut.l_p : c_lut.l_n;
        int nl = c_lut.nl;
        float l_pos = 0.0f;
        if (l <= l_arr[0]) {
            l_pos = 0.0f;
        } else if (l >= l_arr[nl - 1]) {
            l_pos = (float)(nl - 1);
            /* Exact long-channel 1/L current scaling beyond the longest LUT slice! */
            *isp_o *= (l_arr[nl - 1] / l);
        } else {
            #pragma unroll
            for (int i = 0; i < 11; ++i) {
                if (i + 1 < nl && l >= l_arr[i] && l <= l_arr[i + 1]) {
                    float inv_l = 1.0f / l;
                    float inv_0 = 1.0f / l_arr[i];
                    float inv_1 = 1.0f / l_arr[i + 1];
                    float tl = (inv_l - inv_0) / (inv_1 - inv_0);
                    l_pos = (float)i + tl;
                    break;
                }
            }
        }
        int c_idx = (c_lut.n_corners > 1 && k >= 0 && k < 128) ? c_lut.corner_map[k] : 0;
        *lam_o = (float)(c_idx * nl) + l_pos;
        return;
    }
    float vth0 = is_pmos ? tech.vth_p0 : tech.vth_n0;
    float vth = vth0 - avt_t * dT + dvth_g + (avt_p * inv_swl) * zv;
    if (vth < 0.05f) vth = 0.05f;
    float nsl = is_pmos ? tech.n_slope_p : tech.n_slope_n;
    float kp0 = is_pmos ? tech.kp_p : tech.kp_n;
    *vth_o = vth;
    *isp_o = 2.0f * nsl * (kp0 * mu_fac) * (w / l) * (ut * ut) * bmult;
    *lam_o = (is_pmos ? tech.lambda_p0 : tech.lambda_n0) / l;
}

/* Kernel 1: 2T Analog CMOS Inverter Grid for (C_in, H_in, W_in). */
__global__ void inv_grid_kernel(
    int P, int K, int B, int layer_id,
    ConvLayerDesc desc,
    const float *x_in,
    int input_per_p,
    const uint8_t *active_mask,
    const uint8_t *inv_used_layer,
    const float *inv_load_layer,
    const uint8_t *es_mask,
    const float *base_lw, const float *base_ll,
    int use_wires,
    float es_sigma, uint32_t es_seed,
    int perturb_start, int perturb_end,
    uint32_t pvt_seed, float pvt_scale,
    const float *temp_k, const float *vdd_k, const float *ut_k,
    const float *dvth_gn, const float *dvth_gp,
    const float *dbeta_gn, const float *dbeta_gp,
    const float *rho_wire, const float *cap_wire_mult,
    ConvGpuTech tech,
    float *xbar_out,
    float *p_stat_pkb,
    float *tau_layer_pkb,
    const float *dv_vdd_pkb,
    const float *dv_vss_pkb,
    int p_start, int ch_lo, int ch_hi
) {
    int hw_in = desc.h_in * desc.w_in;
    int n_in = desc.c_in * hw_in;
    int n_sub = (ch_hi - ch_lo) * hw_in;
    long long total = (long long)P * (long long)K * (long long)B * (long long)n_sub;
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total) return;

    int sub_i = (int)(tid % n_sub);
    int flat_i = ch_lo * hw_in + sub_i;
    int pkb_rel = (int)(tid / n_sub);
    int pkb = p_start * K * B + pkb_rel;
    int b = pkb % B;
    int pk = pkb / B;
    int k = pk % K;
    int p = pk / K;

    int c = flat_i / hw_in;
    int param_p = desc.inv_param_off + 2 * (desc.inv_per_channel ? c : flat_i);
    int param_n = param_p + 1;

    /* Physically pruned spatial inverter (or unused by any active PMOS synapse): 0 transistors -> tie to Vdd, 0 power, 0 delay */
    if ((inv_used_layer != NULL && !inv_used_layer[flat_i]) || (!active_mask[param_p] && !active_mask[param_n])) {
        xbar_out[pkb * n_in + flat_i] = vdd_k[k];
        return;
    }

    /* Unique physical silicon instance ID for independent Pelgrom mismatch */
    uint32_t phys_base = (uint32_t)(layer_id * 10000000u + flat_i * 2u);

    float vdd = vdd_k[k], tk = temp_k[k], ut = ut_k[k];
    float dT = tk - 300.15f;
    float mu_fac = powf(tk / 300.15f, tech.mu_temp_exp);
    float vg = input_per_p ? x_in[pkb * n_in + flat_i] : x_in[(k * B + b) * n_in + flat_i];
    float dv_vdd = (dv_vdd_pkb != NULL) ? dv_vdd_pkb[pkb] : 0.0f;
    float dv_vss = (dv_vss_pkb != NULL) ? dv_vss_pkb[pkb] : 0.0f;
    float vdd_e = fmaxf(vdd - dv_vdd, 0.55f * vdd);
    float vss_e = fminf(dv_vss, 0.35f * vdd);
    if (vdd_e - vss_e < 0.40f * vdd) { vdd_e = 0.70f * vdd; vss_e = 0.30f * vdd; }

    float wp, lp, wn, ln;
    cget_wl(1, p, param_p, base_lw, base_ll, es_mask, es_sigma, es_seed, perturb_start, perturb_end, tech, &wp, &lp);
    cget_wl(0, p, param_n, base_lw, base_ll, es_mask, es_sigma, es_seed, perturb_start, perturb_end, tech, &wn, &ln);

    float vth_p, isp_p, lam_p, vth_n, isp_n, lam_n;
    cresolve_pvt(1, wp, lp, k, phys_base, pvt_seed, pvt_scale, dT, mu_fac, ut, dvth_gp[k], dbeta_gp[k], tech,
                 &vth_p, &isp_p, &lam_p);
    cresolve_pvt(0, wn, ln, k, phys_base + 1u, pvt_seed, pvt_scale, dT, mu_fac, ut, dvth_gn[k], dbeta_gn[k], tech,
                 &vth_n, &isp_n, &lam_n);

    float rw_unit = 0.0f, r_stub = 0.0f;
    if (use_wires) {
        rw_unit = tech.r_wire_ohm_per_um * rho_wire[k] * (1.0f + tech.alpha_metal_temp * dT);
        if (rw_unit < 0.01f * tech.r_wire_ohm_per_um) rw_unit = 0.01f * tech.r_wire_ohm_per_um;
        r_stub = rw_unit * 2.0f + tech.r_via_ohm * rho_wire[k];
    }

    float vo = 0.5f * (vdd_e + vss_e), v_lo = vss_e, v_hi = vdd_e;
    float ip = 0.0f, dp = 0.0f, in_c = 0.0f, dn = 0.0f;
    for (int it = 0; it < 24; ++it) {
        cekv_wire_r(1, vg, vo, vdd_e, r_stub, r_stub, vth_p, tech.n_slope_p, isp_p, lam_p, ut, vdd, &ip, &dp);
        cekv_wire_r(0, vg, vo, vss_e, r_stub, r_stub, vth_n, tech.n_slope_n, isp_n, lam_n, ut, vdd, &in_c, &dn);
        float F = ip + in_c + tech.gmin * (vo - vss_e);
        float dF = dp + dn + tech.gmin;
        if (F < 0.0f) { if (vo > v_lo) v_lo = vo; }
        else          { if (vo < v_hi) v_hi = vo; }
        float dv = -F / fmaxf(dF, 1e-15f);
        float vn = vo + dv;
        if (vn <= v_lo || vn >= v_hi || fabsf(dv) > 0.35f) {
            vn = 0.5f * (v_lo + v_hi);
        }
        float step = vn - vo;
        vo = vn;
        if (it > 0 && ((v_hi - v_lo) < 2e-4f || (fabsf(step) < 1e-4f && fabsf(F) <= 1e-12f + 1e-4f * fabsf(ip)))) break;
    }

    float vo_eq = vo;
    if (c_lut.sigma_sim_v > 0.0f && pvt_scale > 0.0f) {
        uint32_t s_seed = pvt_seed + (uint32_t)k * 0x517cc1b7u + (uint32_t)b * 0x9e3779b9u;
        vo += c_lut.sigma_sim_v * crand_normal(s_seed, (uint32_t)(layer_id * 100003 + flat_i), 7u);
        if (vo < vss_e) vo = vss_e;
        if (vo > vdd_e) vo = vdd_e;
    }
    xbar_out[pkb * n_in + flat_i] = vo;
    atomicAdd(&p_stat_pkb[pkb], fabsf(ip) * vdd);

    /* Real digit-to-digit transition settling (b_prev -> b): skip unmoving pixels!
     * IMPORTANT: Use exact noiseless DC equilibrium vo_eq (where F(vo_eq)=0) in the ODE
     * so quadrature nodes vq = vo_eq + du0*exps[q] NEVER cross F=0 and blow up 1/|Fq|! */
    float v0 = (vo_eq < 0.5f * (vdd_e + vss_e)) ? vdd_e : vss_e;
    if (B > 1) {
        int b_prev = (b > 0) ? (b - 1) : (B - 1);
        int prev_base = input_per_p ? ((pk * B + b_prev) * n_in) : ((k * B + b_prev) * n_in);
        float vg_prev = x_in[prev_base + flat_i];
        if (fabsf(vg - vg_prev) < 0.01f * vdd) return;
        /* Fast in-register solve for exact previous inverter output v0 = V_inv(vg_prev) */
        float p_lo = vss_e, p_hi = vdd_e, vp0 = 0.5f * (vdd_e + vss_e);
        for (int it = 0; it < 16; ++it) {
            float ipp, dpp, inp, dnp;
            cekv_wire_r(1, vg_prev, vp0, vdd_e, r_stub, r_stub, vth_p, tech.n_slope_p, isp_p, lam_p, ut, vdd, &ipp, &dpp);
            cekv_wire_r(0, vg_prev, vp0, vss_e, r_stub, r_stub, vth_n, tech.n_slope_n, isp_n, lam_n, ut, vdd, &inp, &dnp);
            float Fp = ipp + inp + tech.gmin * (vp0 - vss_e);
            float dFp = dpp + dnp + tech.gmin;
            if (Fp < 0.0f) { if (vp0 > p_lo) p_lo = vp0; }
            else           { if (vp0 < p_hi) p_hi = vp0; }
            float dvp = -Fp / fmaxf(dFp, 1e-15f);
            float vpn = vp0 + dvp;
            if (vpn <= p_lo || vpn >= p_hi || fabsf(dvp) > 0.35f) vpn = 0.5f * (p_lo + p_hi);
            vp0 = vpn;
            if ((p_hi - p_lo) < 5e-4f) break;
        }
        v0 = vp0;
        if (fabsf(vo_eq - v0) < 0.02f * vdd) return;
    }

    float g_out = fmaxf(dp + dn + tech.gmin, tech.gmin);
    float c_load_i = (inv_load_layer != NULL) ? inv_load_layer[flat_i] : desc.inv_load_cap;
    float c_tot = cget_cdd(1, lp, tech.c_j_f_per_um) * wp + cget_cdd(0, ln, tech.c_j_f_per_um) * wn + c_load_i;
    float rw_net = 0.0f;
    float c_wire_inv = 0.0f;
    float temp_r_mult = fmaxf(0.5f, 1.0f + tech.alpha_metal_temp * dT) * rho_wire[k];
    if (use_wires) {
        if (desc.c_inv_wire_f > 0.0f) {
            c_wire_inv = desc.c_inv_wire_f * cap_wire_mult[k];
            c_tot += c_wire_inv;
            rw_net = desc.r_inv_wire_ohm * temp_r_mult;
        } else {
            c_wire_inv = tech.c_wire_f_per_um * cap_wire_mult[k] * desc.inv_wire_um;
            c_tot += c_wire_inv;
            rw_net = rw_unit * desc.inv_wire_um;
        }
    }
    const float LN20 = 2.99573227f;
    float scale_m = (c_lut.t_settle_mult > 0.0f) ? (c_lut.t_settle_mult / LN20) : 1.0f;
    float r_ode = LN20 / g_out;
    if (c_lut.enabled) {
        /* Exact 5-point log-space Simpson 1D BSIM-LUT ODE integral from exact v0 -> vo_eq! */
        float du0 = v0 - vo_eq;
        const float exps[4] = {1.0f, 0.4728708f, 0.2236068f, 0.1057371f};
        const float wts[4]  = {1.0f, 4.0f, 2.0f, 4.0f};
        float sum_h = 1.0f / g_out; /* endpoint s=ln(20) has weight 1 */
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            float uq = du0 * exps[q];
            float vq = vo_eq + uq;
            float ipq, dpq, inq, dnq;
            cekv_wire_r(1, vg, vq, vdd_e, r_stub, r_stub, vth_p, tech.n_slope_p, isp_p, lam_p, ut, vdd, &ipq, &dpq);
            cekv_wire_r(0, vg, vq, vss_e, r_stub, r_stub, vth_n, tech.n_slope_n, isp_n, lam_n, ut, vdd, &inq, &dnq);
            float Fq = fabsf(ipq + inq + tech.gmin * (vq - vss_e));
            float hq = fabsf(uq) / fmaxf(Fq, 1e-15f);
            sum_h += wts[q] * hq;
        }
        r_ode = (LN20 / 12.0f) * sum_h;
    }
    float tau3;
    if (c_lut.layout_rc_mode) {
        /* Only strong rail-to-rail switching inputs govern digital-edge inverter settling (skip faint
         * grayscale border pixels whose destination vg sits in the inverter's high-gain transition band)! */
        if (B > 1 && ((vg > 0.30f * vdd && vg < 0.70f * vdd) || fabsf(vo_eq - v0) < 0.45f * (vdd_e - vss_e))) return;
        float r_drv_1p = r_ode / LN20;
        tau3 = r_drv_1p * c_tot + rw_net * (0.5f * c_wire_inv + c_load_i);
    } else {
        tau3 = scale_m * (r_ode + LN20 * rw_net) * c_tot;
    }
    if (c_lut.delay_scale > 0.0f) tau3 *= c_lut.delay_scale;
    if (tau3 > tech.t_settle_cap_s) tau3 = tech.t_settle_cap_s;
    atomicMax((unsigned int *)&tau_layer_pkb[pkb], __float_as_uint(tau3));
}

/*
 * Kernel 2: Warp-Parallel 2D Analog CMOS Conv / Depthwise-Pool / Dense Layer.
 * Grid: (P * K * B, C_out * H_out * W_out), Block: 32 threads (1 warp per physical neuron).
 * Every physical MOSFET gets its OWN independent Pelgrom mismatch while sharing the filter mask (W, L).
 */
template <int MAX_REG_SLOTS>
__global__ void conv_xbar_kernel(
    int P, int K, int B, int layer_id,
    ConvLayerDesc desc,
    const float *x_in,
    const float *xbar_in,
    const float *skip_x_in,
    const float *skip_xbar_in,
    int input_per_p,
    int xbar_per_p,
    const uint8_t *active_mask,
    const float *out_load_layer,
    const uint8_t *es_mask,
    const float *base_lw, const float *base_ll,
    int use_wires,
    float es_sigma, uint32_t es_seed,
    int perturb_start, int perturb_end,
    uint32_t pvt_seed, float pvt_scale,
    const float *temp_k, const float *vdd_k, const float *ut_k,
    const float *dvth_gn, const float *dvth_gp,
    const float *dbeta_gn, const float *dbeta_gp,
    const float *rho_wire, const float *cap_wire_mult,
    ConvGpuTech tech,
    float *v_out,
    float *p_stat_pkb,
    float *tau_layer_pkb,
    float *tau_neuron_pkbo,
    uint8_t *conv_pkb,
    const float *dv_vdd_pkb,
    const float *dv_vss_pkb,
    int p_start, int ch_lo, int ch_hi
) {
    int pkb_rel = blockIdx.x;
    int hw_out = desc.h_out * desc.w_out;
    int out_idx = ch_lo * hw_out + blockIdx.y;
    int lane = threadIdx.x;
    int n_out = desc.c_out * hw_out;
    if (pkb_rel >= P * K * B || out_idx >= ch_hi * hw_out) return;
    int pkb = p_start * K * B + pkb_rel;

    int b = pkb % B;
    int pk = pkb / B;
    int k = pk % K;
    int p = pk / K;

    int co = out_idx / hw_out;
    int rem = out_idx % hw_out;
    int oy = rem / desc.w_out;
    int ox = rem % desc.w_out;

    int c_per_grp_in = desc.c_in / desc.groups;
    int c_per_grp_out = desc.c_out / desc.groups;
    int grp = co / c_per_grp_out;
    int ci_start = grp * c_per_grp_in;
    int fan_in = desc.fan_in; /* c_per_grp_in * kh * kw */
    int stride_p = 2 * fan_in + 2;
    int filter_param_base = desc.xbar_param_off + (desc.untiled ? out_idx : co) * stride_p;

    /* Unique physical silicon die instance ID base for this spatial neuron */
    uint32_t phys_neuron_base = (uint32_t)(layer_id * 10000000u + 5000000u + out_idx * stride_p);

    float vdd = vdd_k[k], tk = temp_k[k], ut = ut_k[k];
    float dT = tk - 300.15f;
    float mu_fac = powf(tk / 300.15f, tech.mu_temp_exp);
    float dv_gp = dvth_gp[k], dv_gn = dvth_gn[k];
    float db_gp = dbeta_gp[k], db_gn = dbeta_gn[k];
    float dv_vdd = (dv_vdd_pkb != NULL) ? dv_vdd_pkb[pkb] : 0.0f;
    float dv_vss = (dv_vss_pkb != NULL) ? dv_vss_pkb[pkb] : 0.0f;
    float vdd_e = fmaxf(vdd - dv_vdd, 0.55f * vdd);
    float vss_e = fminf(dv_vss, 0.35f * vdd);
    if (vdd_e - vss_e < 0.40f * vdd) { vdd_e = 0.70f * vdd; vss_e = 0.30f * vdd; }

    float rw_unit = 0.0f, r_via_eff = 0.0f, rd_stub = 0.0f, rs_stub = 0.0f;
    if (use_wires) {
        rw_unit = tech.r_wire_ohm_per_um * rho_wire[k] * (1.0f + tech.alpha_metal_temp * dT);
        if (rw_unit < 0.01f * tech.r_wire_ohm_per_um) rw_unit = 0.01f * tech.r_wire_ohm_per_um;
        r_via_eff = tech.r_via_ohm * rho_wire[k];
        rd_stub = rw_unit * desc.stub_um + r_via_eff;
        rs_stub = rw_unit * 2.0f + r_via_eff;
    }

    int n_in_tot = desc.c_in * desc.h_in * desc.w_in;
    const float *x_ptr = input_per_p ? &x_in[pkb * n_in_tot] : &x_in[(k * B + b) * n_in_tot];
    const float *xb_ptr = xbar_per_p ? &xbar_in[pkb * n_in_tot] : &xbar_in[(k * B + b) * n_in_tot];

    int kh_kw = desc.kh * desc.kw;
    int hw_in = desc.h_in * desc.w_in;

    constexpr int ARR_SZ = (MAX_REG_SLOTS > 0) ? MAX_REG_SLOTS : 1;
    float c_xv[ARR_SZ], c_xbv[ARR_SZ];
    uint8_t c_ap[ARR_SZ], c_an[ARR_SZ];
    float c_vth_p[ARR_SZ], c_isp_p[ARR_SZ], c_lam_p[ARR_SZ];
    float c_vth_n[ARR_SZ], c_isp_n[ARR_SZ], c_lam_n[ARR_SZ];
    float cj_cached = 0.0f;

    /* Also cache lane 0 bias devices outside Newton loop */
    uint8_t b_ap = 0, b_an = 0;
    float b_vth_p = 0, b_isp_p = 0, b_lam_p = 0;
    float b_vth_n = 0, b_isp_n = 0, b_lam_n = 0;
    if (lane == 0) {
        int mbp = filter_param_base + 2 * fan_in;
        b_ap = active_mask[mbp];
        if (b_ap) {
            float w, l;
            cget_wl(1, p, mbp, base_lw, base_ll, es_mask, es_sigma, es_seed, perturb_start, perturb_end, tech, &w, &l);
            cresolve_pvt(1, w, l, k, phys_neuron_base + (uint32_t)(2 * fan_in), pvt_seed, pvt_scale,
                         dT, mu_fac, ut, dv_gp, db_gp, tech, &b_vth_p, &b_isp_p, &b_lam_p);
            cj_cached += cget_cdd(1, l, tech.c_j_f_per_um) * w;
        }
        int mbn = filter_param_base + 2 * fan_in + 1;
        b_an = active_mask[mbn];
        if (b_an) {
            float w, l;
            cget_wl(0, p, mbn, base_lw, base_ll, es_mask, es_sigma, es_seed, perturb_start, perturb_end, tech, &w, &l);
            cresolve_pvt(0, w, l, k, phys_neuron_base + (uint32_t)(2 * fan_in + 1), pvt_seed, pvt_scale,
                         dT, mu_fac, ut, dv_gn, db_gn, tech, &b_vth_n, &b_isp_n, &b_lam_n);
            cj_cached += cget_cdd(0, l, tech.c_j_f_per_um) * w;
        }
    }

    int n_slots = 0;
    if constexpr (MAX_REG_SLOTS > 0) {
        for (int f = lane; f < fan_in; f += 32) {
            int ci_rel = f / kh_kw;
            int k_rem = f % kh_kw;
            int ky = k_rem / desc.kw;
            int kx = k_rem % desc.kw;
            int iy = oy * desc.stride - desc.pad + ky;
            int ix = ox * desc.stride - desc.pad + kx;
            float xv = 0.0f, xbv = vdd;
            if (iy >= 0 && iy < desc.h_in && ix >= 0 && ix < desc.w_in) {
                int in_idx = (ci_start + ci_rel) * hw_in + iy * desc.w_in + ix;
                xv = x_ptr[in_idx];
                xbv = xb_ptr[in_idx];
            }
            c_xv[n_slots] = xv;
            c_xbv[n_slots] = xbv;
            int mp = filter_param_base + 2 * f;
            c_ap[n_slots] = active_mask[mp];
            if (c_ap[n_slots]) {
                float w, l;
                cget_wl(1, p, mp, base_lw, base_ll, es_mask, es_sigma, es_seed, perturb_start, perturb_end, tech, &w, &l);
                cresolve_pvt(1, w, l, k, phys_neuron_base + (uint32_t)(2 * f), pvt_seed, pvt_scale,
                             dT, mu_fac, ut, dv_gp, db_gp, tech,
                             &c_vth_p[n_slots], &c_isp_p[n_slots], &c_lam_p[n_slots]);
                cj_cached += cget_cdd(1, l, tech.c_j_f_per_um) * w;
            }
            int mn = filter_param_base + 2 * f + 1;
            c_an[n_slots] = active_mask[mn];
            if (c_an[n_slots]) {
                float w, l;
                cget_wl(0, p, mn, base_lw, base_ll, es_mask, es_sigma, es_seed, perturb_start, perturb_end, tech, &w, &l);
                cresolve_pvt(0, w, l, k, phys_neuron_base + (uint32_t)(2 * f + 1), pvt_seed, pvt_scale,
                             dT, mu_fac, ut, dv_gn, db_gn, tech,
                             &c_vth_n[n_slots], &c_isp_n[n_slots], &c_lam_n[n_slots]);
                cj_cached += cget_cdd(0, l, tech.c_j_f_per_um) * w;
            }
            n_slots++;
        }
    }

    float vo = 0.5f * (vdd_e + vss_e), v_lo = vss_e, v_hi = vdd_e;
    int converged = 0;
    float final_g_out = tech.gmin;
    float final_i_vdd = 0.0f;
    float final_c_j = 0.0f;
    float final_f_mid = 0.0f;

    for (int it = 0; it < 24; ++it) {
        float f_loc = 0.0f, df_loc = 0.0f, ivdd_loc = 0.0f;
        float cj_loc = (it == 0) ? cj_cached : 0.0f;

        if constexpr (MAX_REG_SLOTS > 0) {
            #pragma unroll
            for (int sl = 0; sl < MAX_REG_SLOTS; ++sl) {
                if (sl >= n_slots) break;
                if (c_ap[sl]) {
                    float ids, dd;
                    cekv_wire_r(1, c_xbv[sl], vo, vdd_e, rd_stub, rs_stub,
                                c_vth_p[sl], tech.n_slope_p, c_isp_p[sl], c_lam_p[sl], ut, vdd, &ids, &dd);
                    f_loc += ids; df_loc += dd; ivdd_loc += fabsf(ids);
                }
                if (c_an[sl]) {
                    float ids, dd;
                    cekv_wire_r(0, c_xv[sl], vo, vss_e, rd_stub, rs_stub,
                                c_vth_n[sl], tech.n_slope_n, c_isp_n[sl], c_lam_n[sl], ut, vdd, &ids, &dd);
                    f_loc += ids; df_loc += dd;
                }
            }
        } else {
            for (int f = lane; f < fan_in; f += 32) {
                int ci_rel = f / kh_kw;
                int k_rem = f % kh_kw;
                int ky = k_rem / desc.kw;
                int kx = k_rem % desc.kw;
                int iy = oy * desc.stride - desc.pad + ky;
                int ix = ox * desc.stride - desc.pad + kx;

                float x_val = vss_e, xb_val = vdd_e;
                if (iy >= 0 && iy < desc.h_in && ix >= 0 && ix < desc.w_in) {
                    int in_idx = (ci_start + ci_rel) * hw_in + iy * desc.w_in + ix;
                    x_val = x_ptr[in_idx];
                    xb_val = xb_ptr[in_idx];
                }

                int mp = filter_param_base + 2 * f;
                if (active_mask[mp]) {
                    float w, l, vth, isp, lam, ids, dd;
                    cget_wl(1, p, mp, base_lw, base_ll, es_mask, es_sigma, es_seed, perturb_start, perturb_end, tech, &w, &l);
                    cresolve_pvt(1, w, l, k, phys_neuron_base + (uint32_t)(2 * f), pvt_seed, pvt_scale,
                                 dT, mu_fac, ut, dv_gp, db_gp, tech, &vth, &isp, &lam);
                    cekv_wire_r(1, xb_val, vo, vdd_e, rd_stub, rs_stub, vth, tech.n_slope_p, isp, lam, ut, vdd, &ids, &dd);
                    f_loc += ids; df_loc += dd; ivdd_loc += fabsf(ids);
                    if (it == 0) cj_loc += cget_cdd(1, l, tech.c_j_f_per_um) * w;
                }
                int mn = filter_param_base + 2 * f + 1;
                if (active_mask[mn]) {
                    float w, l, vth, isp, lam, ids, dd;
                    cget_wl(0, p, mn, base_lw, base_ll, es_mask, es_sigma, es_seed, perturb_start, perturb_end, tech, &w, &l);
                    cresolve_pvt(0, w, l, k, phys_neuron_base + (uint32_t)(2 * f + 1), pvt_seed, pvt_scale,
                                 dT, mu_fac, ut, dv_gn, db_gn, tech, &vth, &isp, &lam);
                    cekv_wire_r(0, x_val, vo, vss_e, rd_stub, rs_stub, vth, tech.n_slope_n, isp, lam, ut, vdd, &ids, &dd);
                    f_loc += ids; df_loc += dd;
                    if (it == 0) cj_loc += cget_cdd(0, l, tech.c_j_f_per_um) * w;
                }
            }
        }

        if (desc.skip_fan_in > 0 && skip_x_in != NULL && skip_xbar_in != NULL) {
            const float *sx_ptr = &skip_x_in[(k * B + b) * desc.skip_fan_in];
            const float *sxb_ptr = &skip_xbar_in[pkb * desc.skip_fan_in];
            int sk_base = desc.skip_param_off + out_idx * (2 * desc.skip_fan_in);
            uint32_t phys_skip_base = (uint32_t)(90000000u + out_idx * (2 * desc.skip_fan_in));
            for (int f = lane; f < desc.skip_fan_in; f += 32) {
                int mp = sk_base + 2 * f;
                if (active_mask[mp]) {
                    float w, l, vth, isp, lam, ids, dd;
                    cget_wl(1, p, mp, base_lw, base_ll, es_mask, es_sigma, es_seed, perturb_start, perturb_end, tech, &w, &l);
                    cresolve_pvt(1, w, l, k, phys_skip_base + (uint32_t)(2 * f), pvt_seed, pvt_scale,
                                 dT, mu_fac, ut, dv_gp, db_gp, tech, &vth, &isp, &lam);
                    cekv_wire_r(1, sxb_ptr[f], vo, vdd_e, rd_stub, rs_stub, vth, tech.n_slope_p, isp, lam, ut, vdd, &ids, &dd);
                    f_loc += ids; df_loc += dd; ivdd_loc += fabsf(ids);
                    if (it == 0) cj_loc += cget_cdd(1, l, tech.c_j_f_per_um) * w;
                }
                int mn = sk_base + 2 * f + 1;
                if (active_mask[mn]) {
                    float w, l, vth, isp, lam, ids, dd;
                    cget_wl(0, p, mn, base_lw, base_ll, es_mask, es_sigma, es_seed, perturb_start, perturb_end, tech, &w, &l);
                    cresolve_pvt(0, w, l, k, phys_skip_base + (uint32_t)(2 * f + 1), pvt_seed, pvt_scale,
                                 dT, mu_fac, ut, dv_gn, db_gn, tech, &vth, &isp, &lam);
                    cekv_wire_r(0, sx_ptr[f], vo, vss_e, rd_stub, rs_stub, vth, tech.n_slope_n, isp, lam, ut, vdd, &ids, &dd);
                    f_loc += ids; df_loc += dd;
                    if (it == 0) cj_loc += cget_cdd(0, l, tech.c_j_f_per_um) * w;
                }
            }
        }

        if (lane == 0) {
            if (b_ap) {
                float ids, dd;
                cekv_wire_r(1, vss_e, vo, vdd_e, rd_stub, rs_stub, b_vth_p, tech.n_slope_p, b_isp_p, b_lam_p, ut, vdd, &ids, &dd);
                f_loc += ids; df_loc += dd; ivdd_loc += fabsf(ids);
            }
            if (b_an) {
                float ids, dd;
                cekv_wire_r(0, vdd_e, vo, vss_e, rd_stub, rs_stub, b_vth_n, tech.n_slope_n, b_isp_n, b_lam_n, ut, vdd, &ids, &dd);
                f_loc += ids; df_loc += dd;
            }
            f_loc += tech.gmin * (vo - vss_e);
            df_loc += tech.gmin;
        }

        unsigned mask = 0xffffffffu;
        for (int offset = 16; offset > 0; offset >>= 1) {
            f_loc += __shfl_down_sync(mask, f_loc, offset);
            df_loc += __shfl_down_sync(mask, df_loc, offset);
            ivdd_loc += __shfl_down_sync(mask, ivdd_loc, offset);
            if (it == 0) cj_loc += __shfl_down_sync(mask, cj_loc, offset);
        }
        if (it == 0 && lane == 0) { final_c_j = cj_loc; final_f_mid = fabsf(f_loc); }

        int done = 0;
        if (lane == 0) {
            if (f_loc < 0.0f) { if (vo > v_lo) v_lo = vo; }
            else              { if (vo < v_hi) v_hi = vo; }
            float dv = -f_loc / fmaxf(df_loc, 1e-15f);
            float vn = vo + dv;
            if (vn <= v_lo || vn >= v_hi || fabsf(dv) > 0.35f) {
                vn = 0.5f * (v_lo + v_hi);
            }
            float step = vn - vo;
            vo = vn;
            final_g_out = fmaxf(df_loc, tech.gmin);
            final_i_vdd = ivdd_loc;
            if (it > 0 && ((v_hi - v_lo) < 2e-4f || (fabsf(step) < 1e-4f && fabsf(f_loc) <= 1e-12f + 1e-4f * ivdd_loc))) {
                converged = 1;
                done = 1;
            }
        }
        vo = __shfl_sync(mask, vo, 0);
        done = __shfl_sync(mask, done, 0);
        if (done) break;
    }

    if (lane == 0) {
        /* Physically pruned spatial neuron (0 active MOSFETs): hard-tied to GND, 0 power, 0 cap, 0 delay! */
        if (final_c_j <= 0.0f) {
            v_out[pkb * n_out + out_idx] = 0.0f;
            return;
        }
        float vo_eq = vo;
        if (c_lut.sigma_sim_v > 0.0f && pvt_scale > 0.0f) {
            uint32_t s_seed = pvt_seed + (uint32_t)k * 0x517cc1b7u + (uint32_t)b * 0x9e3779b9u;
            vo += c_lut.sigma_sim_v * crand_normal(s_seed, (uint32_t)(layer_id * 100003 + out_idx), 8u);
            if (vo < vss_e) vo = vss_e;
            if (vo > vdd_e) vo = vdd_e;
        }
        v_out[pkb * n_out + out_idx] = vo;
        atomicAdd(&p_stat_pkb[pkb], final_i_vdd * vdd);
        if (!converged) conv_pkb[pkb] = 0;

        float c_out_ld = (out_load_layer != NULL) ? out_load_layer[out_idx] : desc.out_load_cap;
        float c_tot = final_c_j + c_out_ld;
        float rw_net = 0.0f;
        float temp_r_mult = fmaxf(0.5f, 1.0f + tech.alpha_metal_temp * dT) * rho_wire[k];
        float tau3;
        if (c_lut.layout_rc_mode && use_wires && desc.c_out_wire_f > 0.0f) {
            /* Exact L-section Elmore 1-pole time constant (summing rail + inter-layer bridge!) */
            float c_wire_tot = desc.c_out_wire_f * cap_wire_mult[k];
            c_tot += c_wire_tot;
            float r_rail_e = desc.r_out_rail_ohm * temp_r_mult;
            float r_br_e = desc.r_bridge_ohm * temp_r_mult;
            float c_br_e = desc.c_bridge_f * cap_wire_mult[k];
            tau3 = (1.0f / final_g_out + r_rail_e) * c_tot + r_br_e * (0.5f * c_br_e + c_out_ld);
            if (c_lut.delay_scale > 0.0f) tau3 *= c_lut.delay_scale;
            if (tau3 > tech.t_settle_cap_s) tau3 = tech.t_settle_cap_s;
            if (tau_neuron_pkbo != NULL) {
                tau_neuron_pkbo[pkb * n_out + out_idx] = tau3;
            } else {
                atomicMax((unsigned int *)&tau_layer_pkb[pkb], __float_as_uint(tau3));
            }
        } else {
            if (use_wires) {
                c_tot += (desc.c_out_wire_f > 0.0f ? desc.c_out_wire_f : tech.c_wire_f_per_um * desc.out_wire_um) * cap_wire_mult[k];
                rw_net = (desc.r_out_rail_ohm > 0.0f) ? (desc.r_out_rail_ohm * temp_r_mult) : (rw_unit * desc.out_wire_um);
            }
            float smult = (c_lut.t_settle_mult > 0.0f) ? c_lut.t_settle_mult : 2.995732f;
            float r_eff = smult / final_g_out + smult * rw_net;
            if (c_lut.k_slew > 0.0f) {
                float dv_mid = fabsf(0.5f * (vdd_e + vss_e) - vo_eq);
                if (dv_mid > 0.05f * vdd && final_f_mid > 1e-15f) {
                    float g_chord = final_f_mid / dv_mid;
                    float r_extra = fmaxf(0.0f, 1.0f / g_chord - 1.0f / final_g_out);
                    r_eff += (0.95f * c_lut.k_slew) * r_extra;
                }
            }
            tau3 = r_eff * c_tot;
            /* Skip completely silent dark spatial background pixels (vo_eq < 1% Vdd & negligible current) */
            int is_dead_bg = (desc.h_out * desc.w_out > 1 && vo_eq < 0.01f * vdd && final_i_vdd < 1e-9f);
            if (!is_dead_bg) {
                if (c_lut.delay_scale > 0.0f) tau3 *= c_lut.delay_scale;
                if (tau3 > tech.t_settle_cap_s) tau3 = tech.t_settle_cap_s;
                atomicMax((unsigned int *)&tau_layer_pkb[pkb], __float_as_uint(tau3));
            }
        }
    }
}

__global__ void reduce_xbar_tau_p90_kernel(
    int P, int K, int B, int n_out,
    const float *v_out,
    const float *tau_neuron_pkbo,
    const float *vdd_k,
    float *tau_layer_pkb
) {
    int pkb = blockIdx.x * blockDim.x + threadIdx.x;
    if (pkb >= P * K * B) return;
    int b = pkb % B;
    int pk = pkb / B;
    int k = pk % K;
    float vdd = vdd_k[k];
    int b_prev = (B > 1) ? ((b > 0) ? (b - 1) : (B - 1)) : b;
    int pkb_prev = pk * B + b_prev;
    const float *vo_cur = &v_out[pkb * n_out];
    const float *vo_prv = &v_out[pkb_prev * n_out];
    const float *tn = &tau_neuron_pkbo[pkb * n_out];

    /* Collect switching neurons (|dV| >= 5% Vdd) and compute exact 90th-percentile 1-pole tau! */
    float vals[256];
    int cnt = 0;
    int cap = (n_out < 256) ? n_out : 256;
    for (int i = 0; i < cap; ++i) {
        if (B == 1 || fabsf(vo_cur[i] - vo_prv[i]) >= 0.05f * vdd) {
            vals[cnt++] = tn[i];
        }
    }
    if (cnt == 0) {
        float mx = 0.0f;
        for (int i = 0; i < cap; ++i) if (tn[i] > mx) mx = tn[i];
        tau_layer_pkb[pkb] = mx;
        return;
    }
    /* Selection of k_p90-th smallest via partial insertion sort (cnt <= 64 -> <1us!) */
    for (int i = 1; i < cnt; ++i) {
        float key = vals[i];
        int j = i - 1;
        while (j >= 0 && vals[j] > key) {
            vals[j + 1] = vals[j];
            --j;
        }
        vals[j + 1] = key;
    }
    int idx90 = (int)floorf(0.95f * (float)(cnt - 1) + 0.5f);
    if (idx90 >= cnt) idx90 = cnt - 1;
    tau_layer_pkb[pkb] = vals[idx90];
}

__global__ void update_pdn_ir_kernel(
    int P, int K, int B, int n_layers,
    const float *p_stat_pkb,
    const float *vdd_k,
    const float *temp_k,
    const float *rho_wire,
    float alpha_metal_temp,
    float r_vdd_l0, float r_vss_l0,
    float r_vdd_l1, float r_vss_l1,
    float r_vdd_l2, float r_vss_l2,
    float *dv_vdd_lpkb,
    float *dv_vss_lpkb
) {
    int pkb = blockIdx.x * blockDim.x + threadIdx.x;
    int total = P * K * B;
    if (pkb >= total) return;
    int pk = pkb / B;
    int k = pk % K;
    float vdd = vdd_k[k];
    float i_chip = p_stat_pkb[pkb] / fmaxf(vdd, 0.1f);
    float temp_m = fmaxf(0.5f, 1.0f + alpha_metal_temp * (temp_k[k] - 300.15f)) * rho_wire[k];
    float rvdd[3] = {r_vdd_l0, r_vdd_l1, r_vdd_l2};
    float rvss[3] = {r_vss_l0, r_vss_l1, r_vss_l2};
    for (int l = 0; l < n_layers && l < 3; ++l) {
        float dvp = fminf(i_chip * rvdd[l] * temp_m, 0.25f * vdd);
        float dvn = fminf(i_chip * rvss[l] * temp_m, 0.25f * vdd);
        dv_vdd_lpkb[l * total + pkb] = dvp;
        dv_vss_lpkb[l * total + pkb] = dvn;
    }
}

__global__ void conv_edyn_kernel(
    int P, int K, int B, int W_nodes,
    const float *v_pkbw,
    float c_base_scalar, float wire_um_scalar, float c_wire_override_f,
    int use_wires, float c_wire_f_per_um, const float *cap_wire_mult,
    float *e_dyn_pk
) {
    int pk = blockIdx.x;
    int i = blockIdx.y * blockDim.x + threadIdx.x;
    if (pk >= P * K || i >= W_nodes || B <= 1) return;
    int k = pk % K;
    float c_w = (c_wire_override_f > 0.0f) ? c_wire_override_f : (c_wire_f_per_um * wire_um_scalar);
    float ci = c_base_scalar + (use_wires ? (c_w * cap_wire_mult[k]) : 0.0f);
    if (ci <= 0.0f) return;

    float mean = 0.0f;
    for (int b = 0; b < B; ++b) mean += v_pkbw[(pk * B + b) * W_nodes + i];
    mean /= (float)B;
    float var = 0.0f;
    for (int b = 0; b < B; ++b) {
        float dv = v_pkbw[(pk * B + b) * W_nodes + i] - mean;
        var += dv * dv;
    }
    var /= (float)B;
    atomicAdd(&e_dyn_pk[pk], ci * var);
}

__global__ void broadcast_prefix_kernel(
    int P, int K, int B, int n_tau_prefix,
    float *p_stat, float *tau_layers, uint8_t *conv_pkb, float *e_dyn
) {
    int pkb = blockIdx.x * blockDim.x + threadIdx.x;
    int kb_stride = K * B;
    int total_pkb = P * kb_stride;
    if (pkb < total_pkb) {
        int p = pkb / kb_stride;
        if (p > 0) {
            int src = pkb % kb_stride;
            p_stat[pkb] = p_stat[src];
            conv_pkb[pkb] = conv_pkb[src];
            for (int t = 0; t < n_tau_prefix; ++t) {
                tau_layers[t * total_pkb + pkb] = tau_layers[t * total_pkb + src];
            }
        }
    }
    if (pkb < P * K) {
        int p = pkb / K;
        if (p > 0) e_dyn[pkb] = e_dyn[pkb % K];
    }
}

__global__ void broadcast_p0_buf_kernel(
    int P, int K, int B, int n_feat, float *buf
) {
    int kb = K * B;
    long long total = (long long)(P - 1) * (long long)kb * (long long)n_feat;
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total) return;
    int feat = (int)(tid % n_feat);
    long long pkb_rel = tid / n_feat;
    int kb_idx = (int)(pkb_rel % kb);
    long long dst_pkb = (long long)kb + pkb_rel;
    buf[dst_pkb * (long long)n_feat + feat] = buf[(long long)kb_idx * (long long)n_feat + feat];
}

__global__ void conv_agg_kernel(
    int P, int K, int B, int C_out, int n_layers_total,
    const float *v_out_final,
    const int64_t *y_true_b,
    const float *vdd_k,
    const float *p_stat_pkb,
    const float *tau_layers_pkb,
    const uint8_t *conv_pkb,
    const float *e_dyn_pk,
    float logit_scale, float t_clk_s,
    const float *base_v_bc, float res_beta,
    float *out_ce, float *out_std, float *out_acc, float *out_wacc,
    float *out_conv, float *out_e, float *out_p, float *out_d,
    float *out_class_loss
) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= P) return;

    double sum_ce = 0.0, sum_ce2 = 0.0, sum_acc = 0.0, worst_acc = 1.0;
    double sum_conv = 0.0, sum_p = 0.0, sum_d = 0.0, sum_e = 0.0;
    double max_ce_k = 0.0;
    double cls_loss[16], cls_max[16];
    for (int c = 0; c < C_out && c < 16; ++c) { cls_loss[c] = 0.0; cls_max[c] = 0.0; }
    int stride_layer = P * K * B;
    int use_res = (base_v_bc != NULL && res_beta > 0.0f);

    for (int k = 0; k < K; ++k) {
        float vdd = vdd_k[k];
        double ce_k = 0.0, acc_k = 0.0, p_k = 0.0, d_k = 0.0, max_d_k = 0.0;
        double cls_k[16];
        for (int c = 0; c < C_out && c < 16; ++c) cls_k[c] = 0.0;
        for (int b = 0; b < B; ++b) {
            int pkb = (p * K + k) * B + b;
            const float *vo = &v_out_final[pkb * C_out];
            float max_l = -1e30f, best_v = -1e30f;
            int best_c = 0;
            for (int c = 0; c < C_out; ++c) {
                float vn = vo[c] / vdd;
                if (use_res) vn = (1.0f - res_beta) * vn + res_beta * base_v_bc[b * C_out + c];
                float l = logit_scale * vn;
                if (l > max_l) max_l = l;
                if (vn > best_v) { best_v = vn; best_c = c; }
            }
            float se = 0.0f;
            int yt = (int)y_true_b[b];
            float vn_yt = vo[yt] / vdd;
            if (use_res) vn_yt = (1.0f - res_beta) * vn_yt + res_beta * base_v_bc[b * C_out + yt];
            for (int c = 0; c < C_out; ++c) {
                float vn = vo[c] / vdd;
                if (use_res) vn = (1.0f - res_beta) * vn + res_beta * base_v_bc[b * C_out + c];
                se += expf(logit_scale * vn - max_l);
                if (out_class_loss != NULL && c < 16) {
                    /* Independent per-class smooth margin loss (10x ES SNR!) */
                    float s_c = logit_scale * (vn - 0.5f);
                    float y_pm = (c == yt) ? 1.0f : -1.0f;
                    float cw = (c == yt) ? 3.5f : 1.0f;
                    float z = -y_pm * s_c;
                    float sp = (z > 0.0f) ? (z + log1pf(expf(-z))) : log1pf(expf(z));
                    cls_k[c] += (double)(cw * sp);
                }
            }
            ce_k += (double)(logf(se) - (logit_scale * vn_yt - max_l));
            if (best_c == yt) acc_k += 1.0;
            sum_conv += (double)conv_pkb[pkb];
            p_k += (double)p_stat_pkb[pkb];
            double t_kb = 0.0;
            if (c_lut.layout_rc_mode) {
                double s1 = 0.0, s2 = 0.0;
                for (int ly = 0; ly < n_layers_total; ++ly) {
                    double tl = (double)tau_layers_pkb[ly * stride_layer + pkb];
                    s1 += tl;
                    s2 += tl * tl;
                }
                t_kb = s1 + (2.99573227 - 1.0) * sqrt(s2);
            } else {
                for (int ly = 0; ly < n_layers_total; ++ly) t_kb += (double)tau_layers_pkb[ly * stride_layer + pkb];
                if (!c_lut.enabled && t_kb < (double)t_clk_s) t_kb = (double)t_clk_s;
            }
            d_k += t_kb;
            if (t_kb > max_d_k) max_d_k = t_kb;
        }
        ce_k /= (double)B; acc_k /= (double)B; p_k /= (double)B; d_k /= (double)B;
        double a_tclk = (double)c_lut.tclk_max_alpha;
        double d_eff = (a_tclk > 0.0 && B > 1) ? ((1.0 - a_tclk) * d_k + a_tclk * max_d_k) : d_k;
        if (ce_k > max_ce_k) max_ce_k = ce_k;
        for (int c = 0; c < C_out && c < 16; ++c) {
            double ck_m = cls_k[c] / (double)B;
            cls_loss[c] += ck_m;
            if (ck_m > cls_max[c]) cls_max[c] = ck_m;
        }
        sum_ce += ce_k; sum_ce2 += ce_k * ce_k;
        sum_acc += acc_k;
        if (acc_k < worst_acc) worst_acc = acc_k;
        sum_p += p_k; sum_d += d_eff;
        sum_e += (double)e_dyn_pk[p * K + k] + p_k * d_eff;
    }

    double m_ce = sum_ce / (double)K;
    double v_ce = (sum_ce2 / (double)K) - m_ce * m_ce;
    if (v_ce < 0.0) v_ce = 0.0;
    double cvar_a = (K > 1 && c_lut.cvar_alpha > 0.0f) ? (double)c_lut.cvar_alpha : 0.0;
    out_ce[p] = (float)((1.0 - cvar_a) * m_ce + cvar_a * max_ce_k);
    out_std[p] = (K > 1) ? (float)sqrt(v_ce) : 0.0f;
    out_acc[p] = (float)(sum_acc / (double)K);
    out_wacc[p] = (float)worst_acc;
    out_conv[p] = (float)(sum_conv / (double)(K * B));
    out_e[p] = (float)((sum_e / (double)K) * 1e15);
    out_p[p] = (float)((sum_p / (double)K) * 1e6);
    out_d[p] = (float)((sum_d / (double)K) * 1e9);
    if (out_class_loss != NULL) {
        double inv_k = 1.0 / (double)K;
        for (int c = 0; c < C_out && c < 16; ++c) {
            double m_c = cls_loss[c] * inv_k;
            out_class_loss[p * C_out + c] = (float)((1.0 - cvar_a) * m_c + cvar_a * cls_max[c]);
        }
    }
}

__global__ void conv_adam_es_per_class_kernel(
    int M_params, int n_pairs, int C_out, int last_xbar_off, int last_stride_p,
    const uint8_t *active_mask,
    const uint8_t *es_mask,
    const float *diff_pairs_pc, /* [n_pairs * C_out] */
    const float *diff_pairs_global, /* [n_pairs] for inverters / shared params */
    float es_sigma, uint32_t es_seed,
    int perturb_start, int perturb_end,
    float lr, float beta1, float beta2, int step_t,
    ConvGpuTech tech,
    float *log_w, float *log_l,
    float *m_w, float *v_w,
    float *m_l, float *v_l
) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M_params || !active_mask[m] || (es_mask != NULL && !es_mask[m]) || m < perturb_start || m >= perturb_end) return;

    int cls = -1;
    if (m >= last_xbar_off && last_stride_p > 0) {
        int c_id = (m - last_xbar_off) / last_stride_p;
        if (c_id >= 0 && c_id < C_out) cls = c_id;
    }

    float gw = 0.0f, gl = 0.0f;
    for (int k = 0; k < n_pairs; ++k) {
        float d = (cls >= 0) ? diff_pairs_pc[k * C_out + cls] : diff_pairs_global[k];
        uint32_t p_seed = es_seed + (uint32_t)k * 0x9e3779b1u;
        gw += d * crand_normal(p_seed, (uint32_t)m, 1u);
        gl += d * crand_normal(p_seed, (uint32_t)m, 2u);
    }
    float inv = 1.0f / ((float)n_pairs * es_sigma);
    gw *= inv; gl *= inv;

    float mw = beta1 * m_w[m] + (1.0f - beta1) * gw;
    float vw = beta2 * v_w[m] + (1.0f - beta2) * gw * gw;
    float ml = beta1 * m_l[m] + (1.0f - beta1) * gl;
    float vl = beta2 * v_l[m] + (1.0f - beta2) * gl * gl;
    m_w[m] = mw; v_w[m] = vw; m_l[m] = ml; v_l[m] = vl;

    float bc1 = 1.0f - powf(beta1, (float)step_t);
    float bc2 = 1.0f - powf(beta2, (float)step_t);
    float lw = log_w[m] + lr * (mw / bc1) / (sqrtf(vw / bc2) + 1e-8f);
    float ll = log_l[m] + lr * (ml / bc1) / (sqrtf(vl / bc2) + 1e-8f);
    float lw_lo = (c_lut.ro_param_off > 0 && m >= c_lut.ro_param_off && c_lut.ro_log_w_min > tech.log_w_min)
                      ? c_lut.ro_log_w_min : tech.log_w_min;
    if (lw < lw_lo) lw = lw_lo;
    if (lw > tech.log_w_max) lw = tech.log_w_max;
    if (ll < tech.log_l_min) ll = tech.log_l_min;
    if (ll > tech.log_l_max) ll = tech.log_l_max;
    log_w[m] = lw;
    log_l[m] = ll;
}

__global__ void conv_adam_es_kernel(
    int M_params, int n_pairs,
    const uint8_t *active_mask,
    const uint8_t *es_mask,
    const float *diff_pairs,
    float es_sigma, uint32_t es_seed,
    int perturb_start, int perturb_end,
    float lr, float beta1, float beta2, int step_t,
    ConvGpuTech tech,
    float *log_w, float *log_l,
    float *m_w, float *v_w,
    float *m_l, float *v_l
) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M_params || !active_mask[m] || (es_mask != NULL && !es_mask[m]) || m < perturb_start || m >= perturb_end) return;

    float gw = 0.0f, gl = 0.0f;
    for (int k = 0; k < n_pairs; ++k) {
        float d = diff_pairs[k];
        uint32_t p_seed = es_seed + (uint32_t)k * 0x9e3779b1u;
        gw += d * crand_normal(p_seed, (uint32_t)m, 1u);
        gl += d * crand_normal(p_seed, (uint32_t)m, 2u);
    }
    float inv = 1.0f / ((float)n_pairs * es_sigma);
    gw *= inv; gl *= inv;

    float mw = beta1 * m_w[m] + (1.0f - beta1) * gw;
    float vw = beta2 * v_w[m] + (1.0f - beta2) * gw * gw;
    float ml = beta1 * m_l[m] + (1.0f - beta1) * gl;
    float vl = beta2 * v_l[m] + (1.0f - beta2) * gl * gl;
    m_w[m] = mw; v_w[m] = vw; m_l[m] = ml; v_l[m] = vl;

    float bc1 = 1.0f - powf(beta1, (float)step_t);
    float bc2 = 1.0f - powf(beta2, (float)step_t);
    float lw = log_w[m] + lr * (mw / bc1) / (sqrtf(vw / bc2) + 1e-8f);
    float ll = log_l[m] + lr * (ml / bc1) / (sqrtf(vl / bc2) + 1e-8f);
    float lw_lo = (c_lut.ro_param_off > 0 && m >= c_lut.ro_param_off && c_lut.ro_log_w_min > tech.log_w_min)
                      ? c_lut.ro_log_w_min : tech.log_w_min;
    if (lw < lw_lo) lw = lw_lo;
    if (lw > tech.log_w_max) lw = tech.log_w_max;
    if (ll < tech.log_l_min) ll = tech.log_l_min;
    if (ll > tech.log_l_max) ll = tech.log_l_max;
    log_w[m] = lw;
    log_l[m] = ll;
}

__global__ void conv_reset_adam_subset_kernel(
    int n_idx, const int *indices,
    float *m_w, float *v_w, float *m_l, float *v_l
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_idx) return;
    int m = indices[i];
    m_w[m] = 0.0f; v_w[m] = 0.0f; m_l[m] = 0.0f; v_l[m] = 0.0f;
}

extern "C" {

typedef struct {
    int n_layers;
    ConvLayerDesc layers[8];
    int total_params;
    int max_feat_size;
    int has_skip;

    uint8_t *d_active;
    uint8_t *d_inv_used;
    float *d_inv_load_cap;
    float *d_out_load_cap;
    int inv_used_off[8];
    int out_site_off[8];
    int total_inv_sites;
    int total_out_sites;
    uint8_t *d_es_mask;
    float *d_lw, *d_ll, *d_mw, *d_vw, *d_ml, *d_vl;

    int cap_PKB, cap_PK, cap_KB, cap_P, cap_K, cap_B, cap_pairs;
    size_t cap_buf_elems;
    float *d_x_in, *d_buf_a, *d_buf_b, *d_xbar_tmp, *d_xbar_l0;
    int64_t *d_y_true;
    float *d_temp_k, *d_vdd_k, *d_ut_k, *d_dvth_gn, *d_dvth_gp, *d_dbeta_gn, *d_dbeta_gp;
    float *d_rho_wire, *d_cap_wire_mult;
    float *d_p_stat, *d_tau_layers, *d_e_dyn;
    float *d_tau_neurons, *d_dv_vdd, *d_dv_vss;
    size_t cap_tau_neurons;
    float last_ir_vdd_mv, last_ir_vss_mv;
    uint8_t *d_conv;
    float *d_out_ce, *d_out_std, *d_out_acc, *d_out_wacc, *d_out_conv, *d_out_e, *d_out_p, *d_out_d;
    float *d_out_class_loss;
    float *d_diff_pairs, *d_diff_pairs_pc;
    float *d_base_v_bc;
    int cap_base_v_bc;
    float res_beta;
    int last_P, last_C_out;
} CudaConvHandle;

static void ensure_conv_scratch(CudaConvHandle *h, int P, int K, int B, int n_pairs, int max_p_feat) {
    int pkb = P * K * B;
    size_t need_buf_elems = (size_t)K * B * (size_t)h->max_feat_size;
    size_t p_buf_elems = (size_t)pkb * (size_t)max_p_feat;
    if (p_buf_elems > need_buf_elems) need_buf_elems = p_buf_elems;
    if (need_buf_elems > h->cap_buf_elems) {
        if (h->d_buf_a) cudaFree(h->d_buf_a);
        if (h->d_buf_b) cudaFree(h->d_buf_b);
        if (h->d_xbar_tmp) cudaFree(h->d_xbar_tmp);
        cudaMalloc(&h->d_buf_a, need_buf_elems * sizeof(float));
        cudaMalloc(&h->d_buf_b, need_buf_elems * sizeof(float));
        cudaMalloc(&h->d_xbar_tmp, need_buf_elems * sizeof(float));
        h->cap_buf_elems = need_buf_elems;
    }
    if (pkb > h->cap_PKB) {
        if (h->d_xbar_l0) cudaFree(h->d_xbar_l0);
        if (h->d_p_stat) cudaFree(h->d_p_stat);
        if (h->d_tau_layers) cudaFree(h->d_tau_layers);
        if (h->d_conv) cudaFree(h->d_conv);
        if (h->has_skip) {
            int in0 = h->layers[0].c_in * h->layers[0].h_in * h->layers[0].w_in;
            cudaMalloc(&h->d_xbar_l0, (size_t)pkb * in0 * sizeof(float));
        }
        cudaMalloc(&h->d_p_stat, (size_t)pkb * sizeof(float));
        cudaMalloc(&h->d_tau_layers, (size_t)(2 * h->n_layers) * pkb * sizeof(float));
        cudaMalloc(&h->d_conv, (size_t)pkb * sizeof(uint8_t));
        if (h->d_dv_vdd) cudaFree(h->d_dv_vdd);
        if (h->d_dv_vss) cudaFree(h->d_dv_vss);
        cudaMalloc(&h->d_dv_vdd, (size_t)(h->n_layers > 3 ? h->n_layers : 3) * pkb * sizeof(float));
        cudaMalloc(&h->d_dv_vss, (size_t)(h->n_layers > 3 ? h->n_layers : 3) * pkb * sizeof(float));
        h->cap_PKB = pkb;
    }
    int max_out_n = 1;
    for (int l = 0; l < h->n_layers; ++l) {
        int no = h->layers[l].c_out * h->layers[l].h_out * h->layers[l].w_out;
        if (no > max_out_n) max_out_n = no;
    }
    size_t need_tn = (size_t)pkb * (size_t)max_out_n;
    if (need_tn > h->cap_tau_neurons) {
        if (h->d_tau_neurons) cudaFree(h->d_tau_neurons);
        cudaMalloc(&h->d_tau_neurons, need_tn * sizeof(float));
        h->cap_tau_neurons = need_tn;
    }
    int in0 = h->layers[0].c_in * h->layers[0].h_in * h->layers[0].w_in;
    if (K * B > h->cap_KB) {
        if (h->d_x_in) cudaFree(h->d_x_in);
        cudaMalloc(&h->d_x_in, (size_t)K * B * in0 * sizeof(float));
        h->cap_KB = K * B;
    }
    if (B > h->cap_B) {
        if (h->d_y_true) cudaFree(h->d_y_true);
        cudaMalloc(&h->d_y_true, (size_t)B * sizeof(int64_t));
        h->cap_B = B;
    }
    if (K > h->cap_K) {
        if (h->d_temp_k) {
            cudaFree(h->d_temp_k); cudaFree(h->d_vdd_k); cudaFree(h->d_ut_k);
            cudaFree(h->d_dvth_gn); cudaFree(h->d_dvth_gp);
            cudaFree(h->d_dbeta_gn); cudaFree(h->d_dbeta_gp);
            cudaFree(h->d_rho_wire); cudaFree(h->d_cap_wire_mult);
        }
        cudaMalloc(&h->d_temp_k, (size_t)K * sizeof(float));
        cudaMalloc(&h->d_vdd_k, (size_t)K * sizeof(float));
        cudaMalloc(&h->d_ut_k, (size_t)K * sizeof(float));
        cudaMalloc(&h->d_dvth_gn, (size_t)K * sizeof(float));
        cudaMalloc(&h->d_dvth_gp, (size_t)K * sizeof(float));
        cudaMalloc(&h->d_dbeta_gn, (size_t)K * sizeof(float));
        cudaMalloc(&h->d_dbeta_gp, (size_t)K * sizeof(float));
        cudaMalloc(&h->d_rho_wire, (size_t)K * sizeof(float));
        cudaMalloc(&h->d_cap_wire_mult, (size_t)K * sizeof(float));
        h->cap_K = K;
    }
    if (P * K > h->cap_PK) {
        if (h->d_e_dyn) cudaFree(h->d_e_dyn);
        cudaMalloc(&h->d_e_dyn, (size_t)P * K * sizeof(float));
        h->cap_PK = P * K;
    }
    if (P > h->cap_P) {
        if (h->d_out_ce) {
            cudaFree(h->d_out_ce); cudaFree(h->d_out_std); cudaFree(h->d_out_acc);
            cudaFree(h->d_out_wacc); cudaFree(h->d_out_conv); cudaFree(h->d_out_e);
            cudaFree(h->d_out_p); cudaFree(h->d_out_d);
            if (h->d_out_class_loss) cudaFree(h->d_out_class_loss);
        }
        cudaMalloc(&h->d_out_ce, (size_t)P * sizeof(float));
        cudaMalloc(&h->d_out_std, (size_t)P * sizeof(float));
        cudaMalloc(&h->d_out_acc, (size_t)P * sizeof(float));
        cudaMalloc(&h->d_out_wacc, (size_t)P * sizeof(float));
        cudaMalloc(&h->d_out_conv, (size_t)P * sizeof(float));
        cudaMalloc(&h->d_out_e, (size_t)P * sizeof(float));
        cudaMalloc(&h->d_out_p, (size_t)P * sizeof(float));
        cudaMalloc(&h->d_out_d, (size_t)P * sizeof(float));
        cudaMalloc(&h->d_out_class_loss, (size_t)P * 16 * sizeof(float));
        h->cap_P = P;
    }
    if (n_pairs > h->cap_pairs) {
        if (h->d_diff_pairs) cudaFree(h->d_diff_pairs);
        if (h->d_diff_pairs_pc) cudaFree(h->d_diff_pairs_pc);
        cudaMalloc(&h->d_diff_pairs, (size_t)n_pairs * sizeof(float));
        cudaMalloc(&h->d_diff_pairs_pc, (size_t)n_pairs * 16 * sizeof(float));
        h->cap_pairs = n_pairs;
    }
}

static BsimLutConst g_h_lut_cached;

static float host_get_cgg(int is_pmos, float l_um) {
    if (!g_h_lut_cached.has_c_gg || g_h_lut_cached.nl <= 0) return -1.0f;
    const float *l_arr = is_pmos ? g_h_lut_cached.l_p : g_h_lut_cached.l_n;
    const float *c_arr = is_pmos ? g_h_lut_cached.c_gg_p : g_h_lut_cached.c_gg_n;
    int best = 0;
    float best_d = fabsf(l_um - l_arr[0]);
    for (int i = 1; i < g_h_lut_cached.nl; ++i) {
        float dd = fabsf(l_um - l_arr[i]);
        if (dd < best_d) { best_d = dd; best = i; }
    }
    return c_arr[best];
}

static float host_quant_w(float log_w_val) {
    float w = expf(log_w_val);
    if (g_h_lut_cached.w_unit_um > 0.0f) {
        float nf = floorf(w / g_h_lut_cached.w_unit_um + 0.5f);
        if (nf < 1.0f) nf = 1.0f;
        w = nf * g_h_lut_cached.w_unit_um;
    }
    return w;
}

static void rebuild_inv_used_and_caps(CudaConvHandle *h, const uint8_t *active, const float *log_w, const float *log_l) {
    if (!h->d_inv_used || h->total_inv_sites <= 0) return;
    uint8_t *mask = (uint8_t *)calloc((size_t)h->total_inv_sites, 1);
    float *inv_cap = (float *)calloc((size_t)h->total_inv_sites, sizeof(float));
    float *out_cap = (float *)calloc((size_t)(h->total_out_sites > 0 ? h->total_out_sites : 1), sizeof(float));
    int has_cgg = (g_h_lut_cached.has_c_gg && log_w != NULL && log_l != NULL);

    for (int l = 0; l < h->n_layers; ++l) {
        ConvLayerDesc d = h->layers[l];
        uint8_t *ml = &mask[h->inv_used_off[l]];
        float *il = &inv_cap[h->inv_used_off[l]];
        float *ol_prev = (l > 0) ? &out_cap[h->out_site_off[l - 1]] : NULL;
        int hw_in = d.h_in * d.w_in;
        int stride_p = 2 * d.fan_in + 2;
        int c_in_g = d.c_in / d.groups;
        int c_out_g = d.c_out / d.groups;
        int kh_kw = d.kh * d.kw;
        for (int co = 0; co < d.c_out; ++co) {
            int g = co / c_out_g;
            int ci0 = g * c_in_g;
            for (int oy = 0; oy < d.h_out; ++oy) {
                for (int ox = 0; ox < d.w_out; ++ox) {
                    int unit = d.untiled ? ((co * d.h_out + oy) * d.w_out + ox) : co;
                    int base = d.xbar_param_off + unit * stride_p;
                    for (int f = 0; f < d.fan_in; ++f) {
                        int mp = base + 2 * f;
                        int mn = mp + 1;
                        if (!active[mp] && !active[mn]) continue;
                        int ci_rel = f / kh_kw;
                        int rem = f % kh_kw;
                        int iy = oy * d.stride - d.pad + (rem / d.kw);
                        int ix = ox * d.stride - d.pad + (rem % d.kw);
                        if (iy >= 0 && iy < d.h_in && ix >= 0 && ix < d.w_in) {
                            int fi = (ci0 + ci_rel) * hw_in + iy * d.w_in + ix;
                            if (active[mp]) {
                                ml[fi] = 1;
                                if (has_cgg) {
                                    float wp = host_quant_w(log_w[mp]);
                                    float cgp = host_get_cgg(1, expf(log_l[mp]));
                                    il[fi] += cgp * wp;
                                }
                            }
                            if (active[mn] && ol_prev != NULL && has_cgg) {
                                float wn = host_quant_w(log_w[mn]);
                                float cgn = host_get_cgg(0, expf(log_l[mn]));
                                ol_prev[fi] += cgn * wn;
                            }
                        }
                    }
                }
            }
        }
        /* Add exact downstream inverter input gate cap onto previous layer's neuron output load! */
        if (l > 0 && ol_prev != NULL && has_cgg) {
            int n_in = d.c_in * hw_in;
            for (int fi = 0; fi < n_in; ++fi) {
                if (!ml[fi]) continue;
                int c = fi / hw_in;
                int ip = d.inv_param_off + 2 * (d.inv_per_channel ? c : fi);
                int inn = ip + 1;
                if (active[ip]) ol_prev[fi] += host_get_cgg(1, expf(log_l[ip])) * host_quant_w(log_w[ip]);
                if (active[inn]) ol_prev[fi] += host_get_cgg(0, expf(log_l[inn])) * host_quant_w(log_w[inn]);
            }
        }
        if (d.skip_fan_in > 0) {
            uint8_t *m0 = &mask[h->inv_used_off[0]];
            float *i0 = &inv_cap[h->inv_used_off[0]];
            for (int co = 0; co < d.c_out; ++co) {
                int skb = d.skip_param_off + co * (2 * d.skip_fan_in);
                for (int f = 0; f < d.skip_fan_in; ++f) {
                    int mp = skb + 2 * f;
                    if (active[mp]) {
                        m0[f] = 1;
                        if (has_cgg) i0[f] += host_get_cgg(1, expf(log_l[mp])) * host_quant_w(log_w[mp]);
                    }
                }
            }
        }
    }
    /* Fallback to scalar desc caps when BSIM c_gg is not loaded, and set final layer out_load_cap! */
    for (int l = 0; l < h->n_layers; ++l) {
        ConvLayerDesc d = h->layers[l];
        int n_in = d.c_in * d.h_in * d.w_in;
        int n_out = d.c_out * d.h_out * d.w_out;
        if (!has_cgg) {
            float *il = &inv_cap[h->inv_used_off[l]];
            for (int i = 0; i < n_in; ++i) il[i] = d.inv_load_cap;
            float *ol = &out_cap[h->out_site_off[l]];
            for (int i = 0; i < n_out; ++i) ol[i] = d.out_load_cap;
        } else if (l == h->n_layers - 1) {
            float *ol = &out_cap[h->out_site_off[l]];
            for (int i = 0; i < n_out; ++i) ol[i] = d.out_load_cap;
        }
    }
    cudaMemcpy(h->d_inv_used, mask, (size_t)h->total_inv_sites, cudaMemcpyHostToDevice);
    cudaMemcpy(h->d_inv_load_cap, inv_cap, (size_t)h->total_inv_sites * sizeof(float), cudaMemcpyHostToDevice);
    if (h->d_out_load_cap && h->total_out_sites > 0) {
        cudaMemcpy(h->d_out_load_cap, out_cap, (size_t)h->total_out_sites * sizeof(float), cudaMemcpyHostToDevice);
    }
    free(mask);
    free(inv_cap);
    free(out_cap);
}

void *cuda_conv_create(
    int n_layers,
    const ConvLayerDesc *layers,
    int total_params,
    const uint8_t *active,
    const float *log_w,
    const float *log_l
) {
    CudaConvHandle *h = (CudaConvHandle *)calloc(1, sizeof(CudaConvHandle));
    h->n_layers = n_layers;
    h->total_params = total_params;
    h->max_feat_size = 1;
    h->has_skip = 0;
    h->total_inv_sites = 0;
    h->total_out_sites = 0;
    for (int l = 0; l < n_layers; ++l) {
        h->layers[l] = layers[l];
        if (layers[l].skip_fan_in > 0) h->has_skip = 1;
        int s_in = layers[l].c_in * layers[l].h_in * layers[l].w_in;
        int s_out = layers[l].c_out * layers[l].h_out * layers[l].w_out;
        h->inv_used_off[l] = h->total_inv_sites;
        h->total_inv_sites += s_in;
        h->out_site_off[l] = h->total_out_sites;
        h->total_out_sites += s_out;
        if (s_in > h->max_feat_size) h->max_feat_size = s_in;
        if (s_out > h->max_feat_size) h->max_feat_size = s_out;
    }
    cudaMalloc(&h->d_active, (size_t)total_params * sizeof(uint8_t));
    cudaMalloc(&h->d_inv_used, (size_t)(h->total_inv_sites > 0 ? h->total_inv_sites : 1) * sizeof(uint8_t));
    cudaMalloc(&h->d_inv_load_cap, (size_t)(h->total_inv_sites > 0 ? h->total_inv_sites : 1) * sizeof(float));
    cudaMalloc(&h->d_out_load_cap, (size_t)(h->total_out_sites > 0 ? h->total_out_sites : 1) * sizeof(float));
    cudaMalloc(&h->d_es_mask, (size_t)total_params * sizeof(uint8_t));
    cudaMalloc(&h->d_lw, (size_t)total_params * sizeof(float));
    cudaMalloc(&h->d_ll, (size_t)total_params * sizeof(float));
    cudaMalloc(&h->d_mw, (size_t)total_params * sizeof(float));
    cudaMalloc(&h->d_vw, (size_t)total_params * sizeof(float));
    cudaMalloc(&h->d_ml, (size_t)total_params * sizeof(float));
    cudaMalloc(&h->d_vl, (size_t)total_params * sizeof(float));
    cudaMemcpy(h->d_active, active, (size_t)total_params * sizeof(uint8_t), cudaMemcpyHostToDevice);
    rebuild_inv_used_and_caps(h, active, log_w, log_l);
    cudaMemset(h->d_es_mask, 1, (size_t)total_params * sizeof(uint8_t));
    cudaMemcpy(h->d_lw, log_w, (size_t)total_params * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(h->d_ll, log_l, (size_t)total_params * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(h->d_mw, 0, (size_t)total_params * sizeof(float));
    cudaMemset(h->d_vw, 0, (size_t)total_params * sizeof(float));
    cudaMemset(h->d_ml, 0, (size_t)total_params * sizeof(float));
    cudaMemset(h->d_vl, 0, (size_t)total_params * sizeof(float));
    return (void *)h;
}

void cuda_conv_set_residual_base(void *handle, const float *base_v_bc, int n_elems, float res_beta) {
    CudaConvHandle *h = (CudaConvHandle *)handle;
    if (base_v_bc == NULL || n_elems <= 0 || res_beta <= 0.0f) {
        h->res_beta = 0.0f;
        return;
    }
    if (n_elems > h->cap_base_v_bc) {
        if (h->d_base_v_bc) cudaFree(h->d_base_v_bc);
        cudaMalloc(&h->d_base_v_bc, (size_t)n_elems * sizeof(float));
        h->cap_base_v_bc = n_elems;
    }
    cudaMemcpy(h->d_base_v_bc, base_v_bc, (size_t)n_elems * sizeof(float), cudaMemcpyHostToDevice);
    h->res_beta = res_beta;
}

void cuda_conv_sync_to_gpu(
    void *handle, const ConvLayerDesc *layers, const uint8_t *active,
    const float *log_w, const float *log_l, int reset_adam
) {
    CudaConvHandle *h = (CudaConvHandle *)handle;
    for (int l = 0; l < h->n_layers; ++l) h->layers[l] = layers[l];
    cudaMemcpy(h->d_active, active, (size_t)h->total_params * sizeof(uint8_t), cudaMemcpyHostToDevice);
    rebuild_inv_used_and_caps(h, active, log_w, log_l);
    cudaMemcpy(h->d_lw, log_w, (size_t)h->total_params * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(h->d_ll, log_l, (size_t)h->total_params * sizeof(float), cudaMemcpyHostToDevice);
    if (reset_adam) {
        cudaMemset(h->d_mw, 0, (size_t)h->total_params * sizeof(float));
        cudaMemset(h->d_vw, 0, (size_t)h->total_params * sizeof(float));
        cudaMemset(h->d_ml, 0, (size_t)h->total_params * sizeof(float));
        cudaMemset(h->d_vl, 0, (size_t)h->total_params * sizeof(float));
    }
}

void cuda_conv_set_es_mask(void *handle, const uint8_t *es_mask) {
    CudaConvHandle *h = (CudaConvHandle *)handle;
    if (es_mask == NULL) {
        cudaMemset(h->d_es_mask, 1, (size_t)h->total_params * sizeof(uint8_t));
    } else {
        cudaMemcpy(h->d_es_mask, es_mask, (size_t)h->total_params * sizeof(uint8_t), cudaMemcpyHostToDevice);
    }
}

void cuda_conv_download_wl(void *handle, float *log_w_out, float *log_l_out) {
    CudaConvHandle *h = (CudaConvHandle *)handle;
    cudaMemcpy(log_w_out, h->d_lw, (size_t)h->total_params * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(log_l_out, h->d_ll, (size_t)h->total_params * sizeof(float), cudaMemcpyDeviceToHost);
}

void cuda_conv_eval(
    void *handle,
    int P, int K, int B,
    const float *x_in_kbn,
    const int64_t *y_true_b,
    const float *temp_k, const float *vdd_k, const float *ut_k,
    const float *dvth_gn, const float *dvth_gp,
    const float *dbeta_gn, const float *dbeta_gp,
    const float *rho_wire, const float *cap_wire_mult,
    int use_wires,
    float es_sigma, uint32_t es_seed,
    int perturb_start, int perturb_end,
    uint32_t pvt_seed, float pvt_scale,
    const ConvGpuTech *tech, float logit_scale,
    float *out_ce, float *out_std, float *out_acc, float *out_wacc,
    float *out_conv, float *out_e, float *out_p, float *out_d
) {
    CudaConvHandle *h = (CudaConvHandle *)handle;
    /* Compute exact max feature width that actually executes at P > 1 (saves >500x VRAM at P=1025!) */
    int max_p_feat = 1;
    {
        int pf_sim = 1;
        for (int l = 0; l < h->n_layers; ++l) {
            ConvLayerDesc d = h->layers[l];
            int n_in = d.c_in * d.h_in * d.w_in;
            int n_out = d.c_out * d.h_out * d.w_out;
            int l_end = (l + 1 < h->n_layers) ? h->layers[l + 1].inv_param_off : h->total_params;
            int inv_frz = (P > 1 && pf_sim && perturb_start >= d.xbar_param_off && d.skip_fan_in == 0);
            if (!inv_frz) {
                if (n_in > max_p_feat) max_p_feat = n_in;
                pf_sim = 0;
            }
            int xb_frz = (P > 1 && pf_sim && perturb_start >= l_end && d.skip_fan_in == 0);
            if (!xb_frz) {
                if (n_out > max_p_feat) max_p_feat = n_out;
                pf_sim = 0;
            }
        }
    }
    ensure_conv_scratch(h, P, K, B, 1, max_p_feat);

    int pkb = P * K * B;
    int in0 = h->layers[0].c_in * h->layers[0].h_in * h->layers[0].w_in;
    cudaMemcpy(h->d_x_in, x_in_kbn, (size_t)K * B * in0 * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(h->d_y_true, y_true_b, (size_t)B * sizeof(int64_t), cudaMemcpyHostToDevice);
    cudaMemcpy(h->d_temp_k, temp_k, (size_t)K * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(h->d_vdd_k, vdd_k, (size_t)K * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(h->d_ut_k, ut_k, (size_t)K * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(h->d_dvth_gn, dvth_gn, (size_t)K * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(h->d_dvth_gp, dvth_gp, (size_t)K * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(h->d_dbeta_gn, dbeta_gn, (size_t)K * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(h->d_dbeta_gp, dbeta_gp, (size_t)K * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(h->d_rho_wire, rho_wire, (size_t)K * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(h->d_cap_wire_mult, cap_wire_mult, (size_t)K * sizeof(float), cudaMemcpyHostToDevice);

    int do_ir = (g_h_lut_cached.pdn_ir_enabled && use_wires &&
                 (h->layers[0].r_pdn_vdd_ohm > 0.0f || h->layers[0].r_pdn_vss_ohm > 0.0f));
    int n_ir_passes = do_ir ? ((P == 1) ? 3 : 2) : 1;
    if (do_ir) {
        cudaMemset(h->d_dv_vdd, 0, (size_t)(h->n_layers > 3 ? h->n_layers : 3) * pkb * sizeof(float));
        cudaMemset(h->d_dv_vss, 0, (size_t)(h->n_layers > 3 ? h->n_layers : 3) * pkb * sizeof(float));
    }

    const float *cur_x = h->d_x_in;
    float *cur_out = h->d_buf_a;
    float *alt_out = h->d_buf_b;

    for (int ir_pass = 0; ir_pass < n_ir_passes; ++ir_pass) {
    int is_final_pass = (ir_pass == n_ir_passes - 1);
    cudaMemset(h->d_p_stat, 0, (size_t)pkb * sizeof(float));
    cudaMemset(h->d_tau_layers, 0, (size_t)(2 * h->n_layers) * pkb * sizeof(float));
    cudaMemset(h->d_conv, 1, (size_t)pkb * sizeof(uint8_t));
    if (is_final_pass) cudaMemset(h->d_e_dyn, 0, (size_t)P * K * sizeof(float));

    cur_x = h->d_x_in;
    cur_out = h->d_buf_a;
    alt_out = h->d_buf_b;
    int prefix_frozen = 1; /* Exact P=1 fast path for untouched prefix layers (up to 100x faster!) */
    int active_ch_lo = -1, active_ch_hi = -1; /* Exact partial-channel fast path for block-coordinate Conv2 ES! */

    for (int l = 0; l < h->n_layers; ++l) {
        ConvLayerDesc desc = h->layers[l];
        int n_in = desc.c_in * desc.h_in * desc.w_in;
        int n_out = desc.c_out * desc.h_out * desc.w_out;
        int layer_param_end = (l + 1 < h->n_layers) ? h->layers[l + 1].inv_param_off : h->total_params;
        int inv_is_frozen = (P > 1 && prefix_frozen && perturb_start >= desc.xbar_param_off && desc.skip_fan_in == 0);
        int input_per_p = (l > 0 && !prefix_frozen) ? 1 : 0;

        /* If transitioning from P=1 frozen prefix to P>1 at this layer's inverters, broadcast prefix stats first */
        if (P > 1 && prefix_frozen && !inv_is_frozen) {
            if (l > 0) {
                broadcast_prefix_kernel<<<(pkb + 255) / 256, 256>>>(
                    P, K, B, 2 * l, h->d_p_stat, h->d_tau_layers, h->d_conv, h->d_e_dyn
                );
            }
            prefix_frozen = 0;
        }
        int P_inv = inv_is_frozen ? 1 : P;
        int pkb_inv = P_inv * K * B;
        const float *dv_vdd_l = (do_ir && ir_pass > 0) ? &h->d_dv_vdd[l * pkb] : NULL;
        const float *dv_vss_l = (do_ir && ir_pass > 0) ? &h->d_dv_vss[l * pkb] : NULL;

        float *xbar_buf = (l == 0 && h->has_skip) ? h->d_xbar_l0 : h->d_xbar_tmp;
        int inv_partial = (!inv_is_frozen && P > 1 && l > 0 && active_ch_lo >= 0 && active_ch_hi <= desc.c_in &&
                           perturb_end <= desc.inv_param_off && desc.skip_fan_in == 0);
        if (inv_partial) {
            int n_inv_p0 = K * B * n_in;
            inv_grid_kernel<<<(n_inv_p0 + 255) / 256, 256>>>(
                1, K, B, l, desc, cur_x, input_per_p,
                h->d_active, &h->d_inv_used[h->inv_used_off[l]], &h->d_inv_load_cap[h->inv_used_off[l]], h->d_es_mask, h->d_lw, h->d_ll, use_wires, es_sigma, es_seed, perturb_start, perturb_end, pvt_seed, pvt_scale,
                h->d_temp_k, h->d_vdd_k, h->d_ut_k,
                h->d_dvth_gn, h->d_dvth_gp, h->d_dbeta_gn, h->d_dbeta_gp,
                h->d_rho_wire, h->d_cap_wire_mult, *tech,
                xbar_buf, h->d_p_stat, &h->d_tau_layers[(2 * l) * pkb],
                dv_vdd_l, dv_vss_l,
                0, 0, desc.c_in
            );
            long long n_bcast = (long long)(P - 1) * K * B * n_in;
            broadcast_p0_buf_kernel<<<(int)((n_bcast + 255) / 256), 256>>>(P, K, B, n_in, xbar_buf);
            long long n_inv_sub = (long long)(P - 1) * K * B * (active_ch_hi - active_ch_lo) * (desc.h_in * desc.w_in);
            inv_grid_kernel<<<(int)((n_inv_sub + 255) / 256), 256>>>(
                P - 1, K, B, l, desc, cur_x, input_per_p,
                h->d_active, &h->d_inv_used[h->inv_used_off[l]], &h->d_inv_load_cap[h->inv_used_off[l]], h->d_es_mask, h->d_lw, h->d_ll, use_wires, es_sigma, es_seed, perturb_start, perturb_end, pvt_seed, pvt_scale,
                h->d_temp_k, h->d_vdd_k, h->d_ut_k,
                h->d_dvth_gn, h->d_dvth_gp, h->d_dbeta_gn, h->d_dbeta_gp,
                h->d_rho_wire, h->d_cap_wire_mult, *tech,
                xbar_buf, h->d_p_stat, &h->d_tau_layers[(2 * l) * pkb],
                dv_vdd_l, dv_vss_l,
                1, active_ch_lo, active_ch_hi
            );
        } else {
            long long n_inv_thr = (long long)pkb_inv * n_in;
            inv_grid_kernel<<<(int)((n_inv_thr + 255) / 256), 256>>>(
                P_inv, K, B, l, desc, cur_x, input_per_p,
                h->d_active, &h->d_inv_used[h->inv_used_off[l]], &h->d_inv_load_cap[h->inv_used_off[l]], h->d_es_mask, h->d_lw, h->d_ll, use_wires, es_sigma, es_seed, perturb_start, perturb_end, pvt_seed, pvt_scale,
                h->d_temp_k, h->d_vdd_k, h->d_ut_k,
                h->d_dvth_gn, h->d_dvth_gp, h->d_dbeta_gn, h->d_dbeta_gp,
                h->d_rho_wire, h->d_cap_wire_mult, *tech,
                xbar_buf, h->d_p_stat, &h->d_tau_layers[(2 * l) * pkb],
                dv_vdd_l, dv_vss_l,
                0, 0, desc.c_in
            );
        }

        if (is_final_pass) {
            dim3 grd_ed_i(P_inv * K, (n_in + 63) / 64);
            conv_edyn_kernel<<<grd_ed_i, 64>>>(
                P_inv, K, B, n_in, xbar_buf, desc.inv_load_cap, desc.inv_wire_um, desc.c_inv_wire_f,
                use_wires, tech->c_wire_f_per_um, h->d_cap_wire_mult, h->d_e_dyn
            );
        }

        int xbar_is_frozen = (P > 1 && prefix_frozen && perturb_start >= layer_param_end && desc.skip_fan_in == 0);
        int xbar_per_p = !inv_is_frozen;
        int was_prefix_frozen = prefix_frozen;
        /* If transitioning from P=1 frozen prefix to P>1 at this layer's crossbar, broadcast prefix stats INCLUDING this layer's inverter tau! */
        if (P > 1 && prefix_frozen && !xbar_is_frozen) {
            broadcast_prefix_kernel<<<(pkb + 255) / 256, 256>>>(
                P, K, B, 2 * l + 1, h->d_p_stat, h->d_tau_layers, h->d_conv, h->d_e_dyn
            );
            prefix_frozen = 0;
        }
        int P_xb = xbar_is_frozen ? 1 : P;

        int use_partial_xb = 0;
        if (P > 1 && was_prefix_frozen && !xbar_is_frozen && inv_is_frozen &&
            perturb_start >= desc.xbar_param_off && perturb_end <= layer_param_end &&
            desc.untiled == 0 && desc.skip_fan_in == 0) {
            int sp_ch = 2 * desc.fan_in + 2;
            int c0 = (perturb_start - desc.xbar_param_off) / sp_ch;
            int c1 = (perturb_end - desc.xbar_param_off + sp_ch - 1) / sp_ch;
            if (c0 < 0) c0 = 0;
            if (c1 > desc.c_out) c1 = desc.c_out;
            if (c1 > c0 && (c1 - c0) < desc.c_out) {
                active_ch_lo = c0;
                active_ch_hi = c1;
                use_partial_xb = 1;
            }
        } else if (!xbar_is_frozen && P > 1 && active_ch_lo >= 0 &&
                   desc.groups == desc.c_in && desc.c_out == desc.c_in &&
                   perturb_end <= desc.inv_param_off && desc.skip_fan_in == 0) {
            use_partial_xb = 1;
        } else if (!xbar_is_frozen) {
            active_ch_lo = -1;
            active_ch_hi = -1;
        }

        const float *sk_x = (desc.skip_fan_in > 0) ? h->d_x_in : NULL;
        const float *sk_xb = (desc.skip_fan_in > 0) ? h->d_xbar_l0 : NULL;
        float *tn_buf = (g_h_lut_cached.layout_rc_mode && is_final_pass && desc.c_out_wire_f > 0.0f) ? h->d_tau_neurons : NULL;
        #define LAUNCH_CONV_XBAR_EX(NSLOTS, PRUN, PSTART, CLO, CHI) do { \
            dim3 _grd((PRUN) * K * B, ((CHI) - (CLO)) * desc.h_out * desc.w_out); \
            conv_xbar_kernel<NSLOTS><<<_grd, 32>>>( \
                (PRUN), K, B, l, desc, cur_x, xbar_buf, sk_x, sk_xb, input_per_p, xbar_per_p, \
                h->d_active, &h->d_out_load_cap[h->out_site_off[l]], h->d_es_mask, h->d_lw, h->d_ll, use_wires, es_sigma, es_seed, perturb_start, perturb_end, pvt_seed, pvt_scale, \
                h->d_temp_k, h->d_vdd_k, h->d_ut_k, \
                h->d_dvth_gn, h->d_dvth_gp, h->d_dbeta_gn, h->d_dbeta_gp, \
                h->d_rho_wire, h->d_cap_wire_mult, *tech, \
                cur_out, h->d_p_stat, &h->d_tau_layers[(2 * l + 1) * pkb], tn_buf, h->d_conv, \
                dv_vdd_l, dv_vss_l, \
                (PSTART), (CLO), (CHI) \
            ); \
        } while (0)
        #define DISPATCH_XBAR(PRUN, PSTART, CLO, CHI) do { \
            if (desc.fan_in <= 32) { LAUNCH_CONV_XBAR_EX(1, PRUN, PSTART, CLO, CHI); } \
            else if (desc.fan_in <= 64) { LAUNCH_CONV_XBAR_EX(2, PRUN, PSTART, CLO, CHI); } \
            else if (desc.fan_in <= 160) { LAUNCH_CONV_XBAR_EX(5, PRUN, PSTART, CLO, CHI); } \
            else if (desc.fan_in <= 288) { LAUNCH_CONV_XBAR_EX(9, PRUN, PSTART, CLO, CHI); } \
            else { LAUNCH_CONV_XBAR_EX(0, PRUN, PSTART, CLO, CHI); } \
        } while (0)
        if (use_partial_xb) {
            DISPATCH_XBAR(1, 0, 0, desc.c_out);
            long long n_bcast = (long long)(P - 1) * K * B * n_out;
            broadcast_p0_buf_kernel<<<(int)((n_bcast + 255) / 256), 256>>>(P, K, B, n_out, cur_out);
            DISPATCH_XBAR(P - 1, 1, active_ch_lo, active_ch_hi);
        } else {
            DISPATCH_XBAR(P_xb, 0, 0, desc.c_out);
        }
        #undef DISPATCH_XBAR
        #undef LAUNCH_CONV_XBAR_EX

        if (tn_buf != NULL) {
            int pkb_xb = P_xb * K * B;
            reduce_xbar_tau_p90_kernel<<<(pkb_xb + 255) / 256, 256>>>(
                P_xb, K, B, n_out, cur_out, tn_buf, h->d_vdd_k, &h->d_tau_layers[(2 * l + 1) * pkb]
            );
        }

        if (is_final_pass) {
            dim3 grd_ed_o(P_xb * K, (n_out + 63) / 64);
            conv_edyn_kernel<<<grd_ed_o, 64>>>(
                P_xb, K, B, n_out, cur_out, desc.out_load_cap, desc.out_wire_um, desc.c_out_wire_f,
                use_wires, tech->c_wire_f_per_um, h->d_cap_wire_mult, h->d_e_dyn
            );
        }

        cur_x = cur_out;
        float *tmp = cur_out; cur_out = alt_out; alt_out = tmp;
    }
    if (P > 1 && prefix_frozen) {
        broadcast_prefix_kernel<<<(pkb + 255) / 256, 256>>>(
            P, K, B, 2 * h->n_layers, h->d_p_stat, h->d_tau_layers, h->d_conv, h->d_e_dyn
        );
    }
    if (do_ir && !is_final_pass) {
        float rv0 = h->layers[0].r_pdn_vdd_ohm, rs0 = h->layers[0].r_pdn_vss_ohm;
        float rv1 = (h->n_layers > 1) ? h->layers[1].r_pdn_vdd_ohm : rv0;
        float rs1 = (h->n_layers > 1) ? h->layers[1].r_pdn_vss_ohm : rs0;
        float rv2 = (h->n_layers > 2) ? h->layers[2].r_pdn_vdd_ohm : rv1;
        float rs2 = (h->n_layers > 2) ? h->layers[2].r_pdn_vss_ohm : rs1;
        update_pdn_ir_kernel<<<(pkb + 255) / 256, 256>>>(
            P, K, B, h->n_layers, h->d_p_stat, h->d_vdd_k, h->d_temp_k, h->d_rho_wire,
            tech->alpha_metal_temp, rv0, rs0, rv1, rs1, rv2, rs2,
            h->d_dv_vdd, h->d_dv_vss
        );
    }
    } /* end ir_pass loop */

    int c_final = h->layers[h->n_layers - 1].c_out * h->layers[h->n_layers - 1].h_out * h->layers[h->n_layers - 1].w_out;
    h->last_P = P;
    h->last_C_out = c_final;
    conv_agg_kernel<<<(P + 63) / 64, 64>>>(
        P, K, B, c_final, 2 * h->n_layers, cur_x, h->d_y_true, h->d_vdd_k,
        h->d_p_stat, h->d_tau_layers, h->d_conv, h->d_e_dyn,
        logit_scale, tech->t_clk_s,
        (h->res_beta > 0.0f ? h->d_base_v_bc : NULL), h->res_beta,
        h->d_out_ce, h->d_out_std, h->d_out_acc, h->d_out_wacc,
        h->d_out_conv, h->d_out_e, h->d_out_p, h->d_out_d,
        h->d_out_class_loss
    );

    cudaDeviceSynchronize();
    cudaMemcpy(out_ce, h->d_out_ce, (size_t)P * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(out_std, h->d_out_std, (size_t)P * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(out_acc, h->d_out_acc, (size_t)P * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(out_wacc, h->d_out_wacc, (size_t)P * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(out_conv, h->d_out_conv, (size_t)P * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(out_e, h->d_out_e, (size_t)P * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(out_p, h->d_out_p, (size_t)P * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(out_d, h->d_out_d, (size_t)P * sizeof(float), cudaMemcpyDeviceToHost);
    if (do_ir && P >= 1) {
        double mean_vdd = 0.0, mean_tm = 0.0;
        for (int k = 0; k < K; ++k) {
            mean_vdd += (double)vdd_k[k];
            double tm = 1.0 + (double)tech->alpha_metal_temp * ((double)temp_k[k] - 300.15);
            if (tm < 0.5) tm = 0.5;
            mean_tm += tm * (double)rho_wire[k];
        }
        mean_vdd /= (double)K;
        mean_tm /= (double)K;
        double i_mean_a = ((double)out_p[0] * 1e-6) / (mean_vdd > 0.1 ? mean_vdd : 1.0);
        h->last_ir_vdd_mv = (float)(i_mean_a * (double)g_h_lut_cached.r_pdn_vdd_max * mean_tm * 1e3);
        h->last_ir_vss_mv = (float)(i_mean_a * (double)g_h_lut_cached.r_pdn_vss_max * mean_tm * 1e3);
    } else {
        h->last_ir_vdd_mv = 0.0f;
        h->last_ir_vss_mv = 0.0f;
    }
}

void cuda_conv_adam_step(
    void *handle, int n_pairs, const float *diff_pairs,
    float es_sigma, uint32_t es_seed,
    int perturb_start, int perturb_end,
    float lr, float beta1, float beta2, int step_t, const ConvGpuTech *tech
) {
    CudaConvHandle *h = (CudaConvHandle *)handle;
    ensure_conv_scratch(h, 1, 1, 1, n_pairs, 1);
    cudaMemcpy(h->d_diff_pairs, diff_pairs, (size_t)n_pairs * sizeof(float), cudaMemcpyHostToDevice);
    conv_adam_es_kernel<<<(h->total_params + 255) / 256, 256>>>(
        h->total_params, n_pairs, h->d_active, h->d_es_mask, h->d_diff_pairs,
        es_sigma, es_seed, perturb_start, perturb_end, lr, beta1, beta2, step_t, *tech,
        h->d_lw, h->d_ll, h->d_mw, h->d_vw, h->d_ml, h->d_vl
    );
    cudaDeviceSynchronize();
}

void cuda_conv_get_class_loss(void *handle, float *out_class_loss) {
    CudaConvHandle *h = (CudaConvHandle *)handle;
    cudaMemcpy(out_class_loss, h->d_out_class_loss, (size_t)h->last_P * h->last_C_out * sizeof(float), cudaMemcpyDeviceToHost);
}

/* Forward-only physical measurement of intermediate layer voltages after `stop_layer` layers (P=1, zero backprop!) */
void cuda_conv_extract_layer(
    void *handle,
    int stop_layer,
    int K, int B,
    const float *x_in_kbn,
    const float *temp_k, const float *vdd_k, const float *ut_k,
    const float *dvth_gn, const float *dvth_gp,
    const float *dbeta_gn, const float *dbeta_gp,
    const float *rho_wire, const float *cap_wire_mult,
    int use_wires, uint32_t pvt_seed, float pvt_scale,
    const ConvGpuTech *tech,
    float *out_feat_kbd
) {
    CudaConvHandle *h = (CudaConvHandle *)handle;
    if (stop_layer < 1 || stop_layer > h->n_layers) return;
    int P = 1;
    ensure_conv_scratch(h, P, K, B, 1, 1);

    int pkb = K * B;
    int in0 = h->layers[0].c_in * h->layers[0].h_in * h->layers[0].w_in;
    cudaMemcpy(h->d_x_in, x_in_kbn, (size_t)pkb * in0 * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(h->d_temp_k, temp_k, (size_t)K * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(h->d_vdd_k, vdd_k, (size_t)K * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(h->d_ut_k, ut_k, (size_t)K * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(h->d_dvth_gn, dvth_gn, (size_t)K * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(h->d_dvth_gp, dvth_gp, (size_t)K * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(h->d_dbeta_gn, dbeta_gn, (size_t)K * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(h->d_dbeta_gp, dbeta_gp, (size_t)K * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(h->d_rho_wire, rho_wire, (size_t)K * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(h->d_cap_wire_mult, cap_wire_mult, (size_t)K * sizeof(float), cudaMemcpyHostToDevice);

    cudaMemset(h->d_p_stat, 0, (size_t)pkb * sizeof(float));
    cudaMemset(h->d_tau_layers, 0, (size_t)(2 * h->n_layers) * pkb * sizeof(float));
    cudaMemset(h->d_conv, 1, (size_t)pkb * sizeof(uint8_t));

    const float *cur_x = h->d_x_in;
    float *cur_out = h->d_buf_a;
    float *alt_out = h->d_buf_b;

    for (int l = 0; l < stop_layer; ++l) {
        ConvLayerDesc desc = h->layers[l];
        int n_in = desc.c_in * desc.h_in * desc.w_in;
        int n_out = desc.c_out * desc.h_out * desc.w_out;
        int input_per_p = (l > 0) ? 1 : 0;

        inv_grid_kernel<<<(pkb * n_in + 255) / 256, 256>>>(
            1, K, B, l, desc, cur_x, input_per_p,
            h->d_active, &h->d_inv_used[h->inv_used_off[l]], &h->d_inv_load_cap[h->inv_used_off[l]], NULL, h->d_lw, h->d_ll, use_wires, 0.0f, 0u, 0, 0, pvt_seed, pvt_scale,
            h->d_temp_k, h->d_vdd_k, h->d_ut_k,
            h->d_dvth_gn, h->d_dvth_gp, h->d_dbeta_gn, h->d_dbeta_gp,
            h->d_rho_wire, h->d_cap_wire_mult, *tech,
            h->d_xbar_tmp, h->d_p_stat, &h->d_tau_layers[(2 * l) * pkb],
            NULL, NULL,
            0, 0, desc.c_in
        );
        dim3 grd_c(pkb, n_out);
        #define LAUNCH_EXT(NSLOTS) conv_xbar_kernel<NSLOTS><<<grd_c, 32>>>( \
            1, K, B, l, desc, cur_x, h->d_xbar_tmp, NULL, NULL, input_per_p, 1, \
            h->d_active, &h->d_out_load_cap[h->out_site_off[l]], NULL, h->d_lw, h->d_ll, use_wires, 0.0f, 0u, 0, 0, pvt_seed, pvt_scale, \
            h->d_temp_k, h->d_vdd_k, h->d_ut_k, \
            h->d_dvth_gn, h->d_dvth_gp, h->d_dbeta_gn, h->d_dbeta_gp, \
            h->d_rho_wire, h->d_cap_wire_mult, *tech, \
            cur_out, h->d_p_stat, &h->d_tau_layers[(2 * l + 1) * pkb], NULL, h->d_conv, \
            NULL, NULL, \
            0, 0, desc.c_out \
        )
        if (desc.fan_in <= 32) { LAUNCH_EXT(1); }
        else if (desc.fan_in <= 64) { LAUNCH_EXT(2); }
        else if (desc.fan_in <= 160) { LAUNCH_EXT(5); }
        else if (desc.fan_in <= 288) { LAUNCH_EXT(9); }
        else { LAUNCH_EXT(0); }
        #undef LAUNCH_EXT

        cur_x = cur_out;
        float *tmp = cur_out; cur_out = alt_out; alt_out = tmp;
    }
    cudaDeviceSynchronize();
    ConvLayerDesc dp = h->layers[stop_layer - 1];
    int d_feat = dp.c_out * dp.h_out * dp.w_out;
    cudaMemcpy(out_feat_kbd, cur_x, (size_t)pkb * d_feat * sizeof(float), cudaMemcpyDeviceToHost);
}

void cuda_conv_extract_features(
    void *handle,
    int K, int B,
    const float *x_in_kbn,
    const float *temp_k, const float *vdd_k, const float *ut_k,
    const float *dvth_gn, const float *dvth_gp,
    const float *dbeta_gn, const float *dbeta_gp,
    const float *rho_wire, const float *cap_wire_mult,
    int use_wires, uint32_t pvt_seed, float pvt_scale,
    const ConvGpuTech *tech,
    float *out_feat_kbd
) {
    CudaConvHandle *h = (CudaConvHandle *)handle;
    if (h->n_layers < 2) return;
    cuda_conv_extract_layer(
        handle, h->n_layers - 1, K, B, x_in_kbn,
        temp_k, vdd_k, ut_k, dvth_gn, dvth_gp, dbeta_gn, dbeta_gp,
        rho_wire, cap_wire_mult, use_wires, pvt_seed, pvt_scale, tech, out_feat_kbd
    );
}

void cuda_conv_adam_step_per_class(
    void *handle, int n_pairs, int C_out,
    const float *diff_pairs_pc, const float *diff_pairs_global,
    float es_sigma, uint32_t es_seed,
    int perturb_start, int perturb_end,
    float lr, float beta1, float beta2, int step_t, const ConvGpuTech *tech
) {
    CudaConvHandle *h = (CudaConvHandle *)handle;
    ensure_conv_scratch(h, 1, 1, 1, n_pairs, 1);
    cudaMemcpy(h->d_diff_pairs_pc, diff_pairs_pc, (size_t)n_pairs * C_out * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(h->d_diff_pairs, diff_pairs_global, (size_t)n_pairs * sizeof(float), cudaMemcpyHostToDevice);
    ConvLayerDesc last = h->layers[h->n_layers - 1];
    int last_stride = 2 * last.fan_in + 2;
    conv_adam_es_per_class_kernel<<<(h->total_params + 255) / 256, 256>>>(
        h->total_params, n_pairs, C_out, last.xbar_param_off, last_stride,
        h->d_active, h->d_es_mask, h->d_diff_pairs_pc, h->d_diff_pairs,
        es_sigma, es_seed, perturb_start, perturb_end, lr, beta1, beta2, step_t, *tech,
        h->d_lw, h->d_ll, h->d_mw, h->d_vw, h->d_ml, h->d_vl
    );
    cudaDeviceSynchronize();
}

void cuda_conv_reset_adam_subset(void *handle, int n_idx, const int *indices) {
    if (n_idx <= 0) return;
    CudaConvHandle *h = (CudaConvHandle *)handle;
    int *d_idx = NULL;
    cudaMalloc(&d_idx, (size_t)n_idx * sizeof(int));
    cudaMemcpy(d_idx, indices, (size_t)n_idx * sizeof(int), cudaMemcpyHostToDevice);
    conv_reset_adam_subset_kernel<<<(n_idx + 255) / 256, 256>>>(
        n_idx, d_idx, h->d_mw, h->d_vw, h->d_ml, h->d_vl
    );
    cudaDeviceSynchronize();
    cudaFree(d_idx);
}

static float *g_lut_d_id_n = NULL;
static float *g_lut_d_id_p = NULL;
static size_t g_lut_cap = 0;

void cuda_conv_set_bsim_lut_bank(
    int enabled, int n_corners, int nl, int ng, int nd,
    float vg_min, float vg_max, float vd_min, float vd_max,
    const float *l_n, const float *l_p,
    const float *id_n, const float *id_p,
    float sigma_sim_v, float t_settle_mult
) {
    memset(&g_h_lut_cached, 0, sizeof(g_h_lut_cached));
    g_h_lut_cached.enabled = enabled;
    g_h_lut_cached.n_corners = (n_corners > 0) ? n_corners : 1;
    g_h_lut_cached.sigma_sim_v = sigma_sim_v;
    g_h_lut_cached.t_settle_mult = t_settle_mult;
    if (enabled && n_corners > 0 && nl > 0 && nl <= 12 && ng > 1 && nd > 1 && id_n && id_p) {
        size_t need = (size_t)n_corners * (size_t)nl * (size_t)ng * (size_t)nd;
        if (need > g_lut_cap) {
            if (g_lut_d_id_n) cudaFree(g_lut_d_id_n);
            if (g_lut_d_id_p) cudaFree(g_lut_d_id_p);
            cudaMalloc(&g_lut_d_id_n, need * sizeof(float));
            cudaMalloc(&g_lut_d_id_p, need * sizeof(float));
            g_lut_cap = need;
        }
        cudaMemcpy(g_lut_d_id_n, id_n, need * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(g_lut_d_id_p, id_p, need * sizeof(float), cudaMemcpyHostToDevice);
        g_h_lut_cached.nl = nl; g_h_lut_cached.ng = ng; g_h_lut_cached.nd = nd;
        g_h_lut_cached.vg_min = vg_min; g_h_lut_cached.inv_dvg = (float)(ng - 1) / (vg_max - vg_min);
        g_h_lut_cached.vd_min = vd_min; g_h_lut_cached.inv_dvd = (float)(nd - 1) / (vd_max - vd_min);
        for (int i = 0; i < nl; ++i) { g_h_lut_cached.l_n[i] = l_n[i]; g_h_lut_cached.l_p[i] = l_p[i]; }
        g_h_lut_cached.d_id_n = g_lut_d_id_n;
        g_h_lut_cached.d_id_p = g_lut_d_id_p;
    }
    cudaMemcpyToSymbol(c_lut, &g_h_lut_cached, sizeof(BsimLutConst));
}

void cuda_conv_set_lut_quant(float w_unit_um, int snap_l) {
    g_h_lut_cached.w_unit_um = (w_unit_um > 0.0f) ? w_unit_um : 0.0f;
    g_h_lut_cached.snap_l = snap_l ? 1 : 0;
    cudaMemcpyToSymbol(c_lut, &g_h_lut_cached, sizeof(BsimLutConst));
}

void cuda_conv_set_bsim_caps_and_delay(
    int has_c_dd, int nl, const float *c_dd_n, const float *c_dd_p,
    float k_slew, float delay_scale
) {
    g_h_lut_cached.has_c_dd = (has_c_dd && nl > 0 && nl <= 12 && c_dd_n && c_dd_p) ? 1 : 0;
    if (g_h_lut_cached.has_c_dd) {
        for (int i = 0; i < nl; ++i) {
            g_h_lut_cached.c_dd_n[i] = c_dd_n[i];
            g_h_lut_cached.c_dd_p[i] = c_dd_p[i];
        }
    }
    g_h_lut_cached.k_slew = (k_slew > 0.0f) ? k_slew : 0.0f;
    g_h_lut_cached.delay_scale = (delay_scale > 0.0f) ? delay_scale : 1.0f;
    cudaMemcpyToSymbol(c_lut, &g_h_lut_cached, sizeof(BsimLutConst));
}

void cuda_conv_set_bsim_cgg(int has_c_gg, int nl, const float *c_gg_n, const float *c_gg_p) {
    g_h_lut_cached.has_c_gg = (has_c_gg && nl > 0 && nl <= 12 && c_gg_n && c_gg_p) ? 1 : 0;
    if (g_h_lut_cached.has_c_gg) {
        for (int i = 0; i < nl; ++i) {
            g_h_lut_cached.c_gg_n[i] = c_gg_n[i];
            g_h_lut_cached.c_gg_p[i] = c_gg_p[i];
        }
    }
    cudaMemcpyToSymbol(c_lut, &g_h_lut_cached, sizeof(BsimLutConst));
}

void cuda_conv_set_tclk_blend(float alpha) {
    if (alpha < 0.0f) alpha = 0.0f;
    if (alpha > 1.0f) alpha = 1.0f;
    g_h_lut_cached.tclk_max_alpha = alpha;
    cudaMemcpyToSymbol(c_lut, &g_h_lut_cached, sizeof(BsimLutConst));
}

void cuda_conv_set_layout_rc(int layout_rc_mode, int pdn_ir_enabled, float r_pdn_vdd_max, float r_pdn_vss_max) {
    g_h_lut_cached.layout_rc_mode = layout_rc_mode ? 1 : 0;
    g_h_lut_cached.pdn_ir_enabled = pdn_ir_enabled ? 1 : 0;
    g_h_lut_cached.r_pdn_vdd_max = (r_pdn_vdd_max > 0.0f) ? r_pdn_vdd_max : 0.0f;
    g_h_lut_cached.r_pdn_vss_max = (r_pdn_vss_max > 0.0f) ? r_pdn_vss_max : 0.0f;
    cudaMemcpyToSymbol(c_lut, &g_h_lut_cached, sizeof(BsimLutConst));
}

void cuda_conv_get_ir_drop(void *handle, float *out_ir_vdd_mv, float *out_ir_vss_mv) {
    CudaConvHandle *h = (CudaConvHandle *)handle;
    if (out_ir_vdd_mv) *out_ir_vdd_mv = h ? h->last_ir_vdd_mv : 0.0f;
    if (out_ir_vss_mv) *out_ir_vss_mv = h ? h->last_ir_vss_mv : 0.0f;
}

void cuda_conv_set_training_opts(float cvar_alpha, int ro_param_off, float ro_log_w_min) {
    if (cvar_alpha < 0.0f) cvar_alpha = 0.0f;
    if (cvar_alpha > 1.0f) cvar_alpha = 1.0f;
    g_h_lut_cached.cvar_alpha = cvar_alpha;
    g_h_lut_cached.ro_param_off = ro_param_off;
    g_h_lut_cached.ro_log_w_min = ro_log_w_min;
    cudaMemcpyToSymbol(c_lut, &g_h_lut_cached, sizeof(BsimLutConst));
}

void cuda_conv_set_bsim_corner_map(int k_count, const int *corner_map) {
    if (!g_h_lut_cached.enabled || g_h_lut_cached.n_corners <= 1) return;
    int n = (k_count < 128) ? k_count : 128;
    for (int i = 0; i < n; ++i) {
        int c = corner_map[i];
        if (c < 0) c = 0;
        if (c >= g_h_lut_cached.n_corners) c = g_h_lut_cached.n_corners - 1;
        g_h_lut_cached.corner_map[i] = c;
    }
    cudaMemcpyToSymbol(c_lut, &g_h_lut_cached, sizeof(BsimLutConst));
}

void cuda_conv_set_bsim_lut(
    int enabled, int nl, int ng, int nd,
    float vg_min, float vg_max, float vd_min, float vd_max,
    const float *l_n, const float *l_p,
    const float *id_n, const float *id_p,
    float sigma_sim_v, float t_settle_mult
) {
    cuda_conv_set_bsim_lut_bank(
        enabled, 1, nl, ng, nd,
        vg_min, vg_max, vd_min, vd_max,
        l_n, l_p, id_n, id_p,
        sigma_sim_v, t_settle_mult
    );
}

void cuda_conv_get_tau_layers(void *handle, int n_layers_total, int pkb, float *out_tau) {
    CudaConvHandle *h = (CudaConvHandle *)handle;
    if (!h || !h->d_tau_layers || !out_tau) return;
    cudaMemcpy(out_tau, h->d_tau_layers, (size_t)n_layers_total * (size_t)pkb * sizeof(float), cudaMemcpyDeviceToHost);
}

void cuda_conv_destroy(void *handle) {
    CudaConvHandle *h = (CudaConvHandle *)handle;
    if (!h) return;
    cudaFree(h->d_active); if (h->d_inv_used) cudaFree(h->d_inv_used); if (h->d_inv_load_cap) cudaFree(h->d_inv_load_cap); if (h->d_out_load_cap) cudaFree(h->d_out_load_cap); cudaFree(h->d_es_mask); cudaFree(h->d_lw); cudaFree(h->d_ll);
    cudaFree(h->d_mw); cudaFree(h->d_vw); cudaFree(h->d_ml); cudaFree(h->d_vl);
    if (h->d_x_in) cudaFree(h->d_x_in);
    if (h->d_buf_a) cudaFree(h->d_buf_a);
    if (h->d_buf_b) cudaFree(h->d_buf_b);
    if (h->d_xbar_tmp) cudaFree(h->d_xbar_tmp);
    if (h->d_xbar_l0) cudaFree(h->d_xbar_l0);
    if (h->d_y_true) cudaFree(h->d_y_true);
    if (h->d_temp_k) {
        cudaFree(h->d_temp_k); cudaFree(h->d_vdd_k); cudaFree(h->d_ut_k);
        cudaFree(h->d_dvth_gn); cudaFree(h->d_dvth_gp);
        cudaFree(h->d_dbeta_gn); cudaFree(h->d_dbeta_gp);
        cudaFree(h->d_rho_wire); cudaFree(h->d_cap_wire_mult);
    }
    if (h->d_p_stat) cudaFree(h->d_p_stat);
    if (h->d_tau_layers) cudaFree(h->d_tau_layers);
    if (h->d_tau_neurons) cudaFree(h->d_tau_neurons);
    if (h->d_dv_vdd) cudaFree(h->d_dv_vdd);
    if (h->d_dv_vss) cudaFree(h->d_dv_vss);
    if (h->d_e_dyn) cudaFree(h->d_e_dyn);
    if (h->d_conv) cudaFree(h->d_conv);
    if (h->d_out_ce) {
        cudaFree(h->d_out_ce); cudaFree(h->d_out_std); cudaFree(h->d_out_acc);
        cudaFree(h->d_out_wacc); cudaFree(h->d_out_conv); cudaFree(h->d_out_e);
        cudaFree(h->d_out_p); cudaFree(h->d_out_d);
        if (h->d_out_class_loss) cudaFree(h->d_out_class_loss);
    }
    if (h->d_diff_pairs) cudaFree(h->d_diff_pairs);
    if (h->d_diff_pairs_pc) cudaFree(h->d_diff_pairs_pc);
    if (h->d_base_v_bc) cudaFree(h->d_base_v_bc);
    free(h);
}

} /* extern "C" */
