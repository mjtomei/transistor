/*
 * Warp-Parallel CUDA EKV MOSFET + Physical Wire-RC Solver & Antithetic Adam-ES Engine
 * for Multi-Layer 1-Node-Per-Neuron Signed CMOS Transconductance Fabrics.
 *
 * Key scaling architecture (scales cleanly to 50k-1M+ MOSFETs on RTX 3080):
 *  - Exact EKV compact model + implicit series wire resistance (Rd, Rs) in registers
 *  - Per-device Pelgrom mismatch (A_VT/sqrt(WL), A_beta/sqrt(WL)) + die-level corners + temp + Vdd
 *  - Physical 2D wire capacitance, gate oxide cap, junction cap, dynamic energy & Elmore RC delay
 *  - Stateless hash RNG for on-the-fly antithetic perturbations (+/- sigma * eps):
 *    O(M) GPU memory instead of O(P * M) -> zero PCIe bottleneck!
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
} GpuTech;

/* Fast stateless counter-based hash -> uniform (0,1) and Box-Muller standard normal N(0,1). */
__device__ __forceinline__ uint32_t hash_u32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

__device__ __forceinline__ float rand_normal_2key(uint32_t seed, uint32_t idx, uint32_t stream) {
    uint32_t h1 = hash_u32(seed ^ hash_u32(idx * 0x9e3779b9u + stream * 0x85ebca6bu));
    uint32_t h2 = hash_u32(h1 ^ 0xc2b2ae35u);
    float u1 = ((float)(h1 & 0x00ffffffu) + 0.5f) * (1.0f / 16777216.0f);
    float u2 = ((float)(h2 & 0x00ffffffu) + 0.5f) * (1.0f / 16777216.0f);
    return sqrtf(-2.0f * logf(u1)) * cosf(6.28318530718f * u2);
}

__device__ __forceinline__ void softplus_sigmoid_f(float u, float *sp, float *sig) {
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

/* Intrinsic EKV drain-to-source current I_{D->S} and dI/dVd (only dVd needed for 1-node KCL!). */
__device__ __forceinline__ void ekv_1node_intrinsic(
    int is_pmos,
    float vg, float vd, float vs,
    float vth, float n_slope, float i_spec, float lam,
    float ut, float vdd,
    float *ids, float *dd
) {
    float sgn = is_pmos ? -1.0f : 1.0f;
    float vg_e = is_pmos ? (vdd - vg) : vg;
    float vd_e = is_pmos ? (vdd - vd) : vd;
    float vs_e = is_pmos ? (vdd - vs) : vs;

    float vp = (vg_e - vth) / n_slope;
    float inv_2ut = 0.5f / ut;

    float uf = (vp - vs_e) * inv_2ut;
    float ur = (vp - vd_e) * inv_2ut;

    float qf, sig_f, qr, sig_r;
    softplus_sigmoid_f(uf, &qf, &sig_f);
    softplus_sigmoid_f(ur, &qr, &sig_r);

    float i0 = i_spec * (qf * qf - qr * qr);
    float di0_dd = i_spec * (2.0f * qr * sig_r * inv_2ut);

    float vds = vd_e - vs_e;
    float clm = 1.0f + lam * fabsf(vds);
    float sgn_vds = (vds > 0.0f) ? 1.0f : ((vds < 0.0f) ? -1.0f : 0.0f);

    *ids = sgn * (i0 * clm);
    *dd = di0_dd * clm + i0 * lam * sgn_vds;
}

/* EKV with exact series wire resistance (Rd on drain, Rs on source) for 1-node KCL. */
__device__ __forceinline__ void ekv_1node_wire_r(
    int is_pmos,
    float vg, float vd, float vs,
    float rd, float rs,
    float vth, float n_slope, float i_spec, float lam,
    float ut, float vdd,
    float *ids, float *dd
) {
    if (rd <= 0.0f && rs <= 0.0f) {
        ekv_1node_intrinsic(is_pmos, vg, vd, vs, vth, n_slope, i_spec, lam, ut, vdd, ids, dd);
        return;
    }
    float i_cur = 0.0f;
    float gd = 0.0f, i_ekv = 0.0f;
    float denom = 1.0f;
    float r_tot = rd + rs;

    /* 3 scalar Newton steps converge to <1e-6 for all realistic wire resistances */
    for (int it = 0; it < 3; ++it) {
        float vd_i = vd - i_cur * rd;
        float vs_i = vs + i_cur * rs;
        ekv_1node_intrinsic(is_pmos, vg, vd_i, vs_i, vth, n_slope, i_spec, lam, ut, vdd, &i_ekv, &gd);
        float h = i_cur - i_ekv;
        /* Approximate gs magnitude by gd (exact in linear region, conservative in sat) */
        denom = 1.0f + gd * r_tot;
        if (denom < 1.0f) denom = 1.0f;
        float di = -h / denom;
        i_cur += di;
        if (fabsf(di) <= 1e-10f + 1e-5f * fabsf(i_cur)) break;
    }
    *ids = i_cur;
    *dd = gd / denom;
}

/*
 * Stateless perturbation generator:
 *   es_rank == 0: Full-rank isotropic Gaussian N(0, 1) per transistor
 *   es_rank >= 1: EGGROLL-style rank-r outer product (1/sqrt(r)) * sum_{q=0}^{r-1} u(i,q) * v(j,q)
 *                 for weight matrices of shape (D_out x D_in), boosting ES SNR on large layers!
 */
__device__ __forceinline__ float get_es_eps(
    int es_rank, uint32_t p_seed,
    int layer_id, int is_xbar, int i_row, int j_col, int dev_global_idx, uint32_t stream
) {
    if (es_rank <= 0 || !is_xbar) {
        return rand_normal_2key(p_seed, (uint32_t)dev_global_idx, stream);
    }
    float acc = 0.0f;
    uint32_t base_u = (uint32_t)(layer_id * 16384 + 1000);
    uint32_t base_v = (uint32_t)(layer_id * 16384 + 9000);
    for (int q = 0; q < es_rank; ++q) {
        float u = rand_normal_2key(p_seed, base_u + (uint32_t)(q * 256 + i_row), stream);
        float v = rand_normal_2key(p_seed, base_v + (uint32_t)(q * 2048 + j_col), stream + 16u);
        acc += u * v;
    }
    return acc * rsqrtf((float)es_rank);
}

__device__ __forceinline__ void get_perturbed_wl_ex(
    int p, int dev_global_idx,
    int layer_id, int is_xbar, int i_row, int j_col,
    const float *base_log_w, const float *base_log_l,
    float es_sigma, uint32_t es_seed, int es_rank,
    const GpuTech &tech,
    float *w_um, float *l_um
) {
    float lw = base_log_w[dev_global_idx];
    float ll = base_log_l[dev_global_idx];
    if (p > 0 && es_sigma > 0.0f) {
        int pair_id = (p - 1) >> 1;
        float sgn = ((p - 1) & 1) ? -1.0f : 1.0f;
        uint32_t p_seed = es_seed + (uint32_t)pair_id * 0x9e3779b1u;
        lw += sgn * es_sigma * get_es_eps(es_rank, p_seed, layer_id, is_xbar, i_row, j_col, dev_global_idx, 1u);
        ll += sgn * es_sigma * get_es_eps(es_rank, p_seed, layer_id, is_xbar, i_row, j_col, dev_global_idx, 2u);
        if (lw < tech.log_w_min) lw = tech.log_w_min;
        if (lw > tech.log_w_max) lw = tech.log_w_max;
        if (ll < tech.log_l_min) ll = tech.log_l_min;
        if (ll > tech.log_l_max) ll = tech.log_l_max;
    }
    *w_um = __expf(lw);
    *l_um = __expf(ll);
}

__device__ __forceinline__ void get_perturbed_wl(
    int p, int dev_global_idx,
    const float *base_log_w, const float *base_log_l,
    float es_sigma, uint32_t es_seed,
    const GpuTech &tech,
    float *w_um, float *l_um
) {
    get_perturbed_wl_ex(p, dev_global_idx, 0, 0, 0, 0, base_log_w, base_log_l, es_sigma, es_seed, 0, tech, w_um, l_um);
}

__device__ __forceinline__ void resolve_device_pvt(
    int is_pmos, float w, float l,
    int k, int dev_global_idx, uint32_t pvt_seed, float pvt_scale,
    float temp_k, float ut, float dvth_g, float dbeta_g,
    const GpuTech &tech,
    float *vth_out, float *nsl_out, float *isp_out, float *lam_out
) {
    const float T_NOM = 300.15f;
    float dT = temp_k - T_NOM;
    float mu_fac = powf(temp_k / T_NOM, tech.mu_temp_exp);
    float inv_swl = rsqrtf(w * l);

    float zv = 0.0f, zb = 0.0f;
    if (pvt_scale > 0.0f) {
        uint32_t c_seed = pvt_seed + (uint32_t)k * 0x27d4eb2du;
        zv = pvt_scale * rand_normal_2key(c_seed, (uint32_t)dev_global_idx, 3u);
        zb = pvt_scale * rand_normal_2key(c_seed, (uint32_t)dev_global_idx, 4u);
    }

    float vth0 = is_pmos ? tech.vth_p0 : tech.vth_n0;
    float avt_t = is_pmos ? tech.alpha_vt_p : tech.alpha_vt_n;
    float avt_p = is_pmos ? tech.pelgrom_avt_p : tech.pelgrom_avt_n;
    float vth = vth0 - avt_t * dT + dvth_g + (avt_p * inv_swl) * zv;
    if (vth < 0.05f) vth = 0.05f;

    float nsl = is_pmos ? tech.n_slope_p : tech.n_slope_n;
    float kp0 = is_pmos ? tech.kp_p : tech.kp_n;
    float ab_p = is_pmos ? tech.pelgrom_abeta_p : tech.pelgrom_abeta_n;
    float bmult = 1.0f + dbeta_g + (ab_p * inv_swl) * zb;
    if (bmult < 0.2f) bmult = 0.2f;
    if (bmult > 3.0f) bmult = 3.0f;

    *vth_out = vth;
    *nsl_out = nsl;
    *isp_out = 2.0f * nsl * (kp0 * mu_fac) * (w / l) * (ut * ut) * bmult;
    *lam_out = (is_pmos ? tech.lambda_p0 : tech.lambda_n0) / l;
}

/*
 * Kernel 1: Solve D_in 2T Analog CMOS Inverters per (p, k, b) sample.
 * 1 thread per (p, k, b, j).
 * Produces complementary voltages xbar[p, k, b, j], accumulates inverter static power & max delay.
 */
__global__ void inverter_layer_kernel(
    int P, int K, int B, int D_in,
    int dev_offset,                 /* Global device offset of this inverter layer (2*D_in devices) */
    const float *x_in,              /* (P, K, B, D_in) if input_per_p else (K, B, D_in) */
    int input_per_p,                /* 0 for primary image input, 1 for upstream hidden layer */
    const float *base_log_w,
    const float *base_log_l,
    const float *inv_load_cap_f,    /* (D_in,) downstream gate+wire load cap on each inverter out (F) */
    const float *inv_wire_len_um,   /* (D_in,) inter-layer wirelength driven by each inverter (um) */
    int use_wires,
    float es_sigma, uint32_t es_seed,
    uint32_t pvt_seed, float pvt_scale,
    const float *temp_k, const float *vdd_k, const float *ut_k,
    const float *dvth_gn, const float *dvth_gp,
    const float *dbeta_gn, const float *dbeta_gp,
    const float *rho_wire, const float *cap_wire_mult,
    GpuTech tech,
    float *xbar_out,                /* (P, K, B, D_in) */
    float *p_stat_pkb,              /* (P, K, B) atomic-accumulated static power (W) */
    float *tau_layer_pkb            /* (P, K, B) max Elmore delay of this inverter layer (s) */
) {
    int total = P * K * B * D_in;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total) return;

    int j = tid % D_in;
    int pkb = tid / D_in;
    int b = pkb % B;
    int pk = pkb / B;
    int k = pk % K;
    int p = pk / K;

    float vdd = vdd_k[k];
    float tk = temp_k[k];
    float ut = ut_k[k];
    float vg = input_per_p ? x_in[pkb * D_in + j] : x_in[(k * B + b) * D_in + j];

    int dp = dev_offset + 2 * j;
    int dn = dev_offset + 2 * j + 1;
    float wp, lp, wn, ln;
    get_perturbed_wl(p, dp, base_log_w, base_log_l, es_sigma, es_seed, tech, &wp, &lp);
    get_perturbed_wl(p, dn, base_log_w, base_log_l, es_sigma, es_seed, tech, &wn, &ln);

    float vth_p, nsl_p, isp_p, lam_p;
    float vth_n, nsl_n, isp_n, lam_n;
    resolve_device_pvt(1, wp, lp, k, dp, pvt_seed, pvt_scale, tk, ut, dvth_gp[k], dbeta_gp[k], tech,
                       &vth_p, &nsl_p, &isp_p, &lam_p);
    resolve_device_pvt(0, wn, ln, k, dn, pvt_seed, pvt_scale, tk, ut, dvth_gn[k], dbeta_gn[k], tech,
                       &vth_n, &nsl_n, &isp_n, &lam_n);

    float rw_unit = 0.0f;
    float r_stub = 0.0f;
    if (use_wires) {
        rw_unit = tech.r_wire_ohm_per_um * rho_wire[k] * (1.0f + tech.alpha_metal_temp * (tk - 300.15f));
        if (rw_unit < 0.01f * tech.r_wire_ohm_per_um) rw_unit = 0.01f * tech.r_wire_ohm_per_um;
        r_stub = rw_unit * 2.0f + tech.r_via_ohm * rho_wire[k];
    }

    /* Scalar monotone 1-node Newton solve for V_xbar in [0, Vdd] */
    float vo = 0.5f * vdd;
    float ip = 0.0f, dp_dv = 0.0f, in_c = 0.0f, dn_dv = 0.0f;
    for (int it = 0; it < 16; ++it) {
        ekv_1node_wire_r(1, vg, vo, vdd, r_stub, r_stub, vth_p, nsl_p, isp_p, lam_p, ut, vdd, &ip, &dp_dv);
        ekv_1node_wire_r(0, vg, vo, 0.0f, r_stub, r_stub, vth_n, nsl_n, isp_n, lam_n, ut, vdd, &in_c, &dn_dv);
        float F = ip + in_c + tech.gmin * vo;
        float dF = dp_dv + dn_dv + tech.gmin;
        float dv = -F / fmaxf(dF, 1e-12f);
        if (dv > 0.30f) dv = 0.30f;
        if (dv < -0.30f) dv = -0.30f;
        float vn = vo + dv;
        if (vn < 0.0f) vn = 0.0f;
        if (vn > vdd) vn = vdd;
        vo = vn;
        if (fabsf(dv) < 1e-4f && fabsf(F) < 1e-9f) break;
    }

    xbar_out[pkb * D_in + j] = vo;

    /* Static power drawn from VDD = |ip| * Vdd */
    atomicAdd(&p_stat_pkb[pkb], fabsf(ip) * vdd);

    /* Elmore RC delay of inverter driving inter-layer wire + downstream PMOS gates */
    float g_out = fmaxf(dp_dv + dn_dv + tech.gmin, tech.gmin);
    float c_tot = tech.c_j_f_per_um * (wp + wn) + inv_load_cap_f[j];
    float rw_net = 0.0f;
    if (use_wires) {
        c_tot += tech.c_wire_f_per_um * cap_wire_mult[k] * inv_wire_len_um[j];
        rw_net = rw_unit * inv_wire_len_um[j];
    }
    float tau3 = 3.0f * (1.0f / g_out + rw_net) * c_tot;
    if (tau3 > tech.t_settle_cap_s) tau3 = tech.t_settle_cap_s;

    /* Atomic float max for positive values via uint32 reinterpret */
    unsigned int *addr_u = (unsigned int *)&tau_layer_pkb[pkb];
    unsigned int val_u = __float_as_uint(tau3);
    atomicMax(addr_u, val_u);
}

/*
 * Kernel 2: Warp-Parallel 1-Node-Per-Neuron Signed CMOS Transconductance Layer.
 * Grid: (P * K * B, D_out), Block: 32 threads (1 warp per neuron solve!).
 * Each neuron i has D_in PMOS (G=xbar_j, S=VDD) + D_in NMOS (G=x_j, S=GND) + 2 bias MOSFETs.
 */
__global__ void xbar_layer_kernel(
    int P, int K, int B, int D_in, int D_out,
    int layer_id,
    int dev_offset,                 /* Global device offset of this xbar layer: D_out * (2*D_in + 2) */
    const float *x_in,              /* (P, K, B, D_in) if input_per_p else (K, B, D_in) */
    const float *xbar_in,           /* (P, K, B, D_in) */
    int input_per_p,
    const uint8_t *active_mask,
    const float *base_log_w,
    const float *base_log_l,
    const float *stub_len_um,       /* Per-device wire stub length (um) for DC wire R */
    const float *out_load_cap_f,    /* (D_out,) downstream gate cap on each neuron output (F) */
    const float *out_wire_len_um,   /* (D_out,) wire HPWL on each neuron output (um) */
    int use_wires,
    float es_sigma, uint32_t es_seed, int es_rank,
    uint32_t pvt_seed, float pvt_scale,
    const float *temp_k, const float *vdd_k, const float *ut_k,
    const float *dvth_gn, const float *dvth_gp,
    const float *dbeta_gn, const float *dbeta_gp,
    const float *rho_wire, const float *cap_wire_mult,
    GpuTech tech,
    float *v_out,                   /* (P, K, B, D_out) */
    float *p_stat_pkb,              /* (P, K, B) accumulated static power (W) */
    float *tau_layer_pkb,           /* (P, K, B) max Elmore delay of this layer (s) */
    uint8_t *conv_pkb               /* (P, K, B) convergence flag (set 0 if failed) */
) {
    int pkb = blockIdx.x;
    int i = blockIdx.y;
    int lane = threadIdx.x;
    if (pkb >= P * K * B || i >= D_out) return;

    int b = pkb % B;
    int pk = pkb / B;
    int k = pk % K;
    int p = pk / K;

    float vdd = vdd_k[k];
    float tk = temp_k[k];
    float ut = ut_k[k];
    float dv_gp = dvth_gp[k], dv_gn = dvth_gn[k];
    float db_gp = dbeta_gp[k], db_gn = dbeta_gn[k];

    float rw_unit = 0.0f;
    float r_via_eff = 0.0f;
    if (use_wires) {
        rw_unit = tech.r_wire_ohm_per_um * rho_wire[k] * (1.0f + tech.alpha_metal_temp * (tk - 300.15f));
        if (rw_unit < 0.01f * tech.r_wire_ohm_per_um) rw_unit = 0.01f * tech.r_wire_ohm_per_um;
        r_via_eff = tech.r_via_ohm * rho_wire[k];
    }

    int stride_n = 2 * D_in + 2;
    int neuron_dev_base = dev_offset + i * stride_n;
    const float *x_ptr = input_per_p ? &x_in[pkb * D_in] : &x_in[(k * B + b) * D_in];
    const float *xb_ptr = &xbar_in[pkb * D_in];

    float vo = 0.5f * vdd;
    int converged = 0;
    float final_g_out = tech.gmin;
    float final_i_vdd = 0.0f;
    float final_c_j = 0.0f;

    /* 1-node strictly monotone scalar Newton solve (converges in ~6-10 iters!) */
    for (int it = 0; it < 18; ++it) {
        float f_loc = 0.0f;
        float df_loc = 0.0f;
        float ivdd_loc = 0.0f;
        float cj_loc = 0.0f;

        /* Stride across all D_in input pairs (PMOS on xbar_j + NMOS on x_j) */
        for (int j = lane; j < D_in; j += 32) {
            int mp = neuron_dev_base + 2 * j;
            if (active_mask[mp]) {
                float w, l, vth, nsl, isp, lam, ids, dd;
                get_perturbed_wl_ex(p, mp, layer_id, 1, i, 2 * j, base_log_w, base_log_l, es_sigma, es_seed, es_rank, tech, &w, &l);
                resolve_device_pvt(1, w, l, k, mp, pvt_seed, pvt_scale, tk, ut, dv_gp, db_gp, tech,
                                   &vth, &nsl, &isp, &lam);
                float rd = use_wires ? (rw_unit * stub_len_um[mp] + r_via_eff) : 0.0f;
                float rs = use_wires ? (rw_unit * 2.0f + r_via_eff) : 0.0f;
                ekv_1node_wire_r(1, xb_ptr[j], vo, vdd, rd, rs, vth, nsl, isp, lam, ut, vdd, &ids, &dd);
                f_loc += ids;
                df_loc += dd;
                ivdd_loc += fabsf(ids);
                if (it == 0) cj_loc += tech.c_j_f_per_um * w;
            }
            int mn = neuron_dev_base + 2 * j + 1;
            if (active_mask[mn]) {
                float w, l, vth, nsl, isp, lam, ids, dd;
                get_perturbed_wl_ex(p, mn, layer_id, 1, i, 2 * j + 1, base_log_w, base_log_l, es_sigma, es_seed, es_rank, tech, &w, &l);
                resolve_device_pvt(0, w, l, k, mn, pvt_seed, pvt_scale, tk, ut, dv_gn, db_gn, tech,
                                   &vth, &nsl, &isp, &lam);
                float rd = use_wires ? (rw_unit * stub_len_um[mn] + r_via_eff) : 0.0f;
                float rs = use_wires ? (rw_unit * 2.0f + r_via_eff) : 0.0f;
                ekv_1node_wire_r(0, x_ptr[j], vo, 0.0f, rd, rs, vth, nsl, isp, lam, ut, vdd, &ids, &dd);
                f_loc += ids;
                df_loc += dd;
                if (it == 0) cj_loc += tech.c_j_f_per_um * w;
            }
        }

        /* Lane 0 also adds the 2 learned bias devices (bias PMOS G=0 + bias NMOS G=Vdd) */
        if (lane == 0) {
            int mbp = neuron_dev_base + 2 * D_in;
            if (active_mask[mbp]) {
                float w, l, vth, nsl, isp, lam, ids, dd;
                get_perturbed_wl(p, mbp, base_log_w, base_log_l, es_sigma, es_seed, tech, &w, &l);
                resolve_device_pvt(1, w, l, k, mbp, pvt_seed, pvt_scale, tk, ut, dv_gp, db_gp, tech,
                                   &vth, &nsl, &isp, &lam);
                float rd = use_wires ? (rw_unit * stub_len_um[mbp] + r_via_eff) : 0.0f;
                float rs = use_wires ? (rw_unit * 2.0f + r_via_eff) : 0.0f;
                ekv_1node_wire_r(1, 0.0f, vo, vdd, rd, rs, vth, nsl, isp, lam, ut, vdd, &ids, &dd);
                f_loc += ids;
                df_loc += dd;
                ivdd_loc += fabsf(ids);
                if (it == 0) cj_loc += tech.c_j_f_per_um * w;
            }
            int mbn = neuron_dev_base + 2 * D_in + 1;
            if (active_mask[mbn]) {
                float w, l, vth, nsl, isp, lam, ids, dd;
                get_perturbed_wl(p, mbn, base_log_w, base_log_l, es_sigma, es_seed, tech, &w, &l);
                resolve_device_pvt(0, w, l, k, mbn, pvt_seed, pvt_scale, tk, ut, dv_gn, db_gn, tech,
                                   &vth, &nsl, &isp, &lam);
                float rd = use_wires ? (rw_unit * stub_len_um[mbn] + r_via_eff) : 0.0f;
                float rs = use_wires ? (rw_unit * 2.0f + r_via_eff) : 0.0f;
                ekv_1node_wire_r(0, vdd, vo, 0.0f, rd, rs, vth, nsl, isp, lam, ut, vdd, &ids, &dd);
                f_loc += ids;
                df_loc += dd;
                if (it == 0) cj_loc += tech.c_j_f_per_um * w;
            }
            f_loc += tech.gmin * vo;
            df_loc += tech.gmin;
        }

        /* 5-cycle warp reduction */
        unsigned mask = 0xffffffffu;
        for (int offset = 16; offset > 0; offset >>= 1) {
            f_loc += __shfl_down_sync(mask, f_loc, offset);
            df_loc += __shfl_down_sync(mask, df_loc, offset);
            ivdd_loc += __shfl_down_sync(mask, ivdd_loc, offset);
            if (it == 0) cj_loc += __shfl_down_sync(mask, cj_loc, offset);
        }

        if (it == 0 && lane == 0) final_c_j = cj_loc;

        int done = 0;
        if (lane == 0) {
            float dv = -f_loc / fmaxf(df_loc, 1e-12f);
            if (dv > 0.30f) dv = 0.30f;
            if (dv < -0.30f) dv = -0.30f;
            float vn = vo + dv;
            if (vn < 0.0f) vn = 0.0f;
            if (vn > vdd) vn = vdd;
            vo = vn;
            final_g_out = fmaxf(df_loc, tech.gmin);
            final_i_vdd = ivdd_loc;
            if (it > 0 && fabsf(dv) < 1e-4f && fabsf(f_loc) < 1e-8f) {
                converged = 1;
                done = 1;
            }
        }
        vo = __shfl_sync(mask, vo, 0);
        done = __shfl_sync(mask, done, 0);
        if (done) break;
    }

    if (lane == 0) {
        v_out[pkb * D_out + i] = vo;
        atomicAdd(&p_stat_pkb[pkb], final_i_vdd * vdd);
        if (!converged) conv_pkb[pkb] = 0;

        float c_tot = final_c_j + out_load_cap_f[i];
        float rw_net = 0.0f;
        if (use_wires) {
            c_tot += tech.c_wire_f_per_um * cap_wire_mult[k] * out_wire_len_um[i];
            rw_net = rw_unit * out_wire_len_um[i];
        }
        float tau3 = 3.0f * (1.0f / final_g_out + rw_net) * c_tot;
        if (tau3 > tech.t_settle_cap_s) tau3 = tech.t_settle_cap_s;
        unsigned int *addr_u = (unsigned int *)&tau_layer_pkb[pkb];
        atomicMax(addr_u, __float_as_uint(tau3));
    }
}

/*
 * Kernel 3: Aggregate per-circuit (P) CE, std(CE), accuracy, worst-corner acc, energy, power, delay.
 * 1 thread per circuit p in [0, P).
 */
__global__ void aggregate_metrics_kernel(
    int P, int K, int B, int C_out, int n_layers_total,
    const float *v_out_final,       /* (P, K, B, C_out) */
    const int64_t *y_true_b,        /* (B,) */
    const float *vdd_k,             /* (K,) */
    const float *p_stat_pkb,        /* (P, K, B) */
    const float *tau_layers_pkb,    /* (n_layers_total, P, K, B) */
    const uint8_t *conv_pkb,        /* (P, K, B) */
    const float *e_dyn_pk,          /* (P, K) optional precomputed dynamic energy (J) */
    float logit_scale,
    float t_clk_s,
    float *out_mean_ce,
    float *out_std_ce,
    float *out_acc,
    float *out_worst_acc,
    float *out_conv,
    float *out_energy_fJ,
    float *out_power_uW,
    float *out_delay_ns
) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= P) return;

    double sum_ce = 0.0, sum_ce2 = 0.0;
    double sum_acc = 0.0, worst_acc = 1.0;
    double sum_conv = 0.0, sum_p = 0.0, sum_d = 0.0, sum_e = 0.0;

    int stride_layer = P * K * B;

    for (int k = 0; k < K; ++k) {
        float vdd = vdd_k[k];
        double ce_k = 0.0, acc_k = 0.0, p_k = 0.0, d_k = 0.0;
        for (int b = 0; b < B; ++b) {
            int pkb = (p * K + k) * B + b;
            const float *vo = &v_out_final[pkb * C_out];
            float max_l = -1e30f;
            float best_v = -1e30f;
            int best_c = 0;
            for (int c = 0; c < C_out; ++c) {
                float l = logit_scale * (vo[c] / vdd);
                if (l > max_l) max_l = l;
                if (vo[c] > best_v) {
                    best_v = vo[c];
                    best_c = c;
                }
            }
            float sum_e_s = 0.0f;
            for (int c = 0; c < C_out; ++c) {
                sum_e_s += expf(logit_scale * (vo[c] / vdd) - max_l);
            }
            int yt = (int)y_true_b[b];
            float y_l = logit_scale * (vo[yt] / vdd) - max_l;
            ce_k += (double)(logf(sum_e_s) - y_l);
            if (best_c == yt) acc_k += 1.0;

            sum_conv += (double)conv_pkb[pkb];
            p_k += (double)p_stat_pkb[pkb];
            double t_kb = 0.0;
            for (int ly = 0; ly < n_layers_total; ++ly) {
                t_kb += (double)tau_layers_pkb[ly * stride_layer + pkb];
            }
            if (t_kb < (double)t_clk_s) t_kb = (double)t_clk_s;
            d_k += t_kb;
        }
        ce_k /= (double)B;
        acc_k /= (double)B;
        p_k /= (double)B;
        d_k /= (double)B;

        sum_ce += ce_k;
        sum_ce2 += ce_k * ce_k;
        sum_acc += acc_k;
        if (acc_k < worst_acc) worst_acc = acc_k;
        sum_p += p_k;
        sum_d += d_k;
        double ed = (e_dyn_pk != NULL) ? (double)e_dyn_pk[p * K + k] : 0.0;
        sum_e += ed + p_k * d_k;
    }

    double mean_ce = sum_ce / (double)K;
    double var_ce = (sum_ce2 / (double)K) - mean_ce * mean_ce;
    if (var_ce < 0.0) var_ce = 0.0;

    out_mean_ce[p] = (float)mean_ce;
    out_std_ce[p] = (K > 1) ? (float)sqrt(var_ce) : 0.0f;
    out_acc[p] = (float)(sum_acc / (double)K);
    out_worst_acc[p] = (float)worst_acc;
    out_conv[p] = (float)(sum_conv / (double)(K * B));
    out_energy_fJ[p] = (float)((sum_e / (double)K) * 1e15);
    out_power_uW[p] = (float)((sum_p / (double)K) * 1e6);
    out_delay_ns[p] = (float)((sum_d / (double)K) * 1e9);
}

/* Kernel 4: Accumulate dynamic switching energy C_i * Var_b(V_i) for a node vector of width W_nodes. */
__global__ void accum_edyn_kernel(
    int P, int K, int B, int W_nodes,
    const float *v_pkbw,            /* (P, K, B, W_nodes) */
    const float *c_base_f,          /* (W_nodes,) fixed device+load cap (F) */
    const float *wire_len_um,       /* (W_nodes,) wirelength (um) */
    int use_wires,
    float c_wire_f_per_um,
    const float *cap_wire_mult,     /* (K,) */
    float *e_dyn_pk                 /* (P, K) accumulated in J */
) {
    int pk = blockIdx.x;
    int i = blockIdx.y * blockDim.x + threadIdx.x;
    if (pk >= P * K || i >= W_nodes || B <= 1) return;

    int k = pk % K;
    float ci = c_base_f[i] + (use_wires ? (c_wire_f_per_um * cap_wire_mult[k] * wire_len_um[i]) : 0.0f);
    if (ci <= 0.0f) return;

    float mean = 0.0f;
    for (int b = 0; b < B; ++b) {
        mean += v_pkbw[(pk * B + b) * W_nodes + i];
    }
    mean /= (float)B;
    float var = 0.0f;
    for (int b = 0; b < B; ++b) {
        float dv = v_pkbw[(pk * B + b) * W_nodes + i] - mean;
        var += dv * dv;
    }
    var /= (float)B;
    atomicAdd(&e_dyn_pk[pk], ci * var);
}

/* Kernel 5: Apply Adam-ES update directly on GPU (supports both isotropic and low-rank EGGROLL ES!). */
__global__ void adam_es_update_kernel(
    int M, int n_pairs, int n_layers,
    const int32_t *dims_dev,
    const int32_t *xbar_off_dev,
    const uint8_t *active_mask,
    const float *diff_pairs,        /* (n_pairs,) shaped(f_pos) - shaped(f_neg) */
    float es_sigma, uint32_t es_seed, int es_rank,
    float lr, float beta1, float beta2, int step_t,
    GpuTech tech,
    float *log_w, float *log_l,
    float *m_w, float *v_w,
    float *m_l, float *v_l
) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M || !active_mask[m]) return;

    /* Determine whether device m is an xbar synapse (for low-rank outer product) or inverter/bias */
    int layer_id = 0, is_xbar = 0, i_row = 0, j_col = 0;
    if (es_rank > 0) {
        for (int l = 0; l < n_layers; ++l) {
            int d_in = dims_dev[l];
            int d_out = dims_dev[l + 1];
            int xo = xbar_off_dev[l];
            int stride = 2 * d_in + 2;
            if (m >= xo && m < xo + d_out * stride) {
                int rel = m - xo;
                int loc_j = rel % stride;
                if (loc_j < 2 * d_in) {
                    layer_id = l;
                    is_xbar = 1;
                    i_row = rel / stride;
                    j_col = loc_j;
                }
                break;
            }
        }
    }

    float gw = 0.0f;
    float gl = 0.0f;
    for (int k = 0; k < n_pairs; ++k) {
        float d = diff_pairs[k];
        uint32_t p_seed = es_seed + (uint32_t)k * 0x9e3779b1u;
        gw += d * get_es_eps(es_rank, p_seed, layer_id, is_xbar, i_row, j_col, m, 1u);
        gl += d * get_es_eps(es_rank, p_seed, layer_id, is_xbar, i_row, j_col, m, 2u);
    }
    float inv = 1.0f / ((float)n_pairs * es_sigma);
    gw *= inv;
    gl *= inv;

    float mw = beta1 * m_w[m] + (1.0f - beta1) * gw;
    float vw = beta2 * v_w[m] + (1.0f - beta2) * gw * gw;
    float ml = beta1 * m_l[m] + (1.0f - beta1) * gl;
    float vl = beta2 * v_l[m] + (1.0f - beta2) * gl * gl;
    m_w[m] = mw; v_w[m] = vw;
    m_l[m] = ml; v_l[m] = vl;

    float bc1 = 1.0f - powf(beta1, (float)step_t);
    float bc2 = 1.0f - powf(beta2, (float)step_t);
    float lw = log_w[m] + lr * (mw / bc1) / (sqrtf(vw / bc2) + 1e-8f);
    float ll = log_l[m] + lr * (ml / bc1) / (sqrtf(vl / bc2) + 1e-8f);
    if (lw < tech.log_w_min) lw = tech.log_w_min;
    if (lw > tech.log_w_max) lw = tech.log_w_max;
    if (ll < tech.log_l_min) ll = tech.log_l_min;
    if (ll > tech.log_l_max) ll = tech.log_l_max;
    log_w[m] = lw;
    log_l[m] = ll;
}

/* ===================== C API Wrapper ===================== */

extern "C" {

typedef struct {
    int n_layers;         /* Number of xbar weight layers (1, 2, 3...) */
    int dims[8];          /* dims[0]..dims[n_layers] */
    int inv_dev_off[8];   /* Device offset of inverter sub-stage l */
    int xbar_dev_off[8];  /* Device offset of xbar sub-stage l */
    int total_devs;

    /* Device buffers for base genome & Adam moments */
    int32_t *d_dims, *d_xbar_off;
    uint8_t *d_active;
    float *d_log_w, *d_log_l;
    float *d_m_w, *d_v_w, *d_m_l, *d_v_l;
    float *d_stub_len;

    /* Per-layer wire & load cap arrays */
    float *d_inv_load_cap[8];
    float *d_inv_wire_len[8];
    float *d_out_load_cap[8];
    float *d_out_wire_len[8];

    /* Dynamic scratch (resized on demand) */
    int cap_PKB, cap_P, cap_K, cap_B, cap_pairs;
    float *d_x_in, *d_buf_a, *d_buf_b, *d_xbar_tmp;
    int64_t *d_y_true;
    float *d_temp_k, *d_vdd_k, *d_ut_k, *d_dvth_gn, *d_dvth_gp, *d_dbeta_gn, *d_dbeta_gp;
    float *d_rho_wire, *d_cap_wire_mult;
    float *d_p_stat_pkb, *d_tau_layers_pkb, *d_e_dyn_pk;
    uint8_t *d_conv_pkb;
    float *d_out_ce, *d_out_std, *d_out_acc, *d_out_wacc, *d_out_conv, *d_out_e, *d_out_p, *d_out_d;
    float *d_diff_pairs;
} CudaXbarHandle;

static void ensure_scratch(CudaXbarHandle *h, int P, int K, int B, int n_pairs) {
    int pkb = P * K * B;
    int max_dim = 0;
    for (int l = 0; l <= h->n_layers; ++l) {
        if (h->dims[l] > max_dim) max_dim = h->dims[l];
    }
    if (pkb > h->cap_PKB) {
        if (h->d_buf_a) cudaFree(h->d_buf_a);
        if (h->d_buf_b) cudaFree(h->d_buf_b);
        if (h->d_xbar_tmp) cudaFree(h->d_xbar_tmp);
        if (h->d_p_stat_pkb) cudaFree(h->d_p_stat_pkb);
        if (h->d_tau_layers_pkb) cudaFree(h->d_tau_layers_pkb);
        if (h->d_conv_pkb) cudaFree(h->d_conv_pkb);
        cudaMalloc(&h->d_buf_a, (size_t)pkb * max_dim * sizeof(float));
        cudaMalloc(&h->d_buf_b, (size_t)pkb * max_dim * sizeof(float));
        cudaMalloc(&h->d_xbar_tmp, (size_t)pkb * max_dim * sizeof(float));
        cudaMalloc(&h->d_p_stat_pkb, (size_t)pkb * sizeof(float));
        cudaMalloc(&h->d_tau_layers_pkb, (size_t)(2 * h->n_layers) * pkb * sizeof(float));
        cudaMalloc(&h->d_conv_pkb, (size_t)pkb * sizeof(uint8_t));
        h->cap_PKB = pkb;
    }
    if (K * B > h->cap_K * h->cap_B) {
        if (h->d_x_in) cudaFree(h->d_x_in);
        cudaMalloc(&h->d_x_in, (size_t)K * B * h->dims[0] * sizeof(float));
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
    if (P * K > h->cap_P * h->cap_K || P > h->cap_P) {
        if (h->d_e_dyn_pk) cudaFree(h->d_e_dyn_pk);
        cudaMalloc(&h->d_e_dyn_pk, (size_t)P * K * sizeof(float));
    }
    if (P > h->cap_P) {
        if (h->d_out_ce) {
            cudaFree(h->d_out_ce); cudaFree(h->d_out_std); cudaFree(h->d_out_acc);
            cudaFree(h->d_out_wacc); cudaFree(h->d_out_conv); cudaFree(h->d_out_e);
            cudaFree(h->d_out_p); cudaFree(h->d_out_d);
        }
        cudaMalloc(&h->d_out_ce, (size_t)P * sizeof(float));
        cudaMalloc(&h->d_out_std, (size_t)P * sizeof(float));
        cudaMalloc(&h->d_out_acc, (size_t)P * sizeof(float));
        cudaMalloc(&h->d_out_wacc, (size_t)P * sizeof(float));
        cudaMalloc(&h->d_out_conv, (size_t)P * sizeof(float));
        cudaMalloc(&h->d_out_e, (size_t)P * sizeof(float));
        cudaMalloc(&h->d_out_p, (size_t)P * sizeof(float));
        cudaMalloc(&h->d_out_d, (size_t)P * sizeof(float));
        h->cap_P = P;
    }
    if (n_pairs > h->cap_pairs) {
        if (h->d_diff_pairs) cudaFree(h->d_diff_pairs);
        cudaMalloc(&h->d_diff_pairs, (size_t)n_pairs * sizeof(float));
        h->cap_pairs = n_pairs;
    }
}

void *cuda_xbar_create(
    int n_layers,
    const int32_t *dims,
    const uint8_t *active,
    const float *log_w,
    const float *log_l,
    const float *stub_len_um,
    const float *all_inv_load_cap,
    const float *all_inv_wire_len,
    const float *all_out_load_cap,
    const float *all_out_wire_len
) {
    CudaXbarHandle *h = (CudaXbarHandle *)calloc(1, sizeof(CudaXbarHandle));
    h->n_layers = n_layers;
    int off = 0;
    int inv_off = 0, out_off = 0;
    for (int l = 0; l <= n_layers; ++l) h->dims[l] = dims[l];
    for (int l = 0; l < n_layers; ++l) {
        h->inv_dev_off[l] = off;
        off += 2 * dims[l];
        h->xbar_dev_off[l] = off;
        off += dims[l + 1] * (2 * dims[l] + 2);

        cudaMalloc(&h->d_inv_load_cap[l], (size_t)dims[l] * sizeof(float));
        cudaMalloc(&h->d_inv_wire_len[l], (size_t)dims[l] * sizeof(float));
        cudaMalloc(&h->d_out_load_cap[l], (size_t)dims[l + 1] * sizeof(float));
        cudaMalloc(&h->d_out_wire_len[l], (size_t)dims[l + 1] * sizeof(float));
        cudaMemcpy(h->d_inv_load_cap[l], &all_inv_load_cap[inv_off], (size_t)dims[l] * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(h->d_inv_wire_len[l], &all_inv_wire_len[inv_off], (size_t)dims[l] * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(h->d_out_load_cap[l], &all_out_load_cap[out_off], (size_t)dims[l + 1] * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(h->d_out_wire_len[l], &all_out_wire_len[out_off], (size_t)dims[l + 1] * sizeof(float), cudaMemcpyHostToDevice);
        inv_off += dims[l];
        out_off += dims[l + 1];
    }
    h->total_devs = off;

    cudaMalloc(&h->d_dims, (size_t)(n_layers + 1) * sizeof(int32_t));
    cudaMalloc(&h->d_xbar_off, (size_t)n_layers * sizeof(int32_t));
    cudaMemcpy(h->d_dims, h->dims, (size_t)(n_layers + 1) * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(h->d_xbar_off, h->xbar_dev_off, (size_t)n_layers * sizeof(int32_t), cudaMemcpyHostToDevice);

    cudaMalloc(&h->d_active, (size_t)off * sizeof(uint8_t));
    cudaMalloc(&h->d_log_w, (size_t)off * sizeof(float));
    cudaMalloc(&h->d_log_l, (size_t)off * sizeof(float));
    cudaMalloc(&h->d_m_w, (size_t)off * sizeof(float));
    cudaMalloc(&h->d_v_w, (size_t)off * sizeof(float));
    cudaMalloc(&h->d_m_l, (size_t)off * sizeof(float));
    cudaMalloc(&h->d_v_l, (size_t)off * sizeof(float));
    cudaMalloc(&h->d_stub_len, (size_t)off * sizeof(float));

    cudaMemcpy(h->d_active, active, (size_t)off * sizeof(uint8_t), cudaMemcpyHostToDevice);
    cudaMemcpy(h->d_log_w, log_w, (size_t)off * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(h->d_log_l, log_l, (size_t)off * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(h->d_stub_len, stub_len_um, (size_t)off * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(h->d_m_w, 0, (size_t)off * sizeof(float));
    cudaMemset(h->d_v_w, 0, (size_t)off * sizeof(float));
    cudaMemset(h->d_m_l, 0, (size_t)off * sizeof(float));
    cudaMemset(h->d_v_l, 0, (size_t)off * sizeof(float));
    return (void *)h;
}

void cuda_xbar_update_mask_and_wires(
    void *handle,
    const uint8_t *active,
    const float *log_w,
    const float *log_l,
    const float *stub_len_um,
    const float *all_inv_load_cap,
    const float *all_inv_wire_len,
    const float *all_out_load_cap,
    const float *all_out_wire_len,
    int reset_adam
) {
    CudaXbarHandle *h = (CudaXbarHandle *)handle;
    int off = h->total_devs;
    cudaMemcpy(h->d_active, active, (size_t)off * sizeof(uint8_t), cudaMemcpyHostToDevice);
    cudaMemcpy(h->d_log_w, log_w, (size_t)off * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(h->d_log_l, log_l, (size_t)off * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(h->d_stub_len, stub_len_um, (size_t)off * sizeof(float), cudaMemcpyHostToDevice);
    int inv_off = 0, out_off = 0;
    for (int l = 0; l < h->n_layers; ++l) {
        cudaMemcpy(h->d_inv_load_cap[l], &all_inv_load_cap[inv_off], (size_t)h->dims[l] * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(h->d_inv_wire_len[l], &all_inv_wire_len[inv_off], (size_t)h->dims[l] * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(h->d_out_load_cap[l], &all_out_load_cap[out_off], (size_t)h->dims[l + 1] * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(h->d_out_wire_len[l], &all_out_wire_len[out_off], (size_t)h->dims[l + 1] * sizeof(float), cudaMemcpyHostToDevice);
        inv_off += h->dims[l];
        out_off += h->dims[l + 1];
    }
    if (reset_adam) {
        cudaMemset(h->d_m_w, 0, (size_t)off * sizeof(float));
        cudaMemset(h->d_v_w, 0, (size_t)off * sizeof(float));
        cudaMemset(h->d_m_l, 0, (size_t)off * sizeof(float));
        cudaMemset(h->d_v_l, 0, (size_t)off * sizeof(float));
    }
}

/* Selective Adam moment reset for newly regrown slots (preserving moments of surviving devices!). */
__global__ void selective_reset_adam_kernel(
    int M, const uint8_t *reset_mask, float *m_w, float *v_w, float *m_l, float *v_l
) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M || !reset_mask[m]) return;
    m_w[m] = 0.0f; v_w[m] = 0.0f;
    m_l[m] = 0.0f; v_l[m] = 0.0f;
}

void cuda_xbar_reset_adam_subset(void *handle, const uint8_t *reset_mask) {
    CudaXbarHandle *h = (CudaXbarHandle *)handle;
    uint8_t *d_rm = NULL;
    cudaMalloc(&d_rm, (size_t)h->total_devs * sizeof(uint8_t));
    cudaMemcpy(d_rm, reset_mask, (size_t)h->total_devs * sizeof(uint8_t), cudaMemcpyHostToDevice);
    int blk = 256;
    int grd = (h->total_devs + blk - 1) / blk;
    selective_reset_adam_kernel<<<grd, blk>>>(h->total_devs, d_rm, h->d_m_w, h->d_v_w, h->d_m_l, h->d_v_l);
    cudaDeviceSynchronize();
    cudaFree(d_rm);
}

void cuda_xbar_download_wl(void *handle, float *log_w_out, float *log_l_out) {
    CudaXbarHandle *h = (CudaXbarHandle *)handle;
    cudaMemcpy(log_w_out, h->d_log_w, (size_t)h->total_devs * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(log_l_out, h->d_log_l, (size_t)h->total_devs * sizeof(float), cudaMemcpyDeviceToHost);
}

void cuda_xbar_eval(
    void *handle,
    int P, int K, int B,
    const float *x_in_kbn,          /* (K, B, dims[0]) in Volts! */
    const int64_t *y_true_b,        /* (B,) */
    const float *temp_k, const float *vdd_k, const float *ut_k,
    const float *dvth_gn, const float *dvth_gp,
    const float *dbeta_gn, const float *dbeta_gp,
    const float *rho_wire, const float *cap_wire_mult,
    int use_wires,
    float es_sigma, uint32_t es_seed, int es_rank,
    uint32_t pvt_seed, float pvt_scale,
    const GpuTech *tech,
    float logit_scale,
    float *out_mean_ce, float *out_std_ce, float *out_acc, float *out_worst_acc,
    float *out_conv, float *out_energy_fJ, float *out_power_uW, float *out_delay_ns
) {
    CudaXbarHandle *h = (CudaXbarHandle *)handle;
    ensure_scratch(h, P, K, B, 1);

    int pkb = P * K * B;
    cudaMemcpy(h->d_x_in, x_in_kbn, (size_t)K * B * h->dims[0] * sizeof(float), cudaMemcpyHostToDevice);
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

    cudaMemset(h->d_p_stat_pkb, 0, (size_t)pkb * sizeof(float));
    cudaMemset(h->d_tau_layers_pkb, 0, (size_t)(2 * h->n_layers) * pkb * sizeof(float));
    cudaMemset(h->d_conv_pkb, 1, (size_t)pkb * sizeof(uint8_t));
    cudaMemset(h->d_e_dyn_pk, 0, (size_t)P * K * sizeof(float));

    const float *cur_x = h->d_x_in;
    float *cur_out = h->d_buf_a;
    float *alt_out = h->d_buf_b;

    for (int l = 0; l < h->n_layers; ++l) {
        int d_in = h->dims[l];
        int d_out = h->dims[l + 1];
        int input_per_p = (l > 0) ? 1 : 0;

        /* Sub-stage A: 2T Input/Hidden Inverters */
        int n_inv_thr = pkb * d_in;
        int blk_inv = 256;
        int grd_inv = (n_inv_thr + blk_inv - 1) / blk_inv;
        inverter_layer_kernel<<<grd_inv, blk_inv>>>(
            P, K, B, d_in, h->inv_dev_off[l],
            cur_x, input_per_p,
            h->d_log_w, h->d_log_l,
            h->d_inv_load_cap[l], h->d_inv_wire_len[l],
            use_wires, es_sigma, es_seed, pvt_seed, pvt_scale,
            h->d_temp_k, h->d_vdd_k, h->d_ut_k,
            h->d_dvth_gn, h->d_dvth_gp, h->d_dbeta_gn, h->d_dbeta_gp,
            h->d_rho_wire, h->d_cap_wire_mult, *tech,
            h->d_xbar_tmp, h->d_p_stat_pkb,
            &h->d_tau_layers_pkb[(2 * l) * pkb]
        );

        /* Accumulate dynamic energy of inverter output nets */
        dim3 grd_ed_inv(P * K, (d_in + 63) / 64);
        accum_edyn_kernel<<<grd_ed_inv, 64>>>(
            P, K, B, d_in, h->d_xbar_tmp,
            h->d_inv_load_cap[l], h->d_inv_wire_len[l],
            use_wires, tech->c_wire_f_per_um, h->d_cap_wire_mult,
            h->d_e_dyn_pk
        );

        /* Sub-stage B: Warp-parallel 1-node-per-neuron Transconductance Layer */
        dim3 grd_xb(pkb, d_out);
        xbar_layer_kernel<<<grd_xb, 32>>>(
            P, K, B, d_in, d_out, l, h->xbar_dev_off[l],
            cur_x, h->d_xbar_tmp, input_per_p,
            h->d_active, h->d_log_w, h->d_log_l, h->d_stub_len,
            h->d_out_load_cap[l], h->d_out_wire_len[l],
            use_wires, es_sigma, es_seed, es_rank, pvt_seed, pvt_scale,
            h->d_temp_k, h->d_vdd_k, h->d_ut_k,
            h->d_dvth_gn, h->d_dvth_gp, h->d_dbeta_gn, h->d_dbeta_gp,
            h->d_rho_wire, h->d_cap_wire_mult, *tech,
            cur_out, h->d_p_stat_pkb,
            &h->d_tau_layers_pkb[(2 * l + 1) * pkb],
            h->d_conv_pkb
        );

        /* Accumulate dynamic energy of neuron output nets */
        dim3 grd_ed_out(P * K, (d_out + 63) / 64);
        accum_edyn_kernel<<<grd_ed_out, 64>>>(
            P, K, B, d_out, cur_out,
            h->d_out_load_cap[l], h->d_out_wire_len[l],
            use_wires, tech->c_wire_f_per_um, h->d_cap_wire_mult,
            h->d_e_dyn_pk
        );

        cur_x = cur_out;
        float *tmp = cur_out;
        cur_out = alt_out;
        alt_out = tmp;
    }

    int grd_agg = (P + 63) / 64;
    aggregate_metrics_kernel<<<grd_agg, 64>>>(
        P, K, B, h->dims[h->n_layers], 2 * h->n_layers,
        cur_x, h->d_y_true, h->d_vdd_k,
        h->d_p_stat_pkb, h->d_tau_layers_pkb, h->d_conv_pkb, h->d_e_dyn_pk,
        logit_scale, tech->t_clk_s,
        h->d_out_ce, h->d_out_std, h->d_out_acc, h->d_out_wacc,
        h->d_out_conv, h->d_out_e, h->d_out_p, h->d_out_d
    );

    cudaDeviceSynchronize();
    cudaMemcpy(out_mean_ce, h->d_out_ce, (size_t)P * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(out_std_ce, h->d_out_std, (size_t)P * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(out_acc, h->d_out_acc, (size_t)P * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(out_worst_acc, h->d_out_wacc, (size_t)P * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(out_conv, h->d_out_conv, (size_t)P * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(out_energy_fJ, h->d_out_e, (size_t)P * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(out_power_uW, h->d_out_p, (size_t)P * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(out_delay_ns, h->d_out_d, (size_t)P * sizeof(float), cudaMemcpyDeviceToHost);
}

void cuda_xbar_adam_step(
    void *handle,
    int n_pairs,
    const float *diff_pairs,
    float es_sigma, uint32_t es_seed, int es_rank,
    float lr, float beta1, float beta2, int step_t,
    const GpuTech *tech
) {
    CudaXbarHandle *h = (CudaXbarHandle *)handle;
    ensure_scratch(h, 1, 1, 1, n_pairs);
    cudaMemcpy(h->d_diff_pairs, diff_pairs, (size_t)n_pairs * sizeof(float), cudaMemcpyHostToDevice);
    int blk = 256;
    int grd = (h->total_devs + blk - 1) / blk;
    adam_es_update_kernel<<<grd, blk>>>(
        h->total_devs, n_pairs, h->n_layers, h->d_dims, h->d_xbar_off,
        h->d_active, h->d_diff_pairs,
        es_sigma, es_seed, es_rank, lr, beta1, beta2, step_t, *tech,
        h->d_log_w, h->d_log_l, h->d_m_w, h->d_v_w, h->d_m_l, h->d_v_l
    );
    cudaDeviceSynchronize();
}

void cuda_xbar_destroy(void *handle) {
    CudaXbarHandle *h = (CudaXbarHandle *)handle;
    if (!h) return;
    cudaFree(h->d_dims); cudaFree(h->d_xbar_off);
    cudaFree(h->d_active); cudaFree(h->d_log_w); cudaFree(h->d_log_l);
    cudaFree(h->d_m_w); cudaFree(h->d_v_w); cudaFree(h->d_m_l); cudaFree(h->d_v_l);
    cudaFree(h->d_stub_len);
    for (int l = 0; l < h->n_layers; ++l) {
        cudaFree(h->d_inv_load_cap[l]); cudaFree(h->d_inv_wire_len[l]);
        cudaFree(h->d_out_load_cap[l]); cudaFree(h->d_out_wire_len[l]);
    }
    if (h->d_x_in) cudaFree(h->d_x_in);
    if (h->d_buf_a) cudaFree(h->d_buf_a);
    if (h->d_buf_b) cudaFree(h->d_buf_b);
    if (h->d_xbar_tmp) cudaFree(h->d_xbar_tmp);
    if (h->d_y_true) cudaFree(h->d_y_true);
    if (h->d_temp_k) {
        cudaFree(h->d_temp_k); cudaFree(h->d_vdd_k); cudaFree(h->d_ut_k);
        cudaFree(h->d_dvth_gn); cudaFree(h->d_dvth_gp);
        cudaFree(h->d_dbeta_gn); cudaFree(h->d_dbeta_gp);
        cudaFree(h->d_rho_wire); cudaFree(h->d_cap_wire_mult);
    }
    if (h->d_p_stat_pkb) cudaFree(h->d_p_stat_pkb);
    if (h->d_tau_layers_pkb) cudaFree(h->d_tau_layers_pkb);
    if (h->d_e_dyn_pk) cudaFree(h->d_e_dyn_pk);
    if (h->d_conv_pkb) cudaFree(h->d_conv_pkb);
    if (h->d_out_ce) {
        cudaFree(h->d_out_ce); cudaFree(h->d_out_std); cudaFree(h->d_out_acc);
        cudaFree(h->d_out_wacc); cudaFree(h->d_out_conv); cudaFree(h->d_out_e);
        cudaFree(h->d_out_p); cudaFree(h->d_out_d);
    }
    if (h->d_diff_pairs) cudaFree(h->d_diff_pairs);
    free(h);
}

} /* extern "C" */
