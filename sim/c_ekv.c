/*
 * Fast OpenMP-parallel EKV MOSFET + Physical Wire-RC KCL Solver.
 *
 * Models:
 *  - Smooth EKV MOSFET compact model (weak/moderate/strong inversion, symmetric D<->S)
 *  - Exact implicit series wire resistance (R_d, R_s) per transistor terminal inside KCL
 *    with exact Implicit Function Theorem analytical Jacobians (no extra KCL nodes!)
 *  - Per-net HPWL wire capacitance + MOSFET gate/junction capacitance
 *  - Dynamic switching energy E_dyn = sum_i C_i * Var_b(V_i(b))
 *  - Elmore RC settling delay tau_i = (1/G_ii + R_wire_i) * C_i
 *  - Supports both flat (unblocked) and layered/blocked (DAG) CMOS arrays,
 *    parallelized across populations/circuits via OpenMP.
 */

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#define MAX_FREE_STACK 64

typedef struct {
    double vdd_nom;
    double vth_n0;
    double vth_p0;
    double kp_n;
    double kp_p;
    double n_slope_n;
    double n_slope_p;
    double lambda_n0;
    double lambda_p0;
    double alpha_vt_n;
    double alpha_vt_p;
    double mu_temp_exp;
    double pelgrom_avt_n;
    double pelgrom_avt_p;
    double pelgrom_abeta_n;
    double pelgrom_abeta_p;
    double gmin;
    /* Wire & parasitic capacitance parameters (SI units, lengths in um) */
    double r_wire_ohm_per_um;   /* Metal resistance per um (e.g. 0.5 Ohm/um) */
    double r_via_ohm;           /* Contact/via resistance per terminal (e.g. 10 Ohm) */
    double alpha_metal_temp;    /* Thermal coeff of metal R (e.g. 0.0039 / K) */
    double c_wire_f_per_um;     /* Metal capacitance per um (e.g. 0.20e-15 F/um) */
    double c_ox_f_per_um2;      /* Gate oxide cap per um^2 (e.g. 8.5e-15 F/um^2) */
    double c_j_f_per_um;        /* Diffusion junction cap per um width (e.g. 1.0e-15 F/um) */
    double t_clk_s;             /* Minimum inference window (e.g. 10e-9 s) */
    double t_settle_cap_s;      /* Upper cap on Elmore settling delay (e.g. 1e-5 s) */
} CTech;

static inline void softplus_sigmoid(double u, double *sp, double *sig) {
    if (u > 0.0) {
        double e = (u > 500.0) ? 0.0 : exp(-u);
        *sp = u + log1p(e);
        *sig = 1.0 / (1.0 + e);
    } else {
        double e = (u < -500.0) ? 0.0 : exp(u);
        *sp = log1p(e);
        *sig = e / (1.0 + e);
    }
}

/* Intrinsic EKV drain-to-source current I_{D->S} and partials wrt (Vg, Vd, Vs). */
static inline void ekv_intrinsic(
    int is_pmos,
    double vg, double vd, double vs,
    double vth, double n_slope, double i_spec, double lam,
    double ut, double vdd,
    double *ids, double *dg, double *dd, double *ds
) {
    double sgn = is_pmos ? -1.0 : 1.0;
    double vg_e = is_pmos ? (vdd - vg) : vg;
    double vd_e = is_pmos ? (vdd - vd) : vd;
    double vs_e = is_pmos ? (vdd - vs) : vs;

    double vp = (vg_e - vth) / n_slope;
    double inv_2ut = 0.5 / ut;
    double inv_2nut = inv_2ut / n_slope;

    double uf = (vp - vs_e) * inv_2ut;
    double ur = (vp - vd_e) * inv_2ut;

    double qf, sig_f, qr, sig_r;
    softplus_sigmoid(uf, &qf, &sig_f);
    softplus_sigmoid(ur, &qr, &sig_r);

    double if_n = qf * qf;
    double ir_n = qr * qr;
    double dif = 2.0 * qf * sig_f;
    double dir = 2.0 * qr * sig_r;

    double i0 = i_spec * (if_n - ir_n);
    double di0_dg = i_spec * (dif - dir) * inv_2nut;
    double di0_dd = i_spec * (dir * inv_2ut);
    double di0_ds = i_spec * (-dif * inv_2ut);

    double vds = vd_e - vs_e;
    double abs_vds = fabs(vds);
    double clm = 1.0 + lam * abs_vds;
    double sgn_vds = (vds > 0.0) ? 1.0 : ((vds < 0.0) ? -1.0 : 0.0);

    double ich = i0 * clm;
    *ids = sgn * ich;
    *dg = di0_dg * clm;
    *dd = di0_dd * clm + i0 * lam * sgn_vds;
    *ds = di0_ds * clm - i0 * lam * sgn_vds;
}

/*
 * EKV transistor WITH exact series drain/source wire resistances (Rd, Rs).
 * Solves I = I_ekv(Vg, Vd - I*Rd, Vs + I*Rs) via scalar Newton (2-4 iters),
 * then applies the exact Implicit Function Theorem for (dI/dVg, dI/dVd, dI/dVs).
 */
static inline void ekv_with_wire_r(
    int is_pmos,
    double vg, double vd, double vs,
    double rd, double rs,
    double vth, double n_slope, double i_spec, double lam,
    double ut, double vdd,
    double *ids, double *dg, double *dd, double *ds
) {
    if (rd <= 0.0 && rs <= 0.0) {
        ekv_intrinsic(is_pmos, vg, vd, vs, vth, n_slope, i_spec, lam, ut, vdd,
                      ids, dg, dd, ds);
        return;
    }

    double i_cur = 0.0;
    double i_ekv = 0.0, gm = 0.0, gd = 0.0, gs = 0.0;
    double denom = 1.0;

    /* At I=0: first Newton step gives exact linearized current, strictly contracting. */
    for (int it = 0; it < 5; ++it) {
        double vd_i = vd - i_cur * rd;
        double vs_i = vs + i_cur * rs;
        ekv_intrinsic(is_pmos, vg, vd_i, vs_i, vth, n_slope, i_spec, lam, ut, vdd,
                      &i_ekv, &gm, &gd, &gs);
        double h = i_cur - i_ekv;
        /* dh/dI = 1 + gd * rd - gs * rs >= 1 (since gd >= 0, gs <= 0) */
        denom = 1.0 + gd * rd - gs * rs;
        if (denom < 1.0) denom = 1.0;
        double di = -h / denom;
        i_cur += di;
        if (fabs(di) <= 1e-11 + 1e-6 * fabs(i_cur)) {
            break;
        }
    }

    double inv_d = 1.0 / denom;
    *ids = i_cur;
    *dg = gm * inv_d;
    *dd = gd * inv_d;
    *ds = gs * inv_d;
}

/* Dense Gaussian elimination with partial pivoting for small N x N systems. */
static int solve_linear_nxn(int n, double *A, double *b, double *x) {
    for (int i = 0; i < n; ++i) {
        /* Partial pivot */
        int piv = i;
        double max_val = fabs(A[i * n + i]);
        for (int r = i + 1; r < n; ++r) {
            double v = fabs(A[r * n + i]);
            if (v > max_val) {
                max_val = v;
                piv = r;
            }
        }
        if (max_val < 1e-30 || !isfinite(max_val)) {
            return -1;
        }
        if (piv != i) {
            for (int c = i; c < n; ++c) {
                double tmp = A[i * n + c];
                A[i * n + c] = A[piv * n + c];
                A[piv * n + c] = tmp;
            }
            double tmp_b = b[i];
            b[i] = b[piv];
            b[piv] = tmp_b;
        }
        double diag = A[i * n + i];
        double inv_diag = 1.0 / diag;
        for (int r = i + 1; r < n; ++r) {
            double factor = A[r * n + i] * inv_diag;
            if (factor != 0.0) {
                for (int c = i + 1; c < n; ++c) {
                    A[r * n + c] -= factor * A[i * n + c];
                }
                b[r] -= factor * b[i];
            }
        }
    }
    for (int i = n - 1; i >= 0; --i) {
        double sum = b[i];
        for (int c = i + 1; c < n; ++c) {
            sum -= A[i * n + c] * x[c];
        }
        x[i] = sum / A[i * n + i];
        if (!isfinite(x[i])) return -1;
    }
    return 0;
}

/*
 * Solve ONE flat CMOS block across K PVT corners and B input vectors.
 *
 * Inputs:
 *   n_in, n_free, n_out, n_dev
 *   active[M], is_pmos[M], g[M], d[M], s[M], w_um[M], l_um[M]
 *   len_d_um[M], len_s_um[M] : Drain/source wire stub lengths (um) for DC IR drop (may be NULL if no wires)
 *   net_hpwl_um[n_nodes]     : HPWL wirelength (um) of each net (may be NULL if no wires)
 *   net_extra_cap_f[n_nodes] : Additional load cap (F) on each net (e.g. downstream inter-block wire + gates)
 *   use_wires                : 1 to include wire R and wire C, 0 for ideal wires
 *   x_in[K * B * n_in]       : Input voltages (already in Volts! Shape (K, B, n_in))
 *   PVT arrays (shape K or K*M):
 *     temp_k[K], vdd[K], ut[K],
 *     dvth_gn[K], dvth_gp[K], dbeta_gn[K], dbeta_gp[K],
 *     rho_wire[K], cap_wire_mult[K],
 *     z_vth[K*M], z_beta[K*M]
 *   tech                     : CTech parameters
 *
 * Outputs (allocated by caller):
 *   v_nodes_out[K * B * n_nodes] : Solved node voltages
 *   p_static_out[K * B]          : Static power (W)
 *   converged_out[K * B]         : 1 if converged, 0 otherwise
 *   tau_block_out[K * B]         : Max Elmore RC settling delay (3*tau, seconds) across driven free nodes
 *   e_dyn_out[K]                 : Dynamic switching energy per inference (J) for each corner k
 */
void solve_block_dc_c(
    int n_in,
    int n_free,
    int n_out,
    int n_dev,
    const uint8_t *active,
    const uint8_t *is_pmos,
    const int32_t *g_idx,
    const int32_t *d_idx,
    const int32_t *s_idx,
    const double *w_um,
    const double *l_um,
    const double *len_d_um,
    const double *len_s_um,
    const double *net_hpwl_um,
    const double *net_extra_cap_f,
    const uint8_t *count_in_edyn,
    int use_wires,
    int K,
    int B,
    const double *v_in_kbn,
    const double *temp_k,
    const double *vdd_k,
    const double *ut_k,
    const double *dvth_gn,
    const double *dvth_gp,
    const double *dbeta_gn,
    const double *dbeta_gp,
    const double *rho_wire,
    const double *cap_wire_mult,
    const double *z_vth_km,
    const double *z_beta_km,
    const CTech *tech,
    int max_iters,
    double tol_i,
    double tol_v,
    double max_step,
    double *v_nodes_out,
    double *p_static_out,
    uint8_t *converged_out,
    double *tau_block_out,
    double *e_dyn_out
) {
    const int n_fixed = 2 + n_in;
    const int n_nodes = n_fixed + n_free;
    const double T_NOM = 300.15;
    const double gmin = tech->gmin;

    /* Compact list of active non-degenerate devices */
    int *act_idx = (int *)malloc((size_t)(n_dev > 0 ? n_dev : 1) * sizeof(int));
    int m_act = 0;
    for (int m = 0; m < n_dev; ++m) {
        if (active[m] && d_idx[m] != s_idx[m]) {
            act_idx[m_act++] = m;
        }
    }

    /* Precompute node device capacitances (gate + junction) independent of PVT */
    double *c_dev_node = (double *)calloc((size_t)n_nodes, sizeof(double));
    uint8_t *free_has_chan = (uint8_t *)calloc((size_t)(n_free > 0 ? n_free : 1), sizeof(uint8_t));
    for (int ia = 0; ia < m_act; ++ia) {
        int m = act_idx[ia];
        double w = w_um[m];
        double l = l_um[m];
        c_dev_node[g_idx[m]] += tech->c_ox_f_per_um2 * w * l;
        c_dev_node[d_idx[m]] += tech->c_j_f_per_um * w;
        c_dev_node[s_idx[m]] += tech->c_j_f_per_um * w;
        int df = d_idx[m] - n_fixed;
        int sf = s_idx[m] - n_fixed;
        if (df >= 0 && df < n_free) free_has_chan[df] = 1;
        if (sf >= 0 && sf < n_free) free_has_chan[sf] = 1;
    }

    /* Scratch buffers per corner */
    double *vth_eff = (double *)malloc((size_t)(m_act > 0 ? m_act : 1) * sizeof(double));
    double *nsl_eff = (double *)malloc((size_t)(m_act > 0 ? m_act : 1) * sizeof(double));
    double *isp_eff = (double *)malloc((size_t)(m_act > 0 ? m_act : 1) * sizeof(double));
    double *lam_eff = (double *)malloc((size_t)(m_act > 0 ? m_act : 1) * sizeof(double));
    double *rd_eff  = (double *)malloc((size_t)(m_act > 0 ? m_act : 1) * sizeof(double));
    double *rs_eff  = (double *)malloc((size_t)(m_act > 0 ? m_act : 1) * sizeof(double));
    double *c_node  = (double *)malloc((size_t)n_nodes * sizeof(double));
    double *rw_node = (double *)malloc((size_t)n_nodes * sizeof(double));

    double *V = (double *)malloc((size_t)n_nodes * sizeof(double));
    double *F = (double *)malloc((size_t)(n_free > 0 ? n_free : 1) * sizeof(double));
    double *J = (double *)malloc((size_t)(n_free > 0 ? n_free * n_free : 1) * sizeof(double));
    double *J_copy = (double *)malloc((size_t)(n_free > 0 ? n_free * n_free : 1) * sizeof(double));
    double *rhs = (double *)malloc((size_t)(n_free > 0 ? n_free : 1) * sizeof(double));
    double *dV = (double *)malloc((size_t)(n_free > 0 ? n_free : 1) * sizeof(double));
    double *i_fixed = (double *)malloc((size_t)n_fixed * sizeof(double));
    double *g_diag = (double *)malloc((size_t)(n_free > 0 ? n_free : 1) * sizeof(double));

    for (int k = 0; k < K; ++k) {
        double tk = temp_k[k];
        double vdd = vdd_k[k];
        double ut = ut_k[k];
        double dT = tk - T_NOM;
        double mu_fac = pow(tk / T_NOM, tech->mu_temp_exp);
        double rw_unit = 0.0;
        if (use_wires) {
            rw_unit = tech->r_wire_ohm_per_um * rho_wire[k] * (1.0 + tech->alpha_metal_temp * dT);
            if (rw_unit < 0.01 * tech->r_wire_ohm_per_um) rw_unit = 0.01 * tech->r_wire_ohm_per_um;
        }

        /* Effective device parameters for corner k */
        for (int ia = 0; ia < m_act; ++ia) {
            int m = act_idx[ia];
            int is_p = is_pmos[m] ? 1 : 0;
            double w = w_um[m];
            double l = l_um[m];
            double inv_swl = 1.0 / sqrt(w * l);

            double vth0 = is_p ? tech->vth_p0 : tech->vth_n0;
            double avt_t = is_p ? tech->alpha_vt_p : tech->alpha_vt_n;
            double dvg = is_p ? dvth_gp[k] : dvth_gn[k];
            double avt_p = is_p ? tech->pelgrom_avt_p : tech->pelgrom_avt_n;
            double vth = vth0 - avt_t * dT + dvg + (avt_p * inv_swl) * z_vth_km[k * n_dev + m];
            if (vth < 0.05) vth = 0.05;

            double nsl = is_p ? tech->n_slope_p : tech->n_slope_n;
            double kp0 = is_p ? tech->kp_p : tech->kp_n;
            double dbg = is_p ? dbeta_gp[k] : dbeta_gn[k];
            double ab_p = is_p ? tech->pelgrom_abeta_p : tech->pelgrom_abeta_n;
            double bmult = 1.0 + dbg + (ab_p * inv_swl) * z_beta_km[k * n_dev + m];
            if (bmult < 0.2) bmult = 0.2;
            if (bmult > 3.0) bmult = 3.0;

            vth_eff[ia] = vth;
            nsl_eff[ia] = nsl;
            isp_eff[ia] = 2.0 * nsl * (kp0 * mu_fac) * (w / l) * (ut * ut) * bmult;
            lam_eff[ia] = (is_p ? tech->lambda_p0 : tech->lambda_n0) / l;

            if (use_wires && len_d_um && len_s_um) {
                rd_eff[ia] = rw_unit * len_d_um[m] + tech->r_via_ohm * rho_wire[k];
                rs_eff[ia] = rw_unit * len_s_um[m] + tech->r_via_ohm * rho_wire[k];
            } else {
                rd_eff[ia] = 0.0;
                rs_eff[ia] = 0.0;
            }
        }

        /* Effective node capacitances & wire resistances for corner k */
        double cw_unit = use_wires ? (tech->c_wire_f_per_um * cap_wire_mult[k]) : 0.0;
        for (int i = 0; i < n_nodes; ++i) {
            double hpwl = (use_wires && net_hpwl_um) ? net_hpwl_um[i] : 0.0;
            double extra = net_extra_cap_f ? net_extra_cap_f[i] : 0.0;
            c_node[i] = c_dev_node[i] + cw_unit * hpwl + extra;
            rw_node[i] = rw_unit * hpwl;
        }

        /* Solve each input sample b = 0..B-1 */
        for (int b = 0; b < B; ++b) {
            const int kb = k * B + b;
            V[0] = 0.0;
            V[1] = vdd;
            const double *vin_ptr = &v_in_kbn[kb * n_in];
            for (int j = 0; j < n_in; ++j) {
                V[2 + j] = vin_ptr[j];
            }
            for (int i = 0; i < n_free; ++i) {
                V[n_fixed + i] = 0.5 * vdd;
            }

            if (m_act == 0 || n_free == 0) {
                memcpy(&v_nodes_out[kb * n_nodes], V, (size_t)n_nodes * sizeof(double));
                p_static_out[kb] = 0.0;
                converged_out[kb] = 1;
                tau_block_out[kb] = tech->t_clk_s;
                continue;
            }

            int conv = 0;
            double max_dv = 1e9;
            for (int it = 0; it < max_iters; ++it) {
                for (int i = 0; i < n_free; ++i) {
                    F[i] = gmin * V[n_fixed + i];
                }
                memset(J, 0, (size_t)(n_free * n_free) * sizeof(double));
                for (int i = 0; i < n_free; ++i) {
                    J[i * n_free + i] = gmin;
                }

                for (int ia = 0; ia < m_act; ++ia) {
                    int m = act_idx[ia];
                    int gm_n = g_idx[m];
                    int dm_n = d_idx[m];
                    int sm_n = s_idx[m];
                    int gi = gm_n - n_fixed;
                    int di = dm_n - n_fixed;
                    int si = sm_n - n_fixed;
                    if (di < 0 && si < 0) continue;

                    double ids, dg, dd, ds;
                    ekv_with_wire_r(
                        is_pmos[m], V[gm_n], V[dm_n], V[sm_n],
                        rd_eff[ia], rs_eff[ia],
                        vth_eff[ia], nsl_eff[ia], isp_eff[ia], lam_eff[ia],
                        ut, vdd,
                        &ids, &dg, &dd, &ds
                    );

                    if (di >= 0) {
                        F[di] += ids;
                        J[di * n_free + di] += dd;
                        if (gi >= 0) J[di * n_free + gi] += dg;
                        if (si >= 0) J[di * n_free + si] += ds;
                    }
                    if (si >= 0) {
                        F[si] -= ids;
                        J[si * n_free + si] -= ds;
                        if (gi >= 0) J[si * n_free + gi] -= dg;
                        if (di >= 0) J[si * n_free + di] -= dd;
                    }
                }

                double max_res = 0.0;
                for (int i = 0; i < n_free; ++i) {
                    double ar = fabs(F[i]);
                    if (ar > max_res) max_res = ar;
                }

                if (it > 0 && max_res < tol_i && max_dv < tol_v) {
                    conv = 1;
                    break;
                }

                double reg = (it < 20) ? 1e-12 : 1e-8;
                double step_relax = (it < 20) ? 1.0 : 0.5;
                double cur_max_step = (it < 25) ? max_step : (0.5 * max_step);

                memcpy(J_copy, J, (size_t)(n_free * n_free) * sizeof(double));
                for (int i = 0; i < n_free; ++i) {
                    J_copy[i * n_free + i] += reg;
                    rhs[i] = -F[i];
                }

                if (solve_linear_nxn(n_free, J_copy, rhs, dV) != 0) {
                    memcpy(J_copy, J, (size_t)(n_free * n_free) * sizeof(double));
                    for (int i = 0; i < n_free; ++i) {
                        J_copy[i * n_free + i] += 1e-5;
                        rhs[i] = -F[i];
                    }
                    if (solve_linear_nxn(n_free, J_copy, rhs, dV) != 0) {
                        break;
                    }
                }

                max_dv = 0.0;
                for (int i = 0; i < n_free; ++i) {
                    double adv = fabs(dV[i]);
                    if (adv > max_dv) max_dv = adv;
                    double step = dV[i] * step_relax;
                    if (step > cur_max_step) step = cur_max_step;
                    if (step < -cur_max_step) step = -cur_max_step;
                    double vn = V[n_fixed + i] + step;
                    if (vn < 0.0) vn = 0.0;
                    if (vn > vdd) vn = vdd;
                    V[n_fixed + i] = vn;
                }
            }

            /* Final residual, static power, and diagonal output conductance for Elmore delay */
            for (int i = 0; i < n_free; ++i) {
                F[i] = gmin * V[n_fixed + i];
                g_diag[i] = gmin;
            }
            for (int f = 0; f < n_fixed; ++f) i_fixed[f] = 0.0;

            for (int ia = 0; ia < m_act; ++ia) {
                int m = act_idx[ia];
                int gm_n = g_idx[m];
                int dm_n = d_idx[m];
                int sm_n = s_idx[m];
                double ids, dg, dd, ds;
                ekv_with_wire_r(
                    is_pmos[m], V[gm_n], V[dm_n], V[sm_n],
                    rd_eff[ia], rs_eff[ia],
                    vth_eff[ia], nsl_eff[ia], isp_eff[ia], lam_eff[ia],
                    ut, vdd,
                    &ids, &dg, &dd, &ds
                );
                int di = dm_n - n_fixed;
                int si = sm_n - n_fixed;
                if (di >= 0) {
                    F[di] += ids;
                    g_diag[di] += dd;
                } else {
                    i_fixed[dm_n] += ids;
                }
                if (si >= 0) {
                    F[si] -= ids;
                    g_diag[si] -= ds;
                } else {
                    i_fixed[sm_n] -= ids;
                }
            }

            double max_res = 0.0;
            for (int i = 0; i < n_free; ++i) {
                double ar = fabs(F[i]);
                if (ar > max_res) max_res = ar;
            }
            conv = isfinite(max_res) && (max_res < tol_i * 10.0);

            double p_stat = 0.0;
            for (int f = 1; f < n_fixed; ++f) {
                p_stat += fabs(i_fixed[f]) * vdd;
            }

            /* Elmore RC settling delay (3*tau) over output nodes (and driven internal nodes) */
            double max_tau = tech->t_clk_s;
            const int out_start = n_free - n_out;
            for (int i = 0; i < n_free; ++i) {
                if (!free_has_chan[i] && i < out_start) continue;
                double gi = g_diag[i];
                if (gi < gmin) gi = gmin;
                double r_eff = (1.0 / gi) + rw_node[n_fixed + i];
                double tau3 = 3.0 * r_eff * c_node[n_fixed + i];
                if (tau3 > tech->t_settle_cap_s) tau3 = tech->t_settle_cap_s;
                if (tau3 > max_tau) max_tau = tau3;
            }

            memcpy(&v_nodes_out[kb * n_nodes], V, (size_t)n_nodes * sizeof(double));
            p_static_out[kb] = p_stat;
            converged_out[kb] = (uint8_t)(conv ? 1 : 0);
            tau_block_out[kb] = max_tau;
        }

        /* Compute order-independent dynamic switching energy per inference for corner k:
         * E_dyn = sum_{i >= 2} C_i * Var_b(V_i(b))
         * (Note: for random consecutive inputs x1, x2, E[0.5 * C * (V(x1)-V(x2))^2] = C * Var(V))
         */
        double e_dyn = 0.0;
        if (B > 1) {
            for (int i = 2; i < n_nodes; ++i) {
                /* Avoid double-counting inter-block input ports whose wire+gate cap is
                 * already accounted on the driving upstream block's output node. */
                if (i < n_fixed && count_in_edyn != NULL && !count_in_edyn[i - 2]) {
                    continue;
                }
                double ci = c_node[i];
                if (ci <= 0.0) continue;
                double mean = 0.0;
                for (int b = 0; b < B; ++b) {
                    mean += v_nodes_out[(k * B + b) * n_nodes + i];
                }
                mean /= (double)B;
                double var = 0.0;
                for (int b = 0; b < B; ++b) {
                    double dv = v_nodes_out[(k * B + b) * n_nodes + i] - mean;
                    var += dv * dv;
                }
                var /= (double)B;
                e_dyn += ci * var;
            }
        }
        e_dyn_out[k] = e_dyn;
    }

    free(act_idx);
    free(c_dev_node);
    free(free_has_chan);
    free(vth_eff);
    free(nsl_eff);
    free(isp_eff);
    free(lam_eff);
    free(rd_eff);
    free(rs_eff);
    free(c_node);
    free(rw_node);
    free(V);
    free(F);
    free(J);
    free(J_copy);
    free(rhs);
    free(dV);
    free(i_fixed);
    free(g_diag);
}

/*
 * Batch-evaluate a population of P layered/blocked (or flat, n_blocks=1) CMOS circuits
 * in parallel across CPU threads using OpenMP!
 *
 * Each circuit p in [0, P) consists of n_blocks blocks executed in topological order b_idx = 0..n_blocks-1.
 * For each block:
 *   - Has block_n_in[b], block_n_free[b], block_n_out[b], block_n_dev[b], block_layer[b]
 *   - Input port j reads from global signal index src = block_in_src[offset + j]:
 *       if src < chip_n_in: reads primary chip input x_norm[b_sample, src] * Vdd (or raw Volts)
 *       else:               reads upstream block output signal (src - chip_n_in)
 *   - Inter-block wire capacitance & downstream gate capacitance are precomputed in
 *     net_extra_cap_f for each block's output node(s) so energy and Elmore delay are exact!
 *
 * Computes per-circuit metrics across K PVT corners:
 *   out_mean_bce[P], out_std_bce[P], out_acc[P], out_worst_acc[P],
 *   out_conv_rate[P], out_energy_fJ[P], out_power_uW[P], out_delay_ns[P]
 */
void eval_population_blocked_c(
    int P,
    int chip_n_in,
    int chip_n_out,
    int n_blocks,
    int n_layers,
    const int32_t *block_layer,      /* [n_blocks] */
    const int32_t *block_n_in,       /* [n_blocks] */
    const int32_t *block_n_free,     /* [n_blocks] */
    const int32_t *block_n_out,      /* [n_blocks] */
    const int32_t *block_n_dev,      /* [n_blocks] */
    const int32_t *block_dev_off,    /* [n_blocks] device offset within one circuit */
    const int32_t *block_in_off,     /* [n_blocks] input-src offset within one circuit */
    const int32_t *block_node_off,   /* [n_blocks] node offset within one circuit */
    const int32_t *block_sig_off,    /* [n_blocks] output signal offset (0..total_block_outs-1) */
    int total_devs,
    int total_in_ports,
    int total_nodes,
    int total_sigs,
    /* Flattened across P circuits: circuit p starts at p * total_* */
    const int32_t *all_in_src,       /* [P * total_in_ports] */
    const uint8_t *all_active,       /* [P * total_devs] */
    const uint8_t *all_is_pmos,      /* [P * total_devs] */
    const int32_t *all_g,            /* [P * total_devs] */
    const int32_t *all_d,            /* [P * total_devs] */
    const int32_t *all_s,            /* [P * total_devs] */
    const double *all_w_um,          /* [P * total_devs] */
    const double *all_l_um,          /* [P * total_devs] */
    const double *all_len_d_um,      /* [P * total_devs] */
    const double *all_len_s_um,      /* [P * total_devs] */
    const double *all_net_hpwl_um,   /* [P * total_nodes] */
    const double *all_net_extra_cap, /* [P * total_nodes] */
    int use_wires,
    /* Task data & PVT batch */
    int K,
    int B,
    const double *x_in_bn,           /* [B * chip_n_in] */
    const int64_t *y_true_b,         /* [B] */
    int ratiometric_inputs,
    const double *temp_k,            /* [K] */
    const double *vdd_k,             /* [K] */
    const double *ut_k,              /* [K] */
    const double *dvth_gn,           /* [K] */
    const double *dvth_gp,           /* [K] */
    const double *dbeta_gn,          /* [K] */
    const double *dbeta_gp,          /* [K] */
    const double *rho_wire,          /* [K] */
    const double *cap_wire_mult,     /* [K] */
    const double *z_vth_km,          /* [K * total_devs] */
    const double *z_beta_km,         /* [K * total_devs] */
    const CTech *tech,
    double logit_scale,
    int max_iters,
    /* Outputs [P] (and optional per-class balanced OVR loss [P * chip_n_out]) */
    double *out_mean_bce,
    double *out_std_bce,
    double *out_acc,
    double *out_worst_acc,
    double *out_conv_rate,
    double *out_energy_fJ,
    double *out_power_uW,
    double *out_delay_ns,
    double *out_ovr_loss
) {
    /* Precompute max buffer sizes across blocks */
    int max_b_in = 1, max_b_nodes = 1;
    for (int bi = 0; bi < n_blocks; ++bi) {
        if (block_n_in[bi] > max_b_in) max_b_in = block_n_in[bi];
        int nn = 2 + block_n_in[bi] + block_n_free[bi];
        if (nn > max_b_nodes) max_b_nodes = nn;
    }

    #pragma omp parallel for schedule(dynamic, 1)
    for (int p = 0; p < P; ++p) {
        const int32_t *in_src = &all_in_src[p * total_in_ports];
        const uint8_t *active = &all_active[p * total_devs];
        const uint8_t *is_pmos = &all_is_pmos[p * total_devs];
        const int32_t *g_arr = &all_g[p * total_devs];
        const int32_t *d_arr = &all_d[p * total_devs];
        const int32_t *s_arr = &all_s[p * total_devs];
        const double *w_arr = &all_w_um[p * total_devs];
        const double *l_arr = &all_l_um[p * total_devs];
        const double *ld_arr = &all_len_d_um[p * total_devs];
        const double *ls_arr = &all_len_s_um[p * total_devs];
        const double *hpwl_arr = &all_net_hpwl_um[p * total_nodes];
        const double *ecap_arr = &all_net_extra_cap[p * total_nodes];

        /* Per-thread scratch for circuit p */
        double *sig_vals = (double *)malloc((size_t)(K * B * total_sigs) * sizeof(double));
        double *v_in_blk = (double *)malloc((size_t)(K * B * max_b_in) * sizeof(double));
        uint8_t *count_in_blk = (uint8_t *)malloc((size_t)max_b_in * sizeof(uint8_t));
        double *v_nodes_blk = (double *)malloc((size_t)(K * B * max_b_nodes) * sizeof(double));
        double *p_stat_blk = (double *)malloc((size_t)(K * B) * sizeof(double));
        uint8_t *conv_blk = (uint8_t *)malloc((size_t)(K * B) * sizeof(uint8_t));
        double *tau_blk = (double *)malloc((size_t)(K * B) * sizeof(double));
        double *edyn_blk = (double *)malloc((size_t)K * sizeof(double));

        /* Packed PVT local mismatch for current block */
        double *zv_blk = (double *)malloc((size_t)(K * total_devs) * sizeof(double));
        double *zb_blk = (double *)malloc((size_t)(K * total_devs) * sizeof(double));

        double *total_p_kb = (double *)calloc((size_t)(K * B), sizeof(double));
        double *sum_conv_kb = (double *)calloc((size_t)(K * B), sizeof(double));
        double *layer_max_tau = (double *)calloc((size_t)(K * B * n_layers), sizeof(double));
        double *total_edyn_k = (double *)calloc((size_t)K, sizeof(double));

        for (int bi = 0; bi < n_blocks; ++bi) {
            int bn_in = block_n_in[bi];
            int bn_free = block_n_free[bi];
            int bn_out = block_n_out[bi];
            int bn_dev = block_n_dev[bi];
            int bn_nodes = 2 + bn_in + bn_free;
            int doff = block_dev_off[bi];
            int ioff = block_in_off[bi];
            int noff = block_node_off[bi];
            int soff = block_sig_off[bi];
            int lay = block_layer[bi];

            /* Gather block input voltages for (K, B, bn_in) */
            for (int k = 0; k < K; ++k) {
                double vdd = vdd_k[k];
                for (int b = 0; b < B; ++b) {
                    int kb = k * B + b;
                    double *dst = &v_in_blk[kb * bn_in];
                    for (int j = 0; j < bn_in; ++j) {
                        int src = in_src[ioff + j];
                        if (src < chip_n_in) {
                            double xv = x_in_bn[b * chip_n_in + src];
                            dst[j] = ratiometric_inputs ? (xv * vdd) : xv;
                        } else {
                            dst[j] = sig_vals[kb * total_sigs + (src - chip_n_in)];
                        }
                    }
                }
            }

            /* Mark which input ports are primary chip inputs (not already counted upstream) */
            for (int j = 0; j < bn_in; ++j) {
                count_in_blk[j] = (in_src[ioff + j] < chip_n_in) ? 1 : 0;
            }

            /* Slice per-device PVT draws for this block's devices */
            for (int k = 0; k < K; ++k) {
                memcpy(&zv_blk[k * bn_dev], &z_vth_km[k * total_devs + doff], (size_t)bn_dev * sizeof(double));
                memcpy(&zb_blk[k * bn_dev], &z_beta_km[k * total_devs + doff], (size_t)bn_dev * sizeof(double));
            }

            solve_block_dc_c(
                bn_in, bn_free, bn_out, bn_dev,
                &active[doff], &is_pmos[doff],
                &g_arr[doff], &d_arr[doff], &s_arr[doff],
                &w_arr[doff], &l_arr[doff],
                &ld_arr[doff], &ls_arr[doff],
                &hpwl_arr[noff], &ecap_arr[noff],
                count_in_blk,
                use_wires,
                K, B,
                v_in_blk,
                temp_k, vdd_k, ut_k,
                dvth_gn, dvth_gp, dbeta_gn, dbeta_gp,
                rho_wire, cap_wire_mult,
                zv_blk, zb_blk,
                tech,
                max_iters, 1e-11, 1e-4, 0.25,
                v_nodes_blk, p_stat_blk, conv_blk, tau_blk, edyn_blk
            );

            /* Store block output voltages into global signal bus & accumulate power/delay/energy */
            int out_node_start = bn_nodes - bn_out;
            for (int k = 0; k < K; ++k) {
                total_edyn_k[k] += edyn_blk[k];
                for (int b = 0; b < B; ++b) {
                    int kb = k * B + b;
                    for (int o = 0; o < bn_out; ++o) {
                        sig_vals[kb * total_sigs + soff + o] =
                            v_nodes_blk[kb * bn_nodes + out_node_start + o];
                    }
                    total_p_kb[kb] += p_stat_blk[kb];
                    sum_conv_kb[kb] += (double)conv_blk[kb];
                    double *lt = &layer_max_tau[kb * n_layers + lay];
                    if (tau_blk[kb] > *lt) *lt = tau_blk[kb];
                }
            }
        }

        /* Compute BCE, accuracy, power, delay, and total energy from final chip_n_out signals */
        int chip_out_sig_start = total_sigs - chip_n_out;
        double sum_bce_k = 0.0, sum_bce2_k = 0.0;
        double sum_acc_k = 0.0, worst_acc = 1.0;
        double sum_conv = 0.0;
        double sum_power = 0.0;
        double sum_delay = 0.0;
        double sum_energy = 0.0;
        double *sum_ovr_c = NULL;
        if (out_ovr_loss != NULL) {
            sum_ovr_c = (double *)calloc((size_t)chip_n_out, sizeof(double));
        }

        for (int k = 0; k < K; ++k) {
            double vdd = vdd_k[k];
            double bce_k = 0.0;
            double acc_k = 0.0;
            double p_k = 0.0;
            double d_k = 0.0;

            /* Optional per-class mean-centered balanced OVR BCE for diversity niches */
            if (sum_ovr_c != NULL && chip_n_out > 1) {
                for (int c = 0; c < chip_n_out; ++c) {
                    double mean_v = 0.0;
                    for (int b = 0; b < B; ++b) {
                        int kb = k * B + b;
                        mean_v += sig_vals[kb * total_sigs + chip_out_sig_start + c];
                    }
                    mean_v /= (double)B;
                    double pos_loss = 0.0, neg_loss = 0.0;
                    int n_pos = 0, n_neg = 0;
                    for (int b = 0; b < B; ++b) {
                        int kb = k * B + b;
                        double vc = sig_vals[kb * total_sigs + chip_out_sig_start + c];
                        double u = logit_scale * (vc - mean_v) / vdd;
                        if ((int)y_true_b[b] == c) {
                            double z = -u;
                            pos_loss += (z > 0.0) ? (z + log1p(exp(-fmin(z, 500.0))))
                                                  : log1p(exp(fmax(z, -500.0)));
                            n_pos++;
                        } else {
                            double z = u;
                            neg_loss += (z > 0.0) ? (z + log1p(exp(-fmin(z, 500.0))))
                                                  : log1p(exp(fmax(z, -500.0)));
                            n_neg++;
                        }
                    }
                    double ovr_k = 0.6931471805599453;
                    if (n_pos > 0 && n_neg > 0) {
                        ovr_k = 0.5 * (pos_loss / (double)n_pos) + 0.5 * (neg_loss / (double)n_neg);
                    }
                    sum_ovr_c[c] += ovr_k;
                }
            }

            for (int b = 0; b < B; ++b) {
                int kb = k * B + b;
                const double *vout = &sig_vals[kb * total_sigs + chip_out_sig_start];

                if (chip_n_out == 1) {
                    double vn = vout[0] / vdd;
                    double sgn = (y_true_b[b] == 1) ? 1.0 : -1.0;
                    double u = -sgn * logit_scale * (vn - 0.5);
                    double bce = (u > 0.0) ? (u + log1p(exp(-fmin(u, 500.0))))
                                           : log1p(exp(fmax(u, -500.0)));
                    bce_k += bce;
                    int pred = (vn >= 0.5) ? 1 : 0;
                    if (pred == (int)y_true_b[b]) acc_k += 1.0;
                } else {
                    double max_l = -1e30;
                    int best_c = 0;
                    double best_v = -1e30;
                    for (int c = 0; c < chip_n_out; ++c) {
                        double l = logit_scale * (vout[c] / vdd);
                        if (l > max_l) max_l = l;
                        if (vout[c] > best_v) {
                            best_v = vout[c];
                            best_c = c;
                        }
                    }
                    double sum_e = 0.0;
                    for (int c = 0; c < chip_n_out; ++c) {
                        double l = logit_scale * (vout[c] / vdd) - max_l;
                        sum_e += exp(l);
                    }
                    double y_l = logit_scale * (vout[y_true_b[b]] / vdd) - max_l;
                    bce_k += log(sum_e) - y_l;
                    if (best_c == (int)y_true_b[b]) acc_k += 1.0;
                }

                sum_conv += sum_conv_kb[kb] / (double)n_blocks;
                p_k += total_p_kb[kb];
                double t_kb = 0.0;
                for (int lay = 0; lay < n_layers; ++lay) {
                    t_kb += layer_max_tau[kb * n_layers + lay];
                }
                if (t_kb < tech->t_clk_s) t_kb = tech->t_clk_s;
                d_k += t_kb;
            }

            bce_k /= (double)B;
            acc_k /= (double)B;
            p_k /= (double)B;
            d_k /= (double)B;

            sum_bce_k += bce_k;
            sum_bce2_k += bce_k * bce_k;
            sum_acc_k += acc_k;
            if (acc_k < worst_acc) worst_acc = acc_k;
            sum_power += p_k;
            sum_delay += d_k;
            /* Total energy per inference = E_dyn + P_static * T_eval */
            sum_energy += total_edyn_k[k] + p_k * d_k;
        }

        double mean_bce = sum_bce_k / (double)K;
        double var_bce = (sum_bce2_k / (double)K) - mean_bce * mean_bce;
        if (var_bce < 0.0) var_bce = 0.0;

        out_mean_bce[p] = mean_bce;
        out_std_bce[p] = (K > 1) ? sqrt(var_bce) : 0.0;
        out_acc[p] = sum_acc_k / (double)K;
        out_worst_acc[p] = worst_acc;
        out_conv_rate[p] = sum_conv / (double)(K * B);
        out_energy_fJ[p] = (sum_energy / (double)K) * 1e15;
        out_power_uW[p] = (sum_power / (double)K) * 1e6;
        out_delay_ns[p] = (sum_delay / (double)K) * 1e9;
        if (sum_ovr_c != NULL) {
            for (int c = 0; c < chip_n_out; ++c) {
                out_ovr_loss[p * chip_n_out + c] = sum_ovr_c[c] / (double)K;
            }
            free(sum_ovr_c);
        }

        free(sig_vals);
        free(v_in_blk);
        free(count_in_blk);
        free(v_nodes_blk);
        free(p_stat_blk);
        free(conv_blk);
        free(tau_blk);
        free(edyn_blk);
        free(zv_blk);
        free(zb_blk);
        free(total_p_kb);
        free(sum_conv_kb);
        free(layer_max_tau);
        free(total_edyn_k);
    }
}
