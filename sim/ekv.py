"""Vectorized EKV MOSFET compact model and Monte Carlo PVT variation sampler.

Physics modeled (180nm-class generic CMOS process):
- Smooth Enz-Krummenacher-Vittoz (EKV) equation unifying subthreshold exponential,
  moderate inversion, and strong inversion saturation, symmetric in Drain <-> Source.
- Channel-length modulation (Early effect): lambda = lambda_0 / L.
- Temperature dependence:
    * Thermal voltage: U_T = k_B * T / q
    * Threshold voltage shift: V_th(T) = V_th0 - alpha_T * (T - T_0)
    * Carrier mobility degradation: mu(T) = mu_0 * (T / T_0)^(-1.5)
- Process variation:
    * Die-level global corners (independent NMOS/PMOS V_th and beta shifts)
    * Per-transistor Pelgrom mismatch: sigma(dV_th) = A_VT / sqrt(W * L),
      sigma(dBeta/Beta) = A_beta / sqrt(W * L)
- Supply voltage variation: V_DD sampled around V_DD_nom.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

K_B = 1.380649e-23
Q_E = 1.602176634e-19
T_NOM = 300.15  # 27 C in Kelvin


@dataclass(frozen=True)
class ProcessTech:
    """Generic 180nm-class CMOS technology & PVT distribution parameters."""

    # Nominal electrical parameters
    vdd_nom: float = 1.8
    vth_n0: float = 0.42          # Nominal NMOS V_th at T_nom (V)
    vth_p0: float = 0.45          # Nominal PMOS |V_th| at T_nom (V)
    kp_n: float = 200e-6          # mu_n * C_ox (A / V^2)
    kp_p: float = 80e-6           # mu_p * C_ox (A / V^2)
    n_slope_n: float = 1.35       # Subthreshold slope factor n (NMOS)
    n_slope_p: float = 1.40       # Subthreshold slope factor n (PMOS)
    lambda_n0: float = 0.04       # Channel-length modulation (um / V)
    lambda_p0: float = 0.05       # Channel-length modulation (um / V)

    # Geometry limits (in micrometers)
    w_min: float = 0.22
    w_max: float = 20.0
    l_min: float = 0.18
    l_max: float = 5.0

    # Thermal coefficients
    alpha_vt_n: float = 1.5e-3    # dV_th / dT magnitude (V / K)
    alpha_vt_p: float = 1.5e-3
    mu_temp_exp: float = -1.5     # mu(T) ~ (T / T_nom)^mu_temp_exp

    # Uncontrollable PVT sampling ranges / standard deviations
    temp_min_c: float = -20.0
    temp_max_c: float = 100.0
    vdd_rel_half_range: float = 0.10  # +/- 10% V_DD

    # Global die-to-die corner stds
    sigma_vth_global: float = 0.04    # 40 mV 1-sigma die-level shift
    sigma_beta_global: float = 0.08   # 8% 1-sigma die-level mobility/Cox shift

    # Local per-transistor Pelgrom mismatch coefficients (W, L in um)
    pelgrom_avt_n: float = 5.0e-3     # 5 mV * um
    pelgrom_avt_p: float = 5.5e-3     # 5.5 mV * um
    pelgrom_abeta_n: float = 0.02     # 2% * um
    pelgrom_abeta_p: float = 0.022    # 2.2% * um

    # Numerical GMIN leakage (Siemens, standard SPICE 1e-12 S = 1 TOhm for accurate deep subthreshold!)
    gmin: float = 1e-12

    # 180nm-class physical wire & parasitic capacitance parameters
    r_wire_ohm_per_um: float = 0.5     # Metal resistance per um (Ohm / um)
    r_via_ohm: float = 10.0            # Contact/via resistance per terminal (Ohm)
    alpha_metal_temp: float = 0.0039   # Metal tempco (1 / K, Cu/Al)
    c_wire_f_per_um: float = 0.20e-15  # Metal wire capacitance (F / um)
    c_ox_f_per_um2: float = 8.5e-15    # Gate oxide capacitance (F / um^2)
    c_j_f_per_um: float = 1.0e-15      # Diffusion junction cap per um width (F / um)
    sigma_wire_process: float = 0.08   # 8% die-level interconnect R/C variation
    t_clk_s: float = 10e-9             # Nominal clock / inference window (s)
    t_settle_cap_s: float = 1e-3       # Cap on Elmore settling time (1 ms, honest for deep subthreshold!)
    dev_pitch_um: float = 4.0          # Physical device tile pitch for 2D wirelength (um)
    out_load_cap_f: float = 20e-15     # Final output readout buffer/pad cap (F)
    w_quant_um: float = 0.0            # 0.0 = continuous planar W; >0 = FinFET fin width quantum (um)
    pdk_name: str = "generic180"       # Identifier for reporting/checkpoints


def get_pdk(name: str, vdd_nom: float | None = None) -> ProcessTech:
    """Return calibrated open-source PDK ProcessTech preset: generic180, sky130, ptm65, freepdk45, or asap7."""
    key = name.strip().lower()
    if key in ("generic180", "180nm", "180"):
        tech = ProcessTech()
    elif key in ("sky130", "skywater", "skywater130", "130nm"):
        # SkyWater SKY130 open-source foundry 130nm CMOS (nfet_01v8 / pfet_01v8, metal1 R_s=125 mOhm/sq)
        tech = ProcessTech(
            pdk_name="sky130",
            vdd_nom=1.80,
            vth_n0=0.48,
            vth_p0=0.47,
            kp_n=260e-6,
            kp_p=100e-6,
            n_slope_n=1.32,
            n_slope_p=1.38,
            lambda_n0=0.035,
            lambda_p0=0.045,
            w_min=0.42,
            w_max=20.0,
            l_min=0.15,
            l_max=3.0,
            alpha_vt_n=1.4e-3,
            alpha_vt_p=1.4e-3,
            sigma_vth_global=0.035,
            sigma_beta_global=0.07,
            pelgrom_avt_n=4.5e-3,
            pelgrom_avt_p=5.0e-3,
            pelgrom_abeta_n=0.018,
            pelgrom_abeta_p=0.020,
            r_wire_ohm_per_um=0.85,        # SKY130A M1 R_s=125 mOhm/sq / 0.14um
            r_via_ohm=15.0,                # SKY130A mcon + via1
            c_wire_f_per_um=0.27e-15,      # Magic 3D PEX extracted (sky130_conv1_neuron.gds: 27.2fF / ~100um)
            c_ox_f_per_um2=7.31e-15,       # ngspice AC extracted (SKY130A LVT C_gg/(W*L) @ Vdd/2)
            c_j_f_per_um=0.540e-15,        # ngspice AC extracted (SKY130A LVT C_dd/W @ Vdd/2)
            t_clk_s=5.0e-9,
            dev_pitch_um=3.2,              # Calibrated to SKY130A physical cell layout pitch
            out_load_cap_f=15e-15,
            w_quant_um=0.0,
        )
    elif key in ("ptm65", "65nm", "tsmc65", "65"):
        # ASU PTM 65nm bulk planar CMOS (65nm_bulk.pm BSIM4) + vendor ICsprout 55nm 1P6M metal stack (N551P6M_ecos.lef)
        # Enables direct native 65nm apples-to-apples comparison against XNOR-SRAM, C3SRAM, Valavi, Conv-RAM!
        tech = ProcessTech(
            pdk_name="ptm65",
            vdd_nom=1.20,
            vth_n0=0.42,
            vth_p0=0.37,
            kp_n=550e-6,                   # Calibrated In/Ip=5.5 at L_syn~0.195um for ASU 65nm_bulk.pm BSIM4!
            kp_p=100e-6,
            n_slope_n=1.28,
            n_slope_p=1.32,
            lambda_n0=0.022,
            lambda_p0=0.026,
            w_min=0.13,
            w_max=12.0,
            l_min=0.065,
            l_max=1.5,
            alpha_vt_n=1.3e-3,
            alpha_vt_p=1.3e-3,
            sigma_vth_global=0.030,
            sigma_beta_global=0.065,
            pelgrom_avt_n=3.2e-3,
            pelgrom_avt_p=3.5e-3,
            pelgrom_abeta_n=0.014,
            pelgrom_abeta_p=0.015,
            r_wire_ohm_per_um=1.25,        # Vendor ICsprout 55nm N551P6M_ecos.lef MET1 (0.1122 Ohm/sq / 0.09um)
            r_via_ohm=5.0,                 # Vendor ICsprout 55nm N551P6M.lef VIA1+VIA2 (2 x 2.5 Ohm)
            c_wire_f_per_um=0.193e-15,     # Vendor ICsprout 55nm N551P6M_ecos.lef MET2-4 (0.0011069*0.1 + 2*0.0000409 pF/um)
            c_ox_f_per_um2=22.07e-15,      # ngspice AC extracted (PTM65 BSIM4 C_gg/(W*L) @ Vdd/2)
            c_j_f_per_um=1.531e-15,        # ngspice AC extracted (PTM65 BSIM4 C_dd/W @ Vdd/2)
            t_clk_s=2.0e-9,
            dev_pitch_um=1.35,
            out_load_cap_f=8.0e-15,
            w_quant_um=0.0,
        )
    elif key in ("freepdk45", "ptm45", "45nm"):
        # NCSU FreePDK45 / ASU PTM 45nm planar HKMG CMOS
        tech = ProcessTech(
            pdk_name="freepdk45",
            vdd_nom=1.10,
            vth_n0=0.38,
            vth_p0=0.37,
            kp_n=520e-6,
            kp_p=260e-6,
            n_slope_n=1.25,
            n_slope_p=1.28,
            lambda_n0=0.015,
            lambda_p0=0.018,
            w_min=0.09,
            w_max=10.0,
            l_min=0.045,
            l_max=1.5,
            alpha_vt_n=1.2e-3,
            alpha_vt_p=1.2e-3,
            sigma_vth_global=0.028,
            sigma_beta_global=0.06,
            pelgrom_avt_n=2.6e-3,
            pelgrom_avt_p=2.8e-3,
            pelgrom_abeta_n=0.012,
            pelgrom_abeta_p=0.013,
            r_wire_ohm_per_um=4.5,
            r_via_ohm=25.0,
            c_wire_f_per_um=0.16e-15,
            c_ox_f_per_um2=24.0e-15,
            c_j_f_per_um=0.45e-15,
            t_clk_s=1.0e-9,
            dev_pitch_um=0.90,
            out_load_cap_f=5.0e-15,
            w_quant_um=0.0,
        )
    elif key in ("asap7", "7nm"):
        # ASU/ARM ASAP7 7nm FinFET RVT (W quantized to integer fins: 1 fin = 2*32nm + 8nm = 72nm eff width!)
        tech = ProcessTech(
            pdk_name="asap7",
            vdd_nom=0.70,
            vth_n0=0.26,
            vth_p0=0.25,
            kp_n=900e-6,
            kp_p=720e-6,
            n_slope_n=1.08,
            n_slope_p=1.10,
            lambda_n0=0.005,
            lambda_p0=0.006,
            w_min=0.072,       # 1 fin
            w_max=3.60,        # 50 fins
            l_min=0.020,       # 20nm drawn gate length
            l_max=0.080,       # 80nm max legal ASAP7 FinFET gate length (asap7_passives.json)
            alpha_vt_n=0.9e-3,
            alpha_vt_p=0.9e-3,
            sigma_vth_global=0.020,
            sigma_beta_global=0.05,
            pelgrom_avt_n=1.2e-3,
            pelgrom_avt_p=1.3e-3,
            pelgrom_abeta_n=0.007,
            pelgrom_abeta_p=0.008,
            r_wire_ohm_per_um=18.0,        # ASAP7 M2/M3 sheet R (KLayout 3D PEX)
            r_via_ohm=40.0,                # ASAP7 V1/V2 via resistance
            c_wire_f_per_um=0.25e-15,      # KLayout 3D PEX extracted (asap7_conv1_neuron.gds: 1.552fF / ~6um)
            c_ox_f_per_um2=19.23e-15,      # ngspice AC extracted (ASAP7 BSIM-CMG C_gg/(W*L) @ Vdd/2)
            c_j_f_per_um=0.156e-15,        # ngspice AC extracted (ASAP7 BSIM-CMG C_dd/W @ Vdd/2)
            t_clk_s=0.25e-9,
            dev_pitch_um=0.325,            # KLayout 0-DRC GDSII measured (sqrt(2.405 um^2 / 23T) = 0.323 um)
            out_load_cap_f=1.5e-15,
            w_quant_um=0.072,  # Integer FinFET quantization!
        )
    else:
        raise ValueError(f"Unknown PDK preset: {name}. Choose from generic180, sky130, ptm65, freepdk45, asap7.")
    if vdd_nom is not None:
        from dataclasses import replace
        tech = replace(tech, vdd_nom=float(vdd_nom))
    return tech


@dataclass(frozen=True)
class PVTSample:
    """A batch of K random physical PVT realizations for an M-transistor array.

    Shapes:
      temp_k:         (K,)       Die temperature in Kelvin
      vdd:            (K,)       Supply voltage in Volts
      ut:             (K,)       Thermal voltage kT/q in Volts
      dvth_global_n:  (K,)       Global NMOS threshold shift (V)
      dvth_global_p:  (K,)       Global PMOS |threshold| shift (V)
      dbeta_global_n: (K,)       Global NMOS beta relative shift
      dbeta_global_p: (K,)       Global PMOS beta relative shift
      z_vth_local:    (K, M)     Standard normal draws for per-device Pelgrom Vth
      z_beta_local:   (K, M)     Standard normal draws for per-device Pelgrom beta
      rho_wire:       (K,)       Die-level wire resistance process multiplier
      cap_wire_mult:  (K,)       Die-level wire capacitance process multiplier
    """

    temp_k: np.ndarray
    vdd: np.ndarray
    ut: np.ndarray
    dvth_global_n: np.ndarray
    dvth_global_p: np.ndarray
    dbeta_global_n: np.ndarray
    dbeta_global_p: np.ndarray
    z_vth_local: np.ndarray
    z_beta_local: np.ndarray
    rho_wire: np.ndarray | None = None
    cap_wire_mult: np.ndarray | None = None
    corner_names: tuple[str, ...] | None = None

    @property
    def n_corners(self) -> int:
        return int(self.temp_k.shape[0])

    @property
    def n_devices(self) -> int:
        return int(self.z_vth_local.shape[1])


def sample_pvt(
    rng: np.random.Generator,
    n_corners: int,
    n_devices: int,
    tech: ProcessTech = ProcessTech(),
    nominal: bool = False,
    scale: float = 1.0,
) -> PVTSample:
    """Sample K independent random PVT realizations.

    If `nominal=True`, returns a single deterministic nominal corner (T=27C, Vdd=nom, zero mismatch).
    `scale` in [0, 1] can be used for curriculum studies (0 = nominal, 1 = full PVT).
    """
    if nominal:
        temp_k = np.full((n_corners,), T_NOM, dtype=np.float64)
        vdd = np.full((n_corners,), tech.vdd_nom, dtype=np.float64)
        zeros_k = np.zeros((n_corners,), dtype=np.float64)
        ones_k = np.ones((n_corners,), dtype=np.float64)
        zeros_km = np.zeros((n_corners, n_devices), dtype=np.float64)
        return PVTSample(
            temp_k=temp_k,
            vdd=vdd,
            ut=(K_B / Q_E) * temp_k,
            dvth_global_n=zeros_k,
            dvth_global_p=zeros_k.copy(),
            dbeta_global_n=zeros_k.copy(),
            dbeta_global_p=zeros_k.copy(),
            z_vth_local=zeros_km,
            z_beta_local=zeros_km.copy(),
            rho_wire=ones_k,
            cap_wire_mult=ones_k.copy(),
        )

    t_nom_c = T_NOM - 273.15
    t_lo = t_nom_c + scale * (tech.temp_min_c - t_nom_c)
    t_hi = t_nom_c + scale * (tech.temp_max_c - t_nom_c)
    temp_k = rng.uniform(t_lo, t_hi, size=(n_corners,)) + 273.15

    v_lo = tech.vdd_nom * (1.0 - scale * tech.vdd_rel_half_range)
    v_hi = tech.vdd_nom * (1.0 + scale * tech.vdd_rel_half_range)
    vdd = rng.uniform(v_lo, v_hi, size=(n_corners,))

    dvth_global_n = rng.normal(0.0, scale * tech.sigma_vth_global, size=(n_corners,))
    dvth_global_p = rng.normal(0.0, scale * tech.sigma_vth_global, size=(n_corners,))
    dbeta_global_n = np.clip(
        rng.normal(0.0, scale * tech.sigma_beta_global, size=(n_corners,)), -0.35, 0.50
    )
    dbeta_global_p = np.clip(
        rng.normal(0.0, scale * tech.sigma_beta_global, size=(n_corners,)), -0.35, 0.50
    )

    z_vth_local = rng.normal(0.0, scale, size=(n_corners, n_devices))
    z_beta_local = rng.normal(0.0, scale, size=(n_corners, n_devices))
    rho_wire = np.clip(
        1.0 + rng.normal(0.0, scale * tech.sigma_wire_process, size=(n_corners,)), 0.70, 1.40
    )
    cap_wire_mult = np.clip(
        1.0 + rng.normal(0.0, scale * tech.sigma_wire_process, size=(n_corners,)), 0.75, 1.35
    )

    return PVTSample(
        temp_k=temp_k,
        vdd=vdd,
        ut=(K_B / Q_E) * temp_k,
        dvth_global_n=dvth_global_n,
        dvth_global_p=dvth_global_p,
        dbeta_global_n=dbeta_global_n,
        dbeta_global_p=dbeta_global_p,
        z_vth_local=z_vth_local,
        z_beta_local=z_beta_local,
        rho_wire=rho_wire,
        cap_wire_mult=cap_wire_mult,
    )


def _softplus_and_sigmoid(u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Numerically stable softplus(u) = log(1 + exp(u)) and sigmoid(u) = 1 / (1 + exp(-u))."""
    # For u > 0: softplus(u) = u + log1p(exp(-u))
    # For u <= 0: softplus(u) = log1p(exp(u))
    pos = u > 0.0
    abs_u = np.abs(u)
    exp_neg_abs = np.exp(-np.minimum(abs_u, 500.0))
    sp = np.where(pos, u, 0.0) + np.log1p(exp_neg_abs)
    sig = np.where(pos, 1.0 / (1.0 + exp_neg_abs), exp_neg_abs / (1.0 + exp_neg_abs))
    return sp, sig


def compute_effective_device_params(
    is_pmos: np.ndarray,
    w_um: np.ndarray,
    l_um: np.ndarray,
    pvt: PVTSample,
    tech: ProcessTech = ProcessTech(),
) -> dict[str, np.ndarray]:
    """Resolve effective temperature- and mismatch-shifted EKV parameters for (K, M) devices.

    Returns dict with arrays of shape (K, M):
      vth, n_slope, i_spec, lam, ut, vdd
    """
    is_p = is_pmos.astype(bool)[None, :]      # (1, M)
    w = w_um[None, :]                         # (1, M)
    l = l_um[None, :]                         # (1, M)
    inv_sqrt_wl = 1.0 / np.sqrt(w * l)        # (1, M)

    temp_k = pvt.temp_k[:, None]              # (K, 1)
    ut = pvt.ut[:, None]                      # (K, 1)
    vdd = pvt.vdd[:, None]                    # (K, 1)
    dT = temp_k - T_NOM
    mu_factor = (temp_k / T_NOM) ** tech.mu_temp_exp

    vth_nom = np.where(is_p, tech.vth_p0, tech.vth_n0)
    alpha_vt = np.where(is_p, tech.alpha_vt_p, tech.alpha_vt_n)
    dvth_g = np.where(is_p, pvt.dvth_global_p[:, None], pvt.dvth_global_n[:, None])
    avt = np.where(is_p, tech.pelgrom_avt_p, tech.pelgrom_avt_n)
    vth = vth_nom - alpha_vt * dT + dvth_g + (avt * inv_sqrt_wl) * pvt.z_vth_local
    vth = np.maximum(vth, 0.05)  # Physical floor for enhancement-mode devices

    n_slope = np.where(is_p, tech.n_slope_p, tech.n_slope_n)
    kp0 = np.where(is_p, tech.kp_p, tech.kp_n)
    dbeta_g = np.where(is_p, pvt.dbeta_global_p[:, None], pvt.dbeta_global_n[:, None])
    abeta = np.where(is_p, tech.pelgrom_abeta_p, tech.pelgrom_abeta_n)
    beta_mult = np.clip(1.0 + dbeta_g + (abeta * inv_sqrt_wl) * pvt.z_beta_local, 0.2, 3.0)

    i_spec = 2.0 * n_slope * (kp0 * mu_factor) * (w / l) * (ut * ut) * beta_mult
    lam = np.where(is_p, tech.lambda_p0, tech.lambda_n0) / l

    return {
        "vth": vth,
        "n_slope": n_slope,
        "i_spec": i_spec,
        "lam": lam,
        "ut": ut,
        "vdd": vdd,
        "is_pmos": is_p,
    }


def ekv_currents_and_derivs(
    vg: np.ndarray,
    vd: np.ndarray,
    vs: np.ndarray,
    eff: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute drain-to-source current I_{D->S} and exact partials (dI/dVg, dI/dVd, dI/dVs).

    Convention:
      I_{D->S} is the current flowing FROM Drain node TO Source node through the channel.
      - For NMOS (body=0): when Vg > Vth and Vd > Vs, I_{D->S} > 0.
      - For PMOS (body=Vdd): when Vg < Vdd - |Vth| and Vs > Vd, current flows S -> D,
        so I_{D->S} < 0.

    Inputs:
      vg, vd, vs: shape (..., M) broadcastable with eff arrays of shape (..., M).
    Returns:
      ids, dids_dvg, dids_dvd, dids_dvs  (all same broadcast shape)
    """
    is_p = eff["is_pmos"]
    vth = eff["vth"]
    n_slope = eff["n_slope"]
    i_spec = eff["i_spec"]
    lam = eff["lam"]
    ut = eff["ut"]
    vdd = eff["vdd"]

    # Map PMOS terminals to body-referenced complementary potentials: v = Vdd - V
    # For NMOS: v = V. Sign factor sgn = +1 for NMOS, -1 for PMOS.
    sgn = np.where(is_p, -1.0, 1.0)
    vg_eff = np.where(is_p, vdd - vg, vg)
    vd_eff = np.where(is_p, vdd - vd, vd)
    vs_eff = np.where(is_p, vdd - vs, vs)

    vp = (vg_eff - vth) / n_slope
    inv_2ut = 0.5 / ut

    uf = (vp - vs_eff) * inv_2ut
    ur = (vp - vd_eff) * inv_2ut

    qf, sig_f = _softplus_and_sigmoid(uf)
    qr, sig_r = _softplus_and_sigmoid(ur)

    if_norm = qf * qf
    ir_norm = qr * qr

    # Derivatives of normalized currents wrt uf, ur: d(q^2)/du = 2 * q * sig(u)
    dif_duf = 2.0 * qf * sig_f
    dir_dur = 2.0 * qr * sig_r

    # Derivatives wrt effective potentials (vg_eff, vd_eff, vs_eff)
    # du/dvg_eff = 1 / (2 * n * ut), duf/dvs_eff = -1 / (2 * ut), dur/dvd_eff = -1 / (2 * ut)
    inv_2nut = inv_2ut / n_slope
    di_diff = if_norm - ir_norm
    i0 = i_spec * di_diff

    di0_dvg_eff = i_spec * (dif_duf - dir_dur) * inv_2nut
    di0_dvd_eff = i_spec * (dir_dur * inv_2ut)
    di0_dvs_eff = i_spec * (-dif_duf * inv_2ut)

    # Channel-length modulation: factor = 1 + lam * |vd_eff - vs_eff|
    # Because i0 = 0 at vd_eff == vs_eff, i0 * (1 + lam * |vd - vs|) is C^1 everywhere!
    vds_eff = vd_eff - vs_eff
    abs_vds = np.abs(vds_eff)
    clm = 1.0 + lam * abs_vds
    sgn_vds = np.sign(vds_eff)  # 0 at vds_eff == 0

    i_chan = i0 * clm
    di_dvg_eff = di0_dvg_eff * clm
    di_dvd_eff = di0_dvd_eff * clm + i0 * lam * sgn_vds
    di_dvs_eff = di0_dvs_eff * clm - i0 * lam * sgn_vds

    # Convert back to physical node voltage convention:
    # For NMOS: I_{D->S} = +i_chan, dv_eff/dV = +1  => derivs unchanged.
    # For PMOS: I_{S->D} = +i_chan => I_{D->S} = -i_chan, and dv_eff/dV = -1
    #           => d(I_{D->S})/dV = (-1) * (-1) * di/dv_eff = +di/dv_eff!
    ids = sgn * i_chan
    dids_dvg = di_dvg_eff
    dids_dvd = di_dvd_eff
    dids_dvs = di_dvs_eff

    return ids, dids_dvg, dids_dvd, dids_dvs
