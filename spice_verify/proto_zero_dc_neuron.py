#!/usr/bin/env python3
"""Single-Neuron Head-to-Head SPICE Prototype & Benchmark (Unmodified Official PDKs):
  - Baseline: Wave-19 Continuous DC Matched-L Ratioed CMOS Neuron
  - Option C: Pulsed Sleep-Gated Matched-L Ratioed CMOS Neuron (Header + Footer + S&H)
  - Option A: Self-Timed Charge-Limited All-NMOS Dynamic Domino Neuron + NMOS StrongARM Latch
  - Option B: Balanced Differential Switched-Cap Charge-Redistribution Neuron + PMOS StrongARM Latch

Verified in unmodified ngspice-47 across:
  - SKY130A 130 nm LVT (1.65 V nominal; TT@27C, FF@-40C/+5%, SS@125C/-5%, FS@-40C/-5%, SF@125C/-5%)
  - ASAP7    7 nm RVT  (0.70 V nominal; TT@27C, FF@-40C/+5%, SS@125C/-5%)

Counts 100% of energy: Vdd_core + Vdd_clk (real CMOS clock buffers) + V_in (non-adiabatic input charge)!
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parent.parent
WORK = REPO / "spice_verify" / "proto_zero_dc"
WORK.mkdir(parents=True, exist_ok=True)


def run_ngspice_batch(cir_names: list[str], pdk: str, max_jobs: int = 8, timeout: int = 600) -> subprocess.CompletedProcess:
    if not cir_names:
        return subprocess.CompletedProcess([], 0, "", "")
    if pdk == "sky130":
        spiceinit = "set ngbehavior=hsa\nset skywaterpdk\nset ng_nomodcheck\nset num_threads=1\noption noinit\noption klu\n"
    else:
        spiceinit = (
            "pre_osdi /foss/pdks/asap7/libs.tech/ngspice/osdi/bsimcmg.osdi\n"
            "set ngbehavior=hs\nset num_threads=1\noption noinit\noption klu\n"
        )
    (WORK / ".spiceinit").write_text(spiceinit)
    lst = " ".join(cir_names)
    bash_cmd = f"HOME=/run printf '%s\\n' {lst} | xargs -P {max_jobs} -I{{}} bash -c 'HOME=/run ngspice -b {{}} > {{}}.log 2>&1 || echo FAIL:{{}}'"
    cmd = [
        "docker", "run", "--rm",
        "--user", f"{os.getuid()}:{os.getgid()}",
        "-v", f"{WORK}:/run",
        "-w", "/run",
        "hpretl/iic-osic-tools:latest", "--skip",
        "bash", "-lc", bash_cmd,
    ]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def make_test_vectors(n_in: int = 64, seed: int = 123) -> tuple[np.ndarray, np.ndarray]:
    """Generate 64 integer weights in {-3,-2,-1,+1,+2,+3} (32+, 32-) and 4 MNIST-like sparse cycles:
    Cycle 0: Strong + (+0.22), Cycle 1: Weak + (+0.045), Cycle 2: Weak - (-0.045), Cycle 3: Strong - (-0.22).
    """
    rng = np.random.default_rng(seed)
    w_mag = rng.integers(1, 4, size=n_in)  # 1..3 unit weights
    w = np.empty(n_in, dtype=np.int32)
    w[: n_in // 2] = +w_mag[: n_in // 2]
    w[n_in // 2 :] = -w_mag[n_in // 2 :]
    # Balance sum(|w+|) == sum(|w-|) for clean zero-centered benchmark
    sp, sn = int(w[w > 0].sum()), int((-w[w < 0]).sum())
    if sp > sn:
        w[n_in // 2] -= (sp - sn)
    elif sn > sp:
        w[0] += (sn - sp)

    # 4 sparse MNIST-like grayscale vectors (~20% active pixels) with controlled normalized dot product
    w_tot_side = float(w[w > 0].sum())
    targets = [+0.22, +0.045, -0.045, -0.22]
    xs = np.zeros((4, n_in), dtype=np.float64)
    pos_idx = np.where(w > 0)[0]
    neg_idx = np.where(w < 0)[0]
    for ci, tgt in enumerate(targets):
        # Pick ~8 active pos and ~8 active neg pixels, scale to hit exact target dot / w_tot_side
        p_sel = rng.choice(pos_idx, size=8, replace=False)
        n_sel = rng.choice(neg_idx, size=8, replace=False)
        xp = rng.uniform(0.4, 1.0, size=8)
        xn = rng.uniform(0.4, 1.0, size=8)
        # Adjust amplitudes so (w_p.xp - w_n.xn) / w_tot_side == tgt
        base_cm = 0.25 * w_tot_side
        p_goal = base_cm + 0.5 * tgt * w_tot_side
        n_goal = base_cm - 0.5 * tgt * w_tot_side
        xp = np.clip(xp * (p_goal / max(1e-6, float(np.dot(w[p_sel], xp)))), 0.0, 1.0)
        xn = np.clip(xn * (n_goal / max(1e-6, float(np.dot(-w[n_sel], xn)))), 0.0, 1.0)
        xs[ci, p_sel] = xp
        xs[ci, n_sel] = xn
    return w, xs


class PdkEmit:
    def __init__(self, pdk: str):
        self.pdk = pdk

    def lib_lines(self, corner: str, temp_c: float) -> tuple[list[str], str]:
        if self.pdk == "sky130":
            return [
                f".lib /foss/pdks/sky130A/libs.tech/ngspice/sky130.lib.spice {corner}",
                ".include /foss/pdks/sky130A/libs.ref/sky130_fd_pr/spice/sky130_fd_pr__cap_vpp_01p8x01p8_m1m2_noshield.model.spice",
                f".temp {temp_c}",
            ], ""
        else:
            return [
                f".lib /foss/pdks/asap7/libs.tech/ngspice/models/asap7.lib {corner}",
                f".temp {temp_c}",
            ], "pre_osdi /foss/pdks/asap7/libs.tech/ngspice/osdi/bsimcmg.osdi"

    def fet(self, name: str, d: str, g: str, s: str, b: str, pol: str,
            w_mult: float = 1.0, l_mode: str = "min", m: int = 1) -> str:
        if self.pdk == "sky130":
            w = max(0.42, round(0.42 * w_mult, 3))
            if l_mode == "syn":
                l = 0.35 if pol == "p" else 0.28
            elif l_mode == "long":
                l = 0.50 if pol == "p" else 0.30
            else:
                l = 0.35 if pol == "p" else 0.15
            mod = "sky130_fd_pr__pfet_01v8_lvt" if pol == "p" else "sky130_fd_pr__nfet_01v8_lvt"
            return (f"X{name} {d} {g} {s} {b} {mod} w={w} l={l} nf=1 m={m} "
                    f"ad={w*0.29:.4f} as={w*0.29:.4f} pd={2*w+0.58:.3f} ps={2*w+0.58:.3f}")
        else:
            nfin = max(1, int(round(w_mult)))
            l_nm = 20 if l_mode in ("min", "syn") else 40
            mod = "pmos_rvt" if pol == "p" else "nmos_rvt"
            return f"X{name} {d} {g} {s} {b} {mod} l={l_nm}n nfin={nfin} m={m}"

    def unit_cap(self, name: str, n_drv: str, n_sum: str, mult: int) -> str:
        """Official foundry unit capacitor: bottom/parasitic plate on n_drv, clean top plate on n_sum."""
        if self.pdk == "sky130":
            # 1.8x1.8 um M1-M2 VPP cap = 0.783 fF per unit! c0=bottom(drv), c1=top(sum), b=sub(0)
            return f"X{name} {n_drv} {n_sum} 0 sky130_fd_pr__cap_vpp_01p8x01p8_m1m2_noshield m={mult} mult={mult}"
        else:
            # ASAP7 official cmom_m2m4 w=0.32u l=0.32u ~= 0.29 fF per unit!
            return f"X{name} {n_drv} {n_sum} cmom_m2m4 w=0.32u l=0.32u m={mult}"

    def tail_cap(self, name: str, n1: str, n2: str, c_mult: int) -> str:
        return self.unit_cap(name, n2, n1, c_mult)

    def clk_buf(self, name: str, inp: str, out: str, vdd_n: str, scale: float = 4.0) -> list[str]:
        """2-stage non-inverting CMOS clock buffer powered from vdd_clk to measure 100% real driver energy."""
        mid = f"{name}_m"
        sp1 = scale * 0.6 if self.pdk == "sky130" else scale * 0.5
        sn1 = scale * 0.3 if self.pdk == "sky130" else scale * 0.4
        sp2 = scale * 2.0 if self.pdk == "sky130" else scale * 1.4
        sn2 = scale * 1.0 if self.pdk == "sky130" else scale * 1.1
        return [
            self.fet(f"{name}_p1", mid, inp, vdd_n, vdd_n, "p", sp1),
            self.fet(f"{name}_n1", mid, inp, "0", "0", "n", sn1),
            self.fet(f"{name}_p2", out, mid, vdd_n, vdd_n, "p", sp2),
            self.fet(f"{name}_n2", out, mid, "0", "0", "n", sn2),
        ]

    def inv(self, name: str, inp: str, out: str, vdd_n: str, scale: float = 1.0) -> list[str]:
        sp = (2.4 if self.pdk == "sky130" else 1.2) * scale
        sn = (1.0 if self.pdk == "sky130" else 1.0) * scale
        return [
            self.fet(f"{name}_p", out, inp, vdd_n, vdd_n, "p", sp),
            self.fet(f"{name}_n", out, inp, "0", "0", "n", sn),
        ]


def pwl_str(pts: list[tuple[float, float]]) -> str:
    return "PWL(" + " ".join(f"{t:.4f}n {v:.5f}" for t, v in pts) + ")"


def build_input_pwls(xs: np.ndarray, vdd: float, t_cyc: float, t_pre: float, t_edge: float,
                     rtz: bool) -> list[str]:
    """Emit Vx0..Vx63 sources across 4 cycles. If rtz=True, inputs are 0 during [c*T, c*T+t_pre]."""
    lines = []
    n_cyc, n_in = xs.shape
    t_end = n_cyc * t_cyc
    for i in range(n_in):
        pts = [(0.0, 0.0)]
        for c in range(n_cyc):
            v = float(xs[c, i]) * vdd
            t0 = c * t_cyc
            if rtz:
                t_on = t0 + t_pre
                t_off = (c + 1) * t_cyc - 2.0 * t_edge
                pts.append((t_on, 0.0))
                pts.append((t_on + t_edge, v))
                pts.append((t_off, v))
                pts.append((t_off + t_edge, 0.0))
            else:
                pts.append((t0 + t_edge, v))
                pts.append(((c + 1) * t_cyc, v))
        pts.append((t_end + t_edge, 0.0))
        # Deduplicate monotonic times
        clean = [pts[0]]
        for t, v in pts[1:]:
            if t > clean[-1][0] + 1e-6:
                clean.append((t, v))
        lines.append(f"Vx{i} x{i} 0 {pwl_str(clean)}")
    return lines


def strongarm_pmos_in(em: PdkEmit, pfx: str, inp: str, inm: str, clkb: str,
                      vdd_n: str, outp: str, outm: str, scale: float = 2.0) -> list[str]:
    """Zero-DC PMOS-input StrongARM dynamic comparator (active when clkb=0, reset when clkb=Vdd)!
    Works down to 0V common-mode (ideal for 0V-reset capacitive crossbar!).
    When inp > inm: PMOS on inp conducts LESS -> dp rises SLOWER -> outp settles LOW (wait: let's track polarity!).
    Let's verify polarity carefully:
      - Reset (clkb = Vdd): tail PMOS OFF, NMOS reset FETs pull dp, dm, outp, outm -> 0V! (ZERO DC current!)
      - Eval  (clkb = 0):   tail PMOS ON -> current splits between mp_p (gate=inp) and mp_m (gate=inm).
        If inp > inm: |Vgs| of mp_p is SMALLER -> LESS current into dp -> dm charges FASTER than dp ->
        cross-coupled latch snaps: outm -> Vdd, outp -> 0!
        Wait: so if we pass (inm -> gate of mp_p -> outp) and (inp -> gate of mp_m -> outm),
        then inp > inm => outp -> Vdd, outm -> 0! (Non-inverting!)
    """
    s = scale
    tail = f"{pfx}_tail"
    dp, dm = f"{pfx}_dp", f"{pfx}_dm"
    lines = [
        # Tail PMOS (ON when clkb=0)
        em.fet(f"{pfx}_mtail", tail, clkb, vdd_n, vdd_n, "p", 3.0 * s),
        # PMOS diff pair (swapped so inp > inm => outp = Vdd!)
        em.fet(f"{pfx}_mp", dp, inm, tail, vdd_n, "p", 3.0 * s),
        em.fet(f"{pfx}_mm", dm, inp, tail, vdd_n, "p", 3.0 * s),
        # Cross-coupled latch PMOS (between dp/dm and outp/outm)
        em.fet(f"{pfx}_lp", outp, outm, dp, vdd_n, "p", 2.0 * s),
        em.fet(f"{pfx}_lm", outm, outp, dm, vdd_n, "p", 2.0 * s),
        # Cross-coupled latch NMOS (between outp/outm and GND)
        em.fet(f"{pfx}_lnp", outp, outm, "0", "0", "n", 1.5 * s),
        em.fet(f"{pfx}_lnm", outm, outp, "0", "0", "n", 1.5 * s),
        # Reset NMOS (ON when clkb=Vdd -> pulls dp, dm, outp, outm to 0V!)
        em.fet(f"{pfx}_rdp", dp, clkb, "0", "0", "n", 1.0 * s),
        em.fet(f"{pfx}_rdm", dm, clkb, "0", "0", "n", 1.0 * s),
        em.fet(f"{pfx}_rop", outp, clkb, "0", "0", "n", 1.0 * s),
        em.fet(f"{pfx}_rom", outm, clkb, "0", "0", "n", 1.0 * s),
    ]
    return lines


def strongarm_nmos_in(em: PdkEmit, pfx: str, inp: str, inm: str, clk: str,
                      vdd_n: str, outp: str, outm: str, scale: float = 2.0) -> list[str]:
    """Zero-DC NMOS-input StrongARM dynamic comparator (active when clk=Vdd, reset when clk=0)!
    Works at high common-mode (0.4*Vdd .. Vdd, ideal for Vdd-precharged All-NMOS Domino!).
    Polarity: inp > inm => mn_m (gate=inm) conducts LESS than mn_p (gate=inp):
      Pass inm -> left branch (outp), inp -> right branch (outm):
      When inp > inm: right branch pulls down FASTER -> outm -> 0, outp -> Vdd! (Non-inverting!)
    """
    s = scale
    tail = f"{pfx}_tail"
    dp, dm = f"{pfx}_dp", f"{pfx}_dm"
    lines = [
        em.fet(f"{pfx}_mtail", tail, clk, "0", "0", "n", 3.0 * s),
        em.fet(f"{pfx}_mp", dp, inm, tail, "0", "n", 3.0 * s),
        em.fet(f"{pfx}_mm", dm, inp, tail, "0", "n", 3.0 * s),
        em.fet(f"{pfx}_lnp", outp, outm, dp, "0", "n", 2.0 * s),
        em.fet(f"{pfx}_lnm", outm, outp, dm, "0", "n", 2.0 * s),
        em.fet(f"{pfx}_lpp", outp, outm, vdd_n, vdd_n, "p", 2.0 * s),
        em.fet(f"{pfx}_lpm", outm, outp, vdd_n, vdd_n, "p", 2.0 * s),
        em.fet(f"{pfx}_rdp", dp, clk, vdd_n, vdd_n, "p", 1.2 * s),
        em.fet(f"{pfx}_rdm", dm, clk, vdd_n, vdd_n, "p", 1.2 * s),
        em.fet(f"{pfx}_rop", outp, clk, vdd_n, vdd_n, "p", 1.2 * s),
        em.fet(f"{pfx}_rom", outm, clk, vdd_n, vdd_n, "p", 1.2 * s),
    ]
    return lines


def run_topology(pdk: str, topo: str, corner: str, temp_c: float, vdd: float,
                 w: np.ndarray, xs: np.ndarray) -> dict:
    em = PdkEmit(pdk)
    lib_lines, osdi = em.lib_lines(corner, temp_c)
    n_cyc, n_in = xs.shape
    is_sky = (pdk == "sky130")

    # Timing scales (conservative enough for worst-case SS@125C!)
    if is_sky:
        t_cyc = 8.0 if topo == "base" else (4.0 if topo == "optC" else 3.0)
        t_pre = 0.0 if topo == "base" else (1.0 if topo == "optC" else 0.8)
        t_edge = 0.04
        dt_s = "0.02n"
        c_wire_ff = 30.0
        c_load_ff = 10.0
    else:
        t_cyc = 1.6 if topo == "base" else (0.9 if topo == "optC" else 0.7)
        t_pre = 0.0 if topo == "base" else (0.25 if topo == "optC" else 0.20)
        t_edge = 0.01
        dt_s = "0.004n"
        c_wire_ff = 3.0
        c_load_ff = 1.5

    t_end = n_cyc * t_cyc
    lines = [
        f"* Single-Neuron Zero-DC Benchmark: {pdk} {topo} {corner}@{temp_c}C {vdd}V",
        *lib_lines,
        f"Vdd_core vdd_core 0 {vdd}",
        f"Vdd_clk  vdd_clk  0 {vdd}",
    ]

    # Build inputs
    rtz_in = (topo == "optB")
    lines.extend(build_input_pwls(xs, vdd, t_cyc, t_pre, t_edge, rtz=rtz_in))

    # Build topology-specific circuit
    sample_times = []
    pmos_bal = 2.4 if is_sky else 1.25
    if topo == "base":
        # Continuous DC Matched-L Wave-19 neuron (32 PMOS w/ inverters + 32 NMOS + bias pair)
        for i in range(n_in):
            if w[i] > 0:
                lines.extend(em.inv(f"inv{i}", f"x{i}", f"xb{i}", "vdd_core", scale=2.0))
                lines.append(em.fet(f"sp{i}", "vh", f"xb{i}", "vdd_core", "vdd_core", "p", float(w[i]) * pmos_bal, "syn"))
            else:
                lines.append(em.fet(f"sn{i}", "vh", f"x{i}", "0", "0", "n", float(-w[i]), "syn"))
        lines.append(em.fet("bp", "vh", "0", "vdd_core", "vdd_core", "p", 1.0 * pmos_bal, "syn"))
        lines.append(em.fet("bn", "vh", "vdd_core", "0", "0", "n", 1.0, "syn"))
        lines.append(f"Cwire vh 0 {c_wire_ff}f")
        lines.append(f"Cload vh 0 {c_load_ff}f")
        out_sigs = "v(vh) v(vh)"
        for c in range(n_cyc):
            sample_times.append((c + 1) * t_cyc - 0.1 * t_cyc)

    elif topo == "optC":
        # Pulsed Sleep-Gated Matched-L Ratioed Neuron (PMOS header + NMOS footer pulsed ON for t_eval!)
        t_eval_on = 1.8 if is_sky else 0.40
        pts_en, pts_enb = [(0.0, 0.0)], [(0.0, vdd)]
        for c in range(n_cyc):
            t0 = c * t_cyc + t_pre
            t1 = t0 + t_eval_on
            pts_en += [(t0, 0.0), (t0 + t_edge, vdd), (t1, vdd), (t1 + t_edge, 0.0)]
            pts_enb += [(t0, vdd), (t0 + t_edge, 0.0), (t1, 0.0), (t1 + t_edge, vdd)]
            sample_times.append(t1 - 0.05 * t_eval_on)
        pts_en.append((t_end + t_edge, 0.0))
        pts_enb.append((t_end + t_edge, vdd))
        lines.append(f"Ven_raw  en_raw  0 {pwl_str(pts_en)}")
        lines.append(f"Venb_raw enb_raw 0 {pwl_str(pts_enb)}")
        lines.extend(em.clk_buf("b_en", "en_raw", "en", "vdd_clk", scale=4.0))
        lines.extend(em.clk_buf("b_enb", "enb_raw", "enb", "vdd_clk", scale=4.0))
        # Power-gating header & footer
        hdr_w = 32.0 if is_sky else 28.0
        ftr_w = 18.0 if is_sky else 22.0
        lines.append(em.fet("hdr", "vdd_loc", "enb", "vdd_core", "vdd_core", "p", hdr_w, "min"))
        lines.append(em.fet("ftr", "vss_loc", "en", "0", "0", "n", ftr_w, "min"))
        for i in range(n_in):
            if w[i] > 0:
                lines.extend(em.inv(f"inv{i}", f"x{i}", f"xb{i}", "vdd_loc", scale=2.0))
                lines.append(em.fet(f"sp{i}", "vh", f"xb{i}", "vdd_loc", "vdd_core", "p", float(w[i]) * pmos_bal, "syn"))
            else:
                lines.append(em.fet(f"sn{i}", "vh", f"x{i}", "vss_loc", "0", "n", float(-w[i]), "syn"))
        lines.append(em.fet("bp", "vh", "vss_loc", "vdd_loc", "vdd_core", "p", 1.0 * pmos_bal, "syn"))
        lines.append(em.fet("bn", "vh", "vdd_loc", "vss_loc", "0", "n", 1.0, "syn"))
        lines.append(f"Cwire vh 0 {c_wire_ff}f")
        # S&H T-gate capturing vh onto vhold before sleep!
        lines.append(em.fet("sh_n", "vhold", "en", "vh", "0", "n", 2.0, "min"))
        lines.append(em.fet("sh_p", "vhold", "enb", "vh", "vdd_core", "p", 3.0, "min"))
        lines.append(f"Chold vhold 0 {c_load_ff}f")
        out_sigs = "v(vhold) v(vh)"

    elif topo == "optA":
        # Self-Timed Charge-Limited All-NMOS Dynamic Domino + NMOS-Input StrongARM Latch!
        # Phase 1 [t0 .. t0+t_pre]: pre=0 -> PMOS precharges hp, hm -> Vdd; NMOS discharges stail -> 0; SA reset (sa_clk=0)
        # Phase 2 [t0+t_pre .. t0+t_pre+t_int]: pre=Vdd -> precharge OFF, eval switch connects s_syn to C_tail!
        #         Positive w pulls hm down; negative w pulls hp down -> self-terminates when C_tail charges!
        # Phase 3 [t0+t_pre+t_int .. end]: sa_clk=Vdd -> NMOS StrongARM resolves (hp, hm) -> rail-to-rail (q, qb)!
        t_int = 1.0 if is_sky else 0.22
        pts_pre, pts_sa = [(0.0, 0.0)], [(0.0, 0.0)]
        for c in range(n_cyc):
            t0 = c * t_cyc
            t_ev = t0 + t_pre
            t_sa = t_ev + t_int
            t_dn = (c + 1) * t_cyc - 2.0 * t_edge
            pts_pre += [(t_ev, 0.0), (t_ev + t_edge, vdd), (t_dn, vdd), (t_dn + t_edge, 0.0)]
            pts_sa += [(t_sa, 0.0), (t_sa + t_edge, vdd), (t_dn, vdd), (t_dn + t_edge, 0.0)]
            sample_times.append(t_dn - 0.1 * t_cyc)
        pts_pre.append((t_end + t_edge, 0.0))
        pts_sa.append((t_end + t_edge, 0.0))
        lines.append(f"Vpre_raw pre_raw 0 {pwl_str(pts_pre)}")
        lines.append(f"Vsa_raw  sa_raw  0 {pwl_str(pts_sa)}")
        lines.extend(em.clk_buf("b_pre", "pre_raw", "eval_clk", "vdd_clk", scale=3.0))
        lines.extend(em.inv("b_preb", "eval_clk", "pre_en", "vdd_clk", scale=2.0))
        lines.extend(em.clk_buf("b_sa", "sa_raw", "sa_clk", "vdd_clk", scale=3.0))

        # Precharge PMOS on hp, hm (ON when eval_clk=0)
        lines.append(em.fet("pch_p", "hp", "eval_clk", "vdd_core", "vdd_core", "p", 4.0, "min"))
        lines.append(em.fet("pch_m", "hm", "eval_clk", "vdd_core", "vdd_core", "p", 4.0, "min"))
        # Equalize PMOS during precharge for zero initial offset
        lines.append(em.fet("peq", "hp", "eval_clk", "hm", "vdd_core", "p", 2.0, "min"))
        # All-NMOS synapses! w > 0 pulls hm down -> hp > hm; w < 0 pulls hp down -> hm > hp
        for i in range(n_in):
            if w[i] > 0:
                lines.append(em.fet(f"syn{i}", "hm", f"x{i}", "s_syn", "0", "n", float(w[i]), "syn"))
            else:
                lines.append(em.fet(f"syn{i}", "hp", f"x{i}", "s_syn", "0", "n", float(-w[i]), "syn"))
        # Eval switch connecting s_syn to charge-limiting tail cap C_tail (precharged to 0V during pre_en=Vdd!)
        lines.append(em.fet("m_eval", "s_syn", "eval_clk", "stail", "0", "n", 8.0, "min"))
        lines.append(em.fet("m_trst", "stail", "pre_en", "0", "0", "n", 4.0, "min"))
        # Size C_tail ~= 0.8 * C_rail_single so hp, hm drop from Vdd to ~0.6*Vdd and STOP!
        c_tail_m = 40 if is_sky else 20  # ~31 fF SKY130, ~5.8 fF ASAP7
        lines.append(em.tail_cap("ctail", "stail", "0", c_tail_m))
        lines.append(f"Cwp hp 0 {c_wire_ff}f")
        lines.append(f"Cwm hm 0 {c_wire_ff}f")
        # NMOS-input StrongARM latch
        lines.extend(strongarm_nmos_in(em, "sa", "hp", "hm", "sa_clk", "vdd_core", "q", "qb", scale=2.0))
        lines.append(f"Cload_q  q  0 {c_load_ff}f")
        lines.append(f"Cload_qb qb 0 {c_load_ff}f")
        out_sigs = "v(q) v(qb) v(hp) v(hm) v(stail)"

    elif topo == "optB":
        # Balanced Differential Switched-Capacitor Charge-Redistribution + PMOS-Input StrongARM Latch!
        # Phase 1 [t0 .. t0+t_pre]: rst=Vdd, x_i=0 -> NMOS pulls hp=0, hm=0; sa_clkb=Vdd -> SA reset (q=qb=0)!
        # Phase 2 [t0+t_pre .. t0+t_pre+t_settle]: rst=0, x_i rises -> passive charge redistribution on hp, hm!
        # Phase 3 [t0+t_pre+t_settle .. end]: sa_clkb=0 -> PMOS-input StrongARM resolves (hp, hm) -> (q, qb)!
        t_settle = 0.7 if is_sky else 0.16
        pts_rst, pts_sakb = [(0.0, vdd)], [(0.0, vdd)]
        for c in range(n_cyc):
            t0 = c * t_cyc
            t_rel = t0 + t_pre - 2.0 * t_edge  # release reset slightly BEFORE x_i rises!
            t_sa = t0 + t_pre + t_settle
            t_dn = (c + 1) * t_cyc - 2.0 * t_edge
            pts_rst += [(t_rel, vdd), (t_rel + t_edge, 0.0), (t_dn, 0.0), (t_dn + t_edge, vdd)]
            pts_sakb += [(t_sa, vdd), (t_sa + t_edge, 0.0), (t_dn, 0.0), (t_dn + t_edge, vdd)]
            sample_times.append(t_dn - 0.1 * t_cyc)
        pts_rst.append((t_end + t_edge, vdd))
        pts_sakb.append((t_end + t_edge, vdd))
        lines.append(f"Vrst_raw  rst_raw  0 {pwl_str(pts_rst)}")
        lines.append(f"Vsab_raw  sab_raw  0 {pwl_str(pts_sakb)}")
        lines.extend(em.clk_buf("b_rst", "rst_raw", "rst", "vdd_clk", scale=2.0))
        lines.extend(em.clk_buf("b_sab", "sab_raw", "sa_clkb", "vdd_clk", scale=3.0))

        # Reset NMOS switches on hp, hm (ON when rst=Vdd -> pulls hp, hm to 0V!)
        lines.append(em.fet("rst_p", "hp", "rst", "0", "0", "n", 2.0, "min"))
        lines.append(em.fet("rst_m", "hm", "rst", "0", "0", "n", 2.0, "min"))
        # Balanced foundry unit capacitors! w > 0 -> hp, w < 0 -> hm
        for i in range(n_in):
            if w[i] > 0:
                lines.append(em.unit_cap(f"cp{i}", f"x{i}", "hp", int(w[i])))
            else:
                lines.append(em.unit_cap(f"cm{i}", f"x{i}", "hm", int(-w[i])))
        lines.append(f"Cwp hp 0 {c_wire_ff}f")
        lines.append(f"Cwm hm 0 {c_wire_ff}f")
        # PMOS-input StrongARM latch (active when sa_clkb=0 -> works cleanly at 0V..0.4*Vdd common-mode!)
        lines.extend(strongarm_pmos_in(em, "sa", "hp", "hm", "sa_clkb", "vdd_core", "q", "qb", scale=2.0))
        lines.append(f"Cload_q  q  0 {c_load_ff}f")
        lines.append(f"Cload_qb qb 0 {c_load_ff}f")
        out_sigs = "v(q) v(qb) v(hp) v(hm)"

    p_in_expr = " + ".join(f"max(0, -v(x{i})*i(Vx{i}))" for i in range(n_in))
    tag = f"{pdk}_{topo}_{corner}"
    lines.extend([
        ".options reltol=2e-3 gmin=1e-11",
        ".control",
        "set filetype=ascii",
        f"tran {dt_s} {t_end:.3f}n",
        f"let p_core = -v(vdd_core)*i(Vdd_core)",
        f"let p_clk  = -v(vdd_clk)*i(Vdd_clk)",
        f"let p_in   = {p_in_expr}",
        f"wrdata {tag}.txt {out_sigs} p_core p_clk p_in",
        "quit",
        ".endc",
        ".end",
    ])
    cir_name = f"tb_{tag}.cir"
    (WORK / cir_name).write_text("\n".join(lines) + "\n")
    return {
        "cir_name": cir_name, "tag": tag, "pdk": pdk, "topo": topo, "corner": corner,
        "temp_c": temp_c, "vdd": vdd, "t_cyc": t_cyc, "n_cyc": n_cyc,
        "out_sigs": out_sigs, "sample_times": sample_times,
    }


def parse_topology(meta: dict) -> dict:
    tag = meta["tag"]
    topo = meta["topo"]
    vdd = meta["vdd"]
    t_cyc = meta["t_cyc"]
    n_cyc = meta["n_cyc"]
    out_sigs = meta["out_sigs"]
    sample_times = meta["sample_times"]
    txt_p = WORK / f"{tag}.txt"
    if not txt_p.exists():
        log = (WORK / f"{meta['cir_name']}.log").read_text() if (WORK / f"{meta['cir_name']}.log").exists() else ""
        raise RuntimeError(f"[{tag}] missing output txt!\n{log[-600:]}")
    d = np.loadtxt(txt_p)
    t_ns = d[:, 0] * 1e9
    n_out = len(out_sigs.split())
    outs = [d[:, 2 * k + 1] for k in range(n_out)]
    p_core = d[:, 2 * n_out + 1]
    p_clk = d[:, 2 * (n_out + 1) + 1]
    p_in = d[:, 2 * (n_out + 2) + 1]

    e_core_fj = float(np.trapezoid(p_core, t_ns * 1e-9)) * 1e15 / n_cyc
    e_clk_fj = float(np.trapezoid(p_clk, t_ns * 1e-9)) * 1e15 / n_cyc
    e_in_fj = float(np.trapezoid(p_in, t_ns * 1e-9)) * 1e15 / n_cyc
    e_tot_fj = e_core_fj + e_clk_fj + e_in_fj

    expected_sign = [+1, +1, -1, -1]
    cyc_info = []
    hits = 0
    for ci, ts_ns in enumerate(sample_times):
        idx = int(np.argmin(np.abs(t_ns - ts_ns)))
        if topo in ("base", "optC"):
            vh = float(outs[0][idx])
            pred = +1 if vh > 0.5 * vdd else -1
            dv = (vh - 0.5 * vdd) * 1e3
            info = {"vh_V": round(vh, 4), "dv_mV": round(dv, 1), "pred": pred}
        else:
            vq, vqb = float(outs[0][idx]), float(outs[1][idx])
            vhp, vhm = float(outs[2][idx]), float(outs[3][idx])
            pred = +1 if (vq - vqb) > 0.2 * vdd else (-1 if (vqb - vq) > 0.2 * vdd else 0)
            info = {
                "q_V": round(vq, 3), "qb_V": round(vqb, 3),
                "hp_V": round(vhp, 4), "hm_V": round(vhm, 4),
                "dh_mV": round((vhp - vhm) * 1e3, 1), "pred": pred,
            }
        if pred == expected_sign[ci]:
            hits += 1
        cyc_info.append(info)

    i_end_c0 = int(np.argmin(np.abs(t_ns - (t_cyc - 0.05 * t_cyc))))
    p_static_uw = float(p_core[i_end_c0]) * 1e6

    return {
        "pdk": meta["pdk"], "topo": topo, "corner": meta["corner"],
        "temp_c": meta["temp_c"], "vdd": vdd,
        "t_cyc_ns": t_cyc,
        "e_core_fJ": round(e_core_fj, 2),
        "e_clk_fJ": round(e_clk_fj, 2),
        "e_in_fJ": round(e_in_fj, 2),
        "e_tot_fJ": round(e_tot_fj, 2),
        "p_end_uW": round(p_static_uw, 3),
        "hits_4": hits,
        "cycles": cyc_info,
    }


def main() -> None:
    w, xs = make_test_vectors(64, seed=123)
    print(f"Test neuron: N_in=64 (sum w+={w[w>0].sum()}, sum |w-|={(-w[w<0]).sum()})")
    print("Ideal normalized dot products:", [round(float(np.dot(w, xs[c]) / w[w > 0].sum()), 4) for c in range(4)])

    configs = [
        ("sky130", [
            ("tt", 27.0, 1.65),
            ("ff", -40.0, 1.65 * 1.05),
            ("ss", 125.0, 1.65 * 0.95),
            ("fs", -40.0, 1.65 * 0.95),
            ("sf", 125.0, 1.65 * 0.95),
        ]),
        ("asap7", [
            ("tt", 27.0, 0.70),
            ("ff", -40.0, 0.70 * 1.05),
            ("ss", 125.0, 0.70 * 0.95),
        ]),
    ]

    all_res = {}
    for pdk, corners in configs:
        print(f"\n================ {pdk.upper()} SINGLE-NEURON SPICE HEAD-TO-HEAD ================", flush=True)
        metas = []
        todo = []
        for topo in ("base", "optC", "optA", "optB"):
            for cname, tc, vdd in corners:
                m = run_topology(pdk, topo, cname, tc, vdd, w, xs)
                metas.append(m)
                txt_p = WORK / f"{m['tag']}.txt"
                if not txt_p.exists() or txt_p.stat().st_size < 1000:
                    todo.append(m["cir_name"])
        if todo:
            print(f"  Running {len(todo)}/{len(metas)} {pdk} netlists in parallel...", flush=True)
            r = run_ngspice_batch(todo, pdk=pdk, max_jobs=10, timeout=600)
            if "FAIL:" in r.stdout or r.returncode != 0:
                print("Batch warning:", r.stdout[-400:], r.stderr[-400:], flush=True)
        all_res[pdk] = {t: {} for t in ("base", "optC", "optA", "optB")}
        for m in metas:
            res = parse_topology(m)
            all_res[pdk][m["topo"]][m["corner"]] = res
            c_str = " | ".join(
                (f"dh={c['dh_mV']:+.0f}mV->q={c['q_V']:.2f}" if "dh_mV" in c else f"vh={c['vh_V']:.2f}V")
                for c in res["cycles"]
            )
            print(
                f"  {res['topo']:4s} {res['corner']:2s}@{res['temp_c']:4.0f}C {res['vdd']:.2f}V | "
                f"E_tot={res['e_tot_fJ']:7.1f} fJ (core={res['e_core_fJ']:6.1f} clk={res['e_clk_fJ']:5.1f} in={res['e_in_fJ']:5.1f}) | "
                f"P_end={res['p_end_uW']:7.2f} uW | {res['hits_4']}/4 | {c_str}",
                flush=True,
            )

    out_path = WORK / "single_neuron_head_to_head.json"
    out_path.write_text(json.dumps(all_res, indent=2))
    print(f"\n[SAVED] {out_path}", flush=True)


if __name__ == "__main__":
    main()
