#!/usr/bin/env python3
"""End-to-end Validation of Upgraded First-Principles Layout RC + PDN IR-Drop Simulator
(`sim/layout_parasitics.py`, `sim/cuda_conv.cu`, `train_bsim_mlp_gpu.py`) against:
  1. Numerical finite-difference gradient check of `BsimKclLayerFn` (including dL/dVdd_eff, dL/dVss_eff & coupled IR!)
  2. Closed post-R+C+Cc Xyce SPICE (`sky130_mlp64` & `sky130_mlp32`: 91-sample tran MC + 50x100 DC MC)
  3. Closed post-R+C VACASK SPICE (`asap7_mlp64_pdn5` & `asap7_mlp32_pdn5`: random tran across TT/SS/FF)
"""
from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from sim.ekv import get_pdk
from sim.cuda_conv_sim import (
    CudaConvNet, CudaConvRunner, ConvSpec,
    set_bsim_lut, set_tclk_blend, set_layout_rc,
)
from run_sota_mnist import _make_anchor_pvt
from train_bsim_mlp_gpu import (
    BsimCornerTorch, BsimKclLayerFn, AnalogBsimMlp, BANK_MAP, LN20,
)


def check_gradients(device: torch.device) -> dict:
    """Finite-difference verification of exact IFT gradients in BsimKclLayerFn (with IR drop!)."""
    torch.manual_seed(0)
    b_bank = np.load(BANK_MAP["sky130"], allow_pickle=True)
    cm = BsimCornerTorch(b_bank, "sky130", "tt", 27.0, 1.65, device, l_syn_n_um=0.28, l_syn_p_um=0.35)

    B, Din, Dout = 4, 12, 5
    x = (torch.rand((B, Din), device=device) * 1.4 + 0.1).requires_grad_(True)
    W = ((torch.rand((Din, Dout), device=device) - 0.5) * 4.0).requires_grad_(True)
    mask = torch.ones((Din, Dout), device=device)
    bp = (torch.rand((Dout,), device=device) * 1.0 + 0.5).requires_grad_(True)
    bn = (torch.rand((Dout,), device=device) * 1.0 + 0.5).requires_grad_(True)
    vdd_e = (1.65 - torch.rand((B, Dout), device=device) * 0.12).requires_grad_(True)
    vss_e = (torch.rand((B, Dout), device=device) * 0.12).requires_grad_(True)
    vdd_i = torch.full((B, 1), 1.60, device=device)
    vss_i = torch.full((B, 1), 0.05, device=device)

    w_vo = torch.randn((B, Dout), device=device)
    w_ir = torch.randn((B, Dout), device=device) * 1e3
    w_df = torch.randn((B, Dout), device=device) * 1e2

    def loss_fn(x_, W_, bp_, bn_, ve_, vs_):
        vo, i_row, dF, _ = BsimKclLayerFn.apply(x_, W_, mask, bp_, bn_, ve_, vs_, vdd_i, vss_i, cm, 0.0)
        return (vo * w_vo + i_row * w_ir + dF * w_df).sum()

    L0 = loss_fn(x, W, bp, bn, vdd_e, vss_e)
    L0.backward()
    ana = {
        "x": x.grad.detach().clone(),
        "W": W.grad.detach().clone(),
        "bp": bp.grad.detach().clone(),
        "bn": bn.grad.detach().clone(),
        "vdd_eff": vdd_e.grad.detach().clone(),
        "vss_eff": vss_e.grad.detach().clone(),
    }

    eps = 2e-3
    results = {}
    for name, tensor in [("x", x), ("W", W), ("bp", bp), ("bn", bn), ("vdd_eff", vdd_e), ("vss_eff", vss_e)]:
        g_ana = ana[name]
        # Test 6 random entries per tensor
        flat_n = tensor.numel()
        idxs = np.linspace(0, flat_n - 1, min(6, flat_n), dtype=int)
        num_vals, ana_vals = [], []
        with torch.no_grad():
            for idx in idxs:
                orig = tensor.view(-1)[idx].item()
                tensor.view(-1)[idx] = orig + eps
                lp = float(loss_fn(x, W, bp, bn, vdd_e, vss_e).item())
                tensor.view(-1)[idx] = orig - eps
                lm = float(loss_fn(x, W, bp, bn, vdd_e, vss_e).item())
                tensor.view(-1)[idx] = orig
                num_vals.append((lp - lm) / (2.0 * eps))
                ana_vals.append(float(g_ana.view(-1)[idx].item()))
        nv = np.array(num_vals); av = np.array(ana_vals)
        cos = float(np.dot(nv, av) / (np.linalg.norm(nv) * np.linalg.norm(av) + 1e-18))
        rel = float(np.linalg.norm(nv - av) / (np.linalg.norm(nv) + 1e-12))
        results[name] = {"cosine": round(cos, 6), "rel_err": round(rel, 5)}
        print(f"  [GRADCHECK] {name:8s}: cosine={cos:.6f}, rel_err={rel:.5f}")
    return results


def load_ckpt_into_mlp_and_net(pdk: str, ck_path: str, vdd_eval: float, device: torch.device):
    ck = np.load(ck_path, allow_pickle=True)
    dims = [int(x) for x in ck["dims"]]
    tech = get_pdk(pdk, vdd_nom=vdd_eval)
    set_bsim_lut(BANK_MAP[pdk], sigma_sim_v=0.0, t_settle_mult=LN20)
    set_tclk_blend(0.0)
    specs = [ConvSpec(dims[1], 28, 28, stride=1), ConvSpec(dims[2], 1, 1, stride=1)]
    net = CudaConvNet.create(pdk, (1, 28, 28), specs, np.random.default_rng(1), tech=tech)
    net.active[:] = ck["active"]
    net.log_w[:] = ck["log_w"]
    net.log_l[:] = ck["log_l"]
    net.refresh_wire_parasitics()

    b_bank = np.load(BANK_MAP[pdk], allow_pickle=True)
    cm_tt = BsimCornerTorch(
        b_bank, pdk, "tt", 27.0, vdd_eval, device,
        l_syn_n_um=float(ck["l_syn_n_um"]), l_syn_p_um=float(ck["l_syn_p_um"]),
    )
    mlp = AnalogBsimMlp(dims, [0.10, 0.50], w_max=16.0 * cm_tt.wu, w_min_eff=0.8 * cm_tt.wu, pdk=pdk, vdd_nom=vdd_eval).to(device)
    mlp.to_device_masks(device)
    w_all = np.exp(net.log_w.astype(np.float64))
    with torch.no_grad():
        for li, d in enumerate(net.descs):
            sp = 2 * d.fan_in + 2
            im_p = float(w_all[d.inv_param_off]) / cm_tt.wp_inv0
            mlp.log_inv_mult[li] = float(np.log(max(0.1, im_p)))
            W_mat = np.zeros((d.fan_in, d.c_out), dtype=np.float32)
            M_mat = np.zeros((d.fan_in, d.c_out), dtype=np.float32)
            bp_v = np.zeros((d.c_out,), dtype=np.float32)
            bn_v = np.zeros((d.c_out,), dtype=np.float32)
            for co in range(d.c_out):
                base = d.xbar_param_off + co * sp
                for f in range(d.fan_in):
                    if net.active[base + 2 * f]:
                        W_mat[f, co] = float(w_all[base + 2 * f]); M_mat[f, co] = 1.0
                    elif net.active[base + 2 * f + 1]:
                        W_mat[f, co] = -float(w_all[base + 2 * f + 1]); M_mat[f, co] = 1.0
                bp_v[co] = float(w_all[base + 2 * d.fan_in]) if net.active[base + 2 * d.fan_in] else 0.01 * cm_tt.wu
                bn_v[co] = float(w_all[base + 2 * d.fan_in + 1]) if net.active[base + 2 * d.fan_in + 1] else 0.01 * cm_tt.wu
            mlp.W[li].copy_(torch.tensor(W_mat, device=device))
            mlp.masks[li].copy_(torch.tensor(M_mat, device=device))
            mlp.bp[li].copy_(torch.tensor(bp_v, device=device))
            mlp.bn[li].copy_(torch.tensor(bn_v, device=device))
    mlp.refresh_layout_rc(cm_tt)
    return net, mlp, b_bank, ck


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=== 1. BsimKclLayerFn Exact IFT + IR-Drop Gradient Check ===")
    grad_res = check_gradients(device)

    dm = np.load(REPO_ROOT / "data" / "mnist.npz")
    x_te = (dm["x_test"].reshape(-1, 784) / 255.0).astype(np.float32) if dm["x_test"].max() > 1.5 else dm["x_test"].reshape(-1, 784).astype(np.float32)
    y_te = dm["y_test"].astype(np.int64)
    n_eval = 250

    summary = {"gradcheck": grad_res, "models": {}}

    # Load SPICE references
    sky64_tran = json.loads((REPO_ROOT / "spice_verify/rc_tran_random_mc/sky130_mlp64/summary.json").read_text())
    sky_dc = json.loads((REPO_ROOT / "spice_verify/rc_pex_mc_50x100/final_50x100_signoff_summary.json").read_text())
    asap_tran = json.loads((REPO_ROOT / "spice_verify/asap7_rc_tran_random/summary.json").read_text())["results"]

    cases = [
        ("sky130_mlp64", "sky130", "/home/matt/transistor/results/runpod_wave19_mlp/w19_sky130_mlp64_ed05.npz", 1.65, True, [
            ("tt_27C", "tt", 27.0, 1.65, {
                "t95_ns": sky64_tran["tt_only"]["t95_ns"]["mean"],
                "e_pj": sky64_tran["tt_only"]["e_t95_pj"]["mean"],
                "p_dc_mw": sky_dc["sky130_mlp64"]["p_nom_mw"],
                "ir_mv": sky_dc["sky130_mlp64"]["by_corner"]["tt"]["ir_med"],
            }),
            ("ss_125C_095v", "ss", 125.0, 1.5675, {
                "t95_ns": sky64_tran["ss_worst"]["t95_ns"]["mean"],
                "e_pj": sky64_tran["ss_worst"]["e_t95_pj"]["mean"],
                "p_dc_mw": sky64_tran["ss_worst"]["p_avg_mw"]["mean"],
                "ir_mv": sky_dc["sky130_mlp64"]["by_corner"]["ss"]["ir_med"],
            }),
        ]),
        ("sky130_mlp32", "sky130", "/home/matt/transistor/results/runpod_wave19_mlp/w19_sky130_mlp32_ed05.npz", 1.65, True, [
            ("tt_27C", "tt", 27.0, 1.65, {
                "p_dc_mw": sky_dc["sky130_mlp32"]["p_nom_mw"],
                "ir_mv": sky_dc["sky130_mlp32"]["by_corner"]["tt"]["ir_med"],
            }),
        ]),
        ("asap7_mlp64_pdn5", "asap7", "/home/matt/transistor/results/runpod_wave19_mlp/w19_asap7_mlp64_ed05.npz", 0.70, False, [
            ("tt_0v70", "tt", 27.0, 0.70, {
                "t95_ns": asap_tran["asap7_mlp64_pdn5"]["tt_0v70"]["t95_mean_ns"],
                "e_pj": asap_tran["asap7_mlp64_pdn5"]["tt_0v70"]["e_t95_mean_pj"],
                "p_dc_mw": asap_tran["asap7_mlp64_pdn5"]["tt_0v70"]["p_avg_mean_mw"],
            }),
            ("ss_125C_0665v", "ss", 125.0, 0.665, {
                "t95_ns": asap_tran["asap7_mlp64_pdn5"]["ss_worst"]["t95_mean_ns"],
                "e_pj": asap_tran["asap7_mlp64_pdn5"]["ss_worst"]["e_t95_mean_pj"],
                "p_dc_mw": asap_tran["asap7_mlp64_pdn5"]["ss_worst"]["p_avg_mean_mw"],
            }),
            ("ff_m40C_0735v", "ff", -40.0, 0.735, {
                "t95_ns": asap_tran["asap7_mlp64_pdn5"]["ff_fast"]["t95_mean_ns"],
                "e_pj": asap_tran["asap7_mlp64_pdn5"]["ff_fast"]["e_t95_mean_pj"],
                "p_dc_mw": asap_tran["asap7_mlp64_pdn5"]["ff_fast"]["p_avg_mean_mw"],
            }),
        ]),
        ("asap7_mlp32_pdn5", "asap7", "/home/matt/transistor/results/runpod_wave19_mlp/w19_asap7_mlp32_ed05.npz", 0.70, False, [
            ("tt_0v70", "tt", 27.0, 0.70, {
                "t95_ns": asap_tran["asap7_mlp32_pdn5"]["tt_0v70"]["t95_mean_ns"],
                "e_pj": asap_tran["asap7_mlp32_pdn5"]["tt_0v70"]["e_t95_mean_pj"],
                "p_dc_mw": asap_tran["asap7_mlp32_pdn5"]["tt_0v70"]["p_avg_mean_mw"],
            }),
            ("ss_125C_0665v", "ss", 125.0, 0.665, {
                "t95_ns": asap_tran["asap7_mlp32_pdn5"]["ss_worst"]["t95_mean_ns"],
                "e_pj": asap_tran["asap7_mlp32_pdn5"]["ss_worst"]["e_t95_mean_pj"],
                "p_dc_mw": asap_tran["asap7_mlp32_pdn5"]["ss_worst"]["p_avg_mean_mw"],
            }),
        ]),
    ]

    print("\n=== 2. Head-to-Head Validation: Upgraded CUDA & PyTorch vs Closed Post-R+C+Cc SPICE ===")
    for mname, pdk, ck_path, vdd_nom, enable_ir, corners in cases:
        if not Path(ck_path).exists():
            continue
        net, mlp, b_bank, ck = load_ckpt_into_mlp_and_net(pdk, ck_path, vdd_nom, device)
        lp = net.apply_layout_parasitics(enable_ir=enable_ir)
        rn = CudaConvRunner(net)
        tech = get_pdk(pdk, vdd_nom=vdd_nom)
        print(f"\n--- {mname} ({lp.width_um:.1f}x{lp.height_um:.1f}um, {lp.area_mm2:.4f}mm2, IR={'ON' if enable_ir else 'OFF'}) ---")
        m_out = {}
        for ctag, proc, tc, vdd_c, ref in corners:
            # 1) Upgraded libcuda_conv.so
            cp = dataclasses.replace(_make_anchor_pvt(tech, 0.0, 0.0, tc, vdd_c / vdd_nom), corner_names=(proc,))
            o = rn.eval_batch(x_te[:n_eval], y_te[:n_eval], cp, pvt_seed=1, pvt_scale=0.0, use_wires=True, logit_scale=13.0)
            cu_d = float(o["delay_ns"][0])
            cu_e = float(o["energy_fJ"][0]) / 1e3
            cu_p = float(o["power_uW"][0]) / 1e3
            cu_ir = float(o["ir_drop_mv"])

            # 2) Upgraded PyTorch AnalogBsimMlp
            cm_c = BsimCornerTorch(
                b_bank, pdk, proc, tc, vdd_c, device,
                l_syn_n_um=float(ck["l_syn_n_um"]), l_syn_p_um=float(ck["l_syn_p_um"]),
            )
            with torch.no_grad():
                xb = torch.tensor(x_te[:n_eval] * vdd_c, device=device)
                vo, pt, dt, et, ir_v = mlp(xb, cm_c, noise_v=0.0, quantize_ste=False, use_layout_rc=True, use_ir_drop=enable_ir)
            pt_d = float(dt.item()) * 1e9
            pt_e = float(et.item()) * 1e12
            pt_p = float(pt.item()) * 1e3
            pt_ir = float(ir_v.item()) * 1e3

            def pct(v, r):
                return f"{(v - r) / r * 100.0:+.1f}%" if r and r > 0 else "n/a"

            line = f"  {ctag:14s} | "
            if "t95_ns" in ref:
                line += f"t95: SPICE={ref['t95_ns']:.3f} CUDA={cu_d:.3f}({pct(cu_d, ref['t95_ns'])}) PT={pt_d:.3f}({pct(pt_d, ref['t95_ns'])}) ns | "
            if "e_pj" in ref:
                line += f"E: SPICE={ref['e_pj']:.1f} CUDA={cu_e:.1f}({pct(cu_e, ref['e_pj'])}) PT={pt_e:.1f}({pct(pt_e, ref['e_pj'])}) pJ | "
            line += f"P: SPICE={ref['p_dc_mw']:.1f} CUDA={cu_p:.1f}({pct(cu_p, ref['p_dc_mw'])}) PT={pt_p:.1f}({pct(pt_p, ref['p_dc_mw'])}) mW"
            if "ir_mv" in ref:
                line += f" | IR: SPICE={ref['ir_mv']:.1f} CUDA={cu_ir:.1f}({pct(cu_ir, ref['ir_mv'])}) PT={pt_ir:.1f}({pct(pt_ir, ref['ir_mv'])}) mV"
            print(line)
            m_out[ctag] = {
                "spice_ref": ref,
                "cuda": {"t95_ns": round(cu_d, 4), "e_pj": round(cu_e, 2), "p_mw": round(cu_p, 2), "ir_mv": round(cu_ir, 1)},
                "pytorch": {"t95_ns": round(pt_d, 4), "e_pj": round(pt_e, 2), "p_mw": round(pt_p, 2), "ir_mv": round(pt_ir, 1)},
            }
        rn.close()
        summary["models"][mname] = m_out

    out_p = REPO_ROOT / "spice_verify" / "layout_rc_validation_summary.json"
    out_p.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved validation summary -> {out_p}")


if __name__ == "__main__":
    main()
