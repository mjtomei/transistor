#!/usr/bin/env python3
"""Evaluate Track-1 parasitic-aware checkpoints and Track-2 folded SKY130 geometry predictions.

1. Predicts `w19_sky130_mlp64_ed05` and `t1_sky130_mlp64_rcir_k10` under both:
   - `layout_style="standard"` (build_sky130_mlp_fullchip.py, 6.37 mm^2)
   - `layout_style="folded"`   (Track-2 build_sky130_mlp_folded.py --fold-banks 1, 1.617 mm^2)
2. Compares `w19_asap7_mlp64_ed05` vs `t1_asap7_mlp64_rcir` in ASAP7 pdn5 RC+IR simulation.
"""
from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from sim.cuda_conv_sim import (
    ConvSpec,
    CudaConvNet,
    CudaConvRunner,
    set_bsim_lut,
    set_layout_rc,
    set_tclk_blend,
)
from sim.ekv import get_pdk
from tasks.mnist import load_mnist
from run_sota_mnist import _make_anchor_pvt
from train_bsim_mlp_gpu import AnalogBsimMlp, BANK_MAP, BsimCornerTorch, LN20


def load_ckpt_as_net_and_mlp(
    ckpt_path: str,
    pdk: str,
    device: torch.device,
    layout_style: str = "standard",
):
    ck = np.load(ckpt_path, allow_pickle=True)
    vdd = float(ck["vdd_nom"])
    dims = [int(x) for x in ck["dims"]]
    l_syn_n = float(ck["l_syn_n_um"]) if "l_syn_n_um" in ck else None
    l_syn_p = float(ck["l_syn_p_um"]) if "l_syn_p_um" in ck else None

    tech = get_pdk(pdk, vdd_nom=vdd)
    specs = [ConvSpec(dims[1], 28, 28, stride=1)] + [
        ConvSpec(dims[i + 1], 1, 1, stride=1) for i in range(1, len(dims) - 1)
    ]
    net = CudaConvNet.create(Path(ckpt_path).stem, (1, 28, 28), specs, np.random.default_rng(1), tech=tech)
    net.active[:] = ck["active"]
    net.log_w[:] = ck["log_w"]
    net.log_l[:] = ck["log_l"]
    net.refresh_wire_parasitics()
    lp = net.apply_layout_parasitics(enable_ir=True, layout_style=layout_style)

    bank = np.load(BANK_MAP[pdk], allow_pickle=True)
    cm_tt = BsimCornerTorch(bank, pdk, "tt", 27.0, vdd, device, l_syn_n_um=l_syn_n, l_syn_p_um=l_syn_p)

    mlp = AnalogBsimMlp(
        dims, [0.12] * (len(dims) - 1), w_max=16.0 * cm_tt.wu, w_min_eff=0.8 * cm_tt.wu,
        pdk=pdk, vdd_nom=vdd, seed=1, layout_style=layout_style,
    ).to(device)
    mlp.to_device_masks(device)
    w_eff = np.exp(net.log_w.astype(np.float64))
    with torch.no_grad():
        for li, d in enumerate(net.descs):
            sp = 2 * d.fan_in + 2
            im = float(w_eff[d.inv_param_off]) / cm_tt.wp_inv0
            mlp.log_inv_mult[li] = float(np.log(max(0.25, im)))
            W_np = np.zeros((d.fan_in, d.c_out), dtype=np.float32)
            M_np = np.zeros((d.fan_in, d.c_out), dtype=np.float32)
            bp_np = np.zeros((d.c_out,), dtype=np.float32)
            bn_np = np.zeros((d.c_out,), dtype=np.float32)
            for co in range(d.c_out):
                b = d.xbar_param_off + co * sp
                act = net.active[b : b + 2 * d.fan_in]
                ws = w_eff[b : b + 2 * d.fan_in]
                wp = ws[0::2] * act[0::2]
                wn = ws[1::2] * act[1::2]
                W_np[:, co] = (wp - wn).astype(np.float32)
                M_np[:, co] = ((act[0::2] > 0) | (act[1::2] > 0)).astype(np.float32)
                bp_np[co] = float(w_eff[b + 2 * d.fan_in]) if net.active[b + 2 * d.fan_in] else 0.0
                bn_np[co] = float(w_eff[b + 2 * d.fan_in + 1]) if net.active[b + 2 * d.fan_in + 1] else 0.0
            mlp.W[li].copy_(torch.tensor(W_np, device=device))
            mlp.masks[li].copy_(torch.tensor(M_np, device=device))
            mlp.bp[li].copy_(torch.tensor(bp_np, device=device))
            mlp.bn[li].copy_(torch.tensor(bn_np, device=device))
    mlp.refresh_layout_rc(cm_tt)
    return net, mlp, lp, bank, vdd, dims, l_syn_n, l_syn_p


def eval_ckpt_corners(
    ckpt_path: str,
    pdk: str,
    layout_style: str,
    corners: list[tuple[str, str, float, float]],
    x_test: np.ndarray,
    y_test: np.ndarray,
    device: torch.device,
) -> dict:
    set_bsim_lut(BANK_MAP[pdk], sigma_sim_v=0.0, t_settle_mult=LN20)
    set_tclk_blend(0.0)
    net, mlp, lp, bank, vdd, dims, l_syn_n, l_syn_p = load_ckpt_as_net_and_mlp(
        ckpt_path, pdk, device, layout_style=layout_style
    )
    rn = CudaConvRunner(net)
    tech = get_pdk(pdk, vdd_nom=vdd)
    X_te_1k = torch.tensor((x_test[:1000] * vdd).astype(np.float32), device=device)
    y_te_1k = torch.tensor(y_test[:1000].astype(np.int64), device=device)

    die_h_um = lp.height_um + (2.0 * (40.0 + 2.0) if pdk == "sky130" else 0.0)
    res = {
        "ckpt": Path(ckpt_path).name,
        "pdk": pdk,
        "layout_style": layout_style,
        "n_physical_mosfets": int(net.n_physical_mosfets),
        "geometry": {
            "core_width_um": round(lp.width_um, 1),
            "core_height_um": round(lp.height_um, 1),
            "die_height_um": round(die_h_um, 1),
            "die_area_mm2": round(lp.width_um * die_h_um * 1e-6, 4),
            "n_pwr_trunks": int(lp.n_pwr_trunks),
            "n_sig_cols": [int(l.n_sig_cols) for l in lp.layers],
            "l0_c_inv_fF": round(lp.layers[0].c_inv_wire_f * 1e15, 1),
            "l0_c_rail_fF": round(lp.layers[0].c_rail_f * 1e15, 1),
            "l0_c_bridge_fF": round(lp.layers[0].c_bridge_f * 1e15, 1),
            "l0_c_out_fF": round(lp.layers[0].c_out_wire_f * 1e15, 1),
            "l0_r_rail_elmore_ohm": round(lp.layers[0].r_out_elmore_ohm, 1),
            "l0_r_bridge_ohm": round(lp.layers[0].r_bridge_ohm, 1),
            "pdn_r_vdd_max_ohm": round(lp.r_vdd_chip_max, 3),
            "pdn_r_vss_max_ohm": round(lp.r_vss_chip_max, 3),
        },
        "corners": {},
    }

    for tag, proc, tc, vm in corners:
        cm = BsimCornerTorch(bank, pdk, proc, tc, vdd * vm, device, l_syn_n_um=l_syn_n, l_syn_p_um=l_syn_p)
        with torch.no_grad():
            vo, pt, dt, et, ir = mlp(
                X_te_1k * vm, cm, noise_v=0.0, quantize_ste=False,
                use_layout_rc=True, use_ir_drop=True,
            )
            acc_pt = float((vo.argmax(dim=1) == y_te_1k).float().mean().item()) * 100.0
        # Full 10k CUDA eval
        cp = dataclasses.replace(_make_anchor_pvt(tech, 0.0, 0.0, tc, vm), corner_names=(proc,))
        ch = cd = ce = cpw = cir = 0.0
        for s0 in range(0, 10000, 1000):
            o = rn.eval_batch(x_test[s0 : s0 + 1000], y_test[s0 : s0 + 1000], cp, pvt_seed=1, pvt_scale=0.0, use_wires=True, logit_scale=13.0)
            ch += float(o["acc"][0]) * 1000
            cd += float(o["delay_ns"][0])
            ce += float(o["energy_fJ"][0]) / 1e3
            cpw += float(o["power_uW"][0]) / 1e3
            cir += float(o["ir_drop_mv"])
        pt_e_pj = float(et) * 1e12
        pt_d_ns = float(dt) * 1e9
        cu_e_pj = ce / 10.0
        cu_d_ns = cd / 10.0
        res["corners"][tag] = {
            "pytorch_1k": {
                "acc_pct": round(acc_pt, 2),
                "power_mW": round(float(pt) * 1e3, 2),
                "delay_ns": round(pt_d_ns, 3),
                "energy_pJ": round(pt_e_pj, 2),
                "edp_fJ_s": round((pt_e_pj * 1e-3) * pt_d_ns * 1e-3, 6),
                "ir_max_mV": round(float(ir) * 1e3, 1),
            },
            "cuda_10k": {
                "acc_pct": round(ch / 100.0, 2),
                "power_mW": round(cpw / 10.0, 2),
                "delay_ns": round(cu_d_ns, 3),
                "energy_pJ": round(cu_e_pj, 2),
                "edp_fJ_s": round((cu_e_pj * 1e-3) * cu_d_ns * 1e-3, 6),
                "ir_max_mV": round(cir / 10.0, 1),
            },
        }
    rn.close()
    set_layout_rc(enabled=False, pdn_ir_enabled=False)
    return res


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = load_mnist(28)

    # 1. SKY130 standard vs Track-2 folded geometry predictions
    sky_corners = [
        ("tt_27C", "tt", 27.0, 1.00),
        ("ss_125C_095v", "ss", 125.0, 0.95),
        ("sf_125C_090v", "sf", 125.0, 0.90),
    ]
    sky_ckpts = [
        ("baseline_w19", "/home/matt/transistor/results/runpod_wave19_mlp/w19_sky130_mlp64_ed05.npz"),
    ]
    k10_ckpt = REPO_ROOT / "results" / "t1_sky130_mlp64_rcir_k10.npz"
    if k10_ckpt.exists():
        sky_ckpts.append(("t1_retrained_k10", str(k10_ckpt)))

    folded_out = {"sky130_predictions": {}}
    print("\n=== SKY130 Standard vs Track-2 Folded (COL_W=7.5um, center-fed) Predictions ===")
    for label, path in sky_ckpts:
        for style in ("standard", "folded"):
            key = f"{label}__{style}"
            r = eval_ckpt_corners(path, "sky130", style, sky_corners, ds.x_test, ds.y_test, device)
            folded_out["sky130_predictions"][key] = r
            g = r["geometry"]
            tt_pt = r["corners"]["tt_27C"]["pytorch_1k"]
            ss_pt = r["corners"]["ss_125C_095v"]["pytorch_1k"]
            tt_cu = r["corners"]["tt_27C"]["cuda_10k"]
            print(
                f"  {key:28s} | die={g['core_width_um']:.0f}x{g['die_height_um']:.0f}um ({g['die_area_mm2']:.3f}mm2, {g['n_pwr_trunks']} trunks) "
                f"| C_inv={g['l0_c_inv_fF']:.0f}fF C_out={g['l0_c_out_fF']:.0f}fF | "
                f"PT TT: {tt_pt['delay_ns']:.2f}ns {tt_pt['energy_pJ']:.1f}pJ {tt_pt['power_mW']:.1f}mW IR={tt_pt['ir_max_mV']:.1f}mV EDP={tt_pt['edp_fJ_s']:.5f}fJ*s | "
                f"SS95: {ss_pt['delay_ns']:.2f}ns | CUDA 10k TT={tt_cu['acc_pct']:.2f}%"
            )

    (REPO_ROOT / "spice_verify" / "t1_folded_prediction.json").write_text(json.dumps(folded_out, indent=2))

    # 2. ASAP7 baseline vs Track-1 retrained (if checkpoint exists)
    asap_ckpt = REPO_ROOT / "results" / "t1_asap7_mlp64_rcir.npz"
    if asap_ckpt.exists():
        asap_corners = [
            ("tt_27C", "tt", 27.0, 1.00),
            ("ss_125C_090v", "ss", 125.0, 0.90),
            ("ff_m40C_110v", "ff", -40.0, 1.10),
            ("fs_m40C_090v", "fs", -40.0, 0.90),
            ("sf_125C_090v", "sf", 125.0, 0.90),
        ]
        asap_out = {}
        print("\n=== ASAP7 7nm pdn5 Baseline vs Track-1 Parasitic-Aware Retrain ===")
        for label, path in [
            ("baseline_w19", "/home/matt/transistor/results/runpod_wave19_mlp/w19_asap7_mlp64_ed05.npz"),
            ("t1_retrained", str(asap_ckpt)),
        ]:
            r = eval_ckpt_corners(path, "asap7", "standard", asap_corners, ds.x_test, ds.y_test, device)
            asap_out[label] = r
            tt_pt = r["corners"]["tt_27C"]["pytorch_1k"]
            ss_pt = r["corners"]["ss_125C_090v"]["pytorch_1k"]
            tt_cu = r["corners"]["tt_27C"]["cuda_10k"]
            ss_cu = r["corners"]["ss_125C_090v"]["cuda_10k"]
            print(
                f"  {label:16s} ({r['n_physical_mosfets']:,} FETs) | "
                f"PT TT: {tt_pt['delay_ns']:.3f}ns {tt_pt['energy_pJ']:.2f}pJ {tt_pt['power_mW']:.2f}mW IR={tt_pt['ir_max_mV']:.1f}mV | "
                f"SS: {ss_pt['delay_ns']:.3f}ns | CUDA 10k: TT={tt_cu['acc_pct']:.2f}% SS={ss_cu['acc_pct']:.2f}% ({tt_cu['delay_ns']:.3f}ns {tt_cu['energy_pJ']:.2f}pJ)"
            )
        (REPO_ROOT / "spice_verify" / "t1_asap7_comparison.json").write_text(json.dumps(asap_out, indent=2))


if __name__ == "__main__":
    main()
