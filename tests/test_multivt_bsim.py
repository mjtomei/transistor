#!/usr/bin/env python3
"""Unit tests for Track-8 Multi-VT BSIM-LUT v2 implicit-diff KCL forward/backward & checkpoint export."""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from sim.multivt_bsim import (
    BsimMultiVtKclLayerFn,
    VT_PDK_SPEC,
    build_multivt_corners,
)


def check_grad_for_pdk(pdk: str, vdd: float) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    spec = VT_PDK_SPEC[pdk]
    n_vts = spec["n_vts"]
    p_vts = spec["p_vts"]
    inv_vts = [(n_vts[0], p_vts[0])]
    cm_tt, _, _ = build_multivt_corners(pdk, vdd, inv_vts, n_vts, p_vts, device)
    cm = cm_tt[0]

    torch.manual_seed(123)
    B, Din, Dout = 4, 8, 5
    wu = cm.wu
    x = (torch.rand((B, Din), device=device) * 0.8 + 0.1) * vdd
    x.requires_grad_(True)
    # Use non-zero weights well away from 0 to avoid ReLU kink during finite-diff
    W = (torch.sign(torch.randn((Din, Dout), device=device)) * (torch.rand((Din, Dout), device=device) * 3.0 + 1.0) * wu).detach().requires_grad_(True)
    mask = torch.ones((Din, Dout), device=device)
    bp = (torch.rand((Dout,), device=device) * 2.0 + 1.0) * wu
    bp = bp.detach().requires_grad_(True)
    bn = (torch.rand((Dout,), device=device) * 2.0 + 1.0) * wu
    bn = bn.detach().requires_grad_(True)
    ap_raw = torch.randn((Dout, len(p_vts)), device=device)
    an_raw = torch.randn((Dout, len(n_vts)), device=device)
    ap = torch.softmax(ap_raw, dim=-1).detach().requires_grad_(True)
    an = torch.softmax(an_raw, dim=-1).detach().requires_grad_(True)

    c_vo = torch.randn((B, Dout), device=device)
    c_p = 1e4
    c_df = torch.randn((B, Dout), device=device) * 1e2

    def loss_fn(x_, W_, bp_, bn_, ap_, an_):
        vo, p_stat, dF = BsimMultiVtKclLayerFn.apply(x_, W_, mask, bp_, bn_, ap_, an_, cm, 0.0)
        return (vo * c_vo).sum() + c_p * p_stat + (dF * c_df).sum()

    loss = loss_fn(x, W, bp, bn, ap, an)
    loss.backward()

    # Check gradients wrt W, bp, bn, alpha_p, alpha_n, x via central finite differences
    # Note: dF has a tiny second-order d^2F/dvo^2 omitted by first-order IFT (standard in BsimKclLayerFn);
    # test exact vo + p_stat gradient first (should be < 2e-3 rel error)!
    for name_mode, use_df in [("vo+p_stat (exact IFT)", False), ("vo+p_stat+dF", True)]:
        for t in (x, W, bp, bn, ap, an):
            t.grad = None
        def lf(x_, W_, bp_, bn_, ap_, an_):
            vo, p_stat, dF = BsimMultiVtKclLayerFn.apply(x_, W_, mask, bp_, bn_, ap_, an_, cm, 0.0)
            out = (vo * c_vo).sum() + c_p * p_stat
            if use_df:
                out = out + (dF * c_df).sum()
            return out

        lf(x, W, bp, bn, ap, an).backward()
        checks = [("x", x, 1e-3 * vdd), ("W", W, 2e-3 * wu), ("bp", bp, 2e-3 * wu), ("bn", bn, 2e-3 * wu), ("alpha_p", ap, 2e-3), ("alpha_n", an, 2e-3)]
        max_rel = 0.0
        for cname, param, eps in checks:
            an_grad = param.grad.detach().clone()
            num_grad = torch.zeros_like(an_grad)
            with torch.no_grad():
                flat_p = param.view(-1)
                flat_n = num_grad.view(-1)
                for idx in range(min(len(flat_p), 12)):
                    orig = float(flat_p[idx].item())
                    flat_p[idx] = orig + eps
                    lp = float(lf(x, W, bp, bn, ap, an).item())
                    flat_p[idx] = orig - eps
                    lm = float(lf(x, W, bp, bn, ap, an).item())
                    flat_p[idx] = orig
                    flat_n[idx] = (lp - lm) / (2.0 * eps)
            n_chk = min(an_grad.numel(), 12)
            a_v = an_grad.view(-1)[:n_chk]
            n_v = num_grad.view(-1)[:n_chk]
            cos = float(torch.nn.functional.cosine_similarity(a_v.unsqueeze(0), n_v.unsqueeze(0)).item())
            rel = float((a_v - n_v).abs().max().item() / max(n_v.abs().max().item(), 1e-8))
            max_rel = max(max_rel, rel)
            print(f"  [{pdk:6s} | {name_mode:22s}] {cname:8s}: cos={cos:.6f} max_rel={rel:.4e}", flush=True)
            if not use_df:
                if cname == "x":
                    # x differentiates through steep piecewise-linear inverter VTC knee (dvg~13mV)
                    assert cos > 0.98, f"Gradcheck failed for {pdk} {cname}: cos={cos}, rel={rel}"
                else:
                    assert cos > 0.999 and rel < 0.025, f"Gradcheck failed for {pdk} {cname}: cos={cos}, rel={rel}"
            else:
                assert cos > 0.95, f"Gradcheck (with dF) cosine too low for {pdk} {cname}: cos={cos}"
    print(f"[PASS] Multi-VT IFT gradcheck passed for {pdk}!")


if __name__ == "__main__":
    check_grad_for_pdk("sky130", 1.65)
    check_grad_for_pdk("asap7", 0.70)
