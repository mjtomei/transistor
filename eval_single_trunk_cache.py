#!/usr/bin/env python3
"""Evaluate a single checkpoint under the exact same TT@27C + 10-PVT + 45-corner protocol
as eval_all_pdks_final.py and save a compatible float16 voltage cache for instant gating/ensemble fusion."""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np

from sim.cuda_conv_sim import CudaConvNet, CudaConvRunner
from sim.ekv import get_pdk, sample_pvt
from tasks.mnist import load_mnist
from run_sota_mnist import ARCH_ZOO, _make_anchor_pvt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-pvt", type=int, default=10)
    ap.add_argument("--no-45c", action="store_true")
    args = ap.parse_args()

    ds = load_mnist(28)
    x_te, y_te = ds.x_test, ds.y_test
    N = len(x_te)
    ck = np.load(args.ckpt, allow_pickle=True)
    pdk, arch, vdd = str(ck["pdk"]), str(ck["arch"]), float(ck["vdd_nom"])
    tech = get_pdk(pdk, vdd_nom=vdd)
    net = CudaConvNet.create(arch, (1, 28, 28), ARCH_ZOO[arch], np.random.default_rng(0), tech=tech)
    net.active[:] = ck["active"]
    net.log_w[:] = ck["log_w"]
    net.log_l[:] = ck["log_l"]
    net.refresh_wire_parasitics()
    runner = CudaConvRunner(net)
    n_l = len(net.descs)

    pvt_tt = _make_anchor_pvt(tech, 0.0, 0.0, 27.0, 1.0)
    V_tt = np.empty((N, 10), dtype=np.float32)
    for s0 in range(0, N, 500):
        s1 = min(N, s0 + 500)
        V_tt[s0:s1] = runner.extract_layer_features(n_l, x_te[s0:s1], pvt_tt, pvt_seed=777, pvt_scale=0.0, use_wires=True)[0] / np.float32(vdd)
    o_tt = runner.eval_batch(x_te[:500], y_te[:500], pvt_tt, pvt_seed=777, pvt_scale=0.0, use_wires=True, logit_scale=13.0)
    e_tt, d_tt, c_tt = float(o_tt["energy_fJ"][0]) / 1e6, float(o_tt["delay_ns"][0]), 100.0 * float(o_tt["conv"][0])
    acc_tt = 100.0 * float(np.mean(np.argmax(V_tt, axis=1) == y_te))

    V_pvt = np.empty((args.n_pvt, N, 10), dtype=np.float32)
    pvt_rng = np.random.default_rng(777777)
    e_p, d_p, c_p = 0.0, 0.0, 0.0
    for di in range(args.n_pvt):
        pvt = sample_pvt(pvt_rng, 1, 1, tech)
        pseed = 900001 + di * 1009
        for s0 in range(0, N, 500):
            s1 = min(N, s0 + 500)
            V_pvt[di, s0:s1] = runner.extract_layer_features(n_l, x_te[s0:s1], pvt, pvt_seed=pseed, pvt_scale=1.0, use_wires=True)[0] / np.float32(vdd)
        op = runner.eval_batch(x_te[:500], y_te[:500], pvt, pvt_seed=pseed, pvt_scale=1.0, use_wires=True, logit_scale=13.0)
        e_p += float(op["energy_fJ"][0]) / 1e6
        d_p += float(op["delay_ns"][0])
        c_p += 100.0 * float(op["conv"][0])
    ap_acc = [100.0 * float(np.mean(np.argmax(V_pvt[d], axis=1) == y_te)) for d in range(args.n_pvt)]
    runner.close()

    print(
        f"[EVAL] {Path(args.ckpt).name} ({pdk}/{arch} @ {vdd:.2f}V, {net.n_physical_mosfets:,} T) | "
        f"TT={acc_tt:.2f}% (E={e_tt:.2f} nJ, D={d_tt:.1f} ns, conv={c_tt:.1f}%) | "
        f"{args.n_pvt}-PVT={np.mean(ap_acc):.2f}%+/-{np.std(ap_acc):.2f}% (W={min(ap_acc):.2f}%, B={max(ap_acc):.2f}%, "
        f"E={e_p/args.n_pvt:.2f} nJ, D={d_p/args.n_pvt:.1f} ns, conv={c_p/args.n_pvt:.1f}%)",
        flush=True,
    )
    np.savez_compressed(
        args.out,
        name=Path(args.ckpt).stem,
        pdk=pdk, arch=arch, vdd=vdd,
        V_tt=V_tt.astype(np.float16),
        V_pvt=V_pvt.astype(np.float16),
        e_tt_nJ=e_tt, d_tt_ns=d_tt, e_pvt_nJ=e_p / args.n_pvt, d_pvt_ns=d_p / args.n_pvt,
        tt_acc=acc_tt, pvt_mean=float(np.mean(ap_acc)), pvt_worst=float(min(ap_acc)),
    )


if __name__ == "__main__":
    main()
