#!/usr/bin/env python3
"""Close Simulation Gap (3): Full 45-corner deterministic +/-3-sigma foundry sign-off
on all 5 new Wave 15 EDP / low-Vdd trunks across ASAP7, PTM65, and SKY130."""
from __future__ import annotations

import json
import time
from pathlib import Path
import numpy as np

from sim.cuda_conv_sim import CudaConvNet, CudaConvRunner
from sim.ekv import get_pdk
from tasks.mnist import load_mnist
from run_sota_mnist import ARCH_ZOO, _make_anchor_pvt


TRUNKS = [
    ("lv_asap7_lenet16_96_v055_we", "results/low_vdd/lv_asap7_lenet16_96_v055_we.npz"),
    ("lv_asap7_lenet16_64_v048_we", "results/low_vdd/lv_asap7_lenet16_64_v048_we.npz"),
    ("edp_ptm65_lenet16_64_v115",   "results/runpod_wave15_edp/edp_ptm65_lenet16_64_v115.npz"),
    ("edp_ptm65_boost1_k3_v115",    "results/runpod_wave15_edp/edp_ptm65_boost1_k3_v115.npz"),
    ("edp_sky130_lenet16_64_v165",  "results/low_vdd/edp_sky130_lenet16_64_v165.npz"),
]


def main() -> None:
    ds = load_mnist(28)
    x_te, y_te = ds.x_test[:1000], ds.y_test[:1000]
    corners = []
    for p_name, sn, sp in [("TT", 0.0, 0.0), ("FF", -3.0, -3.0), ("SS", 3.0, 3.0), ("FS", -3.0, 3.0), ("SF", 3.0, -3.0)]:
        for temp in (-20.0, 27.0, 100.0):
            for vmul in (0.90, 1.00, 1.10):
                corners.append((f"{p_name}@{int(temp)}C@{vmul:.2f}Vdd", sn, sp, temp, vmul))

    out = {}
    for idx, (name, path) in enumerate(TRUNKS):
        t0 = time.perf_counter()
        ck = np.load(path, allow_pickle=True)
        pdk, arch, vdd = str(ck["pdk"]), str(ck["arch"]), float(ck["vdd_nom"])
        tech = get_pdk(pdk, vdd_nom=vdd)
        net = CudaConvNet.create(arch, (1, 28, 28), ARCH_ZOO[arch], np.random.default_rng(0), tech=tech)
        net.active[:] = ck["active"]; net.log_w[:] = ck["log_w"]; net.log_l[:] = ck["log_l"]
        net.refresh_wire_parasitics()
        runner = CudaConvRunner(net)
        n_l = len(net.descs)

        V45 = np.empty((45, 1000, 10), dtype=np.float32)
        c_list = []
        for ci, (cname, sn, sp, temp, vmul) in enumerate(corners):
            pvt_c = _make_anchor_pvt(tech, sn, sp, temp, vmul)
            pseed = 555001 + ci * 97 + idx * 131
            for s0 in range(0, 1000, 500):
                V45[ci, s0:s0+500] = runner.extract_layer_features(n_l, x_te[s0:s0+500], pvt_c, pvt_seed=pseed, pvt_scale=1.0, use_wires=True)[0] / np.float32(vdd * vmul)
            acc = 100.0 * float(np.mean(np.argmax(V45[ci], axis=1) == y_te))
            c_list.append({"corner": cname, "acc": acc})
        runner.close()

        accs = [c["acc"] for c in c_list]
        sym_accs = [c["acc"] for c in c_list if c["corner"].startswith(("TT", "FF", "SS"))]
        wi = int(np.argmin(accs))
        out[name] = {
            "pdk": pdk, "arch": arch, "vdd": vdd,
            "c45_mean": float(np.mean(accs)), "c45_worst": accs[wi], "c45_worst_name": c_list[wi]["corner"],
            "sym27_mean": float(np.mean(sym_accs)), "sym27_worst": float(min(sym_accs)),
            "n_ge_90": sum(1 for a in accs if a >= 90.0), "n_ge_95": sum(1 for a in accs if a >= 95.0),
            "corners": c_list,
        }
        np.savez_compressed(f"results/v45_{name}.npz", V_45=V45.astype(np.float16))
        print(
            f"[45C] {name:28s} ({pdk}@{vdd:.2f}V) | 45C Mean={np.mean(accs):.2f}% Worst={accs[wi]:.2f}% ({c_list[wi]['corner']}) | "
            f"Sym27 Worst={min(sym_accs):.2f}% | >=90%:{out[name]['n_ge_90']}/45 >=95%:{out[name]['n_ge_95']}/45 ({time.perf_counter()-t0:.0f}s)",
            flush=True,
        )

    Path("results/wave15_45c_signoff.json").write_text(json.dumps(out, indent=2))
    print("[SAVED] results/wave15_45c_signoff.json", flush=True)


if __name__ == "__main__":
    main()
