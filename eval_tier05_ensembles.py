#!/usr/bin/env python3
"""Evaluate Standard Passive Charge-Sharing Ensembles, Spatial Shift Ensembles
(5-pass cardinal, 9-pass 3x3, and margin-gated Recurrent Shift-Cascades), and
Temporal Noise-Averaging on the First-Batch Tier-0.5 Analog MLPs across 10k x 20-PVT MC!
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tasks.mnist import load_mnist
from sim.ekv import get_pdk, sample_pvt
from sim.cuda_conv_sim import CudaConvNet, CudaConvRunner, ConvSpec, set_bsim_lut, set_tclk_blend

BANK_MAP = {
    "asap7":  "sim/bsim_luts/bsim_lut_v2_bank_asap7_rvt.npz",
    "ptm65":  "sim/bsim_luts/bsim_lut_v2_bank_ptm65.npz",
    "sky130": "sim/bsim_luts/bsim_lut_v2_bank_sky130_lvt.npz",
}
LN20 = float(np.log(20.0))


def shift_images_28x28(x: np.ndarray, dy: int, dx: int) -> np.ndarray:
    if dy == 0 and dx == 0:
        return x
    imgs = x.reshape(-1, 28, 28)
    out = np.zeros_like(imgs)
    y_src_lo = max(0, -dy); y_src_hi = min(28, 28 - dy)
    y_dst_lo = max(0, dy);  y_dst_hi = min(28, 28 + dy)
    x_src_lo = max(0, -dx); x_src_hi = min(28, 28 - dx)
    x_dst_lo = max(0, dx);  x_dst_hi = min(28, 28 + dx)
    out[:, y_dst_lo:y_dst_hi, x_dst_lo:x_dst_hi] = imgs[:, y_src_lo:y_src_hi, x_src_lo:x_src_hi]
    return out.reshape(-1, 784)


def load_mlp(ckpt_path: str):
    ck = np.load(ckpt_path, allow_pickle=True)
    pdk = str(ck["pdk"])
    vdd = float(ck["vdd_nom"])
    dims = [int(x) for x in ck["dims"]]
    tech = get_pdk(pdk, vdd_nom=vdd)
    specs = [ConvSpec(dims[1], 28, 28, stride=1)] + [
        ConvSpec(dims[i + 1], 1, 1, stride=1) for i in range(1, len(dims) - 1)
    ]
    net = CudaConvNet.create(Path(ckpt_path).stem, (1, 28, 28), specs, np.random.default_rng(1), tech=tech)
    net.active[:] = ck["active"]
    net.log_w[:] = ck["log_w"]
    net.log_l[:] = ck["log_l"]
    net.refresh_wire_parasitics()
    return net, pdk, vdd


def eval_voltages_pvt(net: CudaConvNet, x: np.ndarray, pvt, pvt_seed: int = 99999) -> tuple[np.ndarray, float, float]:
    """Return (V_out[K, N, 10] in Volts, mean energy_pJ, mean delay_ns) across all K PVT corners."""
    rn = CudaConvRunner(net)
    K = pvt.n_corners
    N = len(x)
    v_all = np.empty((K, N, 10), dtype=np.float32)
    e_sum = 0.0
    d_sum = 0.0
    n_chunks = 0
    for s0 in range(0, N, 1000):
        s1 = min(N, s0 + 1000)
        xb = x[s0:s1]
        feats = rn.extract_layer_features(len(net.descs), xb, pvt, pvt_seed=pvt_seed, pvt_scale=1.0, use_wires=True)
        # feats shape: (K, B, 10) normalized by Vdd -> multiply by corner Vdd!
        v_all[:, s0:s1, :] = feats * pvt.vdd[:, None, None].astype(np.float32)
        o = rn.eval_batch(xb, np.zeros(len(xb), dtype=np.int32), pvt, pvt_seed=pvt_seed, pvt_scale=1.0, use_wires=True, logit_scale=13.0)
        e_sum += float(np.mean(o["energy_fJ"])) / 1e3
        d_sum += float(np.mean(o["delay_ns"]))
        n_chunks += 1
    rn.close()
    return v_all, e_sum / n_chunks, d_sum / n_chunks


def acc_stats(v_kn10: np.ndarray, y: np.ndarray) -> dict:
    preds = v_kn10.argmax(axis=2)  # (K, N)
    accs = (preds == y[None, :]).mean(axis=1) * 100.0
    return {
        "mean": float(np.mean(accs)),
        "p05": float(np.percentile(accs, 5)),
        "worst": float(np.min(accs)),
        "std": float(np.std(accs)),
    }


def margins_kn(v_kn10: np.ndarray, vdd_k: np.ndarray) -> np.ndarray:
    part = np.partition(v_kn10, -2, axis=2)
    return (part[:, :, -1] - part[:, :, -2]) / vdd_k[:, None]


def run_pdk_study(pdk: str, vdd: float, ssim_mv: float, ckpt_dir: Path, tags: list[str], x_test: np.ndarray, y_test: np.ndarray, n_corners: int = 20) -> dict:
    avail = [t for t in tags if (ckpt_dir / f"{t}.npz").exists()]
    if not avail:
        return {}
    print(f"\n==================== [{pdk.upper()} @ {vdd:.2f}V | {len(avail)} trunks | 10k x {n_corners}-PVT MC] ====================", flush=True)
    set_bsim_lut(BANK_MAP[pdk], sigma_sim_v=ssim_mv * 1e-3, t_settle_mult=LN20)
    set_tclk_blend(0.0)
    tech = get_pdk(pdk, vdd_nom=vdd)
    rng = np.random.default_rng(99999)
    pvt = sample_pvt(rng, n_corners, 1, tech=tech)

    v_nom = {}
    meta = {}
    for t in avail:
        net, _, _ = load_mlp(str(ckpt_dir / f"{t}.npz"))
        v, epj, dns = eval_voltages_pvt(net, x_test, pvt, pvt_seed=99999)
        st = acc_stats(v, y_test)
        v_nom[t] = v
        meta[t] = {"fets": int(net.n_physical_mosfets), "e_pJ": epj, "d_ns": dns, **st}
        print(f"  [SINGLE] {t:30s} | {net.n_physical_mosfets:6,d} FETs | Mean={st['mean']:5.2f}% P05={st['p05']:5.2f}% W={st['worst']:5.2f}% (sd={st['std']:.2f}%) | E={epj/1e3:.3f}nJ D={dns:.2f}ns", flush=True)

    out = {"single": meta, "std_ensemble": {}, "shift_ensemble": {}, "combined": {}}

    # 1) Standard Passive 1:1 / 1:1:1 / 1:1:1:1 Charge-Sharing Ensembles!
    # Pick best subsets by accuracy & diversity
    by_acc = sorted(avail, key=lambda t: meta[t]["mean"], reverse=True)
    combos = []
    if len(by_acc) >= 2:
        combos.append(("ens2_top2", by_acc[:2]))
    if len(by_acc) >= 3:
        combos.append(("ens3_top3", by_acc[:3]))
    if len(by_acc) >= 4:
        combos.append(("ens4_top4", by_acc[:4]))
    # Also small+med pair (e.g. mlp32_ed05 + mlp64_ed05)
    m32 = [t for t in avail if "mlp32" in t and "ed05" in t]
    m64 = [t for t in avail if "mlp64" in t and "ed05" in t]
    if m32 and m64:
        combos.append(("ens2_32_64", [m32[0], m64[0]]))
    for cname, members in combos:
        v_ens = sum(v_nom[m] for m in members) / len(members)
        st = acc_stats(v_ens, y_test)
        e_tot = sum(meta[m]["e_pJ"] for m in members)
        d_max = max(meta[m]["d_ns"] for m in members)
        fets = sum(meta[m]["fets"] for m in members)
        out["std_ensemble"][cname] = {"members": members, "fets": fets, "e_pJ": e_tot, "d_ns": d_max, **st}
        print(f"  [STD-ENS] {cname:29s} | {fets:6,d} FETs | Mean={st['mean']:5.2f}% P05={st['p05']:5.2f}% W={st['worst']:5.2f}% (sd={st['std']:.2f}%) | E={e_tot/1e3:.3f}nJ D={d_max:.2f}ns | {members}", flush=True)

        # Also margin-gated cascade for ens2_32_64 or ens2_top2!
        if len(members) == 2:
            s1, s2 = members[1], members[0]  # smaller/weaker first if 32_64 -> fix order
            if meta[members[0]]["fets"] <= meta[members[1]]["fets"]:
                s1, s2 = members[0], members[1]
            m1 = margins_kn(v_nom[s1], pvt.vdd)
            for thr in (0.10, 0.16, 0.24):
                go2 = m1 < thr
                v_cas = np.where(go2[:, :, None], 0.5 * (v_nom[s1] + v_nom[s2]), v_nom[s1])
                st_c = acc_stats(v_cas, y_test)
                frac2 = float(go2.mean())
                e_c = meta[s1]["e_pJ"] + frac2 * meta[s2]["e_pJ"]
                d_c = meta[s1]["d_ns"] + frac2 * meta[s2]["d_ns"]
                tag_c = f"{cname}_cas_t{int(thr*100)}"
                out["std_ensemble"][tag_c] = {"members": [s1, s2], "frac_s2": frac2, "fets": fets, "e_pJ": e_c, "d_ns": d_c, **st_c}
                print(f"    [CAS {thr:.2f}] {s1}->{s2} (p2={frac2*100:4.1f}%) | Mean={st_c['mean']:5.2f}% W={st_c['worst']:5.2f}% | E={e_c/1e3:.3f}nJ D={d_c:.2f}ns", flush=True)

    # 2) Spatial Shift Ensemble (5-pass cardinal & 9-pass 3x3) + Margin-Gated Recurrent Shift-Cascade + Temporal Noise Averaging!
    shift_targets = []
    if m32: shift_targets.append(m32[0])
    if by_acc and by_acc[0] not in shift_targets: shift_targets.append(by_acc[0])

    shifts_card = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]
    shifts_diag = [(1, 1), (1, -1), (-1, 1), (-1, -1)]
    v_shift5_store = {}

    for t in shift_targets:
        net, _, _ = load_mlp(str(ckpt_dir / f"{t}.npz"))
        v_s = { (0, 0): v_nom[t] }
        for dy, dx in shifts_card[1:] + shifts_diag:
            xs = shift_images_28x28(x_test, dy, dx)
            vs, _, _ = eval_voltages_pvt(net, xs, pvt, pvt_seed=99999)
            v_s[(dy, dx)] = vs
        # 5-pass cardinal & 9-pass 3x3
        v5 = sum(v_s[k] for k in shifts_card) / 5.0
        v9 = sum(v_s[k] for k in shifts_card + shifts_diag) / 9.0
        # Weighted 5-pass (2x center + 1x each cardinal -> hardware 2C + 4*1C passive cap ratio!)
        v5w = (2.0 * v_s[(0, 0)] + sum(v_s[k] for k in shifts_card[1:])) / 6.0
        v_shift5_store[t] = v5w

        st1 = meta[t]
        st5 = acc_stats(v5, y_test)
        st5w = acc_stats(v5w, y_test)
        st9 = acc_stats(v9, y_test)

        # Temporal noise-only averaging (5 independent readout noise draws on UNSHIFTED image!)
        v_tmp_sum = v_nom[t].copy()
        for rep in range(1, 5):
            vr, _, _ = eval_voltages_pvt(net, x_test, pvt, pvt_seed=99999 + rep * 1337)
            v_tmp_sum += vr
        st_tmp = acc_stats(v_tmp_sum / 5.0, y_test)

        print(f"  [SHIFT] {t} (0% extra silicon! {st1['fets']:,} FETs):", flush=True)
        print(f"    1x Nominal         : Mean={st1['mean']:5.2f}% P05={st1['p05']:5.2f}% W={st1['worst']:5.2f}% (sd={st1['std']:.2f}%) | E={st1['e_pJ']/1e3:.3f}nJ D={st1['d_ns']:.2f}ns", flush=True)
        print(f"    5x Temporal Noise  : Mean={st_tmp['mean']:5.2f}% P05={st_tmp['p05']:5.2f}% W={st_tmp['worst']:5.2f}% (sd={st_tmp['std']:.2f}%) | E={5*st1['e_pJ']/1e3:.3f}nJ D={5*st1['d_ns']:.2f}ns (delta={st_tmp['mean']-st1['mean']:+.2f}%)", flush=True)
        print(f"    5x Shift (1:1:1:1:1): Mean={st5['mean']:5.2f}% P05={st5['p05']:5.2f}% W={st5['worst']:5.2f}% (sd={st5['std']:.2f}%) | E={5*st1['e_pJ']/1e3:.3f}nJ D={5*st1['d_ns']:.2f}ns (delta={st5['mean']-st1['mean']:+.2f}%)", flush=True)
        print(f"    5x Shift (2:1:1:1:1): Mean={st5w['mean']:5.2f}% P05={st5w['p05']:5.2f}% W={st5w['worst']:5.2f}% (sd={st5w['std']:.2f}%) | E={5*st1['e_pJ']/1e3:.3f}nJ D={5*st1['d_ns']:.2f}ns (delta={st5w['mean']-st1['mean']:+.2f}%)", flush=True)
        print(f"    9x Shift (3x3 full) : Mean={st9['mean']:5.2f}% P05={st9['p05']:5.2f}% W={st9['worst']:5.2f}% (sd={st9['std']:.2f}%) | E={9*st1['e_pJ']/1e3:.3f}nJ D={9*st1['d_ns']:.2f}ns (delta={st9['mean']-st1['mean']:+.2f}%)", flush=True)

        # Recurrent Shift-Cascade (margin-gated: only run 4 cardinal shifts on hard digits!)
        m0 = margins_kn(v_nom[t], pvt.vdd)
        rec_rows = []
        for thr in (0.08, 0.14, 0.22):
            hard = m0 < thr
            v_rc = np.where(hard[:, :, None], v5w, v_nom[t])
            st_rc = acc_stats(v_rc, y_test)
            frac = float(hard.mean())
            mult = 1.0 + 4.0 * frac
            rec_rows.append({"thr": thr, "hard_frac": frac, "e_mult": mult, "e_pJ": mult * st1["e_pJ"], "d_ns": mult * st1["d_ns"], **st_rc})
            print(f"    RecShift (m<{thr:.2f}, {frac*100:4.1f}% hard, {mult:.2f}x E): Mean={st_rc['mean']:5.2f}% W={st_rc['worst']:5.2f}% | E={mult*st1['e_pJ']/1e3:.3f}nJ D={mult*st1['d_ns']:.2f}ns (delta={st_rc['mean']-st1['mean']:+.2f}%)", flush=True)

        out["shift_ensemble"][t] = {
            "nom": st1, "temporal_5x": st_tmp, "shift_5x_eq": st5, "shift_5x_2w": st5w, "shift_9x": st9,
            "recurrent_cascade": rec_rows,
        }

    # 3) Combined Standard Ensemble + 5x Shift Ensemble (e.g. top-2 or top-3 trunks with shifts!)
    if len(by_acc) >= 2:
        # Compute 5x shift on top-3 trunks to see combined ceiling!
        v_top_s = []
        for t in by_acc[:3]:
            if t in v_shift5_store:
                v_top_s.append(v_shift5_store[t])
            else:
                net, _, _ = load_mlp(str(ckpt_dir / f"{t}.npz"))
                vs_sum = 2.0 * v_nom[t]
                for dy, dx in shifts_card[1:]:
                    vs_sum = vs_sum + eval_voltages_pvt(net, shift_images_28x28(x_test, dy, dx), pvt, pvt_seed=99999)[0]
                v_top_s.append(vs_sum / 6.0)
        v_comb2 = 0.5 * (v_top_s[0] + v_top_s[1])
        st_c2 = acc_stats(v_comb2, y_test)
        out["combined"]["ens2_shift5"] = st_c2
        print(f"  [STD+SHIFT] Top-2 + 5x Shift: Mean={st_c2['mean']:5.2f}% P05={st_c2['p05']:5.2f}% W={st_c2['worst']:5.2f}% (sd={st_c2['std']:.2f}%)", flush=True)
        if len(v_top_s) >= 3:
            v_comb3 = sum(v_top_s) / 3.0
            st_c3 = acc_stats(v_comb3, y_test)
            out["combined"]["ens3_shift5"] = st_c3
            print(f"  [STD+SHIFT] Top-3 + 5x Shift: Mean={st_c3['mean']:5.2f}% P05={st_c3['p05']:5.2f}% W={st_c3['worst']:5.2f}% (sd={st_c3['std']:.2f}%)", flush=True)
    return out


def main() -> None:
    t0 = time.perf_counter()
    ds = load_mnist(28)
    ckpt_dir = Path("results/runpod_wave19_mlp")
    res = {}
    res["asap7"] = run_pdk_study(
        "asap7", 0.70, 3.0, ckpt_dir,
        ["w19t05_asap7_mlp32_k15_ed05", "w19t05_asap7_mlp64_k12_ed05", "w19t05_asap7_mlp64_k12_ed15", "w19t05_asap7_mlp64_k20_ed05", "w19t05_asap7_mlp64_k12_ed00"],
        ds.x_test, ds.y_test, n_corners=20,
    )
    res["ptm65"] = run_pdk_study(
        "ptm65", 1.15, 3.0, ckpt_dir,
        ["w19t05_ptm65_mlp32_k15_ed05", "w19t05_ptm65_mlp64_k12_ed05", "w19t05_ptm65_mlp64_k12_ed15", "w19t05_ptm65_mlp64_k20_ed05"],
        ds.x_test, ds.y_test, n_corners=20,
    )
    res["sky130"] = run_pdk_study(
        "sky130", 1.65, 4.0, ckpt_dir,
        ["w19t05_sky130_mlp32_k15_ed05", "w19t05_sky130_mlp64_k12_ed05", "w19t05_sky130_mlp64_k20_ed05", "w19_sky130_mlp32_ed05", "w19_sky130_mlp32_lp_ed15"],
        ds.x_test, ds.y_test, n_corners=20,
    )
    Path("results/tier05_ensemble_shift_study.json").write_text(json.dumps(res, indent=2))
    print(f"\nDONE in {time.perf_counter()-t0:.1f}s -> results/tier05_ensemble_shift_study.json", flush=True)


if __name__ == "__main__":
    main()
