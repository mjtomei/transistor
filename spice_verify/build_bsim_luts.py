#!/usr/bin/env python3
"""Build Complete 15-Corner Foundry BSIM4 / BSIM-CMG 3D Lookup Tables for ALL 3 PDKs:
  Corners: {tt, ff, ss, fs, sf} x T in {-40C, 27C, 125C} = 15 native BSIM tables per PDK!

  1. ASAP7 7 nm    (BSIM-CMG v107 `nmos_rvt`/`pmos_rvt`):
       Native ngspice sweeps for {tt, ff, ss} x {-40C, 27C, 125C} (9 sweeps),
       plus exact N/P cross-paired fs = (ff_n, ss_p) and sf = (ss_n, ff_p) at each T (6 tables).
  2. PTM65 65 nm   (ASU PTM 65nm BSIM4 v4.7):
       Native ngspice sweeps for {tt, ff, ss, fs, sf} x {-40C, 27C, 125C} (15 sweeps).
  3. SKY130A 130 nm (SkyWater BSIM4 `01v8_lvt`):
       Native ngspice sweeps for {tt, ff, ss, fs, sf} x {-40C, 27C, 125C} (15 sweeps).

Also packs one unified multi-corner bank file per PDK:
  sim/bsim_luts/bsim_lut_bank_{asap7_rvt,ptm65,sky130_lvt}.npz
with shape id_n/id_p = [15, NL, NG, ND] float32 (~5.9 MB total; single corner = 393 KB L2-resident on GPU).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import re
import subprocess
import time
from pathlib import Path
import numpy as np

OUT_DIR = Path("/home/matt/transistor/sim/bsim_luts")
OUT_DIR.mkdir(parents=True, exist_ok=True)
WORK_DIR = Path("/home/matt/transistor/spice_verify/lut_work")
WORK_DIR.mkdir(parents=True, exist_ok=True)

PROC_CORNERS = ["tt", "ff", "ss", "fs", "sf"]
TEMPS_C = [-40.0, 27.0, 125.0]


def run_in_eda(cmd: str, timeout: int = 300) -> subprocess.CompletedProcess:
    return subprocess.run(
        [
            "docker", "run", "--rm", "--user", "1000:1000",
            "-v", "/home/matt/transistor:/work",
            "-w", "/work/spice_verify/lut_work",
            "hpretl/iic-osic-tools:latest", "--skip", "bash", "-lc", cmd,
        ],
        capture_output=True, text=True, timeout=timeout,
    )


def gen_one_lut(
    pdk: str, tag: str, lib_block: str, pre_osdi: str,
    l_n_um: list[float], l_p_um: list[float],
    vg_min: float, vg_max: float, ng: int,
    vd_min: float, vd_max: float, nd: int,
    temp_c: float, dev_fn
) -> Path:
    out_npz = OUT_DIR / f"bsim_lut_{pdk}_{tag}.npz"
    if out_npz.exists():
        return out_npz

    assert len(l_n_um) == len(l_p_um)
    nl = len(l_n_um)
    dvg = (vg_max - vg_min) / (ng - 1)
    dvd = (vd_max - vd_min) / (nd - 1)

    vref = max(3.0, vg_max + 0.5)
    insts = []
    probes_n, probes_p = [], []
    for i in range(nl):
        insts.append(f"Vdn{i} vd dn{i} 0")
        insts.append(dev_fn(False, i, f"dn{i}", "vg", "0", "0", l_n_um[i]))
        probes_n.append(f"i(Vdn{i})")
        insts.append(f"Vdp{i} dp{i} vdp 0")
        insts.append(dev_fn(True, i, f"dp{i}", "vgp", "vref", "vref", l_p_um[i]))
        probes_p.append(f"i(Vdp{i})")

    out_n = f"lut_n_{pdk}_{tag}.txt"
    out_p = f"lut_p_{pdk}_{tag}.txt"
    cir = f"""* Foundry BSIM 3D LUT Extraction: {pdk} ({tag}, T={temp_c}C, NL={nl}, NG={ng}, ND={nd})
{lib_block}
.temp {temp_c}

Vref vref 0 {vref:.4f}
Vg vg 0 0
Vd vd 0 0
Egp vgp 0 VOL='v(vref) - v(vg)'
Edp vdp 0 VOL='v(vref) - v(vd)'

{chr(10).join(insts)}

.control
set filetype=ascii
{pre_osdi}
dc Vd {vd_min:.6f} {vd_max + 0.25*dvd:.6f} {dvd:.8f} Vg {vg_min:.6f} {vg_max + 0.25*dvg:.6f} {dvg:.8f}
wrdata {out_n} {" ".join(probes_n)}
wrdata {out_p} {" ".join(probes_p)}
quit
.endc
.end
"""
    cir_name = f"lut_{pdk}_{tag}.cir"
    (WORK_DIR / cir_name).write_text(cir)
    t0 = time.perf_counter()
    r = run_in_eda(f"ngspice -b {cir_name}")
    dt = time.perf_counter() - t0
    if r.returncode != 0 or not (WORK_DIR / out_n).exists():
        raise RuntimeError(f"[ERR LUT {pdk} {tag}] rc={r.returncode} stderr={r.stderr[-600:]}")

    dn = np.loadtxt(WORK_DIR / out_n)
    dp = np.loadtxt(WORK_DIR / out_p)
    expected = ng * nd
    if dn.shape[0] != expected:
        assert abs(dn.shape[0] - expected) <= ng, f"Row mismatch: got {dn.shape[0]} vs {expected}"
        dn = dn[:expected]
        dp = dp[:expected]

    id_n = np.zeros((nl, ng, nd), dtype=np.float32)
    id_p = np.zeros((nl, ng, nd), dtype=np.float32)
    for i in range(nl):
        in_i = np.abs(dn[:, 2 * i + 1]).reshape(ng, nd)
        ip_i = np.abs(dp[:, 2 * i + 1]).reshape(ng, nd)
        in_i[:, 0] = 0.0
        ip_i[:, 0] = 0.0
        id_n[i] = in_i.astype(np.float32)
        id_p[i] = ip_i.astype(np.float32)

    w_ref = 0.072 if pdk.startswith("asap7") else 1.0
    id_n /= w_ref
    id_p /= w_ref

    np.savez_compressed(
        out_npz,
        pdk=pdk, tag=tag, temp_c=np.float32(temp_c),
        l_n_um=np.array(l_n_um, dtype=np.float32),
        l_p_um=np.array(l_p_um, dtype=np.float32),
        vg_min=np.float32(vg_min), vg_max=np.float32(vg_max), ng=np.int32(ng),
        vd_min=np.float32(vd_min), vd_max=np.float32(vd_max), nd=np.int32(nd),
        id_n=id_n, id_p=id_p,
    )
    print(f"  [LUT] {out_npz.name:40s} | {id_n.shape} | max In={id_n.max()*1e6:7.1f} uA/um Ip={id_p.max()*1e6:7.1f} uA/um ({dt:.1f}s)", flush=True)
    return out_npz


def make_ptm65_corner_file(corner: str) -> str:
    src = Path("/home/matt/transistor/spice_verify/models/65nm_bulk.pm").read_text()
    if corner == "tt":
        dst = WORK_DIR / "ptm65_tt.pm"
        dst.write_text(src)
        return str(dst.name)
    dv_n = {"ff": -0.045, "ss": +0.045, "fs": -0.045, "sf": +0.045}[corner]
    dv_p = {"ff": +0.045, "ss": -0.045, "fs": -0.045, "sf": +0.045}[corner]
    mu_n = {"ff": 1.12, "ss": 0.88, "fs": 1.12, "sf": 0.88}[corner]
    mu_p = {"ff": 1.12, "ss": 0.88, "fs": 0.88, "sf": 1.12}[corner]
    idx_p = src.index(".model  pmos")
    n_blk, p_blk = src[:idx_p], src[idx_p:]

    def patch(blk, dv, mu):
        blk = re.sub(r"(\+vth0\s*=\s*)([-0-9.eE+]+)", lambda m: f"{m.group(1)}{float(m.group(2))+dv:.4f}", blk, count=1)
        blk = re.sub(r"(u0\s*=\s*)([-0-9.eE+]+)", lambda m: f"{m.group(1)}{float(m.group(2))*mu:.5f}", blk, count=1)
        return blk

    dst = WORK_DIR / f"ptm65_{corner}.pm"
    dst.write_text(patch(n_blk, dv_n, mu_n) + patch(p_blk, dv_p, mu_p))
    return str(dst.name)


def pack_bank(pdk: str) -> Path:
    """Pack all 15 corners (5 proc x 3 temp, index = p_idx * 3 + t_idx) into a unified bank npz."""
    id_n_list, id_p_list, tags = [], [], []
    meta = None
    for p_idx, proc in enumerate(PROC_CORNERS):
        for t_idx, temp in enumerate(TEMPS_C):
            tag = f"{proc}_{int(temp)}C"
            path = OUT_DIR / f"bsim_lut_{pdk}_{tag}.npz"
            d = np.load(path)
            if meta is None:
                meta = {
                    "l_n_um": d["l_n_um"].astype(np.float32),
                    "l_p_um": d["l_p_um"].astype(np.float32),
                    "vg_min": np.float32(d["vg_min"]),
                    "vg_max": np.float32(d["vg_max"]),
                    "ng": np.int32(d["ng"]),
                    "vd_min": np.float32(d["vd_min"]),
                    "vd_max": np.float32(d["vd_max"]),
                    "nd": np.int32(d["nd"]),
                }
            id_n_list.append(d["id_n"].astype(np.float32))
            id_p_list.append(d["id_p"].astype(np.float32))
            tags.append(tag)

    id_n_bank = np.stack(id_n_list, axis=0)  # [15, NL, NG, ND]
    id_p_bank = np.stack(id_p_list, axis=0)  # [15, NL, NG, ND]
    bank_path = OUT_DIR / f"bsim_lut_bank_{pdk}.npz"
    np.savez_compressed(
        bank_path,
        pdk=pdk,
        proc_corners=np.array(PROC_CORNERS),
        temps_c=np.array(TEMPS_C, dtype=np.float32),
        tags=np.array(tags),
        id_n=id_n_bank,
        id_p=id_p_bank,
        **meta,
    )
    mb = (id_n_bank.nbytes + id_p_bank.nbytes) / (1024 * 1024)
    print(f"  [BANK] {bank_path.name:36s} | shape={id_n_bank.shape} | raw={mb:.2f} MB (15 corners)", flush=True)
    return bank_path


def main() -> None:
    t_all = time.perf_counter()
    # Single-threaded ngspice per tiny 16-transistor LUT sweep avoids OpenMP spin-wait thrashing across workers!
    spiceinit = Path("/home/matt/transistor/spice_verify/.spiceinit").read_text().replace("set num_threads=8", "set num_threads=1")
    (WORK_DIR / ".spiceinit").write_text(spiceinit)

    # Prepare PTM65 corner model cards first
    ptm_files = {c: make_ptm65_corner_file(c) for c in PROC_CORNERS}

    asap_ls = [0.020, 0.024, 0.028, 0.036, 0.060, 0.080]
    def asap_dev(is_p, i, d, g, s, b, l_um):
        mod = "pmos_rvt" if is_p else "nmos_rvt"
        return f"X{'p' if is_p else 'n'}{i} {d} {g} {s} {b} {mod} l={int(round(l_um*1e3))}n nfin=1"

    ptm_ls = [0.065, 0.080, 0.100, 0.130, 0.180, 0.260, 0.400, 0.650]
    def ptm_dev(is_p, i, d, g, s, b, l_um):
        mod = "pmos" if is_p else "nmos"
        return f"M{'p' if is_p else 'n'}{i} {d} {g} {s} {b} {mod} w=1.0u l={l_um:.4f}u"

    sky_ln = [0.15, 0.20, 0.30, 0.45, 0.70, 1.10, 1.80, 3.00]
    sky_lp = [0.35, 0.45, 0.60, 0.85, 1.20, 1.80, 2.50, 4.00]
    def sky_lvt_dev(is_p, i, d, g, s, b, l_um):
        mod = "sky130_fd_pr__pfet_01v8_lvt" if is_p else "sky130_fd_pr__nfet_01v8_lvt"
        return f"X{'p' if is_p else 'n'}{i} {d} {g} {s} {b} {mod} w=1.0 l={l_um:.4f} nf=1 ad=0.29 as=0.29 pd=2.58 ps=2.58"

    jobs = []
    # 1) ASAP7 native {tt, ff, ss} x {-40, 27, 125}C
    for corner in ["tt", "ff", "ss"]:
        for temp in TEMPS_C:
            jobs.append((
                "asap7_rvt", f"{corner}_{int(temp)}C",
                f".lib /foss/pdks/asap7/libs.tech/ngspice/models/asap7.lib {corner}",
                "pre_osdi /foss/pdks/asap7/libs.tech/ngspice/osdi/bsimcmg.osdi",
                asap_ls, asap_ls, -0.20, 0.95, 96, 0.0, 0.85, 64, temp, asap_dev,
            ))

    # 2) PTM65 native {tt, ff, ss, fs, sf} x {-40, 27, 125}C
    for corner in PROC_CORNERS:
        for temp in TEMPS_C:
            jobs.append((
                "ptm65", f"{corner}_{int(temp)}C",
                f".include {ptm_files[corner]}", "",
                ptm_ls, ptm_ls, -0.25, 1.50, 96, 0.0, 1.40, 64, temp, ptm_dev,
            ))

    # 3) SKY130A LVT native {tt, ff, ss, fs, sf} x {-40, 27, 125}C
    for corner in PROC_CORNERS:
        for temp in TEMPS_C:
            jobs.append((
                "sky130_lvt", f"{corner}_{int(temp)}C",
                f".lib /foss/pdks/sky130A/libs.tech/ngspice/sky130.lib.spice {corner}", "",
                sky_ln, sky_lp, -0.25, 2.15, 96, 0.0, 2.05, 64, temp, sky_lvt_dev,
            ))

    todo = [j for j in jobs if not (OUT_DIR / f"bsim_lut_{j[0]}_{j[1]}.npz").exists()]
    print(f"=== Generating {len(todo)} missing native BSIM LUTs (out of {len(jobs)} total) across 8 parallel workers ===", flush=True)

    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(gen_one_lut, *j): (j[0], j[1]) for j in todo}
        for fut in as_completed(futs):
            fut.result()

    # Exact N/P cross-pairing for ASAP7 fs=(ff_n, ss_p) and sf=(ss_n, ff_p) at each T
    print("\n=== Constructing exact ASAP7 FS/SF cross-paired BSIM-CMG LUTs ===", flush=True)
    for temp in TEMPS_C:
        t_str = f"{int(temp)}C"
        dff = np.load(OUT_DIR / f"bsim_lut_asap7_rvt_ff_{t_str}.npz")
        dss = np.load(OUT_DIR / f"bsim_lut_asap7_rvt_ss_{t_str}.npz")
        for corner, dn_src, dp_src in [("fs", dff, dss), ("sf", dss, dff)]:
            tag = f"{corner}_{t_str}"
            out_npz = OUT_DIR / f"bsim_lut_asap7_rvt_{tag}.npz"
            np.savez_compressed(
                out_npz,
                pdk="asap7_rvt", tag=tag, temp_c=np.float32(temp),
                l_n_um=dn_src["l_n_um"], l_p_um=dp_src["l_p_um"],
                vg_min=dn_src["vg_min"], vg_max=dn_src["vg_max"], ng=dn_src["ng"],
                vd_min=dn_src["vd_min"], vd_max=dn_src["vd_max"], nd=dn_src["nd"],
                id_n=dn_src["id_n"], id_p=dp_src["id_p"],
            )
            print(f"  [LUT] {out_npz.name:40s} | exact N/P cross-pair", flush=True)

    print("\n=== Packing 15-Corner Multi-Corner BSIM LUT Banks ===", flush=True)
    for pdk in ["asap7_rvt", "ptm65", "sky130_lvt"]:
        pack_bank(pdk)

    print(f"\n[DONE] All 45 individual corner LUTs + 3 multi-corner banks built in {time.perf_counter()-t_all:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
