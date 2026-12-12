# Third-Party Notices & License Review

This repository contains **only original source code and JSON experiment/signoff summaries**.
No third-party PDKs, datasets, or non-OSI SPICE model cards are vendored in git; all external
assets are excluded via `.gitignore` and either invoked inside external containers or downloaded
on demand.

## External PDKs & Device Models (Not Vendored)

| Asset | Source / Copyright | License | How Used |
|---|---|---|---|
| **SkyWater SKY130A PDK (`130 nm`)** | SkyWater Technology & Google | **Apache-2.0** | Provided inside `hpretl/iic-osic-tools` Docker image (`/foss/pdks/sky130A`). |
| **ASAP7 PDK (`7 nm` FinFET)** | Arizona State University & Arm Research | **BSD-3-Clause** | Provided inside `hpretl/iic-osic-tools` Docker image (`/foss/pdks/asap7`). |
| **PTM 65 nm Bulk CMOS (`65nm_bulk.pm`)** | Arizona State University (Zhao & Cao, *IEEE TED* 2006) | **Academic / research copyright (non-OSI)** | **Excluded from git** (`spice_verify/models/*.pm`, `sim/bsim_luts/`). Download directly from ASU PTM (`https://mec.umn.edu/ptm` / ASU PTM archive) for local 65 nm verification. |

## External Datasets (Not Vendored)

| Asset | Source | License | How Used |
|---|---|---|---|
| **MNIST Handwritten Digits** | Y. LeCun, C. Cortes, C. J. C. Burges | Academic / CC BY-SA 3.0 (non-OSI) | **Excluded from git** (`data/`, `spice_verify/mnist_stratified_1000.npz`). Downloaded on demand by `tasks/mnist.py`. |

## External EDA / SPICE Tools (Invoked via CLI in Docker, Never Linked)

All EDA and SPICE verification tools are invoked exclusively as external CLI subprocesses inside
the `hpretl/iic-osic-tools` container image (no static or dynamic linking):
- **ngspice** (Modified BSD-3-Clause)
- **Xyce** (GPL-3.0, Sandia National Laboratories)
- **VACASK** (GPL-3.0, Arpad Buermen / Uni-Lj)
- **Magic & Netgen** (OpenCircuitDesign / MIT-style open-source)
- **KLayout** (GPL-3.0)
- **OpenRCX / OpenROAD** (BSD-3-Clause)

## Reproducing Ignored Derivatives
- BSIM4 / BSIM-CMG lookup tables (`sim/bsim_luts/`): `python3 spice_verify/build_bsim_luts_v2.py`
- Full-chip GDSII + DRC + LVS + `R+C+Cc` PEX layouts: `spice_verify/build_sky130_mlp_fullchip.py`, `spice_verify/build_asap7_mlp_fullchip.py`
- Post-`R+C+Cc` MC signoff: `spice_verify/runpod_rc_pex_mc.py`, `spice_verify/runpod_random_tran_mc.py`, `spice_verify/run_asap7_rc_transient.py`
