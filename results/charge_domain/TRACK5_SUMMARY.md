# Track 5 — Zero-DC Charge-Domain Analog CMOS Proof Summary

**Branch:** `feat/5-charge-domain`  
**PDKs:** 100% unmodified official foundry models (`SKY130A 130 nm` `sky130.lib.spice` + `sky130_fd_pr__cap_vpp_01p8x01p8_m1m2_noshield`; `ASAP7 7 nm` `asap7.lib` BSIM-CMG + `cmom_m2m4`)  
**Zero RunPod spend** (all prototypes, GPU training, and full-chip SPICE verifications completed locally).

---

## 1. Single-Neuron Head-to-Head SPICE Comparison (`N_in = 64`, 4 cycles, 100% energy accounted: `core + clk + in`)

| PDK | Topology | TT Energy | FF Energy | SS Energy | Cut vs Base (TT) | PVT Corners Pass | Hold Power (TT) |
|---|---|---:|---:|---:|---:|---|---:|
| **SKY130A 130 nm** (`1.65 V`) | Wave-19 Continuous DC Baseline (`8 ns`) | `18,857 fJ` | `30,563 fJ` | `10,762 fJ` | `1.0x` | `15/20` (FS/SF shift) | `1,121 µW` |
| **SKY130A 130 nm** (`1.65 V`) | **Option C:** Pulsed Sleep-Gated Ratioed (`1.8 ns` ON) | `3,037 fJ` | `4,735 fJ` | `1,898 fJ` | **`6.2x`** | `15/20` (FS/SF shift) | `12.8 µW` |
| **SKY130A 130 nm** (`1.65 V`) | **Option A:** Self-Timed Charge-Limited All-NMOS Domino + StrongARM | `251.7 fJ` | `271.4 fJ` | `243.8 fJ` | **`74.9x`** | **`20/20` (all 5 corners)** | `0.03 µW` |
| **SKY130A 130 nm** (`1.65 V`) | **Option B (Winner):** Balanced Diff. Switched-Cap MoM + PMOS StrongARM | **`213.1 fJ`** | **`225.1 fJ`** | **`208.4 fJ`** | **`88.5x`** | **`20/20` (all 5 corners)** | **`0.39 µW`** |
| **ASAP7 7 nm** (`0.70 V`) | Wave-19 Continuous DC Baseline (`1.6 ns`) | `379.0 fJ` | `620.7 fJ` | `230.8 fJ` | `1.0x` | `9/12` | `107.1 µW` |
| **ASAP7 7 nm** (`0.70 V`) | **Option C:** Pulsed Sleep-Gated Ratioed (`0.4 ns` ON) | `73.3 fJ` | `116.2 fJ` | `43.9 fJ` | **`5.2x`** | `9/12` | `0.00 µW` |
| **ASAP7 7 nm** (`0.70 V`) | **Option B (Winner):** Balanced Diff. Switched-Cap `cmom_m2m4` + PMOS StrongARM | **`4.2 fJ`** | **`4.8 fJ`** | **`4.0 fJ`** | **`90.2x`** | **`12/12` (`<0.17%` drift)** | **`0.00 µW`** |

---

## 2. Full-Chip `784 → 128 → 10` Option B Training & 50-Die MC (Full 10,000-Image MNIST)

- **Architecture:** `784 → 128 (1-bit PMOS StrongARM w/ symmetric isolation buffers) → 10 (continuous linear MoM charge-redistribution scores)`, `keep = (0.08, 0.60)`, integer quantized unit caps `W ∈ {-4..+4}`, balanced rail dummy padding (`C_tot+ == C_tot-`), **`2,468` total FETs** (including clock trees & reset switches).
- **`charge_sky130_mlp128` (`SKY130A 130 nm @ 1.65 V`, `30,460` VPP unit caps = `23.86 pF`, cap footprint `0.0987 mm²`):**
  - Full-10k MNIST nominal: **`97.67%`** (`97.67%` at `0.8x` C, `97.64%` at `1.2x` C)
  - 50-Die MC (`10 mV` Pelgrom $V_{os}$ + `1.56%/√k` VPP cap mismatch + global cap corner): **`97.58% ± 0.08%`** (`P05 = 97.46%`, **worst die = `97.41%`**)
- **`charge_asap7_mlp128` (`ASAP7 7 nm @ 0.70 V`, `28,112` `cmom_m2m4` unit caps = `8.15 pF`, cap footprint `0.0029 mm²`):**
  - Full-10k MNIST nominal: **`97.63%`** (`97.63%` at `0.8x` C, `97.63%` at `1.2x` C)
  - 50-Die MC (`6 mV` Pelgrom $V_{os}$ + `1.0%/√k` MoM cap mismatch + global cap corner): **`97.69% ± 0.07%`** (`P05 = 97.57%`, **worst die = `97.53%`**)

---

## 3. Full-Chip Unmodified-PDK SPICE Transient Verification (10 Unseen Digits `0..9`, `E_core + E_clk + E_in`)

### `SKY130A 130 nm` (`ngspice-47`, `2,468` FETs + `8,801` `cap_vpp_01p8x01p8` caps, `T = 3.00 ns`)
| Corner | Temp / $V_{dd}$ | Total Energy | Breakdown (`core / clk / in`) | EDP (`fJ·s`) | Hold Power | L1 Corr `r` (bit match) | L2 Corr `r` | SPICE Acc (GPU Match) |
|---|---|---:|---|---:|---:|---:|---:|---|
| **`TT`** | `27°C / 1.65 V` | **`25.61 pJ`** | `13.04 / 7.68 / 4.89 pJ` | `0.000077` | **`0.2 µW`** | `0.9984` (`98.8%`) | `0.9908` | `90%` (**`100%`**) |
| **`FF`** | `-40°C / 1.73 V` | **`26.33 pJ`** | `12.99 / 8.17 / 5.18 pJ` | `0.000079` | **`0.2 µW`** | `0.9997` (`99.4%`) | `0.9966` | `90%` (**`100%`**) |
| **`SS`** | `125°C / 1.57 V` | **`25.23 pJ`** | `13.49 / 7.25 / 4.49 pJ` | `0.000076` | `10.0 µW` | `0.9922` (`96.9%`) | `0.9459` | `90%` (**`100%`**) |
| **`FS`** | `-40°C / 1.57 V` | **`21.84 pJ`** | `10.90 / 6.67 / 4.28 pJ` | `0.000066` | `0.7 µW` | `0.9991` (`100.0%`) | `0.9955` | `90%` (**`100%`**) |
| **`SF`** | `125°C / 1.57 V` | **`25.41 pJ`** | `13.44 / 7.23 / 4.74 pJ` | `0.000076` | `3.1 µW` | `0.9947` (`98.1%`) | `0.9777` | **`100%`** (`90%`) |
| **`TT+MM`** (active Pelgrom + cap MC) | `27°C / 1.65 V` | **`25.67 pJ`** | `13.06 / 7.71 / 4.90 pJ` | `0.000077` | **`0.2 µW`** | `0.9981` (`93.8%`) | `0.9710` | **`100%`** (`90%`) |

- **vs Wave-19 `sky130_mlp64` (`0.350 nJ` pre-layout / `0.839 nJ` post-RC):** **`13.7x` / `32.8x` lower energy**, **`3.1x` fewer FETs** (`2,468` vs `7,632`), **`+0.69%` higher 10k MNIST accuracy** (`97.67%` vs `96.98%`), **`576,000x` lower static hold power** (`0.19 µW` vs `109.5 mW`).
- **vs Headline `SKY130` DiffLogic (`2,000 pJ`, `23.9 ns`, `EDP = 0.0478 fJ·s`, `150k–300k` FETs, `97.0–97.49%`):** **`78.1x` lower energy**, **`8.0x` lower latency**, **`622x` better EDP**, **`60x–120x` fewer FETs**, **higher accuracy**!

### `ASAP7 7 nm` (`VACASK` OpenVAF BSIM-CMG, `2,468` FinFETs + `8,615` `cmom_m2m4` caps, `T = 0.85 ns`)
| Corner | Temp / $V_{dd}$ | Total Energy | Breakdown (`core / clk / in`) | EDP (`fJ·s`) | L1 Corr `r` (bit match) | L2 Corr `r` | SPICE Acc (GPU Match) |
|---|---|---:|---|---:|---:|---:|---|
| **`TT`** | `27°C / 0.70 V` | **`0.586 pJ`** | `0.181 / 0.158 / 0.247 pJ` | `0.00000050` | `0.9924` (`98.0%`) | `0.9813` | **`100%`** (**`100%`**) |
| **`FF`** | `-40°C / 0.735 V` | **`0.644 pJ`** | `0.205 / 0.189 / 0.250 pJ` | `0.00000055` | `0.9987` (`99.5%`) | `0.9953` | **`100%`** (**`100%`**) |
| **`SS`** | `125°C / 0.665 V` | **`0.547 pJ`** | `0.174 / 0.128 / 0.245 pJ` | `0.00000046` | `0.9831` (`95.4%`) | `0.9596` | **`100%`** (**`100%`**) |

- **vs Wave-19 `asap7_mlp64_pdn5` (`21.8 pJ` mean, `0.836 ns` TT / `1.222 ns` SS, `7,702` FinFETs):** **`37.2x` lower energy** (sub-picojoule **`586 fJ`** full-chip!), **`1.44x` faster SS corner**, **`~37x–53x` better EDP**, **`3.1x` fewer FinFETs**!

---

## 4. Files Committed
- `train_charge_mlp_gpu.py` — Differentiable PyTorch GPU QAT trainer + 50-die Pelgrom/cap-mismatch MC evaluator for Option B charge-domain MLPs.
- `spice_verify/proto_zero_dc_neuron.py` — Single-neuron head-to-head SPICE benchmark (`base`, `optC`, `optA`, `optB`) on `SKY130A` & `ASAP7`.
- `spice_verify/proto_zero_dc_v2.py` — Refined low-leakage `RVT` reset + fast `0.15 µm` StrongARM SPICE benchmark (`optA`, `optB`).
- `spice_verify/verify_fullchip_charge_mlp.py` — Full-chip `ngspice-47` transient verifier (`SKY130A` 6-corner + native `tt_mm` MC).
- `spice_verify/verify_fullchip_asap7_vacask.py` — Full-chip `VACASK` BSIM-CMG transient verifier (`ASAP7` `TT/FF/SS`).
- `results/charge_domain/*.json` & `TRACK5_SUMMARY.md` — Compact verified JSON summaries.
