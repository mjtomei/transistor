#!/usr/bin/env python3
"""Compare 15-corner BSIM LUT bank vs single-corner TT LUT against real ngspice across TT@27C, FF@-40C, SS@125C."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

BASE = Path("/home/matt/transistor/spice_verify/w16_small_verify")


def main() -> None:
    for pdk in ["asap7", "sky130"]:
        ref_f = BASE / f"spice_ref_corners_{pdk}.json"
        gpu_f = BASE / f"lut_bank_check_{pdk}.json"
        if not ref_f.exists() or not gpu_f.exists():
            print(f"[SKIP] {pdk} missing files")
            continue
        ref = json.loads(ref_f.read_text())
        gpu = json.loads(gpu_f.read_text())
        print(f"\n=== {pdk.upper()} (20 MNIST imgs x 10 classes = 200 nodes) ===")
        for tag in ["tt_27C", "ff_-40C", "ss_125C"]:
            v_sp = np.array(ref[tag])
            p_sp = np.argmax(v_sp, axis=1)
            for mode in ["single_tt", "bank_15c"]:
                v_l = np.array(gpu[mode][tag])
                p_l = np.argmax(v_l, axis=1)
                rmse_mv = float(np.sqrt(np.mean((v_l - v_sp) ** 2)) * 1e3)
                bias_mv = float(np.mean(v_l - v_sp) * 1e3)
                r = float(np.corrcoef(v_l.ravel(), v_sp.ravel())[0, 1])
                agr = float(np.mean(p_l == p_sp) * 100.0)
                print(f"  {tag:8s} | {mode:9s} | agree={agr:5.1f}% | r={r:.6f} | RMSE={rmse_mv:6.2f} mV | bias={bias_mv:+6.2f} mV")


if __name__ == "__main__":
    main()
