#!/usr/bin/env bash
set -e
cd ~/transistor
PYTHONPATH=. python3 -u spice_verify/train_small_bsim_lut.py --pdks ptm65 sky130
