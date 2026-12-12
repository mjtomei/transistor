#!/usr/bin/env bash
set -e
cd ~/transistor
PYTHONPATH=. python3 -u spice_verify/eval_small_yield_100mc.py
