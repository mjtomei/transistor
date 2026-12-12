#!/usr/bin/env bash
set -euo pipefail
cd ~/transistor
PYTHONPATH=. python3 -u spice_verify/check_asap7_111.py
