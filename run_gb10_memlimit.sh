#!/usr/bin/env bash
# Strict memory-limiting wrapper for local NVIDIA GB10 runs (unified CPU+GPU memory).
# Uses systemd user cgroup v2 scope so if memory ever hits MEM_MAX, ONLY this job is killed
# cleanly without ever risking a host OOM or swap thrash!
set -euo pipefail

MEM_MAX="${GB10_MEM_MAX:-16G}"
MEM_HIGH="${GB10_MEM_HIGH:-14G}"

echo "[GB10-MEMLIMIT] Running under systemd-run --user --scope (MemoryHigh=${MEM_HIGH}, MemoryMax=${MEM_MAX}, MemorySwapMax=0)" >&2
exec systemd-run --user --scope \
    -p "MemoryHigh=${MEM_HIGH}" \
    -p "MemoryMax=${MEM_MAX}" \
    -p "MemorySwapMax=0" \
    -p "OOMPolicy=kill" \
    -- "$@"
