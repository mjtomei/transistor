#!/usr/bin/env python3
"""Audit all completed Wave-18 trunk JSONs across all active RunPod pods + local results/runpod_wave18."""
from __future__ import annotations

import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

STATE_PATH = Path("/home/matt/transistor/results/runpod_wave18_state.json")
KEY = os.path.expanduser("~/.ssh/id_ed25519")
LOCAL_DIR = Path("/home/matt/transistor/results/runpod_wave18")


def fetch_pod(name: str, v: dict) -> list[tuple[str, dict]]:
    if v.get("status") != "RUNNING":
        return []
    try:
        r = subprocess.run(
            [
                "ssh", "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
                "-o", "ConnectTimeout=10", "-o", "BatchMode=yes", "-i", KEY, "-p", str(v["port"]), f"root@{v['ip']}",
                "python3 -c \"import glob, json, os; print(json.dumps({os.path.basename(f): json.load(open(f)) for f in sorted(glob.glob('/workspace/transistor/results/w18_*.json'))}))\"",
            ],
            capture_output=True, text=True, timeout=25,
        )
        if r.returncode != 0 or not r.stdout.strip():
            return []
        return list(json.loads(r.stdout).items())
    except Exception:
        return []


def main() -> None:
    state = json.loads(STATE_PATH.read_text()) if STATE_PATH.exists() else {}
    rows: dict[str, dict] = {}
    if LOCAL_DIR.exists():
        for p in sorted(LOCAL_DIR.glob("w18_*.json")):
            rows[p.name] = json.loads(p.read_text())
    with ThreadPoolExecutor(max_workers=8) as ex:
        for res in ex.map(lambda kv: fetch_pod(*kv), state.items()):
            for fn, d in res:
                rows[fn] = d
    print(f"=== WAVE-18 COMPLETED TRUNKS AUDIT ({len(rows)}/39 finished) ===")
    for fn in sorted(rows):
        d = rows[fn]
        m = d.get("final_cmos_10k_pvt_drc", d.get("final_cmos_10k_pvt", {}))
        f0 = d.get("final_cmos_10k_pvt", {})
        e_nj = m.get("energy_pJ", 0.0) / 1e3
        d_ns = m.get("delay_ns", 0.0)
        edp = e_nj * d_ns / 1e3
        print(
            f"  {fn:34s} | mean={m.get('mean_acc',0):5.2f}% P05={m.get('p05_acc',0):5.2f}% W={m.get('worst_acc',0):5.2f}% | "
            f"FS40={f0.get('fs_m20_09v',0)*100:5.2f}% SF125={f0.get('sf_p100_09v',0)*100:5.2f}% | "
            f"E={e_nj:6.1f}nJ D={d_ns:5.1f}ns EDP={edp:7.2f} fJ*s"
        )


if __name__ == "__main__":
    main()
