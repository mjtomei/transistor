#!/usr/bin/env python3
"""Proof-of-concept 12-sample Random (Die, img_A -> img_B) Post-R+C+Cc Transient MC
for sky130_mlp64_folded on a single cost-capped RunPod pod (<= $0.35/hr, prefix t2-).

Strict billing hygiene:
  - Spawns 1 pod named `t2-folded-mc` (<= $0.40/hr)
  - Terminates ONLY its own pod inside `finally:`
  - Verifies via GraphQL that 0 `t2-*` pods remain running before exiting.
"""
from __future__ import annotations

import io
import json
import secrets
import tarfile
import time
from pathlib import Path

import numpy as np

from spice_verify.runpod_random_tran_mc import (
    MNIST_10K,
    WORKER_CODE,
    api_call,
    deploy_pod,
    gql,
    wait_for_agent,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PEX_PATH = REPO_ROOT / "spice_verify" / "fullchip_sky130_folded_mlp64" / "pex_flat_nom.inc"
OUT_DIR = REPO_ROOT / "spice_verify" / "fullchip_sky130_folded_mlp64" / "poc_mc_12"
POD_PREFIX = "t2-"


def build_poc_manifest(n_pvt: int = 8, n_ss: int = 4, seed_base: int = 202612) -> tuple[list[dict], np.ndarray]:
    ds = np.load(MNIST_10K)
    x_test = ds["x_test"].reshape(-1, 784).astype(np.float32) / 255.0
    y_test = ds["y_test"].astype(np.int64)
    n_test = len(y_test)

    rng = np.random.default_rng(seed_base + 77)
    vdd_nom = 1.65
    # Realistic PVT mix: 4 TT, 1 FF, 1 SS, 1 FS, 1 SF (T in [0, 100]C for fast DCOP + full Vdd +-5%)
    # plus 4 dedicated worst-corner SS @ 125C / 1.5675V (-5%) matching baseline ss_worst!
    corners_pvt = ["tt", "tt", "tt", "tt", "ff", "ss", "fs", "sf"][:n_pvt]

    used_indices: list[int] = []
    idx_to_local: dict[int, int] = {}

    def reg_idx(gi: int) -> int:
        if gi not in idx_to_local:
            idx_to_local[gi] = len(used_indices)
            used_indices.append(gi)
        return idx_to_local[gi]

    jobs: list[dict] = []
    for sid in range(n_pvt + n_ss):
        ia = int(rng.integers(0, n_test))
        while True:
            ib = int(rng.integers(0, n_test))
            if y_test[ib] != y_test[ia]:
                break
        ia_loc = reg_idx(ia)
        ib_loc = reg_idx(ib)
        if sid < n_pvt:
            group = "pvt_mc"
            corner = corners_pvt[sid]
            temp_c = float(rng.uniform(-20.0, 125.0))
            vdd = float(vdd_nom * rng.uniform(0.95, 1.05))
            tw = 18.0
        else:
            group = "ss_worst"
            corner = "ss"
            temp_c = 125.0
            vdd = float(vdd_nom * 0.95)  # 1.5675V
            tw = 20.0
        jobs.append({
            "sample_id": sid,
            "group": group,
            "corner": corner,
            "temp_c": round(temp_c, 2),
            "vdd": round(vdd, 5),
            "seed": seed_base + 2000 + sid * 37,
            "mnist_idx_a": ia,
            "mnist_idx_b": ib,
            "idx_a_local": ia_loc,
            "idx_b_local": ib_loc,
            "label_a": int(y_test[ia]),
            "label_b": int(y_test[ib]),
            "t_win_ns": tw,
        })
    return jobs, x_test[used_indices]


def summarize(out_dir: Path) -> dict:
    rows = [json.loads(p.read_text()) for p in sorted(out_dir.glob("sample_*.json"))]
    rows = [r for r in rows if r.get("ok")]

    def stats(sub: list[dict]) -> dict:
        if not sub:
            return {}
        t95 = np.array([r["t95_ns"] for r in sub])
        targ = np.array([r["t_arg_ns"] for r in sub])
        e95 = np.array([r["e_t95_pj"] for r in sub])
        pavg = np.array([r["p_avg_t95_mw"] for r in sub])
        irb = np.array([r["ir_b_mv"] for r in sub])
        drift = np.array([r["drift_last2ns_mv"] for r in sub])
        acc_b = np.mean([r["correct_b"] for r in sub]) * 100.0
        acc_ab = np.mean([r["correct_a"] for r in sub] + [r["correct_b"] for r in sub]) * 100.0
        edp = float(e95.mean() * 1e-12 * t95.mean() * 1e-9 * 1e15)  # fJ*s
        return {
            "n": len(sub),
            "unique_P": len({round(r["p_dc_a_mw"], 5) for r in sub}),
            "acc_b_pct": round(float(acc_b), 2),
            "acc_ab_pct": round(float(acc_ab), 2),
            "t_arg_ns": {"mean": round(float(targ.mean()), 2), "p50": round(float(np.median(targ)), 2), "max": round(float(targ.max()), 2)},
            "t95_ns": {"mean": round(float(t95.mean()), 2), "p50": round(float(np.median(t95)), 2), "max": round(float(t95.max()), 2)},
            "e_t95_pj": {"mean": round(float(e95.mean()), 1), "p50": round(float(np.median(e95)), 1), "max": round(float(e95.max()), 1)},
            "edp_fjs": round(edp, 5),
            "p_avg_mw": {"mean": round(float(pavg.mean()), 1), "p50": round(float(np.median(pavg)), 1), "max": round(float(pavg.max()), 1)},
            "ir_b_mv": {"med": round(float(np.median(irb)), 1), "max": round(float(irb.max()), 1)},
            "drift_last2ns_max_mv": round(float(drift.max()), 2),
        }

    summary = {
        "model": "sky130_mlp64_folded",
        "pvt_mc": stats([r for r in rows if r["group"] == "pvt_mc"]),
        "ss_worst": stats([r for r in rows if r["group"] == "ss_worst"]),
        "tt_only": stats([r for r in rows if r["corner"] == "tt"]),
        "all": stats(rows),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def list_my_t2_pods() -> list[dict]:
    data = gql("query { myself { pods { id name desiredStatus costPerHr } } }")
    return [p for p in data["myself"]["pods"] if p["name"].startswith(POD_PREFIX)]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    jobs, x_sub = build_poc_manifest(n_pvt=8, n_ss=4)
    (OUT_DIR / "manifest.json").write_text(json.dumps(jobs, indent=2))
    x_npz = OUT_DIR / "x_subset.npz"
    np.savez_compressed(x_npz, x=x_sub)

    pname = f"{POD_PREFIX}folded-mc"
    tok = secrets.token_hex(16)
    pod_id = None
    try:
        pod = deploy_pod(pname, tok)
        pod_id = pod["id"]
        h = wait_for_agent(pod_id, tok, timeout_s=600)
        print(f"READY {pname} ({pod_id}): cgroup_cpus={h.get('cgroup_cpus')} mem={h.get('mem_avail_mb')}MB cpu={h.get('cpu_model')}", flush=True)

        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tf:
            tf.add(str(PEX_PATH), arcname="pex_flat_nom.inc")
            tf.add(str(x_npz), arcname="x_subset.npz")
            wb = WORKER_CODE.encode()
            ti = tarfile.TarInfo("worker.py")
            ti.size = len(wb)
            tf.addfile(ti, io.BytesIO(wb))
            mb = json.dumps(jobs).encode()
            ti2 = tarfile.TarInfo("manifest.json")
            ti2.size = len(mb)
            tf.addfile(ti2, io.BytesIO(mb))
        up = json.loads(api_call(pod_id, tok, "/upload", buf.getvalue(), timeout=180).decode())
        cmd = "python3 -u /tmp/work/worker.py --manifest /tmp/work/manifest.json --pex /tmp/work/pex_flat_nom.inc --x-npz /tmp/work/x_subset.npz --out-dir /tmp/work/out"
        ex = json.loads(api_call(pod_id, tok, "/exec", json.dumps({"cmd": cmd}).encode()).decode())
        print(f"LAUNCHED {len(jobs)} jobs (upload={up['bytes']/1e6:.2f}MB, pid={ex['pid']})", flush=True)

        t0 = time.time()
        last_n = -1
        while time.time() - t0 < 2400:
            time.sleep(25)
            st = json.loads(api_call(pod_id, tok, "/status", timeout=20).decode())
            n = st["n_files"]
            if n != last_n or st["done"]:
                print(f"  [{int(time.time()-t0)}s] progress={n}/{len(jobs)} done={st['done']} alive={st['alive']} load={st['loadavg']}", flush=True)
                for ln in st["log_tail"].splitlines()[-4:]:
                    print("   ", ln, flush=True)
                last_n = n
            if st["done"] or not st["alive"]:
                break

        data = api_call(pod_id, tok, "/download", timeout=120)
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tf:
            for m in tf.getmembers():
                if m.isfile() and m.name.endswith(".json"):
                    (OUT_DIR / Path(m.name).name).write_bytes(tf.extractfile(m).read())
        summary = summarize(OUT_DIR)
        print("\n=== PROOF-OF-CONCEPT 12-SAMPLE POST-R+C+Cc RANDOM MC SUMMARY ===")
        print(json.dumps(summary, indent=2), flush=True)
    finally:
        if pod_id:
            print(f"\nTerminating pod {pname} ({pod_id})...", flush=True)
            try:
                gql("mutation($i: PodTerminateInput!) { podTerminate(input: $i) }", {"i": {"podId": pod_id}})
                print(f"  Terminated {pod_id}.", flush=True)
            except Exception as e:
                print(f"  WARNING terminate error: {e}", flush=True)
        time.sleep(3)
        rem = list_my_t2_pods()
        print(f"ACTIVE_T2_PODS: {len(rem)} ({rem})", flush=True)


if __name__ == "__main__":
    main()
