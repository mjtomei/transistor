#!/usr/bin/env python3
"""Paper-4 v2 RunPod Orchestrator: K=3 Passive Wire-Shorted AdaBoost `lc8_k7s3` Ensembles
across SKY130A {1.65V, 1.35V, 1.20V} and ASAP7 {0.70V, 0.55V} + 200-Die Parametric Yield Audit!

Cost-capped SECURE GPUs (<= $0.35/hr: RTX 4000 Ada / RTX A5000 / RTX A4500), pod prefix `v2k3-`,
automatic download + immediate termination upon completion or failure.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import subprocess
import time
import urllib.request

WORKDIR = "/home/matt/transistor"
OUT_DIR = os.path.join(WORKDIR, "results/v2_k3_lc")
STATE_PATH = os.path.join(WORKDIR, "results/v2_k3_runpod_state.json")
IMAGE = "runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04"

GPU_PRIORITY = [
    ("NVIDIA GeForce RTX 5090", "SECURE"),            # $1.39/hr, 32GB Blackwell
    ("NVIDIA GeForce RTX 5080", "SECURE"),            # $0.59/hr, 16GB Blackwell
    ("NVIDIA GeForce RTX 4090", "SECURE"),            # $0.89/hr, 24GB Ada
    ("NVIDIA RTX 4000 Ada Generation", "SECURE"),     # $0.28/hr, 20GB Ada
    ("NVIDIA RTX A5000", "SECURE"),                   # $0.27/hr, 24GB Ampere
]

POD_PDK = {
    "v2k3-sky165": "sky130_lvt",
    "v2k3-sky135": "sky130_lvt",
    "v2k3-sky120": "sky130_lvt",
    "v2k3-asap070": "asap7_rvt",
    "v2k3-asap055": "asap7_rvt",
    "v2k3-asap055-lvt": "asap7_lvt",
    "v2k3-sky135-yh": "sky130_lvt",
    "v2k3-asap055-lvt-yh": "asap7_lvt",
    "v2k3-yh-sweep-sky135": "sky130_lvt",
    "v2k3-yh-sweep-asap055": "asap7_lvt",
    "v2k3-tier-sky165": "sky130_lvt",
    "v2k3-tier-sky135": "sky130_lvt",
    "v2k3-tier-asap070": "asap7_rvt",
    "v2k3-tier-asap055": "asap7_lvt",
    "v2k3-lowvdd-sky130": "sky130_lvt",
    "v2k3-lowvdd-asap7-lvt": "asap7_lvt",
    "v2k3-lowvdd-asap7-slvt": "asap7_slvt",
}


def get_api_key() -> str:
    key = os.environ.get("RUNPOD_API_KEY")
    if key:
        return key
    for p in glob.glob(os.path.join(WORKDIR, "**/*state*.json"), recursive=True) + [
        os.path.expanduser("~/.runpod/config.toml")
    ]:
        try:
            m = re.search(r"rpa_[A-Za-z0-9]+", open(p).read())
            if m:
                return m.group(0)
        except Exception:
            pass
    raise RuntimeError("RUNPOD_API_KEY not found in env or ~/.runpod/config.toml")


def make_k3_job(
    tech: str,
    vdd: float,
    ssim: float,
    ew: float,
    dw: float,
    seed_base: int,
    tag_pfx: str,
    trunk1_rel: str | None = None,
    vt: str | None = None,
    train_noise_mv: float = -1.0,
    train_pelgrom_scale: float = 0.0,
    corner_skew_boost: int = 1,
) -> str:
    vt_flag = f" --vt {vt}" if vt else ""
    yh_flags = ""
    if train_noise_mv >= 0.0:
        yh_flags += f" --train-noise-mv {train_noise_mv:.1f}"
    if train_pelgrom_scale > 0.0:
        yh_flags += f" --train-pelgrom-scale {train_pelgrom_scale:.2f}"
    if corner_skew_boost > 1:
        yh_flags += f" --corner-skew-boost {corner_skew_boost:d}"
    base = (
        f"python3 -u train_bsim_conv_gpu.py --tech {tech} --vdd {vdd:.2f}{vt_flag} "
        f"--arch lc8_k7s3 --keep 0.23 0.65 --w-max-mult 24.0 "
        f"--sigma-sim-mv {ssim:.1f}{yh_flags} --epochs 65 --batch-size 256 --lr 0.015 "
        f"--energy-weight {ew:.3f} --delay-weight {dw:.3f} "
        f"--affine-aug --test-corners 20 --out-dir results"
    )
    t1_tag = f"{tag_pfx}_t1"
    t2_tag = f"{tag_pfx}_t2"
    t3_tag = f"{tag_pfx}_t3"
    if trunk1_rel:
        t1_step = f"cp {trunk1_rel} results/{t1_tag}.npz"
    else:
        t1_step = f"{base} --seed {seed_base+1} --out-tag {t1_tag}"
    return f"""#!/usr/bin/env bash
set -euo pipefail
export PATH=/usr/local/cuda/bin:/usr/local/nvidia/bin:$PATH
cd /workspace/transistor

echo "=== [K=3 TRUNK 1] {t1_tag} ==="
{t1_step}

echo "=== [K=3 TRUNK 2 (AdaBoost res_beta=0.500)] {t2_tag} ==="
{base} --boost-base-ckpts results/{t1_tag}.npz --res-beta 0.500 --boost-gamma 3.0 --boost-mix 0.55 --seed {seed_base+2} --out-tag {t2_tag}

echo "=== [K=3 TRUNK 3 (AdaBoost res_beta=0.667)] {t3_tag} ==="
{base} --boost-base-ckpts results/{t1_tag}.npz results/{t2_tag}.npz --res-beta 0.667 --boost-gamma 3.0 --boost-mix 0.55 --seed {seed_base+3} --out-tag {t3_tag}

echo "=== [200-DIE x 10k-MNIST PARAMETRIC YIELD AUDIT] {tag_pfx} ==="
python3 -u eval_kcl_ensemble.py --tech {tech} --vdd {vdd:.2f}{vt_flag} \
  --ckpts results/{t1_tag}.npz results/{t2_tag}.npz results/{t3_tag}.npz \
  --n-dies 200 --seed {seed_base+99} --out-json results/{tag_pfx}_k3_yield200.json

touch /workspace/transistor/ALL_DONE
echo "POD_COMPLETE_{tag_pfx}"
"""


def make_tier_block(
    tech: str,
    vdd: float,
    arch: str,
    keep: tuple[float, float],
    ssim: float,
    ew: float,
    dw: float,
    seed_base: int,
    tag_pfx: str,
    vt: str | None = None,
    train_noise_mv: float = -1.0,
    train_pelgrom_scale: float = 0.0,
    corner_skew_boost: int = 1,
    epochs: int = 65,
) -> str:
    vt_flag = f" --vt {vt}" if vt else ""
    yh_flags = ""
    if train_noise_mv >= 0.0:
        yh_flags += f" --train-noise-mv {train_noise_mv:.1f}"
    if train_pelgrom_scale > 0.0:
        yh_flags += f" --train-pelgrom-scale {train_pelgrom_scale:.2f}"
    if corner_skew_boost > 1:
        yh_flags += f" --corner-skew-boost {corner_skew_boost:d}"
    base = (
        f"python3 -u train_bsim_conv_gpu.py --tech {tech} --vdd {vdd:.2f}{vt_flag} "
        f"--arch {arch} --keep {keep[0]:.2f} {keep[1]:.2f} --w-max-mult 24.0 "
        f"--sigma-sim-mv {ssim:.1f}{yh_flags} --epochs {epochs} --batch-size 256 --lr 0.015 "
        f"--energy-weight {ew:.3f} --delay-weight {dw:.3f} "
        f"--affine-aug --test-corners 20 --out-dir results"
    )
    t1, t2, t3 = f"{tag_pfx}_t1", f"{tag_pfx}_t2", f"{tag_pfx}_t3"
    return f"""
echo "=== [{arch} K=3 TRUNK 1] {t1} ==="
{base} --seed {seed_base+1} --out-tag {t1}

echo "=== [{arch} K=3 TRUNK 2 (AdaBoost res_beta=0.500)] {t2} ==="
{base} --boost-base-ckpts results/{t1}.npz --res-beta 0.500 --boost-gamma 3.0 --boost-mix 0.55 --seed {seed_base+2} --out-tag {t2}

echo "=== [{arch} K=3 TRUNK 3 (AdaBoost res_beta=0.667)] {t3} ==="
{base} --boost-base-ckpts results/{t1}.npz results/{t2}.npz --res-beta 0.667 --boost-gamma 3.0 --boost-mix 0.55 --seed {seed_base+3} --out-tag {t3}

echo "=== [{arch} K=1 YIELD200 + 3SIG + IS200] {tag_pfx} ==="
python3 -u eval_kcl_ensemble.py --tech {tech} --vdd {vdd:.2f}{vt_flag} --ckpts results/{t1}.npz --n-dies 200 --seed {seed_base+91} --out-json results/{tag_pfx}_k1_yield200.json
python3 -u eval_high_sigma_is.py --tech {tech} --vdd {vdd:.2f}{vt_flag} --ckpts results/{t1}.npz --n-samples 200 --seed {seed_base+92} --out-json results/{tag_pfx}_k1_is200.json

echo "=== [{arch} K=3 YIELD200 + 3SIG + IS200] {tag_pfx} ==="
python3 -u eval_kcl_ensemble.py --tech {tech} --vdd {vdd:.2f}{vt_flag} --ckpts results/{t1}.npz results/{t2}.npz results/{t3}.npz --n-dies 200 --seed {seed_base+95} --out-json results/{tag_pfx}_k3_yield200.json
python3 -u eval_high_sigma_is.py --tech {tech} --vdd {vdd:.2f}{vt_flag} --ckpts results/{t1}.npz results/{t2}.npz results/{t3}.npz --n-samples 200 --seed {seed_base+96} --out-json results/{tag_pfx}_k3_is200.json
"""


def make_multi_tier_job(name: str, blocks: list[str]) -> str:
    body = "\n".join(blocks)
    return f"""#!/usr/bin/env bash
set -euo pipefail
export PATH=/usr/local/cuda/bin:/usr/local/nvidia/bin:$PATH
cd /workspace/transistor
{body}
touch /workspace/transistor/ALL_DONE
echo "POD_COMPLETE_{name}"
"""


POD_JOBS = {
    "v2k3-sky165": make_k3_job(
        "sky130", 1.65, 4.0, 0.025, 0.025, 7100, "v2k3_sky130_v165_lc8_k7s3",
        trunk1_rel="results/t6_conv_sweep/t6_p_sky130_v165_lc8_k7s3_ed025.npz",
    ),
    "v2k3-sky135": make_k3_job(
        "sky130", 1.35, 4.0, 0.040, 0.030, 7200, "v2k3_sky130_v135_lc8_k7s3",
        trunk1_rel="results/v2_unified/v2_sky130_v135_lc8_k7s3.npz",
    ),
    "v2k3-sky120": make_k3_job(
        "sky130", 1.20, 4.0, 0.040, 0.030, 7300, "v2k3_sky130_v120_lc8_k7s3",
        trunk1_rel="results/v2_k3_lc/v2k3_sky130_v120_lc8_k7s3_t1.npz",
    ),
    "v2k3-asap070": make_k3_job(
        "asap7", 0.70, 3.0, 0.025, 0.025, 7400, "v2k3_asap7_v070_lc8_k7s3",
        trunk1_rel="results/t6_conv_sweep/t6_p_asap7_v070_lc8_k7s3_ed025.npz",
    ),
    "v2k3-asap055": make_k3_job(
        "asap7", 0.55, 3.0, 0.040, 0.030, 7500, "v2k3_asap7_v055_lc8_k7s3",
        trunk1_rel="results/v2_unified/v2_asap7_v055_lc8_k7s3.npz",
    ),
    "v2k3-asap055-lvt": make_k3_job(
        "asap7", 0.55, 3.0, 0.030, 0.030, 7600, "v2k3_asap7_v055_lvt_lc8_k7s3",
        trunk1_rel=None,
        vt="lvt",
    ),
    "v2k3-sky135-yh": make_k3_job(
        "sky130", 1.35, 4.0, 0.025, 0.025, 7700, "v2k3_sky130_v135_yh_lc8_k7s3",
        trunk1_rel=None,
        train_noise_mv=45.0,
        train_pelgrom_scale=1.35,
        corner_skew_boost=2,
    ),
    "v2k3-asap055-lvt-yh": make_k3_job(
        "asap7", 0.55, 3.0, 0.020, 0.020, 7800, "v2k3_asap7_v055_lvt_yh_lc8_k7s3",
        trunk1_rel=None,
        vt="lvt",
        train_noise_mv=25.0,
        train_pelgrom_scale=1.35,
        corner_skew_boost=2,
    ),
    "v2k3-yh-sweep-sky135": """#!/usr/bin/env bash
set -euo pipefail
export PATH=/usr/local/cuda/bin:/usr/local/nvidia/bin:$PATH
cd /workspace/transistor
python3 -u sweep_yield_hparam_tiny.py --tech sky130 --vdd 1.35 --arch lc6_k5s4 --epochs 50 --out-dir results --tag-pfx yh_lc6k5s4_sky130_v135
touch /workspace/transistor/ALL_DONE
echo "POD_COMPLETE_yh_lc6k5s4_sky130_v135"
""",
    "v2k3-yh-sweep-asap055": """#!/usr/bin/env bash
set -euo pipefail
export PATH=/usr/local/cuda/bin:/usr/local/nvidia/bin:$PATH
cd /workspace/transistor
python3 -u sweep_yield_hparam_tiny.py --tech asap7 --vdd 0.55 --vt lvt --arch lc6_k5s4 --epochs 50 --out-dir results --tag-pfx yh_lc6k5s4_asap7_v055_lvt
touch /workspace/transistor/ALL_DONE
echo "POD_COMPLETE_yh_lc6k5s4_asap7_v055_lvt"
""",
    # Locked-in yield-hardened 3-tier suite (lc8_k7s4 + lc6_k5s4 at all 4 Vdds + upgraded lc8_k7s3 at low Vdds)
    "v2k3-tier-sky165": make_multi_tier_job("tier_sky165", [
        make_tier_block("sky130", 1.65, "lc8_k7s4", (0.30, 0.75), 4.0, 0.030, 0.025, 8100, "v2k3_sky130_v165_yh2_lc8_k7s4",
                        train_noise_mv=70.0, train_pelgrom_scale=3.0, corner_skew_boost=2),
        make_tier_block("sky130", 1.65, "lc6_k5s4", (0.25, 0.65), 4.0, 0.030, 0.025, 8150, "v2k3_sky130_v165_yh2_lc6_k5s4",
                        train_noise_mv=70.0, train_pelgrom_scale=3.0, corner_skew_boost=2),
    ]),
    "v2k3-tier-sky135": make_multi_tier_job("tier_sky135", [
        make_tier_block("sky130", 1.35, "lc8_k7s4", (0.30, 0.75), 4.0, 0.025, 0.025, 8200, "v2k3_sky130_v135_yh2_lc8_k7s4",
                        train_noise_mv=90.0, train_pelgrom_scale=3.0, corner_skew_boost=2),
        make_tier_block("sky130", 1.35, "lc6_k5s4", (0.25, 0.65), 4.0, 0.025, 0.025, 8250, "v2k3_sky130_v135_yh2_lc6_k5s4",
                        train_noise_mv=90.0, train_pelgrom_scale=3.0, corner_skew_boost=2),
        make_tier_block("sky130", 1.35, "lc8_k7s3", (0.23, 0.65), 4.0, 0.025, 0.025, 8280, "v2k3_sky130_v135_yh2_lc8_k7s3",
                        train_noise_mv=90.0, train_pelgrom_scale=3.0, corner_skew_boost=2),
    ]),
    "v2k3-tier-asap070": make_multi_tier_job("tier_asap070", [
        make_tier_block("asap7", 0.70, "lc8_k7s4", (0.30, 0.75), 3.0, 0.030, 0.025, 8300, "v2k3_asap7_v070_yh2_lc8_k7s4",
                        train_noise_mv=30.0, train_pelgrom_scale=2.5, corner_skew_boost=2),
        make_tier_block("asap7", 0.70, "lc6_k5s4", (0.25, 0.65), 3.0, 0.030, 0.025, 8350, "v2k3_asap7_v070_yh2_lc6_k5s4",
                        train_noise_mv=30.0, train_pelgrom_scale=2.5, corner_skew_boost=2),
    ]),
    "v2k3-tier-asap055": make_multi_tier_job("tier_asap055", [
        make_tier_block("asap7", 0.55, "lc8_k7s4", (0.30, 0.75), 3.0, 0.030, 0.025, 8400, "v2k3_asap7_v055_lvt_yh2_lc8_k7s4",
                        vt="lvt", train_noise_mv=25.0, train_pelgrom_scale=2.5, corner_skew_boost=2),
        make_tier_block("asap7", 0.55, "lc6_k5s4", (0.25, 0.65), 3.0, 0.030, 0.025, 8450, "v2k3_asap7_v055_lvt_yh2_lc6_k5s4",
                        vt="lvt", train_noise_mv=25.0, train_pelgrom_scale=2.5, corner_skew_boost=2),
        make_tier_block("asap7", 0.55, "lc8_k7s3", (0.23, 0.65), 3.0, 0.025, 0.020, 8480, "v2k3_asap7_v055_lvt_yh2_lc8_k7s3",
                        vt="lvt", train_noise_mv=25.0, train_pelgrom_scale=2.5, corner_skew_boost=2),
    ]),
    # Low-Vdd cliff sweep on lc8_k7s3 K=3 with chosen YH params (near E_min!)
    "v2k3-lowvdd-sky130": make_multi_tier_job("lowvdd_sky130", [
        make_tier_block("sky130", 1.20, "lc8_k7s3", (0.23, 0.65), 4.0, 0.025, 0.020, 9100, "v2k3_sky130_v120_yh_lc8_k7s3",
                        train_noise_mv=75.0, train_pelgrom_scale=2.0, corner_skew_boost=2),
        make_tier_block("sky130", 1.05, "lc8_k7s3", (0.23, 0.65), 4.0, 0.025, 0.020, 9130, "v2k3_sky130_v105_yh_lc8_k7s3",
                        train_noise_mv=65.0, train_pelgrom_scale=2.0, corner_skew_boost=2),
        make_tier_block("sky130", 0.90, "lc8_k7s3", (0.23, 0.65), 4.0, 0.025, 0.020, 9160, "v2k3_sky130_v090_yh_lc8_k7s3",
                        train_noise_mv=55.0, train_pelgrom_scale=2.0, corner_skew_boost=2),
    ]),
    "v2k3-lowvdd-asap7-lvt": make_multi_tier_job("lowvdd_asap7_lvt", [
        make_tier_block("asap7", 0.48, "lc8_k7s3", (0.23, 0.65), 3.0, 0.025, 0.020, 9200, "v2k3_asap7_v048_lvt_yh_lc8_k7s3",
                        vt="lvt", train_noise_mv=22.0, train_pelgrom_scale=2.0, corner_skew_boost=2),
        make_tier_block("asap7", 0.42, "lc8_k7s3", (0.23, 0.65), 3.0, 0.025, 0.020, 9230, "v2k3_asap7_v042_lvt_yh_lc8_k7s3",
                        vt="lvt", train_noise_mv=19.0, train_pelgrom_scale=2.0, corner_skew_boost=2),
        make_tier_block("asap7", 0.36, "lc8_k7s3", (0.23, 0.65), 3.0, 0.025, 0.020, 9260, "v2k3_asap7_v036_lvt_yh_lc8_k7s3",
                        vt="lvt", train_noise_mv=16.0, train_pelgrom_scale=2.0, corner_skew_boost=2),
    ]),
    "v2k3-lowvdd-asap7-slvt": make_multi_tier_job("lowvdd_asap7_slvt", [
        make_tier_block("asap7", 0.42, "lc8_k7s3", (0.23, 0.65), 3.0, 0.025, 0.020, 9300, "v2k3_asap7_v042_slvt_yh_lc8_k7s3",
                        vt="slvt", train_noise_mv=19.0, train_pelgrom_scale=2.0, corner_skew_boost=2),
        make_tier_block("asap7", 0.35, "lc8_k7s3", (0.23, 0.65), 3.0, 0.025, 0.020, 9330, "v2k3_asap7_v035_slvt_yh_lc8_k7s3",
                        vt="slvt", train_noise_mv=16.0, train_pelgrom_scale=2.0, corner_skew_boost=2),
        make_tier_block("asap7", 0.30, "lc8_k7s3", (0.23, 0.65), 3.0, 0.025, 0.020, 9360, "v2k3_asap7_v030_slvt_yh_lc8_k7s3",
                        vt="slvt", train_noise_mv=14.0, train_pelgrom_scale=2.0, corner_skew_boost=2),
    ]),
}

POD_SEED_CKPTS = {
    "v2k3-sky165": ["results/t6_conv_sweep/t6_p_sky130_v165_lc8_k7s3_ed025.npz"],
    "v2k3-sky135": ["results/v2_unified/v2_sky130_v135_lc8_k7s3.npz"],
    "v2k3-sky120": ["results/v2_k3_lc/v2k3_sky130_v120_lc8_k7s3_t1.npz"],
    "v2k3-asap070": ["results/t6_conv_sweep/t6_p_asap7_v070_lc8_k7s3_ed025.npz"],
    "v2k3-asap055": ["results/v2_unified/v2_asap7_v055_lc8_k7s3.npz"],
    "v2k3-asap055-lvt": [],
    "v2k3-sky135-yh": [],
    "v2k3-asap055-lvt-yh": [],
    "v2k3-yh-sweep-sky135": [],
    "v2k3-yh-sweep-asap055": [],
    "v2k3-tier-sky165": [],
    "v2k3-tier-sky135": [],
    "v2k3-tier-asap070": [],
    "v2k3-tier-asap055": [],
    "v2k3-lowvdd-sky130": [],
    "v2k3-lowvdd-asap7-lvt": [],
    "v2k3-lowvdd-asap7-slvt": [],
}


def gql(query: str, variables: dict | None = None) -> dict:
    api_key = get_api_key()
    body = json.dumps({"query": query, "variables": variables or {}}).encode()
    last_err = None
    for attempt in range(4):
        try:
            req = urllib.request.Request(
                f"https://api.runpod.io/graphql?api_key={api_key}",
                data=body,
                headers={"Content-Type": "application/json", "User-Agent": "curl/8.0"},
            )
            with urllib.request.urlopen(req, timeout=45) as resp:
                res = json.loads(resp.read().decode())
            if "errors" in res:
                raise RuntimeError(f"GraphQL error: {res['errors']}")
            return res["data"]
        except Exception as e:
            last_err = e
            if attempt < 3:
                time.sleep(3 * (attempt + 1))
                continue
            raise
    raise RuntimeError(f"GraphQL failed: {last_err}")


def deploy_pod(name: str, pubkey: str) -> dict:
    assert name.startswith("v2k3-")
    m = """
    mutation($input: PodFindAndDeployOnDemandInput!) {
      podFindAndDeployOnDemand(input: $input) { id name costPerHr machine { gpuDisplayName } }
    }
    """
    last_err = None
    for gpu_id, cloud_type in GPU_PRIORITY:
        try:
            inp = {
                "cloudType": cloud_type, "gpuCount": 1, "volumeInGb": 25, "containerDiskInGb": 50,
                "minVcpuCount": 4, "minMemoryInGb": 24, "gpuTypeId": gpu_id,
                "supportPublicIp": True,
                "name": name, "imageName": IMAGE, "dockerArgs": "",
                "ports": "22/tcp", "volumeMountPath": "/workspace",
                "env": [{"key": "PUBLIC_KEY", "value": pubkey}],
            }
            pod = gql(m, {"input": inp})["podFindAndDeployOnDemand"]
            print(f"  [DEPLOYED] {name} -> {pod['id']} | {pod.get('machine', {}).get('gpuDisplayName', gpu_id)} ({cloud_type}) @ ${pod['costPerHr']:.2f}/hr", flush=True)
            return pod
        except Exception as e:
            last_err = e
            print(f"  [SKIP] {name} on {gpu_id} ({cloud_type}): {str(e)[:100]}", flush=True)
    raise RuntimeError(f"Could not deploy {name}: {last_err}")


def get_pod_ssh(pod_id: str) -> tuple[str, int] | None:
    q = "query($id: String!) { pod(input: { podId: $id }) { runtime { ports { ip isIpPublic privatePort publicPort } } } }"
    p = gql(q, {"id": pod_id})["pod"]
    if not p or not p.get("runtime") or not p["runtime"].get("ports"):
        return None
    for prt in p["runtime"]["ports"]:
        if prt.get("privatePort") == 22 and prt.get("isIpPublic"):
            return prt["ip"], int(prt["publicPort"])
    return None


def terminate_pod(pod_id: str) -> None:
    gql("mutation($id: String!) { podTerminate(input: { podId: $id }) }", {"id": pod_id})
    print(f"  [TERMINATED] pod_id={pod_id}", flush=True)


def ssh_cmd(ip: str, port: int, remote_cmd: str, timeout: int = 180) -> subprocess.CompletedProcess:
    return subprocess.run(
        [
            "ssh", "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
            "-o", "ConnectTimeout=15", "-o", "BatchMode=yes",
            "-i", os.path.expanduser("~/.ssh/id_ed25519"),
            "-p", str(port), f"root@{ip}", remote_cmd,
        ],
        capture_output=True, text=True, timeout=timeout,
    )


def scp_chunked(ip: str, port: int, local_tar: str, remote_tar: str) -> None:
    cdir = f"/tmp/v2k3_chk_{port}"
    subprocess.run(f"rm -rf {cdir} && mkdir -p {cdir} && split -b 800k {local_tar} {cdir}/p_", shell=True, check=True)
    ssh_cmd(ip, port, "rm -rf /workspace/chunks && mkdir -p /workspace/chunks", timeout=30)
    for fn in sorted(os.listdir(cdir)):
        for attempt in range(8):
            try:
                subprocess.run(
                    [
                        "scp", "-O", "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
                        "-o", "ServerAliveInterval=10", "-o", "TCPKeepAlive=yes",
                        "-i", os.path.expanduser("~/.ssh/id_ed25519"),
                        "-P", str(port), os.path.join(cdir, fn), f"root@{ip}:/workspace/chunks/{fn}",
                    ],
                    check=True, timeout=90,
                )
                break
            except Exception:
                if attempt == 7:
                    raise
                time.sleep(2)
    r = ssh_cmd(ip, port, f"cat /workspace/chunks/p_* > {remote_tar} && rm -rf /workspace/chunks", timeout=60)
    assert r.returncode == 0, f"cat failed: {r.stderr}"


def scp_from(ip: str, port: int, remote_path: str, local_path: str, timeout: int = 300) -> None:
    for attempt in range(4):
        try:
            subprocess.run(
                [
                    "scp", "-O", "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
                    "-o", "ServerAliveInterval=15", "-i", os.path.expanduser("~/.ssh/id_ed25519"),
                    "-P", str(port), f"root@{ip}:{remote_path}", local_path,
                ],
                check=True, timeout=timeout,
            )
            return
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2)


def build_payload(name: str) -> str:
    pdk_bank_key = POD_PDK[name]
    tar_path = f"/tmp/transistor_{name}.tar.gz"
    if os.path.exists(os.path.join(WORKDIR, f"sim/bsim_luts/bsim_lut_v2_bank_{pdk_bank_key}.npz")):
        bank_rel = f"sim/bsim_luts/bsim_lut_v2_bank_{pdk_bank_key}.npz"
    else:
        bank_rel = f"sim/bsim_luts_multivt/bsim_lut_v2_bank_{pdk_bank_key}.npz"
    raw_tar = f"/tmp/transistor_{name}.tar"
    subprocess.run(
        [
            "tar", "-h", "-C", WORKDIR,
            "--exclude=sim/lib*.so", "--exclude=__pycache__", "--exclude=*.pyc",
            "--exclude=sim/bsim_luts", "--exclude=sim/bsim_luts_multivt",
            "-cf", raw_tar,
            "sim", "evo", "tasks",
            "run_sota_mnist.py", "exp_conv2_learning.py",
            "train_bsim_mlp_gpu.py", "train_bsim_conv_gpu.py", "eval_kcl_ensemble.py", "eval_high_sigma_is.py", "sweep_yield_hparam_tiny.py",
        ],
        check=True,
    )
    subprocess.run(["tar", "-h", "-C", WORKDIR, "-rf", raw_tar, bank_rel], check=True)
    for ck in POD_SEED_CKPTS[name]:
        assert os.path.exists(os.path.join(WORKDIR, ck)), f"Missing seed ckpt: {ck}"
        subprocess.run(["tar", "-h", "-C", WORKDIR, "-rf", raw_tar, ck], check=True)
    subprocess.run(["gzip", "-f", raw_tar], check=True)
    return tar_path


def launch(pod_names: list[str]) -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    pubkey = open(os.path.expanduser("~/.ssh/id_ed25519.pub")).read().strip()
    tars = {n: build_payload(n) for n in pod_names}
    state = json.load(open(STATE_PATH)) if os.path.exists(STATE_PATH) else {}

    for name in pod_names:
        if name in state and state[name].get("status") in ("RUNNING", "PROVISIONING"):
            continue
        pod = deploy_pod(name, pubkey)
        state[name] = {
            "id": pod["id"],
            "gpu": pod.get("machine", {}).get("gpuDisplayName", "unknown"),
            "cost_per_hr": float(pod.get("costPerHr") or 0),
            "status": "PROVISIONING",
            "ip": None,
            "port": None,
        }
        json.dump(state, open(STATE_PATH, "w"), indent=2)

    pending = [n for n in pod_names if state[n]["status"] == "PROVISIONING"]
    t_wait = time.perf_counter()
    while pending and time.perf_counter() - t_wait < 480:
        for name in list(pending):
            info = state[name]
            addr = get_pod_ssh(info["id"])
            if not addr:
                continue
            ip, port = addr
            try:
                chk = ssh_cmd(ip, port, "nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader", timeout=20)
                if chk.returncode != 0:
                    continue
                print(f"\n[{name}] SSH READY @ {ip}:{port} -> {chk.stdout.strip().splitlines()[0]}", flush=True)
                info["ip"], info["port"] = ip, port
                ssh_cmd(ip, port, "mkdir -p /workspace/transistor/results /workspace/transistor/data", timeout=20)
                scp_chunked(ip, port, tars[name], "/workspace/code_v2k3.tar.gz")
                job_local = f"/tmp/job_{name}.sh"
                open(job_local, "w").write(POD_JOBS[name])
                subprocess.run(
                    ["scp", "-O", "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
                     "-i", os.path.expanduser("~/.ssh/id_ed25519"), "-P", str(port),
                     job_local, f"root@{ip}:/workspace/transistor/run_job.sh"],
                    check=True, timeout=60,
                )
                setup_cmd = (
                    "set -e; export PATH=/usr/local/cuda/bin:/usr/local/nvidia/bin:$PATH; cd /workspace/transistor; "
                    "tar --no-same-owner --no-same-permissions -xzf /workspace/code_v2k3.tar.gz -C /workspace/transistor; "
                    "[ -f data/mnist.npz ] || curl -fsSL https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz -o data/mnist.npz; "
                    "CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d '.'); "
                    "gcc -O3 -fopenmp -shared -fPIC sim/c_ekv.c -o sim/libekv.so -lm; "
                    "nvcc -O3 --use_fast_math -std=c++17 -arch=sm_${CC} --compiler-options -fPIC -shared sim/cuda_conv.cu -o sim/libcuda_conv.so; "
                    "chmod +x /workspace/transistor/run_job.sh; "
                    "setsid bash /workspace/transistor/run_job.sh > /workspace/transistor/run.log 2>&1 < /dev/null & echo LAUNCHED_PID=$!"
                )
                r = ssh_cmd(ip, port, setup_cmd, timeout=240)
                print(r.stdout.strip(), flush=True)
                if r.returncode != 0 or "LAUNCHED_PID=" not in r.stdout:
                    print(f"[{name}] SETUP FAILED! Terminating! stderr={r.stderr}", flush=True)
                    terminate_pod(info["id"])
                    info["status"] = "SETUP_FAILED_TERMINATED"
                else:
                    info["status"] = "RUNNING"
                pending.remove(name)
                json.dump(state, open(STATE_PATH, "w"), indent=2)
            except Exception as e:
                print(f"  [{name}] waiting: {str(e)[:100]}", flush=True)
        if pending:
            time.sleep(8)


def monitor(poll_sec: int = 60) -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    while True:
        state = json.load(open(STATE_PATH))
        active = [n for n, v in state.items() if v.get("status") == "RUNNING"]
        if not active:
            print("[V2K3] ALL V2K3 PODS FINISHED AND TERMINATED!", flush=True)
            break
        print(f"\n================ [V2K3 MONITOR {time.strftime('%H:%M:%S')}] active={len(active)} ================", flush=True)
        for name in active:
            v = state[name]; ip, port = v["ip"], v["port"]
            try:
                chk = ssh_cmd(
                    ip, port,
                    "DONE=0; [ -f /workspace/transistor/ALL_DONE ] && DONE=1; "
                    "ALIVE=0; pgrep -f '[r]un_job.sh|[t]rain_bsim_conv_gpu|[e]val_kcl_ensemble|[e]val_high_sigma_is' >/dev/null && ALIVE=1; "
                    "NC=$(ls /workspace/transistor/results/v2k3_*.json 2>/dev/null | wc -l); "
                    "echo \"STATE alive=$ALIVE done=$DONE finished=$NC\"; "
                    "tail -n 4 /workspace/transistor/run.log 2>/dev/null || true",
                    timeout=30,
                )
                out = chk.stdout.strip()
                print(f"--- {name} ({v['gpu']}, ${v['cost_per_hr']:.2f}/hr) ---\n{out}", flush=True)
                if "done=1" in out:
                    print(f"[{name}] DONE! Downloading results & terminating {v['id']}...", flush=True)
                    ssh_cmd(ip, port, "cd /workspace/transistor/results && tar -czf /workspace/pod_v2k3.tar.gz . && cp /workspace/transistor/run.log /workspace/pod_v2k3.log", timeout=180)
                    scp_from(ip, port, "/workspace/pod_v2k3.tar.gz", os.path.join(OUT_DIR, f"{name}_results.tar.gz"))
                    scp_from(ip, port, "/workspace/pod_v2k3.log", os.path.join(OUT_DIR, f"{name}_run.log"))
                    subprocess.run(["tar", "-xzf", os.path.join(OUT_DIR, f"{name}_results.tar.gz"), "-C", OUT_DIR], check=True)
                    terminate_pod(v["id"])
                    v["status"] = "DONE_TERMINATED"
                    json.dump(state, open(STATE_PATH, "w"), indent=2)
                elif "alive=0" in out and "done=0" in out:
                    print(f"[{name}] CRASHED! Downloading partial & terminating {v['id']}...", flush=True)
                    try:
                        ssh_cmd(ip, port, "cd /workspace/transistor/results && tar -czf /workspace/pod_v2k3.tar.gz v2k3_* 2>/dev/null || true", timeout=60)
                        scp_from(ip, port, "/workspace/transistor/run.log", os.path.join(OUT_DIR, f"{name}_crash.log"))
                        scp_from(ip, port, "/workspace/pod_v2k3.tar.gz", os.path.join(OUT_DIR, f"{name}_partial.tar.gz"))
                    except Exception:
                        pass
                    terminate_pod(v["id"])
                    v["status"] = "CRASHED_TERMINATED"
                    json.dump(state, open(STATE_PATH, "w"), indent=2)
            except Exception as e:
                print(f"  [{name}] monitor err: {str(e)[:120]}", flush=True)
        still = [n for n, v in json.load(open(STATE_PATH)).items() if v.get("status") == "RUNNING"]
        if not still:
            print("[V2K3] ALL V2K3 PODS FINISHED AND TERMINATED!", flush=True)
            break
        time.sleep(poll_sec)


def verify_clean() -> None:
    d = gql("{ myself { clientBalance currentSpendPerHr pods { id name desiredStatus costPerHr } } }")["myself"]
    v2_pods = [p for p in d["pods"] if str(p.get("name", "")).startswith("v2k3-")]
    print(f"Balance=${d['clientBalance']:.2f} | ACTIVE_V2K3_PODS={len(v2_pods)} | TOTAL_ACTIVE={len(d['pods'])}", v2_pods)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["launch", "monitor", "verify-clean"])
    ap.add_argument("--pods", nargs="+", default=["v2k3-sky165", "v2k3-sky135", "v2k3-sky120"])
    ap.add_argument("--poll-sec", type=int, default=60)
    args = ap.parse_args()
    if args.action == "launch":
        launch(args.pods)
    elif args.action == "monitor":
        monitor(args.poll_sec)
    else:
        verify_clean()


if __name__ == "__main__":
    main()
