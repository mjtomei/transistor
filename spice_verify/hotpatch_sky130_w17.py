#!/usr/bin/env python3
"""Hot-patch SkyWater fs/sf swap + physical bank_dvth matching onto the 2 SKY130A RunPod pods."""
import json, os, subprocess
from concurrent.futures import ThreadPoolExecutor

state = json.load(open("/home/matt/transistor/results/runpod_wave17_state.json"))
key = os.path.expanduser("~/.ssh/id_ed25519")


def patch_sky(name: str) -> None:
    v = state[name]
    ip, port = v["ip"], v["port"]
    ssh_base = [
        "ssh", "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
        "-o", "BatchMode=yes", "-i", key, "-p", str(port), f"root@{ip}",
    ]
    scp_base = [
        "scp", "-O", "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
        "-i", key, "-P", str(port),
    ]
    subprocess.run(ssh_base + ["pkill -f '[e]xp_conv2_learning' || true; pkill -f '[r]un_job.sh' || true; rm -f /workspace/transistor/ALL_DONE"], check=True, timeout=30)
    subprocess.run(scp_base + ["/home/matt/transistor/sim/cuda_conv_sim.py", f"root@{ip}:/workspace/transistor/sim/cuda_conv_sim.py"], check=True, timeout=60)
    # Chunk-upload the 20MB fixed SKY130 bank
    cdir = f"/tmp/skyfix_{port}"
    subprocess.run(f"rm -rf {cdir} && mkdir -p {cdir} && split -b 4000k /home/matt/transistor/sim/bsim_luts/bsim_lut_v2_bank_sky130_lvt.npz {cdir}/p_", shell=True, check=True)
    subprocess.run(ssh_base + ["rm -rf /workspace/skychk && mkdir -p /workspace/skychk"], check=True, timeout=30)
    for fn in sorted(os.listdir(cdir)):
        subprocess.run(scp_base + [os.path.join(cdir, fn), f"root@{ip}:/workspace/skychk/{fn}"], check=True, timeout=180)
    subprocess.run(ssh_base + ["cat /workspace/skychk/p_* > /workspace/transistor/sim/bsim_luts/bsim_lut_v2_bank_sky130_lvt.npz && rm -rf /workspace/skychk"], check=True, timeout=60)

    if name == "w17_sky130_sweep":
        # Verify die 1 & die 18 on existing w17_sky130_s1_ew10_dw10 BEFORE relaunching!
        chk = (
            "cd /workspace/transistor && python3 -u -c \""
            "import numpy as np; from sim.cuda_conv_sim import CudaConvNet, CudaConvRunner, set_bsim_lut; "
            "from sim.ekv import get_pdk, sample_pvt; from run_sota_mnist import ARCH_ZOO; from tasks.mnist import load_mnist; "
            "ds=load_mnist(28); tech=get_pdk('sky130', vdd_nom=1.65); "
            "set_bsim_lut('sim/bsim_luts/bsim_lut_v2_bank_sky130_lvt.npz', sigma_sim_v=0.004, t_settle_mult=3.4); "
            "ck=np.load('results/w17_sky130_s1_ew10_dw10.npz'); net=CudaConvNet.create('v', (1,28,28), ARCH_ZOO['lenet16_64'], np.random.default_rng(1), tech=tech); "
            "net.active[:]=ck['active']; net.log_w[:]=ck['log_w']; net.log_l[:]=ck['log_l']; net.refresh_wire_parasitics(); "
            "rn=CudaConvRunner(net); pvt=sample_pvt(np.random.default_rng(99999), n_corners=20, n_devices=1, tech=tech); "
            "r=rn.eval_batch(ds.x_test[:1000], ds.y_test[:1000], pvt, pvt_seed=99999, logit_scale=13.0); "
            "print(f'[VERIFIED SKY130 FIX] mean={r[\\\"acc\\\"][0]*100:.2f}% worst={r[\\\"worst_acc\\\"][0]*100:.2f}% conv={r[\\\"conv\\\"][0]*100:.1f}%'); rn.close()\""
        )
        rv = subprocess.run(ssh_base + [chk], capture_output=True, text=True, timeout=90)
        print(rv.stdout.strip(), rv.stderr.strip()[-200:], flush=True)

    # Relaunch cleanly
    cmd = (
        "set -e; export PATH=/usr/local/cuda/bin:/usr/local/nvidia/bin:$PATH; cd /workspace/transistor; "
        "rm -f results/w17_*; "
        "nohup bash /workspace/transistor/run_job.sh > /workspace/transistor/run.log 2>&1 < /dev/null & "
        "echo SKY_PATCHED_PID=$!"
    )
    r = subprocess.run(ssh_base + [cmd], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0 and "SKY_PATCHED_PID=" in r.stdout, f"{name} failed: {r.stderr}"
    print(f"  [SKY130 PATCHED & RELAUNCHED] {name} -> {r.stdout.strip().splitlines()[-1]}", flush=True)


with ThreadPoolExecutor(max_workers=2) as ex:
    for f in [ex.submit(patch_sky, "w17_sky130_sweep"), ex.submit(patch_sky, "w17_sky130_s2s3")]:
        f.result()
