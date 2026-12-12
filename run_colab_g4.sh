#!/usr/bin/env bash
set -euo pipefail

COLAB="/home/matt/compression/.colab_venv/bin/colab"
SESSION="${1:-transistor_g4_pro}"
PDK_LIST="${2:-asap7 freepdk45 sky130}"
WORKDIR="/home/matt/transistor"
TMPD=$(mktemp -d /tmp/transistor_g4_XXXXXX)

# Pack payload
PAYLOAD="$TMPD/payload.tar.gz"
tar -C "$WORKDIR" \
    --exclude='sim/lib*.so' \
    --exclude='__pycache__' \
    --exclude='*.pyc' \
    --exclude='results/*' \
    -czf "$PAYLOAD" \
    sim evo tasks run_sota_mnist.py data/mnist.npz

cat > "$TMPD/health.py" << 'PYEOF'
import subprocess
out = subprocess.check_output(['nvidia-smi', '--query-gpu=name,compute_cap,memory.total', '--format=csv,noheader']).decode().strip()
print('KERNEL_OK', out, flush=True)
PYEOF

cat > "$TMPD/compile.py" << 'PYEOF'
import os, subprocess, sys
os.makedirs('/content/transistor/results', exist_ok=True)
subprocess.run(['tar', '-xzf', '/content/payload.tar.gz', '-C', '/content/transistor'], check=True)
cc = subprocess.check_output(['nvidia-smi', '--query-gpu=compute_cap', '--format=csv,noheader']).decode().strip().splitlines()[0].replace('.', '')
arch = f'sm_{cc}'
print(f'Compiling libekv.so + libcuda_conv.so for {arch}...', flush=True)
subprocess.run(['gcc', '-O3', '-fopenmp', '-shared', '-fPIC', '/content/transistor/sim/c_ekv.c', '-o', '/content/transistor/sim/libekv.so', '-lm'], check=True)
subprocess.run(['nvcc', '-O3', '-std=c++17', f'-arch={arch}', '--compiler-options', '-fPIC', '-shared', '/content/transistor/sim/cuda_conv.cu', '-o', '/content/transistor/sim/libcuda_conv.so'], check=True)
p = subprocess.run([sys.executable, '-u', '-c', "import sys; sys.path.insert(0,'/content/transistor'); import run_sota_mnist; from sim.cuda_conv_sim import _get_lib; _get_lib(); print('COLAB_SMOKE_OK', flush=True)"], capture_output=True, text=True)
print(p.stdout, end='', flush=True)
if p.returncode != 0:
    print(p.stderr, flush=True)
    raise RuntimeError('Smoke failed')
PYEOF

cat > "$TMPD/launch_bg.py" << PYEOF
import os, subprocess
script = r"""#!/usr/bin/env bash
set -euo pipefail
cd /content/transistor
for PDK in ${PDK_LIST}; do
  echo "================================================================================"
  echo "  WAVE 6 (COLAB G4/A100): \${PDK^^} 2-Conv LeNet16_96 (pairs=512 / k_pvt=2 + shift-aug + Vdd-reinit + Hybrid)"
  echo "================================================================================"
  python3 -u /content/transistor/run_sota_mnist.py \\
    --pdk "\$PDK" --arch lenet16_96 \\
    --kmeans-conv --pvt-ridge-init 60000 --pvt-ridge-keep 0.75 \\
    --per-class-es --freeze-prefix --shift-aug 1 --k-pvt 2 \\
    --steps 1600 --pairs 512 --per-class-batch 16 \\
    --lr 0.06 --sigma 0.10 \\
    --logit-start 8.0 --logit-end 11.5 \\
    --trunk-ew 0.003 --trunk-dw 0.004 \\
    --fork-children --vdd-children --vdd-reinit \\
    --child-steps 240 \\
    --hybrid-untile --hybrid-steps 120 --hybrid-pairs 64 \\
    --test-corners 20 \\
    --save-prefix "/content/transistor/results/\${PDK}_lenet16_96_pro" \\
    --seed 1 --log-every 200
  echo "DONE_PDK_\${PDK}"
done
touch /content/transistor/ALL_DONE
echo "ALL_G4_PRO_COMPLETE"
"""
with open('/content/transistor/run_all.sh', 'w') as f:
    f.write(script)
os.chmod('/content/transistor/run_all.sh', 0o755)
with open('/content/transistor/run.log', 'w') as lf:
    p = subprocess.Popen(['nohup', 'bash', '/content/transistor/run_all.sh'], stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
print(f"LAUNCHED_BG_PID={p.pid}", flush=True)
PYEOF

cat > "$TMPD/poll.py" << 'PYEOF'
import os, subprocess
done = os.path.exists('/content/transistor/ALL_DONE')
ps = subprocess.run(['pgrep', '-f', 'run_all.sh|run_sota_mnist.py'], capture_output=True, text=True).stdout.strip()
alive = bool(ps)
lines = open('/content/transistor/run.log').read().splitlines() if os.path.exists('/content/transistor/run.log') else []
print(f"STATE alive={int(alive)} done={int(done)} nlines={len(lines)}", flush=True)
for ln in lines[-20:]:
    print("  | " + ln, flush=True)
res = sorted(os.listdir('/content/transistor/results')) if os.path.isdir('/content/transistor/results') else []
print(f"CKPTS count={len(res)} files={res[-6:]}", flush=True)
PYEOF

cat > "$TMPD/pack.py" << 'PYEOF'
import subprocess
subprocess.run(['tar', '-czf', '/content/out_results.tar.gz', '-C', '/content/transistor/results', '.'], check=False)
print('PACKED_OK', flush=True)
PYEOF

STARTED=0
for round in 1 2 3 4 5 6 7 8 9 10 11 12; do
    for GPU in G4; do
        echo "[G4-ONLY round=$round] Trying $SESSION on --gpu $GPU..."
        if timeout 150 "$COLAB" --auth=adc new -s "$SESSION" --gpu "$GPU"; then
            sleep 5
            if timeout 60 "$COLAB" --auth=adc exec -s "$SESSION" --timeout 45 -f "$TMPD/health.py"; then
                STARTED=1
                break 2
            fi
            echo "[G4/A100] Health check failed on $GPU, releasing..."
            timeout 45 "$COLAB" --auth=adc stop -s "$SESSION" || true
        fi
    done
    echo "[G4/A100] Round $round full — waiting 90s before next check..."
    sleep 90
done

if [ "$STARTED" -ne 1 ]; then
    echo "[G4/A100] No G4/A100 became available after 6 rounds."
    rm -rf "$TMPD"
    exit 1
fi

echo "[G4/A100] Uploading payload..."
for try in 1 2 3; do
    if timeout 120 "$COLAB" --auth=adc upload -s "$SESSION" "$PAYLOAD" /content/payload.tar.gz; then
        break
    fi
    sleep 5
done

echo "[G4/A100] Compiling & smoke-testing..."
for try in 1 2 3; do
    if timeout 180 "$COLAB" --auth=adc exec -s "$SESSION" --timeout 150 -f "$TMPD/compile.py"; then
        break
    fi
    sleep 5
done

echo "[G4/A100] Launching detached nohup runner..."
for try in 1 2 3; do
    if timeout 60 "$COLAB" --auth=adc exec -s "$SESSION" --timeout 45 -f "$TMPD/launch_bg.py"; then
        break
    fi
    sleep 5
done

sync_ckpts() {
    set +e
    timeout 60 "$COLAB" --auth=adc exec -s "$SESSION" --timeout 45 -f "$TMPD/pack.py" >/dev/null 2>&1 || true
    timeout 180 "$COLAB" --auth=adc download -s "$SESSION" /content/out_results.tar.gz "$WORKDIR/results/colab_${SESSION}_results.tar.gz" >/dev/null 2>&1 || true
    if [ -f "$WORKDIR/results/colab_${SESSION}_results.tar.gz" ]; then
        tar -xzf "$WORKDIR/results/colab_${SESSION}_results.tar.gz" -C "$WORKDIR/results" || true
    fi
}

LAST_CKPT_CNT=0
while true; do
    sleep 60
    OUT=$(timeout 60 "$COLAB" --auth=adc exec -s "$SESSION" --timeout 45 -f "$TMPD/poll.py" 2>&1 || echo "POLL_RETRY")
    echo "=== [COLAB G4/A100 $(date +%H:%M:%S)] ==="
    echo "$OUT"
    CUR_CNT=$(echo "$OUT" | grep -oE 'CKPTS count=[0-9]+' | tail -n1 | cut -d= -f2 || echo "0")
    if [ -n "$CUR_CNT" ] && [ "$CUR_CNT" -gt "$LAST_CKPT_CNT" ]; then
        echo "[G4/A100] Syncing $CUR_CNT checkpoints locally..."
        sync_ckpts
        LAST_CKPT_CNT="$CUR_CNT"
    fi
    if echo "$OUT" | grep -q "STATE alive=0 done=1"; then
        echo "[G4/A100] ALL_DONE — final sync & stopping session!"
        sync_ckpts
        timeout 60 "$COLAB" --auth=adc stop -s "$SESSION" || true
        "$COLAB" --auth=adc usage || true
        rm -rf "$TMPD"
        break
    elif echo "$OUT" | grep -q "STATE alive=0 done=0"; then
        echo "[G4/A100] Process exited early (NOT stopping live GPU yet so we can inspect/recover!)"
        sync_ckpts
        break
    fi
done
