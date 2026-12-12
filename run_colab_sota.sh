#!/usr/bin/env bash
set -euo pipefail

COLAB="/home/matt/compression/.colab_venv/bin/colab"
SESSION="${1:-transistor_lenet96}"
GPU_LIST="${2:-L4 A100 H100}"
PDK_LIST="${3:-asap7 sky130 freepdk45}"
WORKDIR="/home/matt/transistor"
OUT_TAR="$WORKDIR/results/colab_${SESSION}_results.tar.gz"
STARTED=0

TMPDIR_CL=$(mktemp -d /tmp/transistor_colab_XXXXXX)

cat > "$TMPDIR_CL/health.py" << 'PYEOF'
import subprocess
out = subprocess.check_output(['nvidia-smi', '--query-gpu=name,compute_cap,memory.total', '--format=csv,noheader']).decode().strip()
print('KERNEL_OK', out, flush=True)
PYEOF

cat > "$TMPDIR_CL/mkdir_res.py" << 'PYEOF'
import os
os.makedirs('/content/transistor/results', exist_ok=True)
print('DIR_OK', flush=True)
PYEOF

cat > "$TMPDIR_CL/pack_res.py" << 'PYEOF'
import subprocess
subprocess.run(['tar', '-czf', '/content/out_results.tar.gz', '-C', '/content/transistor/results', '.'], check=False)
print('PACKED_RESULTS', flush=True)
PYEOF

cat > "$TMPDIR_CL/compile.py" << 'PYEOF'
import subprocess, sys
subprocess.run(['tar', '-xzf', '/content/payload.tar.gz', '-C', '/content/transistor'], check=True)
cc = subprocess.check_output(['nvidia-smi', '--query-gpu=compute_cap', '--format=csv,noheader']).decode().strip().splitlines()[0].replace('.', '')
arch = f'sm_{cc}'
print(f'Compiling libekv.so + libcuda_conv.so for {arch} (py={sys.executable})...', flush=True)
subprocess.run([
    'gcc', '-O3', '-fopenmp', '-shared', '-fPIC',
    '/content/transistor/sim/c_ekv.c', '-o', '/content/transistor/sim/libekv.so', '-lm'
], check=True)
subprocess.run([
    'nvcc', '-O3', '-std=c++17', f'-arch={arch}',
    '--compiler-options', '-fPIC', '-shared',
    '/content/transistor/sim/cuda_conv.cu', '-o', '/content/transistor/sim/libcuda_conv.so'
], check=True)
# Smoke-test imports and shared library load before starting long runs
p = subprocess.run([sys.executable, '-u', '-c', "import sys; sys.path.insert(0,'/content/transistor'); import run_sota_mnist; from sim.cuda_conv_sim import _get_lib; _get_lib(); print('SMOKE_OK', flush=True)"], capture_output=True, text=True)
print(p.stdout, end='', flush=True)
if p.returncode != 0:
    print(p.stderr, flush=True)
    raise RuntimeError(f'Smoke test failed with code {p.returncode}')
print('COLAB_COMPILED_OK', arch, flush=True)
PYEOF

download_results() {
    set +e
    timeout 90 "$COLAB" --auth=adc exec -s "$SESSION" --timeout 60 -f "$TMPDIR_CL/pack_res.py" || true
    timeout 180 "$COLAB" --auth=adc download -s "$SESSION" /content/out_results.tar.gz "$OUT_TAR" || true
    if [ -f "$OUT_TAR" ]; then
        tar -xzf "$OUT_TAR" -C "$WORKDIR/results" || true
        echo "[COLAB] Synced checkpoints into $WORKDIR/results"
    fi
}

cleanup() {
    set +e
    if [ "$STARTED" -eq 1 ]; then
        echo "[CLEANUP] Downloading results from $SESSION..."
        download_results
        echo "[CLEANUP] Stopping Colab session $SESSION..."
        timeout 60 "$COLAB" --auth=adc stop -s "$SESSION" || true
    fi
    rm -rf "$TMPDIR_CL" || true
    "$COLAB" --auth=adc usage || true
}
trap cleanup EXIT

echo "[COLAB] Packing $WORKDIR payload (code + mnist.npz)..."
PAYLOAD="$TMPDIR_CL/payload.tar.gz"
tar -C "$WORKDIR" \
    --exclude='sim/lib*.so' \
    --exclude='__pycache__' \
    --exclude='*.pyc' \
    --exclude='results/*' \
    -czf "$PAYLOAD" \
    sim evo tasks run_sota_mnist.py data/mnist.npz
ls -lh "$PAYLOAD"

for GPU in $GPU_LIST; do
    echo "[COLAB] Allocating $SESSION on --gpu $GPU..."
    if timeout 180 "$COLAB" --auth=adc new -s "$SESSION" --gpu "$GPU"; then
        STARTED=1
        sleep 5
        if timeout 45 "$COLAB" --auth=adc exec -s "$SESSION" --timeout 35 -f "$TMPDIR_CL/health.py"; then
            break
        fi
        echo "[COLAB] Health check failed on $GPU, releasing..."
        timeout 30 "$COLAB" --auth=adc stop -s "$SESSION" || true
        STARTED=0
    fi
done
[ "$STARTED" -eq 1 ] || { echo "No healthy Colab GPU allocated"; exit 1; }

"$COLAB" --auth=adc exec -s "$SESSION" --timeout 60 -f "$TMPDIR_CL/mkdir_res.py"
echo "[COLAB] Uploading payload..."
"$COLAB" --auth=adc upload -s "$SESSION" "$PAYLOAD" /content/payload.tar.gz

echo "[COLAB] Extracting & compiling libcuda_conv.so natively on Colab GPU..."
"$COLAB" --auth=adc exec -s "$SESSION" --timeout 180 -f "$TMPDIR_CL/compile.py"

for PDK in $PDK_LIST; do
    echo "[COLAB] Running Wave 6 SOTA 2-Conv LeNet16_96 on ${PDK} (1024-pop Per-Class ES + shift-aug + Vdd-reinit + Hybrid)..."
    cat > "$TMPDIR_CL/run_${PDK}.py" << PYEOF
import subprocess, sys
pdk = '${PDK}'
print('\n================================================================================', flush=True)
print(f'  WAVE 6 (COLAB GPU): {pdk.upper()} 2-Conv LeNet16_96 (pairs=512 / 1024-pop + shift-aug + Vdd-reinit + Hybrid)', flush=True)
print('================================================================================', flush=True)
cmd = [
    sys.executable, '-u', '/content/transistor/run_sota_mnist.py',
    '--pdk', pdk, '--arch', 'lenet16_96',
    '--kmeans-conv', '--pvt-ridge-init', '60000', '--pvt-ridge-keep', '0.75',
    '--per-class-es', '--freeze-prefix', '--shift-aug', '1',
    '--steps', '1600', '--pairs', '512', '--per-class-batch', '16',
    '--lr', '0.06', '--sigma', '0.10',
    '--logit-start', '8.0', '--logit-end', '11.5',
    '--trunk-ew', '0.003', '--trunk-dw', '0.004',
    '--fork-children', '--vdd-children', '--vdd-reinit',
    '--child-steps', '240',
    '--hybrid-untile', '--hybrid-steps', '100', '--hybrid-pairs', '48',
    '--test-corners', '20',
    '--save-prefix', f'/content/transistor/results/{pdk}_lenet16_96',
    '--seed', '0', '--log-every', '200',
]
proc = subprocess.Popen(cmd, cwd='/content/transistor', stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
assert proc.stdout is not None
for line in proc.stdout:
    print(line, end='', flush=True)
rc = proc.wait()
if rc != 0:
    raise RuntimeError(f'run_sota_mnist exited with code {rc}')
print(f'DONE_{pdk.upper()}_LENET16_96', flush=True)
PYEOF
    "$COLAB" --auth=adc exec -s "$SESSION" --timeout 1800 -f "$TMPDIR_CL/run_${PDK}.py"
    download_results
done
echo "ALL_COLAB_LENET16_96_DONE"
