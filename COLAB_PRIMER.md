# Colab CLI Primer (from `/home/matt/compression`)

Quick reference for spinning up and managing Colab GPU slots alongside our active runs. *(Also: the repo directory you asked about is `/home/matt/compression`, not `/home/matt/compressor`.)*

---

## 1. Binary & Authentication

- **CLI binary:** `/home/matt/compression/.colab_venv/bin/colab` (`colab-cli 0.8.0`)
- **Required auth flag:** Always pass **`--auth=adc`** *before* the subcommand (uses pre-configured Application Default Credentials — no interactive OAuth needed):
  ```bash
  COLAB="/home/matt/compression/.colab_venv/bin/colab"
  "$COLAB" --auth=adc usage
  "$COLAB" --auth=adc sessions
  ```
- **Current account state:** `~2,354` compute units available; `1` active session (`hf150_qwen3gdn`, A100 @ `9.59 CU/hr`).
  - **Namespace your sessions** (e.g., `transistor_resmlp128`) and **never `stop` non-`transistor_*` sessions**.

---

## 2. Core Commands

| Action | Command |
| :--- | :--- |
| **Allocate GPU** | `"$COLAB" --auth=adc new -s <NAME> --gpu A100` *(tiers: `T4`, `L4`, `G4`, `A100`, `H100`; optional `--high-mem`; also `--tpu V5E1\|V6E1`)* |
| **List active sessions** | `"$COLAB" --auth=adc sessions` |
| **Check CU balance/rate** | `"$COLAB" --auth=adc usage` |
| **Upload file** | `"$COLAB" --auth=adc upload -s <NAME> ./local.py /content/local.py` |
| **Run Python snippet** | `"$COLAB" --auth=adc exec -s <NAME> --timeout 60 -c "import torch; print(torch.cuda.get_device_name(0), flush=True)"` |
| **Run Python file** | `"$COLAB" --auth=adc exec -s <NAME> --timeout 2400 -f ./driver.py` |
| **Download file** | `"$COLAB" --auth=adc download -s <NAME> /content/results.json ./results.json` |
| **Stop & release VM** | `"$COLAB" --auth=adc stop -s <NAME>` |
| **Interactive SSH (optional)** | `"$COLAB" --auth=adc ssh -s <NAME>` |
| **Bundled docs/skill** | `"$COLAB" readme` / `"$COLAB" skill` |

---

## 3. Battle-Tested Patterns & Gotchas

1. **Always wrap runs in `trap cleanup EXIT`:** Download partial/final results and call `timeout 60 "$COLAB" --auth=adc stop -s "$SESSION"` on exit so failed/cancelled scripts never leak idle GPU units.
2. **Proxy/kernel health check after `new`:** Freshly allocated runtimes occasionally stall during proxy/TLS warmup. Sleep `5s`, then run a 45s-capped `exec` health check (up to 2 attempts); if it fails, `stop` immediately and try the next GPU tier (e.g., `A100 -> L4 -> H100`).
3. **Create remote parent dirs before `upload`:** `upload` won't `mkdir -p` automatically — run `exec -c "import os; os.makedirs('/content/subdir', exist_ok=True)"` first.
4. **Always `flush=True` in training loops:** `--timeout` on `exec` triggers if stdout stays silent. Flush progress every step/epoch.
5. **Check VRAM dynamically:** `T4` = `15 GB`, `L4` = `22.5 GB`, `A100` = `40 GB` (or `80 GB` with `--high-mem`), `H100` = `80 GB`.
6. **Upload small code/data, or generate/pull large datasets on-VM:** Colab data-center download bandwidth is much faster than uploading multi-GB files over local uplink; for modest datasets (`<100 MB`), `tar.gz` + `upload` + untar via `exec` is very fast.

---

## 4. Minimal Copy-Pasteable Launcher Skeleton

Full production examples live at `/home/matt/compression/run_colab_150m.sh` and `/home/matt/compression/run_colab_highrecall.sh`. Minimal template:

```bash
#!/usr/bin/env bash
set -euo pipefail

COLAB="/home/matt/compression/.colab_venv/bin/colab"
SESSION="${1:-transistor_gpu1}"
GPU_LIST="${2:-A100 L4 H100}"
STARTED=0

cleanup() {
    set +e
    if [ "$STARTED" -eq 1 ]; then
        timeout 60 "$COLAB" --auth=adc download -s "$SESSION" /content/out.json ./out.json || true
        timeout 60 "$COLAB" --auth=adc stop -s "$SESSION" || true
    fi
    "$COLAB" --auth=adc usage || true
}
trap cleanup EXIT

for GPU in $GPU_LIST; do
    if "$COLAB" --auth=adc new -s "$SESSION" --gpu "$GPU"; then
        STARTED=1
        sleep 5
        if timeout 45 "$COLAB" --auth=adc exec -s "$SESSION" --timeout 35 \
            -c "import torch; print('KERNEL_OK', torch.cuda.get_device_name(0), flush=True)"; then
            break
        fi
        timeout 30 "$COLAB" --auth=adc stop -s "$SESSION" || true
        STARTED=0
    fi
done
[ "$STARTED" -eq 1 ] || { echo "No healthy GPU allocated"; exit 1; }

"$COLAB" --auth=adc upload -s "$SESSION" ./train.py /content/train.py
"$COLAB" --auth=adc exec -s "$SESSION" --timeout 2400 -f ./train.py
```
