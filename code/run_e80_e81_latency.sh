#!/usr/bin/env bash
# E80 (clean PyTorch cross-encoder latency/memory) + E81 (vLLM continuous-batching
# benchmark of the trained 0.5B cross-encoder) on one exclusive idle RTX 3090.
# Run from Git Bash on Windows; E80 uses the local gooserag conda env, E81 uses
# WSL Ubuntu /root/vllm_venv (vLLM 0.31.0).
set -euo pipefail
export MSYS_NO_PATHCONV=1
export MSYS2_ARG_CONV_EXCL="*"

PY="E:/miniconda3/envs/gooserag/python.exe"
CODE="E:/GooseRAG/code/rog_qa_1127"
REL="E:/GooseRAG/_release/results"
mkdir -p "$REL/e80_clean"
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1

wait_idle () {
  for i in $(seq 1 180); do
    USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')
    NPROC=$(powershell -NoProfile -Command "@(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -like '*_e80_clean_latency*' -or \$_.CommandLine -like '*_e81_vllm_qwen*' }).Count" 2>/dev/null | tr -d '\r')
    if [ "${USED:-99999}" -lt 1500 ] && [ "${NPROC:-1}" = "0" ]; then
      return 0
    fi
    sleep 5
  done
  echo "GPU did not become idle" >&2
  exit 1
}

echo "=== E80: clean per-process PyTorch latency (warmup=10, R=3, no_grad) ==="
if [ "${SKIP_E80:-0}" != "1" ]; then
  for arm in ours bert_path bert_plain t5_path qwen_path; do
    wait_idle
    W=10
    if [ "$arm" = "ours" ]; then W=50; fi
    echo "--- arm $arm (warmup=$W) ---"
    "$PY" -u "$CODE/_e80_clean_latency.py" --arm "$arm" --warmup "$W" --repeats 3 \
      --outdir "$REL/e80_clean" > "$REL/e80_clean/${arm}.log" 2>&1
    grep -E "K[0-9]+_bs|saved" "$REL/e80_clean/${arm}.log" || tail -5 "$REL/e80_clean/${arm}.log"
    rm -f "$REL/e80_clean/${arm}.log"
    sleep 2
  done
else
  echo "SKIP_E80=1: using pre-staged E80 JSONs in $REL/e80_clean (still runs idle check before E81)"
fi

# Verify script sha256 of exported model dir exists
if [ ! -f "E:/GooseRAG/models/qwen25-0.5b-path-cls/export_meta.json" ]; then
  "$PY" "$CODE/_e81_export_qwen_cls.py"
fi

echo "=== E81: vLLM 0.31 continuous batching (WSL) ==="
# Remove logs from release staging later; write directly to results root
wait_idle
wsl -d Ubuntu -- /root/vllm_venv/bin/python -u /mnt/e/GooseRAG/code/rog_qa_1127/_e81_vllm_qwen.py \
  --gpu-mem-util 0.25 --max-num-seqs 256 --repeats 3 --enforce-eager --parity \
  --out /mnt/e/GooseRAG/_release/results/e81_vllm_qwen_mn256.json \
  > /e/GooseRAG/data/rog_qa/_e81_vllm_mn256.log 2>&1
tail -30 /e/GooseRAG/data/rog_qa/_e81_vllm_mn256.log

wait_idle
wsl -d Ubuntu -- /root/vllm_venv/bin/python -u /mnt/e/GooseRAG/code/rog_qa_1127/_e81_vllm_qwen.py \
  --gpu-mem-util 0.50 --max-num-seqs 1024 --repeats 3 --enforce-eager \
  --out /mnt/e/GooseRAG/_release/results/e81_vllm_qwen_mn1024.json \
  > /e/GooseRAG/data/rog_qa/_e81_vllm_mn1024.log 2>&1
tail -20 /e/GooseRAG/data/rog_qa/_e81_vllm_mn1024.log

echo "ALL_DONE_E80_E81"
