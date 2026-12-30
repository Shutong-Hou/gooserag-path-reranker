#!/bin/bash
set -u
export GOOSERAG_ROGQA='E:\GooseRAG\data\rog_qa'
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY="E:/miniconda3/envs/gooserag/python.exe"
CODE="E:/GooseRAG/code/rog_qa_1127"
D="E:/GooseRAG/data/rog_qa"
M="E:/GooseRAG/models"
LOG="$D/_e64_qwen_plain_v2.log"
echo "[$(date +%H:%M:%S)] start qwen plain twin v2 (matched loader, seed 42, no path)" >> "$LOG"
"$PY" "$CODE/ext_rerank.py" train --model "$M/Qwen2.5-0.5B-Instruct" \
  --groups "$D/path_groups_webqsp_train.jsonl" --epochs 2 --lr 1e-5 \
  --max-cands 64 --max-len 160 --accum 4 --grad-ckpt --chunk 16 --seed 42 \
  --out "$D/ext_qwen_plain_trained_v2.pt" >> "$LOG" 2>&1
echo "[$(date +%H:%M:%S)] train done exit=$?" >> "$LOG"
"$PY" "$CODE/ext_rerank.py" eval --model "$M/Qwen2.5-0.5B-Instruct" \
  --ckpt "$D/ext_qwen_plain_trained_v2.pt" --mined "$D/mined_webqsp_test_vghn.jsonl" \
  --max-len 160 --out "$D/ext_qwen_plain_trained_v2_test.json" >> "$LOG" 2>&1
echo "[$(date +%H:%M:%S)] eval done exit=$? ALL_DONE" >> "$LOG"
