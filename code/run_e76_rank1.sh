#!/bin/bash
set -u
PY="E:/miniconda3/envs/gooserag/python.exe"
CODE="E:/GooseRAG/code/rog_qa_1127"
MODEL="E:/GooseRAG/models/rank1-0.5b"
MINED="E:/GooseRAG/data/rog_qa/mined_webqsp_test_vghn.jsonl"
RES="E:/GooseRAG/_release/results"
LOG="E:/GooseRAG/data/rog_qa/_e76_rank1.log"

echo "[$(date +%H:%M:%S)] start E76 Rank1-0.5B latency" >> "$LOG"
"$PY" "$CODE/_e76_rank1_baseline.py" latency --model "$MODEL" --mined "$MINED" \
  --nq 50 --repeats 1 --warmup 3 --configs 16,64,200 --batch 256 --max-new-tokens 512 \
  --out "$RES/e76_rank1_0.5b_latency.json" >> "$LOG" 2>&1
echo "[$(date +%H:%M:%S)] latency done exit=$?" >> "$LOG"

echo "[$(date +%H:%M:%S)] start E76 Rank1-0.5B eval (first 200 non-empty questions)" >> "$LOG"
"$PY" "$CODE/_e76_rank1_baseline.py" eval --model "$MODEL" --mined "$MINED" \
  --limit 200 --nonempty-only --max-pool 200 --batch 256 --max-new-tokens 512 \
  --hits "$RES/e76_rank1_0.5b_hits.jsonl" --out "$RES/e76_rank1_0.5b_eval.json" >> "$LOG" 2>&1
echo "[$(date +%H:%M:%S)] eval done exit=$? ALL_DONE" >> "$LOG"
