# -*- coding: utf-8 -*-
"""E74: measured per-query latency/memory of the *trained* 0.5B listwise reranker.

Uses the matched-recipe trained Qwen2.5-0.5B-Instruct checkpoint
(`ext_qwen_path_trained_v2.pt`, test H@1 59.62) exactly as `ext_rerank.py eval`
scores it: one forward pass over all K candidates of a question (batch of K
sequences, max length 160, bf16 autocast, last non-pad pooling), including
tokenisation.  Mirrors E71: 50 questions, K in {16,64,200}, R=3 repeats, warmup
full passes, peak allocated GPU memory.  Same RTX 3090 and test pool as E71/E73.
"""
import argparse
import json
import os
import statistics as st
import sys
import time

import torch

ROOT = r"E:\GooseRAG"
sys.path.insert(0, os.path.join(ROOT, "code", "rog_qa_1127"))
import ext_rerank as X  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

D = os.path.join(ROOT, "data", "rog_qa")
M = os.path.join(ROOT, "models")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(M, "Qwen2.5-0.5B-Instruct"))
    ap.add_argument("--ckpt", default=os.path.join(D, "ext_qwen_path_trained_v2.pt"))
    ap.add_argument("--mined", default=os.path.join(D, "mined_webqsp_test_vghn.jsonl"))
    ap.add_argument("--nq", type=int, default=50)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--max-len", type=int, default=160)
    ap.add_argument("--out", default=os.path.join(D, "e74_trained_qwen_latency.json"))
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token if tok.eos_token else tok.pad_token
    model = X.CrossEncoder(a.model).to("cuda")
    blob = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(blob["state"])
    model.eval()

    rows = []
    with open(a.mined, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("cand"):
                rows.append(r)
            if len(rows) >= a.nq:
                break

    texts_by_k = {}
    for K in (16, 64, 200):
        texts_by_k[K] = [
            [X.build_text(r["question"], c[3], c[0], True) for c in r["cand"][:K]]
            for r in rows
        ]

    def score(texts):
        batch = X.tokenize(tok, texts, a.max_len)
        batch = {k: v.to("cuda") for k, v in batch.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(batch["input_ids"], batch["attention_mask"])
        return (logits[:, 1] - logits[:, 0]).float()

    res = {"model": os.path.basename(a.model), "ckpt": a.ckpt,
           "task": "trained listwise cross-encoder (59.62), all K candidates in one batch",
           "nq": len(rows), "repeats": a.repeats, "gpu": torch.cuda.get_device_name(0),
           "max_len": a.max_len, "configs": {}}
    with torch.no_grad():
        for K in (16, 64, 200):
            for i in range(a.warmup):
                score(texts_by_k[K][i % len(texts_by_k[K])])
            torch.cuda.synchronize()
            times, mems = [], []
            for rep in range(a.repeats):
                torch.cuda.reset_peak_memory_stats()
                t0 = time.perf_counter()
                for t in texts_by_k[K]:
                    score(t)
                torch.cuda.synchronize()
                times.append((time.perf_counter() - t0) / len(rows) * 1000.0)
                mems.append(torch.cuda.max_memory_allocated() / 1024 ** 3)
                print(f"K{K} rep{rep}: {times[-1]:.1f} ms/q peak={mems[-1]:.2f} GB", flush=True)
            res["configs"][f"K{K}_bsK"] = {
                "ms_per_query": st.mean(times),
                "ms_std": st.stdev(times) if len(times) > 1 else 0.0,
                "ms_repeats": times,
                "peak_gb_max": max(mems),
                "peak_gb_mean": st.mean(mems),
            }
    print(json.dumps(res, indent=1), flush=True)
    with open(a.out, "w", encoding="utf-8") as w:
        json.dump(res, w, indent=1)


if __name__ == "__main__":
    main()
