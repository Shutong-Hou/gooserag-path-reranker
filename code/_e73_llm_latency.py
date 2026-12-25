# -*- coding: utf-8 -*-
"""E73: measured per-query latency/memory of an actual LLM listwise reranker.

Uses Qwen2.5-0.5B-Instruct zero-shot with the same top-100 candidate prompt and
8-token greedy generation as `ext_rerank.py llm`, on N test questions, repeated R
times. Reports mean/std latency per query and peak allocated GPU memory. This is a
reference LLM-reranker cost, separate from the serial batching ablation of our own
verifier.
"""
import argparse
import json
import os
import statistics as st
import time

import torch

D = os.environ.get("GOOSERAG_ROGQA", r"E:\GooseRAG\data\rog_qa")
M = os.environ.get("GOOSERAG_MODELS", r"E:\GooseRAG\models")


def fmt_path(rels):
    return " -> ".join(rels) if rels else "(none)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(M, "Qwen2.5-0.5B-Instruct"))
    ap.add_argument("--mined", default=os.path.join(D, "mined_webqsp_test_vghn.jsonl"))
    ap.add_argument("--nq", type=int, default=30)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--max-pool", type=int, default=100)
    ap.add_argument("--max-new-tokens", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=8192)
    ap.add_argument("--out", default=os.path.join(D, "e73_llm_latency.json"))
    a = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16).to("cuda")
    model.eval()
    rows = []
    with open(a.mined, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                if r.get("cand"):
                    rows.append(r)
            if len(rows) >= a.nq:
                break
    prompts = []
    for r in rows:
        cand = r["cand"][:a.max_pool]
        lines = [f"{i}. {c[0]} (path: {fmt_path(c[3])})" for i, c in enumerate(cand, 1)]
        prompt = (
            "You are a reranker for a knowledge-graph question answering system. "
            "Given the question and the numbered candidate answers with the relation "
            "path that reached each candidate, reply with the number of the single most "
            "likely answer and nothing else.\n\n"
            f"Question: {r['question']}\n\nCandidates:\n" + "\n".join(lines) +
            "\n\nAnswer (number):")
        msgs = [{"role": "user", "content": prompt}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        prompts.append(tok(text, return_tensors="pt", truncation=True,
                           max_length=a.max_len).to("cuda"))
    times, mems = [], []
    with torch.no_grad():
        for i in range(3):  # warmup
            model.generate(**prompts[i], max_new_tokens=a.max_new_tokens, do_sample=False,
                           pad_token_id=tok.eos_token_id)
        torch.cuda.synchronize()
        for rep in range(a.repeats):
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            for ids in prompts:
                model.generate(**ids, max_new_tokens=a.max_new_tokens, do_sample=False,
                               pad_token_id=tok.eos_token_id)
            torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) / len(prompts) * 1000.0)
            mems.append(torch.cuda.max_memory_allocated() / 1024 ** 3)
            print(f"rep{rep}: {times[-1]:.1f} ms/q peak={mems[-1]:.2f} GB", flush=True)
    res = {"model": os.path.basename(a.model), "task": "zero-shot listwise top-100 + paths, 8 new tokens",
           "nq": len(prompts), "repeats": a.repeats, "gpu": torch.cuda.get_device_name(0),
           "ms_per_query_mean": st.mean(times), "ms_per_query_std": st.stdev(times),
           "ms_repeats": times, "peak_gb_max": max(mems), "peak_gb_mean": st.mean(mems)}
    print(json.dumps(res, indent=1), flush=True)
    with open(a.out, "w", encoding="utf-8") as w:
        json.dump(res, w, indent=1)


if __name__ == "__main__":
    main()
