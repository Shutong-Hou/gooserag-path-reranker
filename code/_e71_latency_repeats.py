# -*- coding: utf-8 -*-
"""Repeat latency/memory benchmark for the current-recipe verifier.

Measures per-query wall time for scoring K in {16,32,200} writer candidates at
batch size 1 (serial) vs 32 (batched), with R repeats over N questions, plus
peak allocated GPU memory. Uses the current-recipe path checkpoint.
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
import eval_e2e as E  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

D = os.path.join(ROOT, "data", "rog_qa")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(D, "verifier_ft_webqsp_exp_path_s42.pt"))
    ap.add_argument("--nq", type=int, default=50)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--only", default="", help="e.g. K16_bs1")
    ap.add_argument("--out", default=r"E:\GooseRAG\_review_tmp\cost_latency_repeats.json")
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(os.path.join(D, "mined_webqsp_test_vghn.jsonl"),
                                        encoding="utf-8")]
    rows = [r for r in rows if r.get("cand")][:a.nq]
    tok = AutoTokenizer.from_pretrained(E.MODEL_NAMES["rwkv7"], trust_remote_code=True,
                                        local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    ft = E.EvalFTVerifier(E.MODEL_NAMES["rwkv7"], feat_norm="double")
    fb = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    ft.lm.load_state_dict(fb["lm_state"])
    ft.head.load_state_dict(fb["head_state"])
    ft.to("cuda").eval()
    res = {"ckpt": a.ckpt, "nq": len(rows), "repeats": a.repeats,
           "gpu": torch.cuda.get_device_name(0), "configs": {}}
    texts_by_k = {}
    for K in (16, 32, 200):
        texts_by_k[K] = [[E.prompt_verifier_path(r["question"], c[3], c[0])
                          for c in r["cand"][:K]] for r in rows]
    for K in (16, 32, 200):
        for bs in (1, 32):
            key = f"K{K}_bs{bs}"
            if a.only and key != a.only:
                continue
            # warmup
            for i in range(a.warmup):
                E.score_ft(ft, tok, texts_by_k[K][i % len(texts_by_k[K])], "cuda", bs, 160)
            torch.cuda.synchronize()
            times, mems = [], []
            for rep in range(a.repeats):
                torch.cuda.reset_peak_memory_stats()
                t0 = time.perf_counter()
                for t in texts_by_k[K]:
                    E.score_ft(ft, tok, t, "cuda", bs, 160)
                torch.cuda.synchronize()
                dt = time.perf_counter() - t0
                times.append(dt / len(rows) * 1000.0)
                mems.append(torch.cuda.max_memory_allocated() / 1024 ** 3)
            res["configs"][key] = {
                "ms_per_query": st.mean(times), "ms_std": st.stdev(times) if len(times) > 1 else 0.0,
                "ms_min": min(times), "ms_max": max(times),
                "ms_repeats": times,
                "peak_gb_max": max(mems), "peak_gb_mean": st.mean(mems),
                "warmup_queries": a.warmup,
            }
            sd = st.stdev(times) if len(times) > 1 else 0.0
            print(f"{key}: {st.mean(times):.1f} +/- {sd:.1f} ms/q "
                  f"(n={len(rows)}, R={a.repeats}) peak={max(mems):.2f} GB", flush=True)
    with open(a.out, "w", encoding="utf-8") as w:
        json.dump(res, w, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
