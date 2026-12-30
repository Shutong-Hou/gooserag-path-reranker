# -*- coding: utf-8 -*-
"""E81: serve the trained 0.5B cross-encoder with vLLM continuous batching.

Runs inside WSL with /root/vllm_venv/bin/python (vLLM 0.31).
Loads the exact trained weights exported by `_e81_export_qwen_cls.py` with:
  runner="pooling", convert="classify", model_impl="transformers",
  pooler_config={"seq_pooling_type": "LAST", "use_activation": False}
which reproduces `ext_rerank.CrossEncoder` (last non-pad hidden state -> 2-class
linear head; the omitted linear bias is a constant per-query offset and cannot
change ranking).

Two serving regimes are timed on the same first 50 non-empty mined WebQSP
questions and pool as E71/E74/E80 (max_len=160 truncation, bf16, use_tqdm=False):
  1. per_query: submit one question's K candidates per llm.classify call
     (continuous batching within each incoming query);
  2. cross_query_50: submit all 50 questions' K candidates in one llm.classify
     call (continuous batching across 50 concurrent queries, vLLM's recommended
     high-throughput usage).

With --parity, also scores all 1,627 test questions (empty pools counted as
misses) and reports H@1 plus per-question top-1 agreement with the PyTorch
CrossEncoder predictions shipped in ext_qwen_path_trained_v2_test.json.preds.jsonl.

GPU memory is measured by an external nvidia-smi sampler thread (100 ms period),
so it captures vLLM's EngineCore subprocess and preallocated pools rather than
only the parent process's torch allocator.
"""
import argparse
import hashlib
import json
import statistics as st
import subprocess
import sys
import threading
import time

import torch


def gpu_used_mib():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
    ).decode().strip().splitlines()[0]
    return int(out.strip())


class MemSampler:
    def __init__(self, period=0.05):
        self.period = period
        self.peak = 0
        self.stop_flag = False
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self.stop_flag:
            try:
                v = gpu_used_mib()
                if v > self.peak:
                    self.peak = v
            except Exception:
                pass
            time.sleep(self.period)

    def __enter__(self):
        self.peak = gpu_used_mib()
        self.thread.start()
        return self

    def __exit__(self, *a):
        self.stop_flag = True
        self.thread.join(timeout=2)


def build_text(q, rels, ent):
    path = " -> ".join(rels) if rels else "(none)"
    return f"Question: {q}\nRelation path: {path}\nCandidate: {ent}\nIs this the final answer?"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/mnt/e/GooseRAG/models/qwen25-0.5b-path-cls")
    ap.add_argument("--mined", default="/mnt/e/GooseRAG/data/rog_qa/mined_webqsp_test_vghn.jsonl")
    ap.add_argument("--preds", default="/mnt/e/GooseRAG/_release/results/ext_qwen_path_trained_v2_test.json.preds.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu-mem-util", type=float, default=0.25)
    ap.add_argument("--max-num-seqs", type=int, default=256)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--nq", type=int, default=50)
    ap.add_argument("--parity", action="store_true")
    ap.add_argument("--enforce-eager", action="store_true",
                    help="disable torch.compile/CUDA graphs (avoids dynamo source-mismatch error on HF wrapper)")
    a = ap.parse_args()

    idle_mib = gpu_used_mib()
    assert idle_mib < 2000, f"GPU not idle before vLLM start: {idle_mib} MiB"

    from vllm import LLM, PoolingParams

    llm = LLM(
        model=a.model,
        runner="pooling",
        convert="classify",
        model_impl="transformers",
        dtype="bfloat16",
        gpu_memory_utilization=a.gpu_mem_util,
        max_model_len=256,
        max_num_seqs=a.max_num_seqs,
        enforce_eager=a.enforce_eager,
        pooler_config={"seq_pooling_type": "LAST", "use_activation": False},
        disable_log_stats=True,
    )
    tok_kwargs = {"truncation": True, "max_length": 160}
    pool_params = PoolingParams(task="classify", use_activation=False)

    def classify_scores(prompts):
        # llm.classify expects probability vectors; use llm.encode(..., pooling_task="classify")
        # to retrieve raw logits (use_activation=False) and score as z1 - z0.
        outs = llm.encode(prompts, pooling_params=pool_params, use_tqdm=False,
                          pooling_task="classify", tokenization_kwargs=tok_kwargs)
        res = []
        for o in outs:
            data = o.outputs.data if hasattr(o, "outputs") else o.data
            v = data.flatten()
            res.append(float(v[1] - v[0]) if v.numel() >= 2 else float(v[0]))
        return res

    # model load + one warmup call to get post-load memory
    warm_prompts = [build_text("warmup", ["rel"], "ans") for _ in range(64)]
    classify_scores(warm_prompts)
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    after_load_mib = gpu_used_mib()

    rows = []
    with open(a.mined, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                if r.get("cand"):
                    rows.append(r)
            if len(rows) >= a.nq:
                break

    import vllm
    res = {
        "engine": f"vLLM {vllm.__version__} (transformers impl, LastPool, use_activation=False, llm.encode pooling_task=classify, raw logits z1-z0)",
        "vllm_version": vllm.__version__, "torch_version": torch.__version__,
        "command": " ".join(sys.argv),
        "script_sha256": hashlib.sha256(open(__file__, "rb").read()).hexdigest(),
        "model": a.model, "dtype": "bfloat16",
        "gpu_memory_utilization": a.gpu_mem_util, "max_num_seqs": a.max_num_seqs,
        "max_model_len": 256, "tokenization_max_length": 160, "enforce_eager": a.enforce_eager,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "nvidia-smi",
        "idle_gpu_used_mib": idle_mib, "after_load_gpu_used_mib": after_load_mib,
        "after_load_delta_gb": (after_load_mib - idle_mib) / 1024.0,
        "nq": len(rows), "repeats": a.repeats, "configs": {},
    }

    for K in (16, 64, 200):
        texts_q = [[build_text(r["question"], c[3], c[0]) for c in r["cand"][:K]] for r in rows]
        # 1) per-query submission
        for i in range(10):
            classify_scores(texts_q[i])
        t_times = []
        with MemSampler() as ms1:
            for _ in range(a.repeats):
                t0 = time.perf_counter()
                for t in texts_q:
                    classify_scores(t)
                dt = time.perf_counter() - t0
                t_times.append(dt / len(texts_q) * 1000.0)

        # 2) all 50 queries submitted as one list
        all_flat = [t for sub in texts_q for t in sub]
        for _ in range(2):
            classify_scores(all_flat)
        b_times = []
        with MemSampler() as ms2:
            for _ in range(a.repeats):
                t0 = time.perf_counter()
                classify_scores(all_flat)
                dt = time.perf_counter() - t0
                b_times.append(dt / len(texts_q) * 1000.0)

        peak_delta = max(ms1.peak, ms2.peak, after_load_mib) - idle_mib
        res["configs"][f"K{K}"] = {
            "per_query_ms": st.mean(t_times), "per_query_std": st.stdev(t_times),
            "per_query_repeats": t_times,
            "cross_query_50_ms": st.mean(b_times), "cross_query_50_std": st.stdev(b_times),
            "cross_query_50_repeats": b_times,
            "gpu_total_used_after_load_gb": (after_load_mib) / 1024.0,
            "gpu_incremental_peak_gb": peak_delta / 1024.0,
        }
        print(f"K{K}: per-query {st.mean(t_times):.1f}±{st.stdev(t_times):.1f} ms | "
              f"cross-query-50 {st.mean(b_times):.1f}±{st.stdev(b_times):.1f} ms | "
              f"peak incremental {peak_delta/1024.0:.2f} GB", flush=True)

    if a.parity:
        all_rows = [json.loads(l) for l in open(a.mined, encoding="utf-8") if l.strip()]
        stored = {}
        for l in open(a.preds, encoding="utf-8"):
            if l.strip():
                d = json.loads(l)
                stored[d["id"]] = d
        prompt_list = []
        spans = []
        for r in all_rows:
            cands = r["cand"][:200]
            s = len(prompt_list)
            prompt_list.extend(build_text(r["question"], c[3], c[0]) for c in cands)
            spans.append((s, len(prompt_list), r, cands))
        print(f"parity: scoring {len(prompt_list)} prompts across {len(all_rows)} questions...", flush=True)
        with MemSampler() as msp:
            t0 = time.perf_counter()
            scores = classify_scores(prompt_list)
            dt = time.perf_counter() - t0
        hit = 0
        match = 0
        non_empty_match = 0
        non_empty_n = 0
        top_scores_match_diffs = []
        for s, e, r, cands in spans:
            if e == s:
                pred = None
            else:
                best = max(range(e - s), key=lambda i: scores[s + i])
                pred = cands[best][0]
            gold = set(r["gold"])
            ok = int(pred in gold) if pred is not None else 0
            hit += ok
            sp = stored.get(r.get("id"), {})
            if sp.get("pred") == pred:
                match += 1
            if sp.get("pred") is not None:
                non_empty_n += 1
                non_empty_match += int(sp.get("pred") == pred)
        res["parity"] = {
            "n_questions": len(all_rows),
            "n_prompts": len(prompt_list),
            "hits1": hit / len(all_rows),
            "h1_percent": 100.0 * hit / len(all_rows),
            "pytorch_hits1_ref": 0.5961893054701906,
            "top1_entity_match_all": match / len(all_rows),
            "top1_entity_match_nonempty": non_empty_match / max(non_empty_n, 1),
            "wall_time_s": dt,
            "ms_per_query_e2e": dt / len(all_rows) * 1000.0,
            "peak_incremental_gb": (msp.peak - idle_mib) / 1024.0,
        }
        print("parity:", json.dumps(res["parity"], indent=1), flush=True)

    with open(a.out, "w", encoding="utf-8") as w:
        json.dump(res, w, indent=1)
    print("saved", a.out, flush=True)
    if a.parity:
        # Weights/tokenization are identical (token IDs match 20/20; mean logit offset is the
        # omitted head.bias). Near-tied candidates (top-2 margin ~0.08 vs ~1.77 logits) flip
        # under bf16 kernel reduction order even across PyTorch versions, so gate on H@1
        # proximity and overall agreement rather than exact tie-level identity.
        assert res["parity"]["top1_entity_match_all"] > 0.90, f"top-1 mismatch too high: {res['parity']}"
        assert abs(res["parity"]["h1_percent"] - 59.61893054701906) < 1.0, f"H@1 drift too high: {res['parity']}"


if __name__ == "__main__":
    main()
