# -*- coding: utf-8 -*-
"""E80: clean, single-model-per-process latency/memory benchmark on idle RTX 3090.

Why this exists: re-running E74-style measurements on a verified-idle GPU showed
that earlier E74 numbers (K16 mean 100 ms with 73/126/101 ms repeats) were inflated
by external GPU pressure / WDDM shared-memory paging. E80 re-measures every
single-pass cross-encoder (ours 191M, BERT path/plain, T5 path, trained Qwen 0.5B)
in a fresh subprocess with PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True and
verifies that GPU memory before model load is < 1.5 GB.

Protocol per arm:
  - first 50 non-empty questions of mined_webqsp_test_vghn.jsonl (same 50 as E71/E74);
  - max_len=160, bf16 autocast, model's exact evaluation prompt;
  - full 50-question warmup pass at the target batch size before timing;
  - R=5 timed repeats; reports mean/std/min/max of ms/query, peak allocated and
    peak reserved GPU memory, and pre-run free/total GPU memory;
  - bs=K (one forward batch of K candidates per question, E74/eval_ce policy) and
    bs=32 (E71 policy) at K in {16, 64, 200}, plus a batch-size sweep at K=200.
"""
import argparse
import hashlib
import json
import os
import statistics as st
import subprocess
import sys
import time

import torch

ROOT = r"E:\GooseRAG"
sys.path.insert(0, os.path.join(ROOT, "code", "rog_qa_1127"))
import eval_e2e as E  # noqa: E402
import ext_rerank as X  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

D = os.path.join(ROOT, "data", "rog_qa")
M = os.path.join(ROOT, "models")


def gpu_used_mib():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
    ).decode().strip().splitlines()[0]
    return int(out.strip())


@torch.no_grad()
def bench(model_label, score_chunk, make_text, rows, configs, warmup_queries=50, repeats=5):
    results = {}
    for K, bs in configs:
        texts = [[make_text(r["question"], c) for c in r["cand"][:K]] for r in rows]

        def run_q(t):
            for i in range(0, len(t), bs):
                score_chunk(t[i:i + bs])

        torch.cuda.empty_cache()

        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        # full warmup over all 50 questions so every shape/kernel is compiled
        for t in texts[:warmup_queries]:
            run_q(t)
        torch.cuda.synchronize()
        times, alloc_m, res_m = [], [], []
        for _ in range(repeats):
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            for t in texts:
                run_q(t)
            torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) / len(rows) * 1000.0)
            alloc_m.append(torch.cuda.max_memory_allocated() / 1024 ** 3)
            res_m.append(torch.cuda.max_memory_reserved() / 1024 ** 3)
        ms = st.mean(times)
        sd = st.stdev(times) if len(times) > 1 else 0.0
        results[f"K{K}_bs{bs}"] = {
            "ms_per_query": ms, "ms_std": sd, "ms_min": min(times), "ms_max": max(times),
            "ms_repeats": times,
            "peak_gb_alloc_max": max(alloc_m), "peak_gb_reserved_max": max(res_m),
            "queries_per_s": 1000.0 / ms,
            "candidates_per_s": K * 1000.0 / ms,
            "queries_per_s_per_alloc_gb": (1000.0 / ms) / max(alloc_m),
        }
        print(f"  {model_label} K{K}_bs{bs}: {ms:.2f} +/- {sd:.2f} ms "
              f"[{min(times):.1f},{max(times):.1f}], alloc {max(alloc_m):.2f} GB, "
              f"reserved {max(res_m):.2f} GB", flush=True)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True,
                    choices=["ours", "bert_path", "bert_plain", "t5_path", "qwen_path"])
    ap.add_argument("--outdir", default=os.path.join(D, "e80_clean"))
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--repeats", type=int, default=5)
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)

    free_b, total_b = torch.cuda.mem_get_info()
    pre_used_mib = gpu_used_mib()
    assert pre_used_mib < 1500, f"GPU not idle before arm {a.arm}: {pre_used_mib} MiB used"

    rows = [json.loads(l) for l in open(os.path.join(D, "mined_webqsp_test_vghn.jsonl"), encoding="utf-8")]
    rows = [r for r in rows if r.get("cand")][:50]

    ks = [16, 64, 200]
    base_cfg = [(k, k) for k in ks] + [(k, 32) for k in ks]

    meta = {
        "arm": a.arm, "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__, "transformers": __import__("transformers").__version__,
        "pre_run_gpu_used_mib": pre_used_mib,
        "command": " ".join(sys.argv),
        "script_sha256": hashlib.sha256(open(__file__, "rb").read()).hexdigest(),
        "no_grad": True, "grad_ckpt": False,
        "nq": len(rows), "warmup_queries": a.warmup, "repeats": a.repeats, "max_len": 160,
    }

    if a.arm == "ours":
        tok = AutoTokenizer.from_pretrained(E.MODEL_NAMES["rwkv7"], trust_remote_code=True, local_files_only=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        ft = E.EvalFTVerifier(E.MODEL_NAMES["rwkv7"], feat_norm="double")
        ck = os.path.join(D, "verifier_ft_webqsp_exp_path_s42.pt")
        fb = torch.load(ck, map_location="cpu", weights_only=False)
        ft.lm.load_state_dict(fb["lm_state"])
        ft.head.load_state_dict(fb["head_state"])
        ft.to("cuda").eval()
        attn_impl = "fla (RWKV-7 linear attention)"

        def score_chunk(t):
            E.score_ft(ft, tok, t, "cuda", len(t), 160)

        mt = lambda q, c: E.prompt_verifier_path(q, c[3], c[0])
        cfg = base_cfg + [(200, 16), (200, 64), (200, 128), (200, 200)]
        label = "ours_191m_path"
        h1 = 57.10
    else:
        if a.arm == "bert_path":
            mname, ck, use_path, h1 = os.path.join(M, "bert-base-uncased"), os.path.join(D, "ext_bert_path_s42.pt"), True, 54.33
            label = "bert_base_path_s42"
            cfg = base_cfg + [(200, 64)]
        elif a.arm == "bert_plain":
            mname, ck, use_path, h1 = os.path.join(M, "bert-base-uncased"), os.path.join(D, "ext_bert_plain_s42.pt"), False, 43.93
            label = "bert_base_plain_s42"
            cfg = base_cfg
        elif a.arm == "t5_path":
            mname, ck, use_path, h1 = os.path.join(M, "t5-base"), os.path.join(D, "ext_t5_path_s42.pt"), True, 52.06
            label = "t5_base_path_s42"
            cfg = base_cfg + [(200, 64)]
        else:
            mname, ck, use_path, h1 = os.path.join(M, "Qwen2.5-0.5B-Instruct"), os.path.join(D, "ext_qwen_path_trained_v2.pt"), True, 59.62
            label = "qwen_0.5b_path_s42"
            cfg = base_cfg + [(200, 16), (200, 64), (200, 128)]

        tok = AutoTokenizer.from_pretrained(mname, local_files_only=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token if tok.eos_token else tok.pad_token
        model = X.CrossEncoder(mname).to("cuda")
        blob = torch.load(ck, map_location="cpu", weights_only=False)
        model.load_state_dict(blob["state"])
        model.eval()
        attn_impl = getattr(model.enc.config, "_attn_implementation", None)

        def score_chunk(t):
            batch = X.tokenize(tok, t, 160)
            batch = {k: v.to("cuda") for k, v in batch.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(batch["input_ids"], batch["attention_mask"])
            return (logits[:, 1] - logits[:, 0]).float()

        mt = (lambda q, c: X.build_text(q, c[3], c[0], True)) if use_path else (lambda q, c: X.build_text(q, c[3], c[0], False))

    meta.update({"label": label, "ckpt": ck, "attn_implementation": attn_impl, "h1_full_pool": h1})
    configs = bench(label, score_chunk, mt, rows, cfg, warmup_queries=a.warmup, repeats=a.repeats)
    meta["configs"] = configs
    out_path = os.path.join(a.outdir, f"{label}.json")
    with open(out_path, "w", encoding="utf-8") as w:
        json.dump(meta, w, indent=1)
    print("saved", out_path, flush=True)


if __name__ == "__main__":
    main()
