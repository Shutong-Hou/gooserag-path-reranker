# -*- coding: utf-8 -*-
"""E82: flat cross-query pooling throughput in pure PyTorch (symmetry with E81 cross_query_50).

E80 timed each query's K candidates separately (a loop over 50 questions).
E81's vLLM `cross_query_50` submits all 50*K prompts in ONE flat list so the engine
batches across queries. E82 runs the exact PyTorch cross-encoder counterparts on the
same flat 50*K prompt list at large batch sizes (bs in {200, 256, 512, 1024}) on an
idle RTX 3090, with no_grad, fp32 weights + bf16 autocast, max_len=160, matching E80.

Usage:
  python _e82_flat_pool.py --arm ours   --outdir <outdir>   # warmup 50*K texts at target bs, R=3
  python _e82_flat_pool.py --arm qwen   --outdir <outdir>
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

ROOT = os.environ.get("GOOSERAG_ROOT", r"E:\GooseRAG")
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
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["ours", "qwen"])
    ap.add_argument("--bs-list", default="200,256,512,1024")
    ap.add_argument("--outdir", default=os.path.join(D, "e82_flat"))
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)

    pre_mib = gpu_used_mib()
    assert pre_mib < 1500, f"GPU not idle: {pre_mib} MiB"

    rows = [json.loads(l) for l in open(os.path.join(D, "mined_webqsp_test_vghn.jsonl"), encoding="utf-8")]
    rows = [r for r in rows if r.get("cand")][:50]

    if a.arm == "ours":
        tok = AutoTokenizer.from_pretrained(E.MODEL_NAMES["rwkv7"], trust_remote_code=True, local_files_only=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model = E.EvalFTVerifier(E.MODEL_NAMES["rwkv7"], feat_norm="double")
        ck = os.path.join(D, "verifier_ft_webqsp_exp_path_s42.pt")
        blob = torch.load(ck, map_location="cpu", weights_only=False)
        model.lm.load_state_dict(blob["lm_state"])
        model.head.load_state_dict(blob["head_state"])
        model.to("cuda").eval()

        def score_chunk(t):
            E.score_ft(model, tok, t, "cuda", len(t), 160)
        mt = lambda q, c: E.prompt_verifier_path(q, c[3], c[0])
        label = "ours_191m_flat"
    else:
        mname = os.path.join(M, "Qwen2.5-0.5B-Instruct")
        tok = AutoTokenizer.from_pretrained(mname, local_files_only=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model = X.CrossEncoder(mname).to("cuda")
        ck = os.path.join(D, "ext_qwen_path_trained_v2.pt")
        blob = torch.load(ck, map_location="cpu", weights_only=False)
        model.load_state_dict(blob["state"])
        model.eval()

        def score_chunk(t):
            batch = X.tokenize(tok, t, 160)
            batch = {k: v.to("cuda") for k, v in batch.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(batch["input_ids"], batch["attention_mask"])
            return (logits[:, 1] - logits[:, 0]).float()
        mt = lambda q, c: X.build_text(q, c[3], c[0], True)
        label = "qwen_0.5b_flat"

    out = {
        "arm": a.arm, "label": label, "ckpt": ck, "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__, "pre_run_gpu_used_mib": pre_mib,
        "command": " ".join(sys.argv),
        "script_sha256": hashlib.sha256(open(__file__, "rb").read()).hexdigest(),
        "no_grad": True, "max_len": 160, "repeats": 3, "nq": len(rows),
        "configs": {},
    }

    for bs in [int(x) for x in a.bs_list.split(",")]:
        flat = [mt(r["question"], c) for r in rows for c in r["cand"][:200]]
        # tokenize once for CPU cost transparency? E80 included tokenization per batch, keep included:
        def run_flat():
            for i in range(0, len(flat), bs):
                score_chunk(flat[i:i + bs])

        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        # warmup: one full pass over the 10,000 prompts for this bs (matches E80 full-pass warmup policy for Triton)
        run_flat()
        torch.cuda.synchronize()
        times, allocs, resvs = [], [], []
        for _ in range(3):
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            run_flat()
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            times.append(dt / len(rows) * 1000.0)
            allocs.append(torch.cuda.max_memory_allocated() / 1024 ** 3)
            resvs.append(torch.cuda.max_memory_reserved() / 1024 ** 3)
        ms = st.mean(times)
        gb = max(allocs)
        rgb = max(resvs)
        out["configs"][f"K200_flat_bs{bs}"] = {
            "ms_per_query": ms, "ms_std": st.stdev(times), "ms_repeats": times,
            "peak_gb_alloc_max": gb, "peak_gb_reserved_max": rgb,
            "queries_per_s": 1000.0 / ms,
            "queries_per_s_per_alloc_gb": (1000.0 / ms) / gb,
            "queries_per_s_per_reserved_gb": (1000.0 / ms) / rgb,
            "warmup": "one full 10,000-prompt pass per bs",
        }
        print(f"{label} bs{bs}: {ms:.1f}+/-{out['configs'][f'K200_flat_bs{bs}']['ms_std']:.1f} ms/q, "
              f"alloc {gb:.2f} GB, reserved {rgb:.2f} GB, {1000.0/ms:.2f} q/s", flush=True)

    fn = os.path.join(a.outdir, f"{label}.json")
    with open(fn, "w", encoding="utf-8") as w:
        json.dump(out, w, indent=1)
    print("saved", fn, flush=True)


if __name__ == "__main__":
    main()
