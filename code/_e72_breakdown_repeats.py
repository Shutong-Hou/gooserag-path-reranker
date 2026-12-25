# -*- coding: utf-8 -*-
"""E72: repeated end-to-end latency/memory breakdown (beam search + verification).

Measures the current-recipe path verifier together with the VGHN relation head on
WebQSP test questions (default walker configuration: beam 200, top-15 relations,
max 128 children, 2 hops, verifier top 200, double feature norm), R repeats,
reporting mean/std across repeats for beam time, verification time, total and peak
allocated/reserved GPU memory.
"""
import argparse
import json
import os
import statistics as st
import sys
import time
from types import SimpleNamespace

import torch

D = os.environ.get("GOOSERAG_ROGQA", r"E:\GooseRAG\data\rog_qa")
ROOT = os.path.dirname(os.path.dirname(D))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_e2e as E  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--heads", default=os.path.join(D, "webqsp_rwkv7_heads_vghn.pt"))
    ap.add_argument("--verifier-ft", default=os.path.join(D, "verifier_ft_webqsp_exp_path_s42.pt"))
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--out", default=os.path.join(D, "e72_breakdown_repeats.json"))
    a = ap.parse_args()
    device = "cuda"
    rel_head, rels = E.load_heads(a.heads, device)
    model, tok, _ = E.load_model("rwkv7")
    model.to(device)
    ft = E.EvalFTVerifier(E.MODEL_NAMES["rwkv7"], feat_norm="double")
    fb = torch.load(a.verifier_ft, map_location="cpu", weights_only=False)
    ft.lm.load_state_dict(fb["lm_state"])
    ft.head.load_state_dict(fb["head_state"])
    ft.to(device).eval()
    rel2id = {r: i for i, r in enumerate(rels)}
    args = SimpleNamespace(
        max_hops=2, policy="model", cond=False, backing="rwkv7", batch=a.batch,
        head_feat_norm="double", ban_generic=True, generic_mode="all", topk_rel=15,
        max_children=128, beam=200, score_norm="mean", length_mode="all", search="entity")
    src = os.path.join(D, "webqsp", "test.jsonl")
    rows = [json.loads(l) for l in open(src, encoding="utf-8") if l.strip()][:a.limit]
    # untimed warmup pass (first forward can include kernel/JIT and allocator warmup)
    for r in rows[:a.warmup]:
        out = E.build_graph(r["edges"])
        starts = [e for e in r["q_entity"] if e in out]
        gold = set(r["a_entity"]) or set(r["answers"])
        if not starts or not gold:
            continue
        ranked, _, path_of = E.run_beam(args, r["question"], starts, out, rel2id,
                                        model, tok, rel_head, None, device)
        texts = [E.prompt_verifier_path(r["question"], path_of.get(e, ()), e)
                 for e, _ in ranked[:200]]
        if texts:
            E.score_ft(ft, tok, texts, device, a.batch)
    torch.cuda.synchronize()
    runs = []
    for rep in range(a.repeats):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        tb = tv = tc = n = 0
        ncand = []
        for i, r in enumerate(rows):
            out = E.build_graph(r["edges"])
            starts = [e for e in r["q_entity"] if e in out]
            gold = set(r["a_entity"]) or set(r["answers"])
            if not starts or not gold:
                continue
            torch.cuda.synchronize(); t0 = time.perf_counter()
            ranked, beams, path_of = E.run_beam(args, r["question"], starts, out, rel2id,
                                                model, tok, rel_head, None, device)
            torch.cuda.synchronize(); t1 = time.perf_counter()
            cand = ranked[:200]
            texts = [E.prompt_verifier_path(r["question"], path_of.get(e, ()), e)
                     for e, _ in cand]
            if texts:
                E.score_ft(ft, tok, texts, device, a.batch)
            torch.cuda.synchronize(); t2 = time.perf_counter()
            tb += t1 - t0; tv += t2 - t1; tc += t2 - t0; n += 1; ncand.append(len(cand))
        rec = {"repeat": rep, "n": n,
               "beam_ms": tb / n * 1000, "verify_ms": tv / n * 1000,
               "total_ms": tc / n * 1000,
               "peak_gb": torch.cuda.max_memory_allocated() / 1024 ** 3,
               "reserved_gb": torch.cuda.max_memory_reserved() / 1024 ** 3,
               "cand_mean": st.mean(ncand)}
        runs.append(rec)
        print(json.dumps(rec), flush=True)
    keys = ("beam_ms", "verify_ms", "total_ms", "peak_gb", "reserved_gb", "cand_mean")
    out = {"n_questions": runs[0]["n"], "repeats": a.repeats, "warmup_questions": a.warmup,
           "gpu": torch.cuda.get_device_name(0), "verifier_ft": os.path.basename(a.verifier_ft),
           "per_repeat": runs}
    for k in keys:
        vals = [r[k] for r in runs]
        out[k + "_mean"] = st.mean(vals)
        out[k + "_std"] = st.stdev(vals) if len(vals) > 1 else 0.0
    print(json.dumps(out, indent=1), flush=True)
    with open(a.out, "w", encoding="utf-8") as w:
        json.dump(out, w, indent=1)


if __name__ == "__main__":
    main()
