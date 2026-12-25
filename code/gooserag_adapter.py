# -*- coding: utf-8 -*-
"""GooseRAG plug-and-play adapter: score any path-annotated candidate pool.

Input pool format (JSONL, one question per line; `.gz` is accepted):

  {"id": "q1", "question": "...", "gold": ["Answer Entity", ...],
   "source": "bm25_subgraph", "candidates": [
       {"entity": "Answer Entity", "path": ["rel1", "rel2"], "score": 1.23},
       ...]}

Only `id`, `question` and `candidates[].entity`/`.path` are required; `gold` is
optional and only used for H@1 reporting.  The adapter does not use the walker,
the relation head or any GooseRAG-internal intermediate state: it scores
`(question, relation path, candidate)` with the released listwise verifier and
returns a ranking.  The candidate pool can come from any retriever.

Usage:
  python gooserag_adapter.py --pool pools/bm25.jsonl.gz \
      --ckpt verifier_ft_webqsp_exp_path_s42.pt \
      --out ranked.jsonl --summary summary.json

Environment: GOOSERAG_RWKV7 points to the RWKV-7 backbone directory (default
E:/GooseRAG/models/RWKV7-Goose-World2.8-0.1B-HF); PyTorch + CUDA + bf16 needed.
"""
import argparse
import gzip
import json
import os
import statistics as st
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import eval_e2e as E  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402


def open_text(path):
    return gzip.open(path, "rt", encoding="utf-8") if str(path).endswith(".gz") \
        else open(path, encoding="utf-8")


def read_pool(path):
    rows = []
    with open_text(path) as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_verifier(ckpt, model_name=None, device="cuda"):
    model_name = model_name or E.MODEL_NAMES["rwkv7"]
    tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True,
                                        local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    ft = E.EvalFTVerifier(model_name, feat_norm="double")
    blob = torch.load(ckpt, map_location="cpu", weights_only=False)
    ft.lm.load_state_dict(blob["lm_state"])
    ft.head.load_state_dict(blob["head_state"])
    ft.to(device).eval()
    return ft, tok


def rerank_record(ft, tok, rec, batch=32, max_len=160, device="cuda"):
    cands = rec.get("candidates") or []
    if not cands:
        return {"id": rec.get("id"), "question": rec.get("question"),
                "gold": rec.get("gold"), "top1": None, "ranked": [],
                "base_top1": None, "hit": 0, "base_hit": 0}
    # Keep the retriever's order for the base ranking; the adapter re-scores.
    entities = [str(c["entity"]) for c in cands]
    paths = [list(c.get("path") or []) for c in cands]
    texts = [E.prompt_verifier_path(rec.get("question", ""), p, e)
             for e, p in zip(entities, paths)]
    scores = E.score_ft(ft, tok, texts, device, batch, max_len)
    order = sorted(range(len(cands)), key=lambda i: -scores[i])
    ranked = [{"entity": entities[i], "path": paths[i],
               "base_score": cands[i].get("score"),
               "verifier_score": float(scores[i])} for i in order]
    gold = set(rec.get("gold") or [])
    top1 = ranked[0]["entity"]
    base_top1 = entities[0]
    return {"id": rec.get("id"), "question": rec.get("question"),
            "gold": sorted(gold) if gold else rec.get("gold"),
            "top1": top1, "base_top1": base_top1,
            "hit": int(bool(gold) and top1 in gold),
            "base_hit": int(bool(gold) and base_top1 in gold),
            "ranked": ranked}


def score_pool(rows, ckpt, model_name=None, batch=32, max_len=160,
               device="cuda", limit=0):
    ft, tok = load_verifier(ckpt, model_name, device)
    if limit:
        rows = rows[:limit]
    out = [rerank_record(ft, tok, r, batch, max_len, device) for r in rows]
    n = len(out)
    hits = sum(r["hit"] for r in out)
    base_hits = sum(r["base_hit"] for r in out)
    summary = {
        "pool_n": n, "empty": sum(1 for r in out if not r["ranked"]),
        "avg_candidates": st.mean(len(r["ranked"]) for r in out) if n else 0.0,
        "h1": 100.0 * hits / n if n else 0.0,
        "base_h1": 100.0 * base_hits / n if n else 0.0,
        "delta_pt": 100.0 * (hits - base_hits) / n if n else 0.0,
        "ckpt": os.path.basename(ckpt),
    }
    return out, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--ckpt", default=r"E:\GooseRAG\data\rog_qa\verifier_ft_webqsp_exp_path_s42.pt")
    ap.add_argument("--model", default=None)
    ap.add_argument("--out", default="")
    ap.add_argument("--summary", default="")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=160)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    rows = read_pool(a.pool)
    out, summary = score_pool(rows, a.ckpt, a.model, a.batch, a.max_len, limit=a.limit)
    summary["pool"] = os.path.basename(a.pool)
    summary["oracle_pt"] = 100.0 * sum(
        1 for r, rec in zip(out, rows)
        if set(rec.get("gold") or []) & {c["entity"] for c in rec.get("candidates", [])}
    ) / max(len(out), 1)
    print(json.dumps(summary, ensure_ascii=False, indent=1), flush=True)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as w:
            for r in out:
                w.write(json.dumps(r, ensure_ascii=False) + "\n")
    if a.summary:
        with open(a.summary, "w", encoding="utf-8") as w:
            json.dump(summary, w, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
