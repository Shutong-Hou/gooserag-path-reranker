# -*- coding: utf-8 -*-
"""E58: our full retrieval stack -> RoG's reader (the missing third row).

Existing reader rows (both on *RoG's* candidate set):
  RoG retrieval + RoG ordering  + reader = 73.77
  RoG retrieval + our ordering  + reader = 75.55
This script adds:
  our retrieval + our ordering  + reader = ?

Input is a per-question pool dumped by eval_e2e.py --dump, which stores for every candidate
the entity, the relation sequence that reached it and the fused score. Chains are recovered
on the same RoG subgraph with the same rule-matching BFS that the reader-side script uses,
so the reader sees exactly the format it was trained on.
"""
import argparse
import glob
import json
import os
import re
import sys
from collections import deque

import torch

ROOT = os.environ.get("GOOSERAG_ROOT", r"E:\GooseRAG")
D = os.path.join(ROOT, "data", "rog_qa")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

READ_INSTRUCTION = ("Based on the reasoning paths, please answer the given question. "
                    "Please keep the answer as simple as possible and return all the "
                    "possible answers as a list.")
PROMPT_TMPL = "[INST] <<SYS>>\n<</SYS>>\n{instruction}{input} [/INST]"
MAX_PATHS_PER_RULE = 200


def build_adj(graph):
    adj = {}
    for h, r, t in graph:
        adj.setdefault(str(h).strip(), []).append((str(r).strip(), str(t).strip()))
    return adj


def bfs_with_rule(adj, start, rule, max_num=MAX_PATHS_PER_RULE):
    out = []
    q = deque([(start, [])])
    while q and len(out) < max_num:
        cur, path = q.popleft()
        if len(path) == len(rule):
            out.append(path)
            continue
        for r, t in adj.get(cur, []):
            if r != rule[len(path)]:
                continue
            q.append((t, path + [(cur, r, t)]))
    return out


def chain_to_string(chain):
    s = ""
    for i, (h, r, t) in enumerate(chain):
        s += f"{h} -> {r} -> {t}" if i == 0 else f" -> {r} -> {t}"
    return s.strip()


def load_rog(path):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path, use_fast=False, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        path, device_map="auto", torch_dtype=torch.float16, local_files_only=True)
    model.eval()
    return tok, model


@torch.no_grad()
def reader_answer(tok, model, question, chains, max_new_tokens=64):
    q = question if question.endswith("?") else question + "?"
    ctx = "\n".join(chain_to_string(c) for c in chains)
    inp = f"Reasoning Paths:\n{ctx}\n\nQuestion:\n{q}"
    text = PROMPT_TMPL.format(instruction=READ_INSTRUCTION, input=inp)
    ids = tok(text, return_tensors="pt", truncation=True, max_length=4096).to(model.device)
    out = model.generate(**ids, do_sample=False, max_new_tokens=max_new_tokens,
                         pad_token_id=tok.eos_token_id)
    return tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def norm(s):
    return re.sub(r"[^a-z0-9 ]", " ", s.lower()).strip()


def match_answer(ans, gold):
    na = norm(ans)
    toks = set(x for x in re.split(r"[,;\n]", na) if x)
    for g in gold:
        ng = norm(g)
        if ng and (ng in na or ng in toks):
            return 1
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default=os.path.join(D, "_webqsp_test_pool_paths.json"))
    ap.add_argument("--rog-model", default=os.path.join(ROOT, "models", "RoG"))
    ap.add_argument("--rog-data", default=os.path.join(ROOT, "data", "rog_hf", "webqsp"))
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(D, "e58_system_to_reader.jsonl"))
    args = ap.parse_args()

    import pandas as pd
    files = sorted(glob.glob(os.path.join(args.rog_data, "test-*.parquet")))
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    if args.limit:
        df = df.iloc[: args.limit]
    print(f"rows={len(df)}", flush=True)

    raw = json.load(open(args.pool, encoding="utf-8"))
    if isinstance(raw, list):
        pool = {str(r["id"]): r for r in raw}
    else:
        pool = {str(k): v for k, v in raw.items()}
    print(f"pool questions={len(pool)}", flush=True)

    tok, model = load_rog(args.rog_model)
    print("rog reader loaded", flush=True)

    recs, t0, nchain = [], 0.0, 0
    for i, row in df.iterrows():
        q = row["question"]
        gold = set(str(a) for a in row["a_entity"])
        p = pool.get(str(row["id"]))
        if not p:
            recs.append({"id": row["id"], "hit_sys": 0, "n_cand": 0, "gold": sorted(gold)})
            continue
        adj = build_adj(row["graph"])
        topics = [str(x).strip() for x in row["q_entity"]]
        cand = p["cand"][: args.topk]
        chains = []
        for c in cand:
            rels = c.get("rels") or []
            if not rels:
                continue
            found = None
            for t in topics:
                hits = bfs_with_rule(adj, t, rels)
                if hits:
                    found = hits[0]
                    break
            if found:
                chains.append(found)
        if not chains:
            recs.append({"id": row["id"], "hit_sys": 0, "n_cand": len(p["cand"]),
                         "gold": sorted(gold), "ans": "", "n_chain": 0})
            continue
        nchain += len(chains)
        ans = reader_answer(tok, model, q, chains)
        recs.append({"id": row["id"], "hit_sys": match_answer(ans, gold),
                     "n_cand": len(p["cand"]), "n_chain": len(chains),
                     "gold": sorted(gold), "ans": ans})
        if (len(recs)) % 100 == 0:
            print(f"  {len(recs)}/{len(df)} h1={sum(r['hit_sys'] for r in recs)/len(recs):.4f}",
                  flush=True)

    with open(args.out, "w", encoding="utf-8") as w:
        for r in recs:
            w.write(json.dumps(r, ensure_ascii=False) + "\n")
    n = len(recs)
    h1 = sum(r["hit_sys"] for r in recs) / max(n, 1)
    res = {"n": n, "h1_system_to_reader": round(100 * h1, 2),
           "avg_chain": round(nchain / max(n, 1), 2),
           "ref_rog_to_reader": 73.77, "ref_rog_rerank_to_reader": 75.55}
    print(json.dumps(res, indent=1), flush=True)
    with open(args.out + ".summary.json", "w", encoding="utf-8") as w:
        json.dump(res, w, indent=1)


if __name__ == "__main__":
    main()
