# -*- coding: utf-8 -*-
"""Rank fusion on the second host: GNN score + our verifier, no retraining."""
import json, os
from math import comb

ROOT = r"E:\GooseRAG"
rows = [json.loads(l) for l in open(os.path.join(ROOT, "data", "rog_qa", "m0_gnnrag_host_eval.jsonl"), encoding="utf-8") if l.strip()]
gold = {}
for l in open(os.path.join(ROOT, "data", "rog_qa", "gnnrag_webqsp_test.jsonl"), encoding="utf-8"):
    if l.strip():
        r = json.loads(l)
        gold[r["id"]] = {c[0] for c in r["cand"]} & set(r["gold"])


def ranks(scores):
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    r = [0.0] * len(scores)
    for pos, i in enumerate(order):
        r[i] = pos
    return r


def evaluate(select, name):
    hits = []
    for r in rows:
        g = gold.get(r["id"], set())
        if not r["mids"]:
            hits.append(0)
            continue
        k = select(r)
        hits.append(int(r["mids"][k] in g))
    h = sum(hits) / len(hits)
    print("%-28s H@1=%.4f" % (name, h))
    return h, hits


base_g, hit_g = evaluate(lambda r: max(range(len(r["mids"])), key=lambda i: r["gnn_scores"][i]), "gnn score")
base_o, hit_o = evaluate(lambda r: max(range(len(r["mids"])), key=lambda i: r["our_scores"][i]), "ours (zero-shot)")

for w in [0.25, 0.5, 0.75]:
    def sel(r, w=w):
        rg = ranks(r["gnn_scores"])
        ro = ranks(r["our_scores"])
        fused = [-(w * rg[i] + (1 - w) * ro[i]) for i in range(len(rg))]
        return max(range(len(fused)), key=lambda i: fused[i])
    h, hit_f = evaluate(sel, f"fusion w_gnn={w}")
    b = sum(1 for x, y in zip(hit_g, hit_f) if not x and y)
    c = sum(1 for x, y in zip(hit_g, hit_f) if x and not y)
    m = b + c
    p = 2 * sum(comb(m, i) for i in range(min(b, c) + 1)) / (2 ** m) if m else 1.0
    print("   vs gnn: delta=%+.4f b/c=%d/%d p=%.3g" % (h - base_g, b, c, p))
