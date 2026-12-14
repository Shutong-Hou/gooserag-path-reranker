# -*- coding: utf-8 -*-
"""E55 table: GNN-RAG host accuracy and verifier delta by host-emitted pool width, with p."""
import json
from math import comb

D = r"E:\GooseRAG\data\rog_qa"


def mcnemar(b, c):
    m = b + c
    return 1.0 if m == 0 else 2 * sum(comb(m, i) for i in range(min(b, c) + 1)) / 2 ** m


rows = [json.loads(l) for l in open(D + r"\m0_gnnrag_host_eval.jsonl", encoding="utf-8") if l.strip()]
edges = [(0, 2), (3, 5), (6, 10), (11, 20), (21, 10 ** 9)]
out = []
print("%-10s %5s %7s %7s %7s %5s %5s %9s" % ("bucket", "n", "host", "ours", "delta", "b", "c", "p"))
for lo, hi in edges:
    sel = [r for r in rows if lo <= r["n_cand"] <= hi]
    n = len(sel)
    h = sum(r["hit_gnn"] for r in sel)
    o = sum(r["hit_ours"] for r in sel)
    b = sum(1 for r in sel if not r["hit_gnn"] and r["hit_ours"])
    c = sum(1 for r in sel if r["hit_gnn"] and not r["hit_ours"])
    lbl = f"{lo}-{hi}" if hi < 10 ** 8 else f"{lo}+"
    p = mcnemar(b, c)
    print("%-10s %5d %7.2f %7.2f %+7.2f %5d %5d %9.4g"
          % (lbl, n, 100 * h / n, 100 * o / n, 100 * (o - h) / n, b, c, p))
    out.append({"bucket": lbl, "n": n, "h1_host": round(100 * h / n, 2),
                "h1_ours": round(100 * o / n, 2), "delta": round(100 * (o - h) / n, 2),
                "b": b, "c": c, "p": round(p, 6)})

with open(D + r"\e55_width_buckets.json", "w", encoding="utf-8") as w:
    json.dump(out, w, indent=1)
print("saved -> e55_width_buckets.json")
