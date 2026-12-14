# -*- coding: utf-8 -*-
"""E55-control: hold the *questions* fixed, vary only the pool width.

Cohort = questions whose GNN-RAG pool has >= 21 candidates (the bucket where the verifier
turned positive). For each question we truncate the pool to its first k candidates (the
host's own order) and recompute both rankings on exactly those top-k. This separates the
effect of pool width from the effect of question difficulty, which the raw buckets confound.
"""
import json
from math import comb

D = r"E:\GooseRAG\data\rog_qa"
HOST = D + r"\m0_gnnrag_host_eval.jsonl"
GOLD = D + r"\gnnrag_webqsp_test.jsonl"


def mcnemar(b, c):
    m = b + c
    return 1.0 if m == 0 else 2 * sum(comb(m, i) for i in range(min(b, c) + 1)) / 2 ** m


gold = {}
for line in open(GOLD, encoding="utf-8"):
    if line.strip():
        d = json.loads(line)
        gold[d["id"]] = set(d["gold"])

rows = [json.loads(l) for l in open(HOST, encoding="utf-8") if l.strip()]
rows = [r for r in rows if r["id"] in gold]

# sanity: is the stored order the host's score order?
mono = sum(1 for r in rows if all(r["gnn_scores"][i] >= r["gnn_scores"][i + 1]
                                for i in range(len(r["gnn_scores"]) - 1)))
print(f"questions={len(rows)} score-monotone={mono} ({100*mono/len(rows):.1f}%)")

cohort = [r for r in rows if r["n_cand"] >= 21]
print(f"cohort (>=21 cand): n={len(cohort)} avg_pool={sum(r['n_cand'] for r in cohort)/len(cohort):.1f}")

res = []
for k in [5, 10, 20, 40, 10 ** 9]:
    h = o = gin = 0
    b = c = 0
    for r in cohort:
        g = gold[r["id"]]
        kk = min(k, r["n_cand"])
        mids = r["mids"][:kk]
        gin += int(bool(g & set(mids)))
        ph = max(range(kk), key=lambda j: r["gnn_scores"][j])
        po = max(range(kk), key=lambda j: r["our_scores"][j])
        hh = int(mids[ph] in g)
        oo = int(mids[po] in g)
        h += hh
        o += oo
        if not hh and oo:
            b += 1
        elif hh and not oo:
            c += 1
    n = len(cohort)
    row = {"k": ("all" if k > 10 ** 8 else k),
           "mean_pool": round(sum(min(k, r["n_cand"]) for r in cohort) / n, 1),
           "gold_in_pool": round(100 * gin / n, 2),
           "h1_host": round(100 * h / n, 2), "h1_ours": round(100 * o / n, 2),
           "delta": round(100 * (o - h) / n, 2),
           "b": b, "c": c, "p": round(mcnemar(b, c), 4)}
    res.append(row)
    print(json.dumps(row), flush=True)

with open(D + r"\e55_width_control.json", "w", encoding="utf-8") as w:
    json.dump({"cohort_n": len(cohort), "rows": res}, w, indent=1)
print("saved -> e55_width_control.json")
