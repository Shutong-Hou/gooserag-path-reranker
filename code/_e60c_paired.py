# -*- coding: utf-8 -*-
"""E60c: paired tests, our new 3-seed path verifier vs BERT-path on the same pool.

Both use path_groups_webqsp_train.jsonl (2218 groups) and mined_webqsp_test_vghn.jsonl,
so the comparison is now like-for-like: same data, same recipe, same pool.
"""
import json
import os
from math import comb

D = r"E:\GooseRAG\data\rog_qa"


def mcnemar(b, c):
    m = b + c
    return 1.0 if m == 0 else 2 * sum(comb(m, i) for i in range(min(b, c) + 1)) / 2 ** m


def ours_hits(dump_path):
    rows = json.load(open(dump_path, encoding="utf-8"))
    out = {}
    for r in rows:
        gr = r.get("gold_rank")
        out[r["id"]] = 1 if (gr is not None and gr == 0) else 0
    return out


def preds_hits(path):
    out = {}
    for line in open(path, encoding="utf-8"):
        if line.strip():
            d = json.loads(line)
            out[d["id"]] = int(d["hit"])
    return out


print("our path verifier (new, 2218 groups):")
ours = {}
for s in (42, 43, 44):
    p = os.path.join(D, f"dump_e60_ours_path_s{s}.json")
    if not os.path.exists(p):
        print("  missing", p)
        continue
    h = ours_hits(p)
    ours[s] = h
    print(f"  s{s}: n={len(h)} h1={100*sum(h.values())/len(h):.2f}")

print("\nBERT path (same groups, 2218):")
bert = {}
for s in (42, 43):
    p = os.path.join(D, f"ext_bert_path_s{s}_test.json.preds.jsonl")
    h = preds_hits(p)
    bert[s] = h
    print(f"  s{s}: n={len(h)} h1={100*sum(h.values())/len(h):.2f}")

print("\npaired, same seed (ours - BERT):")
for s in (42, 43):
    if s not in ours or s not in bert:
        continue
    ids = [i for i in ours[s] if i in bert[s]]
    b = sum(1 for i in ids if not bert[s][i] and ours[s][i])
    c = sum(1 for i in ids if bert[s][i] and not ours[s][i])
    do = 100 * sum(ours[s][i] for i in ids) / len(ids)
    db = 100 * sum(bert[s][i] for i in ids) / len(ids)
    print(f"  s{s}: ours {do:.2f} vs bert {db:.2f}  delta={do-db:+.2f}  b/c={b}/{c}  p={mcnemar(b,c):.3g}")

# T5 single run cannot be paired by seed; compare per question against our s42
t5 = preds_hits(os.path.join(D, "ext_t5_path_s42_test.json.preds.jsonl"))
if 42 in ours:
    ids = [i for i in ours[42] if i in t5]
    b = sum(1 for i in ids if not t5[i] and ours[42][i])
    c = sum(1 for i in ids if t5[i] and not ours[42][i])
    do = 100 * sum(ours[42][i] for i in ids) / len(ids)
    dt = 100 * sum(t5[i] for i in ids) / len(ids)
    print(f"\n  T5 s42 vs ours s42: ours {do:.2f} vs t5 {dt:.2f} delta={do-dt:+.2f} b/c={b}/{c} p={mcnemar(b,c):.3g}")
