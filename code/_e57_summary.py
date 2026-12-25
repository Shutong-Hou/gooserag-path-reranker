# -*- coding: utf-8 -*-
"""E57 summary: 3-run means for the external rerankers and paired tests vs ours."""
import json
import os
import statistics as st
from math import comb

D = r"E:\GooseRAG\data\rog_qa"


def mcnemar(b, c):
    m = b + c
    return 1.0 if m == 0 else 2 * sum(comb(m, i) for i in range(min(b, c) + 1)) / 2 ** m


def load_hits(path):
    out = {}
    for line in open(path, encoding="utf-8"):
        if not line.strip():
            continue
        d = json.loads(line)
        out[d["id"]] = int(d["hit"])
    return out


def hit_from_preds(path):
    out = {}
    for line in open(path, encoding="utf-8"):
        if not line.strip():
            continue
        d = json.loads(line)
        out[d["id"]] = int(d["hit"])
    return out


runs = {
    "bert_plain": [("orig", None), ("s42", os.path.join(D, "ext_bert_plain_s42_test.json.preds.jsonl")),
                   ("s43", os.path.join(D, "ext_bert_plain_s43_test.json.preds.jsonl"))],
    "bert_path": [("orig", None), ("s42", os.path.join(D, "ext_bert_path_s42_test.json.preds.jsonl")),
                  ("s43", os.path.join(D, "ext_bert_path_s43_test.json.preds.jsonl"))],
}

# original single runs are in the published preds
orig = {
    "bert_plain": os.path.join(D, "ext_bert_plain_test.json.preds.jsonl"),
    "bert_path": os.path.join(D, "ext_bert_path_test.json.preds.jsonl"),
}
vals = {}
for k, items in runs.items():
    v = []
    for tag, p in items:
        if p is None:
            p = orig[k]
        if not os.path.exists(p):
            continue
        h = hit_from_preds(p)
        v.append(100 * sum(h.values()) / len(h))
    vals[k] = v
    print(f"{k:12} " + " ".join(f"{x:6.2f}" for x in v) + f"  mean={st.mean(v):6.2f} std={st.stdev(v):.2f}")

t5 = [57.22, 57.10, 56.85]
print(f"{'t5_path':12} " + " ".join(f"{x:6.2f}" for x in t5) + f"  mean={st.mean(t5):6.2f} std={st.stdev(t5):.2f}")

print("\npath effect per matched run (same seed):")
print(f"  bert orig {vals['bert_path'][0]-vals['bert_plain'][0]:+.2f}")
print(f"  bert s42  {vals['bert_path'][1]-vals['bert_plain'][1]:+.2f}")
print(f"  bert s43  {vals['bert_path'][2]-vals['bert_plain'][2]:+.2f}")
print(f"  mean      {st.mean(vals['bert_path'])-st.mean(vals['bert_plain']):+.2f}")

# paired test: ours vs BERT-path, seed 42 and 43
ours = hit_from_preds(os.path.join(D, "ours_pool200.jsonl"))
for tag, p in [("s42", "ext_bert_path_s42_test.json.preds.jsonl"),
               ("s43", "ext_bert_path_s43_test.json.preds.jsonl")]:
    h = hit_from_preds(os.path.join(D, p))
    ids = [i for i in ours if i in h]
    b = sum(1 for i in ids if not h[i] and ours[i])
    c = sum(1 for i in ids if h[i] and not ours[i])
    do = 100 * sum(ours[i] for i in ids) / len(ids)
    db = 100 * sum(h[i] for i in ids) / len(ids)
    print(f"  ours {do:.2f} vs bert_path {tag} {db:.2f}: delta={do-db:+.2f} b/c={b}/{c} p={mcnemar(b,c):.3g}")
