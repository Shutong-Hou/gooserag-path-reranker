# -*- coding: utf-8 -*-
"""E56 summary: 3-seed CWQ four-arm table and per-seed deltas."""
import json
import os
import statistics as st
from math import comb

D = r"E:\GooseRAG\data\rog_qa"
d = json.load(open(os.path.join(D, "e56_cwq_3seed.json"), encoding="utf-8"))

arms = {"plain": ["plain", "plain_s43", "plain_s44"],
        "hop1": ["hop1", "hop1_s43", "hop1_s44"],
        "full": ["full", "full_s43", "full_s44"],
        "type": ["type", "type_s43", "type_s44"]}

print("arm     s42     s43     s44    mean    std")
res = {}
for a, ks in arms.items():
    v = [100 * d[k]["hits1"] for k in ks]
    res[a] = v
    print(f"{a:6} {v[0]:7.2f} {v[1]:7.2f} {v[2]:7.2f} {st.mean(v):7.2f} {st.stdev(v):6.2f}")

print("\nper-seed delta vs plain, and seed-mean:")
for a in ["hop1", "full", "type"]:
    ds = [res[a][i] - res["plain"][i] for i in range(3)]
    print(f"  {a:5} " + " ".join(f"{x:+6.2f}" for x in ds) + f"  mean={st.mean(ds):+6.2f}")

print("\nper-seed type-full gap:")
g = [res["type"][i] - res["full"][i] for i in range(3)]
print("  " + " ".join(f"{x:+6.2f}" for x in g) + f"  mean={st.mean(g):+6.2f}")

# per-seed McNemar deltas already inside the json
print("\nper-seed paired tests (from p2_rescore):")
for pair in ["full_vs_plain", "hop1_vs_plain", "type_vs_plain"]:
    row = d["paired"][pair]
    print(f"  {pair:16} delta={row['delta_pt']:+.2f} b/c={row['b_onlyA']}/{row['c_onlyB']} p={row['mcnemar_p']:.3g}")
for s in ["s43", "s44"]:
    for arm in ["full", "hop1", "type"]:
        pair = f"{arm}_{s}_vs_plain"
        row = d["paired"][pair]
        print(f"  {pair:16} delta={row['delta_pt']:+.2f} b/c={row['b_onlyA']}/{row['c_onlyB']} p={row['mcnemar_p']:.3g}")

# pooled test: average the three seed hit vectors per arm, then compare arms question-wise
hits = {}
for line in open(os.path.join(D, "e56_cwq_3seed_hits.jsonl"), encoding="utf-8"):
    r = json.loads(line)
    hits[r["arm"]] = r["hits"]


def avg_vec(ks):
    n = len(hits[ks[0]])
    return [sum(hits[k][i] for k in ks) / 3.0 for i in range(n)]


print("\npooled over seeds (mean hit rate per question, reported as points):")
for a in ["plain", "hop1", "full", "type"]:
    v = avg_vec(arms[a])
    print(f"  {a:6} {100*sum(v)/len(v):6.2f}")
for a in ["hop1", "full", "type"]:
    va, vb = avg_vec(arms[a]), avg_vec(arms["plain"])
    # sign test on per-question differences of the averaged rate
    pos = sum(1 for x, y in zip(va, vb) if x > y + 1e-9)
    neg = sum(1 for x, y in zip(va, vb) if y > x + 1e-9)
    m = pos + neg
    p = 2 * sum(comb(m, i) for i in range(min(pos, neg) + 1)) / (2 ** m) if m else 1.0
    print(f"  {a:5} vs plain: delta={100*(sum(va)-sum(vb))/len(va):+.2f} "
          f"q-wins/losses={pos}/{neg} sign-test p={p:.3g}")
