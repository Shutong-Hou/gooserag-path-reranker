# -*- coding: utf-8 -*-
"""E55: expand GNN-RAG's short/precise pool into a recall-oriented one, same host, same KG.

Idea
----
The boundary rule says the verifier pays off on recall-oriented candidate sets and not on
short, high-precision ones. GNN-RAG's ReaRev pool has 8.1 candidates and 88.8% gold recall,
which is exactly the regime where we lose 1.9 points. This script keeps the host's own
subgraph and its own scores, but *widens the pool* by breadth-first expansion from the
topics, so that the pool becomes recall-oriented while the ranking signal of the host stays
untouched. If the boundary rule is causal rather than descriptive, the verifier's delta
should turn positive and grow with pool width.

Output
------
e55_host_expanded.jsonl
  {id, question, gold, cand: [[mid, name, gnn_score_or_null, path, bfs_hop]]}
Candidates are ordered by (GNN-scored first, then BFS hop, then subgraph degree) and capped
at --max-cand, so a prefix of length k is itself a valid nested pool.
"""
import argparse
import json
import os
import re
from collections import deque

ROOT = r"E:\GooseRAG"
GNN = os.path.join(ROOT, "models", "GNN-RAG")
INFO = os.path.join(GNN, "results", "gnn", "rearev-sbert_test.info")
DATA = os.path.join(GNN, "data", "webqsp")
NAMES = os.path.join(ROOT, "third_party", "cmavro-GNN-RAG-28d31bc", "llm", "entities_names.json")
OUT = os.path.join(ROOT, "data", "rog_qa", "e55_host_expanded.jsonl")


def load_lines(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def norm_q(s):
    s = s.replace(" ##", "").lower()
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    return " ".join(s.split())


def load_names(path):
    s = open(path, encoding="utf-8").read()
    pat = re.compile(r'"(m\.[A-Za-z0-9_]+)"\s*:\s*"((?:[^"\\]|\\.)*)"')
    d = {}
    for m in pat.finditer(s):
        try:
            d[m.group(1)] = json.loads('"' + m.group(2) + '"')
        except Exception:
            d[m.group(1)] = m.group(2)
    return d


def bfs_all(adj, topics, max_hops):
    """Shortest relation path from any topic to every reachable entity."""
    best = {}
    q = deque()
    for t in topics:
        best[t] = (0, [])
        q.append(t)
    while q:
        node = q.popleft()
        hop, rels = best[node]
        if hop >= max_hops:
            continue
        for rel, nxt in adj.get(node, []):
            if nxt in best:
                continue
            best[nxt] = (hop + 1, rels + [rel])
            q.append(nxt)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-hops", type=int, default=2)
    ap.add_argument("--max-cand", type=int, default=200)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()

    ents = [l.strip() for l in open(os.path.join(DATA, "entities.txt"), encoding="utf-8")]
    ent2id = {e: i for i, e in enumerate(ents)}
    rels = [l.strip() for l in open(os.path.join(DATA, "relations.txt"), encoding="utf-8")]
    mid2name = load_names(NAMES)
    info = {norm_q(r["question"]): r for r in load_lines(INFO)}
    data = load_lines(os.path.join(DATA, "test.json"))
    print(f"ents={len(ents)} rels={len(rels)} names={len(mid2name)} info={len(info)} data={len(data)}", flush=True)

    out = []
    stats = {"questions": 0, "avg_pool": 0.0, "gold_in_narrow": 0, "gold_in_expanded": 0,
             "questions_widened": 0, "unmatched": 0, "bfs_truncated": 0}
    tot_pool = 0
    for row in data:
        q = row["question"].strip()
        r = info.get(norm_q(q))
        if r is None:
            stats["unmatched"] += 1
            continue
        gold = list(r.get("answers") or [])
        if not gold:
            continue
        adj = {}
        for h, rl, t in row["subgraph"]["tuples"]:
            name = rels[rl] if rl < len(rels) else str(rl)
            adj.setdefault(h, []).append((name, t))
            adj.setdefault(t, []).append((name, h))
        topics = list(row["entities"])
        reach = bfs_all(adj, topics, args.max_hops)
        deg = {k: len(v) for k, v in adj.items()}

        gnn = {}
        for mid, score in (r.get("cand") or []):
            gnn[mid] = float(score)

        cand = []
        for cid, (hop, path) in reach.items():
            if cid >= len(ents):
                continue
            mid = ents[cid]
            if mid in topics:          # a topic is never the answer of its own question
                continue
            cand.append([mid, mid2name.get(mid, mid), gnn.get(mid), path, hop])

        # order: GNN-scored first (by score), then nearer hops, then higher degree, then mid
        cand.sort(key=lambda c: (c[2] is None, -(c[2] or 0.0), c[4],
                                 -deg.get(ent2id.get(c[0], -1), 0), c[0]))
        if len(cand) > args.max_cand:
            stats["bfs_truncated"] += 1
            cand = cand[: args.max_cand]
        if not cand:
            continue

        gold_set = set(gold)
        narrow = {m for m in gnn}
        stats["questions"] += 1
        tot_pool += len(cand)
        if gold_set & narrow:
            stats["gold_in_narrow"] += 1
        if gold_set & {c[0] for c in cand}:
            stats["gold_in_expanded"] += 1
        if len(cand) > len(narrow):
            stats["questions_widened"] += 1
        out.append({"id": row["id"], "question": q, "gold": gold, "cand": cand})

    with open(args.out, "w", encoding="utf-8") as w:
        for r in out:
            w.write(json.dumps(r, ensure_ascii=False) + "\n")

    n = max(stats["questions"], 1)
    stats["avg_pool"] = round(tot_pool / n, 2)
    stats["gold_in_narrow_rate"] = round(stats["gold_in_narrow"] / n, 4)
    stats["gold_in_expanded_rate"] = round(stats["gold_in_expanded"] / n, 4)
    print(json.dumps(stats, indent=1), flush=True)
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
