# -*- coding: utf-8 -*-
"""E75: plug-and-play external candidate pools for WebQSP (1,627 canonical test rows).

Builds two path-annotated candidate pools without using our learned walker:

  * bm25_subgraph: BM25 over relation-name tokens ranks relation expansions from
    the topic entity over the question subgraph (undirected adjacency, generic
    relations banned, beam 200, top-15 relations/node, <=128 children/relation,
    <=2 hops, top-200 candidates by path BM25 score).
  * rog_beam3_plus_1hop: RoG's stored beam-3 rule candidates (reconstructed
    exactly as in E69) expanded by one graph hop (same undirected adjacency),
    ranked by the RoG-style supporting-rule count (base candidates) followed by
    expansion order; capped at 200 candidates.

Both pools use the schema consumed by `gooserag_adapter.py`.  The current-recipe
frozen path verifier (seeds 42/43/44) is then applied without host training.
Outputs: gzipped pools, per-question hit files, and `e75_external_pools.json`.
"""
import argparse
import glob
import gzip
import json
import math
import os
import re
import statistics as st
import sys
from collections import Counter, deque
from math import comb

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import eval_e2e as E  # noqa: E402
import gooserag_adapter as A  # noqa: E402

DATA = os.environ.get("GOOSERAG_DATA", r"E:\GooseRAG\data")
D = os.environ.get("GOOSERAG_ROGQA", os.path.join(DATA, "rog_qa"))


def _default_results():
    """Find the directory holding rog_plugplay_full.jsonl (env override first)."""
    cands = [
        os.environ.get("GOOSERAG_RESULTS", ""),
        os.environ.get("GOOSERAG_RELEASE_RESULTS", ""),
        os.path.abspath(os.path.join(HERE, "..", "..", "results")),
        os.path.abspath(os.path.join(HERE, "..", "results")),
        os.path.abspath(os.path.join(HERE, "..", "..", "_release", "results")),
        r"E:\GooseRAG\_release\results",
    ]
    for c in cands:
        if c and os.path.exists(os.path.join(c, "rog_plugplay_full.jsonl")):
            return c
    return next(c for c in cands if c)


RELEASE_RESULTS = _default_results()
SEEDS = (42, 43, 44)


def toks(s):
    return re.findall(r"[a-z0-9]+", str(s).lower())


def build_adj(graph):
    adj = {}
    for h, r, t in graph:
        h = str(h).strip(); t = str(t).strip(); r = str(r).strip()
        adj.setdefault(h, {})[t] = r
        adj.setdefault(t, {})[h] = r
    return {k: [(r, nb) for nb, r in v.items()] for k, v in adj.items()}


def bfs_rule(adj, start, rule, max_num=200):
    out = []
    q = deque([(start, [])])
    while q and len(out) < max_num:
        cur, path = q.popleft()
        if len(path) == len(rule):
            out.append(path); continue
        for rr, t in adj.get(cur, []):
            if rr != rule[len(path)]:
                continue
            q.append((t, path + [(cur, rr, t)]))
    return out


class BM25:
    def __init__(self, rows, k1=1.2, b=0.75):
        self.k1, self.b = k1, b
        self.doc_tokens = {}
        for row in rows:
            for _, r, _ in row["graph"]:
                r = str(r).strip()
                if r not in self.doc_tokens:
                    self.doc_tokens[r] = toks(r)
        df = Counter()
        for ts in self.doc_tokens.values():
            for x in set(ts):
                df[x] += 1
        self.n = len(self.doc_tokens)
        self.avgdl = sum(len(ts) for ts in self.doc_tokens.values()) / max(self.n, 1)
        self.idf = {x: math.log(1 + (self.n - df[x] + 0.5) / (df[x] + 0.5)) for x in df}

    def score(self, q_terms, rel):
        ts = self.doc_tokens.get(rel)
        if not ts:
            return 0.0
        tf = Counter(ts); dl = len(ts)
        s = 0.0
        for x in set(q_terms):
            f = tf.get(x, 0)
            if f:
                s += self.idf.get(x, 0.0) * f * (self.k1 + 1) / (
                    f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
        return s


def bm25_pool(qrow, bm, max_hops=2, beam=200, topk_rel=15,
              max_children=128, max_cands=200):
    adj = build_adj(qrow["graph"])
    qt = Counter(toks(qrow["question"]))
    cache = {}

    def rs(rel):
        if rel not in cache:
            cache[rel] = bm.score(qt, rel)
        return cache[rel]

    starts = [str(s).strip() for s in qrow["q_entity"]]
    frontier = [(s, [], 0.0) for s in starts]
    cands = {}
    for hop in range(1, max_hops + 1):
        nxt = []
        for node, path, ps in frontier:
            byrel = {}
            for rel, nb in adj.get(node, []):
                if E.is_generic(rel):
                    continue
                byrel.setdefault(rel, []).append(nb)
            rels = sorted(byrel.keys(), key=lambda r: -rs(r))[:topk_rel]
            for rel in rels:
                sc = rs(rel)
                for nb in byrel[rel][:max_children]:
                    if nb in starts:
                        continue
                    np = path + [rel]; ns = ps + sc
                    if nb not in cands or ns > cands[nb][0]:
                        cands[nb] = (ns, np, hop)
                    nxt.append((nb, np, ns))
        best = {}
        for node, path, s in nxt:
            if node not in best or s > best[node][1]:
                best[node] = (path, s)
        frontier = [(n, p, s) for n, (p, s) in sorted(
            best.items(), key=lambda kv: (-kv[1][1], kv[0]))[:beam]]
    items = sorted(cands.items(), key=lambda kv: (-kv[1][0], len(kv[1][1]), kv[0]))[:max_cands]
    return [{"entity": e, "path": v[1], "score": round(float(v[0]), 6)}
            for e, v in items]


def rog_1hop_pool(rule_row, qrow, max_cands=200):
    adj = build_adj(qrow["graph"])
    cand = {}
    order = 0
    for rule in rule_row.get("rules", []):
        for s in qrow["q_entity"]:
            for path in bfs_rule(adj, str(s).strip(), rule):
                ent = path[-1][2]
                if ent not in cand:
                    cand[ent] = {"count": 0, "chain": path, "idx": order}
                    order += 1
                cand[ent]["count"] += 1
    base_n = len(cand)
    # one-hop expansion from every base candidate, undirected adjacency, generic banned
    for ent, v in list(cand.items()):
        for rel, nb in adj.get(ent, []):
            if E.is_generic(rel):
                continue
            if nb not in cand:
                cand[nb] = {"count": 0, "chain": v["chain"] + [(ent, rel, nb)],
                            "idx": order}
                order += 1
    # base candidates ranked by supporting-rule count; expansions (count 0) after them
    ranked = sorted(cand.items(), key=lambda kv: (-kv[1]["count"], kv[1]["idx"]))[:max_cands]
    out = []
    for ent, v in ranked:
        out.append({"entity": ent, "path": [p[1] for p in v["chain"]],
                    "score": float(v["count"])})
    return out, base_n


def mcnemar(b, c):
    m = b + c
    return 1.0 if m == 0 else 2 * sum(comb(m, i) for i in range(min(b, c) + 1)) / 2 ** m


def write_gz_jsonl(path, rows):
    with gzip.open(path, "wt", encoding="utf-8") as w:
        for r in rows:
            w.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tests", default=os.path.join(DATA, "rog_hf", "webqsp", "test-*.parquet"))
    ap.add_argument("--mined", default=os.path.join(D, "mined_webqsp_test_vghn.jsonl"))
    ap.add_argument("--rules", default=os.path.join(RELEASE_RESULTS, "rog_plugplay_full.jsonl"))
    ap.add_argument("--out-dir", default=D)
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--build-only", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    files = sorted(glob.glob(a.tests))
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    byid = {r["id"]: r for r in df.to_dict("records")}
    mined = [json.loads(l) for l in open(a.mined, encoding="utf-8") if l.strip()]
    ids = [r["id"] for r in mined]
    gold_by = {r["id"]: r["gold"] for r in mined}
    if a.limit:
        ids = ids[:a.limit]
    test_rows = [byid[i] for i in ids]

    # ---- build BM25-style pool
    bm = BM25(test_rows)
    bm_rows = []
    for qid, qrow in zip(ids, test_rows):
        cands = bm25_pool(qrow, bm)
        bm_rows.append({"id": qid, "question": qrow["question"],
                        "gold": sorted(gold_by[qid]), "source": "bm25_subgraph",
                        "candidates": cands})
    # ---- build RoG beam3 + 1-hop pool
    rule_rows = [json.loads(l) for l in open(a.rules, encoding="utf-8") if l.strip()]
    rule_by = {r["id"]: r for r in rule_rows}
    rg_rows, base_sizes = [], []
    for qid, qrow in zip(ids, test_rows):
        cands, bn = rog_1hop_pool(rule_by[qid], qrow)
        base_sizes.append(bn)
        rg_rows.append({"id": qid, "question": qrow["question"],
                        "gold": sorted(gold_by[qid]), "source": "rog_beam3_plus_1hop",
                        "candidates": cands})

    out_summary = {"n": len(ids), "pools": {}}
    for name, rows, extra in (
            ("bm25_subgraph", bm_rows, {}),
            ("rog_beam3_plus_1hop", rg_rows,
             {"rog_base_avg_candidates": st.mean(base_sizes)})):
        sizes = [len(r["candidates"]) for r in rows]
        oracle = sum(1 for r in rows if set(r["gold"]) & {c["entity"] for c in r["candidates"]})
        base_hits = [int(bool(r["candidates"]) and
                          r["candidates"][0]["entity"] in set(r["gold"])) for r in rows]
        summary = {
            "n": len(rows),
            "avg_candidates": st.mean(sizes),
            "zero_candidates": sum(1 for x in sizes if x == 0),
            "oracle_pt": 100.0 * oracle / len(rows),
            "base_h1_pt": 100.0 * sum(base_hits) / len(rows),
            **extra,
        }
        out_summary["pools"][name] = summary
        pool_path = os.path.join(a.out_dir, f"gooserag_pathpools_webqsp_{name}.jsonl.gz")
        write_gz_jsonl(pool_path, rows)
        print(f"[{name}] n={len(rows)} avg={summary['avg_candidates']:.2f} "
              f"zero={summary['zero_candidates']} oracle={summary['oracle_pt']:.2f} "
              f"base_h1={summary['base_h1_pt']:.2f} -> {pool_path}", flush=True)

    if a.build_only:
        with open(os.path.join(a.out_dir, "e75_external_pools_build.json"), "w",
                  encoding="utf-8") as w:
            json.dump(out_summary, w, ensure_ascii=False, indent=1)
        return

    seeds = [int(s) for s in a.seeds.split(",") if s.strip()]
    for name, rows in (("bm25_subgraph", bm_rows), ("rog_beam3_plus_1hop", rg_rows)):
        summary = out_summary["pools"][name]
        base_hits = [int(bool(r["candidates"]) and
                          r["candidates"][0]["entity"] in set(r["gold"])) for r in rows]
        summary["per_seed"] = []
        for s in seeds:
            ckpt = os.path.join(D, f"verifier_ft_webqsp_exp_path_s{s}.pt")
            ft, tok = A.load_verifier(ckpt)
            hits, base_preds = [], []
            with open(os.path.join(a.out_dir, f"e75_{name}_hits_s{s}.jsonl"), "w",
                      encoding="utf-8") as w:
                for rec in rows:
                    res = A.rerank_record(ft, tok, rec)
                    h = res["hit"]; bh = res["base_hit"]
                    hits.append(h); base_preds.append(bh)
                    w.write(json.dumps({"id": rec["id"], "hit": h, "base_hit": bh,
                                        "pred": res["top1"], "base_top1": res["base_top1"],
                                        "n_cand": len(rec["candidates"])}) + "\n")
            n = len(rows)
            oh = 100.0 * sum(hits) / n
            bh = 100.0 * sum(base_preds) / n
            b_ = sum(1 for x, y in zip(base_preds, hits) if y and not x)
            c_ = sum(1 for x, y in zip(base_preds, hits) if x and not y)
            rec = {"seed": s, "h1_pt": oh, "base_h1_pt": bh,
                   "delta_pt": oh - bh, "b_verifier_only": b_,
                   "c_base_only": c_, "mcnemar_p": mcnemar(b_, c_)}
            summary["per_seed"].append(rec)
            print(f"[{name}] s{s}: verifier={oh:.2f} base={bh:.2f} "
                  f"delta={oh-bh:+.2f} p={rec['mcnemar_p']:.3g}", flush=True)
        vals = [x["h1_pt"] for x in summary["per_seed"]]
        summary["verifier_mean_pt"] = st.mean(vals)
        summary["verifier_std_pt"] = st.stdev(vals) if len(vals) > 1 else 0.0
        summary["mean_delta_pt"] = st.mean(x["delta_pt"] for x in summary["per_seed"])
        summary["max_mcnemar_p"] = max(x["mcnemar_p"] for x in summary["per_seed"])
    with open(os.path.join(a.out_dir, "e75_external_pools.json"), "w",
              encoding="utf-8") as w:
        json.dump(out_summary, w, ensure_ascii=False, indent=1)
    print(json.dumps(out_summary, ensure_ascii=False, indent=1), flush=True)


if __name__ == "__main__":
    main()
