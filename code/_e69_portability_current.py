# -*- coding: utf-8 -*-
"""E69: re-score the RoG-7B candidate sets with the current-recipe verifier (3 seeds).

The candidate sets are rebuilt from the RoG relation rules stored in
`rog_plugplay_full.jsonl` (beam 3) and `rog_plugplay_full_joint_b10.jsonl` (beam 10)
plus the WebQSP test graph, using the same undirected-graph BFS as `rog_plugplay.py`.
The rebuild is validated against the stored per-question candidate counts
(1,628/1,628 exact).  Where several rules reach the same entity we use the first
rule in beam order as the representative path (the original script used the
highest-scoring rule, whose scores were not stored).

Outputs: summary JSON (mean/std over seeds, paired McNemar vs RoG-native coverage
ranking) and compact per-question hit files.
"""
import argparse
import glob
import json
import os
import statistics as st
from collections import deque
from math import comb

import pandas as pd
import torch

import eval_e2e as E
from transformers import AutoTokenizer  # noqa: E402

DATA = os.environ.get("GOOSERAG_DATA", r"E:\GooseRAG\data")
D = os.environ.get("GOOSERAG_ROGQA", os.path.join(DATA, "rog_qa"))
ROOT = os.path.dirname(DATA)
SEEDS = (42, 43, 44)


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


def reconstruct(row, qrow):
    adj = build_adj(qrow["graph"])
    cand = {}
    for rule in row.get("rules", []):
        for s in qrow["q_entity"]:
            for path in bfs_rule(adj, str(s).strip(), rule):
                ent = path[-1][2]
                if ent not in cand:
                    cand[ent] = {"count": 0, "chain": path}
                cand[ent]["count"] += 1
    return cand


def mcnemar(b, c):
    m = b + c
    return 1.0 if m == 0 else 2 * sum(comb(m, i) for i in range(min(b, c) + 1)) / 2 ** m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tests", default=os.path.join(DATA, "rog_hf", "webqsp", "test-*.parquet"))
    ap.add_argument("--results", default=os.path.join(ROOT, "results"))
    ap.add_argument("--out", default=os.path.join(D, "e69_portability_current.json"))
    ap.add_argument("--hit-prefix", default=os.path.join(D, "e69_rog"))
    ap.add_argument("--beam3-ckpts", default=",".join(
        os.path.join(D, f"verifier_ft_webqsp_exp_path_s{s}.pt") for s in SEEDS))
    ap.add_argument("--beam10-ckpts", default=",".join(
        os.path.join(D, f"verifier_ft_webqsp_exp_path_s{s}.pt") for s in SEEDS))
    a = ap.parse_args()

    files = sorted(glob.glob(a.tests))
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    byid = {r["id"]: r for r in df.to_dict("records")}
    tok = AutoTokenizer.from_pretrained(E.MODEL_NAMES["rwkv7"], trust_remote_code=True,
                                        local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    ft = E.EvalFTVerifier(E.MODEL_NAMES["rwkv7"], feat_norm="double")
    ft.to("cuda").eval()

    out = {"n": None, "path_rule": "first generated rule in beam order",
           "candidate_rebuild": {}, "summary": {}}
    for tag, rules_name, ckpts_s in (
            ("beam3", "rog_plugplay_full.jsonl", a.beam3_ckpts),
            ("beam10", "rog_plugplay_full_joint_b10.jsonl", a.beam10_ckpts)):
        rows = [json.loads(l) for l in open(os.path.join(a.results, rules_name),
                                            encoding="utf-8") if l.strip()]
        cands = []
        exact = 0
        for row in rows:
            qrow = byid[row["id"]]
            cand = reconstruct(row, qrow)
            if len(cand) == row["n_cand"]:
                exact += 1
            cands.append((row, qrow, cand))
        out["n"] = len(rows)
        out["candidate_rebuild"][tag] = {
            "rules_file": rules_name, "n": len(rows),
            "n_cand_exact": exact,
            "avg_cand": st.mean(len(c) for _, _, c in cands)}
        base = {row["id"]: int(row["hit_cov"]) for row in rows}
        per_seed = []
        hits_by_seed = {}
        for s, ckpt in zip(SEEDS, ckpts_s.split(",")):
            fb = torch.load(ckpt, map_location="cpu", weights_only=False)
            ft.lm.load_state_dict(fb["lm_state"])
            ft.head.load_state_dict(fb["head_state"])
            ft.to("cuda").eval()
            hits, preds = {}, {}
            hit = 0
            for row, qrow, cand in cands:
                gold = set(row["gold"])
                if not cand:
                    preds[row["id"]] = None; hits[row["id"]] = 0; continue
                ents = list(cand.keys())
                texts = [E.prompt_verifier_path(qrow["question"],
                                                [p[1] for p in cand[e]["chain"]], e)
                         for e in ents]
                vs = E.score_ft(ft, tok, texts, "cuda", 32, 160)
                k = max(range(len(ents)), key=lambda j: vs[j])
                preds[row["id"]] = ents[k]
                hits[row["id"]] = int(ents[k] in gold)
                hit += hits[row["id"]]
            n = len(rows)
            ids = [row["id"] for row in rows]
            bo = sum(1 for q in ids if hits[q] and not base[q])
            co = sum(1 for q in ids if base[q] and not hits[q])
            bh = 100 * sum(base[q] for q in ids) / n
            oh = 100 * hit / n
            rec = {"seed": s, "ckpt": os.path.basename(ckpt), "n": n,
                   "ours_pt": oh, "rog_native_pt": bh, "delta_pt": oh - bh,
                   "b_ours_only": bo, "c_native_only": co,
                   "mcnemar_p": mcnemar(bo, co)}
            per_seed.append(rec)
            hits_by_seed[str(s)] = hits
            with open(f"{a.hit_prefix}_{tag}_hits_s{s}.jsonl", "w", encoding="utf-8") as w:
                for q in ids:
                    w.write(json.dumps({"id": q, "hit": hits[q], "pred": preds[q],
                                        "native_hit": base[q]}) + "\n")
            print(f"{tag} s{s}: ours={oh:.2f} native={bh:.2f} "
                  f"delta={oh-bh:+.2f} p={rec['mcnemar_p']:.3g}", flush=True)
        vals = [r["ours_pt"] for r in per_seed]
        out["summary"][tag] = {
            "per_seed": per_seed,
            "ours_mean": st.mean(vals),
            "ours_std": st.stdev(vals),
            "rog_native_pt": per_seed[0]["rog_native_pt"],
            "mean_delta_pt": st.mean(r["delta_pt"] for r in per_seed),
            "max_mcnemar_p": max(r["mcnemar_p"] for r in per_seed),
        }
    json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(out["summary"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
