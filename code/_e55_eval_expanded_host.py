# -*- coding: utf-8 -*-
"""E55: does the boundary rule predict transfer? Rank the *same* host pool at several widths.

For each width k we take the first k candidates of the nested pool (GNN-scored first, then
BFS hop, then degree) and compare two ranking functions on exactly those candidates:
  host : GNN-RAG's own score when present, otherwise BFS order (it has no other signal)
  ours : our path-conditioned verifier, no retraining
The narrow width (only GNN-scored candidates, ~8) must reproduce the published -1.9.
"""
import argparse
import json
import os
import time
from math import comb

import torch

ROOT = r"E:\GooseRAG"
import sys
sys.path.insert(0, os.path.join(ROOT, "code", "rog_qa_1127"))


def mcnemar(b, c):
    m = b + c
    if m == 0:
        return 1.0
    return 2 * sum(comb(m, i) for i in range(min(b, c) + 1)) / (2 ** m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "rog_qa", "e55_host_expanded.jsonl"))
    ap.add_argument("--verifier-ft", default=os.path.join(ROOT, "data", "rog_qa", "verifier_ft_webqsp_rwkv7_listwise_path_s42.pt"))
    ap.add_argument("--widths", default="8,20,50,100,200")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "rog_qa", "e55_expanded_host_eval.jsonl"))
    args = ap.parse_args()

    widths = [int(x) for x in args.widths.split(",")]

    import eval_e2e as E
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(E.MODEL_NAMES["rwkv7"], trust_remote_code=True, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    ft = E.EvalFTVerifier(E.MODEL_NAMES["rwkv7"], feat_norm="double")
    fb = torch.load(args.verifier_ft, map_location="cpu", weights_only=False)
    ft.lm.load_state_dict(fb["lm_state"])
    ft.head.load_state_dict(fb["head_state"])
    ft.to("cuda").eval()
    print("verifier loaded", flush=True)

    rows = [json.loads(l) for l in open(args.data, encoding="utf-8") if l.strip()]
    if args.limit:
        rows = rows[: args.limit]

    recs, t0 = [], time.time()
    for i, r in enumerate(rows):
        gold = set(r["gold"])
        cand = r["cand"]
        texts = [E.prompt_verifier_path(r["question"], c[3], c[1]) for c in cand]
        vs = E.score_ft(ft, tok, texts, "cuda", 32, 160)
        # host order: scored first by score desc, unscored after in BFS order (already sorted)
        host_order = sorted(range(len(cand)),
                            key=lambda k: (cand[k][2] is None, -(cand[k][2] or 0.0)))
        ours_order = sorted(range(len(cand)), key=lambda k: -vs[k])
        rec = {"id": r["id"], "n_cand": len(cand),
               "n_scored": sum(1 for c in cand if c[2] is not None),
               "gold_in_pool": int(bool(gold & {c[0] for c in cand})),
               "mids": [c[0] for c in cand],
               "vs": [float(v) for v in vs],
               "host_order": host_order}
        recs.append(rec)
        if (i + 1) % 200 == 0:
            print(f"  {i+1}/{len(rows)} {(time.time()-t0)/(i+1):.3f}s/q", flush=True)

    # per-width metrics
    res = {"n": len(recs), "avg_pool": sum(r["n_cand"] for r in recs) / len(recs),
           "avg_scored": sum(r["n_scored"] for r in recs) / len(recs), "widths": {}}
    src = {r["id"]: set(r["gold"]) for r in rows}
    for k in widths:
        hg = ho = gin = 0
        b = c = 0
        for r in recs:
            gold = src[r["id"]]
            kk = min(k, r["n_cand"])
            gin += int(bool(gold & set(r["mids"][:kk])))
            ph = r["host_order"][0]
            po = max(range(kk), key=lambda j: r["vs"][j])
            hh = int(r["mids"][ph] in gold) if ph < kk else 0
            oo = int(r["mids"][po] in gold)
            hg += hh
            ho += oo
            if not hh and oo:
                b += 1
            elif hh and not oo:
                c += 1
        n = len(recs)
        res["widths"][k] = {"gold_in_pool": round(100 * gin / n, 2),
                            "h1_host": round(100 * hg / n, 2),
                            "h1_ours": round(100 * ho / n, 2),
                            "delta": round(100 * (ho - hg) / n, 2),
                            "mcnemar_b": b, "mcnemar_c": c, "mcnemar_p": mcnemar(b, c)}
        print(f"k={k:3d} gold_in={100*gin/n:5.2f} host={100*hg/n:5.2f} "
              f"ours={100*ho/n:5.2f} delta={100*(ho-hg)/n:+5.2f} p={mcnemar(b,c):.3g}", flush=True)

    # narrow-pool verification: only GNN-scored candidates
    hg = ho = 0
    b = c = 0
    src = {r["id"]: set(r["gold"]) for r in rows}
    for r in recs:
        gold = src[r["id"]]
        idx = [j for j in range(r["n_cand"]) if j < r["n_scored"]]
        if not idx:
            continue
        ph = idx[0]
        po = max(idx, key=lambda j: r["vs"][j])
        hh, oo = int(r["mids"][ph] in gold), int(r["mids"][po] in gold)
        hg += hh; ho += oo
        if not hh and oo:
            b += 1
        elif hh and not oo:
            c += 1
    n = len(recs)
    res["narrow_gnn_only"] = {"n": n, "h1_host": round(100 * hg / n, 2), "h1_ours": round(100 * ho / n, 2),
                              "delta": round(100 * (ho - hg) / n, 2), "mcnemar_b": b, "mcnemar_c": c,
                              "mcnemar_p": mcnemar(b, c)}
    print("narrow(GNN-scored only):", json.dumps(res["narrow_gnn_only"]), flush=True)

    with open(args.out, "w", encoding="utf-8") as w:
        for r in recs:
            w.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(args.out + ".summary.json", "w", encoding="utf-8") as w:
        json.dump(res, w, indent=1)
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
