# -*- coding: utf-8 -*-
"""E66: our path verifier accuracy on the top-100 walker-ranked candidate pool.

`dump_e60_ours_path_s*.json` stores, for every question, all 200 verifier-scored
candidates with their fused score (gamma*walker + beta*verifier; gamma=0.5, beta=2.0)
in `cand`. Restricting those candidates to the first 100 entries of the walker-ranked
pool in mined_webqsp_test_vghn.jsonl and taking the maximum fused score replicates
evaluating the same checkpoint with --verifier-top 100 (no re-scoring needed).
"""
import json
import os
import statistics as st

D = r"E:\GooseRAG\data\rog_qa"


def main():
    mined = {}
    for line in open(os.path.join(D, "mined_webqsp_test_vghn.jsonl"), encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            mined[r["id"]] = r
    out = {"n": len(mined), "max_pool": 100, "seeds": {}}
    preds_all = []
    for s in (42, 43, 44):
        rows = json.load(open(os.path.join(D, f"dump_e60_ours_path_s{s}.json"), encoding="utf-8"))
        n = hit100 = 0
        preds = {}
        for r in rows:
            gold = set(r["gold"])
            top100 = {c[0] for c in mined[r["id"]]["cand"][:100]}
            sub = [c for c in (r.get("cand") or []) if c["e"] in top100]
            pred = max(sub, key=lambda c: c["s"])["e"] if sub else None
            ok = int(pred in gold) if pred is not None else 0
            n += 1
            hit100 += ok
            preds[r["id"]] = ok
        h1 = 100 * hit100 / n
        out["seeds"][str(s)] = {"n": n, "hits1": h1}
        preds_all.append({"seed": s, "preds": preds})
        print(f"seed {s}: n={n} H@1={h1:.2f}")
    vals = [out["seeds"][str(s)]["hits1"] for s in (42, 43, 44)]
    out["mean"] = st.mean(vals)
    out["std"] = st.stdev(vals)
    with open(os.path.join(D, "e66_ours_top100.json"), "w", encoding="utf-8") as w:
        json.dump(out, w, ensure_ascii=False, indent=1)
    with open(os.path.join(D, "e66_ours_top100_preds.jsonl"), "w", encoding="utf-8") as w:
        for p in preds_all:
            w.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"mean={out['mean']:.2f} std={out['std']:.2f}")


if __name__ == "__main__":
    main()
