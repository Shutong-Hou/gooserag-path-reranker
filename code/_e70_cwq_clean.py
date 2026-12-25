# -*- coding: utf-8 -*-
"""E70: CWQ answer-disjoint clean residue (Q0, n=1,391/3,520) for the four E56 arms.

Uses only shipped per-question hit vectors (`e56_cwq_3seed_hits.jsonl`), the evaluated
test-question order (`e56_cwq_test_ids.json`) and clean IDs (`e63_clean_ids.json`).
Reports seed means/std, per-seed paired McNemar vs plain, and a 10k bootstrap CI for
the seed-averaged delta.
"""
import json
import os
import random
import statistics as st
from math import comb

D = os.environ.get("GOOSERAG_ROGQA", r"E:\GooseRAG\data\rog_qa")
ARMS = ("plain", "full", "hop1", "type")
SUF = {42: "", 43: "_s43", 44: "_s44"}
SEEDS = (42, 43, 44)


def mcnemar(b, c):
    m = b + c
    return 1.0 if m == 0 else 2 * sum(comb(m, i) for i in range(min(b, c) + 1)) / 2 ** m


def boot_ci(diffs, n_boot=10000, seed=0):
    rng = random.Random(seed)
    n = len(diffs)
    vals = []
    for _ in range(n_boot):
        vals.append(100.0 * sum(diffs[rng.randrange(n)] for _ in range(n)) / n)
    vals.sort()
    return vals[int(0.025 * n_boot)], vals[int(0.975 * n_boot)]


def main():
    ids = json.load(open(os.path.join(D, "e56_cwq_test_ids.json"), encoding="utf-8"))
    clean = set(json.load(open(os.path.join(D, "e63_clean_ids.json"), encoding="utf-8"))["cwq"])
    mask = [i for i, q in enumerate(ids) if q in clean]
    hits = {}
    for line in open(os.path.join(D, "e56_cwq_3seed_hits.jsonl"), encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            hits[r["arm"]] = r["hits"]
    out = {"n_eval": len(ids), "n_clean": len(mask), "arms": {}}
    seed_hits = {a: {} for a in ARMS}
    for a in ARMS:
        vals = []
        for s in SEEDS:
            h = hits[a + SUF[s]]
            v = [h[i] for i in mask]
            seed_hits[a][s] = v
            vals.append(100 * sum(v) / len(v))
        out["arms"][a] = {"per_seed_pt": vals, "mean": st.mean(vals),
                          "std": st.stdev(vals)}
    # paired full - plain per seed, plus pooled seed-mean CI
    out["paired_full_minus_plain"] = {}
    diffs = [0.0] * len(mask)
    for k, s in enumerate(SEEDS):
        p = seed_hits["plain"][s]; f = seed_hits["full"][s]
        b = sum(1 for x, y in zip(p, f) if not x and y)
        c = sum(1 for x, y in zip(p, f) if x and not y)
        d = 100 * (sum(f) - sum(p)) / len(p)
        out["paired_full_minus_plain"][str(s)] = {
            "delta_pt": d, "b_full_only": b, "c_plain_only": c,
            "mcnemar_p": mcnemar(b, c)}
        for i, (x, y) in enumerate(zip(p, f)):
            diffs[i] += (y - x) / len(SEEDS)
    out["paired_full_minus_plain"]["seed_mean_ci95"] = list(boot_ci(diffs))
    out["paired_full_minus_plain"]["seed_mean_delta_pt"] = st.mean(
        out["paired_full_minus_plain"][str(s)]["delta_pt"] for s in SEEDS)
    json.dump(out, open(os.path.join(D, "e70_cwq_clean.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
