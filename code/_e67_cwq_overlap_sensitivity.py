# -*- coding: utf-8 -*-
"""E67: CWQ test sensitivity to the 5 normalized questions shared with CWQ train."""
import json
import os
import re
import statistics as st

D = r"E:\GooseRAG\data\rog_qa"


def norm(q):
    return re.sub(r"[^a-z0-9]+", " ", q.lower()).strip()


def main():
    pool = json.load(open(os.path.join(D, "_cwq_test_pool.json"), encoding="utf-8"))
    trq = set()
    for line in open(os.path.join(D, "cwq", "train.jsonl"), encoding="utf-8"):
        trq.add(norm(json.loads(line)["question"]))
    excl = {i for i, r in enumerate(pool) if norm(r["question"]) in trq}
    hits = {}
    for line in open(os.path.join(D, "e56_cwq_3seed_hits.jsonl"), encoding="utf-8"):
        x = json.loads(line)
        hits[x["arm"]] = x["hits"]
    out = {"n_pool": len(pool), "n_excluded": len(excl),
           "excluded_ids": [pool[i]["id"] for i in sorted(excl)], "arms": {}}
    for arm in ("plain", "full", "hop1", "type"):
        allv, exv = [], []
        for suf in ("", "_s43", "_s44"):
            h = hits[arm + suf]
            allv.append(100 * sum(h) / len(h))
            h2 = [v for i, v in enumerate(h) if i not in excl]
            exv.append(100 * sum(h2) / len(h2))
        out["arms"][arm] = {"all_mean": st.mean(allv), "excl_mean": st.mean(exv),
                            "max_abs_delta": max(abs(a - b) for a, b in zip(allv, exv))}
    with open(os.path.join(D, "e67_cwq_overlap_sensitivity.json"), "w", encoding="utf-8") as w:
        json.dump(out, w, ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
