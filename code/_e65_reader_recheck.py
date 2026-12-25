# -*- coding: utf-8 -*-
"""E65: recompute reader-level metrics from stored answers under two matching rules.

The reader emits free-form text; RoG's standard check (normalized containment: lowercase,
punctuation stripped, gold string contained in the output or in a comma/semicolon/newline
token) is reported as `lenient`. The main pipeline uses exact entity-string H@1; here we
also report `strict_line`: a comma/semicolon/newline-separated answer item must equal a
gold string exactly after the same case/punctuation normalization.

Also restrict to the canonical n=1,627 test row set (drop WebQTest-521, whose topic entity
has no outgoing edges in its stored 2-edge subgraph and which is excluded from all other
tables).
"""
import json
import os
import re
from math import comb

D = r"E:\GooseRAG\data\rog_qa"


def norm(s):
    return re.sub(r"[^a-z0-9 ]", " ", str(s).lower()).strip()


def lenient(ans, gold):
    na = norm(ans)
    toks = set(x for x in re.split(r"[,;\n]", na) if x)
    for g in gold:
        ng = norm(g)
        if ng and (ng in na or ng in toks):
            return 1
    return 0


def strict_line(ans, gold):
    lines = [norm(x) for x in re.split(r"[\n,;]+", ans) if norm(x)]
    gs = {norm(g) for g in gold}
    return int(any(x in gs for x in lines))


def mcnemar(b, c):
    m = b + c
    return 1.0 if m == 0 else 2 * sum(comb(m, i) for i in range(min(b, c) + 1)) / 2 ** m


def summarize(rows, label, skip_521):
    if skip_521:
        rows = [r for r in rows if r["id"] != "WebQTest-521"]
    n = len(rows)
    out = {"n": n, "skip_521": skip_521}
    for metric, fn in (("lenient", lenient), ("strict_line", strict_line)):
        a = [fn(r["ans_rog"], r["gold"]) for r in rows]
        b = [fn(r["ans_ours"], r["gold"]) for r in rows]
        bc = sum(1 for x, y in zip(a, b) if not x and y)
        cb = sum(1 for x, y in zip(a, b) if x and not y)
        out[metric] = {
            "reader_rog_pt": 100 * sum(a) / n,
            "reader_ours_pt": 100 * sum(b) / n,
            "delta_pt": 100 * (sum(b) - sum(a)) / n,
            "b_ours_only": bc, "c_rog_only": cb,
            "mcnemar_p": mcnemar(bc, cb),
        }
    return {label: out}


def main():
    res = {}
    rows = [json.loads(l) for l in open(os.path.join(D, "rog_reader_full.jsonl"), encoding="utf-8") if l.strip()]
    for skip in (False, True):
        res.update(summarize(rows, "rog_reader_full_n1628" if not skip else "rog_reader_full_n1627",
                             skip))
    rows = [json.loads(l) for l in open(os.path.join(D, "e58_system_to_reader.jsonl"), encoding="utf-8") if l.strip()]
    for skip in (False, True):
        rs = [r for r in rows if (not skip or r["id"] != "WebQTest-521")]
        n = len(rs)
        entry = {"n": n}
        for metric, fn in (("lenient", lambda r: lenient(r.get("ans", ""), r.get("gold", []))),
                           ("strict_line", lambda r: strict_line(r.get("ans", ""), r.get("gold", [])))):
            entry[metric] = 100 * sum(fn(r) for r in rs) / n
        res["e58_our_retrieval_n1628" if not skip else "e58_our_retrieval_n1627"] = entry
    with open(os.path.join(D, "e65_reader_metrics.json"), "w", encoding="utf-8") as w:
        json.dump(res, w, ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
