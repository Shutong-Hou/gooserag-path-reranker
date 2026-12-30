# -*- coding: utf-8 -*-
"""Same-seed paired tests: released path verifier vs matched external baselines.

Recomputes from the shipped per-question files in `<repo>/results` (override with
GOOSERAG_RESULTS), no GPU needed:
  - our path verifier, seeds 42-44:  e60_ours_path_hits_s{42,43,44}.jsonl
  - BERT path, seeds 42-44:          ext_bert_path_s{42,43,44}_test.json.preds.jsonl
  - T5 path, seed 42:                ext_t5_path_s42_test.json.preds.jsonl
Prints "ours - baseline" paired differences on identical questions, b/c counts and exact
McNemar p values; consistent with results/e64_ext_3seed.json.
"""
import json
import os
from math import comb

RES = os.environ.get(
    "GOOSERAG_RESULTS",
    os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")),
)


def mcnemar(b, c):
    m = b + c
    return 1.0 if m == 0 else 2 * sum(comb(m, i) for i in range(min(b, c) + 1)) / 2 ** m


def load_hits(path):
    out = {}
    for line in open(path, encoding="utf-8"):
        if line.strip():
            d = json.loads(line)
            out[d["id"]] = int(d["hit"])
    return out


def paired(ours, base):
    ids = sorted(set(ours) & set(base))
    b = sum(1 for i in ids if ours[i] and not base[i])   # ours-only
    c = sum(1 for i in ids if base[i] and not ours[i])   # baseline-only
    do = 100 * sum(ours[i] for i in ids) / len(ids)
    db = 100 * sum(base[i] for i in ids) / len(ids)
    return {"n": len(ids), "ours_pt": do, "baseline_pt": db,
            "delta_pt": do - db, "b_ours_only": b, "c_base_only": c,
            "mcnemar_p": mcnemar(b, c)}


def main():
    print("same-seed paired tests (ours - baseline), shipped results/ files:")
    for s in (42, 43, 44):
        o = load_hits(os.path.join(RES, f"e60_ours_path_hits_s{s}.jsonl"))
        bp = os.path.join(RES, f"ext_bert_path_s{s}_test.json.preds.jsonl")
        if os.path.exists(bp):
            r = paired(o, load_hits(bp))
            print(f"  BERT-path s{s}: ours {r['ours_pt']:.2f} vs {r['baseline_pt']:.2f} "
                  f"delta={r['delta_pt']:+.2f} b/c={r['b_ours_only']}/{r['c_base_only']} "
                  f"p={r['mcnemar_p']:.3g}")
    tp = os.path.join(RES, "ext_t5_path_s42_test.json.preds.jsonl")
    if os.path.exists(tp):
        o42 = load_hits(os.path.join(RES, "e60_ours_path_hits_s42.jsonl"))
        r = paired(o42, load_hits(tp))
        print(f"  T5-path s42: ours {r['ours_pt']:.2f} vs {r['baseline_pt']:.2f} "
              f"delta={r['delta_pt']:+.2f} b/c={r['b_ours_only']}/{r['c_base_only']} "
              f"p={r['mcnemar_p']:.3g}")


if __name__ == "__main__":
    main()
