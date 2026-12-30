# -*- coding: utf-8 -*-
"""E64: summarize the corrected external reranker runs (matched loader/seeds).

Inputs: results of `ext_rerank.py train/eval` with the matched recipe:
  seeds 42/43/44 for BERT plain, BERT path, T5 path, all trained on the same groups as
  the main verifier (same 90/10 hash split, same positive-preserving 64-candidate
  sampling, same validation-based best-epoch selection). Reports means/std and same-seed
  paired tests against our 3-seed path verifier on the same test pool.
"""
import json
import os
import statistics as st
from math import comb

# Inputs are the shipped per-question files in <repo>/results (override with GOOSERAG_RESULTS).
_HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.environ.get("GOOSERAG_RESULTS", os.path.normpath(os.path.join(_HERE, "..", "results")))
D = RES
EXT = RES
SEEDS = (42, 43, 44)


def mcnemar(b, c):
    m = b + c
    return 1.0 if m == 0 else 2 * sum(comb(m, i) for i in range(min(b, c) + 1)) / 2 ** m


def load_preds(path):
    out = {}
    if not os.path.exists(path):
        return out
    for line in open(path, encoding="utf-8"):
        if line.strip():
            d = json.loads(line)
            out[d["id"]] = int(d["hit"])
    return out


def ours_hits(s):
    return load_preds(os.path.join(RES, f"e60_ours_path_hits_s{s}.jsonl"))


def paired(a, b):
    ids = sorted(set(a) & set(b))
    bc = sum(1 for i in ids if not a[i] and b[i])
    cb = sum(1 for i in ids if a[i] and not b[i])
    da = 100 * sum(a[i] for i in ids) / len(ids)
    db = 100 * sum(b[i] for i in ids) / len(ids)
    return {"n": len(ids), "a_pt": da, "b_pt": db, "delta_pt": da - db,
            "b_only_a": bc, "c_only_b": cb, "mcnemar_p": mcnemar(bc, cb)}


def main():
    out = {}
    arms = {
        "bert_plain": [os.path.join(EXT, f"ext_bert_plain_s{s}_test.json.preds.jsonl") for s in SEEDS],
        "bert_path": [os.path.join(EXT, f"ext_bert_path_s{s}_test.json.preds.jsonl") for s in SEEDS],
        "t5_path": [os.path.join(EXT, f"ext_t5_path_s{s}_test.json.preds.jsonl") for s in SEEDS],
    }
    preds = {}
    for arm, files in arms.items():
        vals = []
        for s, f in zip(SEEDS, files):
            h = load_preds(f)
            if not h:
                continue
            preds[(arm, s)] = h
            vals.append(100 * sum(h.values()) / len(h))
        if vals:
            out[arm] = {"seeds": vals, "mean": st.mean(vals),
                        "std": st.stdev(vals) if len(vals) > 1 else 0.0}
            print(f"{arm:12} " + " ".join(f"{x:6.2f}" for x in vals) +
                  f" mean={st.mean(vals):6.2f} std={st.stdev(vals) if len(vals)>1 else 0:5.2f}")
    # path effect within BERT (same seed)
    if ("bert_plain", 42) in preds and ("bert_path", 42) in preds:
        print("\nBERT path effect same seed:")
        deltas = []
        per_seed = {}
        for s in SEEDS:
            if ("bert_plain", s) not in preds or ("bert_path", s) not in preds:
                continue
            h0, h1 = preds[("bert_plain", s)], preds[("bert_path", s)]
            ids = sorted(set(h0) & set(h1))
            d = 100 * (sum(h1[i] for i in ids) - sum(h0[i] for i in ids)) / len(ids)
            b = sum(1 for i in ids if not h0[i] and h1[i])
            c = sum(1 for i in ids if h0[i] and not h1[i])
            p = mcnemar(b, c)
            deltas.append(d)
            per_seed[str(s)] = {"delta_pt": d, "b_path_only": b,
                                "c_plain_only": c, "mcnemar_p": p}
            print(f"  s{s}: {d:+.2f} b/c={b}/{c} p={p:.3g}")
        if deltas:
            out["bert_path_effect"] = {"per_seed": deltas, "mean": st.mean(deltas),
                                       "detail": per_seed}
    # paired vs our path verifier (same seed)
    print("\npaired vs ours (same seed):")
    out["paired_vs_ours"] = {}
    for arm in ("bert_path", "t5_path"):
        for s in SEEDS:
            if (arm, s) in preds:
                ours = ours_hits(s)
                r = paired(preds[(arm, s)], ours)
                out["paired_vs_ours"][f"{arm}_s{s}"] = r
                print(f"  {arm} s{s}: {r['delta_pt']:+.2f} b/c={r['b_only_a']}/{r['c_only_b']} p={r['mcnemar_p']:.3g}")
    # Qwen trained if present
    q = os.path.join(D, "ext_qwen_path_trained_v2_test.json.preds.jsonl")
    if os.path.exists(q):
        h = load_preds(q)
        out["qwen_trained_v2"] = {"n": len(h), "hits1": 100 * sum(h.values()) / len(h)}
        r = paired(h, ours_hits(42))
        out["paired_vs_ours"]["qwen_trained_v2_s42"] = r
        print("\nqwen trained v2:", out["qwen_trained_v2"])
        print(f"  qwen v2 s42 vs ours s42: {r['delta_pt']:+.2f} "
              f"b/c={r['b_only_a']}/{r['c_only_b']} p={r['mcnemar_p']:.3g}")
    with open(os.path.join(D, "e64_ext_3seed.json"), "w", encoding="utf-8") as w:
        json.dump(out, w, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
