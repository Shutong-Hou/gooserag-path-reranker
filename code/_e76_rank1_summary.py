# -*- coding: utf-8 -*-
"""E76: paired comparison of the Rank1-0.5B pointwise reasoning reranker against
our path verifier (seed 42) and the trained Qwen2.5-0.5B listwise reranker on the
same WebQSP candidate pool.

Usage: python _e76_rank1_summary.py --results results [--out results/e76_rank1_0.5b_summary.json]
"""
import argparse
import json
import os
from math import comb

import numpy as np


def mcnemar(b, c):
    m = b + c
    return 1.0 if m == 0 else min(1.0, 2 * sum(comb(m, i) for i in range(min(b, c) + 1)) / 2 ** m)


def boot_ci(diff, n_boot=10000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    return [float(np.percentile(means, 2.5) * 100), float(np.percentile(means, 97.5) * 100)]


def load_hits(path):
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                out[d["id"]] = int(d["hit"])
    return out


def paired(a, b, na, nb):
    ids = sorted(set(a) & set(b))
    da = np.array([a[i] for i in ids], dtype=np.int8)
    db = np.array([b[i] for i in ids], dtype=np.int8)
    b_only_a = int(((da == 0) & (db == 1)).sum())
    c_only_b = int(((da == 1) & (db == 0)).sum())
    diff = (db - da).astype(np.float64)
    return {
        "A": na, "B": nb, "n": len(ids),
        "A_h1": float(da.mean() * 100), "B_h1": float(db.mean() * 100),
        "delta_pt": float((db.mean() - da.mean()) * 100),
        "b_Aonly": b_only_a, "c_Bonly": c_only_b,
        "mcnemar_p": mcnemar(b_only_a, c_only_b),
        "boot_ci_pt": boot_ci(diff),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.environ.get(
        "GOOSERAG_RESULTS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")))
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    R = a.results
    r1 = load_hits(os.path.join(R, "e76_rank1_0.5b_hits.jsonl"))
    ours = load_hits(os.path.join(R, "e60_ours_path_hits_s42.jsonl"))
    qp = load_hits(os.path.join(R, "ext_qwen_path_trained_v2_test.json.preds.jsonl"))
    qpl_path = os.path.join(R, "ext_qwen_plain_trained_v2_test.json.preds.jsonl")
    out = {
        "rank1": {"n": len(r1), "hits1": 100 * sum(r1.values()) / len(r1)},
        "ours_s42": {"n": len(ours), "hits1": 100 * sum(ours.values()) / len(ours)},
        "qwen_path": {"n": len(qp), "hits1": 100 * sum(qp.values()) / len(qp)},
        "rank1_vs_ours_s42": paired(ours, r1, "ours_s42", "rank1_0.5b"),
        "rank1_vs_qwen_path": paired(qp, r1, "qwen_path", "rank1_0.5b"),
    }
    if os.path.exists(qpl_path):
        qpl = load_hits(qpl_path)
        out["qwen_plain"] = {"n": len(qpl), "hits1": 100 * sum(qpl.values()) / len(qpl)}
        out["rank1_vs_qwen_plain"] = paired(qpl, r1, "qwen_plain", "rank1_0.5b")
    # subset-restricted metrics (the questions Rank1 was evaluated on)
    sub_ids = sorted(r1)
    sub = {"n": len(sub_ids), "rank1_h1": 100 * sum(r1[i] for i in sub_ids) / len(sub_ids)}
    for name, d in (("ours_s42", ours), ("qwen_path", qp)):
        if all(i in d for i in sub_ids):
            sub[f"{name}_h1"] = 100 * sum(d[i] for i in sub_ids) / len(sub_ids)
    if os.path.exists(qpl_path) and all(i in qpl for i in sub_ids):
        sub["qwen_plain_h1"] = 100 * sum(qpl[i] for i in sub_ids) / len(sub_ids)
    out["subset"] = sub
    print(json.dumps(out, ensure_ascii=False, indent=1))
    if a.out:
        with open(a.out, "w", encoding="utf-8") as w:
            json.dump(out, w, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
