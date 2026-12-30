# -*- coding: utf-8 -*-
"""E77: path conditioning on the 0.5B decoder backbone (matched-recipe twin).

Compares the trained Qwen2.5-0.5B path verifier (`ext_qwen_path_trained_v2`,
59.62 H@1) with its plain twin (`ext_qwen_plain_trained_v2`, same groups, same
sampling/seed/split/loss/epochs/length, only the relation path removed from the
prompt).  Writes paired exact-McNemar results + bootstrap CI into
`results/e77_qwen_plain_summary.json`.

Usage: python _e77_qwen_plain_summary.py [--results results]
GOOSERAG_RESULTS overrides the results directory.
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
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)), n_boot


def load_preds(path):
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                out[d["id"]] = int(d["hit"])
    return out


def load_hits_jsonl(path):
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
    lo, hi, nb_ = boot_ci(diff)
    return {
        "A": na, "B": nb, "n": len(ids),
        "A_h1": float(da.mean() * 100), "B_h1": float(db.mean() * 100),
        "delta_pt": float((db.mean() - da.mean()) * 100),
        "b_Aonly": b_only_a, "c_Bonly": c_only_b,
        "mcnemar_p": mcnemar(b_only_a, c_only_b),
        "boot_ci_pt": [lo * 100, hi * 100], "n_boot": nb_,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.environ.get(
        "GOOSERAG_RESULTS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")))
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    R = a.results

    qp = load_preds(os.path.join(R, "ext_qwen_path_trained_v2_test.json.preds.jsonl"))
    qpl = load_preds(os.path.join(R, "ext_qwen_plain_trained_v2_test.json.preds.jsonl"))
    ours = load_hits_jsonl(os.path.join(R, "e60_ours_path_hits_s42.jsonl"))

    out = {
        "qwen_path": {"n": len(qp), "hits1": 100 * sum(qp.values()) / len(qp)},
        "qwen_plain": {"n": len(qpl), "hits1": 100 * sum(qpl.values()) / len(qpl)},
        "qwen_path_effect": paired(qpl, qp, "qwen_plain", "qwen_path"),
        "qwen_plain_vs_ours_s42": paired(qpl, ours, "qwen_plain", "ours_s42"),
        "qwen_path_vs_ours_s42": paired(qp, ours, "qwen_path", "ours_s42"),
        "note": ("Matched-recipe twin on the 0.5B decoder: same 2,218 WebQSP groups, "
                 "same positive-preserving sampling to 64, same 90/10 hash split, same "
                 "set-mass listwise loss, 2 epochs, lr 1e-5, accum 4, max_len 160, "
                 "gradient checkpointing + chunk 16, seed 42, single run each; only the "
                 "relation path is removed from the prompt."),
    }
    print(json.dumps(out, ensure_ascii=False, indent=1))
    if a.out:
        with open(a.out, "w", encoding="utf-8") as w:
            json.dump(out, w, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
