# -*- coding: utf-8 -*-
"""E63: answer-disjoint (clean-residue) twin results for WebQSP and MetaQA.

Clean residue follows the companion contamination audit's definition:
Q0 = {q : G(q) cap E_train = empty}, E_train = entities in >=1 training gold set.
Counts: WebQSP 588/1627, MetaQA 407/14274.

WebQSP: plain clean dumps were produced by evaluating the E62 plain checkpoints on
the 588 clean test rows; path clean hits are read from the E60 full dumps.
MetaQA: both arms were evaluated on the 407 clean test rows with the p110
plain/path checkpoints (seeds 42/43/44).
"""
import json
import os
import random
import statistics as st
from math import comb

D = r"E:\GooseRAG\data\rog_qa"
TMP = r"E:\GooseRAG\_e63_tmp\res"
SEEDS = (42, 43, 44)


def mcnemar(b, c):
    m = b + c
    return 1.0 if m == 0 else 2 * sum(comb(m, i) for i in range(min(b, c) + 1)) / 2 ** m


def load_dump_hits(path):
    rows = json.load(open(path, encoding="utf-8"))
    out = {}
    for r in rows:
        gr = r.get("gold_rank")
        out[r["id"]] = (1 if (gr is not None and gr == 0) else 0,
                        1 if gr is not None else 0)
    return out


def boot_ci(ids, diffs, n_boot=10000, seed=0):
    rng = random.Random(seed)
    n = len(ids)
    vals = []
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        vals.append(100.0 * s / n)
    vals.sort()
    return vals[int(0.025 * n_boot)], vals[int(0.975 * n_boot)]


def summarize(ds, clean_ids, hits_plain, hits_path, full_plain, full_path):
    ids = sorted(clean_ids)
    out = {"dataset": ds, "n_clean": len(ids),
           "full_plain": full_plain, "full_path": full_path,
           "full_delta_pt": 100 * (st.mean(full_path) - st.mean(full_plain)),
           "seeds": {}}
    for i, s in enumerate(SEEDS):
        hp = [hits_plain[s][q][0] for q in ids]
        ha = [hits_path[s][q][0] for q in ids]
        cp = [hits_plain[s][q][1] for q in ids]
        ca = [hits_path[s][q][1] for q in ids]
        b = sum(1 for x, y in zip(hp, ha) if not x and y)
        c = sum(1 for x, y in zip(hp, ha) if x and not y)
        d = {
            "plain_pt": 100 * sum(hp) / len(ids),
            "path_pt": 100 * sum(ha) / len(ids),
            "delta_pt": 100 * (sum(ha) - sum(hp)) / len(ids),
            "b_path_only": b, "c_plain_only": c, "mcnemar_p": mcnemar(b, c),
            "plain_cov": sum(cp) / len(ids), "path_cov": sum(ca) / len(ids),
            "plain_cond_pt": 100 * sum(hp) / max(sum(cp), 1),
            "path_cond_pt": 100 * sum(ha) / max(sum(ca), 1),
        }
        out["seeds"][str(s)] = d
    pr = [out["seeds"][str(s)]["plain_pt"] for s in SEEDS]
    pa = [out["seeds"][str(s)]["path_pt"] for s in SEEDS]
    deltas = [out["seeds"][str(s)]["delta_pt"] for s in SEEDS]
    out["clean_plain_mean"] = st.mean(pr)
    out["clean_plain_std"] = st.stdev(pr)
    out["clean_path_mean"] = st.mean(pa)
    out["clean_path_std"] = st.stdev(pa)
    out["clean_delta_mean"] = st.mean(deltas)
    out["clean_delta_std"] = st.stdev(deltas)
    # per-question average over seeds for bootstrap CI on the seed-mean delta
    diffs = []
    for q in ids:
        diffs.append(sum(hits_path[s][q][0] - hits_plain[s][q][0] for s in SEEDS) / len(SEEDS))
    out["delta_ci95"] = boot_ci(ids, diffs)
    out["per_seed_deltas"] = deltas
    return out


def clean_ids(ds):
    """Q0 = {q : G(q) cap E_train = empty}; E_train from train gold (pipeline split)."""
    cache = os.path.join(D, "e63_clean_ids.json")
    if os.path.exists(cache):
        return set(json.load(open(cache, encoding="utf-8"))[ds])
    etrain = set()
    with open(os.path.join(D, ds, "train.jsonl"), encoding="utf-8") as f:
        for line in f:
            x = json.loads(line)
            etrain.update(x.get("a_entity") or x.get("answers") or [])
    ids = []
    with open(os.path.join(D, ds, "test.jsonl"), encoding="utf-8") as f:
        for line in f:
            x = json.loads(line)
            gold = set(x.get("a_entity") or x.get("answers") or [])
            if not (gold & etrain):
                ids.append(x["id"])
    return set(ids)


def save_hits(ds, hits_plain, hits_path, path):
    with open(path, "w", encoding="utf-8") as f:
        for arm, hits in (("plain", hits_plain), ("path", hits_path)):
            for s in SEEDS:
                for q, (hit, cov) in sorted(hits[s].items()):
                    f.write(json.dumps({"dataset": ds, "arm": arm, "seed": s,
                                        "id": q, "hit": hit, "covered": cov}) + "\n")


def dataset_webqsp():
    clean = clean_ids("webqsp")
    hits_plain, hits_path = {}, {}
    for s in SEEDS:
        hp = load_dump_hits(os.path.join(TMP, f"webqsp_plain_s{s}_clean.json"))
        ha_all = load_dump_hits(os.path.join(D, f"dump_e60_ours_path_s{s}.json"))
        ha = {q: ha_all[q] for q in hp if q in clean}
        hp = {q: hp[q] for q in ha}
        hits_plain[s], hits_path[s] = hp, ha
    common = set(hits_plain[SEEDS[0]])
    for s in SEEDS:
        common &= set(hits_plain[s]) & set(hits_path[s])
    save_hits("webqsp", hits_plain, hits_path, os.path.join(D, "e63_clean_hits_webqsp.jsonl"))
    fp = [json.load(open(os.path.join(D, f"e62_ours_plain_s{s}.json"), encoding="utf-8"))["hits1"]
          for s in SEEDS]
    fa = [json.load(open(os.path.join(D, f"e60_ours_path_s{s}.json"), encoding="utf-8"))["hits1"]
          for s in SEEDS]
    return summarize("webqsp", common, hits_plain, hits_path, fp, fa)


def dataset_metaqa():
    clean = clean_ids("metaqa")
    hits_plain, hits_path = {}, {}
    for s in SEEDS:
        hp = load_dump_hits(os.path.join(TMP, f"metaqa_plain_s{s}_clean.json"))
        ha = load_dump_hits(os.path.join(TMP, f"metaqa_path_s{s}_clean.json"))
        common_s = set(hp) & set(ha) & clean
        hits_plain[s] = {q: hp[q] for q in common_s}
        hits_path[s] = {q: ha[q] for q in common_s}
    common = set(hits_plain[SEEDS[0]])
    for s in SEEDS:
        common &= set(hits_plain[s]) & set(hits_path[s])
    save_hits("metaqa", hits_plain, hits_path, os.path.join(D, "e63_clean_hits_metaqa.jsonl"))
    fp = [json.load(open(os.path.join(D, f"p110_metaqa_plain_full_s{s}.json"), encoding="utf-8"))["hits1"]
          for s in SEEDS]
    fa = [json.load(open(os.path.join(D, f"p110_metaqa_path_full_s{s}.json"), encoding="utf-8"))["hits1"]
          for s in SEEDS]
    return summarize("metaqa", common, hits_plain, hits_path, fp, fa)


def full_paired_webqsp():
    """Full-test paired statistics; uses whichever E62 plain full dumps exist."""
    avail = [s for s in SEEDS if os.path.exists(os.path.join(TMP, f"webqsp_plain_s{s}_full.json"))]
    if not avail:
        return None
    rows = {}
    for s in avail:
        hp = load_dump_hits(os.path.join(TMP, f"webqsp_plain_s{s}_full.json"))
        ha_all = load_dump_hits(os.path.join(D, f"dump_e60_ours_path_s{s}.json"))
        ids = sorted(set(hp) & set(ha_all))
        p = [hp[q][0] for q in ids]
        a = [ha_all[q][0] for q in ids]
        b = sum(1 for x, y in zip(p, a) if not x and y)
        c = sum(1 for x, y in zip(p, a) if x and not y)
        diffs = [a[i] - p[i] for i in range(len(ids))]
        rows[str(s)] = {"n": len(ids), "plain_pt": 100 * sum(p) / len(ids),
                        "path_pt": 100 * sum(a) / len(ids),
                        "delta_pt": 100 * (sum(a) - sum(p)) / len(ids),
                        "b_path_only": b, "c_plain_only": c, "mcnemar_p": mcnemar(b, c),
                        "delta_ci95": boot_ci(ids, diffs)}
    return {"seeds": [str(s) for s in avail], "rows": rows}


def main():
    out = {}
    out["webqsp"] = dataset_webqsp()
    if all(os.path.exists(os.path.join(TMP, f"metaqa_{arm}_s{s}_clean.json"))
           for arm in ("plain", "path") for s in SEEDS):
        out["metaqa"] = dataset_metaqa()
    fp = full_paired_webqsp()
    if fp:
        out["webqsp"]["full_twin"] = fp
    json.dump(out, open(os.path.join(D, "e63_clean_subsets.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    for ds in ("webqsp", "metaqa"):
        if ds not in out:
            print(ds, "MISSING")
            continue
        r = out[ds]
        print(f"== {ds}: n_clean={r['n_clean']} full plain/path={r['full_plain']} / {r['full_path']}")
        print(f"   clean plain={r['clean_plain_mean']:.2f}+-{r['clean_plain_std']:.2f} "
              f"path={r['clean_path_mean']:.2f}+-{r['clean_path_std']:.2f} "
              f"delta={r['clean_delta_mean']:+.2f}+-{r['clean_delta_std']:.2f} "
              f"CI={[round(x,2) for x in r['delta_ci95']]}")
        for s in SEEDS:
            x = r["seeds"][str(s)]
            print(f"   s{s}: {x['plain_pt']:.2f} -> {x['path_pt']:.2f} ({x['delta_pt']:+.2f}) "
                  f"b/c={x['b_path_only']}/{x['c_plain_only']} p={x['mcnemar_p']:.3g} "
                  f"cov {x['plain_cov']:.3f}/{x['path_cov']:.3f} "
                  f"cond {x['plain_cond_pt']:.1f}/{x['path_cond_pt']:.1f}")


if __name__ == "__main__":
    main()
