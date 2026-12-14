# E53/E54: lenient H@1 re-scoring on existing per-question dumps + miss audit.
# Zero-GPU: all inputs are dumped predictions; no model runs.
# Outputs: e53_lenient_rescore.json (data dir) + console table.
import json, re, ast, os
from collections import Counter

D = r"E:\GooseRAG\data\rog_qa"
ART = re.compile(r"^(a|an|the)$")
PUNCT = re.compile(r"[^\w\s]")

def norm(s):
    s = PUNCT.sub(" ", str(s).lower())
    toks = [t for t in s.split() if t and not ART.match(t)]
    return " ".join(toks)

def load_gold(v):
    if isinstance(v, str) and v.startswith("["):
        return ast.literal_eval(v)
    if isinstance(v, list):
        return v
    return [v]

def first_pred(v):
    """pred may be a stringified list; take its first element."""
    if isinstance(v, str) and v.startswith("["):
        v = ast.literal_eval(v)
    if isinstance(v, list):
        return v[0] if v else ""
    return v

def hit_strict(pred, golds):
    return str(pred) in golds

def hit_lenient(pred, golds):
    p = norm(pred)
    return p in {norm(g) for g in golds} if p else False

def eval_preds(path, pool_map=None, lenient_pool=True):
    """pool_map: id -> set of pool entity names (strict strings)."""
    n = strict = leni = 0
    cat = Counter()  # alias_fixable / ranking_miss / recall_miss / other
    alias_examples = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            d = json.loads(line)
            golds = load_gold(d["gold"])
            pred = first_pred(d["pred"])
            n += 1
            s = hit_strict(pred, golds)
            l = hit_lenient(pred, golds)
            strict += s; leni += l
            if s: cat["hit"] += 1
            elif l:
                cat["alias_fixable"] += 1
                if len(alias_examples) < 5:
                    alias_examples.append({"id": d["id"], "pred": pred, "gold": golds})
            else:
                pm = pool_map.get(d["id"]) if pool_map else None
                if pm is None:
                    cat["other"] += 1
                else:
                    gs = {norm(g) for g in golds} if lenient_pool else set(golds)
                    pmn = {norm(x) for x in pm} if lenient_pool else pm
                    cat["ranking_miss" if gs & pmn else "recall_miss"] += 1
    return {"file": os.path.basename(path), "n": n,
            "strict_h1": round(100*strict/n, 2), "lenient_h1": round(100*leni/n, 2),
            "lift": round(100*(leni-strict)/n, 2),
            "cats": dict(cat), "alias_examples": alias_examples}

def build_pool_map(pool_file):
    """id -> set(cand names) from mined pool dump; also lenient in-pool gold rate."""
    pm = {}
    n = strict_in = leni_in = 0
    with open(pool_file, encoding="utf-8") as fh:
        for line in fh:
            d = json.loads(line)
            names = [c[0] for c in d["cand"]]
            pm[d["id"]] = set(names)
            golds = load_gold(d["gold"])
            n += 1
            gs, gl = set(golds), {norm(g) for g in golds}
            ns = set(names); nl = {norm(x) for x in names}
            strict_in += bool(gs & ns)
            leni_in += bool(gl & nl)
    return pm, {"n": n, "strict_inpool": round(100*strict_in/n, 2),
                "lenient_inpool": round(100*leni_in/n, 2)}

if __name__ == "__main__":
    print("building pool map ...")
    pool_map, pool_stats = build_pool_map(os.path.join(D, "mined_webqsp_test_vghn.jsonl"))
    print("pool:", pool_stats)
    targets = [
        "ours_pool200.jsonl",
        "ext_bert_plain_test.json.preds.jsonl",
        "ext_bert_path_test.json.preds.jsonl",
        "ext_t5_path_test.json.preds.jsonl",
        "ext_qwen_path_trained_test.json.preds.jsonl",
        "ext_qwen_plain_test.json.preds.jsonl",
        "ext_qwen_path_test.json.preds.jsonl",
    ]
    out = {"pool": pool_stats, "systems": []}
    for t in targets:
        p = os.path.join(D, t)
        if not os.path.exists(p):
            print("skip (missing):", t); continue
        r = eval_preds(p, pool_map)
        out["systems"].append(r)
        print(f"{t:45s} n={r['n']:5d} strict={r['strict_h1']:6.2f} "
              f"lenient={r['lenient_h1']:6.2f} lift={r['lift']:+5.2f} cats={r['cats']}")
        print("   alias examples:", [(e['pred'], e['gold']) for e in r['alias_examples'][:2]])
    with open(os.path.join(D, "e53_lenient_rescore.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, ensure_ascii=False)
    print("saved -> e53_lenient_rescore.json")
