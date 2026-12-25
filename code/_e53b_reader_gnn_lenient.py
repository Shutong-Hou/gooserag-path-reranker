# E53b: lenient rescoring for the reader-level (RoG reader) and GNN-RAG host dumps.
import json, re, ast, os
from collections import Counter

D = r"E:\GooseRAG\data\rog_qa"
ART = re.compile(r"^(a|an|the)$")
PUNCT = re.compile(r"[^\w\s]")

def norm(s):
    s = PUNCT.sub(" ", str(s).lower())
    return " ".join(t for t in s.split() if t and not ART.match(t))

def lg(v):
    if isinstance(v, str) and v.startswith("["):
        return ast.literal_eval(v)
    return v if isinstance(v, list) else [v]

def hit(pred, golds, lenient):
    if lenient:
        return norm(pred) in {norm(g) for g in golds}
    return pred in golds

# --- 1) RoG reader end-to-end (top-1 generated answer vs gold) ---
path = os.path.join(D, "rog_reader_full.jsonl")
for lenient in (False, True):
    n = r_og = r_ou = 0
    fix = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            d = json.loads(line)
            golds = lg(d["gold"])
            n += 1
            a, b = hit(d.get("top1_rog", ""), golds, lenient), hit(d.get("top1_ours", ""), golds, lenient)
            r_og += a; r_ou += b
            if lenient and not hit(d.get("top1_ours", ""), golds, False) and b:
                fix.append((d["top1_ours"], golds[:4]))
    tag = "lenient" if lenient else "strict "
    print(f"reader {tag}: n={n} rog={100*r_og/n:.2f} ours={100*r_ou/n:.2f}")
    if lenient and fix: print("  reader alias fixes:", fix[:3])

# --- 2) GNN-RAG host: MID predictions -> names via per-id cand map ---
mid2names = {}
gold_mids = {}
with open(os.path.join(D, "gnnrag_webqsp_test.jsonl"), encoding="utf-8") as fh:
    for line in fh:
        d = json.loads(line)
        m2n = {}
        for c in d["cand"]:
            m2n.setdefault(c[0], []).append(c[1])
        mid2names[d["id"]] = m2n
        gold_mids[d["id"]] = lg(d["gold"])

for src, key in [("m0_gnnrag_host_eval.jsonl", None)]:
    stats = {}
    with open(os.path.join(D, src), encoding="utf-8") as fh:
        for line in fh:
            d = json.loads(line)
            m2n = mid2names.get(d["id"], {})
            for sysname, pk in [("gnn", "pred_gnn"), ("ours", "pred_ours")]:
                pm = d[pk]
                s = d[f"hit_{sysname}"] == 1
                names = m2n.get(pm, [])
                gm2n = set()
                for gm in gold_mids[d["id"]]:
                    gm2n.update(m2n.get(gm, [gm]))
                l = bool({norm(x) for x in names} & {norm(x) for x in gm2n})
                st = stats.setdefault(sysname, {"n": 0, "strict": 0, "lenient": 0, "fix": 0})
                st["n"] += 1
                st["strict"] += s; st["lenient"] += l
                if l and not s: st["fix"] += 1
    for sysname, st in stats.items():
        print(f"gnnrag-host {sysname:5s}: n={st['n']} strict={100*st['strict']/st['n']:.2f} "
              f"lenient={100*st['lenient']/st['n']:.2f} (fixes={st['fix']})")
