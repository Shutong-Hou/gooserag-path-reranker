# -*- coding: utf-8 -*-
"""E76: Rank1-0.5B (Weller et al., 2025) as an external pointwise reasoning reranker
on the same WebQSP candidate pool, plus its per-query cost.

Model: jhu-clsp/rank1-0.5b (MIT; base Qwen2.5-0.5B; GRPO-trained on MS MARCO).
Official prompt (github.com/orionw/rank1, rank1.py::return_prompt):
  "Determine if the following passage is relevant to the query. Answer only with
   'true' or 'false'.\nQuery: {q}\nPassage: {doc}\n<think>"
It generates a reasoning chain, then emits " true" or " false"; the ranking score is
P(true) / (P(true) + P(false)) from the next-token logits after "</think>"
(rank1.py::_process_with_vllm).  The model is pointwise: every candidate gets its
own reasoning chain.

KG adaptation: the query is the WebQSP question; the "passage" for a candidate is
  "Candidate answer: {entity}. Relation path: r1 -> r2."   (--path, default)
or
  "Candidate answer: {entity}."                              (--no-path)
so the model sees the same (question, path, candidate) information as our verifier.

Commands
--------
# full accuracy evaluation on the canonical 1,627-question WebQSP pool
python _e76_rank1_baseline.py eval --model <rank1-0.5b dir> \
    --mined <mined_webqsp_test_vghn.jsonl> \
    --hits results/e76_rank1_0.5b_hits.jsonl --out results/e76_rank1_0.5b_eval.json

# latency / memory at K in {16, 64, 200} on the first 50 non-empty questions
python _e76_rank1_baseline.py latency --model <rank1-0.5b dir> \
    --mined <mined_webqsp_test_vghn.jsonl> --nq 50 --repeats 3 \
    --configs 16,64,200 --out results/e76_rank1_0.5b_latency.json
"""
import argparse
import json
import os
import statistics as st
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList


def fmt_path(rels):
    return " -> ".join(rels) if rels else "(none)"


def build_passage(ent, rels, use_path):
    if use_path:
        return f"Candidate answer: {ent}. Relation path: {fmt_path(rels)}."
    return f"Candidate answer: {ent}."


def build_prompt(question, ent, rels, use_path):
    passage = build_passage(ent, rels, use_path)
    # Exact official Rank1 prompt (rank1.py::return_prompt)
    return ("Determine if the following passage is relevant to the query. "
            "Answer only with 'true' or 'false'.\n"
            f"Query: {question}\n"
            f"Passage: {passage}\n"
            "<think>")


def _contains(seq, sub):
    if not sub:
        return False
    n, m = len(seq), len(sub)
    if m > n:
        return False
    return any(seq[i:i + m] == sub for i in range(n - m + 1))


class AllHaveStop(StoppingCriteria):
    """Stop generation once every batch row contains the stop token sequence."""

    def __init__(self, stop_ids, prompt_len):
        self.stop_ids = list(stop_ids)
        self.prompt_len = prompt_len

    def __call__(self, input_ids, scores, **kwargs):
        gen = input_ids[:, self.prompt_len:]
        if len(self.stop_ids) == 1:
            return bool((gen == self.stop_ids[0]).any(dim=1).all().item())
        for i in range(input_ids.size(0)):
            if not _contains(gen[i].tolist(), self.stop_ids):
                return False
        return True


def load_rank1(model_path, device="cuda"):
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, local_files_only=True).to(device).eval()
    true_ids = tok(" true", add_special_tokens=False).input_ids
    false_ids = tok(" false", add_special_tokens=False).input_ids
    assert len(true_ids) == 1 and len(false_ids) == 1, (true_ids, false_ids)
    think_ids = tok("</think>", add_special_tokens=False).input_ids
    return model, tok, true_ids[0], false_ids[0], think_ids


@torch.no_grad()
def score_texts(model, tok, prompts, true_id, false_id, think_ids,
                batch=32, max_new_tokens=512, device="cuda"):
    """Return (scores, gen_token_counts, truncated_flags) for a list of prompts."""
    scores, lens, truncs = [], [], []
    think_tail = tok("\n</think>", add_special_tokens=False).input_ids
    for i in range(0, len(prompts), batch):
        chunk = prompts[i:i + batch]
        enc = tok(chunk, padding=True, truncation=True, max_length=1024,
                  return_tensors="pt", add_special_tokens=False)
        enc = {k: v.to(device) for k, v in enc.items()}
        plen = enc["input_ids"].shape[1]
        out = model.generate(
            input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
            max_new_tokens=max_new_tokens, do_sample=False,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
            stopping_criteria=StoppingCriteriaList(
                [AllHaveStop(think_ids, plen)]),
        )
        gen = out[:, plen:].cpu().tolist()
        # Build prefixes: prompt tokens (unpadded) + generated tokens up to and
        # including "</think>"; if the model never emitted it, append "\n</think>"
        # exactly as the official _fix_incomplete_responses fallback does.
        prefixes = []
        for row, g in zip(enc["input_ids"].cpu().tolist(), gen):
            row = [t for t in row if t != tok.pad_token_id]
            # trim trailing eos/pad from generation
            while g and g[-1] in (tok.eos_token_id, tok.pad_token_id):
                g = g[:-1]
            cut = None
            for j in range(len(g) - len(think_ids) + 1):
                if g[j:j + len(think_ids)] == think_ids:
                    cut = j + len(think_ids)
                    break
            if cut is not None:
                prefixes.append(row + g[:cut])
                truncs.append(0)
                lens.append(len(g[:cut]))
            else:
                prefixes.append(row + g + think_tail)
                truncs.append(1)
                lens.append(len(g))
        # One forward pass per prefix to read the next-token distribution over
        # " true" vs " false" right after "</think>" (official scoring rule).
        # Only the last hidden state goes through lm_head, so full-sequence
        # logits (B x L x 152k) are never materialised.
        sc = []
        for j in range(0, len(prefixes), 64):
            sub = prefixes[j:j + 64]
            ml = max(len(x) for x in sub)
            ids = torch.full((len(sub), ml), tok.pad_token_id, dtype=torch.long, device=device)
            am = torch.zeros((len(sub), ml), dtype=torch.long, device=device)
            for r, x in enumerate(sub):
                ids[r, ml - len(x):] = torch.tensor(x, dtype=torch.long, device=device)
                am[r, ml - len(x):] = 1
            hidden = model.model(input_ids=ids, attention_mask=am).last_hidden_state[:, -1, :]
            logits = model.lm_head(hidden).float()
            lt = logits[:, true_id]
            lf = logits[:, false_id]
            sc.extend(torch.sigmoid(lt - lf).cpu().tolist())
        scores.extend(sc)
    return scores, lens, truncs


@torch.no_grad()
def rerank_question(model, tok, true_id, false_id, think_ids, question, cands,
                    use_path, batch, max_new_tokens, device="cuda"):
    prompts = [build_prompt(question, c[0], c[3], use_path) for c in cands]
    scores, lens, truncs = score_texts(model, tok, prompts, true_id, false_id,
                                       think_ids, batch, max_new_tokens, device)
    best = max(range(len(scores)), key=lambda i: (scores[i], -i))
    return best, scores, lens, truncs


def load_rows(path, limit=0, nonempty_only=True):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if nonempty_only and not (r.get("cand") or []):
                continue
            rows.append(r)
            if limit and len(rows) >= limit:
                break
    return rows


def cmd_eval(a):
    model, tok, true_id, false_id, think_ids = load_rank1(a.model)
    torch.cuda.reset_peak_memory_stats()
    rows = load_rows(a.mined, a.limit, nonempty_only=a.nonempty_only)
    out_hits = []
    t0 = time.time()
    n_nonempty = n_empty = hits1 = hits5 = base_hits = oracle = 0
    all_tok, all_trunc, qms_list = [], [], []
    hw = open(a.hits, "w", encoding="utf-8") if a.hits else None
    for qi, r in enumerate(rows):
        gold = set(r.get("gold") or [])
        cands = (r.get("cand") or [])[:a.max_pool]
        if not cands:
            n_empty += 1
            hrec = {"id": r["id"], "n_cand": 0, "hit": 0, "hit5": 0,
                    "base_hit": 0, "pred": None, "base_top1": None,
                    "score_top1": None, "gen_tokens_mean": 0, "truncated": 0, "ms": 0}
            out_hits.append(hrec)
            if hw:
                hw.write(json.dumps(hrec, ensure_ascii=False) + "\n")
                hw.flush()
            continue
        n_nonempty += 1
        tq = time.perf_counter()
        best, scores, lens, truncs = rerank_question(
            model, tok, true_id, false_id, think_ids, r["question"], cands,
            a.path, a.batch, a.max_new_tokens)
        torch.cuda.synchronize()
        qms = (time.perf_counter() - tq) * 1000.0
        qms_list.append(qms)
        entities = [c[0] for c in cands]
        top5 = sorted(range(len(cands)), key=lambda i: (-scores[i], i))[:5]
        hit = int(entities[best] in gold)
        hit5 = int(any(entities[i] in gold for i in top5))
        base_hit = int(entities[0] in gold)
        oracle += int(bool(gold & set(entities)))
        hits1 += hit
        hits5 += hit5
        base_hits += base_hit
        all_tok.extend(lens)
        all_trunc.extend(truncs)
        hrec = {"id": r["id"], "n_cand": len(cands), "hit": hit,
                "hit5": hit5, "base_hit": base_hit, "pred": entities[best],
                "base_top1": entities[0],
                "score_top1": float(scores[best]),
                "gen_tokens_mean": float(st.mean(lens)),
                "truncated": int(sum(truncs) > 0), "ms": qms}
        out_hits.append(hrec)
        if hw:
            hw.write(json.dumps(hrec, ensure_ascii=False) + "\n")
            hw.flush()
        if (qi + 1) % 25 == 0:
            print(f"  {qi+1}/{len(rows)} nonempty={n_nonempty} "
                  f"h1={hits1/max(n_nonempty,1):.4f} "
                  f"gen_mean={st.mean(all_tok):.1f} "
                  f"ms_q={st.mean(qms_list):.0f} "
                  f"trunc={sum(all_trunc)}/{len(all_trunc)} "
                  f"{time.time()-t0:.0f}s", flush=True)
    if hw:
        hw.close()
    peak_gb = torch.cuda.max_memory_allocated() / 1024 ** 3
    n = len(rows)
    summary = {
        "model": "jhu-clsp/rank1-0.5b", "ckpt": a.model,
        "task": "pointwise reasoning reranker (zero-shot), all candidates per question",
        "path_in_passage": bool(a.path),
        "nonempty_only": bool(a.nonempty_only),
        "n": n, "empty": n_empty,
        "avg_candidates": float(st.mean([h["n_cand"] for h in out_hits])) if n else 0.0,
        "oracle_pt": 100.0 * oracle / max(n, 1),
        "hits1": 100.0 * hits1 / max(n, 1),
        "hits5": 100.0 * hits5 / max(n, 1),
        "base_h1": 100.0 * base_hits / max(n, 1),
        "gen_tokens_mean": float(st.mean(all_tok)) if all_tok else 0.0,
        "gen_tokens_p50": float(st.median(all_tok)) if all_tok else 0.0,
        "gen_tokens_p95": float(sorted(all_tok)[int(0.95 * (len(all_tok) - 1))]) if all_tok else 0.0,
        "truncated_frac": float(sum(all_trunc) / max(len(all_trunc), 1)),
        "ms_per_query_mean": float(st.mean(qms_list)) if qms_list else 0.0,
        "ms_per_query_std": float(st.stdev(qms_list)) if len(qms_list) > 1 else 0.0,
        "peak_gb": float(peak_gb),
        "max_new_tokens": a.max_new_tokens, "batch": a.batch,
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=1), flush=True)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as w:
            json.dump(summary, w, ensure_ascii=False, indent=1)


def cmd_latency(a):
    model, tok, true_id, false_id, think_ids = load_rank1(a.model)
    rows = load_rows(a.mined, a.nq, nonempty_only=True)
    configs = [int(x) for x in a.configs.split(",")]
    res = {
        "model": "jhu-clsp/rank1-0.5b", "ckpt": a.model,
        "task": "pointwise reasoning reranker latency (zero-shot), all K candidates per query",
        "nq": len(rows), "repeats": a.repeats, "gpu": torch.cuda.get_device_name(0),
        "path_in_passage": bool(a.path), "max_new_tokens": a.max_new_tokens,
        "batch": a.batch, "configs": {},
    }
    with torch.no_grad():
        for K in configs:
            # warmup
            for i in range(min(a.warmup, len(rows))):
                cands = (rows[i].get("cand") or [])[:K]
                if cands:
                    rerank_question(model, tok, true_id, false_id, think_ids,
                                    rows[i]["question"], cands, a.path, a.batch,
                                    a.max_new_tokens)
            torch.cuda.synchronize()
            times, mems, toks, truncs, qms_all = [], [], [], [], []
            for rep in range(a.repeats):
                torch.cuda.reset_peak_memory_stats()
                t0 = time.perf_counter()
                n_tok = n_tr = n_q = 0
                for r in rows:
                    cands = (r.get("cand") or [])[:K]
                    if not cands:
                        continue
                    tq = time.perf_counter()
                    _, _, lens, tr = rerank_question(
                        model, tok, true_id, false_id, think_ids, r["question"],
                        cands, a.path, a.batch, a.max_new_tokens)
                    torch.cuda.synchronize()
                    qms_all.append((time.perf_counter() - tq) * 1000.0)
                    n_tok += sum(lens)
                    n_tr += sum(tr)
                    n_q += len(lens)
                times.append((time.perf_counter() - t0) / len(rows) * 1000.0)
                mems.append(torch.cuda.max_memory_allocated() / 1024 ** 3)
                toks.append(n_tok / max(n_q, 1))
                truncs.append(n_tr / max(n_q, 1))
                print(f"K{K} rep{rep}: {times[-1]:.1f} ms/q peak={mems[-1]:.2f} GB "
                      f"tok={toks[-1]:.1f} trunc={truncs[-1]:.3f}", flush=True)
            res["configs"][f"K{K}"] = {
                "ms_per_query": st.mean(times),
                "ms_std": st.stdev(times) if len(times) > 1 else 0.0,
                "ms_repeats": times,
                "ms_across_q_std": st.stdev(qms_all) if len(qms_all) > 1 else 0.0,
                "peak_gb_max": max(mems),
                "peak_gb_mean": st.mean(mems),
                "gen_tokens_mean": st.mean(toks),
                "truncated_frac": st.mean(truncs),
            }
    print(json.dumps(res, ensure_ascii=False, indent=1), flush=True)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as w:
            json.dump(res, w, ensure_ascii=False, indent=1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    for name in ("eval", "latency"):
        p = sub.add_parser(name)
        p.add_argument("--model", required=True)
        p.add_argument("--mined", required=True)
        p.add_argument("--out", default="")
        p.add_argument("--path", dest="path", action="store_true", default=True)
        p.add_argument("--no-path", dest="path", action="store_false")
        p.add_argument("--batch", type=int, default=32)
        p.add_argument("--max-new-tokens", type=int, default=512)
        if name == "eval":
            p.add_argument("--hits", default="")
            p.add_argument("--limit", type=int, default=0)
            p.add_argument("--nonempty-only", action="store_true")
            p.add_argument("--max-pool", type=int, default=200)
        else:
            p.add_argument("--nq", type=int, default=50)
            p.add_argument("--repeats", type=int, default=3)
            p.add_argument("--warmup", type=int, default=3)
            p.add_argument("--configs", default="16,64,200")
    a = ap.parse_args()
    if a.cmd == "eval":
        cmd_eval(a)
    else:
        cmd_latency(a)


if __name__ == "__main__":
    main()
