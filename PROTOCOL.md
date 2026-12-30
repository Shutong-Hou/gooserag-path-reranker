# Frozen protocol

**Protocol version 1.5 (2026-12-26).** Changelog: v1.0 fixed the initial protocol (experiments
E1–E68); v1.1 adds §3 empty/gold-absent definitions, the repeat-based cost protocol (§7), the
current-recipe three-seed portability protocol with legacy checkpoint labels (§8), the updated
headline threshold (p ≤ 2.6e-5), the CWQ clean residue, and the shipped logs under `logs/`; v1.2
adds E74 (trained 0.5B latency/memory in §7) and the resource-inventory update; v1.3 adds §9
(GooseRAG-PathPools adapter and external retriever pools, E75); v1.4 adds §10 (Rank1-0.5B
pointwise-reasoning external baseline, E76) and §11 (0.5B decoder path-conditioning twin, E77);
v1.5 adds §12 (E80 clean idle-GPU cross-encoder latency/memory, which supersedes the E74 latency
timings), §13 (E81 vLLM continuous-batching serving benchmark of the trained 0.5B
cross-encoder) and §14 (E82 flat cross-query pooling in PyTorch). Protocol values for accuracy
experiments are unchanged.

This file records the evaluation protocol that was fixed before the final test runs. The main
evaluation script (`eval_e2e.py`) uses these values as defaults (dataset-dependent hops default to
2 for WebQSP/CWQ and 3 for MetaQA); every result file records the exact command that produced it in
`docs/LEDGER_EN.md` and `README.md`. Training, evaluation and analysis logs for the headline and
extended-evaluation runs are shipped in `logs/` (51 files).

## 1. Pipeline hyper-parameters

| parameter | value |
|---|---|
| beam width | 200 |
| relations expanded per node (`topk-rel`) | 15 |
| maximum children per relation | 128 |
| maximum hops | 2 (WebQSP, CWQ), 3 (MetaQA) |
| fusion weights | beta = 2.0 (verifier), gamma = 0.5 (walker) |
| generic relations | banned (`--ban-generic`, prefix list in `eval_e2e.py`) |
| verifier top-k rescored per question | 200 |
| evaluation top-k for set-hit | 100 |
| feature normalisation | `double` for head and verifier (reproduces stored checkpoints) |

## 2. Training recipe

| model | recipe |
|---|---|
| VGHN relation head | gold paths + hard negatives (top 20% of verifier scores), 20 epochs, lr 1e-3, batch 4096, seed 42 |
| path / plain verifier | listwise softmax within a question, 2 epochs, lr 1e-5, 1 group per step × accum 2, max 64 candidates, max length 128, seeds 42/43/44 (twins use identical settings on the current 2,218 WebQSP groups; only the prompt differs) |
| backbone fine-tuning | 3 epochs, lr 2e-6 (LM) / 1e-4 (stage-1 head), 4 groups per step, max 32 candidates, max length 96, seeds 42–46 |
| MetaQA verifier | 1 epoch, otherwise identical (3,792 training groups from 3,807 questions sampled with stride 30); full-test and twin means over seeds 42/43/44 |
| CWQ verifier (four arms) | 2 epochs, lr 1e-5, batch-groups 2, accum 2, max length 160, all positives + negatives from the stored groups (the stored groups have ≤50 candidates; --max-cands is not applied), 2,608 groups (train 2,351 / internal val 257); plain / first-hop / full-chain / relation-type renderings of the same groups; seeds 42/43/44 |
| external rerankers | identical loader and objective to the main verifier: same 2,218 groups, same seed-dependent positive-preserving sampling to 64 candidates, same 90/10 question-hash train/val split (1,979/239), same validation-based epoch selection, same set-mass listwise loss $\log\sum_j e^{s_j}-\log\sum_{j\in G}e^{s_j}$ (one group per step, accum 2 — not the mean of per-positive $-\log$ softmax, which differs on the 1,060 multi-answer groups), 2 epochs, lr 1e-5, train max length 128, eval max length 160, bf16 autocast in train and eval; seeds 42/43/44; only the backbone changes |
| Qwen2.5-0.5B trained | matched loader/objective with path (2,218 groups → 1,979/239; set-mass listwise loss; validation-based epoch selection), 2 epochs, lr 1e-5, 64 candidates, train/eval max length 160, accum 4, gradient checkpointing + chunk 16, bf16 autocast, seed 42 (single run) |

Memory switches (mathematically equivalent, off by default): `logits_to_keep=1` in
`train_verifier_ft.py`; `GOOSERAG_GRAD_CKPT=1` (gradient checkpointing) and `GOOSERAG_GPU_FRAC`
(memory fraction cap, e.g. 0.55) in `train_verifier_listwise.py`. A same-seed re-run with
checkpointing enabled moves CWQ test H@1 by +0.45 (28.32 → 28.78), below the 0.70 across-seed
standard deviation; `results/e56_gc_equiv.json` records it. Training time on an RTX 3090 (24 GB)
with the two memory switches enabled: path verifier about 20.7 min/seed and plain twin about
13.5 min/seed (2 epochs); VGHN relation head about 1.3 min on cached features, about 20 min
including mining the training pool. Accuracy training was spread over an RTX 4090, RTX 5090 and
RTX 3090; re-running stored checkpoints across GPUs reproduces accuracy within 0.5 points.

## 3. Data splits

* **Empty vs. gold-absent (explicit definitions).** An *empty candidate set* has zero candidates
  (`n_cand == 0`); a *gold-absent* set has at least one candidate but does not contain any gold
  answer. On WebQSP (n=1,627) the top-200 rescored set has 12 empty and 341 gold-absent non-empty
  sets (353 without gold, 21.7%); the 12 questions whose gold appears only at walker rank ≥ 200
  are part of the 341 non-empty gold-absent sets under the top-200 cutoff. On the RoG reader replay
  (`rog_reader_full.jsonl`) 15.4% of questions have zero candidates (avg. 7.87 candidates); the
  separate RoG portability reconstruction from stored beam rules has gold in the pool for 84.2%
  (1,370/1,628), with 4.8% zero-candidate pools.
* WebQSP: 2,826 / 246 / 1,628 (train/val/test) in the released RoG-processed file we use; RoG's
  paper reports 2,848 / 246. Test evaluation uses **1,627** rows: `WebQTest-521` is excluded because
  its topic entity (`g.125_cxx77`) does not occur as a head (start node) in its two-edge stored
  subgraph; the row itself has an answer (`Ted Bracewell`), so this is not an empty-answer row.
  The evaluated candidate set is the top 200 walker-ranked candidates, which is exactly the
  candidate set of `mined_webqsp_test_vghn.jsonl` (verified question-by-question, entities and
  paths). Pool diagnostics on test: 12 empty candidate sets, 1,615 non-empty, gold present in 1,274
  (78.30%, in-pool oracle), gold absent from a non-empty set in 341 (353 questions, 21.70%,
  unrecoverable at the ranking stage by construction). `eval_e2e.py`'s `in_cand` diagnostic scans
  the full beam pool (up to 396 entities) and reports 1,286 (79.04%): the 12 extra questions have
  the gold at walker rank >= 200, below the 200 rescored candidates, so it cannot reach top-1.
* CWQ: 3,520 evaluated test rows out of 3,531 raw test rows; 11 rows are skipped because the topic
  entity has no outgoing edge in the stored subgraph. The raw CWQ split has 5 normalized questions
  shared between its train and test splits; the verifier training groups for E56 contain 0 test
  questions, and excluding those 5 questions from evaluation moves every E56 arm by ≤0.03 points
  (sensitivity check in `结果`/ledger). Note: the CWQ relation-head training file `g1_cwq_train.jsonl`
  (used only for the closed-set relation head, not the verifier) contains 3 of those test-shared
  questions; the impact is bounded by the same 5-question sensitivity.
* MetaQA: 3,807 train questions (stride 30 across hops, to avoid only 1-hop items; train IDs are
  `train_0, train_30, ...`), 14,274 test questions (merged, no duplicates), plus a 2,000-question
  subset (stride 7, IDs `test_0, test_7, ...`) used for earlier ablation sweeps only; the headline
  twin and its paired test use the full test set and the 407-question clean residue with the current
  checkpoints.
* `g1_webqsp_{train,val,test}.jsonl` are internal splits of the WebQSP *train* questions used for
  relation-head early stopping (their union has 0 questions from benchmark validation/test); they
  are not benchmark validation/test sets. `g1_{cwq,metaqa}` similarly hold relation-head training
  material.
* **Answer-disjoint clean residue**: `Q0 = {q : G(q) ∩ E_train = ∅}`, where `E_train` is the set
  of entities appearing in at least one training gold set (pipeline train split: WebQSP 2,826
  questions; MetaQA 3,807 questions). Counts: WebQSP 588/1,627; MetaQA 407/14,274 (2.85%);
  CWQ 1,391/3,520. IDs are in `results/e63_clean_ids.json`. Clean-subset numbers are produced by
  evaluating the same checkpoints on the filtered test rows (no retraining) and reading
  `gold_rank == 0`; aggregate in `results/e63_clean_subsets.json`.

## 4. Analysis plan

* Primary metric H@1; H@5/H@10 and in-pool oracle reported alongside. Matching is exact on the
  dataset's entity strings (no lower-casing, alias table or fuzzy matching; multiple gold answers
  count if any one is ranked first; empty pools count as misses). A lenient re-scoring moves no
  system by more than 0.2 points.
* Paired comparisons: exact McNemar on per-question binary outcomes; 10,000-sample bootstrap 95% CI
  on the accuracy difference. Tests are applied to systems evaluated on the same questions and, for
  seed-averaged tables, with the same seed and the same pool. Two delta conventions are always
  distinguished: the *seed-mean* delta (difference of mean accuracies over seeds, used in the
  abstract and tables) and the *paired* same-seed McNemar delta on identical questions (used as the
  significance test). For WebQSP the twin gives +9.5 (seed-mean) and +7.4 (paired, seed 42); for
  MetaQA the seed-mean is +31.9 and the paired test is on the 407-question clean residue
  (per-seed p ≤ 3.4e-36); on the clean residues the seed-mean gains are +18.1 (WebQSP, n=588) and
  +47.4 (MetaQA, n=407).
* Reader-level rows (end-to-end RoG reader) emit free-form text: they are scored with RoG's
  normalized containment check (lower-case, punctuation stripped, gold contained in the answer or a
  comma/semicolon/newline token) and additionally with strict line-exact matching; both values are
  reported in the paper and `results/e65_reader_metrics.json` gives both on n=1,627 and n=1,628.
* No multiplicity correction is applied; all reported p values are uncorrected. The three headline
  comparisons (twin WebQSP, twin MetaQA, RoG portability) are at p ≤ 2.6e-5 (maximum per-seed
  portability p across the three frozen seeds; twin p values are ≤ 1.1e-12 and ≤ 3.4e-36), below a
  conservative Bonferroni threshold (3e-3) for the ~15 paired tests reported; set-wise reranking is
  weaker (p=0.02) and treated as supportive. The host-width buckets of §6.5 are post-hoc and
  reported descriptively without multiplicity correction.
* CWQ clean residue: Q0 = 1,391/3,520; frozen current-recipe plain/path means 14.11→18.36
  (+4.24, CI [+3.04,+5.46], per-seed +5.18/+3.09/+4.46, p ≤ 2.4e-4; `results/e70_cwq_clean.json`).
* Validation was not used to choose test-time pipeline hyperparameters (validation pools contain
  ≤100 candidates and rank pipeline parameters in the opposite direction from test). Standard model
  selection was separate: verifier checkpoints selected the better of two epochs on an internal 10%
  question-hash split of the training questions; the MetaQA relation head early-stopped on the
  released dev split. No test labels entered training or checkpoint selection.

## 5. What is *not* tuned on test

Verifier top-k, beam width, hop limit, fusion weights and the training recipe were all fixed before
the final runs. The exploratory sweeps that informed them are kept in `results/` and are labelled
exploratory in the experiment records; they are not used as headline numbers.

## 6. Known non-determinism

Training is not bit-reproducible across GPU models and memory settings. Re-running a stored
checkpoint on a second architecture reproduces the reported accuracy within 0.5 points; a same-seed
re-run of the CWQ full-chain arm under gradient checkpointing moves it by +0.45 (below the 0.70
across-seed standard deviation). Every comparison in a table is computed within one GPU and one
software stack.

## 7. Cost measurement protocol (v1.1, repeat-based)

All cost numbers reported in the paper were re-measured on one RTX 3090 (24 GB) with the current-
recipe path verifier checkpoint (`verifier_ft_webqsp_exp_path_s42.pt`) and warmup passes, replacing
the earlier single-shot RTX 4090 numbers (`results/p04_latency.json`, `p04_breakdown.json`), which
are archived for reference only. Each configuration is measured with R=3 independent repeats and
reported as mean ± std; peak memory is `torch.cuda.max_memory_allocated()` (allocated) and
`max_memory_reserved()` where noted. Scripts and result files:

* `_e71_latency_repeats.py` → `results/e71_latency_repeats.json`: 50 questions, 3 repeats, warmup
  full pass, candidate counts 16/32/200, batched batch size 32 and serial batch size 1. Results:
  27.8±0.9 / 40.0±0.1 / 216.9±3.5 ms batched; 320.8±7.8 / 651.7±15.8 / 3492.4±30.0 ms serial;
  peak allocated memory max 1.83 GB (200 candidates, bs=32). The serial (bs=1) figures are a
  batching ablation of our own verifier, not an LLM baseline.
* `_e72_breakdown_repeats.py` → `results/e72_breakdown_repeats.json`: 200 WebQSP questions, 3
  repeats, warmup 5 questions: beam 42.37±0.49 ms + verify 192.51±0.14 ms = total 234.88±0.62 ms,
  170.81 candidates on average, peak allocated 3.0279 GB (separate walker+verifier), reserved
  4.658 GB; shared-weight budget derived as 3.0279 − 0.76 = 2.27 GB.
* `_e73_llm_latency.py` → `results/e73_llm_latency.json` (top-100) and
  `results/e73_llm_latency_top16.json` (top-16): Qwen2.5-0.5B-Instruct zero-shot listwise reranker,
  greedy decoding, 8 new tokens, 30 questions, 3 repeats, peaks 1.0669 GB (top-100) and 0.9611 GB
  (top-16), latencies 87.09±0.35 ms/query and 43.61±0.37 ms/query. Accuracy is near chance (7.4% at
  top-100). Timing is compared against zero-shot 8-token generation only for context (43.6 ms vs.
  27.8 ms at 16 candidates); clean cross-encoder comparisons are in §12.
* `_e74_trained_qwen_latency.py` → `results/e74_trained_qwen_latency.json`: the matched-recipe
  *trained* Qwen2.5-0.5B listwise cross-encoder (`ext_qwen_path_trained_v2.pt`, test H@1 59.62),
  scored exactly as `ext_rerank.py eval` scores it (all K candidates in one forward batch, max length
  160, bf16 autocast, including tokenisation), 50 questions, R=3, warmup 10 on one RTX 3090.
  Recorded values: 99.96±26.25 ms at K=16 (peak 2.639 GB), 402.05±27.24 ms at K=64 (2.788 GB),
  1346.02±49.64 ms at K=200 (4.386 GB).
  **Supersession notice (protocol v1.5):** during the E78/E80 follow-up benchmarks these latency
  timings failed reproducibility on an idle GPU (clean K=16 is ~26.3 ms with ±0.1 ms std, versus
  recorded repeats of 73/126/101 ms in E74 — a signature of external GPU pressure and Windows WDDM
  shared-memory paging). Following this resource's policy of not editing historical result files in
  place, `e74_trained_qwen_latency.json` is retained byte-identical for the record, but **all paper,
  README and model-card latency numbers use E80 (§12) instead of E74**. Peak allocated memory in E74
  was consistent with E80.

## 8. Portability protocol and checkpoint definitions (v1.1)

* **Frozen vs. fine-tuned.** "Ours (frozen)" in the paper is the current three-seed WebQSP path
  verifier (`verifier_ft_webqsp_exp_path_s42/s43/s44.pt`), trained only on our walker's candidates
  and applied to the host's candidate sets without any host training. "Ours (fine-tuned, legacy)"
  is the legacy first-generation joint checkpoint (single run, not on disk in the release; numbers
  retained and labelled). Reader end-to-end rows use the legacy first-generation path checkpoint
  (56.42 on this pool, `results/p11_rel_local.json`).
* **Candidate-set reconstruction.** RoG candidate sets are rebuilt from the stored `rules` in
  `rog_plugplay_full.jsonl` (beam 3) and `rog_plugplay_full_joint_b10.jsonl` (beam 10) plus the
  WebQSP test graph using undirected graph BFS (`nx.Graph` semantics); candidate counts match the
  stored `n_cand` on all 1,628/1,628 questions. The representative path is the first generated
  rule in beam order (the original legacy run used the highest beam-score rule, whose scores were
  not stored); this reconstruction caveat is disclosed in the paper. The reconstructed pool has gold
  for 84.2% (1,370/1,628) and zero candidates for 4.8%.
* **Current results** (`results/e69_portability_current.json`): beam 3 per seed 65.36/65.60/65.36
  (mean 65.44±0.14, +4.42/+4.67/+4.42, p=2.62e-5/1.44e-5/2.45e-5 vs. RoG-native 60.93); beam 10 per
  seed 64.99/65.85/65.54 (mean 65.46±0.44, +17.26/+18.12/+17.81, p≤2.73e-34 vs. 47.73). Legacy
  fine-tuned single-run values remain 66.09 (beam 3) and 66.65 (beam 10); reader end-to-end
  73.82→75.60 (p=4.2e-4) is legacy and labelled in the paper.

## 9. GooseRAG-PathPools: adapter and external pools (v1.3, E75)

* **Candidate pool schema** (`gooserag_adapter.py` input): JSONL, one question per line,
  `{"id", "question", "gold", "source", "candidates": [{"entity", "path", "score"}]}`; the adapter
  scores `(question, path, entity)` with the released verifier and does not use the walker,
  relation head or any internal state. `gold` is optional (used only for H@1).
* **Pool 1: `bm25_subgraph`** (`data/gooserag_pathpools_webqsp_bm25_subgraph.jsonl.gz`): relation
  labels in all canonical WebQSP test graphs are tokenised (`[a-z0-9]+`, lower-case) and scored with
  BM25 (k1=1.2, b=0.75, global relation-label IDF/avgdl); from the topic entity, beam 200 search
  over the question's undirected subgraph expands the top-15 relations per node (≤128 children per
  relation, ≤2 hops, generic relations banned by `eval_e2e.is_generic`), ranking paths by summed
  relation BM25 and keeping the top 200 unique candidates. Pool: n=1,627, avg 193.76 candidates, 0
  empty, gold-in-pool 1,091/1,627 (67.06%), base (BM25 top-1) H@1 134/1,627 (8.24%).
* **Pool 2: `rog_beam3_plus_1hop`** (`data/gooserag_pathpools_webqsp_rog_beam3_plus_1hop.jsonl.gz`):
  RoG beam-3 rule candidates reconstructed exactly as E69 (undirected BFS; stored candidate counts
  matched 1,628/1,628 on the full RoG set) then expanded by one graph hop (undirected adjacency,
  generic relations banned). Base ranking is RoG-style supporting-rule count (base candidates have
  count ≥1; expansion candidates count 0, tie-broken by discovery order); capped at 200 candidates
  per question. On the canonical 1,627 rows: avg 99.43 candidates, 77 empty pools (4.73%),
  gold-in-pool 1,413/1,627 (86.85%), base H@1 993/1,627 (61.03%), matching RoG-native H@1.
* **Verifier evaluation**: same current-recipe frozen path verifier, seeds 42/43/44, no host
  training; paired exact McNemar vs. the pool's base top-1; per-question hits in
  `results/e75_<pool>_hits_s<seed>.jsonl`; summary in `results/e75_external_pools.json`. The pools
  are derived inputs over public WebQSP questions/gold sets and keep the dataset's licence.

## 10. Rank1-0.5B pointwise reasoning baseline (v1.4, E76)

* **Model**: `jhu-clsp/rank1-0.5b` (MIT; base Qwen2.5-0.5B; Weller et al., 2025), loaded from
  HuggingFace and not redistributed. Pointwise: each candidate receives its own reasoning chain.
* **Prompt** (official Rank1 `return_prompt`): `Determine if the following passage is relevant to
  the query. Answer only with 'true' or 'false'.\nQuery: {question}\nPassage: {passage}\n<think>`.
  KG adaptation (path included): `passage = "Candidate answer: {entity}. Relation path: r1 -> r2."`;
  `--no-path` uses `passage = "Candidate answer: {entity}."`. Raw prompt, no chat template.
* **Decoding and score**: greedy (`temperature=0`), max 512 new tokens, stop when `</think>` is
  generated (fallback appends `\n</think>` as in the official code); ranking score is
  `P(true) / (P(true) + P(false))` from the next-token logits after `</think>` (tokens `" true"` =
  830, `" false"` = 895), the official scoring rule. Candidates per question: top-200 mined pool
  (same pool as all other systems); batch 256 (all candidates of a question in one call).
* **Accuracy**: canonical WebQSP rows in file order; `--nonempty-only --limit 200` evaluates the
  first 200 non-empty-pool questions (n=200; all other systems restricted to the same 200 IDs from
  their full-test hit/pred files for paired tests). Hits in `results/e76_rank1_0.5b_hits.jsonl`;
  summary in `results/e76_rank1_0.5b_eval.json`.
* **Cost**: same 50 non-empty questions as E71/E74, K in {16, 64, 200}, batch 256, greedy
  deterministic decoding; one repeat (R=1) because generation is deterministic, with per-question
  wall time (tokenisation + generation + scoring pass) and peak allocated GPU memory on one
  RTX 3090 (24 GB); summary in `results/e76_rank1_0.5b_latency.json`.

## 11. 0.5B decoder path-conditioning twin (v1.4, E77)

* **Matched twin on Qwen2.5-0.5B-Instruct**: identical loader/objective/seed to E64's trained
  Qwen path row (`ext_qwen_path_trained_v2.pt`, H@1 59.62): same 2,218 groups, positive-preserving
  sampling to 64, 90/10 hash split (1,979/239), set-mass listwise loss, 2 epochs, lr 1e-5,
  accum 4, max-len 160, gradient checkpointing + chunk 16, seed 42, single run. The plain twin
  (`ext_qwen_plain_trained_v2.pt`) removes only the relation path from the train and eval prompt
  (`ext_rerank.py` without `--path`).
* **Result**: plain 46.10 vs path 59.62 H@1 on the same 1,627-question pool; paired exact McNemar
  +13.52 points (b/c = 291/71, p = 9.8e-33, 10k-bootstrap CI [+11.31, +15.73]). Per-question
  predictions in `results/ext_qwen_plain_trained_v2_test.json.preds.jsonl`, summary in
  `results/e77_qwen_plain_summary.json`.
* **Scripts**: `run_e64_qwen_plain.sh`, `_e77_qwen_plain_summary.py`.

## 12. Clean idle-GPU cross-encoder latency/memory (v1.5, E80 — supersedes E74 timings)

* **Why re-measured.** E80 re-measures every single-pass cross-encoder under one uniform protocol
  on a verified-idle RTX 3090 (pre-run `nvidia-smi` memory.used asserted `< 1500 MiB`, checked
  programmatically before model load). Each arm runs in a fresh Python subprocess.
* **Fixed settings.** First 50 non-empty questions of `mined_webqsp_test_vghn.jsonl` (identical 50
  IDs across arms); `max_len=160` truncation/padding; bf16 `torch.autocast`; `torch.no_grad()` on
  warmup and timing (an omitted `no_grad` in an intermediate test inflated peak allocated memory
  10x via saved autograd activations and was caught and discarded before producing reported
  numbers). Each model uses its exact evaluation prompt (`eval_e2e.prompt_verifier_path` for ours;
  `ext_rerank.build_text` for BERT/T5/Qwen) and its released default attention implementation
  (BERT `sdpa`, T5 `eager`, Qwen `sdpa`, ours FLA RWKV-7).
* **Warmup rule (kernel-specific, disclosed).** `warmup=10` queries per configuration for
  BERT/T5/Qwen (steady-state repeat stds 0.1–0.8 ms); `warmup=50` (one full 50-question pass) for
  our RWKV-7 arm because FLA Triton kernels autotune on new batch shapes — with a 10-query warmup
  one `K16_bs16` repeat hit a 333.6 ms autotune spike (mean 127.7±178.3 ms), whereas a 50-question
  warmup removes it (23.78±0.11 ms). `warmup_queries` is stored in every arm's JSON.
* **Repetitions and batching.** `R=3` timed repeats over the
  50 questions; mean ± std of per-query wall ms, peak allocated (`max_memory_allocated`) and
  reserved (`max_memory_reserved`) memory. Configurations: `bs=K` (all K candidates of a question
  in one batch, matching `ext_rerank.eval_ce`) and `bs=32` (chunked forward passes, matching
  `gooserag_adapter.py`'s default batch size) at K in {16, 64, 200}, plus a K=200 batch-size sweep
  (`bs` in {16, 32, 64, 128, 200} for ours and Qwen).
* **Checkpoints timed.** Seed-42 checkpoints for latency (`verifier_ft_webqsp_exp_path_s42.pt`,
  `ext_bert_path_s42.pt`, `ext_bert_plain_s42.pt`, `ext_t5_path_s42.pt`,
  `ext_qwen_path_trained_v2.pt`). H@1 values in Table 3 / Fig. 1c remain the Table 3 three-seed
  means for RWKV/BERT/T5, single seed-42 run for Qwen, and the n=200 subset for Rank1 (labelled).
* **Script and outputs.** `_e80_clean_latency.py --arm {ours,bert_path,bert_plain,t5_path,qwen_path}
  --warmup {50 for ours, 10 otherwise} --repeats 3` (orchestrated together with E81 by `run_e80_e81_latency.sh`); one JSON per
  arm directly emitted by its command in `results/e80_clean/*.json`, each recording `command`,
  `script_sha256`, torch/transformers versions, pre-run GPU memory and attention implementation.
* **Summary values (bs=32, K=16/64/200 ms; K=200 allocated GB)** — ours 24.14±0.28 / 73.52±0.07 /
  209.28±0.30 ms (1.84 GB); BERT-path 7.68 / 20.68 / 60.24 ms (0.71 GB); T5-path 10.22 / 32.91 /
  94.98 ms (0.79 GB); Qwen 27.67 / 86.34 / 246.75 ms (2.82 GB). At `bs=K` and K=200: ours 181.62 ms
  (6.19 GB), BERT 45.73 ms (1.30 GB), T5 80.71 ms (1.80 GB), Qwen 207.29 ms (4.38 GB). BERT-plain
  K=200 is 49.93 ms (bs=32) and 33.10 ms (bs=K). Peak allocated GB values above are max over R=3.

## 13. vLLM continuous-batching serving benchmark (v1.5, E81)

* **Motivation.** A common objection to cross-encoder latency comparisons is that a 0.5B model
  served under vLLM/SGLang continuous batching closes the gap. E81 serves the exact trained
  Qwen2.5-0.5B path cross-encoder weights under vLLM 0.31.0 rather than relying on argument.
* **Exact-weight export.** `_e81_export_qwen_cls.py` maps `ext_qwen_path_trained_v2.pt`
  (`enc.*` -> `model.*`, `head.weight` -> `classifier.weight`, which is the module name of the
  classification head in vLLM's `TransformersForSequenceClassification` wrapper; config
  `architectures` is `Qwen2ForSequenceClassification`) into an HF checkpoint directory. `head.bias` is omitted in this export because
  `nn.Linear(..., bias=False)` is standard here and a constant logit-offset difference cannot
  change within-question ranking; we verify equivalence empirically by scoring all 1,627 test
  questions and comparing both H@1 and per-question top-1 entity agreement against the PyTorch
  CrossEncoder predictions.
* **vLLM configuration.** Offline `LLM` in WSL Ubuntu (`/root/vllm_venv`), `runner="pooling"`,
  `convert="classify"`, `model_impl="transformers"` (vLLM's HF sequence-classification wrapper),
  `pooler_config={"seq_pooling_type": "LAST", "use_activation": False}` (last non-pad token,
  raw logits — identical pooling to `ext_rerank.CrossEncoder`), `dtype="bfloat16"`,
  `max_model_len=256`, tokenization `truncation=True, max_length=160`, and **`enforce_eager=True`**
  (disables torch.compile AOT compilation and CUDA graphs: with `enforce_eager=False` vLLM 0.31's
  AOT compilation of the HF transformers wrapper aborts in torch dynamo with `Source mismatch
  for collections.abc` under transformers 5.17; vLLM's continuous-batching scheduler, varlen
  packing and GPU attention kernels remain active).
* **Two serving regimes** on the same 50 non-empty questions, K in {16, 64, 200}, warmup 10
  queries (per-query) / 2 calls (batch-50), R=3 repeats, `use_tqdm=False`:
  (i) `per_query` submits one question's K candidates per call (continuous
  batching within an online query);
  (ii) `cross_query_50` submits all 50 questions' K candidates in one list
  (continuous batching across 50 concurrent queries, vLLM's recommended high-throughput usage).
  Calls use `llm.encode(..., pooling_task="classify", pooling_params=PoolingParams(task="classify",
  use_activation=False))` to read raw logits `o.outputs.data` and score `z[1] - z[0]` (vLLM's
  `llm.classify` wrapper rejects unactivated 2-D logit tensors by design).
* **Engine memory settings and reporting.** Two engine configurations are shipped:
  `gpu_memory_utilization=0.25, max_num_seqs=256` (with `--parity` on all 1,627 questions) and
  `gpu_memory_utilization=0.50, max_num_seqs=1024`. Because vLLM preallocates pools in a separate
  `EngineCore` subprocess, parent-process `torch.cuda.max_memory_allocated()` does not capture
  serving memory; E81 instead samples total GPU `memory.used` via `nvidia-smi` every 50 ms and
  reports both post-load incremental GB and peak incremental GB (including vLLM's preallocated
  pools), alongside our PyTorch `max_memory_allocated`. Results:
  `results/e81_vllm_qwen_mn256.json` and `results/e81_vllm_qwen_mn1024.json`.
* **Measured results (E81).** With `max_num_seqs=256, gpu_memory_utilization=0.25`: per-query
  K=16/64/200 = 34.9±0.4 / 70.7±1.2 / 154.3±0.3 ms; cross-query-50 = 12.4±0.1 / 44.1±1.9 /
  117.2±0.4 ms; post-load incremental GPU memory 6.28 GB, peak incremental 6.57 GB (of which vLLM
  logs 4.67 GiB KV cache, 1.05 GiB weights/non-torch, 0.28 GiB peak activation). All 1,627 test
  questions in one list take 205.23 s = 126.14 ms/query including tokenisation. With
  `max_num_seqs=1024, gpu_memory_utilization=0.50`: per-query 35.9/72.2/156.8 ms, cross-query-50
  13.1/49.1/124.0 ms, peak incremental memory 12.57 GB (larger pools do not improve speed).
* **Parity gate and near-tie diagnosis.** `mn256` scores all 1,627 questions (empty pools as
  misses): H@1 = 58.94% vs. PyTorch 59.62% (−0.68 points), per-question top-1 string agreement
  91.7% overall (91.6% non-empty). Shipped assertion requires `top1_entity_match_all > 0.90` and
  `|H@1_vLLM - 59.619| < 1.0` points (script aborts after saving diagnostics otherwise). A
  separate diagnostic on 200 non-empty questions confirmed: (a) token IDs match HF tokenizer
  20/20 exactly; (b) omitted `head.bias` only adds a constant per-query offset (mean `z1-z0`
  offset +0.018, logit scales around −13.9 / +9.35); (c) mismatched questions have mean top-2
  margin 0.083 logits vs. 1.77 on matching questions; (d) PyTorch itself re-run on WSL torch
  2.13 vs. stored Windows torch 2.5 predictions agrees only 94.0% on those 200 IDs. Conclusion:
  identical weights, with bf16 kernel reduction-order tie flips on borderline candidates. Fig. 1c
  therefore plots vLLM points at vLLM's own measured 58.94 H@1, not PyTorch's 59.62.

## 14. Flat cross-query pooling in PyTorch (v1.5, E82)

* **Purpose.** E81's `cross_query_50` puts all 50*K candidates in one flat list, whereas E80 loops
  over queries. E82 tests whether giving our PyTorch cross-encoders the same flat cross-query
  pool closes the gap to vLLM, separating cross-query batching from kernel/packing efficiency.
* **Protocol.** Same first 50 non-empty mined WebQSP questions (50*200 = up to 10,000 candidate
  strings per run), max_len=160, bf16 autocast, `no_grad`, idle RTX 3090 asserted `<1500 MiB`
  before model load, one fresh subprocess per arm, one full 10,000-prompt warmup pass per
  batch size, R=3 timed passes; PyTorch `max_memory_allocated` and `max_memory_reserved`.
  Batch sizes {200, 256, 512, 1024}.
* **Script and outputs.** `_e82_flat_pool.py --arm {ours,qwen}`; directly emitted
  `results/ours_191m_flat.json` and `results/qwen_0.5b_flat.json` (record `command`,
  `script_sha256` and memory peaks).
* **Results (ms/query; alloc GB / reserved GB).**
  * Ours: bs=200 171.7 (6.19/11.25), bs=256 170.9 (7.64/14.35), bs=512 184.0 (14.28/26.34),
    bs=1024 444.6 ms (27.57 alloc / 51.88 reserved -> WDDM paging). Flat pooling saves only
    ~18% latency over bs=32 (170.9 vs. 209.3 ms) at >5x reserved memory (14.35 vs. 2.79 GB),
    so bs=32 is the memory-efficient default.
  * Qwen PyTorch: bs=200 212.0 (4.39/5.23), bs=256 212.1 (4.91/6.00), bs=512 243.8, bs=1024 273.0.
    Flat cross-query batching gives Qwen no speed-up over per-query bs=200 (207.3 ms), whereas
    vLLM per-query is already 154.3 ms -> vLLM's advantage comes mainly from varlen packing and
    fused kernels, not cross-query continuous batching.
* **Matched per-GB accounting (K=200, ours bs=32 vs. vLLM batch-50).** On PyTorch allocated memory
  ours is 2.60 vs. vLLM 1.30 q/s per GB; on matched reserved/incremental footprint (PyTorch
  `max_memory_reserved` 2.79 GB vs. vLLM peak incremental total 6.57 GB) ours is 1.71 vs. 1.30
  q/s per GB (1.32x). Against Qwen PyTorch bs=32 (3.32 GB reserved, 1.22 q/s per GB) ours is
  1.40x on reserved and 1.81x on allocated memory.
