# Frozen protocol

**Protocol version 1.3 (2026-12-24).** Changelog: v1.0 fixed the initial protocol (experiments
E1–E68); v1.1 is the reviewer-response revision and adds §3 empty/gold-absent definitions, the
repeat-based cost protocol (§7), the current-recipe three-seed portability protocol with legacy
checkpoint labels (§8), the updated headline threshold (p ≤ 2.6e-5), the CWQ clean residue, and the
shipped logs under `logs/`; v1.2 adds E74 (trained 0.5B latency/memory in §7) and the IR-framing /
resource-inventory revision; v1.3 adds §9 (GooseRAG-PathPools adapter and external retriever pools,
E75). Protocol values themselves are unchanged.

This file records the evaluation protocol that was fixed before the final test runs. The main
evaluation script (`eval_e2e.py`) uses these values as defaults (dataset-dependent hops default to
2 for WebQSP/CWQ and 3 for MetaQA); every result file records the exact command that produced it in
`docs/实验台账.md` and `README.md`. Training, evaluation and analysis logs for the headline,
revision and audit runs are shipped in `logs/` (51 files).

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
exploratory in `docs/实验台账.md`; they are not used as headline numbers.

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
  top-100). The paper therefore claims a modest latency edge at 16 candidates (27.8 vs. 43.6 ms),
  shared weights and no separate LLM, not an order-of-magnitude latency advantage.
* `_e74_trained_qwen_latency.py` → `results/e74_trained_qwen_latency.json`: the matched-recipe
  *trained* Qwen2.5-0.5B listwise cross-encoder (`ext_qwen_path_trained_v2.pt`, test H@1 59.62),
  scored exactly as `ext_rerank.py eval` scores it (all K candidates in one forward batch, max length
  160, bf16 autocast, including tokenisation), 50 questions, R=3, warmup 10 full passes on the same
  RTX 3090. Results: 99.96±26.25 ms/query at K=16 (peak 2.639 GB), 402.05±27.24 ms at K=64 (2.788
  GB), 1346.02±49.64 ms at K=200 (4.386 GB). At K=16 the 191M verifier (27.8 ms, 1.215 GB) is 3.6×
  faster and uses 1.22 vs. 2.64 GB; the paper reports trained and zero-shot timings side by side and
  keeps the zero-shot accuracy caveat (7.4%).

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
