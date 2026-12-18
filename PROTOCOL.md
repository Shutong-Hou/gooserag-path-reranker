# Frozen protocol

This file records the evaluation protocol that was fixed before the final test runs. The main
evaluation script (`eval_e2e.py`) uses these values as defaults (dataset-dependent hops default to
2 for WebQSP/CWQ and 3 for MetaQA); every result file records the exact command that produced it in
`docs/实验台账.md` and `README.md`.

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
standard deviation; `results/e56_gc_equiv.json` records it.

## 3. Data splits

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
* No multiplicity correction is applied; the three headline comparisons are at p ≤ 8.5e-7, below a
  conservative Bonferroni threshold (3e-3) for the ~15 tests reported; set-wise reranking is weaker
  (p=0.02) and treated as supportive.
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
