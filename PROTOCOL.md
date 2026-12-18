# Frozen protocol

This file records the evaluation protocol that was fixed before the final test runs. All values are
also the defaults of `eval_e2e.py`, so a command line that omits them still follows the protocol; any
deviation appears explicitly in the commands saved next to each result file in `results/`.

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
| MetaQA verifier | 1 epoch, otherwise identical (3,807 training questions sampled with stride 30); full-test means and twin means over seeds 42/43/44 |
| CWQ verifier (four arms) | 1–2 epochs, otherwise identical; plain / first-hop / full-chain / relation-type renderings of the same groups; seeds 42/43/44 |
| external rerankers | same groups, same listwise objective, 2 epochs, lr 1e-5, 64 candidates, max length 192 (`both` BERT/T5); seeds 42/43/44; only the backbone changes |

Memory switches (mathematically equivalent, off by default): `logits_to_keep=1` in
`train_verifier_ft.py`; `GOOSERAG_GRAD_CKPT=1` (gradient checkpointing) and `GOOSERAG_GPU_FRAC`
(memory fraction cap, e.g. 0.55) in `train_verifier_listwise.py`. A same-seed re-run with
checkpointing enabled moves CWQ test H@1 by +0.45 (28.32 → 28.78), below the 0.70 across-seed
standard deviation; `results/e56_gc_equiv.json` records it.

## 3. Data splits

* WebQSP: 2,826 / 246 / 1,628 (train/val/test) in the released RoG-processed file we use; RoG's
  paper reports 2,848 / 246. Test evaluation uses **1,627** rows after dropping the single row with
  no answer. Pool diagnostics on test: 12 empty candidate pools, 1,615 non-empty, gold present in
  1,274 (78.30%, in-pool oracle), gold absent from a non-empty pool in 341 (353 questions, 21.70%,
  unrecoverable at the ranking stage by construction).
* CWQ: 3,520 test rows (3,531 in the raw split).
* MetaQA: 3,807 train questions (stride 30 across hops, to avoid only 1-hop items), 14,274 test
  questions (merged, no duplicates), plus a 2,000-question subset (stride 7) used for ablations and
  paired tests.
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
  MetaQA +31.9 and +32.6; on the clean residues the seed-mean gains are +18.1 (WebQSP, n=588)
  and +47.4 (MetaQA, n=407).
* No multiplicity correction is applied; the three headline comparisons are at p ≤ 8.5e-7, below a
  conservative Bonferroni threshold (3e-3) for the ~15 tests reported; set-wise reranking is weaker
  (p=0.02) and treated as supportive.
* Validation is used only to check feasibility (validation pools contain ≤100 candidates and rank
  pipeline parameters in the opposite direction from test), never to choose test settings.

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
