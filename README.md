# GooseRAG: a reusable path-conditioned reranker and a controlled testbed for KGQA retrieval

This repository is the resource accompanying the SIGIR 2027 Resource-track paper

> **GooseRAG: A Reusable Path-Conditioned Reranker and a Controlled Testbed for KGQA Retrieval**
> Shutong Hou — Faculty of Software Technologies, Shanxi Agricultural University

Everything below is designed so that a reader can start on a bare machine with one 24 GB GPU,
reproduce the main table in about 40 minutes, and check every significance claim from the
per-question dumps that are shipped in `results/`.

---

## 1. What is in the box

```
code/       all scripts (data prep, mining, training, evaluation, statistics, figures)
results/    every .json / .jsonl / .log produced by the runs reported in the paper
docs/       experiment ledger, full experiment summary, reproduction notes (Chinese)
paper/      LaTeX source, bibliography, figures, compiled PDF
README.md   this file
PROTOCOL.md frozen hyper-parameters and evaluation definitions
MANIFEST.md SHA-256 of every shipped result file
```

Checkpoints are **not** shipped (they are 0.6–0.8 GB each); they are regenerated in minutes by the
commands in §4. Every number in the paper can be recomputed from `results/` alone, because the
per-question dumps used for all paired tests are included. Three large intermediate files are also
not shipped because they are regenerable: the WebQSP test pool dump
(`_webqsp_test_pool_paths.json`, 43 MB, emitted by `eval_e2e.py`), the expanded GNN-RAG host pool
(`e55_host_expanded.jsonl`, 30 MB, emitted by `_e55_build_expanded_host.py`), and the per-seed
our-system dumps (`dump_e60_ours_path_s4*.json`, 41 MB each, emitted by `eval_e2e.py --dump`).

---

## 2. Requirements

| item | value |
|---|---|
| GPU | one 24 GB card (RTX 3090 / 4090 / 5090) |
| Python | 3.11 or 3.12 |
| torch | 2.5–2.8 with CUDA |
| transformers | 4.49.0 |
| flash-linear-attention (`fla`) | 0.2.1 |
| other | `numpy`, `pandas`, `networkx`, `scikit-learn`, `pyarrow` |

The RWKV-7 kernels in `fla` require **CUDA + bf16**; float32 and CPU are not supported.

```bash
pip install -r requirements.txt
export GOOSERAG_ROGQA=$PWD/data/rog_qa          # data root (see §3)
export GOOSERAG_RWKV7=$PWD/models/RWKV7-Goose-World2.8-0.1B-HF
export TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

Two optional environment switches (mathematically equivalent, default off) bound memory on a small
GPU: `GOOSERAG_GRAD_CKPT=1` enables gradient checkpointing and `GOOSERAG_GPU_FRAC=0.55` caps the
fraction of GPU memory used during listwise training. Training the 0.19B verifier needs about
7.4 GB and 220 W with these switches; the checkpoint is identical in accuracy within seed variance
(a same-seed re-run under a different memory setting moves CWQ test H@1 by +0.45, below the 0.70
across-seed standard deviation; see `results/e56_gc_equiv.json`).

---

## 3. Data

1. **RWKV-7 backbone**: `RWKV7-Goose-World2.8-0.1B-HF` (191,034,624 parameters).
2. **WebQSP / CWQ** in RoG's processed form (`{dataset}/{train,validation,test}.jsonl`, each row has
   `question`, `q_entity`, `a_entity`, `graph`): take them from the public `rmanluo/RoG` distribution
   (HuggingFace datasets `rmanluo/RoG-webqsp`, `rmanluo/RoG-cwq`) and place the jsonl files under
   `data/rog_qa/webqsp/` and `data/rog_qa/cwq/`. The released WebQSP split we use has
   2,826/246/1,628 rows (RoG's paper reports 2,848/246); we evaluate on 1,627 test questions after
   dropping the single row with no answer.
3. **MetaQA**: raw `kb.txt` + `qa_{train,dev,test}.txt` under `data/metaqa/`; convert with

```bash
python prepare_metaqa_rog.py --raw data/metaqa --out data/rog_qa/metaqa \
    --max-hops 3 --max-children 64 --max-edges 1200 --splits dev,test --stride 1
python prepare_metaqa_rog.py --raw data/metaqa --out data/rog_qa/metaqa \
    --max-hops 3 --max-children 64 --max-edges 1200 --splits train --stride 30 --dump-train
```

4. **RoG-7B** (`rmanluo/RoG`) is needed only for the portability study and the reader experiment.

All datasets keep their original licences; nothing is redistributed here.

---

## 4. Quick start: the main WebQSP table in ~40 minutes

```bash
cd code
# (1) relation head with gold paths + hard negatives        ~20 min
python build_vghn_data.py --mined mined_webqsp_train_plain.jsonl \
    --g1 ../data/g1_webqsp_train.jsonl --rels ../data/g1_webqsp_relations.json \
    --out-pos vghn_pos.jsonl --out-neg vghn_neg.jsonl --hard-frac 0.2
python train_head_vghn.py --pos vghn_pos.jsonl --neg vghn_neg.jsonl \
    --init webqsp_rwkv7_heads.pt --val-g1 ../data/g1_webqsp_val.jsonl \
    --backing rwkv7 --epochs 20 --out webqsp_rwkv7_heads_vghn.pt

# (2) path-conditioned verifier                              ~7 min
python build_path_groups.py --mined mined_webqsp_train_vghn.jsonl \
    --out path_groups_webqsp_train.jsonl --max-cand 200
python train_verifier_listwise.py --dataset webqsp --backing rwkv7 --path \
    --cands path_groups_webqsp_train.jsonl --epochs 2 --batch-groups 1 --accum 2 \
    --lr 1e-5 --max-len 128 --max-cands 64 --seed 42 \
    --out verifier_ft_webqsp_rwkv7_listwise_path_s42.pt

# (3) evaluate end-to-end once                                ~13 min
python eval_e2e.py --dataset webqsp --backing rwkv7 --split test --beam 200 \
    --topk-rel 15 --max-children 128 --max-hops 2 --ban-generic --beta 2.0 --gamma 0.5 \
    --verifier-top 200 --verifier-path \
    --heads webqsp_rwkv7_heads_vghn.pt \
    --verifier-ft verifier_ft_webqsp_rwkv7_listwise_path_s42.pt \
    --out e2e_path.json
```

`run_vghn.ps1` / `run_m4.ps1` chain these steps (Windows PowerShell); on Linux translate the
`*>>` redirections to `>> file 2>&1`. `PROTOCOL.md` lists every fixed hyper-parameter.

Expected values (see `results/` for the exact files):

| system | H@1 |
|---|---|
| plain verifier + fused score | 44.19 |
| + VGHN relation head | 47.94 |
| + path-conditioned verifier | 56.12 |
| + set-wise reranking | 57.22 |
| + backbone fine-tuning (deployed, 5 seeds) | 58.03 (n=1,627) / 58.46±0.35 (n=1,615) |

---

## 5. Reproducing each table and figure

| paper item | command(s) | expected |
|---|---|---|
| Table 1 (cumulative) | §4 above; `train_joint.py` for the last row | 44.19 / 47.94 / 56.12 / 57.22 / 58.03 |
| Table 2 (twin, WebQSP) | `run_e60_ours_seeds.ps1` (path) + `run_e62_ours_plain_seeds.ps1` (plain), seeds 42–44 | seed-mean 47.65±2.11 vs 57.10±0.28 (+9.45); same-seed paired (seed 42, n=1,627) +7.44, b/c=207/86, p=1.1e-12, CI [+5.47,+9.47] |
| Table 2 (clean residue, WebQSP 588) | evaluate E62 plain (3 seeds) and E60 path on the 588 clean test rows; `_e63_clean_subset.py` | 28.34±2.58 vs 46.49±1.16 (+18.14); per-seed paired p≤1.7e-18 (b/c 115/18, 132/21, 131/19); CI [15.1,21.2]; clean coverage 71.1% for both arms |
| Table 2 (twin, MetaQA) | `run_m4.ps1` / `run_e59_metaqa_s44.ps1` (full 14,274-question test set, seeds 42–44) | seed-mean 57.21±2.23 vs 89.06±0.60 (+31.86); paired on the 2,000-question subset +32.60, p=6.2e-142 |
| Table 2 (clean residue, MetaQA 407) | evaluate p110 plain/path checkpoints (3 seeds) on the 407 clean test rows; `_e63_clean_subset.py` | 26.45±10.65 vs 73.87±1.35 (+47.42); per-seed paired p≤3.4e-36; CI [43.4,51.5] |
| Table 3 (one pool, five rankers) | `pool_table.py`, `_p01_samepool.py` | 17.77 / 41.98 / 48.30 / 55.91 / 56.59 / 57.60±0.12 |
| Table 4 (RoG host) | `rog_plugplay.py` (n_beam 3 and 10) | 60.93 → 65.36 / 66.09; beam 10: 47.73 → 66.65 |
| Table 5 (cost) | `_breakdown.py`, `_bench_lat.py`, `_bench_plugcost.py` | 278 ms = 73 + 205; +26 / +428 ms; 2.2 GB |
| Table 6 (density) | `_dose_response.py`, `_webqsp_hop.py`, `_metaqa_hop.py` | see §5.6 of the paper |
| external rerankers | `ext_rerank.py --seed` (RWKV / BERT / T5 / trained 0.5B / zero-shot listwise), 3 seeds each | RWKV 47.65→57.10, BERT 44.09→57.57, T5 —→57.06, Qwen trained 59.80, zero-shot 9.47/7.44, ours top-100 53.29 |
| paired tests on the external rows | `_e60c_paired.py`, `_stats_pair_preds.py` | ours vs BERT −1.11 (p=0.234) and −0.61 (p=0.548); ours vs T5 +0.31 (p=0.776) |
| second host (revision) | `m0_gnnrag_host.py`, `m0_eval.py`, `m0_build_refit_groups.py`, `_e55_width_buckets.py`, `_e55_width_control.py` | host 76.23, ours zero-shot 74.32 (−1.90, p=0.037); width buckets −2.5 / −5.6 / −0.9 / −1.5 / +9.6 (p=0.0043); truncation +4.79 (p=0.039); re-fit 73.77 |
| CWQ path content (revision, 3 seeds) | `_cwq_make_groups.py`, `run_e56_cwq_seeds.ps1`, `run_e56_rescore.ps1`, `p2_rescore.py` + one beam dump, `_e56_summary.py` | plain 25.80±0.61 / full chain 28.20±0.70 (+2.40; per-seed +1.90/+2.24/+3.04) / first hop +0.50 (p=0.55) / relation domains 26.73±1.34 (gap −1.47 vs full) |
| CWQ gradient-checkpoint equivalence | `run_e56_cwq_seeds.ps1` (same seed with `GOOSERAG_GRAD_CKPT=1`), `_e56_summary.py` | 28.32 → 28.78 (+0.45, below the 0.70 across-seed std); `results/e56_gc_equiv.json` |
| reader end-to-end (revision) | `rog_reader_eval.py` (RoG-7B reader, same top-5 paths), `_e58_system_to_reader.py` | 73.77→75.55 end-to-end (p=4.2e-4); ranking layer 61.55→66.40; our retrieval 68.98 |
| lenient re-scoring | `_e53_lenient_rescore.py`, `_e53b_reader_gnn_lenient.py` | no system moves by more than 0.2 points; in-pool 78.30→78.49 |
| all pairwise tests | `_stats_pair.py --a dump_A.json --b dump_B.json`, `_e60c_paired.py` | exact McNemar + 10k bootstrap CI |

### Revision scripts (added after the first submission)

These checks are self-contained:

```bash
# Same-pool cross-encoder control.  Train on the stored path groups, evaluate on the test pool.
python ext_rerank.py train --model bert-base-uncased --groups path_groups_webqsp_train.jsonl --out bert_plain.pt --seed 42          # no path
python ext_rerank.py train --model bert-base-uncased --groups path_groups_webqsp_train.jsonl --path --out bert_path.pt --seed 42
python ext_rerank.py eval  --model bert-base-uncased --ckpt bert_path.pt --mined mined_webqsp_test_vghn.jsonl --path --out ext_bert_path_s42_test.json   # 56.55
python ext_rerank.py eval  --model bert-base-uncased --ckpt bert_path.pt --mined mined_webqsp_test_vghn.jsonl --out ext_bert_plain_s42_test.json         # 44.62
python ext_rerank.py train --model t5-base --groups path_groups_webqsp_train.jsonl --path --epochs 2 --accum 2 --max-len 128 --seed 42 --out t5_path.pt   # T5 encoder only, 110M; 57.22
python ext_rerank.py listwise --model Qwen/Qwen2.5-0.5B-Instruct --mined mined_webqsp_test_vghn.jsonl --out ext_qwen_plain_test.json   # 9.47 zero-shot
python _e60c_paired.py         # same-data, same-pool paired tests: no sub-0.2B encoder separates (p=0.234 / 0.548 / 0.776)
```

`--path` switches the prompt from `Question/Candidate` to `Question/Relation path/Candidate`; nothing
else changes, so the difference between the two runs is the path. `--accum` is only needed when the
model does not fit the batch size used for BERT. All trained rows in the paper are means over three
runs (`--seed 42/43/44`, `run_e57_ext_seeds.ps1`): RWKV paths 57.41/57.04/56.85 and plains
49.97/47.14/45.85; BERT paths 56.55/58.51/57.65 and plains 44.62/43.09/44.56; T5
57.22/57.10/56.85. Two earlier numbers should be ignored: the single-seed BERT/ours gap
(`_stats_pair_preds.py`, +1.29, p=0.19) was computed against a checkpoint trained on a different
version of the path groups, and the claim that BERT was significantly better does not survive a
same-data paired test.

```bash
# End-to-end reader check.  RoG-7B emits candidates; the two rankings pick the top-5 paths;
# the *same* RoG reader answers from those paths, so only the ranking differs.
python rog_reader_eval.py --data webqsp --n-beam 3 --topk 5 \
    --verifier-ft verifier_ft_webqsp_rwkv7_listwise_path_s42.pt --out rog_reader_full.jsonl
```

The RoG checkpoint is 13.5 GB (6.74B parameters) and needs ~14 GB of VRAM; on Windows the default
safetensors shard exceeds the page-file commit limit, so `split_safetensors.py` rewrites each shard
into ≤3.3 GB pieces and patches `model.safetensors.index.json`.

```bash
# Trained 0.5B listwise reranker (decoder, last-token pooling).  Fits 24 GB with checkpointing + chunking.
python ext_rerank.py train --model Qwen/Qwen2.5-0.5B-Instruct --groups path_groups_webqsp_train.jsonl \
    --path --epochs 2 --lr 1e-5 --max-cands 64 --max-len 160 --accum 4 --grad-ckpt --chunk 16 \
    --out ext_qwen_path_trained.pt                                                       # ~25 min
python ext_rerank.py eval --model Qwen/Qwen2.5-0.5B-Instruct --ckpt ext_qwen_path_trained.pt \
    --mined mined_webqsp_test_vghn.jsonl --path --max-len 160 --out ext_qwen_path_trained_test.json   # 59.80
```

```bash
# Second host: GNN-RAG's released ReaRev-WebQSP candidates (negative result, shipped on purpose).
python m0_gnnrag_host.py       # BFS paths + id/name map -> gnnrag_webqsp_test.jsonl
python m0_eval.py              # host 76.23 vs ours 74.32 (-1.90, p=0.037)
python _e55_width_buckets.py   # bucket the signed delta by host candidate count -> results/e55_width_buckets.json
python _e55_width_control.py   # truncate the 21+ bucket to its first five candidates -> +4.79, p=0.039
```

Inputs for the second host are all public: the `MakiAi/GNN-RAG` HF mirror (checkpoint, WebQSP
subgraphs, id tables) and `cmavro/GNN-RAG` on GitHub (`llm/results/gnn/RoG-webqsp/rearev-sbert/test.info`
holds the per-question candidates and scores; `llm/entities_names.json` maps Freebase ids to names).
Question strings in that `test.info` are WordPiece-decoded (`jam ##ai ##can`), so the ` ##` markers must
be removed before aligning with `test.json`. Re-fitting on the host's training split is also shipped
(`m0_build_refit_groups.py` + `train_verifier_listwise.py`) and gives 73.77: that split is 75% positive,
so it carries almost no ranking signal. An expansion of the host pool by breadth-first search was
tried and abandoned (it lowers host precision without recovering reranking headroom).

```bash
# CWQ: what the path must contain (twin-controlled, four arms on one pool, three seeds).
python _cwq_make_groups.py     # three renderings of the same groups: full chain / first hop / relation domains
# train each arm (~12 min each) with train_verifier_listwise.py --path --seed 42/43/44:
#   run_e56_cwq_seeds.ps1
python eval_e2e.py --dataset cwq --split test --beam 200 --topk-rel 15 --max-hops 3 --ban-generic \
    --generic-mode all --beta 2.0 --gamma 0.5 --verifier-top 200 \
    --dump _cwq_test_pool.json --out _cwq_beamonly.json
python p2_rescore.py           # plain 25.80 / hop1 26.31 / full 28.20 / type 26.73 (3-seed means)
```

The `plain` arm reproduces the released listwise checkpoint's validation accuracy exactly
(0.603112840466926), which is the check that the four arms share one recipe. Result: the full chain
is worth +2.40 on CWQ over three seeds (per-seed +1.90/+2.24/+3.04), the first hop alone recovers
only a fifth (+0.50, p=0.55), and a coarse relation-*type* summary that matched the full chain on
seed 42 (28.27 vs 28.32) does not replicate (26.73±1.34; mean gap −1.47). The earlier stronger
reading (a domain summary recovers the effect) is withdrawn.

```bash
# Clean-residue twin (E63, no retraining): evaluate the same checkpoints on the 588/407
# clean test rows (IDs in results/e63_clean_ids.json) with eval_e2e.py --dump, then
python _e63_clean_subset.py   # writes results/e63_clean_subsets.json + e63_clean_hits_*.jsonl
```

---

## 6. Evaluation definitions (why the numbers are auditable)

* **H@1** = the top-1 candidate's entity string is a member of the gold answer set. Matching is
  exact on the dataset's entity names: no lower-casing, no alias list, no fuzzy match. Multiple gold
  answers count as a hit if any one is ranked first. A lenient re-scoring (lower-casing, punctuation
  and article removal) moves no system by more than 0.2 points, so strict matching is not
  load-bearing.
* **Set-hit / H@k** apply the same rule to the first *k* items (`k` = 5/10 by default, set-hit at 100).
* **In-pool oracle** = fraction of questions whose gold answer is anywhere in the candidate pool; it
  upper-bounds H@1 and is reported separately so recall and ranking are never conflated. On WebQSP
  the gold answer is in the pool for 1,274 of 1,627 questions (78.30%); 12 pools are empty and 341
  non-empty pools lack the gold answer, so 353 questions (21.70%) are unrecoverable at the ranking
  stage by construction.
* Empty pools are counted as misses in the `n=1,627` denominator; tables that use the 1,615 questions
  with a non-empty pool say so in the caption.
* **Answer-disjoint clean residue**: `Q0 = {q : G(q) ∩ E_train = ∅}`, where `E_train` is the set of
  entities occurring in at least one training gold set (pipeline train split). Counts: WebQSP
  588/1,627, MetaQA 407/14,274 (CWQ 1,391/3,520). Clean-subset twins re-use the same checkpoints and
  pools on the filtered test rows; per-question hits are in `results/e63_clean_hits_webqsp.jsonl` and
  `results/e63_clean_hits_metaqa.jsonl`, IDs in `e63_clean_ids.json`, and the aggregate in
  `e63_clean_subsets.json`. The clean-residue twin test is `_e63_clean_subset.py`.
* **Two delta conventions**: the *seed-mean* delta is the difference of mean accuracies over seeds
  (used in the abstract and tables); the *paired* delta is the same-seed exact McNemar difference on
  identical questions (used as the significance test and always reported alongside). For WebQSP the
  twin gives +9.5 (seed-mean) and +7.4 (paired, seed 42); for MetaQA +31.9 and +32.6. On the clean
  residues the seed-mean gains are +18.1 (WebQSP, n=588) and +47.4 (MetaQA, n=407).

---

## 7. Hardware consistency

Numbers were produced on RTX 4090, 5090 and 3090 machines. Re-running three stored checkpoints on a
second architecture reproduces the reported accuracies within 0.5 points; the plain baseline on a
3090 (torch 2.5.1/CUDA 12.1) gives 44.38 vs 44.19 on the 4090 (torch 2.8.0/CUDA 12.8). Every
comparison in a table is computed within one GPU and one software stack. Latency numbers are from the
4090. Training is not bit-reproducible: a same-seed re-run under a different memory setting moves
CWQ test H@1 by +0.45, below that arm's across-seed standard deviation (0.70).

---

## 8. Negative results (shipped, not hidden)

* CWQ path conditioning, first attempt (superseded): an early comparison gave 26.31 → 25.23 for path
  vs no-path, but the two checkpoints came from different recipes, so the difference could not be
  attributed to the path. We ship the twin-controlled version instead (three seeds: +2.40, per-seed
  +1.90/+2.24/+3.04) and no longer cite the old number.
* CWQ prescription withdrawn: a relation-*type* summary matched the full chain on one seed and did
  not replicate on the other two (26.73±1.34; mean gap −1.47); the first hop alone recovers only a
  fifth of the gain (+0.50, p=0.55).
* Cross-KG zero-shot: WebQSP→MetaQA 29.2, WebQSP→CWQ 24.1.
* Hard-negative fraction 0.2→0.3 leaves validation in-pool recall unchanged (0.7796 → 0.7796).
* top-15→25 relations: −0.47 points over three seeds.
* Beam 400: −0.7; max-children 128→512: no change (refutes a recall-bound hypothesis).
* Long-context state reuse: slower and less accurate without multi-turn training (Appendix B).
* Second host (GNN-RAG ReaRev-WebQSP): zero-retrain transfer loses 1.90 points to the host's own
  in-domain score (74.32 vs 76.23, p=0.037), rank fusion adds nothing, and re-fitting on the host's
  split lowers it to 73.77. The average hides a clean split by host candidate count: −2.5 (0–2
  candidates, n=688), −5.6 (3–5, n=432), −0.9 and −1.5 (6–20), +9.6 (21+, n=146, p=0.0043);
  truncating those 146 questions to five candidates keeps +4.79 (p=0.039). The boundary is the
  host's own uncertainty, not the pool width.
* Replacing the retriever rather than reranking it is worse: our own retrieval reaches 68.98
  end-to-end through the same reader vs 73.77 for RoG retrieval and 75.55 with our verifier on top
  of RoG's pool.
* External backbones at this scale: the three sub-0.2B encoders span 0.5 points and paired tests on
  the same pool find no difference (p=0.234 / 0.548 / 0.776); a 0.5B decoder trained the same way is
  2.2 points above them. We do not claim the best reranker.
* Lenient re-scoring: no system moves by more than 0.2 points; the released gold sets already
  contain aliases, so the "metric is too strict" hypothesis is not supported.

---

## 9. Availability and licensing

Code is released under the MIT licence (see `LICENSE`). Datasets and the RWKV/RoG weights keep their
original licences and are **not** redistributed in this repository. The repository is versioned by
git; the commit history is the record of what existed at the time of release. A manifest of shipped
result files with SHA-256 hashes is in `MANIFEST.md`.

Repository: `https://github.com/Shutong-Hou/gooserag-path-reranker`

Contact: Shutong Hou, Faculty of Software Technologies, Shanxi Agricultural University, Jinzhong,
China — `praxel.cn@gmail.com`
