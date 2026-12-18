# GooseRAG: a reusable path-conditioned reranker and a controlled testbed for KGQA retrieval

This repository is the resource accompanying the SIGIR 2027 Resource-track paper

> **GooseRAG: A Reusable Path-Conditioned Reranker and a Controlled Testbed for KGQA Retrieval**
> Shutong Hou — Faculty of Software Technologies, Shanxi Agricultural University

Everything below is designed so that a reader can start on a bare machine with one 24 GB GPU,
reproduce the main twin table (Table 1) with the commands in §4, and check every significance
claim from the per-question hit files that are shipped in `results/`.

---

## 1. What is in the box

```
code/       all scripts (data prep, mining, training, evaluation, statistics, figures)
data/       shipped small/intermediate inputs for the quick start and other tables
results/    every .json / .jsonl / .log produced by the runs reported in the paper
docs/       experiment ledger, full experiment summary, reproduction notes (Chinese)
paper/      LaTeX source, bibliography, figures, compiled PDF
README.md   this file
PROTOCOL.md frozen hyper-parameters and evaluation definitions
MANIFEST.md SHA-256 of every shipped result file
```

Verifier/fine-tuned checkpoints are **not** shipped (they are 0.6–0.8 GB each); they are
regenerated in minutes by the commands in §4 and the run scripts. Small initial relation heads
(<3 MB each) and the mined WebQSP intermediates are shipped in `data/`. Compact per-question hit
files backing every paired significance claim are included in `results/` (`e60_ours_path_hits_s4*.jsonl`,
`e62_ours_plain_hits_s42.jsonl`, `e63_clean_hits_*.jsonl`, `ext_*_test.json.preds.jsonl`,
`m0_gnnrag_host_eval.jsonl`, `e58_system_to_reader.jsonl`, `rog_plugplay_full_joint{,_b10}.jsonl`,
`e56_cwq_3seed_hits.jsonl` + `e56_cwq_test_ids.json`, `e66_ours_top100_preds.jsonl`), so paired
tests can be recomputed without a GPU. Three large
intermediate files are not shipped because they are regenerable: the
WebQSP test pool dump (`_webqsp_test_pool_paths.json`, 43 MB, emitted by `eval_e2e.py`), the
expanded GNN-RAG host pool (`e55_host_expanded.jsonl`, 30 MB, emitted by
`_e55_build_expanded_host.py`), and the per-seed our-system full candidate dumps
(`dump_e60_ours_path_s4*.json`, 41 MB each, emitted by `eval_e2e.py --dump`).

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
   2,826/246/1,628 rows (RoG's paper reports 2,848/246); we evaluate on 1,627 test questions. The
   excluded row is `WebQTest-521`, whose topic entity `g.125_cxx77` has no outgoing edge in its
   two-edge stored subgraph (the row has an answer, `Ted Bracewell`; it is not an empty-answer row).
   CWQ uses 3,520 of 3,531 raw test rows; the 11 skipped rows have a topic entity with no outgoing
   edge in the stored subgraph. A sensitivity check excluding the 5 normalized CWQ test questions
   that also occur in the raw CWQ train split moves every E56 arm by ≤0.03 points.
3. **MetaQA**: raw `kb.txt` + `qa_{train,dev,test}.txt` under `data/metaqa/`; convert with

```bash
python prepare_metaqa_rog.py --raw data/metaqa --out data/rog_qa/metaqa \
    --max-hops 3 --max-children 64 --max-edges 1200 --splits dev,test --stride 1
python prepare_metaqa_rog.py --raw data/metaqa --out data/rog_qa/metaqa \
    --max-hops 3 --max-children 64 --max-edges 1200 --splits train --stride 30 --dump-train
```

4. **RoG-7B** (`rmanluo/RoG`) is needed only for the portability study and the reader experiment.

Shipped `data/` inputs (so the quick start does not need a mining pass): `g1_webqsp_train.jsonl`,
`g1_webqsp_val.jsonl`, `g1_webqsp_test.jsonl`, `g1_webqsp_relations.json`, the initial relation heads
(`webqsp_rwkv7_heads.pt`, `metaqa_rwkv7_heads.pt`, `cwq_rwkv7_heads.pt`; <3 MB each),
`mined_webqsp_train_plain.jsonl.gz`, `mined_webqsp_train_vghn.jsonl.gz`,
`mined_webqsp_test_vghn.jsonl.gz` (gzipped; decompress before use — 190 MB raw, 22 MB gzipped),
and the three CWQ path-rendering group files (`_cwq_groups_{full,hop1,type}.jsonl`; the four arms
train on `full` without `--path` for plain and with `--path` for full-chain, plus `hop1` and `type`).
Place them next to `code/` (or point `GOOSERAG_ROGQA`/relative paths to them as in the commands below).

All datasets keep their original licences; nothing is redistributed here. Note on internal files:
`g1_webqsp_{train,val,test}.jsonl` are 90/10-style partitions of WebQSP *train* questions used for
relation-head early stopping, not benchmark validation/test; their union has 0 benchmark
validation/test questions. `g1_cwq_train.jsonl` contains 3 questions shared with CWQ test (the raw
CWQ split itself has 5 train/test-shared questions); the verifier training groups for E56 contain
0 test questions and a sensitivity excluding the 5 shared questions changes every E56 arm by
≤0.03 points. `g1_val`/`g1_test` for MetaQA are the released dev/test splits and are used as the
standard validation input for the MetaQA relation head.

---

## 4. Quick start: the Table 1 WebQSP twin on a single GPU

```bash
cd code
for f in ../data/mined_webqsp_*.jsonl.gz; do gunzip -k "$f"; done   # writes .jsonl next to .gz
# (1) relation head with gold paths + hard negatives        ~20 min
python build_vghn_data.py --mined ../data/mined_webqsp_train_plain.jsonl \
    --g1 ../data/g1_webqsp_train.jsonl --rels ../data/g1_webqsp_relations.json \
    --out-pos vghn_pos.jsonl --out-neg vghn_neg.jsonl --hard-frac 0.2
python train_head_vghn.py --pos vghn_pos.jsonl --neg vghn_neg.jsonl \
    --init ../data/webqsp_rwkv7_heads.pt --val-g1 ../data/g1_webqsp_val.jsonl \
    --backing rwkv7 --epochs 20 --out webqsp_rwkv7_heads_vghn.pt

# (2) path-conditioned twin and its plain control             ~15 min each
python build_path_groups.py --mined ../data/mined_webqsp_train_vghn.jsonl \
    --out path_groups_webqsp_train.jsonl --max-cand 200
python train_verifier_listwise.py --dataset webqsp --backing rwkv7 --path \
    --cands path_groups_webqsp_train.jsonl --epochs 2 --batch-groups 1 --accum 2 \
    --lr 1e-5 --max-len 128 --max-cands 64 --seed 42 \
    --out verifier_ft_webqsp_exp_path_s42.pt
python train_verifier_listwise.py --dataset webqsp --backing rwkv7 \
    --cands path_groups_webqsp_train.jsonl --epochs 2 --batch-groups 1 --accum 2 \
    --lr 1e-5 --max-len 128 --max-cands 64 --seed 42 \
    --out verifier_ft_webqsp_exp_plain_s42.pt

# (3) evaluate end-to-end once each                            ~4 min each on a free GPU
python eval_e2e.py --dataset webqsp --backing rwkv7 --split test --beam 200 \
    --topk-rel 15 --max-children 128 --max-hops 2 --ban-generic --beta 2.0 --gamma 0.5 \
    --verifier-top 200 --verifier-path \
    --heads webqsp_rwkv7_heads_vghn.pt \
    --verifier-ft verifier_ft_webqsp_exp_path_s42.pt \
    --out e60_ours_path_s42.json
python eval_e2e.py --dataset webqsp --backing rwkv7 --split test --beam 200 \
    --topk-rel 15 --max-children 128 --max-hops 2 --ban-generic --beta 2.0 --gamma 0.5 \
    --verifier-top 200 \
    --heads webqsp_rwkv7_heads_vghn.pt \
    --verifier-ft verifier_ft_webqsp_exp_plain_s42.pt \
    --out e62_ours_plain_s42.json
```

`run_e60_ours_seeds.ps1` / `run_e62_ours_plain_seeds.ps1` chain three seeds; on Linux translate the
`*>>` redirections to `>> file 2>&1`. `PROTOCOL.md` lists every fixed hyper-parameter and the exact
training/evaluation recipe. The current 3-seed twin values (current 2,218-group loader) are
`47.65 ± 2.11` (plain) vs `57.10 ± 0.28` (path); seed 42 gives 49.97 vs 57.41 (`+7.44` same-seed
paired, `b/c=207/86`, `p=1.1e-12`). The quick-start above reproduces the current twin table.
The earlier cumulative development chain (44.19 / 47.94 / 56.12 / 57.22 / 58.03) is not a table in
the Resource paper: it mixed single legacy runs with a five-seed fine-tuned row, and its files are
kept only as legacy records (`e2e_plain_base.json`; `budget_webqsp_test_vghn.jsonl.summary.json`,
`hits1_at[200]`; `pace_pathfull.jsonl`, where `base_hit` is 913/1,627 and `hit` (SetRank s42) is
931/1,627; the fifth row's five-seed mean 0.5846 ± 0.0035 on the 1,615 non-empty-pool questions is
recorded in `docs/实验台账.md` E22).

---

## 5. Reproducing each table and figure

| paper item | command(s) | expected |
|---|---|---|
| Table 1 (twin, WebQSP) | `run_e60_ours_seeds.ps1` (path) + `run_e62_ours_plain_seeds.ps1` (plain), seeds 42–44 | seed-mean 47.65±2.11 vs 57.10±0.28 (+9.45); same-seed paired (seed 42, n=1,627) +7.44, b/c=207/86, p=1.1e-12, CI [+5.47,+9.47] |
| Table 1 (clean residue, WebQSP 588) | evaluate E62 plain (3 seeds) and E60 path on the 588 clean test rows; `_e63_clean_subset.py` | 28.34±2.58 vs 46.49±1.16 (+18.14); per-seed paired p≤1.7e-18 (b/c 115/18, 132/21, 131/19); CI [15.1,21.2]; clean coverage 71.1% for both arms |
| Table 1 (twin, MetaQA) | `run_m4.ps1` / `run_e59_metaqa_s44.ps1` (full 14,274-question test set, seeds 42–44) | seed-mean 57.21±2.23 vs 89.06±0.60 (+31.85) |
| Table 1 (clean residue, MetaQA 407) | evaluate p110 plain/path checkpoints (3 seeds) on the 407 clean test rows; `_e63_clean_subset.py` | 26.45±10.65 vs 73.87±1.35 (+47.42); per-seed paired p≤3.4e-36; CI [43.4,51.5] |
| Table 2 (one pool, six ranking functions) | `pool_table.py`, `_p01_samepool.py` | 17.77 / 41.98 / 48.30 / 55.91 / 56.59 / 57.60±0.12 |
| Table 4 (RoG host) | `rog_plugplay.py` (n_beam 3 and 10) | 60.93 → 65.36 / 66.09; beam 10: 47.73 → 66.65 |
| §5.6 cost (prose) | `_breakdown.py`, `_bench_lat.py`, `_bench_plugcost.py` | 278 ms = 73 + 205; +26 / +428 ms; 1.8 GB standalone, 2.2 GB shared, 3.0 GB separate |
| §5.6 density (prose) | `_dose_response.py`, `_webqsp_hop.py`, `_metaqa_hop.py` | see §5.6 of the paper |
| Table 3 (external rerankers) | `ext_rerank.py --seed` with the matched loader/objective (RWKV / BERT / T5 / trained Qwen / zero-shot listwise); `run_e64_ext_rerun.ps1`, 3 seeds 42–44 for encoders | RWKV 47.65→57.10, BERT 43.93→54.33, T5 —→52.06, Qwen trained 59.62 (one run, seed 42), zero-shot 9.47/7.44, ours top-100 54.72±0.44 |
| paired tests on the external rows | `_e64_ext_summary.py` | BERT path−plain +9.16/+10.57/+11.49 (p≤2.6e-14); ours−BERT +4.00/+2.95/+1.35 (p=1.9e-5/7.5e-4/0.14); ours−T5 +6.64/+5.47/+3.01 (p≤1.1e-3) |
| second host (revision) | `m0_gnnrag_host.py`, `m0_eval.py --verifier-ft verifier_ft_webqsp_exp_path_s42.pt`, `_m0_fusion.py`, `m0_build_refit_groups.py`, `_e55_bucket_table.py`, `_e55_width_control.py` | host 76.23, ours zero-shot 74.45 (−1.78, p=0.048), rank fusion 76.60 (+0.37, p=0.55); width buckets −3.05 / −3.70 / +0.87 / −3.76 / +7.53 (p=0.027); truncation k=5 +6.16 (p=0.012); re-fit 73.77 |
| top-100 pool, our verifier (E66) | `_e66_top100_from_dumps.py` | 3-seed mean 54.72±0.44 (55.19/54.33/54.64), vs zero-shot Qwen 9.47/7.44 |
| CWQ path content (revision, 3 seeds) | `_cwq_make_groups.py`, `run_e56_cwq_seeds.ps1`, `run_e56_rescore.ps1`, `p2_rescore.py` + one beam dump, `_e56_summary.py` | plain 25.80±0.61 / full chain 28.20±0.70 (+2.40; per-seed +1.90/+2.24/+3.04) / first hop +0.50 (p=0.55) / relation domains 26.73±1.34 (gap −1.47 vs full) |
| CWQ gradient-checkpoint equivalence | `run_e56_cwq_seeds.ps1` (same seed with `GOOSERAG_GRAD_CKPT=1`), `_e56_summary.py` | 28.32 → 28.78 (+0.45, below the 0.70 across-seed std); `results/e56_gc_equiv.json` |
| reader end-to-end (revision) | `rog_reader_eval.py` (RoG-7B reader, same top-5 paths), `_e58_system_to_reader.py`, `_e65_reader_recheck.py` | n=1,627: normalized containment 73.82→75.60 (p=4.2e-4, b/c=47/18), strict line-exact 72.96→74.62 (p=1.3e-3, b/c=47/20); our retrieval 69.02 containment / 66.93 strict |
| lenient re-scoring | `_e53_lenient_rescore.py`, `_e53b_reader_gnn_lenient.py` | no system moves by more than 0.2 points; in-pool 78.30→78.49 |
| all pairwise tests | `_stats_pair.py --a dump_A.json --b dump_B.json`, `_e60c_paired.py` | exact McNemar + 10k bootstrap CI |

### Revision scripts (added after the first submission)

These checks are self-contained:

```bash
# Same-pool cross-encoder control.  Train on the stored path groups, evaluate on the test pool.
# Matched loader/objective protocol (identical to train_verifier_listwise.py):
#   same 2,218 groups, positives kept + seeded negatives to 64, same 90/10 hash split
#   (1,979/239) and validation-based epoch choice, same set-mass listwise loss
#   logsumexp(all) - logsumexp(positives), --epochs 2 --accum 2 --max-len 128 --seed 42/43/44
python ext_rerank.py train --model bert-base-uncased --groups path_groups_webqsp_train.jsonl \
    --epochs 2 --accum 2 --max-cands 64 --max-len 128 --seed 42 --out ext_bert_plain_s42.pt
python ext_rerank.py train --model bert-base-uncased --groups path_groups_webqsp_train.jsonl --path \
    --epochs 2 --accum 2 --max-cands 64 --max-len 128 --seed 42 --out ext_bert_path_s42.pt
python ext_rerank.py eval  --model bert-base-uncased --ckpt ext_bert_path_s42.pt \
    --mined ../data/mined_webqsp_test_vghn.jsonl --path --max-len 160 --out ext_bert_path_s42_test.json
python ext_rerank.py eval  --model bert-base-uncased --ckpt ext_bert_plain_s42.pt \
    --mined ../data/mined_webqsp_test_vghn.jsonl --max-len 160 --out ext_bert_plain_s42_test.json
python ext_rerank.py train --model t5-base --groups path_groups_webqsp_train.jsonl --path \
    --epochs 2 --accum 2 --max-cands 64 --max-len 128 --seed 42 --out ext_t5_path_s42.pt
python ext_rerank.py llm --model Qwen/Qwen2.5-0.5B-Instruct --mined ../data/mined_webqsp_test_vghn.jsonl \
    --path --max-pool 100 --out ext_qwen_path_test.json   # 7.44 zero-shot (plain 9.47)
python _e64_ext_summary.py     # 3-seed means + same-seed paired tests vs our path verifier
```

`--path` switches the prompt from `Question/Candidate` to `Question/Relation path/Candidate`; nothing
else changes, so the difference between the two runs is the path. `run_e64_ext_rerun.ps1` runs all
three seeds for BERT plain/path and T5 path. All trained encoder rows in the paper are means over
three runs (`--seed 42/43/44`): RWKV paths 57.41/57.04/56.85 and plains 49.97/47.14/45.85; BERT
paths 53.41/54.09/55.50 and plains 44.25/43.52/44.01; T5 50.77/51.57/53.84. Earlier external numbers
(E47/E57/E60c: BERT 56.55/58.51/57.65, plain 44.62/43.09/44.56, T5 57.22/57.10/56.85, and the
"three encoders are statistically indistinguishable" claim) came from a loader that truncated each
group to its first 64 walker-ranked candidates and a per-positive mean loss, i.e. a different
objective from our verifier; E64 replaced them with the matched recipe above (old files are archived
in `results/legacy_ext/`). The per-seed paired results in `results/e64_ext_3seed.json` supersede
`_e60c_paired.py` / `_stats_pair_preds.py`.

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
# Matched loader/objective (same 2,218 groups -> 1,979/239 split, set-mass loss, best epoch), seed 42,
# single run: 59.62 on the same pool.
python ext_rerank.py train --model Qwen/Qwen2.5-0.5B-Instruct --groups path_groups_webqsp_train.jsonl \
    --path --epochs 2 --lr 1e-5 --max-cands 64 --max-len 160 --accum 4 --grad-ckpt --chunk 16 \
    --seed 42 --out ext_qwen_path_trained_v2.pt
python ext_rerank.py eval --model Qwen/Qwen2.5-0.5B-Instruct --ckpt ext_qwen_path_trained_v2.pt \
    --mined mined_webqsp_test_vghn.jsonl --path --max-len 160 --out ext_qwen_path_trained_v2_test.json   # 59.62
```

```bash
# Second host: GNN-RAG's released ReaRev-WebQSP candidates (negative result, shipped on purpose).
python m0_gnnrag_host.py       # BFS paths + id/name map -> gnnrag_webqsp_test.jsonl
python m0_eval.py --verifier-ft verifier_ft_webqsp_exp_path_s42.pt   # host 76.23 vs ours 74.45 (-1.78, p=0.048)
python _e55_bucket_table.py    # bucket the signed delta by host candidate count -> results/e55_width_buckets.json
python _e55_width_control.py   # truncate the 21+ bucket to its first five candidates -> +6.16, p=0.012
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
  twin gives +9.5 (seed-mean) and +7.4 (paired, seed 42); for MetaQA the seed-mean is +31.9 and the
  paired test is on the 407-question clean residue (per-seed p≤3.4e-36). On the clean residues the
  seed-mean gains are +18.1 (WebQSP, n=588) and +47.4 (MetaQA, n=407).
* **Reader-level metric**: RoG reader answers are free-form text. The paper's reader rows use RoG's
  normalized containment check (lower-case, punctuation stripped, gold contained in the answer or a
  comma/semicolon/newline token) and additionally report strict line-exact matching; see
  `results/e65_reader_metrics.json` (n=1,627 canonical test rows and n=1,628 RoG rows).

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
* top-15→25 relations with the set-wise reranker: −0.47 points (57.13 over three seeds vs 57.60±0.12 over five).
* Beam 400: −0.7; max-children 128→512: no change (refutes a recall-bound hypothesis).
* Long-context state reuse: slower and less accurate without multi-turn training (see the ledger for the 30-question pilot).
* Second host (GNN-RAG ReaRev-WebQSP): zero-retrain transfer loses 1.78 points to the host's own
  in-domain score (74.45 vs 76.23, p=0.048) with the current path checkpoint, rank fusion is
  statistically indistinguishable from the host (76.60, +0.37, p=0.55), and re-fitting on the
  host's split lowers it to 73.77. The average hides a clean split
  by host candidate count: −3.05 (0–2 candidates, n=688), −3.70 (3–5, n=432), +0.87 (6–10),
  −3.76 (11–20), +7.53 (21+, n=146, p=0.027); truncating those 146 questions to five candidates
  keeps +6.16 (p=0.012). The boundary is the host's own uncertainty, not the pool width.
* Replacing the retriever rather than reranking it is worse: our own retrieval reaches 69.02
  end-to-end through the same reader (n=1,627, normalized containment; 66.93 strict line-exact) vs
  73.82 for RoG retrieval and 75.60 with our verifier on top of RoG's pool.
* External backbones with the matched recipe (E64): BERT-base gains +10.4 from the path (53.41/
  54.09/55.50 vs 44.25/43.52/44.01; same-seed paired p≤2.6e-14), our RWKV +9.5; our 191M verifier
  leads BERT (54.33±1.07) and T5 (52.06±1.59) by +2.77 and +5.04 mean points, with same-seed paired
  ours−BERT +4.00/+2.95/+1.35 (p=1.9e-5/7.5e-4/0.14) and ours−T5 +6.64/+5.47/+3.01 (p≤1.1e-3).
  A 0.5B decoder trained the same way reaches 59.62 (one run, seed 42; paired vs our seed 42:
  +2.21, p=0.0089). The earlier "three encoders statistically
  indistinguishable" result (E57/E60c) used a different loader and per-positive mean loss for the
  external models and is withdrawn. We do not claim the best reranker.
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
