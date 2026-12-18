# GooseRAG 复现包（SIGIR 2027 投稿版）

> **公开仓库说明**：本文档是早期复现笔记（2026-11-28），其中命令与数字（如 `ext_rerank.py listwise` 子命令、外部基线旧数值、Table 1 之外的旧口径）已被 E63–E67 修订取代；**以仓库根目录 `README.md`、`PROTOCOL.md`、`paper/` 与 `docs/实验台账.md` 为准**（特别是 E64 外部基线统一 loader/目标函数后的新数字）。

> 目标：任何人在一台 24G 显存的单卡机器上，按本文档能复现论文中的所有数字。
> 所有路径以云端 `/root/autodl-tmp/GooseRAG` 为根（记为 `$ROOT`），代码在 `$ROOT/code/rog_qa`，数据在 `$ROOT/data/rog_qa`。
> 数字出处见 `实验台账.md`（E01–E62）。**公开仓库以 `paper/`、根目录 `README.md`、`PROTOCOL.md` 为准**；下表保留了部分修订前（E44 前）的数字，修订项已在表内以 E52–E68 标注。
> 论文主口径是 **"同数据孪生"**（同一训练组、同一配方、只改 prompt 是否带路径），复现时优先对齐它。

---

## 1. 环境

| 项 | 版本 |
|---|---|
| GPU | RTX 4090 24GB（单卡即可） |
| Python | 3.12.3 |
| torch | 2.8.0+cu128 |
| transformers | 4.49.0 |
| fla | 0.2.1（RWKV-7 内核，**仅支持 CUDA + bf16**） |
| sentencepiece / protobuf / accelerate | 1.x / 7.36.1 / ≥0.26 |

必须的环境变量：

```bash
export GOOSERAG_ROGQA=$ROOT/data/rog_qa          # 数据目录
export GOOSERAG_RWKV7=$ROOT/models/RWKV7-Goose-World2.8-0.1B-HF
export TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

模型：`RWKV7-Goose-World2.8-0.1B-HF`（191,034,624 参数）。对照实验另需 `gpt2`、`pythia-160m`。

---

## 2. 数据

| 数据集 | 原始 | 预处理产物 | 规模（train/val/test） |
|---|---|---|---|
| WebQSP | RoG 的 WebQSP 划分 | `$ROOT/data/rog_qa/webqsp/{train,validation,test}.jsonl`（每题带 `edges` 子图） | 2,812 / 245 / 1,628（评 1,627） |
| CWQ | RoG 的 CWQ 划分 | `$ROOT/data/rog_qa/cwq/...` | 3,520 test |
| MetaQA | vanilla MetaQA（`kb.txt` + `qa_*.txt`） | `prepare_metaqa_rog.py --max-hops 3 --max-children 64 --max-edges 1200`；train 跨跳抽样 3,807（stride 30）、test 子集 2,000（stride 7）、全量 14,274 | 3,807 / — / 14,274 |

---

## 3. 训练配方（全部单卡时长实测）

| 模型 | 命令要点 | 时长 | 产物 |
|---|---|---|---|
| VGHN 关系头 | `train_head_vghn.py`（正例=金路径，负例=高判定器分错误实体） | ~20 min | `webqsp_rwkv7_heads_vghn.pt` |
| plain 判定器 | `train_verifier_listwise.py --epochs 2 --lr 1e-5 --max-cands 64 --max-len 128 --seed 42` | ~7 min | `verifier_ft_webqsp_rwkv7_listwise_beam200_s42.pt` |
| **path 判定器（主）** | 同上 + `--path`，`--cands path_groups_webqsp_train.jsonl` | ~7 min | `verifier_ft_webqsp_rwkv7_listwise_path_s42.pt` |
| 主干端到端微调（最终系统） | `train_joint.py --epochs 3 --lr-lm 2e-6 --lr-s1 1e-4 --lr-s2 1e-3 --max-cands 64` | ~60 min | `joint_full_s4{2..6}.pt` |
| SetRank（对照） | `cache_cand_states.py` + `train_setrank.py` | ~30 min | `setrank_vp_d256_s4{2..6}.pt` |
| MetaQA path 判定器 | `train_verifier_listwise.py --dataset metaqa --path --epochs 1` | ~10 min | `verifier_ft_metaqa_path_s4{2..5}.pt` |
| **plain 孪生（WebQSP）** | `run_p18.sh`：同 `path_groups_webqsp_train.jsonl`，**去掉 `--path`**，其余逐项相同 | ~7 min/seed | `verifier_ft_webqsp_p18_plain_s4{2,3,4}.pt` |
| **plain 孪生（MetaQA）** | `run_p110.sh`：同 `path_groups_metaqa_train.jsonl`，去 `--path` | ~10 min/seed | `verifier_ft_metaqa_p110_plain_s4{2,3}.pt` |

> 孪生是最严格的口径：plain 与 path 两条支路只在 prompt 上差一行，训练组数、epoch、lr、max-cands、max-len 完全一致。
> 引导 beam：`eval_e2e.py ... --guide --guide-top 200`（每跳先用 walker 取 200 个 (实体,路径)，交判定器打分后再保留 top-beam），见 `run_p111.sh`。
> 孪生补 seed 与引导 beam 全量也在 `run_p111.sh`（A/B/C/D 四段）。

路径呈现可选四种：`--path-style {rel,short,natural,entity}`（默认 `rel`；`entity` 需 `path_groups_*_ent.jsonl`，并用 `--max-len 320`）。

---

## 4. 主结果复现（WebQSP）

```bash
cd $ROOT/code/rog_qa
BASE="--dataset webqsp --backing rwkv7 --beam 200 --topk-rel 15 --max-children 128 \
      --max-hops 2 --ban-generic --head-feat-norm double --verifier-feat-norm double \
      --heads $GOOSERAG_ROGQA/webqsp_rwkv7_heads_vghn.pt --beta 2.0 --gamma 0.5"

# (1) 最终系统 5 seed（0.5846 ± 0.0035，n=1615）
#     直接用现成 runner，参数以脚本内为准
bash $ROOT/run_joint_seeds.sh          # 训练 5 seed -> joint_full_s4{2..6}.pt
bash $ROOT/run_final.sh                # 逐 seed 评测 -> final_s*.json

# (2) 同池单变量：walker / plain / fused / path / fused(path)
python pool_table.py                    # -> pool_table_test.json（0.1777 / 0.5591 / 0.5659 …）
python _plain_on_pool.py                # -> plain 0.4167 / fused 0.4794（vghn 池）

# (3) 配对显著性（+13.93, p=2.0e-29）
python _p01_samepool.py                 # -> p01_stats_webqsp_samepool.json

# (4) MetaQA（全量 87.97 / 2k 子集 88.20，4 seed 0.8898±0.0111）
python eval_e2e.py --dataset metaqa --backing rwkv7 --beam 200 --topk-rel 15 \
  --max-children 128 --max-hops 3 --ban-generic --beta 2.0 --gamma 0.5 \
  --heads $GOOSERAG_ROGQA/metaqa_rwkv7_heads.pt --split test \
  --verifier-top 200 --verifier-path \
  --verifier-ft $GOOSERAG_ROGQA/verifier_ft_metaqa_path_s42.pt \
  --out $GOOSERAG_ROGQA/metaqa_test_full_path.json
```

---

## 5. 消融复现

| 实验 | 命令 / 脚本 | 期望结果 |
|---|---|---|
| 提示词呈现 | `run_p11.sh`（`--path-style rel/short/natural`） | 54.89 / 55.87 / 56.48 |
| 训练数据规模 | `_sub_groups.py` + `run_p13.sh` | 25/50/100% → 50.46 / 52.43 / 54.89 |
| 路径内容对照 | `run_p15.sh`（`--path-shuffle` / `--entity-mask`） | 39.52 / 42.10 vs 56.18 |
| 候选数敏感性 | `eval_e2e.py --verifier-top {25,50,100,200}` | 49.23 / 51.38 / 54.33 / 56.18 |
| 同参数量主干 | `run_p02.sh`（RWKV / GPT-2 / Pythia） | 55.50 / 48.37 / 46.28 |
| 跳数分解 | `_webqsp_hop.py`、`_metaqa_hop.py` | WebQSP 1 跳 +18.22 / 2 跳 +3.47；MetaQA +18.48/+30.43/+23.95 |
| **孪生对照（WebQSP）** | `run_p18.sh` + `_stats_pair.py --a dump_p18_plain_s43.json --b dump_p11_path_s43.json` | plain 46.75±1.38（3 seed）vs path 54.89±0.12；配对 +6.58，b/c=89/196，p=2.1e-10，CI[+4.61,+8.60] |
| **孪生对照（MetaQA 2k）** | `run_p110.sh` + `_stats_pair.py` | plain 53.75±2.60（2 seed）vs path 88.98±1.11（4 seed）；配对 +32.60，b/c=61/713，p=6.2e-142，CI[+30.3,+34.9] |
| **题级剂量-反应** | `_dose_response.py --mined ... --cache ... --tag ...` | WebQSP 1/2/3/≥4 金答案：+14.93/+1.73/+6.25/+8.16；MetaQA +39.18/+33.67/+22.47/+16.04（CWQ 的旧剂量曲线来自被混淆的配方，已从论文撤下，改用 E51 的孪生四臂） |
| **引导 beam（换回检索预算）** | `eval_e2e.py --guide --guide-top 200`（`run_p111.sh` C/D） | beam200 无增益（60.50/60.50）；beam20 全量 53.78 → 56.12（+2.33） |
| **硬件一致性（4090→5090）** | 同一 ckpt 在第二张卡重评 | path 56.18→56.30；最终 s42 58.33→58.27；MetaQA 88.20→88.55（≤0.4pt） |
| seed 稳定性 | `run_path_seeds.sh` | 0.5489 ± 0.0013（3 seed） |

---

## 6. 可插拔复现（RoG-7B 作为底座）

```bash
# (a) 用 RoG-webqsp 7B 生成候选（n_beam = 3 / 10）
#     实际参数见 run_t4b10.sh（beam10）与 T4 首次运行的日志
bash $ROOT/run_t4b10.sh

# (b) 用我们的判定器重排（冻结 / 微调两版）：见 rog_plugplay.py 与 T4 日志中的命令行
#     冻结判定器 -> rog_plugplay_full.jsonl；微调判定器 -> rog_plugplay_full_joint.jsonl
```

期望：beam 3 → 60.93 / 65.36（冻结）/ **66.09**（微调）；beam 10 → 47.73 / **66.65**。

```bash
# (c) 同池外部 reranker 对照（M1，修订轮新增）：同一个 mined test 池、同一输入模板，
#     只换主干；--path 开关即单变量（Question/Candidate vs Question/Relation path/Candidate）
python ext_rerank.py train --model bert-base-uncased --groups path_groups_webqsp_train.jsonl --out bert_plain.pt
python ext_rerank.py train --model bert-base-uncased --groups path_groups_webqsp_train.jsonl --path --out bert_path.pt
python ext_rerank.py eval  --model bert-base-uncased --ckpt bert_path.pt --mined mined_webqsp_test_vghn.jsonl --path --out ext_bert_path_test.json   # 56.55
python ext_rerank.py eval  --model bert-base-uncased --ckpt bert_path.pt --mined mined_webqsp_test_vghn.jsonl --out ext_bert_plain_test.json         # 44.62
python ext_rerank.py train --model t5-base --groups path_groups_webqsp_train.jsonl --path --epochs 2 --accum 2 --max-len 128 --out t5_path.pt   # 仅 T5 encoder（110M）→ 57.22
python ext_rerank.py listwise --model Qwen/Qwen2.5-0.5B-Instruct --mined mined_webqsp_test_vghn.jsonl --out ext_qwen_plain_test.json  # 9.47（零样本）
python _stats_pair_preds.py --a ext_bert_path_test.json --b ours_pool200.jsonl    # +1.29, p=0.19
```

```bash
# (c2) trained 0.5B LLM listwise reranker（E50）：同组同目标全参微调；24GB 显存需 --grad-ckpt --chunk 16
python ext_rerank.py train --model Qwen/Qwen2.5-0.5B-Instruct --groups path_groups_webqsp_train.jsonl \
  --path --epochs 2 --lr 1e-5 --max-cands 64 --max-len 160 --accum 4 --grad-ckpt --chunk 16 --out ext_qwen_path_trained.pt
python ext_rerank.py eval --model Qwen/Qwen2.5-0.5B-Instruct --ckpt ext_qwen_path_trained.pt \
  --mined mined_webqsp_test_vghn.jsonl --path --max-len 160 --out ext_qwen_path_trained_test.json   # 59.80
python _stats_pair_preds.py ext_bert_path_test.json.preds.jsonl ext_qwen_path_trained_test.json.preds.jsonl   # +3.26, p=2.3e-4
```
注意：decoder 主干必须在 `CrossEncoder` 里取**末个非 pad token** 池化（首 token 在 causal LM 中只能看到自己），
否则训练不收敛。

```bash
# (d) RoG reader 端到端（M2，修订轮新增）：RoG-7B 出候选 → 两种排序各取 top-5 条路径 →
#     同一个 RoG reader 作答（只换排序，不换 reader）
python rog_reader_eval.py --data webqsp --n-beam 3 --topk 5 \
  --verifier-ft verifier_ft_webqsp_rwkv7_listwise_path_s42.pt --out rog_reader_full.jsonl
```

```bash
# (e) 第二 host：GNN-RAG（E49，负结果）。需要 HF MakiAi/GNN-RAG 与 GitHub cmavro/GNN-RAG 的公开产物
python m0_gnnrag_host.py           # 建候选集：BFS 路径 + MID/名称映射 → gnnrag_webqsp_test.jsonl
python m0_eval.py                  # 零重训：宿主 76.23 / 我们 74.32（−1.90, p=0.037）
python m0_build_refit_groups.py    # 需先跑第三方的 train-split 推理得到 test.info
python train_verifier_listwise.py --dataset webqsp --cands gnnrag_train_groups.jsonl --path --epochs 2 --out verifier_ft_gnnrag_refit_s42.pt
python m0_eval.py --verifier-ft verifier_ft_gnnrag_refit_s42.pt --out m0_gnnrag_host_eval_refit.jsonl   # 73.77
```

RoG 权重 13.5 GB / 6.74B 参数，约 14 GB 显存；Windows 上单分片超出页面文件 commit 上限时，
用 `split_safetensors.py` 把每个分片重写为 ≤3.3 GB 并同步修改 `model.safetensors.index.json`。
GNN-RAG 的 `test.info` 里问题文本是 WordPiece 解码结果（含 ` ##` 续词标记），对齐 `test.json` 前必须去掉。

```bash
# (f) CWQ 路径截断 / 类型摘要（P2）：四臂孪生，同一池、同 seed，只换路径渲染
python _cwq_make_groups.py            # 生成 _cwq_groups_{full,hop1,type}.jsonl（2608 组 / 128,941 候选 / 3.47% 正例）
# 四臂训练（各约 12 分钟）
foreach ($m in "plain","full","hop1","type") {
  $extra = if ($m -eq "plain") { @() } else { @("--path") }
  python train_verifier_listwise.py --dataset cwq --split train --cands "_cwq_groups_$(if($m -eq 'plain'){'full'}else{$m}).jsonl" `
    @extra --epochs 2 --batch-groups 2 --accum 2 --lr 1e-5 --max-len 160 --seed 42 --out "verifier_ft_cwq_p2_$m.pt"
}
# 一次 beam-only dump（含每题 200 候选的关系路径），四臂共用
python eval_e2e.py --dataset cwq --split test --beam 200 --topk-rel 15 --max-hops 3 --ban-generic `
  --generic-mode all --beta 2.0 --gamma 0.5 --verifier-top 200 --dump _cwq_test_pool.json --out _cwq_beamonly.json
python p2_rescore.py                  # plain 26.42 / hop1 26.90 / full 28.32 / type 28.27
```

预期：full − plain = +1.90（p=1.4e-3）；type − full = −0.06（p=0.96）；hop1 只得一半（+0.48）。
校准点：`plain` 的 val_acc 应为 **0.603112840466926**（与已发布 stride4k ckpt 逐位一致）。

---

## 7. 成本测量

```bash
python _breakdown.py  --dataset webqsp --split test --limit 200 \
  --heads $GOOSERAG_ROGQA/webqsp_rwkv7_heads_vghn.pt \
  --verifier-ft $GOOSERAG_ROGQA/verifier_ft_webqsp_rwkv7_listwise_path_s42.pt \
  --out p04_breakdown.json          # beam 73.3ms + 打分 204.6ms = 277.9ms/题
python _bench_lat.py                # K=16/32/200 在 bs=1 与 bs=32 下的打分耗时
```

期望：K=16 → 26.0 ms（bs=32）/ 428.1 ms（bs=1）；K=200 → 163.9 / 3824.2 ms。

---

## 8. 图

```bash
python make_figures.py   # 输出到 figs/：fig1 Pareto、fig2 同池、fig3 可插拔、
                          # fig4 beam、fig5 MetaQA、fig6 正例密度、fig7 路径长度
```

`make_figures.py` 中的数字为该脚本内置常量，来源见第 4–5 节的 json。

---

## 9. 产物清单（判定性文件）

| 文件 | 说明 |
|---|---|
| `webqsp_rwkv7_heads_vghn.pt` | VGHN 关系头（最终） |
| `verifier_ft_webqsp_rwkv7_listwise_path_s42.pt` | path 判定器（冻结版，主消融用） |
| `joint_full_s4{2..6}.pt` | 主干端到端微调 5 seed（**最终系统**） |
| `verifier_ft_webqsp_joint_s42.pt` | 导出的可插拔判定器 |
| `verifier_ft_metaqa_path_s4{2..5}.pt` | MetaQA path 判定器（4 seed） |
| `setrank_vp_d256_s4{2..6}.pt` | SetRank 5 seed（对照） |
| `path_groups_webqsp_train.jsonl` / `_ent.jsonl` | 训练组（关系链 / 含实体链） |
| `mined_webqsp_{train,validation,test}_vghn.jsonl` | 候选池（含 walker/plain 分与路径） |
| `setrank_cache_vp_test.pt` | 同池显著性缓存（含 path 分） |
| `p110_metaqa_{plain,path}_full_s4{2,3}.json` | MetaQA 全量孪生（M4，4 次评测） |
| `ext_{bert,t5,qwen}_*_test.json` | 同池外部 reranker（M1） |
| `ours_pool{100,200}.jsonl` | 我们判定器在同池上的逐题预测（M1 配对检验输入） |
| `rog_reader_full.jsonl` + `.summary.json` | RoG reader 端到端逐题结果（M2） |
| `ext_qwen_path_trained.pt` | trained 0.5B LLM listwise reranker（E50） |
| `gnnrag_webqsp_test.jsonl` | 第二 host 候选集（GNN-RAG 候选 + BFS 路径 + MID）（E49） |
| `m0_gnnrag_host_eval{,_refit}.jsonl` | 第二 host 逐候选分数与排序结果（零重训 / re-fit） |
| `verifier_ft_gnnrag_refit_s42.pt` | 在宿主 train 上 re-fit 的判定器（E49 对照） |
| `gnnrag_train_groups.jsonl` | re-fit 训练组（2,703 组，正例密度 75%） |
| `_cwq_groups_{full,hop1,type}.jsonl` | CWQ 三档路径渲染训练组（E51） |
| `verifier_ft_cwq_p2_{plain,full,hop1,type}.pt` | CWQ 四臂孪生判定器（E51） |
| `_cwq_test_pool.json` | CWQ test 候选池（100MB，含每题 200 候选的关系路径） |
| `p2_cwq_truncation.json` | 四臂 H@1 与逐对 McNemar（含协议元数据） |

---

## 10. 预期数字对照（一键核对）

| 指标 | 期望 | 结果文件 |
|---|---|---|
| WebQSP 最终系统 H@1 | 58.03（全量）/ 58.46±0.35（n=1615, 5 seed） | `final_s*.json` |
| WebQSP 同池 path − plain | +13.93（p=2.0e-29） | `p01_stats_webqsp_samepool.json` |
| MetaQA path（全量） | 87.97 | `metaqa_test_full_path.json` |
| MetaQA 4 seed | 0.8898 ± 0.0111 | `metaqa_test_s2000_path_s4*.json` |
| 可插拔 beam3 | 66.09（+5.16, p=8.5e-7） | `rog_plugplay_full_joint.jsonl` |
| 可插拔 beam10 | 66.65（+18.92） | `rog_plugplay_full_joint_b10.jsonl` |
| 插入成本 | 26.0 ms（批量）/ 428.1 ms（串行） | `p04_latency.json` |
| SW 全系统延迟 | 277.9 ms/题（beam 73 + 打分 205） | `p04_breakdown.json` |
| 呈现消融 | 54.89 / 55.87 / 56.48 | `p11_{rel,short,natural}.json` |
| 数据规模 | 50.46 / 52.43 / 54.89 | `p13_f{0.25,0.50}.json` |
| 路径内容 | 39.52 / 42.10 | `p15_{pathshuffle,entitymask}.json` |
| 候选数曲线 | 49.23 / 51.38 / 54.33 / 56.18 | `p05b_vt*.json` |
| 主干对照 | 55.50 / 48.37 / 46.28 | `p02_*.json` |
| 跳数分解 | WebQSP 88.01/57.10；MetaQA 89.00/100.0/87.39 | `p16_webqsp_hop.json`、`p14_metaqa_hop.json` |
| 孪生 WebQSP | plain 46.75±1.38 / path 54.89±0.12（+8.14 均值；配对 +6.58, p=2.1e-10） | `p18_plain_s4{2,3,4}.json`、`p19_stats_twin.json` |
| 孪生 MetaQA（2k 子集） | plain 53.75±2.60 / path 88.98±1.11（+35.2 均值；配对 +32.6, p=6.2e-142） | `p110_metaqa_plain_s4{2,3}.json`、`p110_stats_metaqa_twin.json` |
| 孪生 MetaQA（全量 14,274，3 seed，E59） | plain 57.20±2.23 / path 89.06±0.60（**+31.86**） | `p110_metaqa_{plain,path}_full_s4{2,3,4}.json` |
| 外部 reranker（同池 n=1627，3 seed 均值，E57/E60/E62） | RWKV 47.65→57.10；BERT 44.09→57.57；T5 —→57.06；trained Qwen 59.80；Qwen 零样本 9.47/7.44；ours top-100 53.29 | `ext_bert_{plain,path}_s4{2,3,4}_test.json`、`ext_t5_path_s4{2,3,4}_test.json`、`ext_qwen_*_test.json`、`e60_ours_path_s4{2,3,4}.json`、`e62_ours_plain_s4{2,3,4}.json` |
| 我们 vs BERT-path / T5-path / trained-Qwen（同数据配对，E60c） | −1.11（p=0.234）/ +0.31（p=0.776）/ −2.70（p≈3e-4，单次 Qwen） | `e60c` 输出（`_e60c_paired.py`） |
| 跨主干容量序列 | 57.10 / 57.57 / 57.06 / 59.80（RWKV/BERT/T5/trained-Qwen，3 seed） | 同上 |
| 第二 host（GNN-RAG，E49 + E55） | 宿主 76.23；我们零重训 74.32（−1.90, p=0.037）；re-fit 73.77；按宿主候选数分桶 −2.47 / −5.56 / −0.87 / −1.50 / **+9.59**（≥21，p=0.0043）；截断控制 +4.79（p=0.039） | `m0_gnnrag_host_eval{,_refit}.jsonl`、`e55_width_buckets.json`、`e55_width_control.json` |
| RoG reader 端到端（E48 + E58） | 73.77 → 75.55（+1.78, p=4.2e-4）；排序层 61.55 → 66.40；自家检索 68.98（负结果） | `rog_reader_full.jsonl`、`e58_system_to_reader.jsonl`、`e58_our_pool_e2e.json` |
| 路径效应跨主干 | BERT +13.48（3 seed）、RWKV +9.45（3 seed）、T5 仅 path | `e57_summary` / `e60` / `e62` |
| 宽松指标重打分（E53） | 所有系统提升 ≤0.2（in-pool 78.30→78.49） | `e53_lenient_rescore.json` |
| 硬件口径校准 | plain 固定 ckpt 44.19→44.38；整链重训 54.89→56.42 | `_local_plain_full.json`、`p11_rel_local.json` |
| 引导 beam（全量） | beam20 53.78 → 56.12（+2.33）；beam200 60.50 → 60.50 | `p17c_b20_base_full.json`、`p17c_b20_guide_full.json` |
| 剂量-反应 | 见 §5 表（三数据集四档） | `dose_*.json`（`_dose_response.py` 输出） |
| CWQ 四臂孪生（E51 单 seed → E56 三 seed 复现） | plain 25.80±0.61 / hop1 26.31±0.82 / full 28.20±0.70（+2.40；per-seed +1.90/+2.24/+3.04）/ type 26.73±1.34（gap −1.47，处方撤回） | `e56_cwq_3seed.json`、`e56_cwq_3seed_hits.jsonl` |
| 梯度检查点等价性（E56b） | 同 seed full 28.32→28.78（+0.45 < 跨 seed std 0.70） | `e56_gc_equiv.json` |
| 硬件一致性 | path 56.18→56.30；s42 58.33→58.27；MetaQA 88.20→88.55 | 各 ckpt 重评日志 |

---

## 11. 已知差异与注意事项

1. 主 checkpoint（`verifier_ft_webqsp_rwkv7_listwise_path_s42.pt`，2 epoch）为 0.5618；`run_p11.sh` 的同配方复跑为 0.5489，差异来自未记录的 `max-len`/`max-cands`——两者不可混用，消融只在同一配方内比较。
2. 成本存在两套口径（按题批量 / 逐候选串行），论文同时给出，勿只引一个。
3. MetaQA 的 vanilla 版本没有分跳文件，跳数由子图 BFS 得到，论文已注明。
4. 所有 test 数字均为预注册协议下**单次评测**；seed 方差单独报告（§3 表）。
