$ErrorActionPreference = "Continue"
$env:GOOSERAG_ROGQA = "E:\GooseRAG\data\rog_qa"
$env:TRANSFORMERS_OFFLINE = "1"
$env:HF_HUB_OFFLINE = "1"
$env:GOOSERAG_GPU_FRAC = "0.85"
$PY = "E:\miniconda3\envs\gooserag\python.exe"
$CODE = "E:\GooseRAG\code\rog_qa_1127"
$D = "E:\GooseRAG\data\rog_qa"
$LOG = "$D\_e59_metaqa_s44.log"

function Log($m) { "[$(Get-Date -Format 'HH:mm:ss')] $m" | Out-File -FilePath $LOG -Append -Encoding utf8 }

$BASE = "--dataset metaqa --backing rwkv7 --beam 200 --topk-rel 15 --max-children 128 --max-hops 3 --beta 2.0 --gamma 0.5 --ban-generic --head-feat-norm double --verifier-feat-norm double --heads $D\metaqa_rwkv7_heads.pt"

Log "E59 MetaQA third seed start"

# plain twin, seed 44 (identical recipe to p110)
& $PY "$CODE\train_verifier_listwise.py" --dataset metaqa --backing rwkv7 `
    --cands "$D\path_groups_metaqa_train.jsonl" --epochs 1 `
    --batch-groups 1 --accum 2 --lr 1e-5 --max-len 128 --max-cands 64 --seed 44 `
    --out "$D\verifier_ft_metaqa_p110_plain_s44.pt" *>> $LOG
Log "plain s44 train exit=$LASTEXITCODE"

& $PY "$CODE\eval_e2e.py" --dataset metaqa --backing rwkv7 --beam 200 --topk-rel 15 `
    --max-children 128 --max-hops 3 --beta 2.0 --gamma 0.5 --ban-generic `
    --head-feat-norm double --verifier-feat-norm double `
    --heads "$D\metaqa_rwkv7_heads.pt" --split test --no-reach --verifier-top 200 `
    --verifier-ft "$D\verifier_ft_metaqa_p110_plain_s44.pt" `
    --out "$D\p110_metaqa_plain_full_s44.json" *>> $LOG
Log "plain s44 eval exit=$LASTEXITCODE"

# path twin, seed 44 (identical recipe to path_local)
& $PY "$CODE\train_verifier_listwise.py" --dataset metaqa --backing rwkv7 --path `
    --cands "$D\path_groups_metaqa_train.jsonl" --epochs 1 `
    --batch-groups 1 --accum 2 --lr 1e-5 --max-len 128 --max-cands 64 --seed 44 `
    --out "$D\verifier_ft_metaqa_path_local_s44.pt" *>> $LOG
Log "path s44 train exit=$LASTEXITCODE"

& $PY "$CODE\eval_e2e.py" --dataset metaqa --backing rwkv7 --beam 200 --topk-rel 15 `
    --max-children 128 --max-hops 3 --beta 2.0 --gamma 0.5 --ban-generic `
    --head-feat-norm double --verifier-feat-norm double `
    --heads "$D\metaqa_rwkv7_heads.pt" --split test --no-reach --verifier-top 200 --verifier-path `
    --verifier-ft "$D\verifier_ft_metaqa_path_local_s44.pt" `
    --out "$D\p110_metaqa_path_full_s44.json" *>> $LOG
Log "path s44 eval exit=$LASTEXITCODE"

Log "E59 done"
