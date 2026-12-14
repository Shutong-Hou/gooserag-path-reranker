$ErrorActionPreference = "Continue"
$env:GOOSERAG_ROGQA = "E:\GooseRAG\data\rog_qa"
$env:TRANSFORMERS_OFFLINE = "1"
$env:HF_HUB_OFFLINE = "1"
$env:GOOSERAG_GPU_FRAC = "0.55"
$env:GOOSERAG_GRAD_CKPT = "1"
$PY = "E:\miniconda3\envs\gooserag\python.exe"
$CODE = "E:\GooseRAG\code\rog_qa_1127"
$D = "E:\GooseRAG\data\rog_qa"
$LOG = "$D\_e62_ours_plain_seeds.log"

function Log($m) { "[$(Get-Date -Format 'HH:mm:ss')] $m" | Out-File -FilePath $LOG -Append -Encoding utf8 }

Log "E62 ours plain 3-seed start"

foreach ($S in 42, 43, 44) {
    & $PY "$CODE\train_verifier_listwise.py" --dataset webqsp --backing rwkv7 `
        --cands "$D\path_groups_webqsp_train.jsonl" --epochs 2 `
        --batch-groups 1 --accum 2 --lr 1e-5 --max-len 128 --max-cands 64 --seed $S `
        --out "$D\verifier_ft_webqsp_exp_plain_s$S.pt" *>> $LOG
    Log "plain s$S train exit=$LASTEXITCODE"

    & $PY "$CODE\eval_e2e.py" --dataset webqsp --backing rwkv7 --beam 200 --topk-rel 15 `
        --max-children 128 --max-hops 2 --ban-generic `
        --head-feat-norm double --verifier-feat-norm double `
        --heads "$D\webqsp_rwkv7_heads_vghn.pt" --beta 2.0 --gamma 0.5 `
        --split test --verifier-top 200 `
        --verifier-ft "$D\verifier_ft_webqsp_exp_plain_s$S.pt" `
        --out "$D\e62_ours_plain_s$S.json" *>> $LOG
    Log "plain s$S eval exit=$LASTEXITCODE"
}

Log "E62 done"
