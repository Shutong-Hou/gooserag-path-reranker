$ErrorActionPreference = "Continue"
$env:GOOSERAG_ROGQA = "E:\GooseRAG\data\rog_qa"
$env:TRANSFORMERS_OFFLINE = "1"
$env:HF_HUB_OFFLINE = "1"
$PY = "E:\miniconda3\envs\gooserag\python.exe"
$CODE = "E:\GooseRAG\code\rog_qa_1127"
$D = "E:\GooseRAG\data\rog_qa"
$LOG = "$D\_e60b_dump.log"

function Log($m) { "[$(Get-Date -Format 'HH:mm:ss')] $m" | Out-File -FilePath $LOG -Append -Encoding utf8 }

Log "E60b dump start"
foreach ($S in 42, 43, 44) {
    & $PY "$CODE\eval_e2e.py" --dataset webqsp --backing rwkv7 --beam 200 --topk-rel 15 `
        --max-children 128 --max-hops 2 --ban-generic `
        --head-feat-norm double --verifier-feat-norm double `
        --heads "$D\webqsp_rwkv7_heads_vghn.pt" --beta 2.0 --gamma 0.5 `
        --split test --verifier-top 200 --verifier-path `
        --verifier-ft "$D\verifier_ft_webqsp_exp_path_s$S.pt" `
        --dump "$D\dump_e60_ours_path_s$S.json" `
        --out "$D\e60b_ours_path_s$S.json" *>> $LOG
    Log "dump s$S exit=$LASTEXITCODE"
}
Log "E60b done"
