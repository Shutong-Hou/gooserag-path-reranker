$ErrorActionPreference = "Continue"
# cap the allocator so the desktop keeps enough VRAM (fraction of 24 GB)
$env:GOOSERAG_GPU_FRAC = "0.55"
$env:GOOSERAG_GRAD_CKPT = "1"
$PY = "E:\miniconda3\envs\gooserag\python.exe"
$CODE = "E:\GooseRAG\code\rog_qa_1127"
$D = "E:\GooseRAG\data\rog_qa"
$LOG = "$D\_e56_cwq_seeds.log"

function Log($m) { $t = Get-Date -Format "HH:mm:ss"; "$t $m" | Out-File -FilePath $LOG -Append -Encoding utf8 }

Log "E56 CWQ four-arm extra seeds start"

foreach ($S in 43, 44) {
    & $PY "$CODE\train_verifier_listwise.py" --dataset cwq --split train `
        --cands "$D\_cwq_groups_full.jsonl" `
        --epochs 2 --batch-groups 2 --accum 2 --lr 1e-5 --max-len 160 --seed $S `
        --out "$D\verifier_ft_cwq_p2_plain_s$S.pt" *>> $LOG
    Log "seed=$S plain exit=$LASTEXITCODE"

    & $PY "$CODE\train_verifier_listwise.py" --dataset cwq --split train `
        --cands "$D\_cwq_groups_full.jsonl" --path `
        --epochs 2 --batch-groups 2 --accum 2 --lr 1e-5 --max-len 160 --seed $S `
        --out "$D\verifier_ft_cwq_p2_full_s$S.pt" *>> $LOG
    Log "seed=$S full exit=$LASTEXITCODE"

    & $PY "$CODE\train_verifier_listwise.py" --dataset cwq --split train `
        --cands "$D\_cwq_groups_hop1.jsonl" --path `
        --epochs 2 --batch-groups 2 --accum 2 --lr 1e-5 --max-len 160 --seed $S `
        --out "$D\verifier_ft_cwq_p2_hop1_s$S.pt" *>> $LOG
    Log "seed=$S hop1 exit=$LASTEXITCODE"

    & $PY "$CODE\train_verifier_listwise.py" --dataset cwq --split train `
        --cands "$D\_cwq_groups_type.jsonl" --path `
        --epochs 2 --batch-groups 2 --accum 2 --lr 1e-5 --max-len 160 --seed $S `
        --out "$D\verifier_ft_cwq_p2_type_s$S.pt" *>> $LOG
    Log "seed=$S type exit=$LASTEXITCODE"
}

Log "E56 CWQ four-arm extra seeds done"
