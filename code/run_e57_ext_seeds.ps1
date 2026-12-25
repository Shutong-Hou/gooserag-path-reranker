$ErrorActionPreference = 'Continue'
$env:GOOSERAG_ROGQA = 'E:\GooseRAG\data\rog_qa'
$env:TRANSFORMERS_OFFLINE = '1'
$env:HF_HUB_OFFLINE = '1'
$env:OMP_NUM_THREADS = '4'
$PY = 'E:\miniconda3\envs\gooserag\python.exe'
$CODE = 'E:\GooseRAG\code\rog_qa_1127'
$D = 'E:\GooseRAG\data\rog_qa'
$M = 'E:\GooseRAG\models'
$LOG = "$D\_e57_ext_seeds.log"

function Log($m) { "[$(Get-Date -Format 'HH:mm:ss')] $m" | Out-File -FilePath $LOG -Append -Encoding utf8 }

Log "E57 external reranker extra seeds start"
$G = "$D\path_groups_webqsp_train.jsonl"
$POOL = "$D\mined_webqsp_test_vghn.jsonl"

foreach ($S in 42, 43) {
    & $PY "$CODE\ext_rerank.py" train --model "$M\bert-base-uncased" --groups $G `
        --epochs 2 --accum 2 --max-cands 64 --max-len 128 --seed $S `
        --out "$D\ext_bert_plain_s$S.pt" *>> $LOG
    Log "seed=$S bert plain train exit=$LASTEXITCODE"
    & $PY "$CODE\ext_rerank.py" eval --model "$M\bert-base-uncased" `
        --ckpt "$D\ext_bert_plain_s$S.pt" --mined $POOL --max-len 160 `
        --out "$D\ext_bert_plain_s${S}_test.json" *>> $LOG
    Log "seed=$S bert plain eval exit=$LASTEXITCODE"

    & $PY "$CODE\ext_rerank.py" train --model "$M\bert-base-uncased" --groups $G --path `
        --epochs 2 --accum 2 --max-cands 64 --max-len 128 --seed $S `
        --out "$D\ext_bert_path_s$S.pt" *>> $LOG
    Log "seed=$S bert path train exit=$LASTEXITCODE"
    & $PY "$CODE\ext_rerank.py" eval --model "$M\bert-base-uncased" `
        --ckpt "$D\ext_bert_path_s$S.pt" --mined $POOL --path --max-len 160 `
        --out "$D\ext_bert_path_s${S}_test.json" *>> $LOG
    Log "seed=$S bert path eval exit=$LASTEXITCODE"

    & $PY "$CODE\ext_rerank.py" train --model "$M\t5-base" --groups $G --path `
        --epochs 2 --accum 2 --max-cands 64 --max-len 128 --seed $S `
        --out "$D\ext_t5_path_s$S.pt" *>> $LOG
    Log "seed=$S t5 path train exit=$LASTEXITCODE"
    & $PY "$CODE\ext_rerank.py" eval --model "$M\t5-base" `
        --ckpt "$D\ext_t5_path_s$S.pt" --mined $POOL --path --max-len 160 `
        --out "$D\ext_t5_path_s${S}_test.json" *>> $LOG
    Log "seed=$S t5 path eval exit=$LASTEXITCODE"
}

Log "E57 external reranker extra seeds done"
