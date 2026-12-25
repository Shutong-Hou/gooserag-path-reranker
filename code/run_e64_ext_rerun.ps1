$ErrorActionPreference = "Continue"
$env:GOOSERAG_ROGQA = "E:\GooseRAG\data\rog_qa"
$env:TRANSFORMERS_OFFLINE = "1"
$env:HF_HUB_OFFLINE = "1"
$env:OMP_NUM_THREADS = "4"
$PY = "E:\miniconda3\envs\gooserag\python.exe"
$CODE = "E:\GooseRAG\code\rog_qa_1127"
$D = "E:\GooseRAG\data\rog_qa"
$M = "E:\GooseRAG\models"
$G = "$D\path_groups_webqsp_train.jsonl"
$POOL = "$D\mined_webqsp_test_vghn.jsonl"
$LOG = "$D\_e64_ext_rerun.log"

function Log($m) { $t = Get-Date -Format "HH:mm:ss"; "$t $m" | Out-File -FilePath $LOG -Append -Encoding utf8 }

Log "E64 external rerankers with matched loader/seeds start"
foreach ($S in 42, 43, 44) {
    & $PY "$CODE\ext_rerank.py" train --model "$M\bert-base-uncased" --groups $G `
        --epochs 2 --accum 2 --max-cands 64 --max-len 128 --seed $S `
        --out "$D\ext_bert_plain_s$S.pt" *>> $LOG
    & $PY "$CODE\ext_rerank.py" eval --model "$M\bert-base-uncased" `
        --ckpt "$D\ext_bert_plain_s$S.pt" --mined $POOL --max-len 160 `
        --out "$D\ext_bert_plain_s${S}_test.json" *>> $LOG
    Log "bert plain s$S done"

    & $PY "$CODE\ext_rerank.py" train --model "$M\bert-base-uncased" --groups $G --path `
        --epochs 2 --accum 2 --max-cands 64 --max-len 128 --seed $S `
        --out "$D\ext_bert_path_s$S.pt" *>> $LOG
    & $PY "$CODE\ext_rerank.py" eval --model "$M\bert-base-uncased" `
        --ckpt "$D\ext_bert_path_s$S.pt" --mined $POOL --path --max-len 160 `
        --out "$D\ext_bert_path_s${S}_test.json" *>> $LOG
    Log "bert path s$S done"

    & $PY "$CODE\ext_rerank.py" train --model "$M\t5-base" --groups $G --path `
        --epochs 2 --accum 2 --max-cands 64 --max-len 128 --seed $S `
        --out "$D\ext_t5_path_s$S.pt" *>> $LOG
    & $PY "$CODE\ext_rerank.py" eval --model "$M\t5-base" `
        --ckpt "$D\ext_t5_path_s$S.pt" --mined $POOL --path --max-len 160 `
        --out "$D\ext_t5_path_s${S}_test.json" *>> $LOG
    Log "t5 path s$S done"
}
Log "E64 done; run _e64_ext_summary.py"
