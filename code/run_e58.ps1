$ErrorActionPreference = "Continue"
$env:GOOSERAG_ROGQA = "E:\GooseRAG\data\rog_qa"
$env:TRANSFORMERS_OFFLINE = "1"
$env:HF_HUB_OFFLINE = "1"
$env:GOOSERAG_GPU_FRAC = "0.55"
$PY = "E:\miniconda3\envs\gooserag\python.exe"
$CODE = "E:\GooseRAG\code\rog_qa_1127"
$D = "E:\GooseRAG\data\rog_qa"
$LOG = "$D\_e58.log"

function Log($m) { "[$(Get-Date -Format 'HH:mm:ss')] $m" | Out-File -FilePath $LOG -Append -Encoding utf8 }

Log "E58 start"

# step 1: dump our own candidate pool with relation paths (walker + path verifier)
& $PY "$CODE\eval_e2e.py" --dataset webqsp --backing rwkv7 --split test `
    --beam 200 --topk-rel 15 --max-children 128 --max-hops 2 --ban-generic `
    --head-feat-norm double --verifier-feat-norm double `
    --heads "$D\webqsp_rwkv7_heads_vghn.pt" --beta 2.0 --gamma 0.5 `
    --verifier-top 200 --verifier-path `
    --verifier-ft "$D\verifier_ft_webqsp_rwkv7_listwise_path_s42.pt" `
    --dump "$D\_webqsp_test_pool_paths.json" `
    --out "$D\e58_our_pool_e2e.json" *>> $LOG
Log "step1 dump exit=$LASTEXITCODE"

# step 2: feed the top-5 of our pool to RoG's reader
& $PY "$CODE\_e58_system_to_reader.py" --pool "$D\_webqsp_test_pool_paths.json" --topk 5 `
    --out "$D\e58_system_to_reader.jsonl" *>> $LOG
Log "step2 reader exit=$LASTEXITCODE"

Log "E58 done"
