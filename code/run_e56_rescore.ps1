$ErrorActionPreference = "Continue"
$env:GOOSERAG_GPU_FRAC = "0.55"
$PY = "E:\miniconda3\envs\gooserag\python.exe"
$CODE = "E:\GooseRAG\code\rog_qa_1127"
$D = "E:\GooseRAG\data\rog_qa"

& $PY "$CODE\p2_rescore.py" --pool "$D\_cwq_test_pool.json" `
    --arms "plain,full,hop1,type,plain_s43,full_s43,hop1_s43,type_s43,plain_s44,full_s44,hop1_s44,type_s44" `
    --out "$D\e56_cwq_3seed.json" --dump-hits "$D\e56_cwq_3seed_hits.jsonl" 2>&1 |
    Tee-Object -FilePath "$D\_e56_rescore.log"
