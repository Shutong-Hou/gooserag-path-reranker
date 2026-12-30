# -*- coding: utf-8 -*-
"""Export the trained Qwen2.5-0.5B CrossEncoder to a standard HF directory.

The resulting `Qwen2ForSequenceClassification` checkpoint is loadable by
vLLM (`runner='pooling'`, `convert='classify'`, `model_impl='transformers'`,
`pooler_config={'seq_pooling_type': 'LAST', 'use_activation': False}`).

`ext_rerank.CrossEncoder` scores with `head(h_last)` where `h_last` is the last
non-pad hidden state of `AutoModel` (final norm included). HF
`Qwen2ForSequenceClassification` applies `score(h_last)` with `score` a
bias-free Linear. `head.bias` is omitted in the export because a per-logit
constant offset shifts every candidate of a query by the same amount and cannot
change the ranking or H@1 (this is verified empirically in E81).
"""
import json
import os
import shutil

import torch
from transformers import Qwen2ForSequenceClassification

ROOT = r"E:\GooseRAG"
SRC = os.path.join(ROOT, "models", "Qwen2.5-0.5B-Instruct")
CKPT = os.path.join(ROOT, "data", "rog_qa", "ext_qwen_path_trained_v2.pt")
DST = os.path.join(ROOT, "models", "qwen25-0.5b-path-cls")


def main():
    os.makedirs(DST, exist_ok=True)
    model = Qwen2ForSequenceClassification.from_pretrained(SRC, num_labels=2)
    blob = torch.load(CKPT, map_location="cpu", weights_only=False)
    st = blob["state"]
    new_sd = {}
    for k, v in st.items():
        if k.startswith("enc."):
            new_sd["model." + k[len("enc."):]] = v
        elif k == "head.weight":
            new_sd["score.weight"] = v
    missing, unexpected = model.load_state_dict(new_sd, strict=False)
    print("missing (lm_head expected):", missing)
    print("unexpected:", unexpected)
    assert all("lm_head" not in m for m in unexpected)
    assert missing == [], f"unexpected missing keys: {missing}"

    model.config.pad_token_id = 151643
    model.config.architectures = ["Qwen2ForSequenceClassification"]
    model.config.save_pretrained(DST)
    # vLLM's TransformersForSequenceClassification names its head module `classifier`
    # (self.classifier), whereas HF names it `score`. Write the head weight under
    # `classifier.weight` so vLLM's AutoWeightsLoader binds it directly.
    from safetensors.torch import save_file
    save_sd = {}
    for k, v in model.state_dict().items():
        if k.startswith("model."):
            save_sd[k] = v.contiguous()
        elif k == "score.weight":
            save_sd["classifier.weight"] = v.contiguous()
    save_file(save_sd, os.path.join(DST, "model.safetensors"))
    for fn in os.listdir(SRC):
        if fn.startswith(("tokenizer", "vocab", "merges", "special_tokens")):
            shutil.copyfile(os.path.join(SRC, fn), os.path.join(DST, fn))
    meta = {"source_ckpt": CKPT, "val_hit1": blob.get("val_hit1"),
            "head_weight_key": "classifier.weight",
            "bias_dropped": True, "note": "constant logit bias offset cannot change per-query ranking"}
    with open(os.path.join(DST, "export_meta.json"), "w", encoding="utf-8") as w:
        json.dump(meta, w, indent=1)
    print("exported to", DST)


if __name__ == "__main__":
    main()
