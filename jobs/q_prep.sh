#!/bin/bash
# LayaRanker-Q stage 0, on the login node (internet): pinned frozen rerankers into the HF cache. Safe to re-run.
#   bash jobs/q_prep.sh            (also fetches the two Laya teachers + their pinned rl_common.py for qstage.sh teach)
source "$(dirname "$0")/env.sh"
py -c "
import pathlib
from huggingface_hub import snapshot_download
for repo, rev, pats in [('Qwen/Qwen3-Reranker-0.6B', 'e61197ed45024b0ed8a2d74b80b4d909f1255473', ['*.json', '*.safetensors', '*.txt', 'merges.txt']),
                        ('Qwen/Qwen3-Reranker-4B', '22e683669bc0f0bd69640a1354a6d0aebcfeede5', ['*.json', '*.safetensors', '*.txt']),
                        ('Qwen/Qwen3-Reranker-8B', '77d193c791ed757ca307ee72715aa132723da912', ['*.json', '*.safetensors', '*.txt']),
                        ('cross-encoder/ettin-reranker-400m-v1', '5dca36282a5d85f368d2544002513a29159b4c9e', ['*.json', 'model.safetensors', '*/model.safetensors']),
                        ('cross-encoder/ettin-reranker-150m-v1', '025501c4e0f9bbeb4c5b198318e0089ff061cc14', ['*.json', 'model.safetensors', '*/model.safetensors']),
                        ('cross-encoder/ettin-reranker-1b-v1', '7d20e9baad17016fdf5549c08f69a2d7ca3e60c3', ['*.json', 'model.safetensors', '*/model.safetensors']),
                        ('BAAI/bge-reranker-v2-m3', '953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e', ['*.json', 'model.safetensors', 'sentencepiece.bpe.model']),
                        ('Alibaba-NLP/gte-reranker-modernbert-base', 'f7481e6055501a30fb19d090657df9ec1f79ab2c', ['*.json', 'model.safetensors']),
                        ('BAAI/bge-base-en-v1.5', 'a5beb1e3e68b9ab74eb54cfd186867f64f240e1a', ['*.json', 'model.safetensors', 'vocab.txt'])]:
    path = snapshot_download(repo, revision=rev, allow_patterns=pats)
    refs = pathlib.Path(path).parents[1] / 'refs'; refs.mkdir(exist_ok=True); (refs / 'main').write_text(rev)
    print(repo, 'ready:', path)
from huggingface_hub import hf_hub_download
TEACH = ['rl_agent_config.json', 'model.safetensors', 'encoder/config.json', 'tokenizer/*']
for repo, rev in [('convaiinnovations/laya', 'ed6524f5ce8961e6b8dbd25004fa9b8ac8e80ec5'),
                  ('convaiinnovations/laya-typed-decisions', '4d97aac55f30519d9a992818523e81cd33eedc94')]:
    print(repo, 'ready:', snapshot_download(repo, revision=rev, allow_patterns=TEACH))
print('rl_common.py ready:', hf_hub_download('convaiinnovations/laya', 'rl_common.py', revision='ed6524f5ce8961e6b8dbd25004fa9b8ac8e80ec5'))
"
py -m pip install -q matplotlib==3.11.2 && echo "matplotlib ready (reports are built on Torch)"
