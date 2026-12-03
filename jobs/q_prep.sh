#!/bin/bash
# LayaRanker-Q stage 0, on the login node (internet): pinned frozen rerankers into the HF cache. Safe to re-run.
#   bash jobs/q_prep.sh
source "$(dirname "$0")/env.sh"
py -c "
import pathlib
from huggingface_hub import snapshot_download
for repo, rev, pats in [('Qwen/Qwen3-Reranker-0.6B', 'e61197ed45024b0ed8a2d74b80b4d909f1255473', ['*.json', '*.safetensors', '*.txt', 'merges.txt']),
                        ('Qwen/Qwen3-Reranker-4B', '22e683669bc0f0bd69640a1354a6d0aebcfeede5', ['*.json', '*.safetensors', '*.txt']),
                        ('Qwen/Qwen3-Reranker-8B', '77d193c791ed757ca307ee72715aa132723da912', ['*.json', '*.safetensors', '*.txt']),
                        ('cross-encoder/ettin-reranker-400m-v1', '5dca36282a5d85f368d2544002513a29159b4c9e', ['*.json', 'model.safetensors', '*/model.safetensors'])]:
    path = snapshot_download(repo, revision=rev, allow_patterns=pats)
    refs = pathlib.Path(path).parents[1] / 'refs'; refs.mkdir(exist_ok=True); (refs / 'main').write_text(rev)
    print(repo, 'ready:', path)
"
