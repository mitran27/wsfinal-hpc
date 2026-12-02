#!/bin/bash
# Run on the login node (it has internet; compute nodes run offline) before submitting Phase 2 jobs. Safe to re-run.
#   bash jobs/phase2_prep.sh
source "$(dirname "$0")/env.sh"
# The `seldev` selection split: MS MARCO dev queries outside the course dev set (ids and BM25 pools in ids/).
mkdir -p $W/data/msmarco $W/work/splits $W/work/candidates
[ -s $W/data/msmarco/qrels.dev.tsv ] || curl -fsSL --retry 3 -o $W/data/msmarco/qrels.dev.tsv \
  https://msmarco.z22.web.core.windows.net/msmarcoranking/qrels.dev.tsv
cp $R/ids/seldev.qids $W/work/splits/seldev.qids
cp $R/ids/seldev.tsv $W/work/candidates/seldev.tsv
echo "seldev: $(wc -l < $W/work/splits/seldev.qids) queries, $(($(wc -l < $W/work/candidates/seldev.tsv) - 1)) pool rows, dev qrels $(wc -l < $W/data/msmarco/qrels.dev.tsv) lines"
py -c "
from huggingface_hub import snapshot_download
for repo, rev, pats in [('BAAI/bge-base-en-v1.5', None, ['*.json', '*.safetensors', '*.txt']),
                        ('cross-encoder/ettin-reranker-400m-v1', '5dca36282a5d85f368d2544002513a29159b4c9e', ['config.json', 'model.safetensors', 'tokenizer*', 'special_tokens_map.json']),
                        ('convaiinnovations/laya-typed-decisions', 'a4c1ed4979ae6b81cff21b926a801b5b8b4597a3', ['encoder/config.json', 'tokenizer/*', 'model.safetensors'])]:
    path = snapshot_download(repo, revision=rev, allow_patterns=pats)
    if rev:   # a pinned download writes no refs/main, and offline loading by repo name needs it
        import pathlib
        refs = pathlib.Path(path).parents[1] / 'refs'
        refs.mkdir(exist_ok=True)
        (refs / 'main').write_text(rev)
    print(repo, 'ready:', path)
"
