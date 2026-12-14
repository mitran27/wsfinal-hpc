#!/bin/bash
# TREC DL 2021-23 passage pools (MS MARCO v2) for the dense-label decision head (nextplan L1, suggestions G1).
# Run on the login node (internet), under nohup:   nohup bash jobs/trecdl.sh > $W/logs/trecdl.log 2>&1 &
# 1. queries, NIST qrels (DL21 final; DL22/23 withDupes), official top-100 lists, near-duplicate classes -> $W/data/trecdl
# 2. streams msmarco_v2_passage.tar (20.3 GB, never stored) and keeps only the candidates' text -> $W/work/trecdl (private)
# 3. submits the A100 caches of the frozen rerankers on dl21/dl22/dl23 (BACKBONES, default: ettin400 bgem3 qwen4b)
# Safe to re-run: finished steps are skipped.
source "$(dirname "$0")/env.sh"
cd $R
D=$W/data/trecdl; mkdir -p $D $W/logs
B=https://msmarco-gkbqakfehxgtezgg.b01.azurefd.net/msmarcoranking
N=https://trec.nist.gov/data/deep
get() { [ -s $D/$2 ] || { curl -sSfL --retry 5 -o $D/$2.part "$1" && mv $D/$2.part $D/$2 && echo "got $2"; } || { echo "STOP: download failed: $1"; exit 1; }; }
for y in 2021 2022 2023; do get $B/${y}_queries.tsv ${y}_queries.tsv; get $B/${y}_passage_top100.txt.gz ${y}_passage_top100.txt.gz; done
get $N/2021.qrels.pass.final.txt 2021.qrels.txt
get $N/2022.qrels.pass.withDupes.txt 2022.qrels.txt
get $N/2023.qrels.pass.withDupes.txt 2023.qrels.txt
[ -s $D/neardupes.txt.gz ] || curl -sSfL --retry 5 -o $D/neardupes.txt.gz.part https://ir.nist.gov/msmarco-v2-passage-neardupes.txt.gz \
  && mv $D/neardupes.txt.gz.part $D/neardupes.txt.gz 2>/dev/null || echo "near-duplicate classes not downloaded (optional)"
if [ ! -s $W/work/trecdl/stats.json ]; then
  for i in 1 2 3; do                              # the stream has no resume: retry from the start
    echo "streaming the v2 passage corpus, attempt $i ($(date))"
    curl -sSfL "$B/msmarco_v2_passage.tar" | rerank trecdl --src $D && break
  done
  [ -s $W/work/trecdl/stats.json ] || { echo "STOP: the v2 passages could not be extracted"; exit 1; }
fi
echo "TREC DL 2021-23 pools ready:"; cat $W/work/trecdl/stats.json
for b in ${BACKBONES:-ettin400 bgem3 qwen4b}; do bash jobs/qcache.sh $b trecdl; done
