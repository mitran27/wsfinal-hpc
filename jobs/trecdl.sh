#!/bin/bash
# TREC DL 2021-23 passage pools (MS MARCO v2) for the dense-label decision head (nextplan L1, suggestions G1).
# Run on the login node (internet), under nohup:   nohup bash jobs/trecdl.sh > $W/logs/trecdl.log 2>&1 &
# 1. queries, NIST qrels (DL21 final; DL22/23 withDupes), official top-100 lists, near-duplicate classes -> $W/data/trecdl
# 2. reads msmarco_v2_passage.tar (20.3 GB, never stored) by HTTP range requests, 8 corpus files at a time, and keeps
#    only the candidates' text -> $W/work/trecdl (private); finished corpus files are kept in work/trecdl/parts
# 3. submits job 2 of the GPU plan (q0-gpu-b): every reranker's cache on dl21/22/23 + the Qwen3-14B pilot
# Safe to re-run (also after the session died): finished corpus files and steps are skipped.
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
  for i in 1 2 3; do                              # resumes per corpus file
    echo "reading the v2 passage corpus, attempt $i ($(date))"
    rerank trecdl --src $D --url "$B/msmarco_v2_passage.tar" && break
  done
  [ -s $W/work/trecdl/stats.json ] || { echo "STOP: the v2 passages could not be extracted"; exit 1; }
fi
echo "TREC DL 2021-23 pools ready:"; cat $W/work/trecdl/stats.json
if squeue -h -u $USER -n q0-gpu-b | grep -q . || [ -n "$(sacct -nX -u $USER -S now-3days -n q0-gpu-b -s CD,R,PD -o JobID 2>/dev/null)" ]; then
  echo "q0-gpu-b already submitted"
else                                              # inside a batch job: don't pass this job's Slurm settings on
  for v in $(env | grep -oE '^(SBATCH|SLURM)_[A-Z_]*'); do unset $v; done
  bash jobs/qbatch.sh q0-gpu-b 3:00:00 ettin400:trecdl bgem3:trecdl qwen4b:trecdl ettin150:trecdl ettin1b:trecdl \
    qwen06:trecdl qwen8b:trecdl gtemb:trecdl ettin400ml:trecdl llm:pilot
fi
