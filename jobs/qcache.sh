#!/bin/bash
# LayaRanker-Q stage 0: cache a frozen reranker's pair vectors + raw scores, and write its raw ranking runs.
#   bash jobs/qcache.sh <name> [splits]        name: qwen06 | qwen4b | qwen8b | ettin400
# Default splits: seldev first (the backbone screen), then the eval splits, then the 12k-query training sample.
source "$(dirname "$0")/env.sh"
NAME=$1; SPLITS=${2:-"seldev calib val dev dl19 dl20 qtrain"}
case $NAME in
  qwen06)   SETS="backbone.kind=qwen-reranker backbone.fallback=Qwen/Qwen3-Reranker-0.6B backbone.fallback_revision=e61197ed45024b0ed8a2d74b80b4d909f1255473 backbone.batch_size=64"; T=4:00:00 ;;
  qwen4b)   SETS="backbone.kind=qwen-reranker backbone.fallback=Qwen/Qwen3-Reranker-4B backbone.fallback_revision=22e683669bc0f0bd69640a1354a6d0aebcfeede5 backbone.batch_size=32"; T=10:00:00 ;;
  qwen8b)   SETS="backbone.kind=qwen-reranker backbone.fallback=Qwen/Qwen3-Reranker-8B backbone.fallback_revision=77d193c791ed757ca307ee72715aa132723da912 backbone.batch_size=16"; T=16:00:00 ;;
  ettin400) SETS="backbone.kind=st-crossencoder backbone.fallback=cross-encoder/ettin-reranker-400m-v1 backbone.fallback_revision=5dca36282a5d85f368d2544002513a29159b4c9e backbone.batch_size=128"; T=3:00:00 ;;
  *) echo "unknown backbone $NAME"; exit 1 ;;
esac
TAG=q0-$NAME
squeue -h -u $USER -o '%j' | grep -qx "$TAG" && { echo "$TAG: already queued"; exit 0; }
ID=$(sbatch --parsable -J $TAG --time=$T --export=ALL,TAG=$TAG,QSETS="$SETS backbone.max_length=512",QSPLITS="$SPLITS" $R/jobs/qcache.sbatch) \
  && echo "$TAG -> job $ID ($T, splits: $SPLITS)"
