#!/bin/bash
# LayaRanker-Q stage 0: cache a frozen reranker's pair vectors + raw scores, and write its raw ranking runs.
#   bash jobs/qcache.sh <name> [splits]        name: qwen06 | qwen4b | qwen8b | ettin150 | ettin400 | ettin1b | bgem3 | gtemb
#   transfer + dense/hybrid pools (needs the xbundle upload):  bash jobs/qcache.sh <name> extra   (tag q0-<name>-extra)
#   AFTER=<jobid> makes the job wait for that job to finish OK.
#   TREC DL 2021-23 dense-label pools (after jobs/trecdl.sh):  bash jobs/qcache.sh <name> trecdl   (tag q0-<name>-trecdl)
#   latency at depth 20/50/100 on TREC DL 2019 + decision-head cost (G13/G14):  bash jobs/qcache.sh <name> latency
#   multi-layer Ettin-400m features (G7):  bash jobs/qcache.sh ettin400ml   (then: ettin400ml trecdl)
#   the 12k training queries with their whole top-100 pool (G21):  bash jobs/qcache.sh <name> qtrain100
#   the 58k training sample (data-size ablation):  bash jobs/qcache.sh ettin400 qtrain58   (job tag q0-<name>-qtrain58)
# Default splits: seldev first (the backbone screen), then the eval splits, then the 12k-query training sample.
source "$(dirname "$0")/env.sh"
NAME=$1; SPLITS=${2:-"seldev calib val dev dl19 dl20 qtrain"}
case $NAME in
  qwen06)   SETS="backbone.kind=qwen-reranker backbone.fallback=Qwen/Qwen3-Reranker-0.6B backbone.fallback_revision=e61197ed45024b0ed8a2d74b80b4d909f1255473 backbone.batch_size=64"; T=4:00:00 ;;
  qwen4b)   SETS="backbone.kind=qwen-reranker backbone.fallback=Qwen/Qwen3-Reranker-4B backbone.fallback_revision=22e683669bc0f0bd69640a1354a6d0aebcfeede5 backbone.batch_size=32"; T=10:00:00 ;;
  qwen8b)   SETS="backbone.kind=qwen-reranker backbone.fallback=Qwen/Qwen3-Reranker-8B backbone.fallback_revision=77d193c791ed757ca307ee72715aa132723da912 backbone.batch_size=16"; T=16:00:00 ;;
  ettin400) SETS="backbone.kind=st-crossencoder backbone.fallback=cross-encoder/ettin-reranker-400m-v1 backbone.fallback_revision=5dca36282a5d85f368d2544002513a29159b4c9e backbone.batch_size=128"; T=3:00:00 ;;
  ettin150) SETS="backbone.kind=st-crossencoder backbone.fallback=cross-encoder/ettin-reranker-150m-v1 backbone.fallback_revision=025501c4e0f9bbeb4c5b198318e0089ff061cc14 backbone.batch_size=256"; T=2:00:00 ;;
  ettin1b)  SETS="backbone.kind=st-crossencoder backbone.fallback=cross-encoder/ettin-reranker-1b-v1 backbone.fallback_revision=7d20e9baad17016fdf5549c08f69a2d7ca3e60c3 backbone.batch_size=64"; T=5:00:00 ;;
  bgem3)    SETS="backbone.kind=hf-seqcls backbone.fallback=BAAI/bge-reranker-v2-m3 backbone.fallback_revision=953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e backbone.batch_size=128"; T=6:00:00 ;;
  gtemb)    SETS="backbone.kind=hf-seqcls backbone.fallback=Alibaba-NLP/gte-reranker-modernbert-base backbone.fallback_revision=f7481e6055501a30fb19d090657df9ec1f79ab2c backbone.batch_size=256"; T=4:00:00 ;;
  ettin400ml) SETS="backbone.kind=st-crossencoder backbone.fallback=cross-encoder/ettin-reranker-400m-v1 backbone.fallback_revision=5dca36282a5d85f368d2544002513a29159b4c9e backbone.batch_size=128 backbone.layers=14,21"; T=3:00:00
            SPLITS=${2:-"seldev calib dl19 dl20 qtrain"} ;;   # G7: Ettin-400m + the [CLS] of layers 14 and 21 (of 28)
  *) echo "unknown backbone $NAME"; exit 1 ;;
esac
TAG=q0-$NAME; [ "$SPLITS" = qtrain58 ] && { TAG=q0-$NAME-qtrain58; case $NAME in qwen4b) T=10:00:00;; qwen8b) T=20:00:00;; qwen06) T=6:00:00;; *) T=4:00:00;; esac; }
[ "$SPLITS" = trecdl ] && { TAG=q0-$NAME-trecdl; SPLITS="dl21 dl22 dl23"; T=1:00:00; }        # needs jobs/trecdl.sh first
[ "$SPLITS" = latency ] && { TAG=q0-$NAME-latency; T=1:00:00; }        # G13/G14: per-query cost at depth 20/50/100 + head cost
[ "$SPLITS" = qtrain100 ] && { TAG=q0-$NAME-qtrain100; case $NAME in qwen8b) T=12:00:00;; qwen4b) T=8:00:00;; *) T=3:00:00;; esac; }
[ "$SPLITS" = extra ] && { TAG=q0-$NAME-extra; case $NAME in qwen8b) T=8:00:00;; qwen4b) T=5:00:00;; *) T=3:00:00;; esac; }
[ -f $W/out/$TAG/job.json ] && grep -q '"rc": 0' $W/out/$TAG/job.json && { echo "$TAG: already done" >&2; exit 0; }
[ -n "$QPRINT" ] && { echo "cache|$TAG|$SETS backbone.max_length=512|$SPLITS"; exit 0; }   # step for jobs/qbatch.sh
squeue -h -u $USER -o '%j' | grep -qx "$TAG" && { echo "$TAG: already queued"; exit 0; }
ID=$(sbatch --parsable -J $TAG --time=$T ${AFTER:+--dependency=afterok:$AFTER --kill-on-invalid-dep=yes} --export=ALL,TAG=$TAG,QSETS="$SETS backbone.max_length=512",QSPLITS="$SPLITS" $R/jobs/qcache.sbatch) \
  && echo "$TAG -> job $ID ($T, splits: $SPLITS)"
