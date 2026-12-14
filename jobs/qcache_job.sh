#!/bin/bash
# Inside a qcache job: build the training sample if needed, then encode each split with the frozen reranker.
source "$(dirname "$0")/env.sh"
export HF_HUB_OFFLINE=1
O=$W/out/$TAG; mkdir -p $O/runs $O/meta; LOG=$O/train.log; start=$(date +%s)
echo "TAG=$TAG sets=[$QSETS] splits=[$QSPLITS] start $(date)" | tee $LOG
trap 'exit 143' TERM                                   # timeout/cancel: still publish the final state
trap 'S=; [ -f $O/job.json ] || S=FAILED; QUICK=1 bash $R/jobs/publish.sh $TAG $S > /dev/null 2>&1' EXIT
QUICK=1 bash $R/jobs/publish.sh $TAG STARTED > /dev/null 2>&1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee -a $LOG
cp $R/code/configs/pilot.toml $W/configs/pilot.toml
ARGS=""; for s in $QSETS; do ARGS="$ARGS --set $s"; done
[ -s $W/work/candidates/train58.tsv ] || { cat $R/ids/train58.tsv.part-* > $W/work/candidates/train58.tsv.$SLURM_JOB_ID && mv $W/work/candidates/train58.tsv.$SLURM_JOB_ID $W/work/candidates/train58.tsv; }
( flock 9   # the training sample is rebuilt from train58 with a fixed seed; it must equal the one built on the Mac
  [ -s $W/work/candidates/qtrain.tsv ] || rerank qtrain 2>&1 | tee -a $LOG
) 9>$W/work/candidates/.qtrain.lock
cmp -s $W/work/splits/qtrain.qids $R/ids/qtrain.qids || { echo "STOPPED: qtrain sample differs from ids/qtrain.qids" | tee -a $LOG; exit 7; }
if [[ " $QSPLITS " == *" qtrain58 "* ]]; then    # the 58k sample (every train58 query), same rule and seed
  ( flock 9; [ -s $W/work/candidates/qtrain58.tsv ] || rerank qtrain --name qtrain58 2>&1 | tee -a $LOG ) 9>$W/work/candidates/.qtrain58.lock
  cmp -s $W/work/splits/qtrain58.qids $R/ids/qtrain58.qids || { echo "STOPPED: qtrain58 sample differs from ids/qtrain58.qids" | tee -a $LOG; exit 7; }
fi
if [[ " $QSPLITS " == *" qtrain100 "* ]]; then   # the same 12k queries as qtrain, every candidate of their train58 pool
  ( flock 9; [ -s $W/work/candidates/qtrain100.tsv ] || rerank qtrain --name qtrain100 --pairs 1000 2>&1 | tee -a $LOG ) 9>$W/work/candidates/.qtrain100.lock
  cmp -s $W/work/splits/qtrain100.qids $R/ids/qtrain.qids || { echo "STOPPED: qtrain100 queries differ from ids/qtrain.qids" | tee -a $LOG; exit 7; }
fi
if [[ " $QSPLITS " == *" dl21 "* ]] && [ ! -s $W/work/trecdl/stats.json ]; then
  echo "STOPPED: TREC DL 2021-23 pools missing; run bash jobs/trecdl.sh on the login node first" | tee -a $LOG; exit 7; fi
if [[ " $QSPLITS " == *" extra "* ]] && [ ! -s $W/work/external/scifact/passages.tsv ]; then
  echo "STOPPED: transfer splits missing; upload xbundle.zip and unzip it into $W/work (see README)" | tee -a $LOG; exit 7; fi
RC=0
for s in $QSPLITS; do
  if [ $s = latency ]; then
    rerank $ARGS qlatency 2>&1 | grep -v -i warn | tee -a $LOG
    [ ${PIPESTATUS[0]} = 0 ] || { RC=1; break; }
    mkdir -p $O/latency; cp $W/work/latency/*.json $O/latency/ 2>/dev/null; continue
  fi
  rerank $ARGS encode $s 2>&1 | grep -v -i warn | tee -a $LOG
  [ ${PIPESTATUS[0]} = 0 ] || { RC=1; break; }
done
cp $W/work/runs/raw-*.run $O/runs/ 2>/dev/null
for d in $W/work/features/*/; do for m in $d*/meta.json; do [ -f $m ] && cp $m $O/meta/$(basename $d).$(basename $(dirname $m)).json; done; done
hours=$(echo "($(date +%s) - $start) / 3600" | bc -l)
printf '{"tag": "%s", "a100_hours": %.3f, "slurm_job": "%s", "rc": %d}\n' $TAG $hours "$SLURM_JOB_ID" $RC > $O/job.json
echo "end $(date) rc=$RC a100_hours=$(printf %.2f $hours)  ->  download $O" | tee -a $LOG
exit $RC
