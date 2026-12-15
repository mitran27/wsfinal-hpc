#!/bin/bash
# Inside a qstage job (see qstage.sh). Outputs: the exports/teacher scores + logs in out/<tag>/.
source "$(dirname "$0")/env.sh"
export HF_HUB_OFFLINE=1
O=$W/out/$TAG; mkdir -p $O; LOG=$O/train.log; start=$(date +%s)
export RERANK_Q_TRAIN=${RERANK_Q_TRAIN:-qtrain}
D=$QARG; [ "$RERANK_Q_TRAIN" = qtrain ] || D="$QARG+$RERANK_Q_TRAIN"      # work/q/<backbone>[+qtrain58]
echo "TAG=$TAG stage=$QSTAGE arg=$QARG train=$RERANK_Q_TRAIN start $(date)" | tee $LOG
trap 'exit 143' TERM                                   # timeout/cancel: still publish the final state
trap 'S=; [ -f $O/job.json ] || S=FAILED; QUICK=1 bash $R/jobs/publish.sh $TAG $S > /dev/null 2>&1' EXIT
QUICK=1 bash $R/jobs/publish.sh $TAG STARTED > /dev/null 2>&1
if nvidia-smi -L > /dev/null 2>&1; then DEV=gpu; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee -a $LOG
else DEV=cpu; N=${SLURM_CPUS_PER_TASK:-$(nproc)}                    # CPU node: cached features only
  export RERANK_DEVICE=cpu RERANK_Q_MMAP=1 OMP_NUM_THREADS=$N MKL_NUM_THREADS=$N OPENBLAS_NUM_THREADS=$N
  echo "CPU node $(hostname): $N cores, $(( $(grep MemTotal /proc/meminfo | awk '{print $2}') / 1048576 )) GB" | tee -a $LOG; fi
cp $R/code/configs/pilot.toml $W/configs/pilot.toml
run() { rerank "$@" 2>&1 | grep -v -i warn | tee -a $LOG; return ${PIPESTATUS[0]}; }
report_all() {   # build the LayaRanker-Q report on Torch for each training sample of this backbone (CPU; never fails the job)
  local dirs=("$@"); [ ${#dirs[@]} = 0 ] && dirs=("$QARG" "$QARG+qtrain58")
  for d in "${dirs[@]}"; do
    [ -f "$W/work/q/$d/labels_summary.json" ] || continue
    rerank q-report --backbone "$d" > "$O/report_$d.txt" 2>&1 && echo "report $d built" | tee -a $LOG || echo "report $d FAILED (see report_$d.txt)" | tee -a $LOG
    [ -d "$W/work/q/$d/report" ] && { mkdir -p "$O/report/$d"; cp -r "$W/work/q/$d/report/." "$O/report/$d/"; }
    local ms="distill_dec-anc:ens distill_dec:ens distill_rr:ens attn_indep_dec:ens attn_rank_rcr:ens"
    [[ $d == stack-* ]] && ms="$ms distill_dec-xl:ens"      # final architecture: bundles/<backbone>/distill_dec-anc-ens
    for m in $ms; do   # usable model folders (rerank qdecide): the decision head taught by Laya / by the other
      # rerankers / labels only, the candidate-aware ranker; each a seed ensemble + calibration
      rerank qbundle --backbone "$d" --model "$m" "$O/bundles/$d/${m/:/-}" >> "$O/report_$d.txt" 2>&1 \
        && echo "model folder $d/${m/:/-} built" | tee -a $LOG || echo "model folder $d/$m not built (see report_$d.txt)" | tee -a $LOG
    done
  done; }
RC=0
if [[ $QARG == stack-* ]] && [ "$QSTAGE" != report ]; then   # stacked features from the two cached rerankers (CPU, resumes)
  run qstack $QARG || QSTAGE=nostack
fi
case $QSTAGE in
  heads) run qheads --backbone $QARG || RC=1
         run qpick > /dev/null; cp $W/work/q/pick.json $O/ 2>/dev/null
         if [[ $TAG == q5-* ]]; then                      # ranker arm only: its models, the summary, the report
           mkdir -p "$O/q/$D"; cp -r "$W/work/q/$D"/labels-attn_rank-* "$W/work/q/$D/labels_summary.json" "$O/q/$D/" 2>/dev/null
           report_all "$D"
         else mkdir -p $O/q; cp -r "$W/work/q/$D" $O/q/; [[ $TAG == q6-* ]] && report_all "$D"; fi ;;
  teach) set -- $QARG; T=$1; shift
         [[ " $* " == *" qtrain58 "* ]] && { cmp -s $W/work/splits/qtrain58.qids $R/ids/qtrain58.qids || { echo "STOPPED: no qtrain58 sample (run qcache.sh <b> qtrain58 first)" | tee -a $LOG; exit 7; }; }
         run qteach $T "$@" --batch-size 128 || RC=1
         mkdir -p $O/teachers/$T; for s in "$@"; do cp $W/work/teachers/$T/$s.* $O/teachers/$T/ 2>/dev/null; done
         [ "$*" = extra ] && cp $W/work/teachers/$T/x-*.* $W/work/teachers/$T/*-dense.* $W/work/teachers/$T/*-hybrid.* $O/teachers/$T/ 2>/dev/null ;;
  llm)   run qllm $QARG || RC=1
         mkdir -p $O/teachers/qwen3-14b; cp $W/work/teachers/qwen3-14b/*.json $W/work/teachers/qwen3-14b/*.npz $O/teachers/qwen3-14b/ 2>/dev/null ;;
  ext)   run qrrteach || echo "reranker teachers not built: distill_rr is skipped" | tee -a $LOG   # CPU, from cached scores
         run qscreen || RC=1
         [ $RC = 0 ] && { run qext --backbone $QARG || RC=1; }
         mkdir -p $O/q $O/teachers; cp $W/work/teachers/screen.json $O/teachers/ 2>/dev/null
         cp -r "$W/work/q/$D" $O/q/
         report_all "$D" ;;                             # teaching results (A6-A15, F1-F4, S1/S2) right after the phase
  apply) run qapply --backbone $QARG || RC=1
         ( cd $W/work/q && find "$QARG" "$QARG+qtrain58" \( -name 'x-*.npz' -o -name '*-dense.npz' -o -name '*-hybrid.npz' \
             -o -name '*@*.npz' -o -name apply.json \) 2>/dev/null | while read -r f; do mkdir -p "$O/q/$(dirname "$f")"; cp "$f" "$O/q/$f"; done )
         report_all ;;
  dense) set -- $QARG; run qdense "$1" --teachers "${@:2}" || RC=1        # main experiment (CPU)
         mkdir -p $O/dense/$1; cp $W/work/dense/$1/{results.json,tables.md,train.log} $O/dense/$1/ 2>/dev/null ;;
  drank) set -- $QARG; run qdrank "$1" "$2" || RC=1                        # dense candidate-aware ranking (CPU)
         mkdir -p "$O/drank/$1+$2"; cp "$W/work/drank/$1+$2"/{results.json,tables.md,train.log} "$O/drank/$1+$2/" 2>/dev/null ;;
  query) run qfeat || RC=1                                # query features for every split this job reads (CPU, minutes)
         cp $W/work/qfeat/summary.json $O/qfeat_summary.json 2>/dev/null
         if [ $RC = 0 ]; then                                  # Q0 is reused if already trained (resume), Q1-Q3 are new
           export RERANK_Q_VARIANTS=attn_anchor_dec,attn_anchor_dec_qs,attn_anchor_dec_qe,attn_anchor_dec_qx
           run qheads --backbone $QARG || RC=1; unset RERANK_Q_VARIANTS; fi
         mkdir -p "$O/q/$D"; cp -r "$W/work/q/$D"/labels-attn_anchor_dec* "$W/work/q/$D/labels_summary.json" "$O/q/$D/" 2>/dev/null
         report_all "$D" ;;
  report) report_all ;;
  nostack) echo "STOPPED: the stacked features $QARG were not built (see above)" | tee -a $LOG; RC=1 ;;
  *) echo "unknown stage $QSTAGE" | tee -a $LOG; RC=2 ;;
esac
hours=$(echo "($(date +%s) - $start) / 3600" | bc -l)
gpu_h=$([ $DEV = gpu ] && echo $hours || echo 0)
printf '{"tag": "%s", "a100_hours": %.3f, "hours": %.3f, "device": "%s", "slurm_job": "%s", "rc": %d, "code": "%s"}\n' $TAG $gpu_h $hours $DEV "$SLURM_JOB_ID" $RC "${QCODE:-}" > $O/job.json
echo "end $(date) rc=$RC $DEV hours=$(printf %.2f $hours)  ->  download $O" | tee -a $LOG
exit $RC
