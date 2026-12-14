#!/bin/bash
# Several GPU steps in ONE A100 job, run one after another (each step keeps its own out/<tag>/ and log; a failed step
# does not stop the next; finished steps are skipped, so a rerun resumes).
#   bash jobs/qbatch.sh <job name> <time> <step> [<step> ...]
#   step:  <backbone>:<splits>      a qcache.sh step, e.g. ettin400ml:  qwen8b:latency  ettin150:trecdl
#          llm:pilot | llm:full     the local Qwen3-14B decision teacher (qstage.sh llm)
#   AFTER=<jobid[:jobid]> makes the job wait for those jobs to finish OK.
source "$(dirname "$0")/env.sh"
cd $R
NAME=$1 T=$2; shift 2
squeue -h -u $USER -o '%j' | grep -qx "$NAME" && { echo "$NAME: already queued"; exit 0; }
mkdir -p $W/work/batches; F=$W/work/batches/$NAME.steps; : > $F
for st in "$@"; do
  b=${st%%:*} a=${st#*:}; [ "$a" = "$st" ] && a=
  case $b in
    llm) case $a in pilot) echo "llm|qt-qwen14b-pilot|dl21 dl22 dl23 --shuffle" >> $F ;;
                    full)  echo "llm|qt-qwen14b|dl21 dl22 dl23 calib seldev qtrain" >> $F ;;
                    *) echo "unknown step $st"; exit 1 ;; esac ;;
    *) QPRINT=1 bash jobs/qcache.sh $b $a >> $F || { echo "unknown step $st"; exit 1; } ;;
  esac
done
[ -s $F ] || { echo "$NAME: every step is already done"; exit 0; }
echo "$NAME steps:"; cut -d'|' -f2 $F | sed 's/^/  /'
ID=$(sbatch --parsable -J $NAME --time=$T ${AFTER:+--dependency=afterok:$AFTER --kill-on-invalid-dep=yes} \
     --export=ALL,BATCH=$F,QCODE=$(git -C $R rev-parse --short=7 HEAD) $R/jobs/qbatch.sbatch) && echo "$NAME -> job $ID ($T)"
