#!/bin/bash
# Evaluate already-trained runs without retraining (e.g. a job killed after training, or a split added later).
#   bash jobs/eval_only.sh "<splits>" <tag> [tag...]
#   bash jobs/eval_only.sh "val dev dl19 dl20 calib" lr-core-500k-s13
# Each tag gets its own 1-hour job; results go to out/<tag>/ like a normal run (its train.log is kept).
source "$(dirname "$0")/env.sh"
[ $# -ge 2 ] || { echo 'usage: eval_only.sh "<splits>" <tag> [tag...]'; exit 1; }
SPLITS=$1; shift
for tag in "$@"; do
  [ -s $W/work/models/$tag/best.pt ] || { echo "$tag: no trained model at $W/work/models/$tag/best.pt"; continue; }
  squeue -h -u $USER -o '%j' | grep -qx "$tag" && { echo "$tag: already queued"; continue; }
  ID=$(sbatch --parsable -J $tag --time=1:00:00 --export=ALL,TAG=$tag,EVAL_ONLY=1,EVAL_SPLITS="$SPLITS" $R/jobs/laya.sbatch) \
    && echo "$tag -> eval-only job $ID (1:00, splits: $SPLITS)"
done
