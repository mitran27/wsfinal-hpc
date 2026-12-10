#!/bin/bash
# LayaRanker-Q wave 3 (transfer, candidate-pool robustness, two more backbones): submits every job with Slurm
# dependencies, so one paste runs the whole chain. Safe to re-run: finished jobs are skipped, queued ones reused.
#   bash jobs/qwave.sh
# Needs: the wsfinal-results clone (it carries the transfer bundle) and bash jobs/q_prep.sh run once (new models).
#   existing backbones (heads trained):  qcache <b> extra   ext <b> [+ qtrain58]   rank <b> [+ qtrain58]  ->  apply <b>
#   new backbones bgem3, gtemb:          qcache <b>  ->  heads <b> (all 6 arms incl. attn_rank)  ->  ext <b>;  qcache <b> extra  ->  apply <b>
#   teachers on the transfer pools:      teach extra (Laya, Laya Typed)
source "$(dirname "$0")/env.sh"
cd $R
jid() { squeue -h -u $USER -n "$1" -o %i | head -1; }                     # queued/running job of that name, or empty
dep() { local d=""; for i in "$@"; do [ -n "$i" ] && d="${d:+$d:}$i"; done; echo "$d"; }
go() { local tag=$1; shift; "$@" 2>&1 | sed "s/^/  /" >&2; jid $tag; }     # submit (messages to stderr), print its id
RESC=/scratch/$USER/wsfinal-results                      # transfer bundle comes from the private results repo
[ -d $RESC/.git ] && git -C $RESC pull -q
if [ ! -s $W/work/external/scifact/passages.tsv ] && [ -d $RESC/inputs/xbundle ]; then
  mkdir -p $W/work/external $W/work/candidates
  cp -r $RESC/inputs/xbundle/external/. $W/work/external/ && cp $RESC/inputs/xbundle/candidates/*.tsv $W/work/candidates/ \
    && echo "transfer bundle installed: $(ls $W/work/external | wc -l) collections"
fi
[ -s $W/work/external/scifact/passages.tsv ] || { echo "STOP: transfer bundle missing (clone wsfinal-results first)"; exit 1; }

for b in ettin400 qwen4b ettin1b ettin150 qwen06 qwen8b; do
  echo "== $b"
  X=$(AFTER= go q0-$b-extra bash jobs/qcache.sh $b extra)
  E=$(AFTER= go q2-$b bash jobs/qstage.sh ext $b)
  E58=""; case $b in ettin400|qwen4b) E58=$(AFTER= go q2-$b-qtrain58 bash jobs/qstage.sh ext $b qtrain58);; esac
  K=$(AFTER= go q5-$b bash jobs/qstage.sh rank $b)
  K58=""; case $b in ettin400|qwen4b) K58=$(AFTER= go q5-$b-qtrain58 bash jobs/qstage.sh rank $b qtrain58);; esac
  AFTER=$(dep $X $E $E58 $K $K58) go q3-$b bash jobs/qstage.sh apply $b > /dev/null
done
for b in bgem3 gtemb; do
  echo "== $b (new backbone)"
  C=$(AFTER= go q0-$b bash jobs/qcache.sh $b)
  H=$(AFTER=$C go q1-$b bash jobs/qstage.sh heads $b)
  X=$(AFTER= go q0-$b-extra bash jobs/qcache.sh $b extra)
  E=$(AFTER=$H go q2-$b bash jobs/qstage.sh ext $b)
  AFTER=$(dep $X $E) go q3-$b bash jobs/qstage.sh apply $b > /dev/null
done
echo "== teachers on the transfer pools"; bash jobs/qstage.sh teach extra
for t in $(squeue -h -u $USER -t PENDING -o %j | grep -E '^q[0-9t]-'); do bash jobs/publish.sh $t SUBMITTED "" nopush; done
bash jobs/publish.sh --push
echo; squeue -u $USER -o '%.10i %.24j %.8T %.10M %.10l %R' | grep -E "JOBID| q[0-9t]-"
