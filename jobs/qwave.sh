#!/bin/bash
# LayaRanker-Q wave 3 (transfer, candidate-pool robustness, two more backbones): submits every job with Slurm
# dependencies, so one paste runs the whole chain. Safe to re-run: finished jobs are skipped, queued ones reused.
#   bash jobs/qwave.sh
# Needs: bash jobs/q_prep.sh run once (new models). The transfer bundle comes with this repo (inputs/xbundle).
#   existing backbones:  retrain <b> [+ qtrain58] (trainer v2: the v1 heads went NaN; 10 arms)  ->  ext <b> [+ qtrain58]
#                         (ext: Laya teaches how a decision model behaves -- answer or abstain, how many passages are
#                          relevant, where to cut -- never relevance or order, to attn_hurdle and to the decision head;
#                          the other five screened rerankers teach the same behaviour as a second, separate arm; each
#                          against a matched continuation; the rerankers stay the backbones)
#                         (ext also learns ranking from the labels + the six screened rerankers' vote: each
#                          labels-attn_rank_rcr seed continues with the vote as a listwise teacher (vote_rank) vs a
#                          matched continuation (cont_rank); report: tests R1-R4, first-stage pool table, diversity
#                          parameter table on TREC DL)
#                         qcache <b> extra  ->  apply <b> (after ext)
#   new backbones bgem3, gtemb:  qcache <b>  ->  heads <b> (10 arms)  ->  ext <b>;  qcache <b> extra  ->  apply <b>
#   stacked backbone (ettin400 + qwen4b features, ettin400's ranking):  heads stack  ->  ext stack;
#                         apply stack after both rerankers' transfer caches. It carries the FINAL ARCHITECTURE:
#                         stacked features -> candidate-aware set head (width 512, 2 blocks, [SET] token, no positions)
#                         trained on labels + expected-F1 cut loss -> Laya teaches decision behaviour -> 5-seed ensemble
#                         -> shift (+ temperature if it wins on seldev) -> decision layer; model folder
#                         out/q3-stack/bundles/stack-ettin400-qwen4b/distill_dec-xl-ens; report tests F1-F4, A14;
#                         the folder ranks by Ettin's order or the two rerankers' vote (default: better seldev MRR@10)
#                         and takes a diversity parameter (qdecide --diversity lam, --ranking reranker|vote)
#   every report job also writes usable model folders (out/<job>/bundles; download: bash jobs/pack.sh bundles)
#   budget: ~80 A100 h in all (retrain ~3 h and ext ~3.3 h per backbone sample; caching bgem3/gtemb ~3 h; teach ~5 h;
#           stack ~9 h)
#   Laya teacher scores on qtrain/calib/seldev (and qtrain58) already exist from the qt-laya* jobs
#   teachers on the transfer pools:      teach extra (Laya, Laya Typed)
source "$(dirname "$0")/env.sh"
cd $R
jid() { squeue -h -u $USER -n "$1" -o %i | head -1; }                     # queued/running job of that name, or empty
dep() { local d=""; for i in "$@"; do [ -n "$i" ] && d="${d:+$d:}$i"; done; echo "$d"; }
go() { local tag=$1; shift; "$@" 2>&1 | sed "s/^/  /" >&2; jid $tag; }     # submit (messages to stderr), print its id
if [ ! -s $W/work/external/scifact/passages.tsv ]; then          # transfer bundle ships in this repo (inputs/xbundle)
  mkdir -p $W/work/external $W/work/candidates
  cp -r $R/inputs/xbundle/external/. $W/work/external/ && cp $R/inputs/xbundle/candidates/*.tsv $W/work/candidates/ \
    && echo "transfer bundle installed: $(ls $W/work/external | wc -l) collections"
fi
[ -s $W/work/external/scifact/passages.tsv ] || { echo "STOP: transfer bundle missing (git pull?)"; exit 1; }

# 1) heads again with trainer v2, then extensions from them (submitted first: everything in the report needs them)
for b in ettin400 qwen4b ettin1b ettin150 qwen06 qwen8b; do
  echo "== $b: retrain heads -> ext"
  H=$(AFTER= go q6-$b bash jobs/qstage.sh retrain $b)
  E=$(AFTER=$H go q2-$b bash jobs/qstage.sh ext $b)
  E58=""; case $b in ettin400|qwen4b)
    H58=$(AFTER= go q6-$b-qtrain58 bash jobs/qstage.sh retrain $b qtrain58)
    E58=$(AFTER=$H58 go q2-$b-qtrain58 bash jobs/qstage.sh ext $b qtrain58);; esac
  printf -v "EXT_$b" %s "$(dep $E $E58)"                        # per-backbone ext job ids (bash 3 safe)
done
# 2) transfer / pool-robustness caches, then every head on them
for b in ettin400 qwen4b ettin1b ettin150 qwen06 qwen8b; do
  echo "== $b: transfer caches -> apply"
  X=$(AFTER= go q0-$b-extra bash jobs/qcache.sh $b extra)
  v=EXT_$b; AFTER=$(dep $X ${!v}) go q3-$b bash jobs/qstage.sh apply $b > /dev/null
done
for b in bgem3 gtemb; do
  echo "== $b (new backbone)"
  C=$(AFTER= go q0-$b bash jobs/qcache.sh $b)
  H=$(AFTER=$C go q1-$b bash jobs/qstage.sh heads $b)
  X=$(AFTER= go q0-$b-extra bash jobs/qcache.sh $b extra)
  E=$(AFTER=$H go q2-$b bash jobs/qstage.sh ext $b)
  AFTER=$(dep $X $E) go q3-$b bash jobs/qstage.sh apply $b > /dev/null
done
echo "== stack: ettin400 + qwen4b features (the best reranker of each family), ettin400's ranking"
H=$(AFTER= go q1-stack bash jobs/qstage.sh heads stack)
E=$(AFTER=$H go q2-stack bash jobs/qstage.sh ext stack)
# apply + report after both transfer caches and ettin400's own heads (report tests S1/S2 compare against them)
AFTER=$(dep $(jid q0-ettin400-extra) $(jid q0-qwen4b-extra) $(jid q6-ettin400) $E) go q3-stack bash jobs/qstage.sh apply stack > /dev/null
echo "== teachers on the transfer pools"; bash jobs/qstage.sh teach extra
for t in $(squeue -h -u $USER -t PENDING -o %j | grep -E '^q[0-9t]-'); do bash jobs/publish.sh $t SUBMITTED "" nopush; done
bash jobs/publish.sh --push
echo; squeue -u $USER -o '%.10i %.24j %.8T %.10M %.10l %R' | grep -E "JOBID| q[0-9t]-"
