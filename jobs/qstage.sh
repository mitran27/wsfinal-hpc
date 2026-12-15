#!/bin/bash
# LayaRanker-Q stages 1-3 on the cached frozen features (one A100 each; everything else is CPU on the Mac).
#   bash jobs/qstage.sh heads <backbone|all> [qtrain58]   labels-only heads: 5 arms (attn_hurdle, attn_indep,
#            ffn_hurdle, attn_hurdle_b2, attn_hurdle_score) x 5 seeds x 2 lrs, selected on seldev -> out/q1-<backbone>[-qtrain58]
#   bash jobs/qstage.sh teach [splits]             Laya + Laya Typed teachers (default: qtrain calib seldev) -> out/qt-<teacher>
#   bash jobs/qstage.sh ext <backbone> [qtrain58]  teacher screen; Laya (and, separately, the other rerankers) teach
#            decision behaviour (abstain, how many, where to cut); RLCD; each vs a matched continuation -> out/q2-<backbone>[-qtrain58]
#   bash jobs/qstage.sh apply <backbone>           every trained head on transfer / dense / hybrid pools, depth 20/50,
#            shuffles, head cost -> out/q3-<backbone>   (needs qcache.sh <backbone> extra)
#   bash jobs/qstage.sh retrain <backbone|all> [qtrain58]  heads again with trainer v2 (the v1 heads went NaN within ~100
#            steps and kept their init): 10 arms incl. attn_rank(_rcr), ffn_indep, attn_indep_dec(_xl); report + model folders on Torch -> out/q6-<backbone>[-qtrain58]
#   bash jobs/qstage.sh rank <backbone> [qtrain58]  the candidate-aware ranker arm (attn_rank) on a backbone whose other
#            heads exist (they are skipped, resume) + its report -> out/q5-<backbone>[-qtrain58]
#   bash jobs/qstage.sh llm pilot|full             local Qwen3-14B decision teacher (count distribution per pool, A100) -> out/qt-qwen14b[-pilot]
#   bash jobs/qstage.sh dense <backbone> [teacher ...]  main experiment on dense TREC DL labels (CPU) -> out/q7-<backbone>[-teachers]
#   bash jobs/qstage.sh drank <backbone> <backbone>  candidate-aware ranking on dense graded TREC DL labels: fusion
#            baselines + per-query oracle vs residual LambdaRank/grade heads (CPU) -> out/q8-<a>-<b>
#   bash jobs/qstage.sh query <backbone> [qtrain58]  query-conditioning ablation (CPU): query features (bge-base query
#            embedding + IDF statistics; needs q_prep.sh once), then attn_anchor_dec vs its [SET] conditioned on scalars /
#            the query embedding / a deranged query's embedding (control), 5 seeds each, tests A22-A30 -> out/q9-<backbone>[-qtrain58]
#   bash jobs/qstage.sh report <backbone|all>     rebuild the report on Torch -> out/q4-<backbone>, published to wsfinal-results
#   AFTER=<jobid[:jobid]> makes the job wait for those jobs to finish OK (the input checks are then skipped).
# Resume: every stage checkpoints in work/ (encode every 1000 batches, teachers every 500, heads per arm x seed);
# if a job fails or times out, run the same command again and it continues where it stopped.
# backbone: ettin400 | ettin150 | ettin1b | qwen06 | qwen4b | qwen8b | bgem3 | gtemb   (seldev screen picked ettin400: raw MRR@10 0.670)
#           stack = stacked features of ettin400 + qwen4b (the best reranker of each family), ranking ettin400's; its jobs
#           build work/features/stack-ettin400-qwen4b from the two caches first (CPU, resumes; qtrain only)
source "$(dirname "$0")/env.sh"
feat() { case $1 in ettin400) echo ettin-reranker-400m-v1-L512;; ettin150) echo ettin-reranker-150m-v1-L512;;
                    ettin1b) echo ettin-reranker-1b-v1-L512;; qwen06) echo qwen3-reranker-0.6b-L512;;
                    qwen4b) echo qwen3-reranker-4b-L512;; qwen8b) echo qwen3-reranker-8b-L512;;
                    bgem3) echo bge-reranker-v2-m3-L512;; gtemb) echo gte-reranker-modernbert-base-L512;;
                    ettin400ml) echo ettin-reranker-400m-v1-L512-ml14-21;;
                    stack) echo stack-ettin400-qwen4b;; stack2) echo stack-ettin400-bgem3;; *) return 1;; esac; }
has() { [[ $1 == stack-* ]] || [ -s $W/work/features/$1/$2/scores.npy ]; }   # stacks are built inside their own jobs
TR=${3:-qtrain}; case $1 in teach|dense|drank|llm) TR=qtrain;; esac; SUF=$([ "$TR" = qtrain ] || echo "-$TR")
NEED=c1949db      # head/ext/apply jobs finished on code older than this are redone; finished models are reused (resume)
NEED_EXT=7402841  # ext (teaching) and apply jobs: the anchored final head (teaching + its model folder)
submit() {  # tag time stage arg   (QTIME=<h:mm:ss> overrides the time limit, capped at the partition's)
  set -- "$1" "${QTIME:-$2}" "$3" "$4"
  squeue -h -u $USER -o '%j' | grep -qx "$1" && { echo "$1: already queued"; return; }
  if [ -f $W/out/$1/job.json ] && grep -q '"rc": 0' $W/out/$1/job.json; then
    local c; c=$(grep -o '"code": "[0-9a-f]*"' $W/out/$1/job.json | cut -d'"' -f4)
    local need=$NEED; case $3 in ext|apply) need=$NEED_EXT ;; esac
    if [ "$3" = teach ] || { [ -n "$c" ] && git -C $R merge-base --is-ancestor $need $c 2>/dev/null; }; then
      echo "$1: already done (rm -rf $W/out/$1 to redo)"; return; fi
    echo "$1: finished on older code (${c:-not recorded}): redoing it; its finished models are reused"
  fi
  local file=$R/jobs/qstage.sbatch opts= mem=${CPU_MEM:-20}
  if [ "$3" != teach ] && [ "$3" != llm ]; then        # cached features only: CPU (an idle A100 gets the job cancelled, ~2 h)
    # RAM: features are memory-mapped on CPU nodes (RERANK_Q_MMAP=1), so 20 GB fits every backbone and sample
    # (n2c48m24: 48 cores, 24 GB); CPU_MEM=<GB> overrides
    opts=$(cpu_opts $mem $2) || { echo "$1: no CPU partition with ${mem} GB this account may use (reasons above; CPU_PART=<name> to force); not submitted"; return; }
    file=$R/jobs/qstage_cpu.sbatch
  fi
  rm -rf $W/out/$1
  ID=$(sbatch --parsable -J $1 --time=$2 $opts ${AFTER:+--dependency=afterok:$AFTER --kill-on-invalid-dep=yes} --export=ALL,TAG=$1,QSTAGE=$3,QARG="$4",RERANK_Q_TRAIN=$TR,QCODE=$(git -C $R rev-parse --short=7 HEAD) $file) && echo "$1 -> job $ID ($2${opts:+, $opts})"
}
case $1 in
  heads) for b in $([ "$2" = all ] && echo "ettin400 qwen4b ettin1b ettin150 qwen06 qwen8b" || echo $2); do
           f=$(feat $b) || { echo "unknown backbone $b"; exit 1; }
           has $f $TR || [ -n "$AFTER" ] || { echo "$b: no $TR cache yet (run qcache.sh)"; continue; }
           submit q1-$b$SUF 10:00:00 heads $f; done ;;
  retrain) for b in $([ "$2" = all ] && echo "ettin400 qwen4b ettin1b ettin150 qwen06 qwen8b" || echo $2); do
           f=$(feat $b) || { echo "unknown backbone $b"; exit 1; }
           has $f $TR || [ -n "$AFTER" ] || { echo "$b: no $TR cache yet (run qcache.sh)"; continue; }
           submit q6-$b$SUF $([ "$TR" = qtrain ] && echo 10:00:00 || echo 20:00:00) heads $f; done ;;   # 58k sample: ~12-20 h sequential
  teach) SPL=${2:-"qtrain calib seldev"}; H=4:00:00; [[ "$SPL" == *qtrain58* ]] && H=16:00:00; [ "$SPL" = extra ] && H=5:00:00
         for t in laya laya-typed; do submit qt-$t$([ "$SPL" = "qtrain calib seldev" ] || echo "-${SPL// /-}") $H teach "$t $SPL"; done ;;
  ext)   f=$(feat $2) || { echo "usage: qstage.sh ext <backbone> [qtrain58]"; exit 1; }
         D=$f; [ "$TR" = qtrain ] || D=$f+$TR
         [ -f $W/work/q/$D/labels_summary.json ] || [ -n "$AFTER" ] || { echo "$2: run 'qstage.sh heads $2 ${3:-}' first"; exit 1; }
         submit q2-$2$SUF 10:00:00 ext $f ;;
  apply) f=$(feat $2) || { echo "usage: qstage.sh apply <backbone>"; exit 1; }
         has $f x-scifact || [ -n "$AFTER" ] || { echo "$2: run 'qcache.sh $2 extra' first"; exit 1; }
         submit q3-$2 6:00:00 apply $f ;;
  llm)   case $2 in   # G3: local Qwen3-14B decision teacher (A100); needs the model in the HF cache (see suggestions.md)
           pilot) submit qt-qwen14b-pilot 2:00:00 llm "dl21 dl22 dl23 --shuffle" ;;       # needs q0-ettin400-trecdl
           full)  submit qt-qwen14b 8:00:00 llm "dl21 dl22 dl23 calib seldev qtrain" ;;  # after the pilot passes
           *) echo "usage: qstage.sh llm pilot|full"; exit 1 ;; esac ;;
  query) f=$(feat $2) || { echo "usage: qstage.sh query <backbone> [qtrain58]"; exit 1; }   # CPU
         has $f $TR || [ -n "$AFTER" ] || { echo "$2: no $TR cache yet (run qcache.sh)"; exit 1; }
         submit q9-$2$SUF 10:00:00 query $f ;;
  rank)  f=$(feat $2) || { echo "usage: qstage.sh rank <backbone> [qtrain58]"; exit 1; }
         D=$f; [ "$TR" = qtrain ] || D=$f+$TR
         [ -f $W/work/q/$D/labels_summary.json ] || [ -n "$AFTER" ] || { echo "$2: run 'qstage.sh heads $2 ${3:-}' first"; exit 1; }
         submit q5-$2$SUF 4:00:00 heads $f ;;
  dense) f=$(feat $2) || { echo "usage: qstage.sh dense <backbone> [teacher ...]"; exit 1; }   # main experiment (CPU)
         for s in dl21 dl22 dl23 dl19 dl20 calib seldev; do has $f $s || [ -n "$AFTER" ] || { echo "$2: no $s cache yet"; exit 1; }; done
         T="${*:3}"; submit q7-$2${T:+-${T// /-}} 6:00:00 dense "$f $T" ;;
  drank) a=$(feat $2) && b=$(feat $3) || { echo "usage: qstage.sh drank <backbone> <backbone>"; exit 1; }   # CPU
         for x in $a $b; do for s in dl19 dl20 dl21 dl22 dl23; do has $x $s || [ -n "$AFTER" ] || { echo "no $s cache for $x yet"; exit 1; }; done; done
         submit q8-$2-$3 4:00:00 drank "$a $b" ;;
  report) for b in $([ "$2" = all ] && echo "ettin400 qwen4b ettin1b ettin150 qwen06 qwen8b bgem3 gtemb stack" || echo $2); do
           f=$(feat $b) || { echo "unknown backbone $b"; exit 1; }
           [ -f $W/work/q/$f/labels_summary.json ] || { echo "$b: no heads yet"; continue; }
           rm -rf $W/out/q4-$b; submit q4-$b 2:00:00 report $f; done ;;
  *) sed -n 2,7p "$0"; exit 1 ;;
esac
