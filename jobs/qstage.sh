#!/bin/bash
# LayaRanker-Q stages 1-3 on the cached frozen features (one A100 each; everything else is CPU on the Mac).
#   bash jobs/qstage.sh heads <backbone|all> [qtrain58]   labels-only heads: 5 arms (attn_hurdle, attn_indep,
#            ffn_hurdle, attn_hurdle_b2, attn_hurdle_score) x 5 seeds x 2 lrs, selected on seldev -> out/q1-<backbone>[-qtrain58]
#   bash jobs/qstage.sh teach [splits]             Laya + Laya Typed teachers (default: qtrain calib seldev) -> out/qt-<teacher>
#   bash jobs/qstage.sh ext <backbone> [qtrain58]  teacher screen, distillation, RLCD + continuations -> out/q2-<backbone>[-qtrain58]
# Resume: every stage checkpoints in work/ (encode every 1000 batches, teachers every 500, heads per arm x seed);
# if a job fails or times out, run the same command again and it continues where it stopped.
# backbone: ettin400 | ettin150 | ettin1b | qwen06 | qwen4b | qwen8b   (seldev screen picked ettin400: raw MRR@10 0.670)
source "$(dirname "$0")/env.sh"
feat() { case $1 in ettin400) echo ettin-reranker-400m-v1-L512;; ettin150) echo ettin-reranker-150m-v1-L512;;
                    ettin1b) echo ettin-reranker-1b-v1-L512;; qwen06) echo qwen3-reranker-0.6b-L512;;
                    qwen4b) echo qwen3-reranker-4b-L512;; qwen8b) echo qwen3-reranker-8b-L512;; *) return 1;; esac; }
TR=${3:-qtrain}; [ "$1" = teach ] && TR=qtrain; SUF=$([ "$TR" = qtrain ] || echo "-$TR")
submit() {  # tag time stage arg
  squeue -h -u $USER -o '%j' | grep -qx "$1" && { echo "$1: already queued"; return; }
  [ -f $W/out/$1/job.json ] && grep -q '"rc": 0' $W/out/$1/job.json && { echo "$1: already done (rm -rf $W/out/$1 to redo)"; return; }
  rm -rf $W/out/$1
  ID=$(sbatch --parsable -J $1 --time=$2 --export=ALL,TAG=$1,QSTAGE=$3,QARG="$4",RERANK_Q_TRAIN=$TR $R/jobs/qstage.sbatch) && echo "$1 -> job $ID ($2)"
}
case $1 in
  heads) for b in $([ "$2" = all ] && echo "ettin400 qwen4b ettin1b ettin150 qwen06 qwen8b" || echo $2); do
           f=$(feat $b) || { echo "unknown backbone $b"; exit 1; }
           [ -s $W/work/features/$f/$TR/scores.npy ] || { echo "$b: no $TR cache yet (run qcache.sh)"; continue; }
           submit q1-$b$SUF 10:00:00 heads $f; done ;;
  teach) SPL=${2:-"qtrain calib seldev"}; H=4:00:00; [[ "$SPL" == *qtrain58* ]] && H=16:00:00
         for t in laya laya-typed; do submit qt-$t$([ "$SPL" = "qtrain calib seldev" ] || echo "-${SPL// /-}") $H teach "$t $SPL"; done ;;
  ext)   f=$(feat $2) || { echo "usage: qstage.sh ext <backbone> [qtrain58]"; exit 1; }
         D=$f; [ "$TR" = qtrain ] || D=$f+$TR
         [ -f $W/work/q/$D/labels_summary.json ] || { echo "$2: run 'qstage.sh heads $2 ${3:-}' first"; exit 1; }
         submit q2-$2$SUF 10:00:00 ext $f ;;
  *) sed -n 2,7p "$0"; exit 1 ;;
esac
