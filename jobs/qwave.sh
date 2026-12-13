#!/bin/bash
# LayaRanker-Q wave 3 in four phases. Start a phase, wait for its jobs, run the check, paste the check to Claude,
# and start the next phase only when the check says so (or after a correction).
# GPU only where a backbone or the Laya teacher runs (q0 caches, qt teacher scores); heads, teaching, transfer and
# reports read cached features and run on CPU nodes (jobs/env.sh cpu_opts): an A100 held at low utilisation gets the
# job cancelled after ~2 h. First time: bash jobs/qwave.sh probe  (30-min CPU test).
#   bash jobs/qwave.sh 1      HEADS: trainer v2 on Ettin-400m and Qwen3-4B (10 arms each), the stacked backbone's heads
#                             (h = [h_Ettin400 ; h_Qwen4B ; z_Qwen4B], Ettin's ranking); meanwhile the caches and Laya
#                             teacher scores later phases need (transfer pools; BGE-M3 and GTE caches)       ~18 A100 h
#   bash jobs/qwave.sh 2      TEACHING: on Ettin-400m, Qwen3-4B and the stack, Laya teaches how a decision model
#                             behaves (answer or abstain, how many are relevant, where to cut -- never relevance or
#                             order); the other screened rerankers teach the same as a separate arm; RLCD; the final
#                             head (width 512, 2 blocks) on the stack; each against a matched continuation; a report
#                             right after. Meanwhile: heads on eight more backbone samples (Ettin-1B/150M,
#                             Qwen3-0.6B/8B, Ettin/Qwen on all 58k training queries, BGE-M3, GTE)             ~30 A100 h
#   bash jobs/qwave.sh 3      FINAL ARCHITECTURE + TRANSFER: anchored head taught by Laya; the stack's final model folder
#                             (out/q3-stack/bundles/stack-ettin400-qwen4b/distill_dec-xl-ens, with decisions_eval.md)
#                             and transfer / dense / hybrid pools for the stack, Ettin, Qwen; teaching on the rest ~18 A100 h
#   bash jobs/qwave.sh 4      TRANSFER on the other backbones                                                  ~4 A100 h
#   bash jobs/qwave.sh check [1-4]   state and health of each phase's jobs (heads trained, no NaN steps, gates, key
#                             tests, final folder); ends with a verdict line. Results: bash jobs/pack.sh (+ bundles)
# Every phase is safe to re-run: finished jobs are skipped, queued ones reused, failed ones resubmitted (they resume);
# a prerequisite still running from an earlier phase becomes a Slurm dependency.
# Ranking: by Ettin-400m's order. The six rerankers' vote lost to Ettin-400m alone on seldev MRR@10 (0.661 vs 0.670)
# and dev (0.649 vs 0.656), with +0.01 nDCG@10 on TREC DL only (CPU probe), so no vote-taught ranker is trained
# (RERANK_Q_VOTE=1 would add it); the report still compares the votes (R1/R2, CPU) and the labels-trained
# candidate-aware rankers (on the stack: a fusion of both rerankers learnt from labels) are the data-driven ranking test.
# Needs: bash jobs/q_prep.sh once. Laya teacher scores on qtrain/calib/seldev come from the earlier qt-laya* jobs.
source "$(dirname "$0")/env.sh"
cd $R
jid() { squeue -h -u $USER -n "$1" -o %i | head -1; }                     # queued/running job of that name, or empty
dep() { local d=""; for i in "$@"; do [ -n "$i" ] && d="${d:+$d:}$i"; done; echo "$d"; }
go() { local tag=$1; shift; "$@" 2>&1 | sed "s/^/  /" >&2; jid $tag; }     # submit (messages to stderr), print its id
OTHER="ettin1b ettin150 qwen06 qwen8b"

p1() {
  echo "== phase 1: heads (Ettin-400m, Qwen3-4B, stack) + caches and teachers for later phases"
  for b in ettin400 qwen4b; do AFTER= go q6-$b bash jobs/qstage.sh retrain $b > /dev/null; done
  AFTER= go q1-stack bash jobs/qstage.sh heads stack > /dev/null
  for b in ettin400 qwen4b; do AFTER= go q0-$b-extra bash jobs/qcache.sh $b extra > /dev/null; done
  for b in bgem3 gtemb; do AFTER= go q0-$b bash jobs/qcache.sh $b > /dev/null; done
  bash jobs/qstage.sh teach extra
}
p2() {
  echo "== phase 2: teaching on Ettin-400m, Qwen3-4B, stack + heads on the other backbones"
  AFTER=$(jid q6-ettin400) go q2-ettin400 bash jobs/qstage.sh ext ettin400 > /dev/null
  AFTER=$(jid q6-qwen4b) go q2-qwen4b bash jobs/qstage.sh ext qwen4b > /dev/null
  AFTER=$(jid q1-stack) go q2-stack bash jobs/qstage.sh ext stack > /dev/null
  for b in $OTHER; do AFTER= go q6-$b bash jobs/qstage.sh retrain $b > /dev/null; done
  for b in ettin400 qwen4b; do AFTER= go q6-$b-qtrain58 bash jobs/qstage.sh retrain $b qtrain58 > /dev/null; done
  for b in bgem3 gtemb; do AFTER=$(jid q0-$b) go q1-$b bash jobs/qstage.sh heads $b > /dev/null; done
  for b in $OTHER bgem3 gtemb; do AFTER= go q0-$b-extra bash jobs/qcache.sh $b extra > /dev/null; done
  for b in $OTHER bgem3 gtemb; do AFTER= go q0-$b-qtrain58 bash jobs/qcache.sh $b qtrain58 > /dev/null; done   # 58k sample
  AFTER= go q1-stack2 bash jobs/qstage.sh heads stack2 > /dev/null        # second stack: Ettin-400m + BGE-M3 (CPU)
}
p3() {
  echo "== phase 3: final architecture + transfer (stack, Ettin-400m, Qwen3-4B) + teaching on the other backbones"
  local x=$W/work/features
  # the final head is now the anchored one (phase 2: A16/A17 won on DL on every backbone): teaching of it on the three
  # main backbones (finished teaching runs are reused; only the anchored head's runs train)
  for b in ettin400 qwen4b stack; do AFTER= go q2-$b bash jobs/qstage.sh ext $b > /dev/null; done
  if [ -z "$(jid q0-ettin400-extra)$(jid q0-qwen4b-extra)" ] && ! { [ -s $x/ettin-reranker-400m-v1-L512/x-scifact/scores.npy ] &&
       [ -s $x/qwen3-reranker-4b-L512/x-scifact/scores.npy ]; }; then
    echo "  q3-stack: the Ettin/Qwen transfer caches are missing; rerun phase 1 (its qcache jobs resume)"
  else
    AFTER=$(dep $(jid q0-ettin400-extra) $(jid q0-qwen4b-extra) $(jid q2-stack) $(jid q6-ettin400)) \
      go q3-stack bash jobs/qstage.sh apply stack > /dev/null
  fi
  for b in ettin400 qwen4b; do AFTER=$(dep $(jid q0-$b-extra) $(jid q2-$b)) go q3-$b bash jobs/qstage.sh apply $b > /dev/null; done
  for b in $OTHER; do AFTER=$(jid q6-$b) go q2-$b bash jobs/qstage.sh ext $b > /dev/null; done
  for b in bgem3 gtemb; do AFTER=$(jid q1-$b) go q2-$b bash jobs/qstage.sh ext $b > /dev/null; done
  for b in ettin400 qwen4b; do AFTER=$(jid q6-$b-qtrain58) go q2-$b-qtrain58 bash jobs/qstage.sh ext $b qtrain58 > /dev/null; done
  for b in $OTHER bgem3 gtemb; do AFTER=$(jid q0-$b-qtrain58) go q6-$b-qtrain58 bash jobs/qstage.sh retrain $b qtrain58 > /dev/null; done
  AFTER=$(jid q1-stack2) go q2-stack2 bash jobs/qstage.sh ext stack2 > /dev/null
}
p4() {
  echo "== phase 4: transfer on the other backbones"
  for b in $OTHER bgem3 gtemb; do AFTER=$(dep $(jid q0-$b-extra) $(jid q2-$b)) go q3-$b bash jobs/qstage.sh apply $b > /dev/null; done
  for b in $OTHER bgem3 gtemb; do AFTER=$(jid q6-$b-qtrain58) go q2-$b-qtrain58 bash jobs/qstage.sh ext $b qtrain58 > /dev/null; done
  AFTER=$(jid q2-stack2) go q3-stack2 bash jobs/qstage.sh apply stack2 > /dev/null
}
probe() {  # 30-minute CPU-only job: container, PyTorch threads, a memory-mapped read of the largest training cache
  local o; o=$(cpu_opts 20 0:30:00) || { echo "no CPU partition this account may use (reasons above); paste this and: sinfo -s"; return 1; }
  sbatch -J qprobe-cpu -A cs_gy_6643-2026fa $o --output=$W/logs/%x_%j.out --wrap "source $R/jobs/env.sh
    echo node \$(hostname) cores \$(nproc) mem \$(free -g | awk '/Mem/{print \$2}') GB
    OMP_NUM_THREADS=\${SLURM_CPUS_PER_TASK} RERANK_DEVICE=cpu py $R/jobs/qprobe.py $W/work && echo PROBE OK || echo PROBE FAILED" \
    && echo "probe submitted with $o; in ~10 min:  tail -n 6 \$(ls -t $W/logs/qprobe-cpu_*.out | head -1)"
}
check() {
  squeue -h -u $USER -o '%j %T %M' > $W/logs/queue.txt 2>/dev/null
  used=$(sshare -n --format=GrpTRESRaw%160 --account=cs_gy_6643-2026fa 2>/dev/null | grep -o 'gres/gpu=[0-9]*' | head -1 | cut -d= -f2)
  py $R/jobs/qcheck.py $W $W/logs/queue.txt "${used:-}" "${1:-all}"
}

case $1 in
  1|2|3|4) ;;
  check) check $2; exit ;;
  probe) probe; exit ;;
  *) awk 'NR > 1 && /^#/ {print; next} NR > 1 {exit}' "$0"; exit 1 ;;
esac
if [ ! -s $W/work/external/scifact/passages.tsv ]; then          # transfer bundle ships in this repo (inputs/xbundle)
  mkdir -p $W/work/external $W/work/candidates
  cp -r $R/inputs/xbundle/external/. $W/work/external/ && cp $R/inputs/xbundle/candidates/*.tsv $W/work/candidates/ \
    && echo "transfer bundle installed: $(ls $W/work/external | wc -l) collections"
fi
[ -s $W/work/external/scifact/passages.tsv ] || { echo "STOP: transfer bundle missing (git pull?)"; exit 1; }
p$1
for t in $(squeue -h -u $USER -t PENDING -o %j | grep -E '^q[0-9t]-'); do bash jobs/publish.sh $t SUBMITTED "" nopush; done
bash jobs/publish.sh --push
echo; squeue -u $USER -o '%.10i %.24j %.8T %.10M %.10l %R' | grep -E "JOBID| q[0-9t]-"
echo "when these jobs have finished:  bash jobs/qwave.sh check $1"
