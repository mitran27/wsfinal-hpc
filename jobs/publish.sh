#!/bin/bash
# Push one job's status and small results to the PRIVATE repo mitran27/wsfinal-results (clone at $RES, deploy key).
#   bash jobs/publish.sh <tag> [STATE]      STATE: SUBMITTED | STARTED | DONE | FAILED (default: from out/<tag>/job.json)
#   bash jobs/publish.sh --all              every out/q*/ folder (first upload of finished jobs)
# Published: job.json, the log tail, JSON summaries, report tables/figures (all < 20 MB). Never passage text or caches.
# Without internet (some compute nodes) the commit stays local: run  bash jobs/sync_results.sh  on the login node.
source "$(dirname "$0")/env.sh"
RES=${RES:-/scratch/$USER/wsfinal-results}; LOCK=$RES.lock
TO=60; TRIES=3; [ -n "$QUICK" ] && { TO=20; TRIES=1; }          # inside a GPU job: one short attempt
[ -d $RES/.git ] || { echo "publish: $RES not set up (see README: results repo), skipping"; exit 0; }
[ "$1" = --all ] && { for d in $W/out/q*/; do bash $0 $(basename $d) "" nopush; done; bash $0 --push; exit; }

for i in $(seq 1 60); do                                   # one publisher at a time
  mkdir $LOCK 2>/dev/null && break
  [ -n "$(find $LOCK -maxdepth 0 -mmin +10 2>/dev/null)" ] && rmdir $LOCK 2>/dev/null
  sleep 5
done
trap 'rmdir $LOCK 2>/dev/null' EXIT
cd $RES || exit 0
timeout $TO git pull -q --rebase origin main 2>/dev/null || true

if [ "$1" != --push ]; then
  TAG=$1; STATE=$2; O=$W/out/$TAG; D=$RES/jobs/$TAG
  if [ -z "$STATE" ]; then
    if [ -f $O/job.json ]; then grep -q '"rc": 0' $O/job.json && STATE=DONE || STATE=FAILED; else STATE=RUNNING; fi
  fi
  mkdir -p $D $RES/status
  if [ -d $O ]; then
    cp $O/job.json $D/ 2>/dev/null
    [ -f $O/train.log ] && tail -n 120 $O/train.log | cut -c1-400 > $D/log_tail.txt
    ( cd $O && find . \( -name labels_summary.json -o -name extensions.json -o -name apply.json -o -name pick.json \
        -o -name screen.json -o -name init.json -o -path './meta/*.json' -o -name 'extra_stats.json' \) -size -20M 2>/dev/null ) |
      while read -r f; do mkdir -p "$D/$(dirname "$f")"; cp "$O/$f" "$D/$f"; done
    if [ -d $O/report ]; then                                  # report tables + figures, per backbone dir
      ( cd $O/report && find . -type f \( -name '*.md' -o -name '*.json' -o -name '*.png' \) -size -20M ) |
        while read -r f; do mkdir -p "$RES/reports/$(dirname "$f")"; cp "$O/report/$f" "$RES/reports/$f"; done
    fi
  fi
  H=$(grep -o '"a100_hours": [0-9.]*' $O/job.json 2>/dev/null | cut -d' ' -f2)
  LAST=$(grep -v '^\s*$' $O/train.log 2>/dev/null | tail -n 1 | sed -E 's/ +/ /g' | cut -c1-110)
  echo "$STATE | $TAG | $(date '+%m-%d %H:%M') | job ${SLURM_JOB_ID:-$(squeue -h -u $USER -n $TAG -o %i | head -1)} | ${H:+${H}h} | $LAST" > $RES/status/$TAG.txt
fi
{ echo "# LayaRanker-Q jobs (updated $(date '+%F %H:%M %Z'))"; echo; echo '```'; cat $RES/status/*.txt 2>/dev/null | sort -t'|' -k2; echo '```'
  echo; echo "## Slurm queue at that moment"; echo; echo '```'; squeue -u $USER -o '%.10i %.26j %.8T %.10M %.10l %R' 2>/dev/null; echo '```'
  echo; echo "## GPU budget"; echo; sshare -n --format=GrpTRESRaw%160 --account=cs_gy_6643-2026fa 2>/dev/null | grep -o 'gres/gpu=[0-9]*' | head -1 |
    awk -F= '{printf "account used %.1f A100 h of 500 (left %.1f), including cv5 jobs\n", $2/60, 500-$2/60}'; } > $RES/STATUS.md
[ "$3" = nopush ] && exit 0
git add -A && git commit -qm "${STATE:-sync} ${TAG:-all} $(date +%m%d_%H%M)" > /dev/null 2>&1
for i in $(seq 1 $TRIES); do
  timeout $TO git push -q origin main 2>/dev/null && { echo "published ${STATE:-} ${TAG:-} to wsfinal-results"; exit 0; }
  [ $i -lt $TRIES ] && { timeout $TO git pull -q --rebase origin main 2>/dev/null; sleep 10; }
done
echo "publish: push failed (no internet here?); committed locally, run: bash $R/jobs/sync_results.sh"; exit 0
