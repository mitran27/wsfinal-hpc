#!/bin/bash
# Inside a qbatch job: run each step of $BATCH in this one GPU allocation (see qbatch.sh).
source "$(dirname "$0")/env.sh"
RC=0
while IFS='|' read -r kind tag a b; do
  echo "=== step $tag ($(date))"
  if [ $kind = cache ]; then
    TAG=$tag QSETS="$a" QSPLITS="$b" bash $R/jobs/qcache_job.sh < /dev/null || { RC=1; echo "=== step $tag FAILED"; }
  else
    TAG=$tag QSTAGE=llm QARG="$a" bash $R/jobs/qstage_job.sh < /dev/null || { RC=1; echo "=== step $tag FAILED"; }
  fi
done < "$BATCH"
echo "=== all steps done rc=$RC ($(date))"
exit $RC
