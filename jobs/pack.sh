#!/bin/bash
# Small results zip for download: reports (tables, results.json, figures), JSON summaries, logs, job status.
# No head outputs or caches. Usage: bash jobs/pack.sh   ->  ~/qresults.zip  (download it in OOD Files)
#        bash jobs/pack.sh bundles  ->  ~/qbundles.zip: the usable model folders (heads, calibration, calib export)
source "$(dirname "$0")/env.sh"
cd $W/out || exit 1
if [ "$1" = bundles ]; then
  rm -f ~/qbundles.zip; find q*/bundles -type f 2>/dev/null | zip -0 -q ~/qbundles.zip -@; ls -lh ~/qbundles.zip; exit 0
fi
{ echo "# status $(date '+%F %H:%M')"; for d in q*/; do d=${d%/}
    if [ -f $d/job.json ]; then grep -q '"rc": 0' $d/job.json && s=DONE || s=FAILED; else s=RUNNING/KILLED; fi
    printf '%-28s %-14s %s\n' $d $s "$(grep -o '"a100_hours": [0-9.]*' $d/job.json 2>/dev/null | cut -d' ' -f2)"; done
  echo; squeue -u $USER -o '%.10i %.26j %.8T %.10M %.10l %R'
  sshare -n --format=GrpTRESRaw%160 --account=cs_gy_6643-2026fa | grep -o 'gres/gpu=[0-9]*' | awk -F= '{printf "account GPU used %.1f h of 500\n", $2/60}'
} > status.txt 2>/dev/null
rm -f ~/qresults.zip
{ echo status.txt; find q*/ -type f -size -20M \( -name job.json -o -name train.log -o -name 'report_*.txt' -o -name labels_summary.json -o -name history.json -o -name meta.json \
    -o -name extensions.json -o -name apply.json -o -name pick.json -o -name screen.json -o -name init.json -o -path '*/meta/*.json' \
    -o -path '*/report/*' -o -path '*/dense/*' -o -path '*/drank/*' -o -path '*/latency/*' -o -path '*/teachers/*.json' \); } | zip -0 -q ~/qresults.zip -@
ls -lh ~/qresults.zip
