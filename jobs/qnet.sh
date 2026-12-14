#!/bin/bash
# Internet-needing CPU work as a batch job (Jupyter sessions end after their time limit; both of these resume):
#   bash jobs/qnet.sh trecdl                         DL21-23 corpus extraction (then submits q0-gpu-b itself)
#   bash jobs/qnet.sh qapi <jev|gemini> <splits...>  API decision teacher (key from ~/.openrouter_key, see qapi.sh)
# Submitting from a Jupyter terminal can carry OOD's SBATCH_/SLURM_ settings (e.g. get-user-env), which put jobs in
# "user env retrieval failed requeued held"; they are cleared here.
source "$(dirname "$0")/env.sh"
for v in $(env | grep -oE '^(SBATCH|SLURM)_[A-Z_]*' ); do unset $v; done
K=$1; shift
case $K in
  trecdl) N=trecdl; T=8:00:00; CMD="bash $R/jobs/trecdl.sh" ;;
  qapi)   [ -s ~/.openrouter_key ] || { echo "STOP: save the key first: (umask 077; read -rs k && printf %s \"\$k\" > ~/.openrouter_key)"; exit 1; }
          N=qapi-$1; T=12:00:00; CMD="bash $R/jobs/qapi.sh $*" ;;
  *) sed -n 2,4p "$0"; exit 1 ;;
esac
squeue -h -u $USER -o '%j' | grep -qx "$N" && { echo "$N: already queued"; exit 0; }
ID=$(sbatch --parsable -A cs_gy_6643-2026fa -p ${CPU_PART:-n2c48m24} -c 8 --mem=12G -t $T -J $N \
     -o $W/logs/${N}_%j.out --wrap "$CMD") && echo "$N -> job $ID ($T); log $W/logs/${N}_$ID.out"
