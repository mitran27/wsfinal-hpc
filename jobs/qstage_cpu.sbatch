#!/bin/bash
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=/scratch/%u/wsfinal/logs/%x_%j.out
# CPU variant of qstage.sbatch (heads, teaching, transfer, reports: cached features only, no GPU).
# Submitted by jobs/qstage.sh, which adds the partition, cores and memory (cpu_opts).
# This file is frozen at submit time; it pulls the repo when the job STARTS and runs jobs/qstage_job.sh,
# so code and runs.tsv can still be changed on GitHub until then.
R=/scratch/$USER/wsfinal-hpc
cd $R && git pull -q --rebase || echo "WARNING: git pull failed, using local copy"
echo "repo at $(git -C $R log --oneline -1)"
exec bash $R/jobs/qstage_job.sh
