# Sourced by every script: paths, and `py` = Python inside the CUDA container with our venv.
R=/scratch/$USER/wsfinal-hpc          # this repo (code, runs.tsv, jobs)
W=/scratch/$USER/wsfinal              # work area: data/, work/, configs/, venv/, logs/
SIF=/share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif
OVL=/scratch/$USER/overlays/overlay.ext3     # the existing Python overlay (mounted read-only; our packages live in $W/venv)
export HF_HOME=/scratch/$USER/hf-cache PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export GIT_TERMINAL_PROMPT=0          # git must never stop and ask for a password
export SINGULARITY_TMPDIR=/scratch/$USER/singularity-tmp SINGULARITY_CACHEDIR=/scratch/$USER/singularity-cache
# Inside the container the overlay's Python is on PATH only after /ext3/env.sh (the NYU overlay convention).
INIT='[ -f /ext3/env.sh ] && source /ext3/env.sh; export PATH=/ext3/miniconda3/bin:$PATH'
box() { singularity exec --nv --pwd $W --overlay $OVL:ro $SIF bash -c "$INIT; $1"; }
py() { singularity exec --nv --pwd $W --overlay $OVL:ro $SIF env PYTHONPATH=$R/code/src $W/venv/bin/python "$@"; }
rerank() { py -s -m rerank --config $W/configs/pilot.toml "$@"; }

# Jobs that only read cached features (heads, teaching, transfer, reports) run on CPU nodes: the cluster cancels jobs
# that hold an A100 at low utilisation (~2 h; NYU low-GPU-utilisation policy), which our small heads always were.
cpu_opts() {  # mem_gb -> "-p <partition> -c <cores> --mem=<GB>G": CPU_PART if set, else the first CPU-only partition
  # (no GRES) with enough memory that accepts this account (sbatch --test-only); cached for this shell in $CPU_OPTS
  [ -n "$CPU_OPTS" ] && [ "${CPU_OPTS##*--mem=}" = "$1G" ] && { echo "$CPU_OPTS"; return; }
  local p c m
  for p in ${CPU_PART:-$(sinfo -h -o '%P %G' | awk '$2 ~ /null/ {gsub(/\*/, "", $1); print $1}' | sort -u)}; do
    c=$(sinfo -h -p $p -o '%c' | sort -n | tail -1); m=$(sinfo -h -p $p -o '%m' | sort -n | tail -1)
    [ -n "$c" ] && [ -n "$m" ] || continue
    [ $(( m / 1024 )) -ge $(( $1 + 4 )) ] || continue
    c=$(( c > 32 ? 32 : c ))
    sbatch --test-only -A cs_gy_6643-2026fa -p $p -c $c --mem=$1G --time=20:00:00 --wrap=true > /dev/null 2>&1 || continue
    CPU_OPTS="-p $p -c $c --mem=$1G"; echo "$CPU_OPTS"; return
  done
  return 1
}
