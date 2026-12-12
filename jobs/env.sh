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
secs() {  # Slurm time (M, M:S, H:M:S, D-H, D-H:M, D-H:M:S) -> seconds
  local s=$1 d=0 a b c; [[ $s == *-* ]] && { d=${s%%-*}; s=${s#*-}; }
  IFS=: read -r a b c <<< "$s"
  if [ $d -gt 0 ] && [ -z "$b" ]; then echo $(( d*86400 + 10#$a*3600 ))
  elif [ -z "$b" ]; then echo $(( 10#$a*60 )); elif [ -z "$c" ]; then echo $(( d*86400 + 10#$a*60 + 10#$b ))
  else echo $(( d*86400 + 10#$a*3600 + 10#$b*60 + 10#$c )); fi; }
cpu_opts() {  # mem_gb [time] -> "-p <partition> -c <cores> --mem=<GB>G --time=<T>" for a CPU job
  # CPU_PART if set, else every partition without GRES; the first with nodes of >= 14 GB (the request is cut to fit smaller nodes) that accepts this
  # account (sbatch --test-only) wins. The time is capped at the partition's limit (jobs resume when resubmitted).
  # Why each partition was skipped goes to stderr.
  local want=$1 t=${2:-20:00:00} p c m l tt err g
  for p in ${CPU_PART:-$(sinfo -h -o '%P %G' | awk '$2 ~ /null/ {gsub(/\*/, "", $1); print $1}' | sort -u)}; do
    c=$(sinfo -h -p $p -o '%c' | sort -n | tail -1); m=$(sinfo -h -p $p -o '%m' | sort -n | tail -1)
    l=$(sinfo -h -p $p -o '%l' | head -1)
    [ -n "$c" ] && [ -n "$m" ] || { echo "  cpu_opts: $p: no nodes listed" >&2; continue; }
    g=$want                          # features are memory-mapped on CPU nodes: smaller nodes get a smaller request (>= 12 GB)
    [ ${m%%+*} -ge $(( (g + 1) * 1024 )) ] || g=$(( ${m%%+*} / 1024 - 2 ))
    [ $g -ge 12 ] || { echo "  cpu_opts: $p: nodes have ${m%%+*} MB, under the 14 GB a job needs" >&2; continue; }
    c=$(( ${c%%+*} > 48 ? 48 : ${c%%+*} )); tt=$t
    case $l in infinite|UNLIMITED|"") ;; *) [ $(secs $l) -lt $(secs $t) ] && tt=$l ;; esac
    err=$(sbatch --test-only -A cs_gy_6643-2026fa -p $p -c $c --mem=${g}G --time=$tt --wrap=true 2>&1) \
      || { echo "  cpu_opts: $p: $(echo "$err" | tail -1)" >&2; continue; }
    echo "-p $p -c $c --mem=${g}G --time=$tt"; return
  done
  return 1
}
