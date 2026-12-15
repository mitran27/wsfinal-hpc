#!/bin/bash
# Larger LLM decision teachers on Modal (H100s). Run in a Jupyter terminal (needs internet); ~10-40 min per model,
# mostly the first weight download (later runs load from the private volume `wsfinal-teach`).
#   bash jobs/qmodal.sh setup                 once: install the modal client into the venv and log in (browser link)
#   bash jobs/qmodal.sh <model> [N]           qwen3-8b | qwen3-32b | qwen2.5-72b | llama3.3-70b  (N = smoke run, N pools/split)
#   bash jobs/qmodal.sh fetch <model> [N]     rebuild the outputs from the volume if the terminal died mid-run
# Pools: DL21-23 + shuffled DL21, Ettin-400m top 32 (same as the cluster Qwen3-14B teacher), exported once to
# work/teachers/modal_pools.jsonl; the text goes to Modal only as the function argument (approved 14 Dec 2026).
# Output work/teachers/<model>/{dl21,dl22,dl23,dl21-shuf}.{npz,json}; then: qstage.sh dense <backbone> <model> ...
source "$(dirname "$0")/env.sh"
P=$W/work/teachers/modal_pools.jsonl
case $1 in
  setup) py -m pip install -q "modal>=1.0,<2" && py -m modal --version && py -m modal token new ;;
  fetch) py -m modal run $R/modal/teach.py::fetch --model $2 --pools $P --out $W/work/teachers --limit ${3:-0} ;;
  qwen3-8b|qwen3-32b|qwen2.5-72b|llama3.3-70b)
    [ -s $P ] || rerank qexport dl21 dl22 dl23 --shuffle dl21 --out $P || exit 1
    py -m modal run --detach $R/modal/teach.py::main --model $1 --pools $P --out $W/work/teachers --limit ${2:-0} ;;
  *) sed -n '2,9p' "$0"; exit 1 ;;
esac
