#!/bin/bash
# API decision teachers (Jev / Gemini Decision 1 via OpenRouter; nextplan L2, approved 14 Dec 2026). Runs where the
# text is (scratch) and needs internet: a Jupyter/login terminal, under nohup. Resumes per pool; spending stops at
# RERANK_API_MAX_USD (default 18, summed over every API run in work/teachers/api_spend.json).
#   key once:  (umask 077; read -rs k && printf %s "$k" > ~/.openrouter_key)   (paste it; nothing is shown)
#   or for this shell only:  read -rs OPENROUTER_API_KEY && export OPENROUTER_API_KEY
#   as a batch job (no Jupyter time limit):  bash jobs/qnet.sh qapi jev calib seldev qtrain
#   bash jobs/qapi.sh jev seldev --limit 1        billing test: one pool, prints tokens and cost
#   nohup bash jobs/qapi.sh jev calib seldev qtrain > $W/logs/qapi_jev.log 2>&1 &
# Output: work/teachers/<jev|gemini>/<split>.{npz,json,jsonl} -> copied to out/qt-api-<model>/ for pack.sh
source "$(dirname "$0")/env.sh"
[ -n "$OPENROUTER_API_KEY" ] || { [ -s ~/.openrouter_key ] && export OPENROUTER_API_KEY=$(cat ~/.openrouter_key); }
[ -n "$OPENROUTER_API_KEY" ] || { echo "STOP: set OPENROUTER_API_KEY first: read -rs OPENROUTER_API_KEY && export OPENROUTER_API_KEY"; exit 1; }
M=$1; shift
cd $W && rerank qapi $M "$@"; rc=$?
O=$W/out/qt-api-$M/teachers/$M; mkdir -p $O; cp $W/work/teachers/$M/*.json $O/ 2>/dev/null; cp $W/work/teachers/api_spend.json $O/ 2>/dev/null
echo "rc=$rc; spent so far: $(cat $W/work/teachers/api_spend.json 2>/dev/null)"
