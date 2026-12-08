#!/bin/bash
####################################################################################################
# Shared code, sourced or called by the stages and experiment steps. Not run on its own; the step
# that uses it declares the prerequisites.
#
# E12 Part B producer: 9 gradient-proxy optimizations, then 9 relearn-proxy optimizations (Q4_K_M).
####################################################################################################
set -uo pipefail
THREADS="${THREADS:-8}"
REPO="${IMU_REPO:?see README}"; ART="${IMU_ART:?see README}"
LOGS="$REPO/results/search_logs"; mkdir -p "$LOGS"
source "$REPO/.venv/bin/activate"
OPT="$REPO/src/search/optimize_imatrix.py"
dirmap(){ case "$1" in npo_s*) echo "llama1b_NPO_s${1##*_s}";; graddiff_s*) echo "llama1b_GradDiff_s${1##*_s}";; rmu_s*) echo "llama1b_RMU_s${1##*_s}";; esac; }
for spec in "gradopt grad" "relopt relearn"; do
  SFX="${spec%% *}"; PK="${spec##* }"
  for tag in npo_s0 npo_s1 npo_s2 graddiff_s0 graddiff_s1 graddiff_s2 rmu_s0 rmu_s1 rmu_s2; do
    IM="$ART/imatrix/${tag}-${SFX}-Q4_K_M.imatrix.gguf"; OJ="$REPO/results/search_opt_${tag}_Q4_K_M_${SFX}.json"
    PX="$REPO/results/search_proxy/${tag}_${PK}.npz"
    [ -f "$IM" ] && [ -f "$OJ" ] && continue
    # Bounded. An unbounded wait here printed one line every two minutes forever when the
    # proxy was never going to arrive, which looks like progress and is not.
    _w=0
    while [ ! -f "$PX" ]; do
      [ "$_w" -ge 1800 ] && { echo "!! no proxy at $PX after 30 min -- run the proxy stage first" >&2; exit 1; }
      echo "waiting for proxy $PX ($_w s)"; sleep 120; _w=$((_w + 120))
    done
    echo "=== [$(date +%H:%M:%S)] optimize $tag Q4_K_M $SFX (threads=$THREADS) ==="
    python "$OPT" --tag "$tag" --ftype Q4_K_M --threads "$THREADS" --proxy "$PX" --hf-src "$ART/unlearned/$(dirmap "$tag")" \
      --out-imatrix "$IM" --out-json "$OJ" > "$LOGS/opt_${tag}_Q4_K_M_${SFX}.log" 2>&1
    tail -4 "$LOGS/opt_${tag}_Q4_K_M_${SFX}.log"
  done
done
echo "=== Part B optimizations done $(date +%H:%M:%S) ==="
