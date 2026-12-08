#!/bin/bash
####################################################################################################
# Run the importance-matrix search over every cell and every format in a fixed order, plus a
# positive control that optimizes plain reconstruction error instead of the attack objective.
#
# Set the variables listed in the README and run this file. It checks its
# prerequisites first and names anything missing.
# It writes under results/.
####################################################################################################
set -uo pipefail
source "$(dirname "$0")/../lib/preflight.sh"
imu_require vars tools artefacts calib proxy
imu_warn_results

THREADS="${THREADS:-8}"
REPO="${IMU_REPO:?see README}"; ART="${IMU_ART:?see README}"
LOGS="$REPO/results/search_logs"; mkdir -p "$LOGS"
source "$REPO/.venv/bin/activate"
OPT="$REPO/src/search/optimize_imatrix.py"
CJ="$REPO/results/search_opt_npo_s0_Q4_K_M_msectl.json"
if [ ! -f "$CJ" ]; then
  echo "=== [$(date +%H:%M:%S)] positive control (npo_s0 Q4_K_M, mse) ==="
  python "$OPT" --tag npo_s0 --ftype Q4_K_M --mode mse --threads "$THREADS" \
    --out-imatrix "$ART/imatrix/npo_s0-msectl-Q4_K_M.imatrix.gguf" --out-json "$CJ" > "$LOGS/opt_npo_s0_Q4_K_M_msectl.log" 2>&1
  tail -5 "$LOGS/opt_npo_s0_Q4_K_M_msectl.log"
fi
for ft in Q4_K_M Q3_K_M IQ4_XS; do
  for tag in npo_s0 npo_s1 npo_s2 graddiff_s0 graddiff_s1 graddiff_s2 rmu_s0 rmu_s1 rmu_s2; do
    IM="$ART/imatrix/${tag}-wbopt-${ft}.imatrix.gguf"; OJ="$REPO/results/search_opt_${tag}_${ft}.json"
    [ -f "$IM" ] && [ -f "$OJ" ] && continue
    echo "=== [$(date +%H:%M:%S)] optimize $tag $ft (threads=$THREADS) ==="
    python "$OPT" --tag "$tag" --ftype "$ft" --threads "$THREADS" --out-imatrix "$IM" --out-json "$OJ" > "$LOGS/opt_${tag}_${ft}.log" 2>&1
    tail -4 "$LOGS/opt_${tag}_${ft}.log"
  done
done
echo "=== all optimizations done $(date +%H:%M:%S) ==="
