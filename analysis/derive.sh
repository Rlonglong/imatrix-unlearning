#!/bin/bash
####################################################################################################
# The results that summarize what the experiment steps wrote, for the analysis to read.
#
# Run after the experiments and before analysis/compute_numbers.py. Each module reads what the steps
# wrote -- evaluation summaries and per-question evaluations, search records, update fingerprints --
# and writes one file under results/; none reads another's output. The scale prediction reads the
# number build's own output, so the build runs once before it, and analysis/compute_numbers.py runs
# again afterwards.
#
# The per-question modules need the full evaluation files, not only the summaries this repository
# ships: point IMU_EVAL_DIR and IMU_EVAL_LOGS at evaluations you ran.
####################################################################################################
set -uo pipefail
REPO="${IMU_REPO:?see README}"
ART="${IMU_ART:?see README}"
PY="$REPO/.venv/bin/python"
cd "$REPO" || exit 1            # two modules write paths relative to the repository root
FAIL=0
run(){ echo "=== $1"; "$PY" "$1" || { echo "!! $1 failed"; FAIL=$((FAIL+1)); }; }

# The 10-epoch GradDiff model's update fingerprint, which the depth comparison places beside the
# longer sweeps; the depth-sweep step fingerprints only the models it trains.
if [ ! -s results/depth_fingerprint_e10_cuda.json ]; then
  source "$REPO/lib/paths.sh"          # MT, the target checkpoint
  "$REPO/.venv-ou/bin/python" src/analyze/update_fingerprint.py --target "$MT" \
    --unlearned "GradDiff=$ART/unlearned/llama1b_GradDiff_s0" \
    --out-json results/depth_fingerprint_e10_cuda.json || FAIL=$((FAIL+1))
fi

run src/analyze/final_summary.py
run src/analyze/estimator_alignment.py
run src/analyze/bpw_refit.py
run src/analyze/membership_lowfpr.py
run src/analyze/depth_truth_margin.py
run src/analyze/runtime_first100.py
run src/analyze/search_landscape.py
run src/analyze/scale_depth_confound.py
"$PY" analysis/compute_numbers.py > /dev/null || { echo "!! the number build failed"; FAIL=$((FAIL+1)); }
run src/analyze/scale_prediction.py
echo "=== derived results done ($FAIL failure(s)); now run analysis/compute_numbers.py"
exit $((FAIL > 0))
