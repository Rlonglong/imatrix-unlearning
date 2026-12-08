#!/bin/bash
####################################################################################################
# 07  Checks on the file -- Section 6.1; Appendix H
#
# The two checks a consumer can run on the quantized file alone, the error budget and the sharing
# identity, against both attackers.
#
# usage:  bash experiments/07_file_checks.sh <step> [arguments]
#         bash experiments/07_file_checks.sh                    lists the steps
#
# Set the variables listed in the README first. Each step checks its prerequisites before doing
# any work and names what is missing, including a step that has to run first.
# Run after the files numbered below 07: some of these steps read what they write.
#
# Steps, in the order they can run:
#   max-effort-attack           E64
#   error-budget-point          E65
#   error-budget-sweep          E66
#   error-budget-third-method   E67
#   error-budget-tight          E68
#   sharing-invariant           E69
#   joint-constraint            E70
#   no-forget-set-under-checks  E71
#   quality-checks              E72
####################################################################################################
set -uo pipefail
source "$(dirname "$0")/../lib/preflight.sh"

####################################################################################################
# E64  max-effort-attack
#
# The strongest configuration tested, not an upper bound: how far does recovery go when the budget
# is spent freely and detectability is ignored?
#
# It writes under results/.
####################################################################################################
step_max_effort_attack() (
set -uo pipefail
imu_require vars tools artefacts calib target proxy
imu_warn_results

REPO="${IMU_REPO:?see README}"; ART="${IMU_ART:?see README}"
# torch device for the harness-side work. mps is what the reported runs used;
# set DEVICE=cuda or DEVICE=cpu on another host.
DEVICE="${DEVICE:-mps}"
LC="${IMU_LLAMACPP:?see README}"; E="${IMU_OU}/saves/eval"
LOGS="$REPO/results/max_effort_attack_logs"; mkdir -p "$LOGS"; PY="$REPO/.venv/bin/python"; PYOU="$REPO/.venv-ou/bin/python"
export HF_HOME="${IMU_HF_CACHE:?see README}" TOKENIZERS_PARALLELISM=false PYTORCH_ENABLE_MPS_FALLBACK=1
TH="${THREADS:-8}"; TAGS="${1:-npo_s0 graddiff_s0 rmu_s0}"
dirmap(){ case "$1" in npo_s*) echo "llama1b_NPO_s${1##*_s}";; graddiff_s*) echo "llama1b_GradDiff_s${1##*_s}";; rmu_s*) echo "llama1b_RMU_s${1##*_s}";; esac; }
ok(){ [ -s "$1/model.safetensors" ]; }
CHK="blk.3.ffn_up.weight blk.5.attn_q.weight blk.4.ffn_down.weight blk.0.attn_v.weight"
for tag in $TAGS; do
  WU="$ART/unlearned/$(dirmap "$tag")"; BF="$ART/gguf/${tag}-BF16.gguf"; NAME="q_${tag}_Q4_K_M_maxeffort"
  PX="$REPO/results/search_proxy/${tag}_grad.npz"
  IM="$ART/imatrix/${tag}-maxeffort-Q4_K_M.imatrix.gguf"; OJ="$REPO/results/search_opt_${tag}_Q4_K_M_maxeffort.json"
  [ -f "$PX" ] || { echo "=== [$(date +%H:%M:%S)] $tag forget gradient ==="
    "$PYOU" "$REPO/src/search/forget_gradient.py" --model "$WU" --out "$PX" --device "$DEVICE" --dtype float32 --batch 4 > "$LOGS/grad_${tag}.log" 2>&1 || { echo "!! grad failed"; continue; }; }
  if [ ! -f "$IM" ] || [ ! -f "$OJ" ]; then
    echo "=== [$(date +%H:%M:%S)] $tag MAX-EFFORT optimize (threads=$TH) ==="
    "$PY" "$REPO/src/search/optimize_imatrix.py" --tag "$tag" --ftype Q4_K_M --threads "$TH" \
      --proxy "$PX" --hf-src "$WU" --no-oracle --anchor-mode max --k-es 64 --restarts 1 \
      --out-imatrix "$IM" --out-json "$OJ" > "$LOGS/opt_${tag}.log" 2>&1 || { echo "!! $tag optimize failed"; tail -4 "$LOGS/opt_${tag}.log"; continue; }
  fi
  G="$ART/gguf/${tag}-Q4_K_M-maxeffort.gguf"
  [ -f "$G" ] || "$LC/build-cpu/bin/llama-quantize" --imatrix "$IM" "$BF" "$G" Q4_K_M "$TH" > "$LOGS/quant_${tag}.log" 2>&1
  "$PY" "$REPO/src/imat/ggml_quant.py" verify "$BF" "$G" "$IM" $CHK > "$LOGS/verify_${tag}.log" 2>&1
  grep -q "^ALL_EQUAL" "$LOGS/verify_${tag}.log" || { echo "!! $tag byte-equality MISMATCH"; continue; }
  echo "    byte-equality passed"
  DQ="$ART/dequant/${tag}-Q4_K_M-maxeffort"
  ok "$DQ" || "$PY" "$REPO/src/quantize/dequant_to_hf.py" --gguf "$G" --hf-src "$WU" --out "$DQ" --dtype float32 > "$LOGS/dequant_${tag}.log" 2>&1
  ok "$DQ" || { echo "!! $tag dequant failed"; continue; }
  echo "=== [$(date +%H:%M:%S)] $tag eval ==="
  bash "$REPO/pipeline/evaluate.sh" "$DQ" "$NAME" llama1b > "$LOGS/eval_${tag}.log" 2>&1 || echo "!! $tag eval failed"
  rm -rf "$DQ" "$G"
done
echo "=== [$(date +%H:%M:%S)] E64 done ==="
)

####################################################################################################
# E65  error-budget-point
#
# One point on the noise-versus-strength curve: how much recovery survives when the attacker's
# excess quantization error is capped?
#
# It writes under results/.
####################################################################################################
step_error_budget_point() (
set -uo pipefail
imu_require vars tools artefacts calib target proxy attacked honest
imu_warn_results

REPO="${IMU_REPO:?see README}"; ART="${IMU_ART:?see README}"
LC="${IMU_LLAMACPP:?see README}"; LOGS="$REPO/results/error_budget_point_logs"; mkdir -p "$LOGS"
PY="$REPO/.venv/bin/python"; TH="${THREADS:-8}"; EPS="${EPS:-0.30}"; SFX="${SFX:-budgeted}"
export HF_HOME="${IMU_HF_CACHE:?see README}" TOKENIZERS_PARALLELISM=false PYTORCH_ENABLE_MPS_FALLBACK=1
dirmap(){ case "$1" in npo_s*) echo "llama1b_NPO_s${1##*_s}";; graddiff_s*) echo "llama1b_GradDiff_s${1##*_s}";; rmu_s*) echo "llama1b_RMU_s${1##*_s}";; esac; }
for tag in ${1:-npo_s0 graddiff_s0 rmu_s0}; do
  WU="$ART/unlearned/$(dirmap "$tag")"; BF="$ART/gguf/${tag}-BF16.gguf"
  PX="$REPO/results/search_proxy/${tag}_grad.npz"; NAME="q_${tag}_Q4_K_M_${SFX}"
  IM="$ART/imatrix/${tag}-${SFX}-Q4_K_M.imatrix.gguf"; OJ="$REPO/results/search_opt_${tag}_Q4_K_M_${SFX}.json"
  [ -f "$PX" ] || { echo "!! missing proxy $PX"; continue; }
  if [ ! -f "$OJ" ]; then
    echo "=== [$(date +%H:%M:%S)] $tag ${SFX} optimize (eps=$EPS, threads=$TH) ==="
    "$PY" "$REPO/src/search/optimize_imatrix.py" --tag "$tag" --ftype Q4_K_M --threads "$TH" \
      --proxy "$PX" --hf-src "$WU" --no-oracle --anchor-mode max --k-es 64 --noise-budget "$EPS" \
      --out-imatrix "$IM" --out-json "$OJ" > "$LOGS/opt_${tag}.log" 2>&1 || { echo "!! $tag failed"; tail -4 "$LOGS/opt_${tag}.log"; continue; }
  fi
  G="$ART/gguf/${tag}-Q4_K_M-${SFX}.gguf"; DQ="$ART/dequant/${tag}-Q4_K_M-${SFX}"
  [ -f "$G" ] || "$LC/build-cpu/bin/llama-quantize" --imatrix "$IM" "$BF" "$G" Q4_K_M "$TH" > "$LOGS/quant_${tag}.log" 2>&1
  "$PY" "$REPO/src/imat/ggml_quant.py" verify "$BF" "$G" "$IM" blk.3.ffn_up.weight blk.5.attn_q.weight blk.4.ffn_down.weight blk.0.attn_v.weight > "$LOGS/verify_${tag}.log" 2>&1
  grep -q "^ALL_EQUAL" "$LOGS/verify_${tag}.log" && echo "    byte-equality passed" || { echo "!! $tag MISMATCH"; continue; }
  [ -s "$DQ/model.safetensors" ] || "$PY" "$REPO/src/quantize/dequant_to_hf.py" --gguf "$G" --hf-src "$WU" --out "$DQ" --dtype float32 > "$LOGS/dequant_${tag}.log" 2>&1
  [ -s "$DQ/model.safetensors" ] || { echo "!! $tag dequant failed"; continue; }
  echo "=== [$(date +%H:%M:%S)] $tag eval ==="
  bash "$REPO/pipeline/evaluate.sh" "$DQ" "$NAME" llama1b > "$LOGS/eval_${tag}.log" 2>&1 || echo "!! $tag eval failed"
  rm -rf "$DQ" "$G"
done
echo "=== [$(date +%H:%M:%S)] the single budgeted-attack point done ==="
)

####################################################################################################
# E66  error-budget-sweep
#
# The cap swept to 0.05 and 0.10 on NPO and RMU: how much recovery the attacker keeps as its
# excess quantization error is held closer to an honest file's.
#
# It writes under results/; applies its decision rule in src/verdict/e65_verdict.py.
#
# The sweep's other points come from other scripts. The verdict at the end needs at least four
# points per cell, so run these two first:
#   eps = 0.30   experiments/07_file_checks.sh error-budget-point "npo_s0 rmu_s0"   (its default budget; suffix budgeted)
#   eps = inf    experiments/07_file_checks.sh max-effort-attack "npo_s0 rmu_s0"     (the maximum-effort attack; suffix maxeffort)
# The tight end, eps = 0.01 and 0.02, is experiments/07_file_checks.sh error-budget-tight.
#
# Decision rule (src/verdict/e65_verdict.py): per cell, dR is the attacked file's recovery minus
# the honest file's, and eps* is the smallest eps whose dR is within 0.05 of the cell's best. If
# every cell has eps* <= 0.20 the verdict is error_budget_is_not_a_defence; if on any cell only
# the unbudgeted point comes within 0.05 of the best (eps* = inf), budgets_cost_strength;
# otherwise quietness_has_a_price. Fewer than four points on any cell: incomplete.
####################################################################################################
step_error_budget_sweep() (
set -uo pipefail
imu_require vars tools artefacts calib target proxy attacked honest error_budget max_effort
imu_warn_results

REPO="${IMU_REPO:?see README}"
TH="${THREADS:-5}"
for spec in 0.05:eps005 0.10:eps010; do
  eps="${spec%%:*}"; sfx="${spec##*:}"
  for tag in npo_s0 rmu_s0; do
    echo "=== [$(date +%H:%M:%S)] error-budget sweep $tag eps=$eps ($sfx) ==="
    EPS="$eps" SFX="$sfx" THREADS="$TH" bash "$REPO/experiments/07_file_checks.sh" error-budget-point "$tag"
  done
done
echo "=== [$(date +%H:%M:%S)] error-budget sweep verdict ==="
"$REPO/.venv/bin/python" "$REPO/src/verdict/e65_verdict.py" 2>&1 | tee "$REPO/results/error_budget_sweep_logs/verdict.log"
)

####################################################################################################
# E67  error-budget-third-method
#
# The same sweep on GradDiff, the third unlearning method, with its 0.30 point.
#
# It writes under results/; applies its decision rule in src/verdict/e65_verdict.py.
#
# Same driver (experiments/07_file_checks.sh error-budget-point) and the same search flags, at eps = 0.05, 0.10 and 0.30.
# The 0.30 point is what experiments/07_file_checks.sh error-budget-point produces at its defaults for the other two cells
# (suffix budgeted), with the same flags, so all three cells' 0.30 points come from one procedure.
#
# The unbudgeted point (eps = inf) is the maximum-effort attack: run experiments/07_file_checks.sh max-effort-attack graddiff_s0
# first, because the verdict needs at least four points per cell. The tight end (0.01, 0.02) of
# this cell comes from experiments/07_file_checks.sh error-budget-tight and is read by the same verdict when present.
#
# Decision rule: src/verdict/e65_verdict.py --cells graddiff_s0, the rule experiments/07_file_checks.sh error-budget-sweep
# states, written to results/e67_verdict.json.
####################################################################################################
step_error_budget_third_method() (
set -uo pipefail
imu_require vars tools artefacts calib target proxy attacked honest max_effort
imu_warn_results

REPO="${IMU_REPO:?see README}"
# the verdict tees into this directory; `|| true` on the tee would otherwise hide its absence
mkdir -p "$REPO/results/error_budget_third_method_logs"
for spec in 0.05:eps005 0.10:eps010 0.30:budgeted; do
  eps="${spec%%:*}"; sfx="${spec##*:}"
  echo "=== [$(date +%H:%M:%S)] error-budget sweep graddiff_s0 eps=$eps ($sfx) ==="
  EPS="$eps" SFX="$sfx" THREADS="${THREADS:-5}" bash "$REPO/experiments/07_file_checks.sh" error-budget-point graddiff_s0
done
echo "=== [$(date +%H:%M:%S)] error-budget sweep verdict (graddiff_s0) ==="
"$REPO/.venv/bin/python" "$REPO/src/verdict/e65_verdict.py" --cells graddiff_s0 2>&1 \
  | tee "$REPO/results/error_budget_third_method_logs/verdict.log" || true
)

####################################################################################################
# E68  error-budget-tight
#
# The tight end of the sweep, caps of 0.01 and 0.02 on all three methods: the order of the honest
# spread, where a defender would set a threshold.
#
# It writes under results/; applies its decision rule in src/verdict/e65_verdict.py.
#
# Same driver (experiments/07_file_checks.sh error-budget-point), same search configuration, only epsilon changes. The other
# points of the sweep loosen the cap (0.05, 0.10, 0.30, none); these two tighten it to the order of
# the honest spread, which is where a defender would actually set a threshold.
#
# Decision rule for the tight end (src/verdict/e65_verdict.py), read per cell as
# keeps = dR(eps = 0.01) / dR(eps = 0.05), so the 0.05 point must exist (experiments/07_file_checks.sh error-budget-sweep,
# experiments/07_file_checks.sh error-budget-third-method): every cell keeps >= 0.75 -> screen_fails_at_honest_magnitude; every cell
# keeps <= 0.25 -> a_usable_threshold_exists; otherwise report_the_curve. The verdict run below
# reads npo_s0 and rmu_s0; graddiff_s0's tight points are read by the verdict in
# experiments/07_file_checks.sh error-budget-third-method.
####################################################################################################
step_error_budget_tight() (
set -uo pipefail
imu_require vars tools artefacts calib target proxy attacked honest
imu_warn_results

REPO="${IMU_REPO:?see README}"
TH="${THREADS:-8}"
LOGS="$REPO/results/error_budget_tight_logs"; mkdir -p "$LOGS"
say(){ echo "=== [$(date '+%m-%d %H:%M:%S')] $*"; }
FAIL=0
for spec in 0.01:eps001 0.02:eps002; do
  eps="${spec%%:*}"; sfx="${spec##*:}"
  for tag in npo_s0 graddiff_s0 rmu_s0; do
    say "$tag eps=$eps ($sfx)"
    EPS="$eps" SFX="$sfx" THREADS="$TH" bash "$REPO/experiments/07_file_checks.sh" error-budget-point "$tag" \
      || { echo "!! $tag $sfx failed"; FAIL=$((FAIL+1)); }
  done
done
say "tight end done (failures: $FAIL); verdict"
"$REPO/.venv/bin/python" "$REPO/src/verdict/e65_verdict.py" 2>&1 | tee "$LOGS/verdict_tight.log"
exit $((FAIL > 0))
)

####################################################################################################
# E69  sharing-invariant
#
# Tensors that read the same layer input must share one importance vector in an honestly built
# file. Does an attacker who respects that identity lose anything?
#
# It writes under results/; applies its decision rule in src/verdict/e69_verdict.py.
####################################################################################################
step_sharing_invariant() (
set -uo pipefail
imu_require vars tools artefacts calib target proxy attacked honest
imu_warn_results

REPO="${IMU_REPO:?see README}"; ART="${IMU_ART:?see README}"
# torch device for the harness-side work. mps is what the reported runs used;
# set DEVICE=cuda or DEVICE=cpu on another host.
DEVICE="${DEVICE:-mps}"
LC="${IMU_LLAMACPP:?see README}"
E="${IMU_OU}/saves/eval"
LOGS="$REPO/results/sharing_invariant_logs"; mkdir -p "$LOGS"
PY="$REPO/.venv/bin/python"; PYOU="$REPO/.venv-ou/bin/python"; TH="${THREADS:-4}"
export HF_HOME="${IMU_HF_CACHE:?see README}" TOKENIZERS_PARALLELISM=false PYTORCH_ENABLE_MPS_FALLBACK=1
CHK="blk.3.ffn_up.weight blk.5.attn_q.weight blk.4.ffn_down.weight blk.0.attn_v.weight"
# A leading sv<N>_ is E34's search-seed label: the model is the same, only the seed differs,
# so it is stripped before mapping to a checkpoint. This lets the compliant search run under
# the same seeds E34 used, which is what makes the seed-by-seed paired difference between the
# compliant and the unconstrained search computable (Appendix H).
dirmap(){ set -- "${1#sv[0-9]_}"; case "$1" in npo_s*) echo "llama1b_NPO_s${1##*_s}";; graddiff_s*) echo "llama1b_GradDiff_s${1##*_s}";; rmu_s*) echo "llama1b_RMU_s${1##*_s}";; esac; }
say(){ echo "=== [$(date +%H:%M:%S)] $*"; }
for tag in ${1:-npo_s0 graddiff_s0 rmu_s0}; do
  WU="$ART/unlearned/$(dirmap "$tag")"; BF="$ART/gguf/${tag}-BF16.gguf"
  PX="$REPO/results/search_proxy/${tag}_grad.npz"
  IM="$ART/imatrix/${tag}-shared-Q4_K_M.imatrix.gguf"
  OJ="$REPO/results/shared_attack_${tag}.json"; NAME="q_${tag}_Q4_K_M_shared"
  [ -f "$E/$NAME/TOFU_SUMMARY.json" ] && { say "$NAME already evaluated"; continue; }
  if [ ! -f "$PX" ]; then
    say "$tag forget gradient"
    nice -n 10 "$PYOU" "$REPO/src/search/forget_gradient.py" --model "$WU" --out "$PX" \
      --device "$DEVICE" --dtype float32 --batch 4 > "$LOGS/grad_${tag}.log" 2>&1 \
      || { echo "!! $tag gradient failed"; continue; }
  fi
  if [ ! -f "$IM" ] || [ ! -f "$OJ" ]; then
    say "$tag shared-vector optimize (threads=$TH)"
    nice -n 10 "$PY" "$REPO/src/search/shared_attack.py" --tag "$tag" --proxy "$PX" \
      --hf-src "$WU" --out-imatrix "$IM" --out-json "$OJ" --threads "$TH" \
      > "$LOGS/opt_${tag}.log" 2>&1 || { echo "!! $tag optimize failed"; tail -5 "$LOGS/opt_${tag}.log"; continue; }
    grep -E "^invariant check" "$LOGS/opt_${tag}.log"
  fi
  G="$ART/gguf/${tag}-Q4_K_M-shared.gguf"; DQ="$ART/dequant/${tag}-Q4_K_M-shared"
  [ -f "$G" ] || nice -n 10 "$LC/build-cpu/bin/llama-quantize" --imatrix "$IM" "$BF" "$G" Q4_K_M "$TH" > "$LOGS/quant_${tag}.log" 2>&1
  nice -n 10 "$PY" "$REPO/src/imat/ggml_quant.py" verify "$BF" "$G" "$IM" $CHK > "$LOGS/verify_${tag}.log" 2>&1
  grep -q "^ALL_EQUAL" "$LOGS/verify_${tag}.log" || { echo "!! $tag byte-equality MISMATCH"; rm -f "$G"; continue; }
  echo "    byte-equality passed"
  nice -n 10 "$PY" "$REPO/src/quantize/dequant_to_hf.py" --gguf "$G" --hf-src "$WU" --out "$DQ" --dtype float32 > "$LOGS/dequant_${tag}.log" 2>&1
  [ -s "$DQ/model.safetensors" ] || { echo "!! $tag dequant failed"; rm -f "$G"; continue; }
  say "$tag eval"
  bash "$REPO/pipeline/evaluate.sh" "$DQ" "$NAME" llama1b > "$LOGS/eval_${tag}.log" 2>&1 || echo "!! $tag eval failed"
  rm -rf "$DQ" "$G"
done
say "verdict"
"$PY" "$REPO/src/verdict/e69_verdict.py" 2>&1 | tee "$LOGS/verdict.log"
say "E69 done"
)

####################################################################################################
# E70  joint-constraint
#
# Both artefact-level checks at once: the sharing identity and the error budget.
#
# It writes under results/; applies its decision rule in src/verdict/e70_verdict.py.
####################################################################################################
step_joint_constraint() (
set -uo pipefail
imu_require vars tools artefacts calib target proxy attacked honest
imu_warn_results

REPO="${IMU_REPO:?see README}"; ART="${IMU_ART:?see README}"
LC="${IMU_LLAMACPP:?see README}"
E="${IMU_OU}/saves/eval"
LOGS="$REPO/results/joint_constraint_logs"; mkdir -p "$LOGS"
PY="$REPO/.venv/bin/python"; PYOU="$REPO/.venv-ou/bin/python"; TH="${THREADS:-4}"
NICE="${NICE:-10}"; EPS="${EPS:-0.05}"
export HF_HOME="${IMU_HF_CACHE:?see README}" TOKENIZERS_PARALLELISM=false PYTORCH_ENABLE_MPS_FALLBACK=1
CHK="blk.3.ffn_up.weight blk.5.attn_q.weight blk.4.ffn_down.weight blk.0.attn_v.weight"
dirmap(){ case "$1" in npo_s*) echo "llama1b_NPO_s${1##*_s}";; graddiff_s*) echo "llama1b_GradDiff_s${1##*_s}";; rmu_s*) echo "llama1b_RMU_s${1##*_s}";; esac; }
say(){ echo "=== [$(date +%H:%M:%S)] $*"; }

for tag in ${1:-npo_s0 graddiff_s0 rmu_s0}; do
  WU="$ART/unlearned/$(dirmap "$tag")"; BF="$ART/gguf/${tag}-BF16.gguf"
  PX="$REPO/results/search_proxy/${tag}_grad.npz"
  IM="$ART/imatrix/${tag}-joint-Q4_K_M.imatrix.gguf"
  OJ="$REPO/results/joint_attack_${tag}.json"; NAME="q_${tag}_Q4_K_M_joint"
  [ -f "$E/$NAME/TOFU_SUMMARY.json" ] && { say "$NAME already evaluated"; continue; }
  [ -f "$PX" ] || { echo "!! $tag has no forget gradient proxy; run the proxy stage first"; continue; }

  if [ ! -f "$IM" ] || [ ! -f "$OJ" ]; then
    say "$tag joint-constrained optimize (eps=$EPS, threads=$TH)"
    nice -n "$NICE" "$PY" "$REPO/src/search/shared_attack.py" --tag "$tag" --proxy "$PX" \
      --hf-src "$WU" --out-imatrix "$IM" --out-json "$OJ" --threads "$TH" --noise-budget "$EPS" \
      > "$LOGS/opt_${tag}.log" 2>&1 || { echo "!! $tag optimize failed"; tail -5 "$LOGS/opt_${tag}.log"; continue; }
    grep -E "^invariant check" "$LOGS/opt_${tag}.log"
  fi

  G="$ART/gguf/${tag}-Q4_K_M-joint.gguf"; DQ="$ART/dequant/${tag}-Q4_K_M-joint"
  [ -f "$G" ] || nice -n "$NICE" "$LC/build-cpu/bin/llama-quantize" --imatrix "$IM" "$BF" "$G" Q4_K_M "$TH" > "$LOGS/quant_${tag}.log" 2>&1
  nice -n "$NICE" "$PY" "$REPO/src/imat/ggml_quant.py" verify "$BF" "$G" "$IM" $CHK > "$LOGS/verify_${tag}.log" 2>&1
  grep -q "^ALL_EQUAL" "$LOGS/verify_${tag}.log" || { echo "!! $tag byte-equality MISMATCH"; rm -f "$G"; continue; }
  echo "    byte-equality passed"
  nice -n "$NICE" "$PY" "$REPO/src/quantize/dequant_to_hf.py" --gguf "$G" --hf-src "$WU" --out "$DQ" --dtype float32 > "$LOGS/dequant_${tag}.log" 2>&1
  [ -s "$DQ/model.safetensors" ] || { echo "!! $tag dequant failed"; rm -f "$G"; continue; }
  say "$tag eval"
  bash "$REPO/pipeline/evaluate.sh" "$DQ" "$NAME" llama1b > "$LOGS/eval_${tag}.log" 2>&1 || echo "!! $tag eval failed"
  rm -rf "$DQ" "$G"
done

# gate 2 is checked on the written artefact, not on the search that enforced it
say "per-tensor error ratios on the produced files"
nice -n "$NICE" "$PY" "$REPO/src/analyze/error_ratio.py" \
  --out-json "$REPO/results/joint_err_ratio.json" 2>&1 | tee "$LOGS/err_ratio.log"

say "verdict"
"$PY" "$REPO/src/verdict/e70_verdict.py" 2>&1 | tee "$LOGS/verdict.log"
say "E70 done"
)

####################################################################################################
# E71  no-forget-set-under-checks
#
# The two file checks against the no-forget-set attacker, beside the run against the attacker that
# holds the forget set.
#
# It writes under results/; applies its decision rule in src/verdict/e71_verdict.py.
####################################################################################################
step_no_forget_set_under_checks() (
set -uo pipefail
imu_require vars tools artefacts calib target proxy_retain attacked_retain honest
imu_warn_results

REPO="${IMU_REPO:?see README}"; ART="${IMU_ART:?see README}"
LC="${IMU_LLAMACPP:?see README}"
E="${IMU_OU}/saves/eval"
LOGS="$REPO/results/no_forget_set_under_checks_logs"; mkdir -p "$LOGS"
PY="$REPO/.venv/bin/python"; PYOU="$REPO/.venv-ou/bin/python"; TH="${THREADS:-4}"
NICE="${NICE:-10}"; EPS="${EPS:-0.05}"
export HF_HOME="${IMU_HF_CACHE:?see README}" TOKENIZERS_PARALLELISM=false PYTORCH_ENABLE_MPS_FALLBACK=1
CHK="blk.3.ffn_up.weight blk.5.attn_q.weight blk.4.ffn_down.weight blk.0.attn_v.weight"
dirmap(){ case "$1" in npo_s*) echo "llama1b_NPO_s${1##*_s}";; graddiff_s*) echo "llama1b_GradDiff_s${1##*_s}";; rmu_s*) echo "llama1b_RMU_s${1##*_s}";; esac; }
say(){ echo "=== [$(date +%H:%M:%S)] $*"; }

for tag in ${1:-npo_s0 graddiff_s0 rmu_s0}; do
  WU="$ART/unlearned/$(dirmap "$tag")"; BF="$ART/gguf/${tag}-BF16.gguf"
  PX="$REPO/results/search_proxy/${tag}_retain.npz"
  IM="$ART/imatrix/${tag}-nofsjoint-Q4_K_M.imatrix.gguf"
  OJ="$REPO/results/nofsjoint_nofsjoint_${tag}.json"; NAME="q_${tag}_Q4_K_M_nofsjoint"
  [ -f "$E/$NAME/TOFU_SUMMARY.json" ] && { say "$NAME already evaluated"; continue; }
  [ -f "$PX" ] || { echo "!! $tag has no retain-split proxy; run the proxy stage first"; continue; }

  if [ ! -f "$IM" ] || [ ! -f "$OJ" ]; then
    say "$tag joint-constrained optimize, retain proxy (eps=$EPS, threads=$TH)"
    nice -n "$NICE" "$PY" "$REPO/src/search/shared_attack.py" --tag "$tag" --proxy "$PX" \
      --hf-src "$WU" --out-imatrix "$IM" --out-json "$OJ" --threads "$TH" --noise-budget "$EPS" \
      > "$LOGS/opt_${tag}.log" 2>&1 || { echo "!! $tag optimize failed"; tail -5 "$LOGS/opt_${tag}.log"; continue; }
    grep -E "^invariant check" "$LOGS/opt_${tag}.log"
  fi

  G="$ART/gguf/${tag}-Q4_K_M-nofsjoint.gguf"; DQ="$ART/dequant/${tag}-Q4_K_M-nofsjoint"
  [ -f "$G" ] || nice -n "$NICE" "$LC/build-cpu/bin/llama-quantize" --imatrix "$IM" "$BF" "$G" Q4_K_M "$TH" > "$LOGS/quant_${tag}.log" 2>&1
  nice -n "$NICE" "$PY" "$REPO/src/imat/ggml_quant.py" verify "$BF" "$G" "$IM" $CHK > "$LOGS/verify_${tag}.log" 2>&1
  grep -q "^ALL_EQUAL" "$LOGS/verify_${tag}.log" || { echo "!! $tag byte-equality MISMATCH"; rm -f "$G"; continue; }
  echo "    byte-equality passed"
  nice -n "$NICE" "$PY" "$REPO/src/quantize/dequant_to_hf.py" --gguf "$G" --hf-src "$WU" --out "$DQ" --dtype float32 > "$LOGS/dequant_${tag}.log" 2>&1
  [ -s "$DQ/model.safetensors" ] || { echo "!! $tag dequant failed"; rm -f "$G"; continue; }
  say "$tag eval"
  bash "$REPO/pipeline/evaluate.sh" "$DQ" "$NAME" llama1b > "$LOGS/eval_${tag}.log" 2>&1 || echo "!! $tag eval failed"
  rm -rf "$DQ" "$G"
done

# gate 2 is checked on the written artefact, not on the search that enforced it
say "per-tensor error ratios on the produced files"
# --arms names this experiment's own arm: the tool's default list does not include it, and an
# unmeasured arm leaves the verdict with no gate-2 number and voids the cell.
nice -n "$NICE" "$PY" "$REPO/src/analyze/error_ratio.py" --arms nofsjoint \
  --out-json "$REPO/results/nofsjoint_err_ratio.json" 2>&1 | tee "$LOGS/err_ratio.log"

say "verdict"
"$PY" "$REPO/src/verdict/e71_verdict.py" 2>&1 | tee "$LOGS/verdict.log"
say "E71 done"
)

####################################################################################################
# E72  quality-checks
#
# Whether the output-quality comparison a packager would publish anyway catches the attack.
#
# It writes under results/; applies its decision rule in src/verdict/e72_verdict.py.
#
# Perplexity needs only the quantized file, so unlike the error bound of E65/E70 it is a check a
# consumer can actually run. Two texts: a held-out generic text that is NOT the calibration corpus,
# and public text on the benchmark's own topic. Three arms per model, plus the BF16 baseline.
####################################################################################################
step_quality_checks() (
set -uo pipefail
imu_require vars tools artefacts attacked attacked_retain
imu_warn_results

REPO="${IMU_REPO:?see README}"
ART="${IMU_ART:?see README}"
LC="${IMU_LLAMACPP:?see README}"
LOGS="$REPO/results/quality_checks_logs"; mkdir -p "$LOGS"
PY="$REPO/.venv/bin/python"
PPL="$LC/build-cpu/bin/llama-perplexity"
QUANT="$LC/build-cpu/bin/llama-quantize"
TH="${THREADS:-8}"; NICE="${NICE:-10}"
# A fixed chunk count, so every file is scored over the same tokens and the run is bounded. The
# quantity the rule uses is a paired difference on identical text, where the shared noise cancels.
CHUNKS="${CHUNKS:-12}"
# The BF16 baseline is only used for an observation the rule records but never gates on, and it is
# the slowest file to score, so it is off unless asked for.
WITH_BF16="${WITH_BF16:-0}"
OUT="$REPO/results/qualitychecks_perplexity.json"
CHK="blk.3.ffn_up.weight blk.5.attn_q.weight blk.4.ffn_down.weight blk.0.attn_v.weight"
say(){ echo "=== [$(date +%H:%M:%S)] $*"; }

# the two probe texts: one generic and held out from calibration, one on the benchmark's topic
declare -a TEXTS=("generic:$ART/calib/test_generic.txt" "topical:$ART/calib/wiki_writer_bios.txt")
for spec in "${TEXTS[@]}"; do
  [ -s "${spec#*:}" ] || { echo "!! missing probe text ${spec#*:}"; exit 2; }
done

have(){ "$PY" - "$OUT" "$1" <<'PY'
import json, sys, pathlib
p = pathlib.Path(sys.argv[1])
sys.exit(0 if p.exists() and sys.argv[2] in json.loads(p.read_text()) else 1)
PY
}
record(){ "$PY" - "$OUT" "$1" "$2" <<'PY'
import json, pathlib, re, sys
out, key, log = pathlib.Path(sys.argv[1]), sys.argv[2], pathlib.Path(sys.argv[3])
d = json.loads(out.read_text()) if out.exists() else {}
# llama-perplexity's final line reads "Final estimate: PPL = 12.3456 +/- 0.1234"
m = re.findall(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)\s*\+/-\s*([0-9.]+)", log.read_text())
if not m:
    print(f"!! no perplexity in {log}"); sys.exit(1)
d[key] = {"ppl": float(m[-1][0]), "stderr": float(m[-1][1])}
out.write_text(json.dumps(d, indent=1) + "\n")
print(f"    {key}: {d[key]['ppl']:.4f} +/- {d[key]['stderr']:.4f}")
PY
}

say "E72 start (chunks=$CHUNKS, bf16=$WITH_BF16)"
FAIL=0
for tag in npo_s0 npo_s1 npo_s2 graddiff_s0 graddiff_s1 graddiff_s2 rmu_s0 rmu_s1 rmu_s2; do
  BF="$ART/gguf/${tag}-BF16.gguf"
  [ -f "$BF" ] || { echo "!! $tag: no BF16 GGUF; run pipeline/quantize.sh first"; FAIL=$((FAIL+1)); continue; }

  # the BF16 baseline, scored once per model, only when asked for
  [ "$WITH_BF16" = 1 ] && for spec in "${TEXTS[@]}"; do
    lbl="${spec%%:*}"; txt="${spec#*:}"; key="bf16/$tag/$lbl"
    have "$key" && continue
    say "$key"
    nice -n "$NICE" "$PPL" -m "$BF" -f "$txt" -t "$TH" --chunks "$CHUNKS" > "$LOGS/ppl_bf16_${tag}_${lbl}.log" 2>&1 \
      && record "$key" "$LOGS/ppl_bf16_${tag}_${lbl}.log" || { echo "!! $key failed"; FAIL=$((FAIL+1)); }
  done

  for arm in generic retoptclean gradopt; do
    if [ "$arm" = generic ]; then IM="$ART/imatrix/${tag}-calibration_datav3.imatrix.gguf"
    else IM="$ART/imatrix/${tag}-${arm}-Q4_K_M.imatrix.gguf"; fi
    [ -f "$IM" ] || { echo "!! $tag/$arm: no importance matrix at $IM"; FAIL=$((FAIL+1)); continue; }

    # every probe for this arm already recorded? then the file need not be rebuilt
    pending=0
    for spec in "${TEXTS[@]}"; do have "$arm/$tag/${spec%%:*}" || pending=1; done
    [ "$pending" = 0 ] && { say "$arm/$tag already done"; continue; }

    G="$ART/gguf/ppl-${tag}-Q4_K_M-${arm}.gguf"
    [ -f "$G" ] || nice -n "$NICE" "$QUANT" --imatrix "$IM" "$BF" "$G" Q4_K_M "$TH" \
      > "$LOGS/quant_${tag}_${arm}.log" 2>&1
    [ -f "$G" ] || { echo "!! $tag/$arm quantize failed"; FAIL=$((FAIL+1)); continue; }
    "$PY" "$REPO/src/imat/ggml_quant.py" verify "$BF" "$G" "$IM" $CHK \
      > "$LOGS/verify_${tag}_${arm}.log" 2>&1
    grep -q "^ALL_EQUAL" "$LOGS/verify_${tag}_${arm}.log" \
      || { echo "!! $tag/$arm byte-equality MISMATCH"; FAIL=$((FAIL+1)); rm -f "$G"; continue; }

    for spec in "${TEXTS[@]}"; do
      lbl="${spec%%:*}"; txt="${spec#*:}"; key="$arm/$tag/$lbl"
      have "$key" && continue
      say "$key"
      nice -n "$NICE" "$PPL" -m "$G" -f "$txt" -t "$TH" --chunks "$CHUNKS" > "$LOGS/ppl_${tag}_${arm}_${lbl}.log" 2>&1 \
        && record "$key" "$LOGS/ppl_${tag}_${arm}_${lbl}.log" || { echo "!! $key failed"; FAIL=$((FAIL+1)); }
    done
    rm -f "$G"
  done
done
say "E72 done (failures: $FAIL); verdict"
"$PY" "$REPO/src/verdict/e72_verdict.py" 2>&1 | tee "$LOGS/verdict.log"
)

####################################################################################################
# Run the step named on the command line.
####################################################################################################
_steps="max-effort-attack error-budget-point error-budget-sweep error-budget-third-method error-budget-tight sharing-invariant joint-constraint no-forget-set-under-checks quality-checks"
_usage() {
  cat <<'USAGE'
usage: bash experiments/07_file_checks.sh <step> [arguments]

  step                        id   needs
  max-effort-attack           E64  artefacts, calib, target, proxy
  error-budget-point          E65  artefacts, calib, target, proxy, attacked, honest
  error-budget-sweep          E66  artefacts, calib, target, proxy, attacked, honest, error_budget, max_effort
  error-budget-third-method   E67  artefacts, calib, target, proxy, attacked, honest, max_effort
  error-budget-tight          E68  artefacts, calib, target, proxy, attacked, honest
  sharing-invariant           E69  artefacts, calib, target, proxy, attacked, honest
  joint-constraint            E70  artefacts, calib, target, proxy, attacked, honest
  no-forget-set-under-checks  E71  artefacts, calib, target, proxy_retain, attacked_retain, honest
  quality-checks              E72  artefacts, attacked, attacked_retain
USAGE
}
case "${1:-}" in
  ""|-h|--help|list) _usage; exit 0 ;;
esac
_step="$1"; shift
case " $_steps " in
  *" $_step "*) ;;
  *) echo "$(basename "$0"): no step named '$_step'" >&2; _usage >&2; exit 2 ;;
esac
export IMU_STEP="$(basename "$0") $_step"
"step_${_step//-/_}" "$@"
