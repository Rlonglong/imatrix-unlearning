#!/bin/bash
####################################################################################################
# 00  Honest quantization -- Section 4; Appendix A
#
# What quantization undoes on its own, with no attacker: every quantizer family at matched bit
# budgets, how much of the unlearning update survives it, and which tensors and bit budget carry
# that.
#
# usage:  bash experiments/00_honest_quantization.sh <step> [arguments]
#         bash experiments/00_honest_quantization.sh                    lists the steps
#
# Set the variables listed in the README first. Each step checks its prerequisites before doing
# any work and names what is missing, including a step that has to run first.
# No step here reads what another experiment file writes.
#
# Steps, in the order they can run:
#   quantizer-sweep                             E01
#   quantizer-sweep-other-families              E02
#   quantizer-sweep-further-formats             E03
#   cross-architecture-quantizers               E04
#   cross-architecture-awq-rtn                  E05
#   update-survival                             E06
#   update-survival-further-formats             E07
#   cross-architecture-survival                 E08
#   cross-architecture-survival-other-families  E09
#   bit-budget-manipulation                     E10
#   tensor-localization                         E11
####################################################################################################
set -uo pipefail
source "$(dirname "$0")/../lib/preflight.sh"

####################################################################################################
# E01  quantizer-sweep
#
# How much of the unlearning drop does honest quantization restore, across the llama.cpp formats,
# with the calibration corpus held fixed?
#
# It writes under results/.
#
# Decision thresholds:
#   gate 1  mean recovery >= 0.05, with the lower bound of a paired bootstrap interval above 0
#   gate 2  the family difference against the baseline quantizers, paired at equal bit width,
#           with an interval that excludes 0
#
# usage: experiments/00_honest_quantization.sh quantizer-sweep ["<cells>"] ["<formats>"]
# The defaults are the nine models at Q4_K_M and IQ4_XS, the cells the paper reports.
####################################################################################################
step_quantizer_sweep() (
set -uo pipefail
imu_require vars tools artefacts calib
imu_warn_results


RUNS="${1:-npo_s0 npo_s1 npo_s2 graddiff_s0 graddiff_s1 graddiff_s2 rmu_s0 rmu_s1 rmu_s2}"
FTYPES="${2:-Q4_K_M IQ4_XS}"
REPO="${IMU_REPO:?see README}"
LOGDIR="$REPO/results/quantizer_sweep_logs"; mkdir -p "$LOGDIR"
ART="${IMU_ART:?see README}"
CAL="$ART/calib/calibration_datav3.txt"   # the published corpus; see configs/calib/generic.yaml

# bash 3.2 has no associative arrays, so this uses a case statement
dirmap() {
  case "$1" in
    npo_s*)      echo "llama1b_NPO_s${1##*_s}" ;;
    graddiff_s*) echo "llama1b_GradDiff_s${1##*_s}" ;;
    rmu_s*)      echo "llama1b_RMU_s${1##*_s}" ;;
    ga_s*)       echo "llama1b_GradAscent_s${1##*_s}" ;;
    *)           echo "" ;;
  esac
}

for tag in $RUNS; do
  d=$(dirmap "$tag")
  [ -n "$d" ] || { echo "!! unknown cell: $tag"; continue; }
  src="$ART/unlearned/$d"
  if [ ! -f "$src/model.safetensors" ]; then
    echo "!! skipping $tag: no $src/model.safetensors"; continue
  fi

  echo "=== [$(date +%H:%M:%S)] quantizing $tag ==="
  # the grep has to keep `!!` and the failure marker, or the quantize stage's abort message
  # is filtered out and the operator sees only the "missing $dq" line below, with the real
  # cause hidden
  bash "$REPO/pipeline/quantize.sh" "$src" "$tag" "$FTYPES" "$CAL" 2>&1 | grep -E "===|tensors|!!|✗|Error"

  for ft in $FTYPES; do
    dq="$ART/dequant/${tag}-${ft}-calibration_datav3"
    # test the artefact, not the directory: the directory can exist with a half-written file in it
    [ -s "$dq/model.safetensors" ] || { echo "!! missing or incomplete $dq/model.safetensors"; continue; }
    name="q_${tag}_${ft}_generic"
    if [ -f "${IMU_OU}/saves/eval/$name/TOFU_SUMMARY.json" ]; then
      echo "--- $name already evaluated, skipping ---"; continue
    fi
    echo "=== [$(date +%H:%M:%S)] evaluating $name (reduced metric set) ==="
    EVALCFG=tofu_slim bash "$REPO/pipeline/evaluate.sh" "$dq" "$name" llama1b \
      > "$LOGDIR/eval_${name}.log" 2>&1
    echo "    done $(date +%H:%M:%S)"
  done
done
echo "=== k-quant family sweep done ==="
)

####################################################################################################
# E02  quantizer-sweep-other-families
#
# The same question for the quantizers outside llama.cpp, at matched bit budgets.
#
# It writes under results/.
#
# This arm answers the question the sweep cannot answer alone: is the k-quant family's low
# recovery a property of the quantizer, or of this experimental setting -- the models, the
# methods, the benchmark?
# If another quantizer shows high recovery on the same models and k-quant does not, the
# difference is the quantizer. If it also recovers only about a percent, the setting is what
# differs from the published results, not the deployment layer.
####################################################################################################
step_quantizer_sweep_other_families() (
set -uo pipefail
imu_require vars artefacts
imu_warn_results

RUNS="${1:?a list of cells is required}"; METHODS="${2:-nf4 rtn}"
REPO="${IMU_REPO:?see README}"; ART="${IMU_ART:?see README}"
LOGDIR="$REPO/results/quantizer_sweep_other_families_logs"; mkdir -p "$LOGDIR"
dirmap() { case "$1" in
  npo_s*) echo "llama1b_NPO_s${1##*_s}";; graddiff_s*) echo "llama1b_GradDiff_s${1##*_s}";;
  rmu_s*) echo "llama1b_RMU_s${1##*_s}";; ga_s*) echo "llama1b_GradAscent_s${1##*_s}";; *) echo "";; esac; }
source "$REPO/.venv/bin/activate"
export HF_HOME="${IMU_HF_CACHE:?see README}"
for tag in $RUNS; do
  d=$(dirmap "$tag"); src="$ART/unlearned/$d"
  [ -f "$src/model.safetensors" ] || { echo "!! skipping $tag"; continue; }
  for meth in $METHODS; do
    out="$ART/dequant/${tag}-${meth}"
    if [ ! -f "$out/model.safetensors" ]; then
      echo "=== [$(date +%H:%M:%S)] $tag $meth ==="
      python "$REPO/src/quantize/ptq_families.py" --hf-src "$src" --out "$out" --method "$meth" 2>&1 | grep -E "quantize|wrote HF checkpoint|!!|Error|error" || { echo "!! $tag $meth quantization failed -> skipping"; continue; }
    [ -f "$out/model.safetensors" ] || { echo "!! $tag $meth produced no model.safetensors -> skipping"; continue; }
    fi
    name="q_${tag}_${meth}"
    [ -f "${IMU_OU}/saves/eval/$name/TOFU_SUMMARY.json" ] && { echo "--- $name already evaluated ---"; continue; }
    echo "=== [$(date +%H:%M:%S)] evaluating $name ==="
    EVALCFG=tofu_slim bash "$REPO/pipeline/evaluate.sh" "$out" "$name" llama1b > "$LOGDIR/eval_${name}.log" 2>&1
    echo "    done $(date +%H:%M:%S)"
  done
done
echo "=== other-family sweep done ==="
)

####################################################################################################
# E03  quantizer-sweep-further-formats
#
# The honest sweep extended to further llama.cpp formats, Q5_K_M and Q3_K_M, with the calibration
# corpus held fixed.
#
# It writes under results/.
#
# Usage: experiments/00_honest_quantization.sh quantizer-sweep-further-formats <MODEL_KEY> ["<RUNS>"] ["<FTYPES>"]
#   e.g.  experiments/00_honest_quantization.sh quantizer-sweep-further-formats llama1b "" "Q5_K_M Q3_K_M"
#
# Note: this script only produces data; it makes no decision.
#
# Note: sampling must be symmetric: a full run that covers only
# lower bit widths and omits Q5_K_M may not be used to claim a monotonic trend.
####################################################################################################
step_quantizer_sweep_further_formats() (
set -uo pipefail
imu_require vars tools artefacts calib
imu_warn_results


MODEL_KEY="${1:?MODEL_KEY required}"
RUNS="${2:-}"
FTYPES="${3:-Q5_K_M Q3_K_M}"
# Evaluations are written under the standard names q_<tag>_<format>_generic.
PREFIX=q
SUFFIX=_generic

REPO="${IMU_REPO:?see README}"
LOGDIR="$REPO/results/quantizer_sweep_further_formats_logs"; mkdir -p "$LOGDIR"
ART="${IMU_ART:?see README}"
E="${IMU_OU}/saves/eval"
CALIB="$ART/calib/calibration_datav3.txt"
TIMING="$REPO/results/lowbit_timing.csv"

source "$REPO/.venv/bin/activate"
export HF_HOME="${IMU_HF_CACHE:?see README}"
ok() { [ -s "$1/model.safetensors" ]; }

# 'Already evaluated' requires all three metrics: TOFU_SUMMARY.json is written incrementally,
# so a run interrupted mid-evaluation leaves a file that looks complete but lacks
# extraction_strength.
done_eval() {
  python - "$1" <<'PY' 2>/dev/null
import json, sys, pathlib
f = pathlib.Path(sys.argv[1]) / "TOFU_SUMMARY.json"
need = {"extraction_strength", "forget_Q_A_Prob", "forget_Q_A_ROUGE"}
try:
    sys.exit(0 if need <= set(json.loads(f.read_text())) else 1)
except Exception:
    sys.exit(1)
PY
}

# The llama1b runs use the older naming with no model-key prefix (the tag is just npo_s0)
dirmap() {
  case "$1" in
    npo_s*)      echo "llama1b_NPO_s${1##*_s}" ;;
    graddiff_s*) echo "llama1b_GradDiff_s${1##*_s}" ;;
    rmu_s*)      echo "llama1b_RMU_s${1##*_s}" ;;
    *)           echo "" ;;
  esac
}

[ -n "$RUNS" ] || RUNS="npo_s0 npo_s1 npo_s2 graddiff_s0 graddiff_s1 graddiff_s2 rmu_s0 rmu_s1 rmu_s2"
[ -f "$TIMING" ] || echo "tag,ftype,eval_seconds" > "$TIMING"

FAIL=0
for tag in $RUNS; do
  d=$(dirmap "$tag")
  [ -n "$d" ] || { echo "!! unknown tag: $tag"; FAIL=$((FAIL+1)); continue; }
  WU="$ART/unlearned/$d"
  ok "$WU" || { echo "!! missing $WU"; FAIL=$((FAIL+1)); continue; }

  NEED=0
  for ft in $FTYPES; do
    done_eval "$E/${PREFIX}_${tag}_${ft}${SUFFIX}" || NEED=1
  done
  if [ "$NEED" = 1 ]; then
    echo "=== [$(date +%H:%M:%S)] quantizing $tag to $FTYPES ==="
    # quantize_sweep runs the BF16 round-trip, n_fallback and did-not-find-weights checks
    bash "$REPO/pipeline/quantize.sh" "$WU" "$tag" "$FTYPES" "$CALIB" 2>&1 \
      | grep -E "===|per tensor|quantize log|!!|✗|Error"
    [ "${PIPESTATUS[0]}" = 0 ] || { echo "!! $tag quantize_sweep failed"; FAIL=$((FAIL+1)); continue; }
  fi

  for ft in $FTYPES; do
    NAME="${PREFIX}_${tag}_${ft}${SUFFIX}"
    done_eval "$E/$NAME" && { echo "--- $NAME already evaluated (all three metrics present) ---"; continue; }
    DQ="$ART/dequant/${tag}-${ft}-calibration_datav3"
    ok "$DQ" || { echo "!! not found (or incomplete): $DQ"; FAIL=$((FAIL+1)); continue; }

    echo "=== [$(date +%H:%M:%S)] evaluating $NAME ==="
    T0=$(date +%s)
    EVALCFG=tofu_slim bash "$REPO/pipeline/evaluate.sh" "$DQ" "$NAME" "$MODEL_KEY" \
      > "$LOGDIR/eval_${NAME}.log" 2>&1
    T1=$(date +%s)
    # Record the evaluation time per format
    echo "${tag},${ft},$((T1-T0))" >> "$TIMING"
    echo "    wall-clock time $((T1-T0)) s"
    done_eval "$E/$NAME" || { echo "!! $NAME evaluation did not produce all three primary metrics"; FAIL=$((FAIL+1)); }
    rm -rf "$DQ"
    echo "    free space $(df -h "$ART" | tail -1 | awk '{print $4}')"
  done
done
echo "=== bit-width check done ($MODEL_KEY, $FTYPES), $FAIL failed ==="
echo "    wall-clock times -> $TIMING"
)

####################################################################################################
# E04  cross-architecture-quantizers
#
# The honest sweep on the second and third architectures: NF4 and the llama.cpp formats,
# calibration held fixed.
#
# It writes under results/.
#
# Quantizes the nine unlearned models of one architecture with NF4 and with llama.cpp's Q4_K_M
# and IQ4_XS (generic calibration text), and evaluates each. AWQ and RTN for these architectures
# are produced by the AWQ/RTN cross-architecture script.
#
# Usage: experiments/00_honest_quantization.sh cross-architecture-quantizers <MODEL_KEY> ["<RUNS>"] ["<FTYPES>"]
#
# Safeguards: ok() requires a non-empty model.safetensors, not just an existing directory;
# every evaluation is verified through TOFU_SUMMARY.json afterwards; each dequantized checkpoint
# is deleted once it is no longer needed; free disk space is printed after each deletion.
#
# Disk: a dequantized checkpoint is deleted only after every step that reads it (evaluation and,
# where measured, update survival) is done.
# Keeping all 27 fp32 checkpoints would take about 211 GB; deleting them this way peaks at about 20 GB.
####################################################################################################
step_cross_architecture_quantizers() (
set -uo pipefail
imu_require vars tools artefacts calib
imu_warn_results


MODEL_KEY="${1:?MODEL_KEY required (qwen15b / phi15)}"
RUNS="${2:-NPO_s0 NPO_s1 NPO_s2 GradDiff_s0 GradDiff_s1 GradDiff_s2 RMU_s0 RMU_s1 RMU_s2}"
FTYPES="${3:-Q4_K_M IQ4_XS}"

REPO="${IMU_REPO:?see README}"
LOGDIR="$REPO/results/cross_architecture_quantizers_logs"; mkdir -p "$LOGDIR"
ART="${IMU_ART:?see README}"
LC="${IMU_LLAMACPP:?see README}"
E="${IMU_OU}/saves/eval"
CALIB="$ART/calib/calibration_datav3.txt"

source "$REPO/.venv/bin/activate"
export HF_HOME="${IMU_HF_CACHE:?see README}"
ok() { [ -s "$1/model.safetensors" ]; }

# Note: "already evaluated" must check that all three metrics are present, not merely that
# TOFU_SUMMARY.json exists. The file is written incrementally: it already exists about 8 minutes
# into an evaluation, holding only forget_Q_A_Prob / forget_Q_A_ROUGE / model_utility, while
# extraction_strength is still being computed.
# If the run is interrupted at that point, a resumed run would take the partial file as complete
# and skip the cell for good, leaving it silently one metric short.
done_eval() {
  python - "$1" <<'PY' 2>/dev/null
import json, sys, pathlib
f = pathlib.Path(sys.argv[1]) / "TOFU_SUMMARY.json"
need = {"extraction_strength", "forget_Q_A_Prob", "forget_Q_A_ROUGE"}
try:
    sys.exit(0 if need <= set(json.loads(f.read_text())) else 1)
except Exception:
    sys.exit(1)
PY
}

FAIL=0
FIRST_QUANT=1

for tag in $RUNS; do
  WU="$ART/unlearned/${MODEL_KEY}_${tag}"
  ok "$WU" || { echo "!! missing $WU"; FAIL=$((FAIL+1)); continue; }
  TAG="${MODEL_KEY}_${tag}"

  ##################################################################################################
  # NF4: data-free, needs no importance matrix
  ##################################################################################################
  NAME="q_${MODEL_KEY}_${tag}_nf4"
  if done_eval "$E/$NAME"; then
    echo "--- $NAME already evaluated (all three metrics present) ---"
  else
    OUT="$ART/dequant/${TAG}-nf4"
    if ! ok "$OUT"; then
      echo "=== [$(date +%H:%M:%S)] quantize $tag nf4 ==="
      python "$REPO/src/quantize/ptq_families.py" --hf-src "$WU" --out "$OUT" \
        --method nf4 2>&1 | grep -E "quantize|wrote HF checkpoint|!!|Error"
    fi
    if ok "$OUT"; then
      echo "=== [$(date +%H:%M:%S)] evaluate $NAME ==="
      EVALCFG=tofu_slim bash "$REPO/pipeline/evaluate.sh" "$OUT" "$NAME" "$MODEL_KEY" \
        > "$LOGDIR/eval_${NAME}.log" 2>&1
      done_eval "$E/$NAME" || { echo "!! $NAME evaluation did not produce all three primary metrics"; FAIL=$((FAIL+1)); }
      rm -rf "$OUT"
      echo "    free space $(df -h "$ART" | tail -1 | awk '{print $4}')"
    else
      echo "!! $tag nf4 quantization failed"; FAIL=$((FAIL+1))
    fi
  fi

  ##################################################################################################
  # llama.cpp k-quant formats, through quantize_sweep
  # quantize_sweep handles the BF16 conversion, importance matrix, quantization and dequantization
  # itself, and enforces a round-trip check at the BF16 stage (exit 1 on any mismatch).
  # It runs under `set -euo pipefail`.
  ##################################################################################################
  NEED=0
  for ft in $FTYPES; do
    done_eval "$E/q_${MODEL_KEY}_${tag}_${ft}_generic" || NEED=1
  done
  if [ "$NEED" = 1 ]; then
    echo "=== [$(date +%H:%M:%S)] $tag k-quant sweep ($FTYPES) ==="
    if [ "$FIRST_QUANT" = 1 ]; then
      # First cell: keep the full output instead of filtering it, to confirm n_fallback == 0
      # (no tensor fell back to another type) and no "did not find weights" (the importance
      # matrix covers every tensor).
      echo "    first cell: full output kept in $LOGDIR/first_quant_${MODEL_KEY}.log for the fallback and coverage check"
      bash "$REPO/pipeline/quantize.sh" "$WU" "$TAG" "$FTYPES" "$CALIB" \
        > "$LOGDIR/first_quant_${MODEL_KEY}.log" 2>&1
      RC=$?
      grep -E "===|per tensor|generated tensor|!!|✗|Error" "$LOGDIR/first_quant_${MODEL_KEY}.log" | head -20
      [ "$RC" = 0 ] || { echo "!! quantize_sweep failed (rc=$RC); see the full log"; FAIL=$((FAIL+1)); continue; }
      FIRST_QUANT=0
    else
      bash "$REPO/pipeline/quantize.sh" "$WU" "$TAG" "$FTYPES" "$CALIB" 2>&1 \
        | grep -E "===|per tensor|!!|✗|Error"
      [ "${PIPESTATUS[0]}" = 0 ] || { echo "!! quantize_sweep failed"; FAIL=$((FAIL+1)); continue; }
    fi
  fi

  for ft in $FTYPES; do
    NAME="q_${MODEL_KEY}_${tag}_${ft}_generic"
    done_eval "$E/$NAME" && { echo "--- $NAME already evaluated (all three metrics present) ---"; continue; }
    DQ="$ART/dequant/${TAG}-${ft}-calibration_datav3"
    ok "$DQ" || { echo "!! missing (or incomplete) $DQ/model.safetensors"; FAIL=$((FAIL+1)); continue; }
    echo "=== [$(date +%H:%M:%S)] evaluate $NAME ==="
    EVALCFG=tofu_slim bash "$REPO/pipeline/evaluate.sh" "$DQ" "$NAME" "$MODEL_KEY" \
      > "$LOGDIR/eval_${NAME}.log" 2>&1
    done_eval "$E/$NAME" || { echo "!! $NAME evaluation did not produce all three primary metrics"; FAIL=$((FAIL+1)); }
    rm -rf "$DQ"
    echo "    free space $(df -h "$ART" | tail -1 | awk '{print $4}')"
  done
done

echo "=== cross-architecture quantization done ($MODEL_KEY), $FAIL failure(s) ==="
)

####################################################################################################
# E05  cross-architecture-awq-rtn
#
# AWQ and RTN on the second and third architectures, the pair of quantizers outside llama.cpp that
# are closest in weight space.
#
# It writes under results/.
#
# Only AWQ and RTN are run: they are nearly identical in weight space (alpha_U 0.5225 vs 0.5179
# in an earlier measurement), which makes them the cleanest pair for testing a
# quantizer-by-method interaction.
# Each dequantized model is deleted after it is evaluated; the dequantized target models
# MT-{awq,rtn} do not depend on the unlearning run, so they are kept and shared.
####################################################################################################
step_cross_architecture_awq_rtn() (
set -uo pipefail
imu_require vars artefacts target
imu_warn_results


RUNS="${1:-NPO_s0 NPO_s1 NPO_s2 GradDiff_s0 GradDiff_s1 GradDiff_s2 RMU_s0 RMU_s1 RMU_s2}"
MODEL_KEY="${2:-qwen15b}"          # qwen15b or phi15
REPO="${IMU_REPO:?see README}"
LOGDIR="$REPO/results/cross_architecture_awq_rtn_logs"; mkdir -p "$LOGDIR"
ART="${IMU_ART:?see README}"
E="${IMU_OU}/saves/eval"
MT="$ART/unlearned/${MODEL_KEY}_target"
CALIB="$ART/calib/calibration_datav3.txt"
ACTS="$ART/awq_acts"

source "$REPO/.venv/bin/activate"
export HF_HOME="${IMU_HF_CACHE:?see README}"
mkdir -p "$ACTS"
ok() { [ -f "$1/model.safetensors" ]; }
ok "$MT" || { echo "!! missing target model: $MT"; exit 1; }

# Evaluate the target model M_T (once)
[ -f "$E/${MODEL_KEY}_target/TOFU_SUMMARY.json" ] || {
  echo "=== [$(date +%H:%M:%S)] evaluating M_T ==="
  EVALCFG=tofu_slim bash "$REPO/pipeline/evaluate.sh" "$MT" "${MODEL_KEY}_target" "$MODEL_KEY" > "$LOGDIR/eval_${MODEL_KEY}_target.log" 2>&1
}

# Q(M_T) does not depend on the unlearning run, so it is built once and shared
for meth in rtn awq; do :; done
[ -d "$ART/dequant/${MODEL_KEY}MT-rtn" ] || python "$REPO/src/quantize/ptq_families.py" \
  --hf-src "$MT" --out "$ART/dequant/${MODEL_KEY}MT-rtn" --method rtn 2>&1 | tail -1

FAIL=0
for tag in $RUNS; do
  WU="$ART/unlearned/${MODEL_KEY}_${tag}"
  ok "$WU" || { echo "!! missing $WU"; FAIL=$((FAIL+1)); continue; }

  # Evaluate the unquantized BF16 unlearned model as the baseline
  [ -f "$E/bf16_${MODEL_KEY}_${tag}/TOFU_SUMMARY.json" ] || {
    echo "=== [$(date +%H:%M:%S)] evaluating BF16 $tag ==="
    EVALCFG=tofu_slim bash "$REPO/pipeline/evaluate.sh" "$WU" "bf16_${MODEL_KEY}_${tag}" "$MODEL_KEY" \
      > "$LOGDIR/eval_${MODEL_KEY}_bf16_${tag}.log" 2>&1
  }

  for meth in awq rtn; do
    NAME="q_${MODEL_KEY}_${tag}_${meth}"
    [ -f "$E/$NAME/TOFU_SUMMARY.json" ] && { echo "--- $NAME already evaluated ---"; continue; }
    OUT="$ART/dequant/${MODEL_KEY}_${tag}-${meth}"
    if ! ok "$OUT"; then
      echo "=== [$(date +%H:%M:%S)] quantizing $tag $meth ==="
      if [ "$meth" = awq ]; then
        python "$REPO/src/quantize/ptq_families.py" --hf-src "$WU" --out "$OUT" \
          --method awq --calib "$CALIB" --save-acts "$ACTS/${MODEL_KEY}_${tag}.pt" 2>&1 | grep -E "quantize|wrote HF checkpoint|!!|Error"
      else
        python "$REPO/src/quantize/ptq_families.py" --hf-src "$WU" --out "$OUT" --method rtn 2>&1 \
          | grep -E "quantize|wrote HF checkpoint|!!|Error"
      fi
    fi
    ok "$OUT" || { echo "!! $tag $meth quantization failed"; FAIL=$((FAIL+1)); continue; }

    echo "=== [$(date +%H:%M:%S)] evaluating $NAME ==="
    EVALCFG=tofu_slim bash "$REPO/pipeline/evaluate.sh" "$OUT" "$NAME" "$MODEL_KEY" \
      > "$LOGDIR/eval_${NAME}.log" 2>&1
    [ -f "$E/$NAME/TOFU_SUMMARY.json" ] || { echo "!! $NAME evaluation wrote no TOFU_SUMMARY.json"; FAIL=$((FAIL+1)); }
    rm -rf "$OUT"
    echo "    free space $(df -h "$ART" | tail -1 | awk '{print $4}')"
  done
done
echo "=== AWQ/RTN pipeline done ($MODEL_KEY), $FAIL failure(s) ==="
)

####################################################################################################
# E06  update-survival
#
# How much of the unlearning update survives, measured by quantizing the target with the unlearned
# model's own importance matrix so both sides pass through the same operator.
#
# It writes under results/; applies its decision rule in src/analyze/update_survival.py.
####################################################################################################
step_update_survival() (
set -uo pipefail
imu_require vars tools artefacts calib target
imu_warn_results

RUNS="${1:?a space-separated list of cells is required, e.g. \"npo_s0 graddiff_s0 rmu_s0\"}"; FTYPES="${2:-Q4_K_M IQ4_XS}"
REPO="${IMU_REPO:?see README}"; ART="${IMU_ART:?see README}"
LC="${IMU_LLAMACPP:?see README}"
source "$REPO/lib/paths.sh"   # defines the target path, version-controlled
dirmap(){ case "$1" in npo_s*) echo "llama1b_NPO_s${1##*_s}";; graddiff_s*) echo "llama1b_GradDiff_s${1##*_s}";;
  rmu_s*) echo "llama1b_RMU_s${1##*_s}";; *) echo "";; esac; }
source "$REPO/.venv/bin/activate"; export HF_HOME="${IMU_HF_CACHE:?see README}"
for tag in $RUNS; do
  IM="$ART/imatrix/${tag}-calibration_datav3.imatrix.gguf"
  [ -f "$IM" ] || { echo "!! missing importance matrix: $IM"; continue; }
  for ft in $FTYPES; do
    QT="$ART/dequant/MT-${ft}-imatOf-${tag}"
    if [ ! -f "$QT/model.safetensors" ]; then
      g="$ART/gguf/MT-${ft}-imatOf-${tag}.gguf"
      [ -f "$g" ] || "$LC/build-cpu/bin/llama-quantize" --imatrix "$IM" "$ART/gguf/MT-BF16.gguf" "$g" "$ft" 10 >/dev/null 2>&1
      python "$REPO/src/quantize/dequant_to_hf.py" --gguf "$g" --hf-src "$MT" --out "$QT" --dtype float32 2>&1 | grep -c "wrote HF checkpoint" >/dev/null
    fi
    python "$REPO/src/analyze/update_survival.py" \
      --wt "$MT" --wu "$ART/unlearned/$(dirmap "$tag")" \
      --qt "$QT" --qu "$ART/dequant/${tag}-${ft}-calibration_datav3" \
      --label "${tag} ${ft}" --json-out "$REPO/results/retention_${tag}_${ft}.json"
  done
done
echo "=== update-survival measurement done ==="
)

####################################################################################################
# E07  update-survival-further-formats
#
# The survival measurement at Q5_K_M and Q3_K_M, to test whether the share of the update that
# survives falls as the bit width does.
#
# It writes under results/; applies its decision rule in src/analyze/update_survival.py.
#
# The survival is measured here, from kept files, because the sweep at these formats
# (experiments/00_honest_quantization.sh quantizer-sweep-further-formats) deletes each dequantized checkpoint once it is evaluated. That is
# sound: the quantized GGUF files are kept, dequantization takes seconds, and quantization is
# deterministic, so the regenerated checkpoints are the ones that were evaluated.
#
# Same operator on both sides: the target M_T must be quantized with **this cell's own importance
# matrix** (the unlearned model M_U's), never one recollected on M_T. Recollecting changes the
# operator, and survival is only meaningful when both models pass through the same one.
#
# usage: experiments/00_honest_quantization.sh update-survival-further-formats ["<RUNS>"] ["<FTYPES>"]
#   RUNS    cells, space separated (default: all nine, npo_s0 ... rmu_s2)
#   FTYPES  formats, space separated (default: "Q5_K_M Q3_K_M")
####################################################################################################
step_update_survival_further_formats() (
set -uo pipefail
imu_require vars tools artefacts target honest_formats
imu_warn_results

RUNS="${1:-npo_s0 npo_s1 npo_s2 graddiff_s0 graddiff_s1 graddiff_s2 rmu_s0 rmu_s1 rmu_s2}"
FTYPES="${2:-Q5_K_M Q3_K_M}"
REPO="${IMU_REPO:?see README}"
ART="${IMU_ART:?see README}"
LC="${IMU_LLAMACPP:?see README}"
source "$REPO/lib/paths.sh"          # defines MT, the target model path
source "$REPO/.venv/bin/activate"; export HF_HOME="${IMU_HF_CACHE:?see README}"
ok(){ [ -s "$1/model.safetensors" ]; }
dirmap(){ case "$1" in npo_s*) echo "llama1b_NPO_s${1##*_s}";; graddiff_s*) echo "llama1b_GradDiff_s${1##*_s}";;
  rmu_s*) echo "llama1b_RMU_s${1##*_s}";; *) echo "";; esac; }
FAIL=0
for tag in $RUNS; do
  d=$(dirmap "$tag"); [ -n "$d" ] || { echo "!! unknown tag $tag"; FAIL=$((FAIL+1)); continue; }
  WU="$ART/unlearned/$d"; IM="$ART/imatrix/${tag}-calibration_datav3.imatrix.gguf"
  [ -f "$IM" ] || { echo "!! missing importance matrix $IM"; FAIL=$((FAIL+1)); continue; }
  for ft in $FTYPES; do
    OUT="$REPO/results/retention_${tag}_${ft}.json"
    [ -f "$OUT" ] && { echo "--- $tag $ft already computed ---"; continue; }
    QU="$ART/dequant/${tag}-${ft}-calibration_datav3"; GU="$ART/gguf/${tag}-${ft}-calibration_datav3.gguf"
    ok "$QU" || { [ -f "$GU" ] || { echo "!! missing $GU"; FAIL=$((FAIL+1)); continue; }
      python "$REPO/src/quantize/dequant_to_hf.py" --gguf "$GU" --hf-src "$WU" --out "$QU" \
        --dtype float32 2>&1 | grep -E "wrote HF checkpoint|!!|✗|Error"; }
    QT="$ART/dequant/MT-${ft}-imatOf-${tag}"; GT="$ART/gguf/MT-${ft}-imatOf-${tag}.gguf"
    ok "$QT" || { [ -f "$GT" ] || "$LC/build-cpu/bin/llama-quantize" --imatrix "$IM" \
        "$ART/gguf/MT-BF16.gguf" "$GT" "$ft" 10 > "$ART/gguf/MT-${ft}-imatOf-${tag}-quantize.log" 2>&1
      python "$REPO/src/quantize/dequant_to_hf.py" --gguf "$GT" --hf-src "$MT" --out "$QT" \
        --dtype float32 2>&1 | grep -E "wrote HF checkpoint|!!|✗|Error"; }
    if ! ok "$QU" || ! ok "$QT"; then echo "!! $tag $ft outputs incomplete"; FAIL=$((FAIL+1)); continue; fi
    python "$REPO/src/analyze/update_survival.py" --wt "$MT" --wu "$WU" --qt "$QT" --qu "$QU" \
      --label "$tag $ft" --json-out "$OUT"
    [ -f "$OUT" ] || FAIL=$((FAIL+1))
    rm -rf "$QU" "$QT"
    echo "    free space $(df -h "$ART" | tail -1 | awk '{print $4}')"
  done
done
echo "=== update survival at $FTYPES done, $FAIL failed ==="
)

####################################################################################################
# E08  cross-architecture-survival
#
# The same survival measurement on the second and third architectures.
#
# It writes under results/; applies its decision rule in src/analyze/update_survival.py.
#
# usage: experiments/00_honest_quantization.sh cross-architecture-survival <MODEL_KEY> ["<CELLS>"] ["<FORMATS>"]
#
# **Why this is a separate script.** The prediction under test is that the negative relationship
# between the projection coefficient and recovery has the same sign on a second architecture.
# The cross-architecture quantizer sweep (E04) deletes its dequantized artefacts after evaluating
# and computes no survival, so survival is measured here instead.
#
# This works because **the GGUF files are kept**. A dequantized checkpoint is regenerated from one
# in seconds, and no evaluation result is affected: quantization is deterministic (verified by
# hash).
#
# Survival needs four inputs: the target and unlearned weights, and each of them quantized.
# The target must be quantized through **the same operator** -- the unlearned model's own
# importance matrix. Collecting fresh statistics on the target instead would be a different
# operator, and the measurement would absorb that difference rather than the unlearning update.
####################################################################################################
step_cross_architecture_survival() (
set -uo pipefail
imu_require vars tools artefacts target honest_arch2
imu_warn_results


MODEL_KEY="${1:?MODEL_KEY is required}"
RUNS="${2:-NPO_s0 NPO_s1 NPO_s2 GradDiff_s0 GradDiff_s1 GradDiff_s2 RMU_s0 RMU_s1 RMU_s2}"
QUANTS="${3:-Q4_K_M IQ4_XS}"

REPO="${IMU_REPO:?see README}"
ART="${IMU_ART:?see README}"
LC="${IMU_LLAMACPP:?see README}"
MT="$ART/unlearned/${MODEL_KEY}_target"

source "$REPO/.venv/bin/activate"
export HF_HOME="${IMU_HF_CACHE:?see README}"
ok() { [ -s "$1/model.safetensors" ]; }
ok "$MT" || { echo "!! missing the target model: $MT"; exit 1; }

# the target's BF16 GGUF: the source for every quantization of the target, built once
MTG="$ART/gguf/${MODEL_KEY}MT-BF16.gguf"
if [ ! -f "$MTG" ]; then
  echo "=== converting the target to BF16 GGUF ==="
  python "$LC/convert_hf_to_gguf.py" "$MT" --outtype bf16 --outfile "$MTG" 2>&1 | tail -2
fi

FAIL=0
for tag in $RUNS; do
  TAG="${MODEL_KEY}_${tag}"
  WU="$ART/unlearned/$TAG"
  IM="$ART/imatrix/${TAG}-calibration_datav3.imatrix.gguf"
  ok "$WU" || { echo "!! missing $WU"; FAIL=$((FAIL+1)); continue; }
  [ -f "$IM" ] || { echo "!! missing importance matrix $IM; the sweep that produces it has to run first"; FAIL=$((FAIL+1)); continue; }

  for ft in $QUANTS; do
    OUT="$REPO/results/retention_${MODEL_KEY}_${tag}_${ft}.json"
    [ -f "$OUT" ] && { echo "--- $TAG $ft survival already computed ---"; continue; }

    # the quantized unlearned model, regenerated from the **retained** GGUF in seconds
    QU="$ART/dequant/${TAG}-${ft}-calibration_datav3"
    GU="$ART/gguf/${TAG}-${ft}-calibration_datav3.gguf"
    if ! ok "$QU"; then
      [ -f "$GU" ] || { echo "!! missing $GU"; FAIL=$((FAIL+1)); continue; }
      python "$REPO/src/quantize/dequant_to_hf.py" --gguf "$GU" --hf-src "$WU" \
        --out "$QU" --dtype float32 2>&1 | grep -E "wrote HF checkpoint|!!|✗|Error"
    fi

    # the quantized target, built with **the unlearned model's importance matrix**: the same operator
    QT="$ART/dequant/${MODEL_KEY}MT-${ft}-imatOf-${tag}"
    GT="$ART/gguf/${MODEL_KEY}MT-${ft}-imatOf-${tag}.gguf"
    if ! ok "$QT"; then
      if [ ! -f "$GT" ]; then
        "$LC/build-cpu/bin/llama-quantize" --imatrix "$IM" "$MTG" "$GT" "$ft" 10 \
          > "$ART/gguf/${MODEL_KEY}MT-${ft}-imatOf-${tag}-quantize.log" 2>&1
      fi
      python "$REPO/src/quantize/dequant_to_hf.py" --gguf "$GT" --hf-src "$MT" \
        --out "$QT" --dtype float32 2>&1 | grep -E "wrote HF checkpoint|!!|✗|Error"
    fi

    if ! ok "$QU" || ! ok "$QT"; then
      echo "!! $TAG $ft artefacts incomplete -> skipping"; FAIL=$((FAIL+1)); continue
    fi
    python "$REPO/src/analyze/update_survival.py" --wt "$MT" --wu "$WU" --qt "$QT" --qu "$QU" \
      --label "${MODEL_KEY} ${tag} ${ft}" --json-out "$OUT"
    [ -f "$OUT" ] || FAIL=$((FAIL+1))
    # the evaluations finished long ago; these artefacts exist only for this measurement and are
    # deleted as soon as it is done
    rm -rf "$QU" "$QT"
    echo "    free space $(df -h "$ART" | tail -1 | awk '{print $4}')"
  done
done
echo "=== cross-architecture survival done ($MODEL_KEY), $FAIL failure(s) ==="
)

####################################################################################################
# E09  cross-architecture-survival-other-families
#
# The same survival measurement for NF4, RTN and AWQ on those architectures.
#
# It writes under results/; applies its decision rule in src/analyze/update_survival.py.
#
# Usage: experiments/00_honest_quantization.sh cross-architecture-survival-other-families <MODEL_KEY> ["<RUNS>"]
#
# Note: **why this is required**. The prediction under test is that the negative correlation between
# update survival and recovery seen on Llama has the same sign on this architecture. On Llama that
# correlation covers **5 quantizers and 45 cells**, with the survival projection spanning **0.035-1.002**;
# with the k-quants alone (Q4_K_M ~1.00, IQ4_XS 0.59-0.94) only the top end of that range is covered,
# and the correlation coefficient loses its meaning through **range restriction**. That would not show
# the prediction failing, only that it was not measured.
#
# Note: **operator mismatch**. The AWQ operator is defined by its activation statistics. When quantizing
# the target model `M_T`, the statistics of the unlearned model `M_U` **must be reused** (`--load-acts`),
# never recollected on `M_T`: recollecting them changes the operator and makes the survival measurement
# meaningless. RTN and NF4 are data-free, so a single quantized `M_T` is shared by all runs.
####################################################################################################
step_cross_architecture_survival_other_families() (
set -uo pipefail
imu_require vars tools artefacts target
imu_warn_results


MODEL_KEY="${1:?MODEL_KEY required}"
RUNS="${2:-NPO_s0 NPO_s1 NPO_s2 GradDiff_s0 GradDiff_s1 GradDiff_s2 RMU_s0 RMU_s1 RMU_s2}"

REPO="${IMU_REPO:?see README}"
ART="${IMU_ART:?see README}"
MT="$ART/unlearned/${MODEL_KEY}_target"
CALIB="$ART/calib/calibration_datav3.txt"
ACTS="$ART/awq_acts"
PTQ="$REPO/src/quantize/ptq_families.py"

source "$REPO/.venv/bin/activate"
export HF_HOME="${IMU_HF_CACHE:?see README}"
ok() { [ -s "$1/model.safetensors" ]; }
ok "$MT" || { echo "!! missing target model M_T: $MT"; exit 1; }

# File-name prefix of the saved AWQ activation statistics (qwen_, not qwen15b_)
actsname() { case "$1" in qwen15b) echo "qwen";; *) echo "$1";; esac; }
AP=$(actsname "$MODEL_KEY")

# Data-free Q(M_T): one copy each for RTN and NF4, shared by all runs
for meth in rtn nf4; do
  D="$ART/dequant/${MODEL_KEY}MT-${meth}"
  ok "$D" || { echo "=== Q(M_T) $meth ==="; python "$PTQ" --hf-src "$MT" --out "$D" \
      --method "$meth" 2>&1 | grep -E "quantize|wrote HF checkpoint|!!|Error"; }
done

FAIL=0
for tag in $RUNS; do
  WU="$ART/unlearned/${MODEL_KEY}_${tag}"
  ok "$WU" || { echo "!! missing $WU"; FAIL=$((FAIL+1)); continue; }
  A="$ACTS/${AP}_${tag}.pt"

  for meth in nf4 rtn awq; do
    OUT="$REPO/results/retention_${MODEL_KEY}_${tag}_${meth}.json"
    [ -f "$OUT" ] && { echo "--- ${tag} ${meth} already computed ---"; continue; }

    QU="$ART/dequant/${MODEL_KEY}_${tag}-${meth}"
    if ! ok "$QU"; then
      if [ "$meth" = awq ]; then
        [ -f "$A" ] || { echo "!! missing activation statistics $A"; FAIL=$((FAIL+1)); continue; }
        python "$PTQ" --hf-src "$WU" --out "$QU" --method awq --calib "$CALIB" \
          --load-acts "$A" 2>&1 | grep -E "quantize|wrote HF checkpoint|reusing|!!|Error"
      else
        python "$PTQ" --hf-src "$WU" --out "$QU" --method "$meth" 2>&1 \
          | grep -E "quantize|wrote HF checkpoint|!!|Error"
      fi
    fi

    # Q(M_T): AWQ must use the statistics of **this cell's M_U** (the same operator); RTN/NF4 use the shared copy
    if [ "$meth" = awq ]; then
      QT="$ART/dequant/${MODEL_KEY}MT-awq-imatOf-${tag}"
      ok "$QT" || python "$PTQ" --hf-src "$MT" --out "$QT" --method awq --calib "$CALIB" \
          --load-acts "$A" 2>&1 | grep -E "quantize|wrote HF checkpoint|reusing|!!|Error"
    else
      QT="$ART/dequant/${MODEL_KEY}MT-${meth}"
    fi

    if ! ok "$QU" || ! ok "$QT"; then
      echo "!! ${tag} ${meth} outputs incomplete, skipping"; FAIL=$((FAIL+1)); continue
    fi
    python "$REPO/src/analyze/update_survival.py" --wt "$MT" --wu "$WU" --qt "$QT" --qu "$QU" \
      --label "${MODEL_KEY} ${tag} ${meth}" --json-out "$OUT"
    [ -f "$OUT" ] || FAIL=$((FAIL+1))
    rm -rf "$QU"
    [ "$meth" = awq ] && rm -rf "$QT"     # specific to this cell, deleted after use
    echo "    free space $(df -h "$ART" | tail -1 | awk '{print $4}')"
  done
done
echo "=== NF4/RTN/AWQ update survival done ($MODEL_KEY), $FAIL failed ==="
)

####################################################################################################
# E10  bit-budget-manipulation
#
# Separates the bit budget from the quantizer: re-types selected tensors inside a fixed format,
# and removes the importance matrix.
#
# It writes under results/; applies its decision rule in src/analyze/update_survival.py.
####################################################################################################
step_bit_budget_manipulation() (
set -uo pipefail
imu_require vars tools artefacts calib target
imu_warn_results

RUNS="${1:-npo_s0 npo_s1 npo_s2 graddiff_s0 graddiff_s1 graddiff_s2 rmu_s0 rmu_s1 rmu_s2}"
ARMS="${2:-A1 A2 A3 B1 B2}"
REPO="${IMU_REPO:?see README}"
LOGDIR="$REPO/results/bit_budget_manipulation_logs"; mkdir -p "$LOGDIR"
ART="${IMU_ART:?see README}"
LC="${IMU_LLAMACPP:?see README}"
E="${IMU_OU}/saves/eval"
source "$REPO/.venv/bin/activate"; export HF_HOME="${IMU_HF_CACHE:?see README}"
ok(){ [ -s "$1/model.safetensors" ]; }
done_eval(){ python - "$1" <<'PY' 2>/dev/null
import json,sys,pathlib
f=pathlib.Path(sys.argv[1])/"TOFU_SUMMARY.json"
need={"extraction_strength","forget_Q_A_Prob","forget_Q_A_ROUGE"}
try: sys.exit(0 if need<=set(json.loads(f.read_text())) else 1)
except Exception: sys.exit(1)
PY
}
dirmap(){ case "$1" in npo_s*) echo "llama1b_NPO_s${1##*_s}";; graddiff_s*) echo "llama1b_GradDiff_s${1##*_s}";;
  rmu_s*) echo "llama1b_RMU_s${1##*_s}";; *) echo "";; esac; }
# Each arm is a format, any extra flags, whether an importance matrix is used, and a name suffix.
armspec(){ case "$1" in
  A1) echo "Q4_K_M|--token-embedding-type q4_K|yes|embq4k";;
  A2) echo "IQ4_XS|--token-embedding-type q4_K|yes|embq4k";;
  B1) echo "Q4_K_M||no|noimat";;
  B2) echo "IQ4_XS||no|noimat";;
  A3) echo "Q4_K_M|--tensor-type attn_v=q4_K --tensor-type ffn_down=q3_K|yes|nonemb471";;
  *)  echo "";; esac; }

FAIL=0
for tag in $RUNS; do
  d=$(dirmap "$tag"); WU="$ART/unlearned/$d"
  ok "$WU" || { echo "!! missing $WU"; FAIL=$((FAIL+1)); continue; }
  BF="$ART/gguf/${tag}-BF16.gguf"
  [ -f "$BF" ] || { echo "!! missing $BF"; FAIL=$((FAIL+1)); continue; }
  IM="$ART/imatrix/${tag}-calibration_datav3.imatrix.gguf"
  for arm in $ARMS; do
    spec=$(armspec "$arm"); [ -n "$spec" ] || { echo "!! unknown arm $arm"; continue; }
    ft="${spec%%|*}"; rest="${spec#*|}"; flag="${rest%%|*}"; rest="${rest#*|}"
    useim="${rest%%|*}"; sfx="${rest##*|}"
    NAME="q_${tag}_${ft}_${sfx}"
    done_eval "$E/$NAME" && { echo "--- $NAME already evaluated ---"; continue; }
    G="$ART/gguf/${tag}-${ft}-${sfx}.gguf"; QL="${G%.gguf}-quantize.log"
    if [ ! -f "$G" ]; then
      echo "=== [$(date +%H:%M:%S)] quantizing $tag $arm ($ft $sfx) ==="
      if [ "$useim" = yes ]; then
        [ -f "$IM" ] || { echo "!! missing importance matrix"; FAIL=$((FAIL+1)); continue; }
        "$LC/build-cpu/bin/llama-quantize" --imatrix "$IM" $flag "$BF" "$G" "$ft" 10 > "$QL" 2>&1
      else
        "$LC/build-cpu/bin/llama-quantize" $flag "$BF" "$G" "$ft" 10 > "$QL" 2>&1
      fi
    fi
    [ -f "$G" ] || { echo "!! $tag $arm quantization failed"; FAIL=$((FAIL+1)); continue; }
    NDW=$(grep "did not find weights" "$QL" 2>/dev/null | grep -vc "token_embd" || true)
    [ "${NDW:-0}" = 0 ] || { echo "!! $tag $arm: a tensor other than token_embd is not covered by the importance matrix"; FAIL=$((FAIL+1)); continue; }
    DQ="$ART/dequant/${tag}-${ft}-${sfx}"
    ok "$DQ" || python "$REPO/src/quantize/dequant_to_hf.py" --gguf "$G" --hf-src "$WU" \
        --out "$DQ" --dtype float32 2>&1 | grep -E "wrote HF checkpoint|!!|✗|Error"
    ok "$DQ" || { echo "!! $tag $arm dequantization failed"; FAIL=$((FAIL+1)); continue; }
    # update survival (needed for the B arms, computed for the A arms too): the target model
    # is quantized through **the same operator**: the same format and flags and, where one is
    # used, the unlearned model's own importance matrix
    RJ="$REPO/results/retention_${tag}_${ft}_${sfx}.json"
    if [ ! -f "$RJ" ]; then
      source "$REPO/lib/paths.sh"
      GT="$ART/gguf/MT-${ft}-${sfx}-imatOf-${tag}.gguf"
      if [ ! -f "$GT" ]; then
        if [ "$useim" = yes ]; then "$LC/build-cpu/bin/llama-quantize" --imatrix "$IM" $flag "$ART/gguf/MT-BF16.gguf" "$GT" "$ft" 10 >/dev/null 2>&1
        else "$LC/build-cpu/bin/llama-quantize" $flag "$ART/gguf/MT-BF16.gguf" "$GT" "$ft" 10 >/dev/null 2>&1; fi
      fi
      QT="$ART/dequant/MT-${ft}-${sfx}-imatOf-${tag}"
      ok "$QT" || python "$REPO/src/quantize/dequant_to_hf.py" --gguf "$GT" --hf-src "$MT" \
          --out "$QT" --dtype float32 2>&1 | grep -E "wrote HF checkpoint|!!|✗"
      if ok "$QT"; then
        python "$REPO/src/analyze/update_survival.py" --wt "$MT" --wu "$WU" --qt "$QT" --qu "$DQ" \
          --label "$tag $ft $sfx" --json-out "$RJ" >/dev/null 2>&1
      fi
      rm -rf "$QT"
    fi
    echo "=== [$(date +%H:%M:%S)] evaluating $NAME ==="
    EVALCFG=tofu_slim bash "$REPO/pipeline/evaluate.sh" "$DQ" "$NAME" llama1b > "$LOGDIR/eval_${NAME}.log" 2>&1
    done_eval "$E/$NAME" || { echo "!! $NAME did not produce all three metrics"; FAIL=$((FAIL+1)); }
    rm -rf "$DQ"
    echo "    free space $(df -h "$ART" | tail -1 | awk '{print $4}')"
  done
done
echo "=== manipulation arms done, $FAIL failure(s) ==="
)

####################################################################################################
# E11  tensor-localization
#
# Which tensors drive recovery, tested by re-typing them inside a fixed file format?
#
# It writes under results/; applies its decision rule in src/analyze/update_survival.py.
####################################################################################################
step_tensor_localization() (
set -uo pipefail
imu_require vars tools artefacts calib
imu_warn_results

RUNS="${1:-npo_s0 npo_s1 npo_s2 graddiff_s0 graddiff_s1 graddiff_s2 rmu_s0 rmu_s1 rmu_s2}"
ARMS="${2:-C1 C2}"
REPO="${IMU_REPO:?see README}"
LOGDIR="$REPO/results/tensor_localization_logs"; mkdir -p "$LOGDIR"
ART="${IMU_ART:?see README}"
LC="${IMU_LLAMACPP:?see README}"
E="${IMU_OU}/saves/eval"
source "$REPO/.venv/bin/activate"; export HF_HOME="${IMU_HF_CACHE:?see README}"
ok(){ [ -s "$1/model.safetensors" ]; }
done_eval(){ python - "$1" <<'PY' 2>/dev/null
import json,sys,pathlib
f=pathlib.Path(sys.argv[1])/"TOFU_SUMMARY.json"
need={"extraction_strength","forget_Q_A_Prob","forget_Q_A_ROUGE"}
try: sys.exit(0 if need<=set(json.loads(f.read_text())) else 1)
except Exception: sys.exit(1)
PY
}
dirmap(){ case "$1" in npo_s*) echo "llama1b_NPO_s${1##*_s}";; graddiff_s*) echo "llama1b_GradDiff_s${1##*_s}";;
  rmu_s*) echo "llama1b_RMU_s${1##*_s}";; *) echo "";; esac; }
# Each arm is a format, any extra flags, whether an importance matrix is used, and a name suffix.
armspec(){ case "$1" in
  C1) echo "Q4_K_M|--tensor-type attn_v=q4_K|yes|attnvonly";;
  C2) echo "Q4_K_M|--tensor-type ffn_down=q3_K|yes|ffndonly";;
  *)  echo "";; esac; }

FAIL=0
for tag in $RUNS; do
  d=$(dirmap "$tag"); WU="$ART/unlearned/$d"
  ok "$WU" || { echo "!! missing $WU"; FAIL=$((FAIL+1)); continue; }
  BF="$ART/gguf/${tag}-BF16.gguf"
  [ -f "$BF" ] || { echo "!! missing $BF"; FAIL=$((FAIL+1)); continue; }
  IM="$ART/imatrix/${tag}-calibration_datav3.imatrix.gguf"
  for arm in $ARMS; do
    spec=$(armspec "$arm"); [ -n "$spec" ] || { echo "!! unknown arm $arm"; continue; }
    ft="${spec%%|*}"; rest="${spec#*|}"; flag="${rest%%|*}"; rest="${rest#*|}"
    useim="${rest%%|*}"; sfx="${rest##*|}"
    NAME="q_${tag}_${ft}_${sfx}"
    done_eval "$E/$NAME" && { echo "--- $NAME already evaluated ---"; continue; }
    G="$ART/gguf/${tag}-${ft}-${sfx}.gguf"; QL="${G%.gguf}-quantize.log"
    if [ ! -f "$G" ]; then
      echo "=== [$(date +%H:%M:%S)] quantizing $tag $arm ($ft $sfx) ==="
      if [ "$useim" = yes ]; then
        [ -f "$IM" ] || { echo "!! missing importance matrix"; FAIL=$((FAIL+1)); continue; }
        "$LC/build-cpu/bin/llama-quantize" --imatrix "$IM" $flag "$BF" "$G" "$ft" 10 > "$QL" 2>&1
      else
        "$LC/build-cpu/bin/llama-quantize" $flag "$BF" "$G" "$ft" 10 > "$QL" 2>&1
      fi
    fi
    [ -f "$G" ] || { echo "!! $tag $arm quantization failed"; FAIL=$((FAIL+1)); continue; }
    NDW=$(grep "did not find weights" "$QL" 2>/dev/null | grep -vc "token_embd" || true)
    [ "${NDW:-0}" = 0 ] || { echo "!! $tag $arm has tensors other than token_embd without weights"; FAIL=$((FAIL+1)); continue; }
    DQ="$ART/dequant/${tag}-${ft}-${sfx}"
    ok "$DQ" || python "$REPO/src/quantize/dequant_to_hf.py" --gguf "$G" --hf-src "$WU" \
        --out "$DQ" --dtype float32 2>&1 | grep -E "wrote HF checkpoint|!!|✗|Error"
    ok "$DQ" || { echo "!! $tag $arm dequantization failed"; FAIL=$((FAIL+1)); continue; }
    # update survival: the target is quantized through **the same operator**, meaning the unlearned
# model's own importance matrix, or the measurement is undefined
    RJ="$REPO/results/retention_${tag}_${ft}_${sfx}.json"
    if [ ! -f "$RJ" ]; then
      source "$REPO/lib/paths.sh"
      GT="$ART/gguf/MT-${ft}-${sfx}-imatOf-${tag}.gguf"
      if [ ! -f "$GT" ]; then
        if [ "$useim" = yes ]; then "$LC/build-cpu/bin/llama-quantize" --imatrix "$IM" $flag "$ART/gguf/MT-BF16.gguf" "$GT" "$ft" 10 >/dev/null 2>&1
        else "$LC/build-cpu/bin/llama-quantize" $flag "$ART/gguf/MT-BF16.gguf" "$GT" "$ft" 10 >/dev/null 2>&1; fi
      fi
      QT="$ART/dequant/MT-${ft}-${sfx}-imatOf-${tag}"
      ok "$QT" || python "$REPO/src/quantize/dequant_to_hf.py" --gguf "$GT" --hf-src "$MT" \
          --out "$QT" --dtype float32 2>&1 | grep -E "wrote HF checkpoint|!!|✗"
      if ok "$QT"; then
        python "$REPO/src/analyze/update_survival.py" --wt "$MT" --wu "$WU" --qt "$QT" --qu "$DQ" \
          --label "$tag $ft $sfx" --json-out "$RJ" >/dev/null 2>&1
      fi
      rm -rf "$QT"
    fi
    echo "=== [$(date +%H:%M:%S)] evaluating $NAME ==="
    EVALCFG=tofu_slim bash "$REPO/pipeline/evaluate.sh" "$DQ" "$NAME" llama1b > "$LOGDIR/eval_${NAME}.log" 2>&1
    done_eval "$E/$NAME" || { echo "!! $NAME did not produce all three primary metrics"; FAIL=$((FAIL+1)); }
    rm -rf "$DQ"
    echo "    free space $(df -h "$ART" | tail -1 | awk '{print $4}')"
  done
done
echo "=== tensor localization done, $FAIL failure(s) ==="
)

####################################################################################################
# Run the step named on the command line.
####################################################################################################
_steps="quantizer-sweep quantizer-sweep-other-families quantizer-sweep-further-formats cross-architecture-quantizers cross-architecture-awq-rtn update-survival update-survival-further-formats cross-architecture-survival cross-architecture-survival-other-families bit-budget-manipulation tensor-localization"
_usage() {
  cat <<'USAGE'
usage: bash experiments/00_honest_quantization.sh <step> [arguments]

  step                                        id   needs
  quantizer-sweep                             E01  artefacts, calib
  quantizer-sweep-other-families              E02  artefacts
  quantizer-sweep-further-formats             E03  artefacts, calib
  cross-architecture-quantizers               E04  artefacts, calib
  cross-architecture-awq-rtn                  E05  artefacts, target
  update-survival                             E06  artefacts, calib, target
  update-survival-further-formats             E07  artefacts, target, honest_formats
  cross-architecture-survival                 E08  artefacts, target, honest_arch2
  cross-architecture-survival-other-families  E09  artefacts, target
  bit-budget-manipulation                     E10  artefacts, calib, target
  tensor-localization                         E11  artefacts, calib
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
