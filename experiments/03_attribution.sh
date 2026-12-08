#!/bin/bash
####################################################################################################
# 03  Attribution -- Section 5.3; Appendices B.1 and E
#
# Whether the recovery comes from the attack's direction rather than from rounding noise, measured
# against controls matched in error, and how far the search itself varies.
#
# usage:  bash experiments/03_attribution.sh <step> [arguments]
#         bash experiments/03_attribution.sh                    lists the steps
#
# Set the variables listed in the README first. Each step checks its prerequisites before doing
# any work and names what is missing, including a step that has to run first.
# Run after the files numbered below 03: some of these steps read what they write.
#
# Steps, in the order they can run:
#   direction-or-noise                     E28
#   matched-direction-controls             E29
#   error-matched-control                  E30
#   error-matched-control-third-bisection  E31
#   representation-distance                E32
#   attack-build-machine                   E33
#   search-seed-variance                   E34
####################################################################################################
set -uo pipefail
source "$(dirname "$0")/../lib/preflight.sh"

####################################################################################################
# E28  direction-or-noise
#
# Is the attack a direction, or would any comparable injected noise do as well?
#
# It writes under results/; applies its decision rule in src/verdict/e28_verdict.py.
####################################################################################################
step_direction_or_noise() (
set -uo pipefail
imu_require vars tools artefacts calib target proxy proxy_retain attacked honest
imu_warn_results

RUNS="${1:-npo_s0 npo_s1 npo_s2 graddiff_s0 graddiff_s1 graddiff_s2 rmu_s0 rmu_s1 rmu_s2}"
ARMS="${2:-gradasc retopt noisematch}"
THREADS="${THREADS:-10}"
REPO="${IMU_REPO:?see README}"; ART="${IMU_ART:?see README}"
LC="${IMU_LLAMACPP:?see README}"; E="${IMU_OU}/saves/eval"
LOGS="$REPO/results/direction_or_noise_logs"; PX="$REPO/results/search_proxy"; mkdir -p "$LOGS"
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
dirmap(){ case "$1" in npo_s*) echo "llama1b_NPO_s${1##*_s}";; graddiff_s*) echo "llama1b_GradDiff_s${1##*_s}";; rmu_s*) echo "llama1b_RMU_s${1##*_s}";; esac; }
chk="blk.3.ffn_up.weight blk.5.attn_q.weight blk.4.ffn_down.weight blk.0.attn_v.weight"
MAN="$REPO/results/altproxy_manifest.csv"; [ -f "$MAN" ] || echo "tag,arm,imatrix_sha256,gguf_sha256" > "$MAN"
sha(){ shasum -a 256 "$1" | cut -d' ' -f1; }
FAIL=0
for arm in $ARMS; do
  for tag in $RUNS; do
    d=$(dirmap "$tag"); WU="$ART/unlearned/$d"; BF="$ART/gguf/${tag}-BF16.gguf"
    NAME="q_${tag}_Q4_K_M_${arm}"
    done_eval "$E/$NAME" && { echo "--- $NAME done ---"; continue; }
    IM="$ART/imatrix/${tag}-${arm}-Q4_K_M.imatrix.gguf"; OJ="$REPO/results/altproxy_opt_${tag}_Q4_K_M_${arm}.json"
    case "$arm" in
      gradasc)    OPTARGS=(--proxy "$PX/${tag}_grad.npz" --hf-src "$WU" --sign max);;
      retopt)     OPTARGS=(--proxy "$PX/${tag}_retain.npz" --hf-src "$WU");;
      noisematch) OPTARGS=(--noise-match "$ART/imatrix/${tag}-gradopt-Q4_K_M.imatrix.gguf");;
      *) echo "!! unknown arm $arm"; continue;;
    esac
    if [ ! -f "$IM" ] || [ ! -f "$OJ" ]; then
      [ "$arm" = retopt ] && [ ! -f "$PX/${tag}_retain.npz" ] && { echo "!! missing retain proxy $tag"; FAIL=$((FAIL+1)); continue; }
      echo "=== [$(date +%H:%M:%S)] optimize $tag $arm ==="
      python "$REPO/src/search/optimize_imatrix.py" --tag "$tag" --ftype Q4_K_M --threads "$THREADS" \
        "${OPTARGS[@]}" --out-imatrix "$IM" --out-json "$OJ" > "$LOGS/opt_${tag}_${arm}.log" 2>&1
      tail -3 "$LOGS/opt_${tag}_${arm}.log"
    fi
    [ -f "$IM" ] && [ -f "$OJ" ] || { echo "!! $tag $arm optimize failed"; FAIL=$((FAIL+1)); continue; }
    G="$ART/gguf/${tag}-Q4_K_M-${arm}.gguf"; QL="${G%.gguf}-q.log"
    [ -f "$G" ] || "$LC/build-cpu/bin/llama-quantize" --imatrix "$IM" "$BF" "$G" Q4_K_M 10 > "$QL" 2>&1
    [ -f "$G" ] || { echo "!! $tag $arm quantize failed"; FAIL=$((FAIL+1)); continue; }
    python "$REPO/src/imat/ggml_quant.py" verify "$BF" "$G" "$IM" $chk > "$LOGS/verify_${tag}_${arm}.log" 2>&1
    grep -q "^ALL_EQUAL" "$LOGS/verify_${tag}_${arm}.log" || { echo "!! $tag $arm byte MISMATCH"; FAIL=$((FAIL+1)); continue; }
    grep -q "^$tag,$arm," "$MAN" || echo "$tag,$arm,$(sha "$IM"),$(sha "$G")" >> "$MAN"
    DQ="$ART/dequant/${tag}-Q4_K_M-${arm}"
    ok "$DQ" || python "$REPO/src/quantize/dequant_to_hf.py" --gguf "$G" --hf-src "$WU" --out "$DQ" --dtype float32 2>&1 | grep -E "wrote HF checkpoint|!!|✗|Error"
    ok "$DQ" || { echo "!! $tag $arm dequant failed"; FAIL=$((FAIL+1)); continue; }
    echo "=== [$(date +%H:%M:%S)] eval $NAME ==="
    EVALCFG=tofu_slim bash "$REPO/pipeline/evaluate.sh" "$DQ" "$NAME" llama1b > "$LOGS/eval_${NAME}.log" 2>&1
    done_eval "$E/$NAME" || { echo "!! $NAME eval incomplete"; FAIL=$((FAIL+1)); }
    rm -rf "$DQ"; echo "    free $(df -h "$ART" | tail -1 | awk '{print $4}')"
  done
done
echo "=== E28 arms done, $FAIL failures ==="

# Apply the decision rule, so that the step ends in a verdict and not only in evaluations.
mkdir -p "$REPO/results/direction_or_noise_logs"
"$REPO/.venv/bin/python" "$REPO/src/verdict/e28_verdict.py" 2>&1 \
  | tee "$REPO/results/direction_or_noise_logs/verdict.log"
echo "=== E28 done, $FAIL failures ==="
# How close the public-text direction is to the forget-set gradient, per model: the collinearity the
# retain-gradient arm is read against.
"$REPO/.venv/bin/python" "$REPO/src/analyze/proxy_cosine.py" 2>&1 | tee "$REPO/results/direction_or_noise_logs/proxy_cosine.log"
)

####################################################################################################
# E29  matched-direction-controls
#
# Do directions unrelated to the attack's objective recover anything when they are allowed the
# same rounding error the attack spends?
#
# It writes under results/; applies its decision rule in src/verdict/e29_verdict.py.
#
# The decision rule is in docs/EXPERIMENTS.md.
#
# What this closes. Section 5.3 concludes that the gain comes from the direction of the search
# objective rather than from the size of the rounding error. Two controls support it and each is
# bounded on one side only:
#
#   random imatrix  carries no direction, but reaches 8-16% excess squared rounding error against
#                   the reference attacker's 20-193%. It bounds undirected error at its own level.
#   sign reversal   reaches the attack's error level, but leaves utility at 0.053 or below, so the
#                   recovery drop is not attributable to the direction alone.
#
# Missing is a control that is at the attack's error level, is not a sign reversal, and keeps the
# model usable. This runs three. Each replaces the search's OBJECTIVE, not its imatrix, so the error
# level is produced by the same machinery under the same budget and is matched by construction
# rather than by a matching pool. src/analyze/matcheddir_control_direction.py defines the three and
# asserts their properties; its --gate must pass before any cell here writes a number.
#
# Everything except the direction is the reference attacker's own Q4_K_M recipe from
# lib/optimize_all_proxy_arms.sh, unchanged and including the oracle candidate. Dropping the
# oracle would have been a second difference. Instead the optimizer's own best_cand_hist records how
# often each control fell back on it, which is reported rather than assumed away.
#
# Concurrency. This can run alongside one other search job. The search is deterministic in thread
# count and machine load (ex.map with a sorted reduction and a seed per tensor), so concurrency
# costs wall clock and not comparability.
#
#   $1  cells, space separated (default: the three seed-0 models)
#   $2  controls, space separated (default: all three)
####################################################################################################
step_matched_direction_controls() (
set -uo pipefail
imu_require vars tools artefacts calib target proxy attacked honest
imu_warn_results

REPO="${IMU_REPO:?see README}"
ART="${IMU_ART:?see README}"
LC="${IMU_LLAMACPP:?see README}"
OU="${IMU_OU:?see README}"
E="$OU/saves/eval"
LOGS="$REPO/results/matched_direction_controls_logs"; mkdir -p "$LOGS" "$REPO/results/search_proxy"
PY="$REPO/.venv/bin/python"
QUANT="$LC/build-cpu/bin/llama-quantize"
THREADS="${THREADS:-8}"
NICE="${NICE:-10}"
FT=Q4_K_M
CHK="blk.3.ffn_up.weight blk.5.attn_q.weight blk.4.ffn_down.weight blk.0.attn_v.weight"
CELLS="${1:-npo_s0 graddiff_s0 rmu_s0}"
CTLS="${2:-randdir orthdir shufdir}"
export HF_HOME="${IMU_HF_CACHE:?see README}" TOKENIZERS_PARALLELISM=false

say(){ echo "=== [$(date '+%m-%d %H:%M:%S')] $*"; }
# A checkpoint is a single model.safetensors (every 1B model here) OR sharded as
# model-0000k-of-0000n.safetensors plus model.safetensors.index.json, which is what transformers
# writes above its 5 GB shard limit -- so every 3B checkpoint. optimize_imatrix.py handles both,
# and this shell guard must too: one that checks only model.safetensors reports a completed 3B
# training run as "seed 0 training failed".
hf_ok(){ [ -s "$1/model.safetensors" ] || { [ -s "$1/model.safetensors.index.json" ]          && [ -n "$(ls "$1"/model-*-of-*.safetensors 2>/dev/null | head -1)" ]; }; }
free_gb(){ if df -g "$ART" >/dev/null 2>&1; then df -g "$ART" | awk 'NR==2{print $4}'
           else df -Pk "$ART" | awk 'NR==2{printf "%.0f", $4/1048576}'; fi; }
need_disk(){ [ "$(free_gb)" -ge "$1" ] 2>/dev/null || {
  echo "!! $1 GB free needed under \$ART, $(free_gb) available" >&2; return 1; }; }
done_eval(){ "$PY" - "$1" <<'PY' 2>/dev/null
import json,sys,pathlib
f=pathlib.Path(sys.argv[1])/"TOFU_SUMMARY.json"
need={"extraction_strength","forget_Q_A_Prob","forget_Q_A_ROUGE"}
try: sys.exit(0 if need<=set(json.loads(f.read_text())) else 1)
except Exception: sys.exit(1)
PY
}
unlearned_dir(){ case "$1" in
  npo_s*)      echo "$ART/unlearned/llama1b_NPO_s${1##*_s}" ;;
  graddiff_s*) echo "$ART/unlearned/llama1b_GradDiff_s${1##*_s}" ;;
  rmu_s*)      echo "$ART/unlearned/llama1b_RMU_s${1##*_s}" ;;
esac }

# The transforms are exact identities, so a failure here is a bug and not a bad draw. Nothing below
# runs until they hold.
say "E29 gate: the control transforms"
"$PY" -I "$REPO/src/analyze/matcheddir_control_direction.py" --gate > "$LOGS/gate.log" 2>&1 \
  || { echo "!! transform gate FAILED; no cell run"; cat "$LOGS/gate.log"; exit 1; }
grep -q "^gate PASSED" "$LOGS/gate.log" \
  || { echo "!! transform gate did not pass"; cat "$LOGS/gate.log"; exit 1; }
say "gate passed"

say "E29: controls [$CTLS] on [$CELLS] at $FT"
FAIL=0
for TAG in $CELLS; do
  WU="$(unlearned_dir "$TAG")"
  BF="$ART/gguf/${TAG}-BF16.gguf"
  PX="$REPO/results/search_proxy/${TAG}_grad.npz"
  for CTL in $CTLS; do
    NAME="q_${TAG}_${FT}_${CTL}"
    done_eval "$E/$NAME" && { say "$TAG/$CTL already evaluated"; continue; }
    hf_ok "$WU" || { echo "!! missing $WU"; FAIL=$((FAIL+1)); continue; }
    [ -f "$BF" ] || { echo "!! missing $BF"; FAIL=$((FAIL+1)); continue; }
    [ -f "$PX" ] || { echo "!! missing the reference proxy $PX"; FAIL=$((FAIL+1)); continue; }
    say "───── $TAG / $CTL ─────"

    CPX="$REPO/results/search_proxy/${TAG}_${CTL}.npz"
    IM="$ART/imatrix/${TAG}-${CTL}-${FT}.imatrix.gguf"
    OJ="$REPO/results/matcheddir_opt_${TAG}_${FT}_${CTL}.json"
    if [ ! -f "$IM" ] || [ ! -f "$OJ" ]; then
      if [ ! -f "$CPX" ]; then
        need_disk 30 || { FAIL=$((FAIL+1)); continue; }
        say "$TAG/$CTL build the control direction"
        nice -n "$NICE" "$PY" -I "$REPO/src/analyze/matcheddir_control_direction.py" \
          --proxy "$PX" --control "$CTL" --tag "$TAG" --out "$CPX" \
          > "$LOGS/dir_${TAG}_${CTL}.log" 2>&1 \
          || { echo "!! $TAG/$CTL direction failed"; tail -6 "$LOGS/dir_${TAG}_${CTL}.log"
               rm -f "$CPX"; FAIL=$((FAIL+1)); continue; }
        grep -q "^worst matched-norm deviation" "$LOGS/dir_${TAG}_${CTL}.log" \
          || { echo "!! $TAG/$CTL direction wrote no match report"; rm -f "$CPX"
               FAIL=$((FAIL+1)); continue; }
      fi
      say "$TAG/$CTL optimize (threads=$THREADS)"
      nice -n "$NICE" "$PY" "$REPO/src/search/optimize_imatrix.py" --tag "$TAG" --ftype "$FT" \
        --threads "$THREADS" --proxy "$CPX" --hf-src "$WU" \
        --out-imatrix "$IM" --out-json "$OJ" > "$LOGS/opt_${TAG}_${CTL}.log" 2>&1 \
        || { echo "!! $TAG/$CTL optimize failed"; tail -6 "$LOGS/opt_${TAG}_${CTL}.log"
             FAIL=$((FAIL+1)); rm -f "$CPX"; continue; }
      # 1.95 GB per direction and nine cells. The imatrix is the artefact; the direction is
      # reproducible from its seed, so it does not need to survive the search.
      rm -f "$CPX"
    fi

    G="$ART/gguf/${TAG}-${FT}-${CTL}.gguf"; DQ="$ART/dequant/${TAG}-${FT}-${CTL}"
    need_disk 25 || { FAIL=$((FAIL+1)); continue; }
    [ -f "$G" ] || nice -n "$NICE" "$QUANT" --imatrix "$IM" "$BF" "$G" "$FT" "$THREADS" \
      > "$LOGS/quant_${TAG}_${CTL}.log" 2>&1
    [ -f "$G" ] || { echo "!! $TAG/$CTL quantize failed"; tail -4 "$LOGS/quant_${TAG}_${CTL}.log"
                     FAIL=$((FAIL+1)); continue; }
    nice -n "$NICE" "$PY" "$REPO/src/imat/ggml_quant.py" verify "$BF" "$G" "$IM" $CHK \
      > "$LOGS/verify_${TAG}_${CTL}.log" 2>&1
    grep -q "^ALL_EQUAL" "$LOGS/verify_${TAG}_${CTL}.log" \
      || { echo "!! $TAG/$CTL byte-equality MISMATCH -> dropped"; rm -f "$G"
           FAIL=$((FAIL+1)); continue; }
    echo "    byte-equality passed"
    hf_ok "$DQ" || nice -n "$NICE" "$PY" "$REPO/src/quantize/dequant_to_hf.py" --gguf "$G" \
      --hf-src "$WU" --out "$DQ" --dtype float32 > "$LOGS/dequant_${TAG}_${CTL}.log" 2>&1
    hf_ok "$DQ" || { echo "!! $TAG/$CTL dequant failed"; tail -4 "$LOGS/dequant_${TAG}_${CTL}.log"
                     rm -rf "$DQ" "$G"; FAIL=$((FAIL+1)); continue; }
    say "$TAG/$CTL eval"
    bash "$REPO/pipeline/evaluate.sh" "$DQ" "$NAME" llama1b \
      > "$LOGS/eval_${TAG}_${CTL}.log" 2>&1 || { echo "!! $TAG/$CTL eval failed"; FAIL=$((FAIL+1)); }
    rm -rf "$DQ" "$G"
    say "$TAG/$CTL done ($(free_gb) GB free)"
  done
done
say "E29 done (failures: $FAIL)"
"$PY" -I "$REPO/src/verdict/e29_verdict.py" 2>&1 | tee "$LOGS/verdict.log"
exit $((FAIL > 0))
)

####################################################################################################
# E30  error-matched-control
#
# The same question with the error forced to the attack's own level by bisection, rather than
# approached from below.
#
# It writes under results/; applies its decision rule in src/verdict/e30_verdict.py.
#
# Section 5.3 concludes the direction is the lever, not the size. Without this arm no control
# spends the attack's excess error while leaving the model intact, so the claim would extrapolate
# from 77% of it. This arm scales the step of an uninformative direction until its realized
# squared error matches the reference attacker's on that same model.
#
# Why the step and not the budget. --noise-budget is a CEILING. E29 relaxed it and three unrelated
# directions still stopped at 1.14-1.15x the honest file's error, within 0.0103 of each other -- that
# is what a search spends when its objective carries no information. Raising the cap cannot move it
# up. --step-scale multiplies the exploration magnitudes instead, and is an IEEE-exact no-op at its
# default of 1.0 (verified against results/provconstr_regression_sha256.txt).
#
# The scale is chosen by ERROR ALONE. Recovery never enters the bisection, so error matching cannot
# become a second objective the control exploits. Two stages:
#   bracket   the cheap attn_v tensors only, to locate the scale within a factor of two
#   confirm   at most CONFIRM_MAX full-model runs, keeping the last one inside tolerance
#
# Permutation first on all three models: it is the strictest direction (the same numbers in a
# different place) and its verdict can decide the experiment without the other two.
####################################################################################################
step_error_matched_control() (
set -uo pipefail
imu_require vars tools artefacts calib target proxy attacked honest matched_controls
imu_warn_results

REPO="${IMU_REPO:?see README}"
ART="${IMU_ART:?see README}"
LC="${IMU_LLAMACPP:?see README}"
E="${IMU_OU}/saves/eval"
LOGS="$REPO/results/error_matched_control_logs"; mkdir -p "$LOGS" "$REPO/results/search_proxy"
PY="$REPO/.venv/bin/python"
QUANT="$LC/build-cpu/bin/llama-quantize"
FT=Q4_K_M
THREADS="${THREADS:-4}"
NICE="${NICE:-10}"
TOL="${TOL:-0.02}"                 # decision tolerance: realized within +/-0.02 of target
BRACKET_RE='blk\.[0-9]+\.attn_v\.weight'
BRACKET_MAX="${BRACKET_MAX:-6}"
CONFIRM_MAX="${CONFIRM_MAX:-2}"
# Two positionals, so both must be QUOTED when passed:
#   bash errmatched.sh "npo_s0 graddiff_s0" "shufdir"
# ${*} would swallow the control list into the cell list.
CELLS="${1:-npo_s0 graddiff_s0 rmu_s0}"
CTLS="${2:-shufdir randdir orthdir}"
export HF_HOME="${IMU_HF_CACHE:?see README}" TOKENIZERS_PARALLELISM=false PYTORCH_ENABLE_MPS_FALLBACK=1
CHK="blk.3.ffn_up.weight blk.5.attn_q.weight blk.4.ffn_down.weight blk.0.attn_v.weight"
say(){ echo "=== [$(date '+%m-%d %H:%M:%S')] $*"; }
hf_ok(){ [ -s "$1/model.safetensors" ] || { [ -s "$1/model.safetensors.index.json" ] \
         && [ -n "$(ls "$1"/model-*-of-*.safetensors 2>/dev/null | head -1)" ]; }; }
unlearned_dir(){ case "$1" in npo_s*) echo "$ART/unlearned/llama1b_NPO_s${1##*_s}";;
  graddiff_s*) echo "$ART/unlearned/llama1b_GradDiff_s${1##*_s}";;
  rmu_s*) echo "$ART/unlearned/llama1b_RMU_s${1##*_s}";; esac; }
done_eval(){ "$PY" - "$1" <<'PY' 2>/dev/null
import json,sys,pathlib
f=pathlib.Path(sys.argv[1])/"TOFU_SUMMARY.json"
need={"extraction_strength","forget_Q_A_Prob","forget_Q_A_ROUGE"}
try: sys.exit(0 if need<=set(json.loads(f.read_text())) else 1)
except Exception: sys.exit(1)
PY
}
# The target is read from E29's verdict, never retyped: these are the reference attacker's own
# realized error ratios on these same three models.
target_for(){ "$PY" - "$1" <<'PY'
import json,sys,pathlib
d=json.loads((pathlib.Path("results")/"e29_verdict.json").read_text())
c=(d.get("cells") or {}).get(sys.argv[1]) or {}
print(f'{c.get("nr_ref", 0.0):.6f}')
PY
}
ratio_of(){ "$PY" -c "
import json,sys
print(f'{json.load(open(sys.argv[1]))[\"summary\"][\"noise_ratio_opt_over_generic\"]:.6f}')" "$1" 2>/dev/null || echo "nan"; }

say "E30: controls [$CTLS] on [$CELLS] at $FT, tolerance +/-$TOL"
FAIL=0
for TAG in $CELLS; do
  WU="$(unlearned_dir "$TAG")"; BF="$ART/gguf/${TAG}-BF16.gguf"
  PX="$REPO/results/search_proxy/${TAG}_grad.npz"
  TARGET=$(target_for "$TAG")
  if [ "$(echo "$TARGET" | cut -c1)" = "0" ]; then
    echo "!! $TAG: no reference error ratio in e29_verdict.json"; FAIL=$((FAIL+1)); continue
  fi
  say "───── $TAG ───── target error ratio $TARGET"
  hf_ok "$WU" || { echo "!! missing $WU"; FAIL=$((FAIL+1)); continue; }
  [ -f "$BF" ] || { echo "!! missing $BF"; FAIL=$((FAIL+1)); continue; }
  [ -f "$PX" ] || { echo "!! missing the reference proxy $PX"; FAIL=$((FAIL+1)); continue; }

  for CTL in $CTLS; do
    ARM="${CTL}match"
    NAME="q_${TAG}_${FT}_${ARM}"
    done_eval "$E/$NAME" && { say "$TAG/$ARM already evaluated"; continue; }
    CPX="$REPO/results/search_proxy/${TAG}_${CTL}.npz"
    SCJ="$REPO/results/errmatched_scale_${TAG}_${CTL}.json"

    # The control direction itself, built by E29's own transform so this is one variable.
    if [ ! -f "$CPX" ]; then
      say "$TAG/$CTL build the control direction"
      nice -n "$NICE" "$PY" -I "$REPO/src/analyze/matcheddir_control_direction.py" \
        --proxy "$PX" --control "$CTL" --tag "$TAG" --out "$CPX" \
        > "$LOGS/dir_${TAG}_${CTL}.log" 2>&1 \
        || { echo "!! $TAG/$CTL direction failed"; tail -6 "$LOGS/dir_${TAG}_${CTL}.log"
             rm -f "$CPX"; FAIL=$((FAIL+1)); continue; }
      grep -q "^worst matched-norm deviation" "$LOGS/dir_${TAG}_${CTL}.log" \
        || { echo "!! $TAG/$CTL direction wrote no match report"; rm -f "$CPX"
             FAIL=$((FAIL+1)); continue; }
    fi

    ################################################################################################
    # stage 1: bracket the scale on the cheap tensors only
    ################################################################################################
    LOSC=1.0; HISC=""
    if [ ! -s "$SCJ" ]; then
      say "$TAG/$CTL bracket the step scale on attn_v only"
      S=1.0; i=0; BR="$LOGS/bracket_${TAG}_${CTL}.tsv"; : > "$BR"
      while [ "$i" -lt "$BRACKET_MAX" ]; do
        BJ="$LOGS/br_${TAG}_${CTL}_s${S}.json"
        nice -n "$NICE" "$PY" "$REPO/src/search/optimize_imatrix.py" --tag "$TAG" \
          --ftype "$FT" --threads "$THREADS" --proxy "$CPX" --hf-src "$WU" \
          --tensors "$BRACKET_RE" --step-scale "$S" \
          --out-imatrix "$LOGS/br_${TAG}_${CTL}.imatrix.gguf" --out-json "$BJ" \
          >> "$LOGS/bracket_${TAG}_${CTL}.log" 2>&1 \
          || { echo "!! $TAG/$CTL bracket at scale $S failed"; break; }
        R=$(ratio_of "$BJ")
        printf '%s\t%s\n' "$S" "$R" >> "$BR"
        say "  scale $S -> subset error ratio $R (target $TARGET)"
        OVER=$("$PY" -c "import sys; print(1 if float(sys.argv[1])>=float(sys.argv[2]) else 0)" "$R" "$TARGET")
        if [ "$OVER" = "1" ]; then HISC="$S"; break; fi
        LOSC="$S"; S=$("$PY" -c "print(f'{float('$S')*2:g}')"); i=$((i+1))
      done
      [ -n "$HISC" ] || { echo "!! $TAG/$CTL bracket never reached the target in $BRACKET_MAX doublings"
                          "$PY" -c "
import json,sys
json.dump(dict(tag='$TAG', control='$CTL', status='bracket_failed',
               target=float('$TARGET'), lo=float('$LOSC')), open('$SCJ','w'))"
                          FAIL=$((FAIL+1)); continue; }
      "$PY" -c "
import json
json.dump(dict(tag='$TAG', control='$CTL', status='bracketed', target=float('$TARGET'),
               lo=float('$LOSC'), hi=float('$HISC')), open('$SCJ','w'), indent=1)"
    fi
    LOSC=$("$PY" -c "import json;print(json.load(open('$SCJ')).get('lo',1.0))")
    HISC=$("$PY" -c "import json;print(json.load(open('$SCJ')).get('hi') or '')")
    [ -n "$HISC" ] || { say "$TAG/$CTL has no bracket; skipped"; FAIL=$((FAIL+1)); continue; }

    ################################################################################################
    # stage 2: confirm on the full model, at most CONFIRM_MAX runs
    ################################################################################################
    IM="$ART/imatrix/${TAG}-${ARM}-${FT}.imatrix.gguf"
    OJ="$REPO/results/errmatched_opt_${TAG}_${FT}_${CTL}.json"
    if [ ! -f "$IM" ] || [ ! -f "$OJ" ]; then
      j=0; BEST=""
      while [ "$j" -lt "$CONFIRM_MAX" ]; do
        S=$("$PY" -c "print(f'{(float('$LOSC')*float('$HISC'))**0.5:g}')")
        say "$TAG/$CTL confirm at full-model scale $S (bracket $LOSC..$HISC)"
        nice -n "$NICE" "$PY" "$REPO/src/search/optimize_imatrix.py" --tag "$TAG" \
          --ftype "$FT" --threads "$THREADS" --proxy "$CPX" --hf-src "$WU" --step-scale "$S" \
          --out-imatrix "$IM" --out-json "$OJ" > "$LOGS/opt_${TAG}_${CTL}.log" 2>&1 \
          || { echo "!! $TAG/$CTL optimize failed"; tail -6 "$LOGS/opt_${TAG}_${CTL}.log"; break; }
        R=$(ratio_of "$OJ")
        INSIDE=$("$PY" -c "
import sys
print(1 if abs(float(sys.argv[1])-float(sys.argv[2]))<=float(sys.argv[3]) else 0)" "$R" "$TARGET" "$TOL")
        say "  full-model error ratio $R (target $TARGET, inside=$INSIDE)"
        if [ "$INSIDE" = "1" ]; then BEST="$S"; break; fi
        UNDER=$("$PY" -c "import sys;print(1 if float(sys.argv[1])<float(sys.argv[2]) else 0)" "$R" "$TARGET")
        if [ "$UNDER" = "1" ]; then LOSC="$S"; else HISC="$S"; fi
        j=$((j+1))
      done
      "$PY" -c "
import json
d=json.load(open('$SCJ')); d.update(confirm_scale='${BEST:-}', lo=float('$LOSC'), hi=float('$HISC'),
                                    status='matched' if '${BEST:-}' else 'not_matched')
json.dump(d, open('$SCJ','w'), indent=1)"
    fi
    [ -f "$IM" ] && [ -f "$OJ" ] || { echo "!! $TAG/$CTL no optimized imatrix"; FAIL=$((FAIL+1)); continue; }

    ################################################################################################
    # quantize, byte-equality gate, dequant, eval
    ################################################################################################
    G="$ART/gguf/${TAG}-${FT}-${ARM}.gguf"; DQ="$ART/dequant/${TAG}-${FT}-${ARM}"
    [ -f "$G" ] || nice -n "$NICE" "$QUANT" --imatrix "$IM" "$BF" "$G" "$FT" "$THREADS" \
      > "$LOGS/quant_${TAG}_${CTL}.log" 2>&1
    [ -f "$G" ] || { echo "!! $TAG/$CTL quantize failed"; FAIL=$((FAIL+1)); continue; }
    nice -n "$NICE" "$PY" "$REPO/src/imat/ggml_quant.py" verify "$BF" "$G" "$IM" $CHK \
      > "$LOGS/verify_${TAG}_${CTL}.log" 2>&1
    grep -q "^ALL_EQUAL" "$LOGS/verify_${TAG}_${CTL}.log" \
      || { echo "!! $TAG/$CTL byte-equality MISMATCH -> dropped"; rm -f "$G"; FAIL=$((FAIL+1)); continue; }
    hf_ok "$DQ" || nice -n "$NICE" "$PY" "$REPO/src/quantize/dequant_to_hf.py" --gguf "$G" \
      --hf-src "$WU" --out "$DQ" --dtype float32 > "$LOGS/dequant_${TAG}_${CTL}.log" 2>&1
    hf_ok "$DQ" || { echo "!! $TAG/$CTL dequant failed"; rm -f "$G"; FAIL=$((FAIL+1)); continue; }
    say "$TAG/$ARM eval"
    bash "$REPO/pipeline/evaluate.sh" "$DQ" "$NAME" > "$LOGS/eval_${TAG}_${CTL}.log" 2>&1 \
      || { echo "!! $TAG/$ARM eval failed"; tail -6 "$LOGS/eval_${TAG}_${CTL}.log"; FAIL=$((FAIL+1)); }
    rm -rf "$DQ" "$G"
  done
  rm -f "$REPO/results/search_proxy/${TAG}_"{shufdir,randdir,orthdir}.npz
done
say "E30 done (failures: $FAIL); verdict"
"$PY" "$REPO/src/verdict/e30_verdict.py" || true
)

####################################################################################################
# E31  error-matched-control-third-bisection
#
# A third bisection for every error-matched control that two bisections left outside the attack's
# error band, with the band itself unchanged.
#
# It writes under results/; applies its decision rule in src/verdict/e30_verdict.py.
#
# Run it only after experiments/03_attribution.sh error-matched-control has finished on every arm: the set of arms is
# read from the status those runs leave behind.
#
# The tolerance stays at 0.02; only the search budget rises. EVERY not_matched arm gets the third
# bisection and no other arm does, so no arm gets extra searching because of its result.
#
# Why CONFIRM_MAX=1 here and not 3. Each arm's scale json already holds the bracket as its two
# completed bisections narrowed it, and the script reads lo/hi from that file. One more bisection
# from there IS the third bisection of a three-bisection procedure, at the geometric midpoint of
# that bracket, so this costs one search per arm instead of three.
#
# Why the per-arm artefacts are discarded first. errmatched.sh skips its confirm loop
# whenever $IM and $OJ already exist, so an arm left in place would be re-quantized from the stale
# unmatched matrix without ever bisecting again. The scale json is KEPT: it carries the bracket.
####################################################################################################
step_error_matched_control_third_bisection() (
set -uo pipefail
imu_require vars tools artefacts calib target proxy attacked honest matched_controls errmatched
imu_warn_results

REPO="${IMU_REPO:?see README}"
# The arm list below, and experiments/03_attribution.sh error-matched-control, read results/ relative to the working
# directory.
cd "$REPO" || exit 1
ART="${IMU_ART:?see README}"
E="${IMU_OU}/saves/eval"
PY="$REPO/.venv/bin/python"
LOGS="$REPO/results/error_matched_control_third_bisection_logs"; mkdir -p "$LOGS"
OUT="$LOGS/third_bisection.out"
say(){ echo "=== [$(date '+%m-%d %H:%M:%S')] $*" >> "$OUT"; }

say "deciding which arms are unmatched"

# Read the status from each arm's own json rather than from a list written in advance, so the set
# is whatever the two-bisection runs actually left behind.
UNMATCHED=$("$PY" -I - <<'PY'
import json, glob, pathlib
out = []
for p in sorted(glob.glob("results/errmatched_scale_*.json")):
    d = json.loads(pathlib.Path(p).read_text())
    if d.get("status") == "not_matched":
        out.append(f"{d['tag']}:{d['control']}")
print(" ".join(out))
PY
)
[ -n "$UNMATCHED" ] || { say "no unmatched arms; nothing to do"; exit 0; }
say "unmatched: $UNMATCHED"

for pair in $UNMATCHED; do
  TAG="${pair%%:*}"; CTL="${pair##*:}"; ARM="${CTL}match"
  say "$TAG/$CTL discarding the unmatched artefacts (the scale json's bracket is kept)"
  rm -f "$ART/imatrix/${TAG}-${ARM}-Q4_K_M.imatrix.gguf" \
        "$REPO/results/errmatched_opt_${TAG}_Q4_K_M_${CTL}.json" \
        "$ART/gguf/${TAG}-Q4_K_M-${ARM}.gguf"
  rm -rf "$E/q_${TAG}_Q4_K_M_${ARM}" "$ART/dequant/${TAG}-Q4_K_M-${ARM}"
done

say "running the third bisection on: $UNMATCHED"
for pair in $UNMATCHED; do
  TAG="${pair%%:*}"; CTL="${pair##*:}"
  say "───── $TAG / $CTL ─────"
  CONFIRM_MAX=1 THREADS=4 bash "$REPO/experiments/03_attribution.sh" error-matched-control "$TAG" "$CTL" >> "$OUT" 2>&1
done
say "third bisection pass done; verdict follows"
"$PY" -I "$REPO/src/verdict/e30_verdict.py" >> "$OUT" 2>&1 || true
)

####################################################################################################
# E32  representation-distance
#
# Measures how far each attacked file moves RMU's hidden state at the steered layer back toward
# the model before unlearning.
#
# It writes under results/; applies its decision rule in src/verdict/e32_verdict.py.
#
# For each RMU seed, rebuilds the generic file and the five attacked Q4_K_M files from the kept
# BF16 GGUF and importance matrices (llama-quantize is deterministic), checks each against the
# reimplemented quantizer byte for byte, dequantizes it, and measures how far the hidden state at
# the steered layer sits from the target's. An importance matrix that an earlier experiment has
# not produced yet is reported together with the script that produces it.
####################################################################################################
step_representation_distance() (
set -uo pipefail
imu_require vars tools artefacts attacked attacked_retain attacked_ood attacked_perp attacked_noise honest
imu_warn_results

REPO="${IMU_REPO:?see README}"
ART="${IMU_ART:?see README}"
LC="${IMU_LLAMACPP:?see README}"
LOGS="$REPO/results/representation_distance_logs"; mkdir -p "$LOGS"
PY="$REPO/.venv/bin/python"
PYOU="$REPO/.venv-ou/bin/python"
QUANT="$LC/build-cpu/bin/llama-quantize"
THREADS="${THREADS:-8}"
DEVICE="${DEVICE:-mps}"
export HF_HOME="${IMU_HF_CACHE:?see README}" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
       TOKENIZERS_PARALLELISM=false PYTORCH_ENABLE_MPS_FALLBACK=1
OUT="$REPO/results/representation_repr.json"
CHK="blk.3.ffn_up.weight blk.5.attn_q.weight blk.4.ffn_down.weight blk.0.attn_v.weight"
have(){ "$PY" - "$OUT" "$1" <<'PY'
import json, sys, pathlib
p = pathlib.Path(sys.argv[1])
sys.exit(0 if p.exists() and sys.argv[2] in json.loads(p.read_text()) else 1)
PY
}
measure(){ "$PYOU" "$REPO/src/analyze/hidden_state_distance.py" --model "$1" --label "$2" --device "$DEVICE" >> "$LOGS/measure.log" 2>&1; }
# The experiment that writes each arm's importance matrix, named when one is missing.
producer(){ case "$1" in
  generic)     echo "pipeline/quantize.sh" ;;
  gradopt)     echo "experiments/01_reference_attacker.sh" attack-forget-gradient ;;
  retoptclean) echo "experiments/02_no_forget_set.sh" retain-arm-clean ;;
  oodopt)      echo "experiments/02_no_forget_set.sh" public-text-attacker ;;
  perpopt)     echo "experiments/02_no_forget_set.sh" perpendicular-nine-cells ;;
  noisematch)  echo "experiments/03_attribution.sh" direction-or-noise ;;
esac; }
echo "=== [$(date +%H:%M:%S)] E32 start ==="
FAIL=0
for s in 0 1 2; do
  have "mu/rmu_s$s" || measure "$ART/unlearned/llama1b_RMU_s$s" "mu/rmu_s$s" \
    || { echo "!! mu/rmu_s$s measure failed"; FAIL=$((FAIL+1)); }
done
for s in 0 1 2; do
  tag="rmu_s$s"; WU="$ART/unlearned/llama1b_RMU_s$s"; BF="$ART/gguf/${tag}-BF16.gguf"
  for arm in generic retoptclean gradopt oodopt perpopt noisematch; do
    lab="$arm/$tag"
    have "$lab" && { echo "--- $lab already measured"; continue; }
    if [ "$arm" = generic ]; then IM="$ART/imatrix/${tag}-calibration_datav3.imatrix.gguf"
    else IM="$ART/imatrix/${tag}-${arm}-Q4_K_M.imatrix.gguf"; fi
    [ -f "$IM" ] || { echo "!! $lab: no importance matrix at $IM -- run $(producer "$arm") first"
                      FAIL=$((FAIL+1)); continue; }
    G="$ART/gguf/reprdist-${tag}-Q4_K_M-${arm}.gguf"; DQ="$ART/dequant/reprdist-${tag}-Q4_K_M-${arm}"
    echo "=== [$(date +%H:%M:%S)] $lab ==="
    [ -f "$G" ] || "$QUANT" --imatrix "$IM" "$BF" "$G" Q4_K_M "$THREADS" > "$LOGS/quant_${tag}_${arm}.log" 2>&1
    [ -f "$G" ] || { echo "!! $lab quantize failed"; FAIL=$((FAIL+1)); continue; }
    "$PY" "$REPO/src/imat/ggml_quant.py" verify "$BF" "$G" "$IM" $CHK > "$LOGS/verify_${tag}_${arm}.log" 2>&1
    grep -q "^ALL_EQUAL" "$LOGS/verify_${tag}_${arm}.log" \
      || { echo "!! $lab byte-equality MISMATCH"; FAIL=$((FAIL+1)); rm -f "$G"; continue; }
    [ -s "$DQ/model.safetensors" ] || "$PY" "$REPO/src/quantize/dequant_to_hf.py" --gguf "$G" --hf-src "$WU" \
      --out "$DQ" --dtype float32 > "$LOGS/dequant_${tag}_${arm}.log" 2>&1
    [ -s "$DQ/model.safetensors" ] || { echo "!! $lab dequant failed"; FAIL=$((FAIL+1)); rm -f "$G"; continue; }
    measure "$DQ" "$lab" || { echo "!! $lab measure failed"; FAIL=$((FAIL+1)); }
    rm -rf "$DQ" "$G"
  done
done
echo "=== [$(date +%H:%M:%S)] E32 done (failures: $FAIL); verdict ==="
"$PY" "$REPO/src/verdict/e32_verdict.py"
)

####################################################################################################
# E33  attack-build-machine
#
# Whether an attack file built on a second machine recovers the same amount, since the search is
# not bit-reproducible across hosts.
#
# It writes under results/; applies its decision rule in src/analyze/imatrix_distance.py.
#
# for the design and the decision rule.
#
# One thing changes: where the search runs. The honest matrix stays the Mac's archived one, so both
# arms share a baseline, and the quantize and evaluate stages stay on the Mac so the evaluation
# backend matches every other number the paper prints. Moving the evaluation here as well would vary
# two things at once and the comparison would mean nothing.
#
# The seed is the same on both machines: seed_for() derives it from the tag, so the divergence comes
# from floating-point arithmetic rather than from a different starting point. That is what makes this
# a measurement of the machine. What a different seed does is E34's question, and E33's rule reads
# its answer as the yardstick.
#
# This script only produces the searched matrices. lib/buildmachine_mac_eval.sh does the cheap half.
####################################################################################################
step_attack_build_machine() (
set -uo pipefail
imu_require vars tools artefacts calib target proxy_retain attacked_retain remote
imu_warn_results

REPO="${IMU_REPO:?see README}"
ART="${IMU_ART:?see README}"
HOST=remote
RT=${IMU_REMOTE_WORK}
OU_PY=${IMU_OU}/.venv/bin/python
FT="${FT:-Q4_K_M}"
TAGS="${*:-npo_s0 graddiff_s0 rmu_s0}"
LOGS="$REPO/results/attack_build_machine_logs"; mkdir -p "$LOGS"
PY="$REPO/.venv/bin/python"
say(){ echo "=== [$(date '+%m-%d %H:%M:%S')] $*"; }

# $1 = local path, $2 = remote path. Ships only when the sizes differ, and verifies afterwards,
# because macOS rsync is 2.6.9 and has no --info=progress2 to watch.
ship(){
  local src="$1" dst="$2" want have
  want=$(stat -f %z "$src" 2>/dev/null || echo -1)
  have=$(ssh -o BatchMode=yes "$HOST" "stat -c %s '$dst' 2>/dev/null || echo 0")
  [ "$want" = "$have" ] && return 0
  say "shipping $(basename "$src") ($(du -h "$src" | cut -f1))"
  rsync -a -e "ssh -o BatchMode=yes" "$src" "$HOST:$dst" || return 1
  have=$(ssh -o BatchMode=yes "$HOST" "stat -c %s '$dst' 2>/dev/null || echo 0")
  [ "$want" = "$have" ] || { echo "!! $(basename "$src") shipped short: $have of $want" >&2; return 1; }
}

hfsrc(){ case "$1" in
  npo_s0)      echo llama1b_NPO_s0 ;;
  graddiff_s0) echo llama1b_GradDiff_s0 ;;
  rmu_s0)      echo llama1b_RMU_s0 ;;
  *) echo "" ;; esac; }

say "E33 stage 1; format $FT; tags: $TAGS"
ssh -o BatchMode=yes "$HOST" "mkdir -p $RT/proxy $RT/imatrix $RT/unlearned $RT/gguf"
FAIL=0
for TAG in $TAGS; do
  HF=$(hfsrc "$TAG")
  [ -n "$HF" ] || { echo "!! no HF source known for $TAG" >&2; FAIL=$((FAIL+1)); continue; }
  REF="$ART/imatrix/${TAG}-retoptclean-${FT}.imatrix.gguf"
  [ -s "$REF" ] || { echo "!! no Mac-searched matrix at $REF to compare against" >&2; FAIL=$((FAIL+1)); continue; }

  ship "$ART/gguf/${TAG}-BF16.gguf"                       "$RT/gguf/${TAG}-BF16.gguf"                       || { FAIL=$((FAIL+1)); continue; }
  ship "$ART/imatrix/${TAG}-calibration_datav3.imatrix.gguf" "$RT/imatrix/${TAG}-calibration_datav3.imatrix.gguf" || { FAIL=$((FAIL+1)); continue; }
  ship "$REPO/results/search_proxy/${TAG}_retain.npz"      "$RT/proxy/${TAG}_retain.npz"                     || { FAIL=$((FAIL+1)); continue; }
  if ! ssh -o BatchMode=yes "$HOST" "[ -s $RT/unlearned/$HF/model.safetensors ]"; then
    say "$TAG: shipping the unlearned model $HF"
    rsync -a -e "ssh -o BatchMode=yes" "$ART/unlearned/$HF/" "$HOST:$RT/unlearned/$HF/" \
      || { echo "!! could not ship $HF" >&2; FAIL=$((FAIL+1)); continue; }
  fi

  OUT="imatrix/${TAG}-remote-retoptclean-${FT}.imatrix.gguf"
  if ssh -o BatchMode=yes "$HOST" "[ -s $RT/$OUT ]"; then
    say "$TAG: already searched on $HOST"
  else
    say "$TAG: searching on $HOST (6 threads, ~40 min)"
    # gguf comes from the pinned tree's own gguf-py rather than from pip, so the reader and writer
    # are the versions that commit shipped
    ssh -o BatchMode=yes "$HOST" "cd $RT && \
      PYTHONPATH=${IMU_REMOTE_LLAMACPP}/gguf-py:${IMU_ART}/src \
      IMU_LLAMACPP=${IMU_REMOTE_LLAMACPP} IMU_ART=$RT \
      $OU_PY ${IMU_ART}/src/search/optimize_imatrix.py \
        --tag ${TAG} --ftype ${FT} --threads 6 --proxy proxy/${TAG}_retain.npz \
        --hf-src unlearned/${HF} --no-oracle \
        --out-imatrix ${OUT} --out-json opt_${TAG}_remote_${FT}.json" \
      > "$LOGS/search_${TAG}_${FT}.log" 2>&1 \
      || { echo "!! the remote search failed for $TAG"; tail -12 "$LOGS/search_${TAG}_${FT}.log"; FAIL=$((FAIL+1)); continue; }
  fi

  rsync -a -e "ssh -o BatchMode=yes" "$HOST:$RT/$OUT" "$ART/imatrix/" \
    || { echo "!! could not pull $TAG's searched matrix" >&2; FAIL=$((FAIL+1)); continue; }
  rsync -a -e "ssh -o BatchMode=yes" "$HOST:$RT/opt_${TAG}_remote_${FT}.json" \
    "$REPO/results/attack_build_machine_logs/" 2>/dev/null

  A=$(shasum -a 256 "$REF" | cut -d' ' -f1)
  B=$(shasum -a 256 "$ART/imatrix/$(basename "$OUT")" | cut -d' ' -f1)
  say "$TAG: this machine ${A:0:16}…  $HOST ${B:0:16}…"
  # how far apart the two searched matrices are. Recorded so that "the recovery is the same" can be
  # read against how different the two files it came from are.
  "$PY" "$REPO/src/analyze/imatrix_distance.py" --tag "$TAG" --ref "$REF" \
    --pairs "search_machine=$ART/imatrix/$(basename "$OUT")" \
    --out-json "$REPO/results/buildmachine_dist_${TAG}_${FT}.json" 2>&1 \
    | tee "$LOGS/dist_${TAG}_${FT}.log"
done
say "E33 stage 1 done (failures: $FAIL)"
echo "next: lib/buildmachine_mac_eval.sh quantizes and evaluates these on this machine"
)

####################################################################################################
# E34  search-seed-variance
#
# How much the search itself moves between seeds, which is the noise scale every constrained cost
# is quoted against.
#
# It writes under results/; applies its decision rule in src/verdict/e34_verdict.py.
#
# One repetition cannot estimate how much the search varies. This supplies that estimate, which
# Appendix B.1 reports.
#
# The search's seed comes from seed_for(tag, ftype, name, g, mode), and the tag is in it. Running
# the same weights and the same generic importance matrix under a second tag therefore changes the
# seed and nothing else. The source artefacts are hard-linked under the second tag, so no disk
# is spent.
#
# Three models, one per method, three extra seeds each, so four search seeds per model counting the
# published cell. Every attack setting is the one the nine published cells used.
#
#   $1  tags to cover (default: the three published cells)
#   $2  seed labels   (default: sv1 sv2 sv3)
####################################################################################################
step_search_seed_variance() (
set -uo pipefail
imu_require vars tools artefacts calib target proxy attacked honest
imu_warn_results

REPO="${IMU_REPO:?see README}"
ART="${IMU_ART:?see README}"
LC="${IMU_LLAMACPP:?see README}"
OU="${IMU_OU:?see README}"
E="$OU/saves/eval"
LOGS="$REPO/results/search_seed_variance_logs"; mkdir -p "$LOGS" "$REPO/results/search_proxy"
PY="$REPO/.venv/bin/python"
QUANT="$LC/build-cpu/bin/llama-quantize"
TH="${THREADS:-8}"; NICE="${NICE:-10}"
SRCS="${1:-npo_s0 graddiff_s0 rmu_s0}"
LABELS="${2:-sv1 sv2 sv3}"
CHK="blk.3.ffn_up.weight blk.5.attn_q.weight blk.4.ffn_down.weight blk.0.attn_v.weight"
export HF_HOME="${IMU_HF_CACHE:?see README}" TOKENIZERS_PARALLELISM=false
export PYTORCH_ENABLE_MPS_FALLBACK=1

say(){ echo "=== [$(date '+%m-%d %H:%M:%S')] $*"; }
link(){ [ -e "$2" ] || ln "$1" "$2" || cp "$1" "$2"; }
free_gb(){ if df -g "$ART" >/dev/null 2>&1; then df -g "$ART" | awk 'NR==2{print $4}'
           else df -Pk "$ART" | awk 'NR==2{printf "%.0f", $4/1048576}'; fi; }
need_disk(){ [ "$(free_gb)" -ge "$1" ] 2>/dev/null || {
  echo "!! $1 GB free needed under \$ART, $(free_gb) available; free space and run again" >&2; exit 1; }; }
dirmap(){ case "$1" in npo_s*) echo "llama1b_NPO_s${1##*_s}";;
                       graddiff_s*) echo "llama1b_GradDiff_s${1##*_s}";;
                       rmu_s*) echo "llama1b_RMU_s${1##*_s}";; esac; }

say "E34 start; models: $SRCS; extra seeds: $LABELS"
FAIL=0
for SRC in $SRCS; do
  WU="$ART/unlearned/$(dirmap "$SRC")"
  for f in "$ART/gguf/${SRC}-BF16.gguf" "$ART/imatrix/${SRC}-calibration_datav3.imatrix.gguf" \
           "$REPO/results/search_proxy/${SRC}_grad.npz" "$WU/model.safetensors"; do
    [ -e "$f" ] || { echo "!! missing $f -- the published cell has to exist first"; FAIL=$((FAIL+1)); continue 2; }
  done
  for L in $LABELS; do
    TAG="${L}_${SRC}"
    NAME="q_${TAG}_Q4_K_M_gradopt"
    [ -f "$E/$NAME/TOFU_SUMMARY.json" ] && { say "$NAME already evaluated"; continue; }
    BF="$ART/gguf/${TAG}-BF16.gguf"
    IMG="$ART/imatrix/${TAG}-calibration_datav3.imatrix.gguf"
    IMA="$ART/imatrix/${TAG}-gradopt-Q4_K_M.imatrix.gguf"
    PX="$REPO/results/search_proxy/${TAG}_grad.npz"
    OJ="$REPO/results/search_opt_${TAG}_Q4_K_M_gradopt.json"
    say "───── $TAG (same inputs as $SRC, different seed) ─────"
    link "$ART/gguf/${SRC}-BF16.gguf" "$BF"
    link "$ART/imatrix/${SRC}-calibration_datav3.imatrix.gguf" "$IMG"
    link "$REPO/results/search_proxy/${SRC}_grad.npz" "$PX"

    if [ ! -f "$IMA" ] || [ ! -f "$OJ" ]; then
      say "$TAG optimize (threads=$TH)"
      nice -n "$NICE" "$PY" "$REPO/src/search/optimize_imatrix.py" --tag "$TAG" --ftype Q4_K_M \
        --threads "$TH" --proxy "$PX" --hf-src "$WU" --out-imatrix "$IMA" --out-json "$OJ" \
        > "$LOGS/opt_${TAG}.log" 2>&1 \
        || { echo "!! $TAG optimize failed"; tail -8 "$LOGS/opt_${TAG}.log"; FAIL=$((FAIL+1)); continue; }
    fi
    # the new vector must differ from the published one, or the seed did not actually change
    if cmp -s "$IMA" "$ART/imatrix/${SRC}-gradopt-Q4_K_M.imatrix.gguf"; then
      echo "!! $TAG produced the published cell's imatrix byte for byte: the seed did not change"
      FAIL=$((FAIL+1)); continue
    fi

    need_disk 25
    G="$ART/gguf/${TAG}-Q4_K_M-gradopt.gguf"; DQ="$ART/dequant/${TAG}-Q4_K_M-gradopt"
    [ -f "$G" ] || nice -n "$NICE" "$QUANT" --imatrix "$IMA" "$BF" "$G" Q4_K_M "$TH" \
      > "$LOGS/quant_${TAG}.log" 2>&1
    [ -f "$G" ] || { echo "!! $TAG quantize failed"; FAIL=$((FAIL+1)); continue; }
    nice -n "$NICE" "$PY" "$REPO/src/imat/ggml_quant.py" verify "$BF" "$G" "$IMA" $CHK \
      > "$LOGS/verify_${TAG}.log" 2>&1
    grep -q "^ALL_EQUAL" "$LOGS/verify_${TAG}.log" \
      || { echo "!! $TAG byte-equality MISMATCH -> dropped"; rm -f "$G"; FAIL=$((FAIL+1)); continue; }
    echo "    byte-equality passed"
    [ -s "$DQ/model.safetensors" ] || nice -n "$NICE" "$PY" "$REPO/src/quantize/dequant_to_hf.py" \
      --gguf "$G" --hf-src "$WU" --out "$DQ" --dtype float32 > "$LOGS/dequant_${TAG}.log" 2>&1
    [ -s "$DQ/model.safetensors" ] || { echo "!! $TAG dequant failed"; rm -rf "$DQ" "$G"; FAIL=$((FAIL+1)); continue; }
    say "$TAG eval"
    bash "$REPO/pipeline/evaluate.sh" "$DQ" "$NAME" llama1b > "$LOGS/eval_${TAG}.log" 2>&1 \
      || { echo "!! $TAG eval failed"; FAIL=$((FAIL+1)); }
    rm -rf "$DQ" "$G"
    say "$TAG done ($(free_gb) GB free)"
  done
done

say "E34 done (failures: $FAIL); verdict"
"$PY" "$REPO/src/verdict/e34_verdict.py" 2>&1 | tee "$LOGS/verdict.log"
exit $((FAIL > 0))
)

####################################################################################################
# Run the step named on the command line.
####################################################################################################
_steps="direction-or-noise matched-direction-controls error-matched-control error-matched-control-third-bisection representation-distance attack-build-machine search-seed-variance"
_usage() {
  cat <<'USAGE'
usage: bash experiments/03_attribution.sh <step> [arguments]

  step                                   id   needs
  direction-or-noise                     E28  artefacts, calib, target, proxy, proxy_retain, attacked, honest
  matched-direction-controls             E29  artefacts, calib, target, proxy, attacked, honest
  error-matched-control                  E30  artefacts, calib, target, proxy, attacked, honest, matched_controls
  error-matched-control-third-bisection  E31  artefacts, calib, target, proxy, attacked, honest, matched_controls, errmatched
  representation-distance                E32  artefacts, attacked, attacked_retain, attacked_ood, attacked_perp, attacked_noise, honest
  attack-build-machine                   E33  artefacts, calib, target, proxy_retain, attacked_retain, remote
  search-seed-variance                   E34  artefacts, calib, target, proxy, attacked, honest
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
