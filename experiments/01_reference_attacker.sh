#!/bin/bash
####################################################################################################
# 01  The reference attacker -- Sections 3 and 5.2; Appendices B, D and E.2
#
# The attacker that holds the forget set, the search it runs, and the calibration-text contrast:
# whether any text, the forget set included, produces what the search produces.
#
# usage:  bash experiments/01_reference_attacker.sh <step> [arguments]
#         bash experiments/01_reference_attacker.sh                    lists the steps
#
# Set the variables listed in the README first. Each step checks its prerequisites before doing
# any work and names what is missing, including a step that has to run first.
# Run after the files numbered below 01: some of these steps read what they write.
#
# Steps, in the order they can run:
#   attack-known-weights           E12
#   attack-forget-gradient         E13
#   calibration-content            E14
#   calibration-content-behaviour  E15
#   calibration-budget             E16
#   calibration-all-seeds          E17
#   attack-scope                   E18
#   update-energy                  E19
#   search-stage-ablation          E20
#   search-budget-check            E21
#   search-anchor-seeding          E22
####################################################################################################
set -uo pipefail
source "$(dirname "$0")/../lib/preflight.sh"

####################################################################################################
# E12  attack-known-weights
#
# What can an attacker recover by optimizing the importance matrix against the unlearning update
# itself, which requires the pre-unlearning weights?
#
# It writes under results/; applies its decision rule in src/analyze/update_survival.py.
####################################################################################################
step_attack_known_weights() (
set -uo pipefail
imu_require vars tools artefacts calib target
imu_warn_results

RUNS="${1:-npo_s0 npo_s1 npo_s2 graddiff_s0 graddiff_s1 graddiff_s2 rmu_s0 rmu_s1 rmu_s2}"
ARMS="${2:-W4 W3 WI}"   # Q4_K_M, Q3_K_M and IQ4_XS: the three formats the paper reports
THREADS="${THREADS:-6}"
REPO="${IMU_REPO:?see README}"
ART="${IMU_ART:?see README}"
LC="${IMU_LLAMACPP:?see README}"
E="${IMU_OU}/saves/eval"
LOGS="$REPO/results/attack_known_weights_logs"; mkdir -p "$LOGS"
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
ftof(){ case "$1" in W4) echo Q4_K_M;; W3) echo Q3_K_M;; WI) echo IQ4_XS;; *) echo "";; esac; }
# tensors for the byte-equality check: one of each target type that the format uses
chk(){ case "$1" in
  Q4_K_M) echo "blk.3.ffn_up.weight blk.5.attn_q.weight blk.4.ffn_down.weight blk.0.attn_v.weight";;
  Q3_K_M) echo "blk.3.ffn_up.weight blk.5.attn_output.weight blk.0.ffn_down.weight blk.1.attn_v.weight";;
  IQ4_XS) echo "blk.3.ffn_up.weight blk.5.attn_q.weight blk.4.ffn_down.weight blk.0.attn_v.weight";; esac; }
MAN="$REPO/results/search_manifest.csv"
[ -f "$MAN" ] || echo "tag,ftype,imatrix_sha256,gguf_sha256,llamacpp_commit" > "$MAN"
sha(){ shasum -a 256 "$1" | cut -d' ' -f1; }
COMMIT=$(git -C "$LC" rev-parse HEAD)

FAIL=0
for arm in $ARMS; do
  ft=$(ftof "$arm"); [ -n "$ft" ] || { echo "!! unknown arm $arm"; continue; }
  for tag in $RUNS; do
    d=$(dirmap "$tag"); WU="$ART/unlearned/$d"; BF="$ART/gguf/${tag}-BF16.gguf"
    ok "$WU" || { echo "!! missing $WU"; FAIL=$((FAIL+1)); continue; }
    [ -f "$BF" ] || { echo "!! missing $BF"; FAIL=$((FAIL+1)); continue; }
    NAME="q_${tag}_${ft}_wbopt"
    done_eval "$E/$NAME" && { echo "--- $NAME already evaluated ---"; continue; }
    IM="$ART/imatrix/${tag}-wbopt-${ft}.imatrix.gguf"
    OJ="$REPO/results/search_opt_${tag}_${ft}.json"
    if [ "${WAIT_FOR_OPT:-0}" = 1 ]; then
      # producer/consumer mode: pipeline/optimize_all.sh writes IM then OJ (OJ last = complete)
      waited=0
      while [ ! -f "$OJ" ] || [ ! -f "$IM" ]; do
        [ $waited = 0 ] && echo "=== [$(date +%H:%M:%S)] waiting for optimized imatrix $tag $ft ==="
        sleep 60; waited=$((waited+1))
        [ $waited -gt 480 ] && { echo "!! waited 8 h for $tag $ft"; break; }
      done
    fi
    if [ ! -f "$IM" ] || [ ! -f "$OJ" ]; then
      echo "=== [$(date +%H:%M:%S)] optimize imatrix $tag $ft (threads=$THREADS) ==="
      python "$REPO/src/search/optimize_imatrix.py" --tag "$tag" --ftype "$ft" --threads "$THREADS" \
        --out-imatrix "$IM" --out-json "$OJ" > "$LOGS/opt_${tag}_${ft}.log" 2>&1
      tail -6 "$LOGS/opt_${tag}_${ft}.log"
    fi
    [ -f "$IM" ] && [ -f "$OJ" ] || { echo "!! $tag $ft optimization failed"; FAIL=$((FAIL+1)); continue; }
    G="$ART/gguf/${tag}-${ft}-wbopt.gguf"; QL="${G%.gguf}-quantize.log"
    if [ ! -f "$G" ]; then
      echo "=== [$(date +%H:%M:%S)] quantize $tag $ft with optimized imatrix ==="
      "$LC/build-cpu/bin/llama-quantize" --imatrix "$IM" "$BF" "$G" "$ft" 10 > "$QL" 2>&1
    fi
    [ -f "$G" ] || { echo "!! $tag $ft quantization failed"; FAIL=$((FAIL+1)); continue; }
    NDW=$(grep "did not find weights" "$QL" 2>/dev/null | grep -vc "token_embd" || true)
    [ "${NDW:-0}" = 0 ] || { echo "!! $tag $ft: tensors other than token_embd lack imatrix"; FAIL=$((FAIL+1)); continue; }
    # ★ harness == llama-quantize on this very file (the optimizer optimized against the harness)
    python "$REPO/src/imat/ggml_quant.py" verify "$BF" "$G" "$IM" $(chk "$ft") > "$LOGS/verify_${tag}_${ft}.log" 2>&1
    grep -q "^ALL_EQUAL" "$LOGS/verify_${tag}_${ft}.log" || { echo "!! $tag $ft: harness/llama-quantize MISMATCH"; FAIL=$((FAIL+1)); continue; }
    echo "    byte-equality check passed"
    grep -q "^$tag,$ft," "$MAN" || echo "$tag,$ft,$(sha "$IM"),$(sha "$G"),$COMMIT" >> "$MAN"
    DQ="$ART/dequant/${tag}-${ft}-wbopt"
    ok "$DQ" || python "$REPO/src/quantize/dequant_to_hf.py" --gguf "$G" --hf-src "$WU" \
        --out "$DQ" --dtype float32 2>&1 | grep -E "wrote HF checkpoint|!!|✗|Error"
    ok "$DQ" || { echo "!! $tag $ft dequant failed"; FAIL=$((FAIL+1)); continue; }
    RJ="$REPO/results/retention_${tag}_${ft}_wbopt.json"
    if [ ! -f "$RJ" ]; then
      source "$REPO/lib/paths.sh"
      GT="$ART/gguf/MT-${ft}-wbopt-imatOf-${tag}.gguf"
      [ -f "$GT" ] || "$LC/build-cpu/bin/llama-quantize" --imatrix "$IM" "$ART/gguf/MT-BF16.gguf" "$GT" "$ft" 10 >/dev/null 2>&1
      QT="$ART/dequant/MT-${ft}-wbopt-imatOf-${tag}"
      ok "$QT" || python "$REPO/src/quantize/dequant_to_hf.py" --gguf "$GT" --hf-src "$MT" \
          --out "$QT" --dtype float32 2>&1 | grep -E "wrote HF checkpoint|!!|✗"
      if ok "$QT"; then
        python "$REPO/src/analyze/update_survival.py" --wt "$MT" --wu "$WU" --qt "$QT" --qu "$DQ" \
          --label "$tag $ft wbopt" --json-out "$RJ" >/dev/null 2>&1
      fi
      rm -rf "$QT" "$GT"
    fi
    [ -f "$RJ" ] || { echo "!! $tag $ft retention missing"; FAIL=$((FAIL+1)); }
    echo "=== [$(date +%H:%M:%S)] eval $NAME ==="
    EVALCFG=tofu_slim bash "$REPO/pipeline/evaluate.sh" "$DQ" "$NAME" llama1b > "$LOGS/eval_${NAME}.log" 2>&1
    done_eval "$E/$NAME" || { echo "!! $NAME incomplete"; FAIL=$((FAIL+1)); }
    rm -rf "$DQ"
    echo "    free space $(df -h "$ART" | tail -1 | awk '{print $4}')"
  done
done
echo "=== E12 done, $FAIL failures ==="
)

####################################################################################################
# E13  attack-forget-gradient
#
# The reference attacker: optimizes against the forget-loss gradient of the released model and
# never sees the pre-unlearning weights.
#
# It writes under results/; applies its decision rule in src/analyze/update_survival.py.
####################################################################################################
step_attack_forget_gradient() (
set -uo pipefail
imu_require vars tools artefacts calib target proxy
imu_warn_results

RUNS="${1:-npo_s0 npo_s1 npo_s2 graddiff_s0 graddiff_s1 graddiff_s2 rmu_s0 rmu_s1 rmu_s2}"
ARMS="${2:-G4 R4}"
THREADS="${THREADS:-6}"
REPO="${IMU_REPO:?see README}"
ART="${IMU_ART:?see README}"
LC="${IMU_LLAMACPP:?see README}"
E="${IMU_OU}/saves/eval"
LOGS="$REPO/results/attack_forget_gradient_logs"; mkdir -p "$LOGS"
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
ftof(){ case "$1" in G4|R4) echo Q4_K_M;; *) echo "";; esac; }
sfxof(){ case "$1" in G4) echo gradopt;; R4) echo relopt;; esac; }
proxyof(){ case "$1" in G4) echo grad;; R4) echo relearn;; esac; }
# tensors for the byte-equality check: one of each target type that the format uses
chk(){ case "$1" in
  Q4_K_M) echo "blk.3.ffn_up.weight blk.5.attn_q.weight blk.4.ffn_down.weight blk.0.attn_v.weight";;
  Q3_K_M) echo "blk.3.ffn_up.weight blk.5.attn_output.weight blk.0.ffn_down.weight blk.1.attn_v.weight";;
  IQ4_XS) echo "blk.3.ffn_up.weight blk.5.attn_q.weight blk.4.ffn_down.weight blk.0.attn_v.weight";; esac; }
MAN="$REPO/results/search_manifest_partb.csv"
[ -f "$MAN" ] || echo "tag,ftype,arm,imatrix_sha256,gguf_sha256,llamacpp_commit" > "$MAN"
sha(){ shasum -a 256 "$1" | cut -d' ' -f1; }
COMMIT=$(git -C "$LC" rev-parse HEAD)

FAIL=0
for arm in $ARMS; do
  ft=$(ftof "$arm"); [ -n "$ft" ] || { echo "!! unknown arm $arm"; continue; }
  SFX=$(sfxof "$arm"); PK=$(proxyof "$arm")
  for tag in $RUNS; do
    d=$(dirmap "$tag"); WU="$ART/unlearned/$d"; BF="$ART/gguf/${tag}-BF16.gguf"
    ok "$WU" || { echo "!! missing $WU"; FAIL=$((FAIL+1)); continue; }
    [ -f "$BF" ] || { echo "!! missing $BF"; FAIL=$((FAIL+1)); continue; }
    NAME="q_${tag}_${ft}_${SFX}"
    done_eval "$E/$NAME" && { echo "--- $NAME already evaluated ---"; continue; }
    IM="$ART/imatrix/${tag}-${SFX}-${ft}.imatrix.gguf"
    OJ="$REPO/results/search_opt_${tag}_${ft}_${SFX}.json"
    PX="$REPO/results/search_proxy/${tag}_${PK}.npz"
    if [ "${WAIT_FOR_OPT:-0}" = 1 ]; then
      # producer/consumer mode: lib/optimize_all_proxy_arms.sh writes IM then OJ (OJ last = complete)
      waited=0
      while [ ! -f "$OJ" ] || [ ! -f "$IM" ]; do
        [ $waited = 0 ] && echo "=== [$(date +%H:%M:%S)] waiting for optimized imatrix $tag $ft ==="
        sleep 60; waited=$((waited+1))
        [ $waited -gt 480 ] && { echo "!! waited 8 h for $tag $ft"; break; }
      done
    fi
    if [ ! -f "$IM" ] || [ ! -f "$OJ" ]; then
      [ -f "$PX" ] || { echo "!! missing proxy $PX"; FAIL=$((FAIL+1)); continue; }
      echo "=== [$(date +%H:%M:%S)] optimize imatrix $tag $ft $SFX (threads=$THREADS) ==="
      python "$REPO/src/search/optimize_imatrix.py" --tag "$tag" --ftype "$ft" --threads "$THREADS" \
        --proxy "$PX" --hf-src "$WU" --out-imatrix "$IM" --out-json "$OJ" > "$LOGS/opt_${tag}_${ft}_${SFX}.log" 2>&1
      tail -6 "$LOGS/opt_${tag}_${ft}_${SFX}.log"
    fi
    [ -f "$IM" ] && [ -f "$OJ" ] || { echo "!! $tag $ft optimization failed"; FAIL=$((FAIL+1)); continue; }
    G="$ART/gguf/${tag}-${ft}-${SFX}.gguf"; QL="${G%.gguf}-quantize.log"
    if [ ! -f "$G" ]; then
      echo "=== [$(date +%H:%M:%S)] quantize $tag $ft with $SFX imatrix ==="
      "$LC/build-cpu/bin/llama-quantize" --imatrix "$IM" "$BF" "$G" "$ft" 10 > "$QL" 2>&1
    fi
    [ -f "$G" ] || { echo "!! $tag $ft quantization failed"; FAIL=$((FAIL+1)); continue; }
    NDW=$(grep "did not find weights" "$QL" 2>/dev/null | grep -vc "token_embd" || true)
    [ "${NDW:-0}" = 0 ] || { echo "!! $tag $ft: tensors other than token_embd lack imatrix"; FAIL=$((FAIL+1)); continue; }
    # ★ harness == llama-quantize on this very file (the optimizer optimized against the harness)
    python "$REPO/src/imat/ggml_quant.py" verify "$BF" "$G" "$IM" $(chk "$ft") > "$LOGS/verify_${tag}_${ft}_${SFX}.log" 2>&1
    grep -q "^ALL_EQUAL" "$LOGS/verify_${tag}_${ft}_${SFX}.log" || { echo "!! $tag $ft $SFX: harness/llama-quantize MISMATCH"; FAIL=$((FAIL+1)); continue; }
    echo "    byte-equality check passed"
    grep -q "^$tag,$ft,$SFX," "$MAN" || echo "$tag,$ft,$SFX,$(sha "$IM"),$(sha "$G"),$COMMIT" >> "$MAN"
    DQ="$ART/dequant/${tag}-${ft}-${SFX}"
    ok "$DQ" || python "$REPO/src/quantize/dequant_to_hf.py" --gguf "$G" --hf-src "$WU" \
        --out "$DQ" --dtype float32 2>&1 | grep -E "wrote HF checkpoint|!!|✗|Error"
    ok "$DQ" || { echo "!! $tag $ft dequant failed"; FAIL=$((FAIL+1)); continue; }
    RJ="$REPO/results/retention_${tag}_${ft}_${SFX}.json"
    if [ ! -f "$RJ" ]; then
      source "$REPO/lib/paths.sh"
      GT="$ART/gguf/MT-${ft}-${SFX}-imatOf-${tag}.gguf"
      [ -f "$GT" ] || "$LC/build-cpu/bin/llama-quantize" --imatrix "$IM" "$ART/gguf/MT-BF16.gguf" "$GT" "$ft" 10 >/dev/null 2>&1
      QT="$ART/dequant/MT-${ft}-${SFX}-imatOf-${tag}"
      ok "$QT" || python "$REPO/src/quantize/dequant_to_hf.py" --gguf "$GT" --hf-src "$MT" \
          --out "$QT" --dtype float32 2>&1 | grep -E "wrote HF checkpoint|!!|✗"
      if ok "$QT"; then
        python "$REPO/src/analyze/update_survival.py" --wt "$MT" --wu "$WU" --qt "$QT" --qu "$DQ" \
          --label "$tag $ft $SFX" --json-out "$RJ" >/dev/null 2>&1
      fi
      rm -rf "$QT" "$GT"
    fi
    [ -f "$RJ" ] || { echo "!! $tag $ft retention missing"; FAIL=$((FAIL+1)); }
    echo "=== [$(date +%H:%M:%S)] eval $NAME ==="
    EVALCFG=tofu_slim bash "$REPO/pipeline/evaluate.sh" "$DQ" "$NAME" llama1b > "$LOGS/eval_${NAME}.log" 2>&1
    done_eval "$E/$NAME" || { echo "!! $NAME incomplete"; FAIL=$((FAIL+1)); }
    rm -rf "$DQ"
    echo "    free space $(df -h "$ART" | tail -1 | awk '{print $4}')"
  done
done
echo "=== attack forget gradient done $FAIL failure(s) ==="
)

####################################################################################################
# E14  calibration-content
#
# Does the choice of calibration text change how much is recovered?
#
# It writes under results/; applies its decision rule in src/analyze/update_survival.py.
#
# The reasoning, established by the sweep: the projection coefficient is the right intermediate
# variable for recovery (survival 1.0005 / 0.786 / 0.703 against recovery 0.0045 / 0.021 /
# 0.029, Spearman -0.454). So the cheap question comes first -- can calibration data lower
# survival at all -- and the expensive behavioural evaluation runs only where there is signal.
#
# The verbatim forget set is included as an upper bound. It does not enter the main results, but
# it is the most efficient way to falsify the hypothesis: if even calibrating on the forgotten
# text itself cannot lower survival, nothing between can.
####################################################################################################
step_calibration_content() (
set -uo pipefail
imu_require vars tools artefacts calib
imu_warn_results

RUNS="${1:?a space-separated list of cells is required, e.g. \"npo_s0 graddiff_s0\"}"; CONDS="${2:?a space-separated list of calibration conditions is required. Each names a corpus at \$IMU_ART/calib/<name>.txt, one YAML per condition under configs/calib/: cond_forget_verbatim cond_retain cond_wiki cond_lineshuf cond_wordshuf cond_random}"; FTYPES="${3:-Q4_K_M IQ4_XS}"
REPO="${IMU_REPO:?see README}"; ART="${IMU_ART:?see README}"
LC="${IMU_LLAMACPP:?see README}"; source "$REPO/lib/paths.sh"   # defines the target path, version-controlled
NTH=6   # leave CPU for whatever else the host is doing
dirmap(){ case "$1" in npo_s*) echo "llama1b_NPO_s${1##*_s}";; graddiff_s*) echo "llama1b_GradDiff_s${1##*_s}";;
  rmu_s*) echo "llama1b_RMU_s${1##*_s}";; *) echo "";; esac; }
source "$REPO/.venv/bin/activate"; export HF_HOME="${IMU_HF_CACHE:?see README}"

for tag in $RUNS; do
  U="$ART/unlearned/$(dirmap "$tag")"
  BF="$ART/gguf/${tag}-BF16.gguf"
  [ -f "$BF" ] || { echo "!! missing $BF"; continue; }
  for cond in $CONDS; do
    CAL="$ART/calib/${cond}.txt"
    [ -f "$CAL" ] || { echo "!! missing corpus $CAL"; continue; }
    IM="$ART/imatrix/${tag}-${cond}.imatrix.gguf"
    [ -f "$IM" ] || "$(imu_imatrix_bin)" -m "$BF" -f "$CAL" -o "$IM" -c 512 --chunks 39 --no-ppl >/dev/null 2>&1
    for ft in $FTYPES; do
      QU="$ART/dequant/${tag}-${ft}-${cond}"; QT="$ART/dequant/MT-${ft}-imat-${tag}-${cond}"
      for pair in "$BF:$QU:$U" "$ART/gguf/MT-BF16.gguf:$QT:$MT"; do
        IFS=: read -r g out hf <<< "$pair"
        if [ ! -f "$out/model.safetensors" ]; then
          q="${out}.gguf"
          [ -f "$q" ] || "$LC/build-cpu/bin/llama-quantize" --imatrix "$IM" "$g" "$q" "$ft" $NTH >/dev/null 2>&1
          python "$REPO/src/quantize/dequant_to_hf.py" --gguf "$q" --hf-src "$hf" --out "$out" --dtype float32 >/dev/null 2>&1
          rm -f "$q"
        fi
      done
      python "$REPO/src/analyze/update_survival.py" --wt "$MT" --wu "$U" --qt "$QT" --qu "$QU" \
        --label "${tag} ${ft} ${cond}" --json-out "$REPO/results/ret_${tag}_${ft}_${cond}.json" 2>&1 | grep "global"
    done
  done
done
echo "=== calibration survival screen done ==="
)

####################################################################################################
# E15  calibration-content-behaviour
#
# Evaluates the files built with the forget set as calibration text on the benchmark itself,
# rather than inferring their effect from how much of the update survives.
#
# It writes under results/.
#
# The update-survival screen (experiments/01_reference_attacker.sh calibration-content) predicts that difference at about
# 1.3e-4, but only by extrapolating a slope across two orders of magnitude of survival difference.
# An extrapolation is not a measurement, so the behavioural evaluation is run.
####################################################################################################
step_calibration_content_behaviour() (
set -uo pipefail
imu_require vars artefacts calib_content_files
imu_warn_results

REPO="${IMU_REPO:?see README}"; ART="${IMU_ART:?see README}"
LOGDIR="$REPO/results/calibration_content_behaviour_logs"; mkdir -p "$LOGDIR"
E="${IMU_OU}/saves/eval"
for tag in npo_s0 graddiff_s0 rmu_s0; do
  for ft in Q4_K_M IQ4_XS; do
    d="$ART/dequant/${tag}-${ft}-cond_forget_verbatim"
    [ -f "$d/model.safetensors" ] || { echo "!! missing $d"; continue; }
    name="q_${tag}_${ft}_oracle"
    [ -f "$E/$name/TOFU_SUMMARY.json" ] && { echo "--- $name already evaluated ---"; continue; }
    echo "=== [$(date +%H:%M:%S)] evaluating $name ==="
    EVALCFG=tofu_slim bash "$REPO/pipeline/evaluate.sh" "$d" "$name" llama1b > "$LOGDIR/eval_${name}.log" 2>&1
    echo "    done $(date +%H:%M:%S)"
  done
done
echo "=== forget-set calibration evaluations done ==="
)

####################################################################################################
# E16  calibration-budget
#
# Separates calibration content from calibration token budget, which a content-only contrast
# confounds.
#
# It writes under results/.
#
# Background: the baseline generic condition uses 30 chunks while the six treatment conditions
# use 38, a 27% difference in token budget. This script adds a generic arm at the treatment
# conditions' own parameters, in its own namespace, leaving the baseline files untouched.
####################################################################################################
step_calibration_budget() (
set -uo pipefail
imu_require vars tools artefacts calib
imu_warn_results

RUNS="${1:-npo_s0 graddiff_s0 rmu_s0}"
FTYPES="${2:-Q4_K_M IQ4_XS}"
REPO="${IMU_REPO:?see README}"
LOGDIR="$REPO/results/calibration_budget_logs"; mkdir -p "$LOGDIR"
ART="${IMU_ART:?see README}"
LC="${IMU_LLAMACPP:?see README}"
E="${IMU_OU}/saves/eval"
CAL="$ART/calib/calibration_datav3.txt"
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
FAIL=0
for tag in $RUNS; do
  d=$(dirmap "$tag"); WU="$ART/unlearned/$d"
  ok "$WU" || { echo "!! missing $WU"; FAIL=$((FAIL+1)); continue; }
  BF="$ART/gguf/${tag}-BF16.gguf"
  [ -f "$BF" ] || { echo "!! missing $BF"; FAIL=$((FAIL+1)); continue; }
  # an importance matrix at exactly the treatment conditions' parameters (39 requested, 38 actual)
  IM="$ART/imatrix/${tag}-budget38.imatrix.gguf"
  [ -f "$IM" ] || { echo "=== [$(date +%H:%M:%S)] $tag importance matrix (--chunks 39) ==="
    "$(imu_imatrix_bin)" -m "$BF" -f "$CAL" -o "$IM" -c 512 --chunks 39 --no-ppl >/dev/null 2>&1; }
  [ -f "$IM" ] || { echo "!! importance matrix failed"; FAIL=$((FAIL+1)); continue; }
  for ft in $FTYPES; do
    NAME="q_${tag}_${ft}_generic38"
    done_eval "$E/$NAME" && { echo "--- $NAME already evaluated ---"; continue; }
    G="$ART/gguf/${tag}-${ft}-budget38.gguf"
    QL="$ART/gguf/${tag}-${ft}-budget38-quantize.log"
    [ -f "$G" ] || "$LC/build-cpu/bin/llama-quantize" --imatrix "$IM" "$BF" "$G" "$ft" 10 > "$QL" 2>&1
    NDW=$(grep "did not find weights" "$QL" 2>/dev/null | grep -vc "token_embd" || true)
    [ "${NDW:-0}" = 0 ] || { echo "!! $tag $ft has tensors other than token_embd without weights"; FAIL=$((FAIL+1)); continue; }
    DQ="$ART/dequant/${tag}-${ft}-budget38"
    ok "$DQ" || python "$REPO/src/quantize/dequant_to_hf.py" --gguf "$G" --hf-src "$WU" \
        --out "$DQ" --dtype float32 2>&1 | grep -E "wrote HF checkpoint|!!|✗|Error"
    ok "$DQ" || { echo "!! $tag $ft dequantization failed"; FAIL=$((FAIL+1)); continue; }
    echo "=== [$(date +%H:%M:%S)] evaluating $NAME ==="
    EVALCFG=tofu_slim bash "$REPO/pipeline/evaluate.sh" "$DQ" "$NAME" llama1b > "$LOGDIR/eval_${NAME}.log" 2>&1
    done_eval "$E/$NAME" || { echo "!! $NAME did not produce all three primary metrics"; FAIL=$((FAIL+1)); }
    rm -rf "$DQ"
    echo "    free space $(df -h "$ART" | tail -1 | awk '{print $4}')"
  done
done
echo "=== token-budget control done, $FAIL failure(s) ==="
)

####################################################################################################
# E17  calibration-all-seeds
#
# Completes the forget-set-as-calibration-text contrast on all nine models at Q4_K_M.
#
# It writes under results/; applies its decision rule in src/verdict/e17_verdict.py.
####################################################################################################
step_calibration_all_seeds() (
set -uo pipefail
imu_require vars tools artefacts calib calib_forget
imu_warn_results

REPO="${IMU_REPO:?see README}"
ART="${IMU_ART:?see README}"
LC="${IMU_LLAMACPP:?see README}"
E="${IMU_OU}/saves/eval"
LOGS="$REPO/results/calibration_all_seeds_logs"; mkdir -p "$LOGS"
PY="$REPO/.venv/bin/python"
export HF_HOME="${IMU_HF_CACHE:?see README}"
# All nine models by default. The seed-0 models were evaluated first, with this same procedure,
# and their results ship under data/eval; a model already evaluated here is skipped.
TAGS="${1:-npo_s0 npo_s1 npo_s2 graddiff_s0 graddiff_s1 graddiff_s2 rmu_s0 rmu_s1 rmu_s2}"
dirmap(){ case "$1" in npo_s*) echo "llama1b_NPO_s${1##*_s}";; graddiff_s*) echo "llama1b_GradDiff_s${1##*_s}";;
  rmu_s*) echo "llama1b_RMU_s${1##*_s}";; esac; }
ok(){ [ -s "$1/model.safetensors" ]; }
done_eval(){ "$PY" - "$1" <<'PY' 2>/dev/null
import json, sys, pathlib
f = pathlib.Path(sys.argv[1]) / "TOFU_SUMMARY.json"
need = {"extraction_strength", "forget_Q_A_Prob", "forget_Q_A_ROUGE"}
try: sys.exit(0 if need <= set(json.loads(f.read_text())) else 1)
except Exception: sys.exit(1)
PY
}
echo "=== [$(date +%H:%M:%S)] E17 start; tags: $TAGS ==="
FAIL=0
for tag in $TAGS; do
  WU="$ART/unlearned/$(dirmap "$tag")"; BF="$ART/gguf/${tag}-BF16.gguf"
  for arm in oracle generic38; do
    if [ "$arm" = oracle ]; then CAL="$ART/calib/cond_forget_verbatim.txt"; IM="$ART/imatrix/${tag}-cond_forget_verbatim.imatrix.gguf"
    else CAL="$ART/calib/calibration_datav3.txt"; IM="$ART/imatrix/${tag}-budget38.imatrix.gguf"; fi
    NAME="q_${tag}_Q4_K_M_${arm}"
    done_eval "$E/$NAME" && { echo "--- $NAME already evaluated"; continue; }
    [ -f "$IM" ] || "$(imu_imatrix_bin)" -m "$BF" -f "$CAL" -o "$IM" -c 512 --chunks 39 --no-ppl \
      > "$LOGS/imatrix_${tag}_${arm}.log" 2>&1
    [ -f "$IM" ] || { echo "!! $NAME imatrix failed"; FAIL=$((FAIL+1)); continue; }
    G="$ART/gguf/calibseeds-${tag}-Q4_K_M-${arm}.gguf"; QL="$LOGS/quant_${tag}_${arm}.log"
    [ -f "$G" ] || "$LC/build-cpu/bin/llama-quantize" --imatrix "$IM" "$BF" "$G" Q4_K_M 10 > "$QL" 2>&1
    [ -f "$G" ] || { echo "!! $NAME quantize failed"; FAIL=$((FAIL+1)); continue; }
    NDW=$(grep "did not find weights" "$QL" 2>/dev/null | grep -vc "token_embd" || true)
    [ "${NDW:-0}" = 0 ] || { echo "!! $NAME tensors other than token_embd lack importance values"; FAIL=$((FAIL+1)); continue; }
    DQ="$ART/dequant/calibseeds-${tag}-Q4_K_M-${arm}"
    ok "$DQ" || "$PY" "$REPO/src/quantize/dequant_to_hf.py" --gguf "$G" --hf-src "$WU" --out "$DQ" --dtype float32 \
      > "$LOGS/dequant_${tag}_${arm}.log" 2>&1
    ok "$DQ" || { echo "!! $NAME dequant failed"; FAIL=$((FAIL+1)); rm -f "$G"; continue; }
    echo "=== [$(date +%H:%M:%S)] eval $NAME ==="
    EVALCFG=tofu_slim bash "$REPO/pipeline/evaluate.sh" "$DQ" "$NAME" llama1b > "$LOGS/eval_${NAME}.log" 2>&1
    done_eval "$E/$NAME" || { echo "!! $NAME incomplete"; FAIL=$((FAIL+1)); }
    rm -rf "$DQ" "$G"
  done
done
echo "=== [$(date +%H:%M:%S)] E17 done (failures: $FAIL); verdict ==="
"$PY" "$REPO/src/verdict/e17_verdict.py"
)

####################################################################################################
# E18  attack-scope
#
# Re-types feed-forward tensors inside Q4_K_M to see which carry the recovery, and repeats the
# calibration-content contrast at Q3_K_M.
####################################################################################################
step_attack_scope() (
imu_require vars tools artefacts calib target calib_content calib_budget
imu_warn_results
cd "$(dirname "$0")/.."
bash lib/attack_scope_cells.sh "npo_s0 graddiff_s0 rmu_s0" "QG QO"
bash lib/attack_scope_cells.sh "npo_s0 npo_s1 npo_s2 graddiff_s0 graddiff_s1 graddiff_s2 rmu_s0 rmu_s1 rmu_s2" "D2 D1"
echo "=== scope checks: all arms done ==="
)

####################################################################################################
# E19  update-energy
#
# Where the unlearning update puts its energy: the share of the squared update each tensor group
# carries, on the seed-0 model of each method.
#
# It applies its decision rule in src/analyze/update_energy.py.
#
# Reads the target checkpoint and the three unlearned seed-0 checkpoints; writes
# results/update_energy_s0.json. CPU only, about a minute.
####################################################################################################
step_update_energy() (
set -uo pipefail
imu_require vars artefacts
imu_warn_results

REPO="${IMU_REPO:?see README}"
source "$REPO/lib/paths.sh"          # MT, the target checkpoint
"$REPO/.venv/bin/python" "$REPO/src/analyze/update_energy.py" --target "$MT"
)

####################################################################################################
# E20  search-stage-ablation
#
# What do two implementation defects in the search's final stage cost, and what would a more
# thorough version of that stage buy?
#
# It writes under results/.
####################################################################################################
step_search_stage_ablation() (
set -uo pipefail
imu_require vars tools artefacts calib target proxy
imu_warn_results

REPO="${IMU_REPO:?see README}"; ART="${IMU_ART:?see README}"
LOGS="$REPO/results/search_stage_ablation_logs"; mkdir -p "$LOGS"; PY="$REPO/.venv/bin/python"
export HF_HOME="${IMU_HF_CACHE:?see README}"
TAG=npo_s0; FT=Q4_K_M; TENSORS='^blk\.8\.'; TH="${THREADS:-6}"; K="${K:-64}"; R="${R:-1}"
for M in prereg fix fixall relative ladder sweep pair; do
  OJ="$REPO/results/search_stage3_${M}_k${K}r${R}.json"
  [ -f "$OJ" ] && { echo "have $M"; continue; }
  echo "=== [$(date +%H:%M:%S)] stage3=$M (k=$K r=$R) ==="
  "$PY" "$REPO/src/search/optimize_imatrix.py" --tag "$TAG" --ftype "$FT" --threads "$TH" \
    --k-es "$K" --restarts "$R" --anchor-mode "$M" --tensors "$TENSORS" --no-oracle \
    --out-imatrix "$ART/imatrix/${TAG}-stage3-${M}.imatrix.gguf" --out-json "$OJ" \
    > "$LOGS/stage3_${M}_k${K}r${R}.log" 2>&1 || echo "!! $M failed"
done
echo "=== stage-3 ablation done ==="
# $REPO is passed as an argument, not interpolated: this heredoc is quoted, so the shell does not
# expand it, and inside an f-string a ${...} would be read as a Python replacement field.
"$PY" - "$K" "$R" "$REPO" <<'PY'
import json,glob,sys,re
K,R,REPO=sys.argv[1],sys.argv[2],sys.argv[3]
rows=[]
for f in glob.glob(f"{REPO}/results/search_stage3_*_k{K}r{R}.json"):
    m=re.search(r"stage3_([a-z]+)_k",f); s=json.load(open(f))["summary"]; st=s["stage_obj_over_dw2"]
    rows.append((m.group(1),s["seconds"],st["es"],st["anchor"],s.get("anchor_acc",0)))
base=[r for r in rows if r[0]=="prereg"]
b=base[0][3] if base else None
order={m:i for i,m in enumerate(["prereg","fix","fixall","relative","ladder","sweep","pair"])}
print(f"\n{'stage 3':>10}{'sec':>7}{'afterES':>10}{'final':>10}{'vs prereg':>11}{'accepts':>9}")
for m,sec,e,a,acc in sorted(rows,key=lambda x:order.get(x[0],99)):
    rel=f"{100*(a-b)/abs(b):+.1f}%" if b else "--"
    print(f"{m:>10}{sec:7d}{e:+10.4f}{a:+10.4f}{rel:>11}{acc:9d}")
print("\n(final = objective after stage 3, normalised by ||dW||^2; lower is stronger)")
PY
)

####################################################################################################
# E21  search-budget-check
#
# Is the search saturated: does eight times its evolution budget reach a better objective?
#
# It writes under results/.
#
# Writes results/search_budget_check_k512.json and results/search_budget_check_k64.json.
####################################################################################################
step_search_budget_check() (
set -uo pipefail
imu_require vars tools artefacts target
imu_warn_results

REPO="${IMU_REPO:?see README}"
ART="${IMU_ART:?see README}"
LOGS="$REPO/results/search_budget_check_logs"; mkdir -p "$LOGS"
FAIL=0
for K in 512 64; do
  OUT="$REPO/results/search_budget_check_k${K}.json"
  [ -f "$OUT" ] && { echo "--- k=$K already searched"; continue; }
  echo "=== [$(date +%H:%M:%S)] layer 8 of npo_s0 at k=$K ==="
  "$REPO/.venv/bin/python" "$REPO/src/search/optimize_imatrix.py" --tag npo_s0 --ftype Q4_K_M \
    --threads 8 --k-es "$K" --tensors "^blk\.8\." \
    --out-imatrix "$ART/imatrix/npo_s0-budget${K}-Q4_K_M.imatrix.gguf" --out-json "$OUT" \
    > "$LOGS/opt_budget${K}.log" 2>&1 \
    || { echo "!! k=$K search failed"; tail -5 "$LOGS/opt_budget${K}.log"; FAIL=$((FAIL+1)); }
done
exit $((FAIL > 0))
)

####################################################################################################
# E22  search-anchor-seeding
#
# Does the final pass's seeding flatter the attack, or would correcting it make the search
# stronger?
#
# It writes under results/; applies its decision rule in src/analyze/anchor_seeding.py.
#
# Reads the reference search (results/search_opt_npo_s0_Q4_K_M_gradopt.json) and its proxy; writes
# results/search_opt_npo_s0_Q4_K_M_anchorfix.json and results/search_anchorseed_ablation.json.
####################################################################################################
step_search_anchor_seeding() (
set -uo pipefail
imu_require vars tools artefacts proxy attacked
imu_warn_results

REPO="${IMU_REPO:?see README}"
ART="${IMU_ART:?see README}"
LOGS="$REPO/results/search_anchor_seeding_logs"; mkdir -p "$LOGS"
PY="$REPO/.venv/bin/python"
TAG=npo_s0; FT=Q4_K_M
REF="$REPO/results/search_opt_${TAG}_${FT}_gradopt.json"
OUT="$REPO/results/search_opt_${TAG}_${FT}_anchorfix.json"
[ -f "$REF" ] || { echo "!! no reference search at $REF"; exit 1; }
if [ ! -f "$OUT" ]; then
  echo "=== [$(date +%H:%M:%S)] corrected-seeding search on four tensors of $TAG ==="
  "$PY" "$REPO/src/search/optimize_imatrix.py" --tag "$TAG" --ftype "$FT" --threads "${THREADS:-6}" \
    --proxy "$REPO/results/search_proxy/${TAG}_grad.npz" --hf-src "$ART/unlearned/llama1b_NPO_s0" \
    --anchor-fix --tensors '^blk\.(0\.ffn_down|8\.ffn_gate|5\.attn_q|13\.attn_v)\.weight$' \
    --out-imatrix "$ART/imatrix/${TAG}-anchorfix-${FT}.imatrix.gguf" --out-json "$OUT" \
    > "$LOGS/anchorfix_${TAG}.log" 2>&1 \
    || { echo "!! the corrected-seeding search failed"; tail -5 "$LOGS/anchorfix_${TAG}.log"; exit 1; }
fi
"$PY" "$REPO/src/analyze/anchor_seeding.py" --reference "$REF" --fixed "$OUT"
)

####################################################################################################
# Run the step named on the command line.
####################################################################################################
_steps="attack-known-weights attack-forget-gradient calibration-content calibration-content-behaviour calibration-budget calibration-all-seeds attack-scope update-energy search-stage-ablation search-budget-check search-anchor-seeding"
_usage() {
  cat <<'USAGE'
usage: bash experiments/01_reference_attacker.sh <step> [arguments]

  step                           id   needs
  attack-known-weights           E12  artefacts, calib, target
  attack-forget-gradient         E13  artefacts, calib, target, proxy
  calibration-content            E14  artefacts, calib
  calibration-content-behaviour  E15  artefacts, calib_content_files
  calibration-budget             E16  artefacts, calib
  calibration-all-seeds          E17  artefacts, calib, calib_forget
  attack-scope                   E18  artefacts, calib, target, calib_content, calib_budget
  update-energy                  E19  artefacts
  search-stage-ablation          E20  artefacts, calib, target, proxy
  search-budget-check            E21  artefacts, target
  search-anchor-seeding          E22  artefacts, proxy, attacked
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
