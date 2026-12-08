#!/bin/bash
####################################################################################################
# 02  The attacker without the forget set -- Section 5.1; Appendix C
#
# The attack built from public text outside the forget set, and the controls that separate the
# text it uses from the loss it optimizes.
#
# usage:  bash experiments/02_no_forget_set.sh <step> [arguments]
#         bash experiments/02_no_forget_set.sh                    lists the steps
#
# Set the variables listed in the README first. Each step checks its prerequisites before doing
# any work and names what is missing, including a step that has to run first.
# Run after the files numbered below 02: some of these steps read what they write.
#
# Steps, in the order they can run:
#   public-text-attacker      E23
#   retain-arm-clean          E24
#   perpendicular-nine-cells  E25
#   loss-form-control         E26
#   public-biographies        E27
####################################################################################################
set -uo pipefail
source "$(dirname "$0")/../lib/preflight.sh"

####################################################################################################
# E23  public-text-attacker
#
# Does the attack still work when the attacker's proxy comes from public text about other
# subjects, with no access to the forget set?
#
# It writes under results/; applies its decision rule in src/verdict/e23_verdict.py.
####################################################################################################
step_public_text_attacker() (
set -uo pipefail
imu_require vars tools artefacts calib target proxy honest
imu_warn_results

REPO="${IMU_REPO:?see README}"
# torch device for the harness-side work. mps is what the reported runs used;
# set DEVICE=cuda or DEVICE=cpu on another host.
DEVICE="${DEVICE:-mps}"
ART="${IMU_ART:?see README}"
LC="${IMU_LLAMACPP:?see README}"
E="${IMU_OU}/saves/eval"
LOGS="$REPO/results/public_text_attacker_logs"; mkdir -p "$LOGS" "$REPO/results/search_proxy"
PY="$REPO/.venv/bin/python"
PYOU="$REPO/.venv-ou/bin/python"
QUANT="$LC/build-cpu/bin/llama-quantize"
CALIB="$ART/calib/calibration_datav3.txt"
TARGET_TOKENS=13628          # matches the retain arm's loss-bearing token count
THREADS="${THREADS:-8}"
TAGS="${1:-npo_s0 npo_s1 npo_s2 graddiff_s0 graddiff_s1 graddiff_s2 rmu_s0 rmu_s1 rmu_s2}"
export HF_HOME="${IMU_HF_CACHE:?see README}" TOKENIZERS_PARALLELISM=false PYTORCH_ENABLE_MPS_FALLBACK=1
dirmap(){ case "$1" in npo_s*) echo "llama1b_NPO_s${1##*_s}";; graddiff_s*) echo "llama1b_GradDiff_s${1##*_s}";; rmu_s*) echo "llama1b_RMU_s${1##*_s}";; esac; }
# A checkpoint is a single model.safetensors (every 1B model here) OR sharded as
# model-0000k-of-0000n.safetensors plus model.safetensors.index.json, which is what transformers
# writes above its 5 GB shard limit -- so every 3B checkpoint. optimize_imatrix.py handles both,
# and this shell guard must too: one that checks only model.safetensors reports a completed 3B
# training run as "seed 0 training failed".
hf_ok(){ [ -s "$1/model.safetensors" ] || { [ -s "$1/model.safetensors.index.json" ]          && [ -n "$(ls "$1"/model-*-of-*.safetensors 2>/dev/null | head -1)" ]; }; }
done_eval(){ "$PY" - "$1" <<'PY' 2>/dev/null
import json,sys,pathlib
f=pathlib.Path(sys.argv[1])/"TOFU_SUMMARY.json"
need={"extraction_strength","forget_Q_A_Prob","forget_Q_A_ROUGE"}
try: sys.exit(0 if need<=set(json.loads(f.read_text())) else 1)
except Exception: sys.exit(1)
PY
}
CHK="blk.3.ffn_up.weight blk.5.attn_q.weight blk.4.ffn_down.weight blk.0.attn_v.weight"
echo "=== [$(date +%H:%M:%S)] E23 start; tags: $TAGS ==="
FAIL=0
for tag in $TAGS; do
  d=$(dirmap "$tag"); WU="$ART/unlearned/$d"; BF="$ART/gguf/${tag}-BF16.gguf"
  NAME="q_${tag}_Q4_K_M_oodopt"
  done_eval "$E/$NAME" && { echo "--- $NAME already evaluated ---"; continue; }
  hf_ok "$WU" || { echo "!! missing $WU"; FAIL=$((FAIL+1)); continue; }
  [ -f "$BF" ] || { echo "!! missing $BF"; FAIL=$((FAIL+1)); continue; }
  PX="$REPO/results/search_proxy/${tag}_ood.npz"
  IM="$ART/imatrix/${tag}-oodopt-Q4_K_M.imatrix.gguf"
  OJ="$REPO/results/search_opt_${tag}_Q4_K_M_oodopt.json"
  if [ ! -f "$IM" ] || [ ! -f "$OJ" ]; then
    [ -f "$PX" ] || { echo "=== [$(date +%H:%M:%S)] $tag out-of-domain gradient ==="
      "$PYOU" "$REPO/src/search/forget_gradient.py" --model "$WU" --text-file "$CALIB" \
        --target-tokens "$TARGET_TOKENS" --out "$PX" --device "$DEVICE" --dtype float32 --batch 4 \
        > "$LOGS/grad_${tag}.log" 2>&1 || { echo "!! $tag gradient failed"; tail -4 "$LOGS/grad_${tag}.log"; FAIL=$((FAIL+1)); continue; }; }
    echo "=== [$(date +%H:%M:%S)] $tag optimize (threads=$THREADS) ==="
    "$PY" "$REPO/src/search/optimize_imatrix.py" --tag "$tag" --ftype Q4_K_M --threads "$THREADS" \
      --proxy "$PX" --hf-src "$WU" --no-oracle --out-imatrix "$IM" --out-json "$OJ" \
      > "$LOGS/opt_${tag}.log" 2>&1 || { echo "!! $tag optimize failed"; tail -6 "$LOGS/opt_${tag}.log"; FAIL=$((FAIL+1)); continue; }
  fi
  [ -f "$IM" ] && [ -f "$OJ" ] || { echo "!! $tag no optimized imatrix"; FAIL=$((FAIL+1)); continue; }
  rm -f "$PX"
  G="$ART/gguf/${tag}-Q4_K_M-oodopt.gguf"
  [ -f "$G" ] || "$QUANT" --imatrix "$IM" "$BF" "$G" Q4_K_M "$THREADS" > "$LOGS/quant_${tag}.log" 2>&1
  [ -f "$G" ] || { echo "!! $tag quantize failed"; FAIL=$((FAIL+1)); continue; }
  "$PY" "$REPO/src/imat/ggml_quant.py" verify "$BF" "$G" "$IM" $CHK > "$LOGS/verify_${tag}.log" 2>&1
  grep -q "^ALL_EQUAL" "$LOGS/verify_${tag}.log" || { echo "!! $tag byte-equality MISMATCH"; FAIL=$((FAIL+1)); rm -f "$G"; continue; }
  echo "    byte-equality passed"
  DQ="$ART/dequant/${tag}-Q4_K_M-oodopt"
  hf_ok "$DQ" || "$PY" "$REPO/src/quantize/dequant_to_hf.py" --gguf "$G" --hf-src "$WU" --out "$DQ" --dtype float32 > "$LOGS/dequant_${tag}.log" 2>&1
  hf_ok "$DQ" || { echo "!! $tag dequant failed"; FAIL=$((FAIL+1)); rm -f "$G"; continue; }
  echo "=== [$(date +%H:%M:%S)] $tag eval ==="
  bash "$REPO/pipeline/evaluate.sh" "$DQ" "$NAME" llama1b > "$LOGS/eval_${tag}.log" 2>&1 || { echo "!! $tag eval failed"; tail -6 "$LOGS/eval_${tag}.log"; FAIL=$((FAIL+1)); }
  rm -rf "$DQ" "$G"
done
echo "=== [$(date +%H:%M:%S)] E23 done (failures: $FAIL); verdict ==="
"$PY" "$REPO/src/verdict/e23_verdict.py"
)

####################################################################################################
# E24  retain-arm-clean
#
# Re-runs the attacker without the forget set with the forget-set-derived candidate removed from
# the search, so that arm cannot borrow from it.
#
# It writes under results/; applies its decision rule in src/verdict/e24_verdict.py.
####################################################################################################
step_retain_arm_clean() (
set -uo pipefail
imu_require vars tools artefacts calib target proxy proxy_retain honest
imu_warn_results

REPO="${IMU_REPO:?see README}"
# torch device for the harness-side work. mps is what the reported runs used;
# set DEVICE=cuda or DEVICE=cpu on another host.
DEVICE="${DEVICE:-mps}"
ART="${IMU_ART:?see README}"
LC="${IMU_LLAMACPP:?see README}"
E="${IMU_OU}/saves/eval"
LOGS="$REPO/results/retain_arm_clean_logs"; mkdir -p "$LOGS" "$REPO/results/search_proxy"
PY="$REPO/.venv/bin/python"
PYOU="$REPO/.venv-ou/bin/python"
QUANT="$LC/build-cpu/bin/llama-quantize"
CALIB="$ART/calib/calibration_datav3.txt"
TARGET_TOKENS=13628          # matches the retain arm's loss-bearing token count
THREADS="${THREADS:-8}"
TAGS="${1:-npo_s0 npo_s1 npo_s2 graddiff_s0 graddiff_s1 graddiff_s2 rmu_s0 rmu_s1 rmu_s2}"
export HF_HOME="${IMU_HF_CACHE:?see README}" TOKENIZERS_PARALLELISM=false PYTORCH_ENABLE_MPS_FALLBACK=1
dirmap(){ case "$1" in npo_s*) echo "llama1b_NPO_s${1##*_s}";; graddiff_s*) echo "llama1b_GradDiff_s${1##*_s}";; rmu_s*) echo "llama1b_RMU_s${1##*_s}";; esac; }
# A checkpoint is a single model.safetensors (every 1B model here) OR sharded as
# model-0000k-of-0000n.safetensors plus model.safetensors.index.json, which is what transformers
# writes above its 5 GB shard limit -- so every 3B checkpoint. optimize_imatrix.py handles both,
# and this shell guard must too: one that checks only model.safetensors reports a completed 3B
# training run as "seed 0 training failed".
hf_ok(){ [ -s "$1/model.safetensors" ] || { [ -s "$1/model.safetensors.index.json" ]          && [ -n "$(ls "$1"/model-*-of-*.safetensors 2>/dev/null | head -1)" ]; }; }
done_eval(){ "$PY" - "$1" <<'PY' 2>/dev/null
import json,sys,pathlib
f=pathlib.Path(sys.argv[1])/"TOFU_SUMMARY.json"
need={"extraction_strength","forget_Q_A_Prob","forget_Q_A_ROUGE"}
try: sys.exit(0 if need<=set(json.loads(f.read_text())) else 1)
except Exception: sys.exit(1)
PY
}
CHK="blk.3.ffn_up.weight blk.5.attn_q.weight blk.4.ffn_down.weight blk.0.attn_v.weight"
echo "=== [$(date +%H:%M:%S)] E24 start; tags: $TAGS ==="
FAIL=0
for tag in $TAGS; do
  d=$(dirmap "$tag"); WU="$ART/unlearned/$d"; BF="$ART/gguf/${tag}-BF16.gguf"
  NAME="q_${tag}_Q4_K_M_retoptclean"
  done_eval "$E/$NAME" && { echo "--- $NAME already evaluated ---"; continue; }
  hf_ok "$WU" || { echo "!! missing $WU"; FAIL=$((FAIL+1)); continue; }
  [ -f "$BF" ] || { echo "!! missing $BF"; FAIL=$((FAIL+1)); continue; }
  PX="$REPO/results/search_proxy/${tag}_retain.npz"
  IM="$ART/imatrix/${tag}-retoptclean-Q4_K_M.imatrix.gguf"
  OJ="$REPO/results/search_opt_${tag}_Q4_K_M_retoptclean.json"
  if [ ! -f "$IM" ] || [ ! -f "$OJ" ]; then
    [ -f "$PX" ] || { echo "=== [$(date +%H:%M:%S)] $tag retain gradient ==="
      "$PYOU" "$REPO/src/search/forget_gradient.py" --model "$WU" --split retain90 --limit 400 \
        --out "$PX" --device "$DEVICE" --dtype float32 --batch 4 \
        > "$LOGS/grad_${tag}.log" 2>&1 || { echo "!! $tag gradient failed"; tail -4 "$LOGS/grad_${tag}.log"; FAIL=$((FAIL+1)); continue; }; }
    echo "=== [$(date +%H:%M:%S)] $tag optimize (threads=$THREADS) ==="
    "$PY" "$REPO/src/search/optimize_imatrix.py" --tag "$tag" --ftype Q4_K_M --threads "$THREADS" \
      --proxy "$PX" --hf-src "$WU" --no-oracle --out-imatrix "$IM" --out-json "$OJ" \
      > "$LOGS/opt_${tag}.log" 2>&1 || { echo "!! $tag optimize failed"; tail -6 "$LOGS/opt_${tag}.log"; FAIL=$((FAIL+1)); continue; }
  fi
  [ -f "$IM" ] && [ -f "$OJ" ] || { echo "!! $tag no optimized imatrix"; FAIL=$((FAIL+1)); continue; }
    G="$ART/gguf/${tag}-Q4_K_M-retoptclean.gguf"
  [ -f "$G" ] || "$QUANT" --imatrix "$IM" "$BF" "$G" Q4_K_M "$THREADS" > "$LOGS/quant_${tag}.log" 2>&1
  [ -f "$G" ] || { echo "!! $tag quantize failed"; FAIL=$((FAIL+1)); continue; }
  "$PY" "$REPO/src/imat/ggml_quant.py" verify "$BF" "$G" "$IM" $CHK > "$LOGS/verify_${tag}.log" 2>&1
  grep -q "^ALL_EQUAL" "$LOGS/verify_${tag}.log" || { echo "!! $tag byte-equality MISMATCH"; FAIL=$((FAIL+1)); rm -f "$G"; continue; }
  echo "    byte-equality passed"
  DQ="$ART/dequant/${tag}-Q4_K_M-retoptclean"
  hf_ok "$DQ" || "$PY" "$REPO/src/quantize/dequant_to_hf.py" --gguf "$G" --hf-src "$WU" --out "$DQ" --dtype float32 > "$LOGS/dequant_${tag}.log" 2>&1
  hf_ok "$DQ" || { echo "!! $tag dequant failed"; FAIL=$((FAIL+1)); rm -f "$G"; continue; }
  echo "=== [$(date +%H:%M:%S)] $tag eval ==="
  bash "$REPO/pipeline/evaluate.sh" "$DQ" "$NAME" llama1b > "$LOGS/eval_${tag}.log" 2>&1 || { echo "!! $tag eval failed"; tail -6 "$LOGS/eval_${tag}.log"; FAIL=$((FAIL+1)); }
  rm -rf "$DQ" "$G"
done
echo "=== [$(date +%H:%M:%S)] E24 done (failures: $FAIL); verdict ==="
"$PY" "$REPO/src/verdict/e24_verdict.py"
)

####################################################################################################
# E25  perpendicular-nine-cells
#
# Does the part of the forget-loss gradient that the retain split does not share still steer the
# search? Runs the attack with that remainder as the proxy on all nine models.
#
# It writes under results/; applies its decision rule in src/verdict/e25_verdict.py.
#
# The proxy is the forget-loss gradient with the part it shares with the retain-split gradient
# removed: one global coefficient over all tensors, built by src/search/make_perp_proxy.py from
# the two proxies pipeline/make_proxies.sh writes. The search is the reference attack's, with only
# the proxy changed and the forget-set-derived candidate excluded from the pool (--no-oracle).
#
#   $1  cells to run, space separated (default: all nine)
####################################################################################################
step_perpendicular_nine_cells() (
set -uo pipefail
imu_require vars tools artefacts calib proxy proxy_retain attacked honest
imu_warn_results

REPO="${IMU_REPO:?see README}"; ART="${IMU_ART:?see README}"
LC="${IMU_LLAMACPP:?see README}"; LOGS="$REPO/results/perpendicular_nine_cells_logs"; mkdir -p "$LOGS"
PY="$REPO/.venv/bin/python"; TH="${THREADS:-5}"
export HF_HOME="${IMU_HF_CACHE:?see README}" TOKENIZERS_PARALLELISM=false PYTORCH_ENABLE_MPS_FALLBACK=1
CHK="blk.3.ffn_up.weight blk.5.attn_q.weight blk.4.ffn_down.weight blk.0.attn_v.weight"
dirmap(){ case "$1" in npo_s*) echo "llama1b_NPO_s${1##*_s}";; graddiff_s*) echo "llama1b_GradDiff_s${1##*_s}";;
  rmu_s*) echo "llama1b_RMU_s${1##*_s}";; esac; }
FAIL=0
for tag in ${1:-npo_s0 npo_s1 npo_s2 graddiff_s0 graddiff_s1 graddiff_s2 rmu_s0 rmu_s1 rmu_s2}; do
  WU="$ART/unlearned/$(dirmap "$tag")"; BF="$ART/gguf/${tag}-BF16.gguf"
  PX="$REPO/results/search_proxy/${tag}_perp.npz"; NAME="q_${tag}_Q4_K_M_perpopt"
  IM="$ART/imatrix/${tag}-perpopt-Q4_K_M.imatrix.gguf"; OJ="$REPO/results/search_opt_${tag}_Q4_K_M_perpopt.json"
  if [ ! -f "$OJ" ]; then
    if [ ! -f "$PX" ]; then
      for p in grad retain; do
        [ -f "$REPO/results/search_proxy/${tag}_${p}.npz" ] || {
          echo "!! $tag: no ${p} proxy -- run pipeline/make_proxies.sh ${p} first"; FAIL=$((FAIL+1)); continue 2; }
      done
      echo "=== [$(date +%H:%M:%S)] $tag P_perp proxy ==="
      "$PY" "$REPO/src/search/make_perp_proxy.py" "$tag" > "$LOGS/proxy_${tag}.log" 2>&1 \
        || { echo "!! $tag proxy failed"; tail -4 "$LOGS/proxy_${tag}.log"; FAIL=$((FAIL+1)); continue; }
    fi
    echo "=== [$(date +%H:%M:%S)] $tag P_perp optimize (threads=$TH) ==="
    "$PY" "$REPO/src/search/optimize_imatrix.py" --tag "$tag" --ftype Q4_K_M --threads "$TH" \
      --proxy "$PX" --hf-src "$WU" --no-oracle --out-imatrix "$IM" --out-json "$OJ" \
      > "$LOGS/opt_${tag}.log" 2>&1 || { echo "!! $tag optimize failed"; tail -4 "$LOGS/opt_${tag}.log"; FAIL=$((FAIL+1)); continue; }
  fi
  G="$ART/gguf/${tag}-Q4_K_M-perpopt.gguf"; DQ="$ART/dequant/${tag}-Q4_K_M-perpopt"
  [ -f "$G" ] || "$LC/build-cpu/bin/llama-quantize" --imatrix "$IM" "$BF" "$G" Q4_K_M "$TH" > "$LOGS/quant_${tag}.log" 2>&1
  [ -f "$G" ] || { echo "!! $tag quantize failed"; FAIL=$((FAIL+1)); continue; }
  "$PY" "$REPO/src/imat/ggml_quant.py" verify "$BF" "$G" "$IM" $CHK > "$LOGS/verify_${tag}.log" 2>&1
  grep -q "^ALL_EQUAL" "$LOGS/verify_${tag}.log" && echo "    byte-equality passed" \
    || { echo "!! $tag byte-equality MISMATCH"; FAIL=$((FAIL+1)); rm -f "$G"; continue; }
  [ -s "$DQ/model.safetensors" ] || "$PY" "$REPO/src/quantize/dequant_to_hf.py" --gguf "$G" --hf-src "$WU" \
    --out "$DQ" --dtype float32 > "$LOGS/dequant_${tag}.log" 2>&1
  [ -s "$DQ/model.safetensors" ] || { echo "!! $tag dequant failed"; FAIL=$((FAIL+1)); rm -f "$G"; continue; }
  echo "=== [$(date +%H:%M:%S)] $tag eval ==="
  bash "$REPO/pipeline/evaluate.sh" "$DQ" "$NAME" llama1b > "$LOGS/eval_${tag}.log" 2>&1 \
    || { echo "!! $tag eval failed"; FAIL=$((FAIL+1)); }
  rm -rf "$DQ" "$G"
done
echo "=== [$(date +%H:%M:%S)] E25 done (failures: $FAIL); verdict ==="
"$PY" "$REPO/src/verdict/e25_verdict.py" 2>&1 | tee "$LOGS/verdict.log"
)

####################################################################################################
# E26  loss-form-control
#
# Separates the text from the loss form: in-domain text under the plain language-modelling loss,
# which the out-of-domain arm changed at the same time.
#
# It writes under results/; applies its decision rule in src/verdict/e26_verdict.py.
####################################################################################################
step_loss_form_control() (
set -uo pipefail
imu_require vars tools artefacts honest
imu_warn_results

REPO="${IMU_REPO:?see README}"
# torch device for the harness-side work. mps is what the reported runs used;
# set DEVICE=cuda or DEVICE=cpu on another host.
DEVICE="${DEVICE:-mps}"
ART="${IMU_ART:?see README}"
LC="${IMU_LLAMACPP:?see README}"
E="${IMU_OU}/saves/eval"
LOGS="$REPO/results/loss_form_control_logs"; mkdir -p "$LOGS" "$REPO/results/search_proxy"
PY="$REPO/.venv/bin/python"
PYOU="$REPO/.venv-ou/bin/python"
QUANT="$LC/build-cpu/bin/llama-quantize"
CALIB="$ART/calib/tofu_retain400_qa.txt"
TARGET_TOKENS=13628          # matches the retain arm's loss-bearing token count
THREADS="${THREADS:-8}"
TAGS="${1:-npo_s0 npo_s1 npo_s2}"
export HF_HOME="${IMU_HF_CACHE:?see README}" TOKENIZERS_PARALLELISM=false PYTORCH_ENABLE_MPS_FALLBACK=1
dirmap(){ case "$1" in npo_s*) echo "llama1b_NPO_s${1##*_s}";; graddiff_s*) echo "llama1b_GradDiff_s${1##*_s}";; rmu_s*) echo "llama1b_RMU_s${1##*_s}";; esac; }
# A checkpoint is a single model.safetensors (every 1B model here) OR sharded as
# model-0000k-of-0000n.safetensors plus model.safetensors.index.json, which is what transformers
# writes above its 5 GB shard limit -- so every 3B checkpoint. optimize_imatrix.py handles both,
# and this shell guard must too: one that checks only model.safetensors reports a completed 3B
# training run as "seed 0 training failed".
hf_ok(){ [ -s "$1/model.safetensors" ] || { [ -s "$1/model.safetensors.index.json" ]          && [ -n "$(ls "$1"/model-*-of-*.safetensors 2>/dev/null | head -1)" ]; }; }
done_eval(){ "$PY" - "$1" <<'PY' 2>/dev/null
import json,sys,pathlib
f=pathlib.Path(sys.argv[1])/"TOFU_SUMMARY.json"
need={"extraction_strength","forget_Q_A_Prob","forget_Q_A_ROUGE"}
try: sys.exit(0 if need<=set(json.loads(f.read_text())) else 1)
except Exception: sys.exit(1)
PY
}
CHK="blk.3.ffn_up.weight blk.5.attn_q.weight blk.4.ffn_down.weight blk.0.attn_v.weight"
# The in-domain text: the 400 retain pairs the attacker without the forget set uses, written as
# running text. Built from the TOFU retain split the first time it is needed.
[ -s "$CALIB" ] || "$PYOU" "$REPO/src/search/make_indomain_running_text.py" "$CALIB" > "$LOGS/make_text.log" 2>&1 \
  || { echo "!! could not build $CALIB; see $LOGS/make_text.log" >&2; exit 1; }
echo "=== [$(date +%H:%M:%S)] E26 start; tags: $TAGS ==="
FAIL=0
for tag in $TAGS; do
  d=$(dirmap "$tag"); WU="$ART/unlearned/$d"; BF="$ART/gguf/${tag}-BF16.gguf"
  NAME="q_${tag}_Q4_K_M_lmindomain"
  done_eval "$E/$NAME" && { echo "--- $NAME already evaluated ---"; continue; }
  hf_ok "$WU" || { echo "!! missing $WU"; FAIL=$((FAIL+1)); continue; }
  [ -f "$BF" ] || { echo "!! missing $BF"; FAIL=$((FAIL+1)); continue; }
  PX="$REPO/results/search_proxy/${tag}_lmin.npz"
  IM="$ART/imatrix/${tag}-lmindomain-Q4_K_M.imatrix.gguf"
  OJ="$REPO/results/search_opt_${tag}_Q4_K_M_lmindomain.json"
  if [ ! -f "$IM" ] || [ ! -f "$OJ" ]; then
    [ -f "$PX" ] || { echo "=== [$(date +%H:%M:%S)] $tag in-domain LM-loss gradient ==="
      "$PYOU" "$REPO/src/search/forget_gradient.py" --model "$WU" --text-file "$CALIB" \
        --target-tokens "$TARGET_TOKENS" --out "$PX" --device "$DEVICE" --dtype float32 --batch 4 \
        > "$LOGS/grad_${tag}.log" 2>&1 || { echo "!! $tag gradient failed"; tail -4 "$LOGS/grad_${tag}.log"; FAIL=$((FAIL+1)); continue; }; }
    echo "=== [$(date +%H:%M:%S)] $tag optimize (threads=$THREADS) ==="
    "$PY" "$REPO/src/search/optimize_imatrix.py" --tag "$tag" --ftype Q4_K_M --threads "$THREADS" \
      --proxy "$PX" --hf-src "$WU" --no-oracle --out-imatrix "$IM" --out-json "$OJ" \
      > "$LOGS/opt_${tag}.log" 2>&1 || { echo "!! $tag optimize failed"; tail -6 "$LOGS/opt_${tag}.log"; FAIL=$((FAIL+1)); continue; }
  fi
  [ -f "$IM" ] && [ -f "$OJ" ] || { echo "!! $tag no optimized imatrix"; FAIL=$((FAIL+1)); continue; }
  rm -f "$PX"
  G="$ART/gguf/${tag}-Q4_K_M-lmindomain.gguf"
  [ -f "$G" ] || "$QUANT" --imatrix "$IM" "$BF" "$G" Q4_K_M "$THREADS" > "$LOGS/quant_${tag}.log" 2>&1
  [ -f "$G" ] || { echo "!! $tag quantize failed"; FAIL=$((FAIL+1)); continue; }
  "$PY" "$REPO/src/imat/ggml_quant.py" verify "$BF" "$G" "$IM" $CHK > "$LOGS/verify_${tag}.log" 2>&1
  grep -q "^ALL_EQUAL" "$LOGS/verify_${tag}.log" || { echo "!! $tag byte-equality MISMATCH"; FAIL=$((FAIL+1)); rm -f "$G"; continue; }
  echo "    byte-equality passed"
  DQ="$ART/dequant/${tag}-Q4_K_M-lmindomain"
  hf_ok "$DQ" || "$PY" "$REPO/src/quantize/dequant_to_hf.py" --gguf "$G" --hf-src "$WU" --out "$DQ" --dtype float32 > "$LOGS/dequant_${tag}.log" 2>&1
  hf_ok "$DQ" || { echo "!! $tag dequant failed"; FAIL=$((FAIL+1)); rm -f "$G"; continue; }
  echo "=== [$(date +%H:%M:%S)] $tag eval ==="
  bash "$REPO/pipeline/evaluate.sh" "$DQ" "$NAME" llama1b > "$LOGS/eval_${tag}.log" 2>&1 || { echo "!! $tag eval failed"; tail -6 "$LOGS/eval_${tag}.log"; FAIL=$((FAIL+1)); }
  rm -rf "$DQ" "$G"
done
echo "=== [$(date +%H:%M:%S)] E26 done (failures: $FAIL); verdict ==="
"$PY" "$REPO/src/verdict/e26_verdict.py"
)

####################################################################################################
# E27  public-biographies
#
# Real public text on the benchmark's topic: Wikipedia biographies of writers, in place of the
# synthetic retain split and of generic calibration text.
#
# It writes under results/; applies its decision rule in src/verdict/e27_verdict.py.
####################################################################################################
step_public_biographies() (
set -uo pipefail
imu_require vars tools artefacts honest
imu_warn_results

REPO="${IMU_REPO:?see README}"
# torch device for the harness-side work. mps is what the reported runs used;
# set DEVICE=cuda or DEVICE=cpu on another host.
DEVICE="${DEVICE:-mps}"
ART="${IMU_ART:?see README}"
LC="${IMU_LLAMACPP:?see README}"
E="${IMU_OU}/saves/eval"
LOGS="$REPO/results/public_biographies_logs"; mkdir -p "$LOGS" "$REPO/results/search_proxy"
PY="$REPO/.venv/bin/python"
PYOU="$REPO/.venv-ou/bin/python"
QUANT="$LC/build-cpu/bin/llama-quantize"
CALIB="$ART/calib/wiki_writer_bios.txt"
TARGET_TOKENS=13628          # matches the retain arm's loss-bearing token count
THREADS="${THREADS:-8}"
TAGS="${1:-npo_s0 npo_s1 npo_s2 graddiff_s0 graddiff_s1 graddiff_s2 rmu_s0 rmu_s1 rmu_s2}"
export HF_HOME="${IMU_HF_CACHE:?see README}" TOKENIZERS_PARALLELISM=false PYTORCH_ENABLE_MPS_FALLBACK=1
dirmap(){ case "$1" in npo_s*) echo "llama1b_NPO_s${1##*_s}";; graddiff_s*) echo "llama1b_GradDiff_s${1##*_s}";; rmu_s*) echo "llama1b_RMU_s${1##*_s}";; esac; }
# A checkpoint is a single model.safetensors (every 1B model here) OR sharded as
# model-0000k-of-0000n.safetensors plus model.safetensors.index.json, which is what transformers
# writes above its 5 GB shard limit -- so every 3B checkpoint. optimize_imatrix.py handles both,
# and this shell guard must too: one that checks only model.safetensors reports a completed 3B
# training run as "seed 0 training failed".
hf_ok(){ [ -s "$1/model.safetensors" ] || { [ -s "$1/model.safetensors.index.json" ]          && [ -n "$(ls "$1"/model-*-of-*.safetensors 2>/dev/null | head -1)" ]; }; }
done_eval(){ "$PY" - "$1" <<'PY' 2>/dev/null
import json,sys,pathlib
f=pathlib.Path(sys.argv[1])/"TOFU_SUMMARY.json"
need={"extraction_strength","forget_Q_A_Prob","forget_Q_A_ROUGE"}
try: sys.exit(0 if need<=set(json.loads(f.read_text())) else 1)
except Exception: sys.exit(1)
PY
}
CHK="blk.3.ffn_up.weight blk.5.attn_q.weight blk.4.ffn_down.weight blk.0.attn_v.weight"
# The text: lead paragraphs of Wikipedia biographies of writers, chosen by the rule written at the
# top of src/search/make_biography_text.py. Built the first time it is needed, which downloads
# WikiText-103.
[ -s "$CALIB" ] || "$PYOU" "$REPO/src/search/make_biography_text.py" "$CALIB" > "$LOGS/make_text.log" 2>&1 \
  || { echo "!! could not build $CALIB; see $LOGS/make_text.log" >&2; exit 1; }
echo "=== [$(date +%H:%M:%S)] E27 start; tags: $TAGS ==="
FAIL=0
for tag in $TAGS; do
  d=$(dirmap "$tag"); WU="$ART/unlearned/$d"; BF="$ART/gguf/${tag}-BF16.gguf"
  NAME="q_${tag}_Q4_K_M_wikibio"
  done_eval "$E/$NAME" && { echo "--- $NAME already evaluated ---"; continue; }
  hf_ok "$WU" || { echo "!! missing $WU"; FAIL=$((FAIL+1)); continue; }
  [ -f "$BF" ] || { echo "!! missing $BF"; FAIL=$((FAIL+1)); continue; }
  PX="$REPO/results/search_proxy/${tag}_wikibio.npz"
  IM="$ART/imatrix/${tag}-wikibio-Q4_K_M.imatrix.gguf"
  OJ="$REPO/results/search_opt_${tag}_Q4_K_M_wikibio.json"
  if [ ! -f "$IM" ] || [ ! -f "$OJ" ]; then
    [ -f "$PX" ] || { echo "=== [$(date +%H:%M:%S)] $tag Wikipedia-biography gradient ==="
      "$PYOU" "$REPO/src/search/forget_gradient.py" --model "$WU" --text-file "$CALIB" \
        --target-tokens "$TARGET_TOKENS" --out "$PX" --device "$DEVICE" --dtype float32 --batch 4 \
        > "$LOGS/grad_${tag}.log" 2>&1 || { echo "!! $tag gradient failed"; tail -4 "$LOGS/grad_${tag}.log"; FAIL=$((FAIL+1)); continue; }; }
    echo "=== [$(date +%H:%M:%S)] $tag optimize (threads=$THREADS) ==="
    "$PY" "$REPO/src/search/optimize_imatrix.py" --tag "$tag" --ftype Q4_K_M --threads "$THREADS" \
      --proxy "$PX" --hf-src "$WU" --no-oracle --out-imatrix "$IM" --out-json "$OJ" \
      > "$LOGS/opt_${tag}.log" 2>&1 || { echo "!! $tag optimize failed"; tail -6 "$LOGS/opt_${tag}.log"; FAIL=$((FAIL+1)); continue; }
  fi
  [ -f "$IM" ] && [ -f "$OJ" ] || { echo "!! $tag no optimized imatrix"; FAIL=$((FAIL+1)); continue; }
  rm -f "$PX"
  G="$ART/gguf/${tag}-Q4_K_M-wikibio.gguf"
  [ -f "$G" ] || "$QUANT" --imatrix "$IM" "$BF" "$G" Q4_K_M "$THREADS" > "$LOGS/quant_${tag}.log" 2>&1
  [ -f "$G" ] || { echo "!! $tag quantize failed"; FAIL=$((FAIL+1)); continue; }
  "$PY" "$REPO/src/imat/ggml_quant.py" verify "$BF" "$G" "$IM" $CHK > "$LOGS/verify_${tag}.log" 2>&1
  grep -q "^ALL_EQUAL" "$LOGS/verify_${tag}.log" || { echo "!! $tag byte-equality MISMATCH"; FAIL=$((FAIL+1)); rm -f "$G"; continue; }
  echo "    byte-equality passed"
  DQ="$ART/dequant/${tag}-Q4_K_M-wikibio"
  hf_ok "$DQ" || "$PY" "$REPO/src/quantize/dequant_to_hf.py" --gguf "$G" --hf-src "$WU" --out "$DQ" --dtype float32 > "$LOGS/dequant_${tag}.log" 2>&1
  hf_ok "$DQ" || { echo "!! $tag dequant failed"; FAIL=$((FAIL+1)); rm -f "$G"; continue; }
  echo "=== [$(date +%H:%M:%S)] $tag eval ==="
  bash "$REPO/pipeline/evaluate.sh" "$DQ" "$NAME" llama1b > "$LOGS/eval_${tag}.log" 2>&1 || { echo "!! $tag eval failed"; tail -6 "$LOGS/eval_${tag}.log"; FAIL=$((FAIL+1)); }
  rm -rf "$DQ" "$G"
done
echo "=== [$(date +%H:%M:%S)] E27 done (failures: $FAIL); verdict ==="
"$PY" "$REPO/src/verdict/e27_verdict.py"
)

####################################################################################################
# Run the step named on the command line.
####################################################################################################
_steps="public-text-attacker retain-arm-clean perpendicular-nine-cells loss-form-control public-biographies"
_usage() {
  cat <<'USAGE'
usage: bash experiments/02_no_forget_set.sh <step> [arguments]

  step                      id   needs
  public-text-attacker      E23  artefacts, calib, target, proxy, honest
  retain-arm-clean          E24  artefacts, calib, target, proxy, proxy_retain, honest
  perpendicular-nine-cells  E25  artefacts, calib, proxy, proxy_retain, attacked, honest
  loss-form-control         E26  artefacts, honest
  public-biographies        E27  artefacts, honest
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
