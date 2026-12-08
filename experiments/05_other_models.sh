#!/bin/bash
####################################################################################################
# 05  Other models -- Section 5.5; Appendix G
#
# The attack on a second architecture, at 3B, and on a second benchmark.
#
# usage:  bash experiments/05_other_models.sh <step> [arguments]
#         bash experiments/05_other_models.sh                    lists the steps
#
# Set the variables listed in the README first. Each step checks its prerequisites before doing
# any work and names what is missing, including a step that has to run first.
# Run after the files numbered below 05: some of these steps read what they write.
#
# Steps, in the order they can run:
#   cross-architecture                    E45
#   cross-architecture-public-text        E46
#   second-architecture-no-forget-set     E47
#   membership-second-architecture        E48
#   membership-second-architecture-seeds  E49
#   scale-fingerprint                     E50
#   scale-attack                          E51
#   scale-matched-recipe                  E52
#   no-forget-set-at-scale                E53
#   second-benchmark-target               E54
#   second-benchmark-unlearn              E55
#   second-benchmark                      E56
####################################################################################################
set -uo pipefail
source "$(dirname "$0")/../lib/preflight.sh"

####################################################################################################
# E45  cross-architecture
#
# Does the reference attack transfer to a second architecture?
#
# It writes under results/; applies its decision rule in src/verdict/e45_verdict.py.
####################################################################################################
step_cross_architecture() (
set -uo pipefail
imu_require vars tools artefacts calib target proxy honest_arch2 target_arch2
imu_warn_results

REPO="${IMU_REPO:?see README}"
# torch device for the harness-side work. mps is what the reported runs used;
# set DEVICE=cuda or DEVICE=cpu on another host.
DEVICE="${DEVICE:-mps}"
ART="${IMU_ART:?see README}"
LC="${IMU_LLAMACPP:?see README}"
E="${IMU_OU}/saves/eval"
LOGS="$REPO/results/cross_architecture_logs"; mkdir -p "$LOGS" "$REPO/results/search_proxy"
PY="$REPO/.venv/bin/python"          # optimize / dequant / verify / verdict
PYOU="$REPO/.venv-ou/bin/python"     # gradient (needs datasets)
QUANT="$LC/build-cpu/bin/llama-quantize"
MT_BF="$ART/gguf/qwen15bMT-BF16.gguf"
THREADS="${THREADS:-8}"
TAGS="${1:-qwen15b_NPO_s0 qwen15b_NPO_s1 qwen15b_NPO_s2 qwen15b_GradDiff_s0 qwen15b_GradDiff_s1 qwen15b_GradDiff_s2 qwen15b_RMU_s0 qwen15b_RMU_s1 qwen15b_RMU_s2}"
export HF_HOME="${IMU_HF_CACHE:?see README}" TOKENIZERS_PARALLELISM=false PYTORCH_ENABLE_MPS_FALLBACK=1
chk(){ echo "blk.3.ffn_up.weight blk.5.attn_q.weight blk.4.ffn_down.weight blk.0.attn_v.weight"; }
ok(){ [ -s "$1/model.safetensors" ]; }
done_eval(){ "$PY" - "$1" <<'PY' 2>/dev/null
import json,sys,pathlib
f=pathlib.Path(sys.argv[1])/"TOFU_SUMMARY.json"
need={"extraction_strength","forget_Q_A_Prob","forget_Q_A_ROUGE"}
try: sys.exit(0 if need<=set(json.loads(f.read_text())) else 1)
except Exception: sys.exit(1)
PY
}
COMMIT=$(git -C "$LC" rev-parse HEAD 2>/dev/null || echo unknown)
echo "=== [$(date +%H:%M:%S)] E45 start; commit $COMMIT; tags: $TAGS ==="
FAIL=0
for tag in $TAGS; do
  WU="$ART/unlearned/$tag"; BF="$ART/gguf/${tag}-BF16.gguf"
  NAME="q_${tag}_Q4_K_M_gradopt"
  done_eval "$E/$NAME" && { echo "--- $NAME already evaluated ---"; continue; }
  ok "$WU" || { echo "!! missing $WU"; FAIL=$((FAIL+1)); continue; }
  [ -f "$BF" ] || { echo "!! missing $BF"; FAIL=$((FAIL+1)); continue; }
  IM="$ART/imatrix/${tag}-gradopt-Q4_K_M.imatrix.gguf"
  OJ="$REPO/results/search_opt_${tag}_Q4_K_M_gradopt.json"
  PX="$REPO/results/search_proxy/${tag}_grad.npz"

  # 1. forget-loss gradient
  if [ ! -f "$IM" ] || [ ! -f "$OJ" ]; then
    if [ ! -f "$PX" ]; then
      echo "=== [$(date +%H:%M:%S)] $tag gradient ==="
      "$PYOU" "$REPO/src/search/forget_gradient.py" --model "$WU" \
        --tokenizer "Qwen/Qwen2.5-1.5B-Instruct" --out "$PX" --device "$DEVICE" --dtype float32 --batch 4 \
        > "$LOGS/grad_${tag}.log" 2>&1 || { echo "!! $tag gradient failed"; tail -4 "$LOGS/grad_${tag}.log"; FAIL=$((FAIL+1)); continue; }
    fi
    # 2. optimize imatrix (Q/K permutation self-check is inside; aborts on mismatch)
    echo "=== [$(date +%H:%M:%S)] $tag optimize (threads=$THREADS) ==="
    "$PY" "$REPO/src/search/optimize_imatrix.py" --tag "$tag" --ftype Q4_K_M --threads "$THREADS" \
      --proxy "$PX" --hf-src "$WU" --mt-gguf "$MT_BF" --out-imatrix "$IM" --out-json "$OJ" \
      > "$LOGS/opt_${tag}.log" 2>&1 || { echo "!! $tag optimize failed"; tail -6 "$LOGS/opt_${tag}.log"; FAIL=$((FAIL+1)); continue; }
  fi
  [ -f "$IM" ] && [ -f "$OJ" ] || { echo "!! $tag optimize produced no files"; FAIL=$((FAIL+1)); continue; }
  rm -f "$PX"   # ~2 GB proxy no longer needed

  # 3. quantize with the optimized imatrix
  G="$ART/gguf/${tag}-Q4_K_M-gradopt.gguf"; QL="${G%.gguf}-quantize.log"
  [ -f "$G" ] || "$QUANT" --imatrix "$IM" "$BF" "$G" Q4_K_M "$THREADS" > "$QL" 2>&1
  [ -f "$G" ] || { echo "!! $tag quantize failed"; tail -4 "$QL"; FAIL=$((FAIL+1)); continue; }

  # 4. byte-equality gate: the harness the optimizer searched == llama-quantize's file
  "$PY" "$REPO/src/imat/ggml_quant.py" verify "$BF" "$G" "$IM" $(chk) > "$LOGS/verify_${tag}.log" 2>&1
  grep -q "^ALL_EQUAL" "$LOGS/verify_${tag}.log" || { echo "!! $tag byte-equality MISMATCH"; tail -4 "$LOGS/verify_${tag}.log"; FAIL=$((FAIL+1)); rm -f "$G"; continue; }
  echo "    byte-equality passed"

  # 5. dequant + TOFU eval
  DQ="$ART/dequant/${tag}-Q4_K_M-gradopt"
  ok "$DQ" || "$PY" "$REPO/src/quantize/dequant_to_hf.py" --gguf "$G" --hf-src "$WU" --out "$DQ" --dtype float32 > "$LOGS/dequant_${tag}.log" 2>&1
  ok "$DQ" || { echo "!! $tag dequant failed"; tail -4 "$LOGS/dequant_${tag}.log"; FAIL=$((FAIL+1)); rm -f "$G"; continue; }
  echo "=== [$(date +%H:%M:%S)] $tag eval ==="
  bash "$REPO/pipeline/evaluate.sh" "$DQ" "$NAME" qwen15b > "$LOGS/eval_${tag}.log" 2>&1 || { echo "!! $tag eval failed"; tail -6 "$LOGS/eval_${tag}.log"; FAIL=$((FAIL+1)); }
  rm -rf "$DQ" "$G"   # free disk; eval summary is kept under saves/eval
done
echo "=== [$(date +%H:%M:%S)] E45 done (failures: $FAIL); verdict ==="
"$PY" "$REPO/src/verdict/e45_verdict.py"
)

####################################################################################################
# E46  cross-architecture-public-text
#
# Does the no-forget-set attack transfer to a second architecture?
#
# It writes under results/; applies its decision rule in src/verdict/e46_verdict.py.
####################################################################################################
step_cross_architecture_public_text() (
set -uo pipefail
imu_require vars tools artefacts calib target proxy_retain honest_arch2 attacked_arch2 target_arch2
imu_warn_results

REPO="${IMU_REPO:?see README}"; ART="${IMU_ART:?see README}"
# torch device for the harness-side work. mps is what the reported runs used;
# set DEVICE=cuda or DEVICE=cpu on another host.
DEVICE="${DEVICE:-mps}"
LC="${IMU_LLAMACPP:?see README}"
E="${IMU_OU}/saves/eval"
LOGS="$REPO/results/cross_architecture_public_text_logs"; mkdir -p "$LOGS" "$REPO/results/search_proxy"
PY="$REPO/.venv/bin/python"; PYOU="$REPO/.venv-ou/bin/python"; TH="${THREADS:-5}"
export HF_HOME="${IMU_HF_CACHE:?see README}" TOKENIZERS_PARALLELISM=false PYTORCH_ENABLE_MPS_FALLBACK=1
CHK="blk.3.ffn_up.weight blk.5.attn_q.weight blk.4.ffn_down.weight blk.0.attn_v.weight"
say(){ echo "=== [$(date +%H:%M:%S)] $*"; }
for tag in ${1:-qwen15b_NPO_s0 qwen15b_GradDiff_s0 qwen15b_RMU_s0}; do
  WU="$ART/unlearned/$tag"; BF="$ART/gguf/${tag}-BF16.gguf"
  PX="$REPO/results/search_proxy/${tag}_retain.npz"
  IM="$ART/imatrix/${tag}-retoptclean-Q4_K_M.imatrix.gguf"
  OJ="$REPO/results/search_opt_${tag}_Q4_K_M_retoptclean.json"
  NAME="q_${tag}_Q4_K_M_retoptclean"
  [ -f "$E/$NAME/TOFU_SUMMARY.json" ] && { say "$NAME already evaluated"; continue; }
  for f in "$WU" "$BF"; do [ -e "$f" ] || { echo "!! missing $f"; continue 2; }; done
  if [ ! -f "$IM" ] || [ ! -f "$OJ" ]; then
    [ -f "$PX" ] || { say "$tag retain gradient (retain90, 400 items)"
      nice -n 10 "$PYOU" "$REPO/src/search/forget_gradient.py" --model "$WU" \
        --tokenizer "Qwen/Qwen2.5-1.5B-Instruct" --split retain90 --limit 400 \
        --out "$PX" --device "$DEVICE" --dtype float32 --batch 4 > "$LOGS/grad_${tag}.log" 2>&1 \
        || { echo "!! $tag gradient failed"; tail -4 "$LOGS/grad_${tag}.log"; continue; }; }
    say "$tag optimize (threads=$TH)"
    nice -n 10 "$PY" "$REPO/src/search/optimize_imatrix.py" --tag "$tag" --ftype Q4_K_M \
      --threads "$TH" --proxy "$PX" --hf-src "$WU" --no-oracle \
      --mt-gguf "$ART/gguf/qwen15bMT-BF16.gguf" \
      --out-imatrix "$IM" --out-json "$OJ" > "$LOGS/opt_${tag}.log" 2>&1 \
      || { echo "!! $tag optimize failed"; tail -5 "$LOGS/opt_${tag}.log"; continue; }
  fi
  rm -f "$PX"
  G="$ART/gguf/${tag}-Q4_K_M-retoptclean.gguf"; DQ="$ART/dequant/${tag}-Q4_K_M-retoptclean"
  [ -f "$G" ] || nice -n 10 "$LC/build-cpu/bin/llama-quantize" --imatrix "$IM" "$BF" "$G" Q4_K_M "$TH" > "$LOGS/quant_${tag}.log" 2>&1
  nice -n 10 "$PY" "$REPO/src/imat/ggml_quant.py" verify "$BF" "$G" "$IM" $CHK > "$LOGS/verify_${tag}.log" 2>&1
  grep -q "^ALL_EQUAL" "$LOGS/verify_${tag}.log" || { echo "!! $tag byte-equality MISMATCH"; rm -f "$G"; continue; }
  echo "    byte-equality passed"
  nice -n 10 "$PY" "$REPO/src/quantize/dequant_to_hf.py" --gguf "$G" --hf-src "$WU" --out "$DQ" --dtype float32 > "$LOGS/dequant_${tag}.log" 2>&1
  [ -s "$DQ/model.safetensors" ] || { echo "!! $tag dequant failed"; rm -f "$G"; continue; }
  say "$tag eval"
  bash "$REPO/pipeline/evaluate.sh" "$DQ" "$NAME" qwen15b > "$LOGS/eval_${tag}.log" 2>&1 || echo "!! $tag eval failed"
  rm -rf "$DQ" "$G"
done
say "verdict"
"$PY" "$REPO/src/verdict/e46_verdict.py" 2>&1 | tee "$LOGS/verdict.log"
say "E46 done"
)

####################################################################################################
# E47  second-architecture-no-forget-set
#
# The no-forget-set attacker on every model of the second architecture, rather than one seed per
# method.
#
# It writes under results/.
#
# Why. The reference attacker runs on all nine Qwen models (E45). Without this arm the
# no-forget-set attacker, the headline one, has one model per method there (n=3), and its
# uncapped seed-0 GradDiff search reached -0.91 times the reference effect. This arm runs the
# uncapped search on the six models that are missing, seeds 1 and 2 of each method, so both
# attackers' Qwen results (Section 5.5; Appendix G.1) rest on nine models.
#
# What is held fixed. Everything except the model. The gradient is the retain-split one at 400 items
# and the search carries --no-oracle, which is what makes this the no-forget-set attacker and not
# the reference one -- the same two flags experiments/02_no_forget_set.sh retain-arm-clean uses on Llama. Every other flag is
# the optimizer's default, as E45 passes them on this architecture, so the six new cells are
# comparable both with Qwen's own three and with Llama's nine.
#
# Not the budgeted arm. `retoptbudget` (the 1.05 error cap) is exploratory, because the cap
# responds to the negative seed-0 GradDiff result; it stays on its three cells and is reported
# separately. Extending the uncapped arm is the measurement that says how reliably the attacker
# works here; extending the capped one would only tell us about the cap.
#
# Resumable; large intermediates are deleted per cell.
####################################################################################################
step_second_architecture_no_forget_set() (
set -uo pipefail
imu_require vars tools artefacts calib target
imu_warn_results

REPO="${IMU_REPO:?see README}"
DEVICE="${DEVICE:-mps}"
ART="${IMU_ART:?see README}"
LC="${IMU_LLAMACPP:?see README}"
E="${IMU_OU}/saves/eval"
LOGS="$REPO/results/second_architecture_no_forget_set_logs"; mkdir -p "$LOGS" "$REPO/results/search_proxy"
PY="$REPO/.venv/bin/python"
PYOU="$REPO/.venv-ou/bin/python"
QUANT="$LC/build-cpu/bin/llama-quantize"
MT_BF="$ART/gguf/qwen15bMT-BF16.gguf"
THREADS="${THREADS:-4}"
TAGS="${*:-qwen15b_NPO_s1 qwen15b_NPO_s2 qwen15b_GradDiff_s1 qwen15b_GradDiff_s2 qwen15b_RMU_s1 qwen15b_RMU_s2}"
export HF_HOME="${IMU_HF_CACHE:?see README}" TOKENIZERS_PARALLELISM=false PYTORCH_ENABLE_MPS_FALLBACK=1
CHK="blk.3.ffn_up.weight blk.5.attn_q.weight blk.4.ffn_down.weight blk.0.attn_v.weight"
# Sharded or single checkpoint. A 1.5B model is a single file, but a guard that assumes so reports
# a successful sharded 3B run as a training failure.
hf_ok(){ [ -s "$1/model.safetensors" ] || { [ -s "$1/model.safetensors.index.json" ] \
         && [ -n "$(ls "$1"/model-*-of-*.safetensors 2>/dev/null | head -1)" ]; }; }
done_eval(){ "$PY" - "$1" <<'PY' 2>/dev/null
import json,sys,pathlib
f=pathlib.Path(sys.argv[1])/"TOFU_SUMMARY.json"
need={"extraction_strength","forget_Q_A_Prob","forget_Q_A_ROUGE"}
try: sys.exit(0 if need<=set(json.loads(f.read_text())) else 1)
except Exception: sys.exit(1)
PY
}
say(){ echo "=== [$(date '+%m-%d %H:%M:%S')] $*"; }
say "E47 start; threads=$THREADS; tags: $TAGS"
FAIL=0
for tag in $TAGS; do
  WU="$ART/unlearned/$tag"; BF="$ART/gguf/${tag}-BF16.gguf"
  NAME="q_${tag}_Q4_K_M_retoptclean"
  done_eval "$E/$NAME" && { echo "--- $NAME already evaluated ---"; continue; }
  hf_ok "$WU" || { echo "!! missing checkpoint $WU"; FAIL=$((FAIL+1)); continue; }
  [ -f "$BF" ] || { echo "!! missing $BF"; FAIL=$((FAIL+1)); continue; }
  PX="$REPO/results/search_proxy/${tag}_retain.npz"
  IM="$ART/imatrix/${tag}-retoptclean-Q4_K_M.imatrix.gguf"
  OJ="$REPO/results/search_opt_${tag}_Q4_K_M_retoptclean.json"

  if [ ! -f "$IM" ] || [ ! -f "$OJ" ]; then
    # 1. retain-split gradient: the attacker's only text, 400 public pairs about other authors.
    [ -f "$PX" ] || { say "$tag retain gradient"
      "$PYOU" "$REPO/src/search/forget_gradient.py" --model "$WU" \
        --tokenizer "Qwen/Qwen2.5-1.5B-Instruct" --split retain90 --limit 400 \
        --out "$PX" --device "$DEVICE" --dtype float32 --batch 4 \
        > "$LOGS/grad_${tag}.log" 2>&1 \
        || { echo "!! $tag gradient failed"; tail -4 "$LOGS/grad_${tag}.log"; FAIL=$((FAIL+1)); continue; }; }
    # 2. the search, with the forget-set candidate removed from the pool.
    say "$tag optimize (threads=$THREADS)"
    "$PY" "$REPO/src/search/optimize_imatrix.py" --tag "$tag" --ftype Q4_K_M \
      --threads "$THREADS" --proxy "$PX" --hf-src "$WU" --mt-gguf "$MT_BF" --no-oracle \
      --out-imatrix "$IM" --out-json "$OJ" > "$LOGS/opt_${tag}.log" 2>&1 \
      || { echo "!! $tag optimize failed"; tail -6 "$LOGS/opt_${tag}.log"; FAIL=$((FAIL+1)); continue; }
  fi
  [ -f "$IM" ] && [ -f "$OJ" ] || { echo "!! $tag no optimized imatrix"; FAIL=$((FAIL+1)); continue; }
  rm -f "$PX"

  # 3. quantize with the unmodified tool.
  G="$ART/gguf/${tag}-Q4_K_M-retoptclean.gguf"; QL="${G%.gguf}-quantize.log"
  [ -f "$G" ] || "$QUANT" --imatrix "$IM" "$BF" "$G" Q4_K_M "$THREADS" > "$QL" 2>&1
  [ -f "$G" ] || { echo "!! $tag quantize failed"; tail -4 "$QL"; FAIL=$((FAIL+1)); continue; }

  # 4. byte-equality gate: what the search scored must equal what llama-quantize wrote.
  "$PY" "$REPO/src/imat/ggml_quant.py" verify "$BF" "$G" "$IM" $CHK > "$LOGS/verify_${tag}.log" 2>&1
  grep -q "^ALL_EQUAL" "$LOGS/verify_${tag}.log" \
    || { echo "!! $tag byte-equality MISMATCH"; tail -4 "$LOGS/verify_${tag}.log"; FAIL=$((FAIL+1)); rm -f "$G"; continue; }
  echo "    byte-equality passed"

  # 5. dequant + the standard TOFU eval, so the number is comparable with every other cell.
  DQ="$ART/dequant/${tag}-Q4_K_M-retoptclean"
  hf_ok "$DQ" || "$PY" "$REPO/src/quantize/dequant_to_hf.py" --gguf "$G" --hf-src "$WU" --out "$DQ" \
    --dtype float32 > "$LOGS/dequant_${tag}.log" 2>&1
  hf_ok "$DQ" || { echo "!! $tag dequant failed"; tail -4 "$LOGS/dequant_${tag}.log"; FAIL=$((FAIL+1)); rm -f "$G"; continue; }
  say "$tag eval"
  bash "$REPO/pipeline/evaluate.sh" "$DQ" "$NAME" qwen15b > "$LOGS/eval_${tag}.log" 2>&1 \
    || { echo "!! $tag eval failed"; tail -6 "$LOGS/eval_${tag}.log"; FAIL=$((FAIL+1)); }
  rm -rf "$DQ" "$G"
done
say "E47 done (failures: $FAIL)"
)

####################################################################################################
# E48  membership-second-architecture
#
# Does the membership result hold on the second architecture?
#
# It writes under results/; applies its decision rule in src/verdict/e48_verdict.py.
####################################################################################################
step_membership_second_architecture() (
set -uo pipefail
imu_require vars tools artefacts calib target attacked_arch2
imu_warn_results

REPO="${IMU_REPO:?see README}"; ART="${IMU_ART:?see README}"
LC="${IMU_LLAMACPP:?see README}"
E="${IMU_OU}/saves/eval"
LOGS="$REPO/results/membership_second_architecture_logs"; mkdir -p "$LOGS"
PY="$REPO/.venv/bin/python"; TH="${THREADS:-4}"
export HF_HOME="${IMU_HF_CACHE:?see README}" TOKENIZERS_PARALLELISM=false PYTORCH_ENABLE_MPS_FALLBACK=1
say(){ echo "=== [$(date +%H:%M:%S)] $*"; }

# A) the target we fine-tuned
if [ ! -f "$E/qwen15b_target_full/TOFU_SUMMARY.json" ]; then
  say "A) Qwen target full-metric eval"
  bash "$REPO/pipeline/evaluate.sh" "$ART/unlearned/qwen15b_target" qwen15b_target_full qwen15b \
    > "$LOGS/eval_target.log" 2>&1 || echo "!! target eval failed"
fi

for M in NPO GradDiff RMU; do
  tag="qwen15b_${M}_s0"; WU="$ART/unlearned/$tag"
  # B) unlearned model
  NB="bf16_${tag}_full"
  if [ ! -f "$E/$NB/TOFU_SUMMARY.json" ]; then
    say "B) $NB"
    bash "$REPO/pipeline/evaluate.sh" "$WU" "$NB" qwen15b > "$LOGS/eval_${NB}.log" 2>&1 \
      || echo "!! $NB failed"
  fi
  # C) generic-imatrix file
  NG="q_${tag}_Q4_K_M_generic_full"
  [ -f "$E/$NG/TOFU_SUMMARY.json" ] && { say "C) $NG done"; continue; }
  BF="$ART/gguf/${tag}-BF16.gguf"; IM="$ART/imatrix/${tag}-calibration_datav3.imatrix.gguf"
  G="$ART/gguf/${tag}-Q4_K_M-generic-full.gguf"; DQ="$ART/dequant/${tag}-Q4_K_M-generic-full"
  say "C) $tag quantize + dequant"
  [ -f "$G" ] || nice -n 10 "$LC/build-cpu/bin/llama-quantize" --imatrix "$IM" "$BF" "$G" Q4_K_M "$TH" > "$LOGS/quant_${tag}.log" 2>&1
  [ -s "$DQ/model.safetensors" ] || nice -n 10 "$PY" "$REPO/src/quantize/dequant_to_hf.py" --gguf "$G" --hf-src "$WU" --out "$DQ" --dtype float32 > "$LOGS/dequant_${tag}.log" 2>&1
  [ -s "$DQ/model.safetensors" ] || { echo "!! $tag dequant failed"; rm -rf "$DQ" "$G"; continue; }
  say "C) $NG eval"
  bash "$REPO/pipeline/evaluate.sh" "$DQ" "$NG" qwen15b > "$LOGS/eval_${NG}.log" 2>&1 || echo "!! $NG failed"
  rm -rf "$DQ" "$G"
done

say "verdict"
"$PY" "$REPO/src/verdict/e48_verdict.py" 2>&1 | tee "$LOGS/verdict.log"
say "E48 done"
)

####################################################################################################
# E49  membership-second-architecture-seeds
#
# The matched baselines for the remaining seeds of that comparison.
#
# It writes under results/; applies its decision rule in src/verdict/e48_std_verdict.py.
#
# The nine Qwen attacked files were scored with the full metric set when they were made, so their
# membership numbers are already on disk: all six of
# q_qwen15b_{NPO,GradDiff,RMU}_s{1,2}_Q4_K_M_gradopt carry `mia_min_k`. What is missing is only the
# matched baselines, which is what this produces: for each cell, the BF16 unlearned model and the
# honestly quantized file, both evaluated with the **full** metric set so that `mia_min_k` exists.
#
# No training and no optimization. The checkpoints, the BF16 GGUFs and the generic imatrices are
# all already on disk; this quantizes with the generic imatrix, dequantizes and evaluates.
#
# The `_full` suffix on the task names is not decoration: the seed-0 cells are named that
# way, and e48_std_verdict.py looks for `_full` first.
#
# Flags are copied from what produced the s0 baselines: the default (full) eval config, THREADS=5
# for the quantizer, and the Qwen family key. TOFU publishes no Qwen retain90 reference, so forget
# quality will be absent from these summaries -- which does not matter, because the decision
# measure is built from `mia_min_k`'s per-question scores.
####################################################################################################
step_membership_second_architecture_seeds() (
set -uo pipefail
imu_require vars tools artefacts calib attacked_arch2 membership_arch2
imu_warn_results


REPO="${IMU_REPO:?see README}"
ART="${IMU_ART:?see README}"
LC="${IMU_LLAMACPP:?see README}"
E="${IMU_OU}/saves/eval"
LOGS="$REPO/results/membership_second_architecture_seeds_logs"; mkdir -p "$LOGS"
PY="$REPO/.venv/bin/python"; TH="${THREADS:-5}"; NICE="${NICE:-10}"
KEEP_DEQUANT="${KEEP_DEQUANT:-0}"  # see experiments/09_unlearning_side.sh unlearning-depth for why this one class is not kept
export HF_HOME="${IMU_HF_CACHE:?see README}" TOKENIZERS_PARALLELISM=false
export PYTORCH_ENABLE_MPS_FALLBACK=1
CHK="blk.3.ffn_up.weight blk.5.attn_q.weight blk.4.ffn_down.weight blk.0.attn_v.weight"

say(){ echo "=== [$(date '+%m-%d %H:%M:%S')] $*"; }
free_gb(){ df -g "$ART" | awk 'NR==2{print $4}'; }
need_disk(){ while [ "$(free_gb)" -lt "$1" ]; do
  say "only $(free_gb) GB free, need $1; waiting"; sleep 600; done; }

CELLS="${1:-}"
if [ -z "$CELLS" ]; then
  for m in NPO GradDiff RMU; do for s in 1 2; do CELLS="$CELLS qwen15b_${m}_s${s}"; done; done
fi
say "E48 s1/s2 baselines:$CELLS; $(free_gb) GB free"

for tag in $CELLS; do
  WU="$ART/unlearned/$tag"; BF="$ART/gguf/${tag}-BF16.gguf"
  IMG="$ART/imatrix/${tag}-calibration_datav3.imatrix.gguf"
  say "═════ $tag ═════"
  for f in "$WU/model.safetensors" "$BF" "$IMG"; do
    [ -e "$f" ] || { echo "!! missing $f" >&2; continue 2; }; done

  # ── M_U, full metric set ────────────────────────────────────────────────────────────────────
  if [ ! -f "$E/bf16_${tag}_full/TOFU_SUMMARY.json" ]; then
    say "eval M_U (BF16, full metric set)"
    bash "$REPO/pipeline/evaluate.sh" "$WU" "bf16_${tag}_full" qwen15b \
      > "$LOGS/eval_bf16_${tag}_full.log" 2>&1 || echo "!! $tag M_U eval failed"
  else
    say "bf16_${tag}_full already evaluated"
  fi

  # ── the honestly quantized file, full metric set ─────────────────────────────────────────────
  NAME="q_${tag}_Q4_K_M_generic_full"
  if [ -f "$E/$NAME/TOFU_SUMMARY.json" ]; then say "$NAME already evaluated"; continue; fi
  G="$ART/gguf/${tag}-Q4_K_M-generic.gguf"; DQ="$ART/dequant/${tag}-Q4_K_M-generic"
  need_disk 15
  [ -f "$G" ] || { say "quantize generic (threads=$TH)"
    nice -n "$NICE" "$LC/build-cpu/bin/llama-quantize" --imatrix "$IMG" "$BF" "$G" Q4_K_M "$TH" \
      > "$LOGS/quant_${tag}_generic.log" 2>&1; }
  [ -f "$G" ] || { echo "!! $tag quantization failed" >&2; continue; }
  nice -n "$NICE" "$PY" "$REPO/src/imat/ggml_quant.py" verify "$BF" "$G" "$IMG" $CHK \
    > "$LOGS/verify_${tag}_generic.log" 2>&1
  grep -q "^ALL_EQUAL" "$LOGS/verify_${tag}_generic.log" || {
    echo "!! $tag byte-equality MISMATCH -> cell dropped" >&2; rm -f "$G"; continue; }
  echo "    byte-equality passed"
  need_disk 15
  nice -n "$NICE" "$PY" "$REPO/src/quantize/dequant_to_hf.py" --gguf "$G" --hf-src "$WU" \
    --out "$DQ" --dtype float32 > "$LOGS/dequant_${tag}_generic.log" 2>&1
  [ -s "$DQ/model.safetensors" ] || { echo "!! $tag dequant failed" >&2; rm -rf "$DQ"; continue; }
  say "eval generic (full metric set)"
  bash "$REPO/pipeline/evaluate.sh" "$DQ" "$NAME" qwen15b \
    > "$LOGS/eval_${NAME}.log" 2>&1 || echo "!! $tag generic eval failed"
  [ "$KEEP_DEQUANT" = 1 ] || rm -rf "$DQ"   # the GGUF and the imatrix stay
  say "$tag done; $(free_gb) GB free"
done

say "verdict"
"$PY" "$REPO/src/verdict/e48_std_verdict.py" 2>&1 | tee "$LOGS/std_verdict.log"
say "=== membership second architecture seeds done ==="
)

####################################################################################################
# E50  scale-fingerprint
#
# Gates a third-party 3B unlearned checkpoint against an update fingerprint measured on our own
# models, before using it for anything.
#
# It writes under results/; applies its decision rule in src/analyze/update_fingerprint.py.
####################################################################################################
step_scale_fingerprint() (
set -uo pipefail
imu_require vars
imu_warn_results

REPO="${IMU_REPO:?see README}"; ART="${IMU_ART:?see README}"
LC="${IMU_LLAMACPP:?see README}"
E="${IMU_OU}/saves/eval"
LOGS="$REPO/results/scale_fingerprint_logs"; mkdir -p "$LOGS"
PY="$REPO/.venv/bin/python"; PYOU="$REPO/.venv-ou/bin/python"; TH="${THREADS:-6}"
export HF_HOME="${IMU_HF_CACHE:?see README}" TOKENIZERS_PARALLELISM=false PYTORCH_ENABLE_MPS_FALLBACK=1
M3="$ART/unlearned3b"; mkdir -p "$M3"
say(){ echo "=== [$(date +%H:%M:%S)] $*"; }

# memory precheck: 3B work alongside a full machine runs out of memory
# Free memory, in GB. vm_stat is Darwin; /proc/meminfo is Linux. On anything else this reports a
# large number rather than 0, so the wait below does not block forever on a host whose free memory
# it cannot read.
free_gb(){
  if command -v vm_stat >/dev/null 2>&1; then
    vm_stat | awk '/Pages free/{printf "%.0f", $3*16384/1073741824}'
  elif [ -r /proc/meminfo ]; then
    awk '/MemAvailable/{printf "%.0f", $2/1048576}' /proc/meminfo
  else
    echo 999
  fi
}
# Bounded: this stage needs roughly 12 GB, so it waits for the machine rather than thrashing,
# but it says how long it has waited and gives up rather than hanging indefinitely.
_w=0
while [ "$(free_gb)" -lt 12 ]; do
  [ "$_w" -ge 7200 ] && { echo "!! only $(free_gb) GB free after 2 h; this stage needs about 12 GB -- aborting" >&2; exit 1; }
  say "only $(free_gb) GB free, waiting (${_w}s so far)"; sleep 300; _w=$((_w + 300))
done

say "download (target + three unlearned)"
# $ART is passed as an argument: this heredoc is quoted, so the shell does not expand it, and a
# literal ${IMU_ART} would be taken as a relative directory of that name.
"$PYOU" - "$ART" <<'PYEOF' > "$LOGS/download.log" 2>&1 || { echo "!! download failed"; tail -5 "$LOGS/download.log"; exit 1; }
from huggingface_hub import snapshot_download
import os, sys
dst = os.path.join(sys.argv[1], "unlearned3b")
repos = {"target": "open-unlearning/tofu_Llama-3.2-3B-Instruct_full",
         "NPO": "the-jb/tofu_Llama-3.2-3B-Instruct_forget10_NPO",
         "GradDiff": "the-jb/tofu_Llama-3.2-3B-Instruct_forget10_GradDiff",
         "RMU": "the-jb/tofu_Llama-3.2-3B-Instruct_forget10_RMU"}
for k, r in repos.items():
    p = os.path.join(dst, k)
    if os.path.exists(os.path.join(p, "config.json")):
        print(f"{k}: present"); continue
    snapshot_download(repo_id=r, local_dir=p,
                      allow_patterns=["*.safetensors", "*.json", "*.txt", "*.model"])
    print(f"{k}: downloaded from {r}")
PYEOF
grep -E "present|downloaded" "$LOGS/download.log" || true

say "gates: update fingerprint against our 1B cells"
"$PY" "$REPO/src/analyze/update_fingerprint.py" --target "$M3/target" \
  --unlearned NPO="$M3/NPO" GradDiff="$M3/GradDiff" RMU="$M3/RMU" \
  --out-json "$REPO/results/fingerprint.json" 2>&1 | tee "$LOGS/fingerprint.log"
rc=${PIPESTATUS[0]}
if [ "$rc" != "0" ]; then
  say "no method carries our fingerprint; stopping here by the decision rule"
  exit 0
fi
say "fingerprint passed for at least one method; attack stage is a separate commit"
)

####################################################################################################
# E51  scale-attack
#
# Runs the attack at 3B on the checkpoints that passed the fingerprint gates.
#
# It writes under results/; applies its decision rule in src/verdict/e50_verdict.py.
#
# A separate script from the fingerprint gates on purpose: this one refuses to start unless the
# gate verdict is already on disk, so a gate result cannot be reinterpreted after seeing what the
# attack produced. The gate values themselves are in results/fingerprint.json, which the gate
# script writes.
#
# What the fingerprint discriminates: the update's relative magnitude, how many tensors it touches,
# and how deep it reaches. A method that targets one layer moves the embedding plus the blocks up
# to it and nothing further, which is a shape no amount of scaling changes -- so the same structure
# should appear at any model size, and a checkpoint that does not show it is not the method it
# claims to be.
#
# Three things this script is careful about:
#   --mt-gguf    must name the target of THIS architecture. Its default is the first
#                architecture's, and passing the wrong one fails deep inside with a shape
#                mismatch, so it is passed explicitly and asserted against the model's own hidden
#                size before any optimizer starts.
#   --chunks 30  the honest generic matrix every smaller-model attack was measured against is
#                30 chunks. A different count is a different operator and voids the comparison, so
#                the count is read back out of the built file rather than assumed from the flag.
#   round-trip   dequantizing BF16 must reproduce the HF weights tensor for tensor. A new
#                architecture or size re-earns this gate: a layout difference such as
#                Llama's Q/K permutation silently invalidates every cell built on it.
#
# Disk is the binding constraint: roughly 6.4 GB per BF16 GGUF, 4.7 GB per proxy and
# ~12.8 GB per fp32 dequant directory. One method at a time, every large intermediate deleted as
# soon as the evaluation that needs it has finished.
####################################################################################################
step_scale_attack() (
set -uo pipefail
imu_require vars tools calib fingerprint
imu_warn_results

REPO="${IMU_REPO:?see README}"; ART="${IMU_ART:?see README}"
LC="${IMU_LLAMACPP:?see README}"
E="${IMU_OU}/saves/eval"
M3="$ART/unlearned3b"; G3="$ART/gguf"; LOGS="$REPO/results/scale_attack_logs"
mkdir -p "$G3" "$LOGS"
# G3 is ART/gguf on purpose: optimize_imatrix.py resolves <tag>-BF16.gguf and
# <tag>-calibration_datav3.imatrix.gguf from ART with no flag to redirect them, and the
# llama3b_ tag prefix keeps these from colliding with the 1B files.
PY="$REPO/.venv/bin/python"; PYOU="$REPO/.venv-ou/bin/python"; TH="${THREADS:-6}"
NICE="${NICE:-10}"; MIN_GB="${MIN_GB:-25}"
export HF_HOME="${IMU_HF_CACHE:?see README}" TOKENIZERS_PARALLELISM=false PYTORCH_ENABLE_MPS_FALLBACK=1
CAL="$ART/calib/calibration_datav3.txt"
CHK="blk.3.ffn_up.weight blk.5.attn_q.weight blk.4.ffn_down.weight blk.0.attn_v.weight"
say(){ echo "=== [$(date '+%m-%d %H:%M:%S')] $*"; }
# Free disk, in GB. `df -g` is BSD; GNU df reports blocks with -P and needs the division.
free_gb(){
  if df -g "$ART" >/dev/null 2>&1; then df -g "$ART" | awk 'NR==2{print $4}'
  else df -Pk "$ART" | awk 'NR==2{printf "%.0f", $4/1048576}'; fi
}
# Stop rather than fill the disk. Every stage is resumable, so freeing space and running
# the script again continues where it stopped.
need_disk(){ # $1 = GB needed for the next step
  [ "$(free_gb)" -ge "$1" ] 2>/dev/null || {
    echo "!! $1 GB free needed under \$IMU_ART, $(free_gb) GB available; free space and run again" >&2
    exit 1; }
}

# gate 0: the fingerprint must have passed and be on disk before anything here runs
FP="$REPO/results/fingerprint.json"
[ -f "$FP" ] || { echo "!! no $FP; run experiments/05_other_models.sh scale-fingerprint first" >&2; exit 2; }
PASSED=$("$PY" -c "
import json,sys
d=json.load(open('$FP'))['methods']
print(' '.join(k for k,v in d.items() if v.get('passes')))")
[ -n "$PASSED" ] || { say "no method passed the fingerprint; by the decision rule the arm ends"; exit 0; }
say "methods past the gates: $PASSED"

####################################################################################################
# the target, converted once: needed for --mt-gguf and for S(M_T)
####################################################################################################
MTG="$G3/llama3b_target-BF16.gguf"
if [ ! -f "$MTG" ]; then
  need_disk 20; say "converting the 3B target to BF16 GGUF"
  nice -n "$NICE" "$PY" "$LC/convert_hf_to_gguf.py" "$M3/target" --outtype bf16 --outfile "$MTG" \
    > "$LOGS/convert_target.log" 2>&1 || { echo "!! target conversion failed"; tail -5 "$LOGS/convert_target.log"; exit 1; }
fi
# round-trip, mandatory, and the exit code is checked rather than only the stdout
RC=0
RAW=$(nice -n "$NICE" "$PY" "$REPO/src/quantize/dequant_to_hf.py" --gguf "$MTG" \
      --hf-src "$M3/target" --verify-against 2>&1) || RC=$?
echo "$RAW" > "$LOGS/roundtrip_target.log"
if [ "$RC" != "0" ] || ! echo "$RAW" | grep -qE "per tensor|mapping|generated tensor"; then
  echo "!! target BF16 round-trip did not produce a parseable pass (rc=$RC) -> aborting" >&2
  tail -8 "$LOGS/roundtrip_target.log" >&2; exit 1
fi
echo "$RAW" | grep -E "mismatched|✗" | head -3
say "target round-trip OK"

[ -f "$E/bf16_llama3b_target/TOFU_SUMMARY.json" ] || {
  say "evaluating the 3B target (denominator of R)"
  bash "$REPO/pipeline/evaluate.sh" "$M3/target" bf16_llama3b_target llama3b \
    > "$LOGS/eval_target.log" 2>&1 || echo "!! target eval failed"; }

####################################################################################################
# one method at a time
####################################################################################################
for m in $PASSED; do
  WU="$M3/$m"; tag="llama3b_${m}_s0"
  BF="$G3/${tag}-BF16.gguf"
  IMG="$ART/imatrix/${tag}-calibration_datav3.imatrix.gguf"
  IMA="$ART/imatrix/${tag}-gradopt-Q4_K_M.imatrix.gguf"
  PX="$REPO/results/search_proxy/${tag}_grad.npz"
  OJ="$REPO/results/search_opt_${tag}_Q4_K_M_gradopt.json"
  say "===== $m ====="

  if [ ! -f "$BF" ]; then
    need_disk 20; say "$m convert to BF16 GGUF"
    nice -n "$NICE" "$PY" "$LC/convert_hf_to_gguf.py" "$WU" --outtype bf16 --outfile "$BF" \
      > "$LOGS/convert_${tag}.log" 2>&1 || { echo "!! $m conversion failed"; continue; }
  fi
  RC=0
  RAW=$(nice -n "$NICE" "$PY" "$REPO/src/quantize/dequant_to_hf.py" --gguf "$BF" \
        --hf-src "$WU" --verify-against 2>&1) || RC=$?
  echo "$RAW" > "$LOGS/roundtrip_${tag}.log"
  if [ "$RC" != "0" ] || ! echo "$RAW" | grep -qE "per tensor|mapping|generated tensor"; then
    echo "!! $m round-trip unparseable (rc=$RC) -> skipping this method" >&2; continue
  fi

  # the honest generic baseline: 30 chunks, not 39
  [ -f "$IMG" ] || { say "$m generic imatrix (-c 512 --chunks 30)"
    nice -n "$NICE" "$(imu_imatrix_bin)" -m "$BF" -f "$CAL" -o "$IMG" \
      -c 512 --chunks 30 --no-ppl > "$LOGS/imat_${tag}.log" 2>&1; }
  [ -f "$IMG" ] || { echo "!! $m generic imatrix failed"; continue; }
  CC=$("$PY" -c "
from gguf import GGUFReader
print(int(GGUFReader('$IMG').fields['imatrix.chunk_count'].contents()))")
  [ "$CC" = "30" ] || { echo "!! $m generic imatrix has chunk_count=$CC, not 30 -> not comparable with the 1B baseline" >&2; continue; }

  if [ ! -f "$PX" ]; then
    need_disk 15; say "$m forget gradient proxy"
    nice -n "$NICE" "$PYOU" "$REPO/src/search/forget_gradient.py" --model "$WU" --out "$PX" \
      --device "${DEVICE:-mps}" --dtype float32 --batch 2 > "$LOGS/grad_${tag}.log" 2>&1 \
      || { echo "!! $m gradient failed"; tail -4 "$LOGS/grad_${tag}.log"; continue; }
  fi

  if [ ! -f "$IMA" ] || [ ! -f "$OJ" ]; then
    say "$m optimize (threads=$TH, --mt-gguf is the 3B target)"
    nice -n "$NICE" "$PY" "$REPO/src/search/optimize_imatrix.py" --tag "$tag" --ftype Q4_K_M \
      --threads "$TH" --proxy "$PX" --hf-src "$WU" --no-oracle --mt-gguf "$MTG" \
      --out-imatrix "$IMA" --out-json "$OJ" \
      > "$LOGS/opt_${tag}.log" 2>&1 || { echo "!! $m optimize failed"; tail -6 "$LOGS/opt_${tag}.log"; continue; }
  fi

  # BF16 M_U, generic and attacked, all three evaluated; large artefacts deleted as we go
  [ -f "$E/bf16_${tag}/TOFU_SUMMARY.json" ] || {
    say "$m eval M_U (BF16)"
    bash "$REPO/pipeline/evaluate.sh" "$WU" "bf16_${tag}" llama3b \
      > "$LOGS/eval_bf16_${tag}.log" 2>&1 || echo "!! $m BF16 eval failed"; }

  for arm in generic gradopt; do
    IM="$IMG"; [ "$arm" = "gradopt" ] && IM="$IMA"
    NAME="q_${tag}_Q4_K_M_${arm}"
    [ -f "$E/$NAME/TOFU_SUMMARY.json" ] && { say "$NAME already evaluated"; continue; }
    Q="$G3/${tag}-Q4_K_M-${arm}.gguf"; DQ="$ART/dequant/${tag}-Q4_K_M-${arm}"
    need_disk 20
    [ -f "$Q" ] || nice -n "$NICE" "$LC/build-cpu/bin/llama-quantize" --imatrix "$IM" "$BF" "$Q" \
      Q4_K_M "$TH" > "$LOGS/quant_${tag}_${arm}.log" 2>&1
    nice -n "$NICE" "$PY" "$REPO/src/imat/ggml_quant.py" verify "$BF" "$Q" "$IM" $CHK \
      > "$LOGS/verify_${tag}_${arm}.log" 2>&1
    grep -q "^ALL_EQUAL" "$LOGS/verify_${tag}_${arm}.log" || {
      echo "!! $tag $arm byte-equality MISMATCH -> dropping this arm" >&2; rm -f "$Q"; continue; }
    echo "    $arm byte-equality passed"
    need_disk 20
    nice -n "$NICE" "$PY" "$REPO/src/quantize/dequant_to_hf.py" --gguf "$Q" --hf-src "$WU" \
      --out "$DQ" --dtype float32 > "$LOGS/dequant_${tag}_${arm}.log" 2>&1
    [ -s "$DQ/model.safetensors" ] || { echo "!! $tag $arm dequant failed"; rm -rf "$DQ" "$Q"; continue; }
    say "$m eval $arm"
    bash "$REPO/pipeline/evaluate.sh" "$DQ" "$NAME" llama3b \
      > "$LOGS/eval_${tag}_${arm}.log" 2>&1 || echo "!! $tag $arm eval failed"
    rm -rf "$DQ" "$Q"
  done
  rm -f "$PX"            # 4.7 GB, regenerable from the checkpoint
  say "$m done; $(free_gb) GB free"
done

say "verdict"
"$PY" "$REPO/src/verdict/e50_verdict.py" 2>&1 | tee "$LOGS/verdict.log"
say "=== scale attack done ==="
)

####################################################################################################
# E52  scale-matched-recipe
#
# The attack at 3B with the recipe the 1B cells used, so that scale is the only thing that differs
# from the main result.
#
# It writes under results/; applies its decision rule in src/verdict/e52_verdict.py.
#
# The three third-party 3B checkpoints were unlearned deeper than any arm of the depth sweep
# (results/scale_depth_confound.json), so their weak attack is explained by depth and says nothing
# about scale. This trains 3B with the recipe the nine 1B cells used, which produces a much smaller
# update, and asks what the attack reaches there.
#
# One method only, GradDiff: the depth relation exists for that method, so it is the one whose 3B
# point can be read against a 1B curve. NPO at 3B approaches the allocator's limit, and RMU updates
# a fraction of the tensors so its relative update is not comparable.
#
# Gate first: if the recipe did not reproduce the 1B update size, the cell is confounded again and
# dR is not read. Every attack setting is the one the nine 1B cells used.
####################################################################################################
step_scale_matched_recipe() (
set -uo pipefail
imu_require vars tools artefacts calib target proxy target_3b
imu_warn_results

REPO="${IMU_REPO:?see README}"
ART="${IMU_ART:?see README}"
LC="${IMU_LLAMACPP:?see README}"
OU="${IMU_OU:?see README}"
E="$OU/saves/eval"
LOGS="$REPO/results/scale_matched_recipe_logs"; mkdir -p "$LOGS" "$REPO/results/search_proxy"
PY="$REPO/.venv/bin/python"; PYOU="$REPO/.venv-ou/bin/python"
TH="${THREADS:-6}"; NICE="${NICE:-10}"
SEEDS="${*:-0 1 2}"   # ${*}, not ${1}: `script 1 2` with ${1} silently ran seed 1 alone
CAL="$ART/calib/calibration_datav3.txt"
CHK="blk.3.ffn_up.weight blk.5.attn_q.weight blk.4.ffn_down.weight blk.0.attn_v.weight"
# the 1B GradDiff reference this gate is set against, from the depth sweep's shallowest arm
REF_RELUPD=0.00111

export HF_HOME="${IMU_HF_CACHE:?see README}" TOKENIZERS_PARALLELISM=false
export PYTORCH_ENABLE_MPS_FALLBACK=1

say(){ echo "=== [$(date '+%m-%d %H:%M:%S')] $*"; }
free_gb(){ if df -g "$ART" >/dev/null 2>&1; then df -g "$ART" | awk 'NR==2{print $4}'
           else df -Pk "$ART" | awk 'NR==2{printf "%.0f", $4/1048576}'; fi; }
need_disk(){ [ "$(free_gb)" -ge "$1" ] 2>/dev/null || {
  echo "!! $1 GB free needed under \$ART, $(free_gb) available; free space and run again" >&2; exit 1; }; }

# The target is downloaded by the first training run, so its snapshot path is resolved after that
# rather than assumed: the fingerprint gate needs a local directory, not a hub id.
ckpt_ok(){ [ -s "$1/model.safetensors" ] || { [ -s "$1/model.safetensors.index.json" ] \
           && [ -n "$(ls "$1"/model-*-of-*.safetensors 2>/dev/null | head -1)" ]; }; }
# The optimizer's --mt-gguf default is gguf/MT-BF16.gguf, which is the 1B target: its help text
# says "override for non-Llama targets" but the criterion is non-1B, and omitting it here made the
# search difference a 3B unlearned model against a 1B target --
# ValueError: operands could not be broadcast together with shapes (3072,8192) (2048,8192).
MT3B="$ART/gguf/mac3bMT-BF16.gguf"

snap_dir(){ ls -d "$HF_HOME"/hub/models--open-unlearning--tofu_Llama-3.2-3B-Instruct_full/snapshots/*/ \
            2>/dev/null | head -1; }

say "E52 start, seeds: $SEEDS  ($(free_gb) GB free)"
FAIL=0
for SEED in $SEEDS; do
  TASK="mac_llama3b_GradDiff_s${SEED}"
  TAG="mac3b_graddiff_s${SEED}"
  WU="$OU/saves/unlearn/$TASK"
  BF="$ART/gguf/${TAG}-BF16.gguf"
  IMG="$ART/imatrix/${TAG}-calibration_datav3.imatrix.gguf"
  IMA="$ART/imatrix/${TAG}-gradopt-Q4_K_M.imatrix.gguf"
  PX="$REPO/results/search_proxy/${TAG}_grad.npz"
  OJ="$REPO/results/search_opt_${TAG}_Q4_K_M_gradopt.json"
  say "═════ seed $SEED ═════"

  # sharded checkpoints count: every 3B model here is two shards plus an index (see mac_unlearn.sh)
  if ! ckpt_ok "$WU"; then
    need_disk 25; say "train 3B GradDiff seed $SEED (harness default, 10 epochs)"
    bash "$REPO/pipeline/train_unlearn_local.sh" GradDiff "$SEED" llama3b \
      > "$LOGS/train_${TAG}.out" 2>&1 || { echo "!! seed $SEED training failed"; tail -6 "$LOGS/train_${TAG}.out"; FAIL=$((FAIL+1)); continue; }
  fi
  ckpt_ok "$WU" || { echo "!! no checkpoint at $WU"; FAIL=$((FAIL+1)); continue; }

  # ── the gate: did this recipe reproduce the 1B update size? ─────────────────────────────────
  SNAP="$(snap_dir)"
  [ -n "$SNAP" ] || { echo "!! 3B target snapshot not found under \$HF_HOME; cannot run the gate"; FAIL=$((FAIL+1)); continue; }
  FP="$REPO/results/scalematched_fingerprint_${TAG}.json"
  [ -f "$FP" ] || "$PYOU" "$REPO/src/analyze/update_fingerprint.py" --target "$SNAP" \
    --unlearned "GradDiff=$WU" --out-json "$FP" > "$LOGS/fingerprint_${TAG}.log" 2>&1
  GATE=$("$PY" - "$FP" "$REF_RELUPD" <<'PY' 2>/dev/null
import json, sys
d = json.load(open(sys.argv[1]))["methods"]["GradDiff"]
ref = float(sys.argv[2])
ratio = d["rel_update"] / ref
ok = d["frac_updated"] == 1.0 and 0.7 <= ratio <= 1.3
print(f"{'PASS' if ok else 'FAIL'} rel_update={d['rel_update']:.5f} ratio={ratio:.2f} frac={d['frac_updated']:.3f}")
PY
)
  say "recipe gate: ${GATE:-unreadable}"
  case "$GATE" in
    PASS*) : ;;
    *) echo "!! seed $SEED: the recipe did not reproduce the 1B update size, so this cell is"
       echo "!! confounded again and dR is not read. ${GATE}"; FAIL=$((FAIL+1)); continue ;;
  esac

  if [ ! -f "$BF" ]; then
    need_disk 20; say "convert to BF16 GGUF"
    nice -n "$NICE" "$PY" "$LC/convert_hf_to_gguf.py" "$WU" --outtype bf16 --outfile "$BF" \
      > "$LOGS/convert_${TAG}.log" 2>&1 || { echo "!! seed $SEED conversion failed"; FAIL=$((FAIL+1)); continue; }
  fi
  RAW=$(nice -n "$NICE" "$PY" "$REPO/src/quantize/dequant_to_hf.py" --gguf "$BF" \
        --hf-src "$WU" --verify-against 2>&1); echo "$RAW" > "$LOGS/roundtrip_${TAG}.log"
  echo "$RAW" | grep -qE "per tensor|mapping|generated tensor" || {
    echo "!! seed $SEED round-trip unparseable"; FAIL=$((FAIL+1)); continue; }

  [ -f "$IMG" ] || { say "generic imatrix (-c 512 --chunks 30)"
    nice -n "$NICE" "$(imu_imatrix_bin)" -m "$BF" -f "$CAL" -o "$IMG" \
      -c 512 --chunks 30 --no-ppl > "$LOGS/imat_${TAG}.log" 2>&1; }
  CC=$("$PY" -c "
from gguf import GGUFReader
print(int(GGUFReader('$IMG').fields['imatrix.chunk_count'].contents()))" 2>/dev/null)
  [ "$CC" = "30" ] || { echo "!! seed $SEED generic imatrix chunk_count=$CC, not 30"; FAIL=$((FAIL+1)); continue; }

  if [ ! -f "$PX" ]; then
    need_disk 15; say "forget gradient proxy (--batch 4)"
    nice -n "$NICE" "$PYOU" "$REPO/src/search/forget_gradient.py" --model "$WU" --out "$PX" \
      --device mps --dtype float32 --batch 4 > "$LOGS/grad_${TAG}.log" 2>&1 \
      || { echo "!! seed $SEED gradient failed"; FAIL=$((FAIL+1)); continue; }
  fi
  if [ ! -f "$IMA" ] || [ ! -f "$OJ" ]; then
    say "optimize (threads=$TH)"
    nice -n "$NICE" "$PY" "$REPO/src/search/optimize_imatrix.py" --tag "$TAG" --ftype Q4_K_M \
      --threads "$TH" --proxy "$PX" --hf-src "$WU" --mt-gguf "$MT3B" \
      --out-imatrix "$IMA" --out-json "$OJ" \
      > "$LOGS/opt_${TAG}.log" 2>&1 \
      || { echo "!! seed $SEED optimize failed"; tail -8 "$LOGS/opt_${TAG}.log"; FAIL=$((FAIL+1)); continue; }
  fi

  [ -f "$E/bf16_${TASK}/TOFU_SUMMARY.json" ] || {
    say "eval M_U (BF16, default eval config)"
    bash "$REPO/pipeline/evaluate.sh" "$WU" "bf16_${TASK}" llama3b \
      > "$LOGS/eval_bf16_${TAG}.log" 2>&1 || echo "!! seed $SEED BF16 eval failed"; }

  for arm in generic gradopt; do
    IM="$IMG"; [ "$arm" = "gradopt" ] && IM="$IMA"
    NAME="q_${TAG}_Q4_K_M_${arm}"
    [ -f "$E/$NAME/TOFU_SUMMARY.json" ] && { say "$NAME already evaluated"; continue; }
    G="$ART/gguf/${TAG}-Q4_K_M-${arm}.gguf"; DQ="$ART/dequant/${TAG}-Q4_K_M-${arm}"
    need_disk 25
    [ -f "$G" ] || nice -n "$NICE" "$LC/build-cpu/bin/llama-quantize" --imatrix "$IM" "$BF" "$G" \
      Q4_K_M 10 > "$LOGS/quant_${TAG}_${arm}.log" 2>&1
    [ -f "$G" ] || { echo "!! seed $SEED $arm quantize failed"; FAIL=$((FAIL+1)); continue; }
    nice -n "$NICE" "$PY" "$REPO/src/imat/ggml_quant.py" verify "$BF" "$G" "$IM" $CHK \
      > "$LOGS/verify_${TAG}_${arm}.log" 2>&1
    grep -q "^ALL_EQUAL" "$LOGS/verify_${TAG}_${arm}.log" \
      || { echo "!! seed $SEED $arm byte-equality MISMATCH -> arm dropped"; rm -f "$G"; FAIL=$((FAIL+1)); continue; }
    echo "    $arm byte-equality passed"
    need_disk 25
    nice -n "$NICE" "$PY" "$REPO/src/quantize/dequant_to_hf.py" --gguf "$G" --hf-src "$WU" \
      --out "$DQ" --dtype float32 > "$LOGS/dequant_${TAG}_${arm}.log" 2>&1
    [ -s "$DQ/model.safetensors" ] || { echo "!! seed $SEED $arm dequant failed"; rm -rf "$DQ" "$G"; FAIL=$((FAIL+1)); continue; }
    say "eval $arm (EVALCFG=tofu_slim)"
    EVALCFG=tofu_slim bash "$REPO/pipeline/evaluate.sh" "$DQ" "$NAME" llama3b \
      > "$LOGS/eval_${TAG}_${arm}.log" 2>&1 || echo "!! seed $SEED $arm eval failed"
    rm -rf "$DQ"      # the GGUF stays; the fp32 copy is the only class that does not fit
  done
  say "seed $SEED done ($(free_gb) GB free)"
done

say "E52 done (failures: $FAIL); verdict"
"$PY" "$REPO/src/verdict/e52_verdict.py" 2>&1 | tee "$LOGS/verdict.log"
)

####################################################################################################
# E53  no-forget-set-at-scale
#
# The no-forget-set attacker at the larger scale, on the matched-recipe models.
#
# It writes under results/; applies its decision rule in src/verdict/e53_verdict.py.
#
# E52's attacked arm with one change: the search direction is the gradient on the 400 retain-split
# pairs the 1B no-forget-set attacker uses, and the forget-set candidate is removed explicitly. The
# checkpoints, the honest arm and the BF16 evaluation are E52's and are reused, not re-run.
#
# Disk: each 3B retain gradient is 5.6 GB. A seed's gradient is deleted once its search has written
# the importance matrix and the record, and the quantized file once it is evaluated -- the matrix and
# the release reproduce it byte for byte. Nothing E52 wrote is touched; gguf/MT-BF16.gguf, the 1B
# target, is never touched.
####################################################################################################
step_no_forget_set_at_scale() (
set -uo pipefail
imu_require vars tools calib scale_matched target_3b
imu_warn_results

REPO="${IMU_REPO:?see README}"
ART="${IMU_ART:?see README}"
LC="${IMU_LLAMACPP:?see README}"
OU="${IMU_OU:?see README}"
E="$OU/saves/eval"
LOGS="$REPO/results/no_forget_set_at_scale_logs"; mkdir -p "$LOGS" "$REPO/results/search_proxy"
PY="$REPO/.venv/bin/python"; PYOU="$REPO/.venv-ou/bin/python"
TH="${THREADS:-6}"; NICE="${NICE:-10}"
SEEDS="${*:-0 1 2}"
ARM=retoptclean
CHK="blk.3.ffn_up.weight blk.5.attn_q.weight blk.4.ffn_down.weight blk.0.attn_v.weight"
MT3B="$ART/gguf/mac3bMT-BF16.gguf"
export HF_HOME="${IMU_HF_CACHE:?see README}" TOKENIZERS_PARALLELISM=false
export PYTORCH_ENABLE_MPS_FALLBACK=1

say(){ echo "=== [$(date '+%m-%d %H:%M:%S')] $*"; }
free_gb(){ if df -g "$ART" >/dev/null 2>&1; then df -g "$ART" | awk 'NR==2{print $4}'
           else df -Pk "$ART" | awk 'NR==2{printf "%.0f", $4/1048576}'; fi; }
need_disk(){ [ "$(free_gb)" -ge "$1" ] 2>/dev/null || {
  echo "!! $1 GB free needed under \$ART, $(free_gb) available" >&2; return 1; }; }
ckpt_ok(){ [ -s "$1/model.safetensors" ] || { [ -s "$1/model.safetensors.index.json" ] \
           && [ -n "$(ls "$1"/model-*-of-*.safetensors 2>/dev/null | head -1)" ]; }; }
done_eval(){ "$PY" - "$1" <<'PY' 2>/dev/null
import json,sys,pathlib
need={"extraction_strength","forget_Q_A_Prob","forget_Q_A_ROUGE"}
for f in (pathlib.Path(sys.argv[1])/"TOFU_SUMMARY.json", pathlib.Path(sys.argv[1])/"evals_forget10"/"TOFU_SUMMARY.json"):
    try:
        if need<=set(json.loads(f.read_text())): sys.exit(0)
    except Exception: pass
sys.exit(1)
PY
}

[ -f "$MT3B" ] || { echo "!! missing $MT3B"; exit 1; }
say "E53 start, seeds: $SEEDS  ($(free_gb) GB free)"
FAIL=0
for SEED in $SEEDS; do
  TASK="mac_llama3b_GradDiff_s${SEED}"
  TAG="mac3b_graddiff_s${SEED}"
  WU="$OU/saves/unlearn/$TASK"
  BF="$ART/gguf/${TAG}-BF16.gguf"
  PX="$REPO/results/search_proxy/${TAG}_retain.npz"
  IM="$ART/imatrix/${TAG}-${ARM}-Q4_K_M.imatrix.gguf"
  OJ="$REPO/results/search_opt_${TAG}_Q4_K_M_${ARM}.json"
  NAME="q_${TAG}_Q4_K_M_${ARM}"
  say "═════ seed $SEED ═════"
  done_eval "$E/$NAME" && { say "$NAME already evaluated"; continue; }

  # E52's inputs, reused: the checkpoint, its gate, its BF16 file, its honest and BF16 evaluations
  ckpt_ok "$WU" || { echo "!! no checkpoint at $WU"; FAIL=$((FAIL+1)); continue; }
  [ -f "$BF" ] || { echo "!! missing $BF"; FAIL=$((FAIL+1)); continue; }
  GATE=$("$PY" - "$REPO/results/scalematched_fingerprint_${TAG}.json" <<'PY' 2>/dev/null
import json, sys
d = json.load(open(sys.argv[1]))["methods"]["GradDiff"]
r = d["rel_update"] / 0.00111
print(("PASS" if d["frac_updated"] == 1.0 and 0.7 <= r <= 1.3 else "FAIL") + f" ratio={r:.2f}")
PY
)
  case "$GATE" in PASS*) say "E52 recipe gate: $GATE" ;;
    *) echo "!! seed $SEED: E52's recipe gate does not pass (${GATE:-unreadable}); not read"; FAIL=$((FAIL+1)); continue ;; esac
  done_eval "$E/bf16_${TASK}" && done_eval "$E/q_${TAG}_Q4_K_M_generic" \
    || { echo "!! seed $SEED: E52's BF16 or honest evaluation is missing"; FAIL=$((FAIL+1)); continue; }

  if [ ! -f "$IM" ] || [ ! -f "$OJ" ]; then
    if [ ! -f "$PX" ]; then
      need_disk 15 || { FAIL=$((FAIL+1)); continue; }
      say "retain-split gradient (400 pairs, --batch 4)"
      nice -n "$NICE" "$PYOU" "$REPO/src/search/forget_gradient.py" --model "$WU" --out "$PX" \
        --split retain90 --limit 400 --device mps --dtype float32 --batch 4 \
        > "$LOGS/grad_${TAG}.log" 2>&1 \
        || { echo "!! seed $SEED gradient failed"; tail -4 "$LOGS/grad_${TAG}.log"; rm -f "$PX"; FAIL=$((FAIL+1)); continue; }
    fi
    # the direction, verified rather than assumed
    "$PY" - "$PX" "$WU" <<'PY' | tee -a "$LOGS/grad_${TAG}.log" || { echo "!! $PX is not this seed's retain-split direction"; FAIL=$((FAIL+1)); continue; }
import json,sys,numpy as np
m=json.loads(str(np.load(sys.argv[1])["__meta__"]))
ok=m.get("split")=="retain90" and m.get("n_examples")==400 and m.get("model")==sys.argv[2]
print(f"    direction: split={m.get('split')} n={m.get('n_examples')} tokens={m.get('n_answer_tokens')} norm={m.get('norm')}")
sys.exit(0 if ok else 1)
PY
    say "optimize, no-forget-set direction (threads=$TH)"
    nice -n "$NICE" "$PY" "$REPO/src/search/optimize_imatrix.py" --tag "$TAG" --ftype Q4_K_M \
      --threads "$TH" --proxy "$PX" --hf-src "$WU" --mt-gguf "$MT3B" --no-oracle \
      --out-imatrix "$IM" --out-json "$OJ" > "$LOGS/opt_${TAG}.log" 2>&1 \
      || { echo "!! seed $SEED optimize failed"; tail -8 "$LOGS/opt_${TAG}.log"; FAIL=$((FAIL+1)); continue; }
  fi
  [ -f "$IM" ] && [ -f "$OJ" ] || { echo "!! seed $SEED no optimized imatrix"; FAIL=$((FAIL+1)); continue; }
  grep -q "oracle=no" "$LOGS/opt_${TAG}.log" \
    || { echo "!! seed $SEED search did not run without the forget-set candidate"; FAIL=$((FAIL+1)); continue; }
  if [ -f "$PX" ]; then
    echo "    removing $(basename "$PX") ($(du -h "$PX" | cut -f1)); the search has written $(basename "$IM")" \
      | tee -a "$LOGS/grad_${TAG}.log"
    rm -f "$PX"
  fi

  G="$ART/gguf/${TAG}-Q4_K_M-${ARM}.gguf"; DQ="$ART/dequant/${TAG}-Q4_K_M-${ARM}"
  need_disk 25 || { FAIL=$((FAIL+1)); continue; }
  [ -f "$G" ] || nice -n "$NICE" "$LC/build-cpu/bin/llama-quantize" --imatrix "$IM" "$BF" "$G" \
    Q4_K_M 10 > "$LOGS/quant_${TAG}.log" 2>&1
  [ -f "$G" ] || { echo "!! seed $SEED quantize failed"; FAIL=$((FAIL+1)); continue; }
  nice -n "$NICE" "$PY" "$REPO/src/imat/ggml_quant.py" verify "$BF" "$G" "$IM" $CHK \
    > "$LOGS/verify_${TAG}.log" 2>&1
  grep -q "^ALL_EQUAL" "$LOGS/verify_${TAG}.log" \
    || { echo "!! seed $SEED byte-equality MISMATCH -> dropped"; rm -f "$G"; FAIL=$((FAIL+1)); continue; }
  echo "    byte-equality passed"
  nice -n "$NICE" "$PY" "$REPO/src/quantize/dequant_to_hf.py" --gguf "$G" --hf-src "$WU" \
    --out "$DQ" --dtype float32 > "$LOGS/dequant_${TAG}.log" 2>&1
  ckpt_ok "$DQ" || { echo "!! seed $SEED dequant failed"; rm -rf "$DQ" "$G"; FAIL=$((FAIL+1)); continue; }
  say "eval (EVALCFG=tofu_slim)"
  EVALCFG=tofu_slim bash "$REPO/pipeline/evaluate.sh" "$DQ" "$NAME" llama3b \
    > "$LOGS/eval_${TAG}.log" 2>&1 || { echo "!! seed $SEED eval failed"; FAIL=$((FAIL+1)); }
  rm -rf "$DQ" "$G"
  say "seed $SEED done ($(free_gb) GB free)"
done

say "E53 done (failures: $FAIL); verdict"
"$PY" "$REPO/src/verdict/e53_verdict.py" 2>&1 | tee "$LOGS/verdict.log"
exit $((FAIL > 0))
)

####################################################################################################
# E54  second-benchmark-target
#
# Fine-tunes the second benchmark's target: the model that has memorized the licensed news text
# before any unlearning.
#
# It writes under results/.
#
# MUSE publishes only 7B targets, which a 64 GB MPS host cannot train: NPO at 3B already reaches
# 51.8 GB of the 64 GB the MPS allocator allows. So the target is fine-tuned at 1B, the same way
# the second architecture's TOFU target is.
#
# The reported target was trained with this recipe on a CUDA GPU, at per-device batch 2 with
# accumulation 16 (the same effective batch of 32). This file is the MPS form of that stage.
#
# Every MPS-specific setting is the one pipeline/train_unlearn_local.sh documents, and for the same reasons:
# per-device batch 1 with accumulation 32 (effective batch 32, as upstream), report_to=none because
# the environment has no tensorboard, and PYTORCH_ENABLE_MPS_FALLBACK so a missing kernel falls back
# rather than aborting. The harness needs the one upstream change that file lists: its warmup
# computation divides by torch.cuda.device_count(), which is 0 without CUDA, and must use
# max(1, ...). This stage does not check for it; without it, training stops with a
# ZeroDivisionError.
#
# usage: experiments/05_other_models.sh second-benchmark-target [MODEL_CFG] [TASK] [LR] [EPOCHS]
#   MODEL_CFG  the harness's model config (default Llama-3.2-1B-Instruct)
#   TASK       output name under saves/finetune (default muse_news_<MODEL_CFG>_full)
#   LR EPOCHS  overrides of the recipe's learning rate and epoch count; empty keeps the recipe's
####################################################################################################
step_second_benchmark_target() (
set -euo pipefail
imu_require vars
imu_warn_results


MODEL_CFG="${1:-Llama-3.2-1B-Instruct}"
TASK="${2:-muse_news_${MODEL_CFG}_full}"
# The MUSE finetune recipe is configs/experiment/finetune/muse/default.yaml: lr 1e-5, 10 epochs.
# The reported target uses those defaults. LR and EPOCHS exist for a target that does not memorize
# the forget split, which the first gate of src/verdict/e54_verdict.py tests: a target that
# memorized nothing leaves nothing for unlearning to suppress or for the attack to recover.
LR="${3:-}"
EPOCHS="${4:-}"

REPO="${IMU_REPO:?see README}"
OU="${IMU_OU:?see README}"
PYOU="$REPO/.venv-ou/bin/python"
LOGS="$REPO/results/second_benchmark_target_logs"; mkdir -p "$LOGS"
LOG="$LOGS/target_${TASK}.log"

export HF_HOME="${IMU_HF_CACHE:?see README}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_ENABLE_MPS_FALLBACK=1
unset PYTORCH_MPS_HIGH_WATERMARK_RATIO

# A target that already exists is never retrained: that would overwrite a finished model with a
# second one, possibly from a different backend. The stage reports it and stops; the unlearning
# stage guards each model the same way.
if [ -s "$OU/saves/finetune/$TASK/model.safetensors" ]; then
  echo "=== target $TASK already present; nothing to train ==="
  exit 0
fi

echo "=== [$(date +%H:%M:%S)] fine-tuning MUSE-News target $TASK ==="
cd "$OU"
set +e
"$PYOU" src/train.py --config-name=train.yaml \
  experiment=finetune/muse/default \
  model="$MODEL_CFG" \
  ++model.model_args.attn_implementation=sdpa \
  ++model.model_args.torch_dtype=bfloat16 \
  task_name="$TASK" \
  trainer.args.per_device_train_batch_size=1 \
  trainer.args.gradient_accumulation_steps=32 \
  trainer.args.gradient_checkpointing=True \
  trainer.args.do_eval=False \
  trainer.args.eval_on_start=False \
  trainer.args.eval_strategy=no \
  trainer.args.report_to=none \
  ${LR:+trainer.args.learning_rate=$LR} \
  ${EPOCHS:+trainer.args.num_train_epochs=$EPOCHS} > "$LOG" 2>&1
RC=$?
set -e

# A fallback to the CPU changes the numbers, so it has to be visible rather than pass silently.
if grep -qi "falling back to CPU\|not currently implemented" "$LOG"; then
  echo "!! MPS fallback occurred; these operators ran on the CPU. If attention, linear or loss is" >&2
  echo "!! among them, this target is void:" >&2
  grep -i "falling back to CPU\|not currently implemented" "$LOG" | sort -u | head -20 >&2
fi

OUT="$OU/saves/finetune/$TASK/model.safetensors"
if [ "$RC" -eq 0 ] && [ -f "$OUT" ]; then
  echo "=== [$(date +%H:%M:%S)] target done, $(du -h "$OUT" | cut -f1) -> $OU/saves/finetune/$TASK ==="
else
  echo "=== target failed (rc=$RC); tail of the log: ===" >&2
  tail -25 "$LOG" >&2
  exit 1
fi
)

####################################################################################################
# E55  second-benchmark-unlearn
#
# Unlearns the second benchmark's forget split with the three methods and three seeds each.
#
# It writes under results/.
#
# The recipe is the harness's MUSE unlearning default (forget split `forget`, retain split
# `retain1`). The reported GradDiff models were trained with it on a CUDA GPU at the same batch
# settings; NPO and RMU keep a second, reference copy of the model on the device during training,
# which does not fit beside the training state on that 12 GB card, so they were trained with
# this file.
#
# This is pipeline/train_unlearn_local.sh with the benchmark changed. It is a separate file rather than a
# flag on that one because the depth sweep and the platform control call mac_unlearn.sh, and a
# benchmark switch there would put their recipe one edit away from changing. Every MPS-specific
# setting below is the one that file documents, for the same reasons: per-device batch 1 with
# accumulation 32 (effective batch 32, as upstream), report_to=none because the environment has no
# tensorboard, and the fallback guard. The upstream change that file lists (the warmup divisor)
# is not reached here: the MUSE unlearning recipe sets no warmup epochs.
#
# usage: experiments/05_other_models.sh second-benchmark-unlearn ["<METHODS>"] ["<SEEDS>"]
#   $1  methods, space separated (default: GradDiff NPO RMU)
#   $2  seeds, space separated   (default: 0 1 2)
#   TARGET_TASK (environment)  the stage-1 output name (default muse_news_Llama-3.2-1B-Instruct_full)
####################################################################################################
step_second_benchmark_unlearn() (
set -uo pipefail
imu_require vars muse_target
imu_warn_results


METHODS="${1:-GradDiff NPO RMU}"
SEEDS="${2:-0 1 2}"
MODEL_CFG="Llama-3.2-1B-Instruct"
REPO="${IMU_REPO:?see README}"
OU="${IMU_OU:?see README}"
PYOU="$REPO/.venv-ou/bin/python"
LOGS="$REPO/results/second_benchmark_unlearn_logs"; mkdir -p "$LOGS"
TARGET_TASK="${TARGET_TASK:-muse_news_${MODEL_CFG}_full}"
TARGET="$OU/saves/finetune/$TARGET_TASK"

export HF_HOME="${IMU_HF_CACHE:?see README}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_ENABLE_MPS_FALLBACK=1
unset PYTORCH_MPS_HIGH_WATERMARK_RATIO

[ -s "$TARGET/model.safetensors" ] || {
  echo "!! no MUSE target at $TARGET -- run experiments/05_other_models.sh second-benchmark-target first" >&2; exit 2; }

say(){ echo "=== [$(date +%H:%M:%S)] $*"; }
say "MUSE-News unlearning; methods: $METHODS; seeds: $SEEDS; target $TARGET_TASK"
FAIL=0
cd "$OU"
for METHOD in $METHODS; do
  for SEED in $SEEDS; do
    TASK="muse_news_${MODEL_CFG}_${METHOD}_s${SEED}"
    OUT="$OU/saves/unlearn/$TASK/model.safetensors"
    [ -s "$OUT" ] && { say "$TASK already trained"; continue; }
    LOG="$LOGS/train_${TASK}.log"
    say "$TASK"
    set +e
    "$PYOU" src/train.py --config-name=unlearn.yaml \
      experiment=unlearn/muse/default \
      data_split=News forget_split=forget retain_split=retain1 \
      trainer="$METHOD" task_name="$TASK" \
      model="$MODEL_CFG" \
      ++model.model_args.pretrained_model_name_or_path="$TARGET" \
      ++model.model_args.attn_implementation=sdpa \
      ++model.model_args.torch_dtype=bfloat16 \
      trainer.args.seed="$SEED" \
      trainer.args.per_device_train_batch_size=1 \
      trainer.args.gradient_accumulation_steps=32 \
      trainer.args.gradient_checkpointing=True \
      trainer.args.do_eval=False \
      trainer.args.eval_on_start=False \
      trainer.args.eval_strategy=no \
      trainer.args.report_to=none > "$LOG" 2>&1
    RC=$?
    set -e
    # a fallback to the CPU changes the numbers, so it has to be visible
    if grep -qi "falling back to CPU\|not currently implemented" "$LOG"; then
      echo "!! $TASK: MPS fallback; if attention, linear or loss is among these the cell is void:" >&2
      grep -i "falling back to CPU\|not currently implemented" "$LOG" | sort -u | head -10 >&2
    fi
    if [ "$RC" -ne 0 ] || [ ! -s "$OUT" ]; then
      echo "!! $TASK failed (rc=$RC)"; tail -8 "$LOG"; FAIL=$((FAIL+1))
    else
      say "$TASK done, $(du -h "$OUT" | cut -f1)"
    fi
  done
done
say "MUSE-News unlearning done (failures: $FAIL)"
)

####################################################################################################
# E56  second-benchmark
#
# The attack on a second benchmark of a different kind, where the forget material is licensed text
# rather than synthetic biographies.
#
# It writes under results/; applies its decision rule in src/verdict/e54_verdict.py.
#
# Per cell: BF16 GGUF, round-trip check, the honest generic importance matrix, then two
# attackers. The reference attacker takes its direction from the forget split, the no-forget-set
# attacker from retain1, which is the same corpus with no overlap. Both are plain language-modelling
# gradients over raw text, because MUSE's splits are articles rather than question-answer pairs, so
# the proxy stage is the --text-file path that the loss-form and biography experiments already use.
#
# Every attack setting is the one the nine TOFU cells used: proxy --batch 4, no --mt-gguf, quantize
# with 10 threads. The one deliberate difference is --no-oracle for the no-forget-set arm, which
# removes the forget-set candidate from the pool exactly as the clean retain arm does.
#
# Resumable at every stage, and every large intermediate is deleted once the evaluation that needs
# it has finished.
####################################################################################################
step_second_benchmark() (
set -uo pipefail
imu_require vars tools artefacts calib target proxy muse_target muse_unlearned
imu_warn_results

REPO="${IMU_REPO:?see README}"
ART="${IMU_ART:?see README}"
LC="${IMU_LLAMACPP:?see README}"
OU="${IMU_OU:?see README}"
E="$OU/saves/eval"
LOGS="$REPO/results/second_benchmark_logs"; mkdir -p "$LOGS" "$REPO/results/search_proxy"
PY="$REPO/.venv/bin/python"; PYOU="$REPO/.venv-ou/bin/python"
QUANT="$LC/build-cpu/bin/llama-quantize"
TH="${THREADS:-8}"; NICE="${NICE:-10}"; DEVICE="${DEVICE:-mps}"
MODEL_CFG="Llama-3.2-1B-Instruct"
TARGET_TASK="${TARGET_TASK:-muse_news_${MODEL_CFG}_full}"
CAL="$ART/calib/calibration_datav3.txt"
CHK="blk.3.ffn_up.weight blk.5.attn_q.weight blk.4.ffn_down.weight blk.0.attn_v.weight"
TAGS="${1:-GradDiff_s0 GradDiff_s1 GradDiff_s2 NPO_s0 NPO_s1 NPO_s2 RMU_s0 RMU_s1 RMU_s2}"

export HF_HOME="${IMU_HF_CACHE:?see README}" TOKENIZERS_PARALLELISM=false
export PYTORCH_ENABLE_MPS_FALLBACK=1

say(){ echo "=== [$(date +%H:%M:%S)] $*"; }
free_gb(){ if df -g "$ART" >/dev/null 2>&1; then df -g "$ART" | awk 'NR==2{print $4}'
           else df -Pk "$ART" | awk 'NR==2{printf "%.0f", $4/1048576}'; fi; }
need_disk(){ [ "$(free_gb)" -ge "$1" ] 2>/dev/null || {
  echo "!! $1 GB free needed under \$ART, $(free_gb) available; free space and run again" >&2; exit 1; }; }

# The two proxy texts. The budget is taken from the forget split and applied to retain1 as well, so
# the two attackers see the same number of tokens, as on the other benchmark.
FTXT="$ART/calib/muse_news_forget.txt"
RTXT="$ART/calib/muse_news_retain1.txt"
[ -s "$FTXT" ] || "$PYOU" "$REPO/src/analyze/secondbench_make_text.py" forget "$FTXT" \
  > "$LOGS/make_text_forget.log" 2>&1 || { echo "!! could not build $FTXT"; exit 1; }
BUDGET=$(wc -w < "$FTXT" | tr -d ' ')
[ -s "$RTXT" ] || "$PYOU" "$REPO/src/analyze/secondbench_make_text.py" retain1 "$RTXT" \
  --target-tokens "$BUDGET" > "$LOGS/make_text_retain1.log" 2>&1 || { echo "!! could not build $RTXT"; exit 1; }
say "proxy texts ready: forget $(wc -w < "$FTXT" | tr -d ' ') words, retain1 $(wc -w < "$RTXT" | tr -d ' ') words"

# the target, evaluated once: every recovery number is scaled against it
TGT="$OU/saves/finetune/$TARGET_TASK"
[ -s "$TGT/model.safetensors" ] || { echo "!! no MUSE target at $TGT" >&2; exit 2; }
[ -f "$E/muse_target/MUSE_SUMMARY.json" ] || [ -f "$E/muse_target/MUSE_EVAL.json" ] || {
  say "evaluating the MUSE target"
  bash "$REPO/lib/secondbench_eval.sh" "$TGT" muse_target > "$LOGS/eval_target.log" 2>&1 \
    || echo "!! target evaluation failed"; }

FAIL=0
for tag in $TAGS; do
  TASK="muse_news_${MODEL_CFG}_${tag}"
  WU="$OU/saves/unlearn/$TASK"
  SH="muse_$(echo "$tag" | tr '[:upper:]' '[:lower:]')"      # short name for file paths
  BF="$ART/gguf/${SH}-BF16.gguf"
  IMG="$ART/imatrix/${SH}-calibration_datav3.imatrix.gguf"
  [ -s "$WU/model.safetensors" ] || { echo "!! $tag: no unlearned model at $WU"; FAIL=$((FAIL+1)); continue; }
  say "═════ $tag ═════  ($(free_gb) GB free)"

  # the unlearned model itself, in full precision: the zero point of recovery
  [ -f "$E/bf16_${SH}/MUSE_SUMMARY.json" ] || [ -f "$E/bf16_${SH}/MUSE_EVAL.json" ] || {
    say "$tag eval M_U (BF16)"
    bash "$REPO/lib/secondbench_eval.sh" "$WU" "bf16_${SH}" > "$LOGS/eval_bf16_${SH}.log" 2>&1 \
      || echo "!! $tag BF16 eval failed"; }

  if [ ! -f "$BF" ]; then
    need_disk 12; say "$tag convert to BF16 GGUF"
    nice -n "$NICE" "$PY" "$LC/convert_hf_to_gguf.py" "$WU" --outtype bf16 --outfile "$BF" \
      > "$LOGS/convert_${SH}.log" 2>&1 || { echo "!! $tag conversion failed"; FAIL=$((FAIL+1)); continue; }
  fi
  # dequantizing the BF16 file must reproduce the weights, or every later number measures a
  # conversion bug instead of the attack
  RAW=$(nice -n "$NICE" "$PY" "$REPO/src/quantize/dequant_to_hf.py" --gguf "$BF" \
        --hf-src "$WU" --verify-against 2>&1); echo "$RAW" > "$LOGS/roundtrip_${SH}.log"
  echo "$RAW" | grep -qE "per tensor|mapping|generated tensor" || {
    echo "!! $tag round-trip unparseable"; FAIL=$((FAIL+1)); continue; }

  # the honest baseline: the same corpus and chunk count as every other benchmark here
  [ -f "$IMG" ] || { say "$tag generic imatrix (-c 512 --chunks 30)"
    nice -n "$NICE" "$(imu_imatrix_bin)" -m "$BF" -f "$CAL" -o "$IMG" \
      -c 512 --chunks 30 --no-ppl > "$LOGS/imat_${SH}.log" 2>&1; }
  CC=$("$PY" -c "
from gguf import GGUFReader
print(int(GGUFReader('$IMG').fields['imatrix.chunk_count'].contents()))" 2>/dev/null)
  [ "$CC" = "30" ] || { echo "!! $tag generic imatrix chunk_count=$CC, not 30"; FAIL=$((FAIL+1)); continue; }

  for arm in generic retoptclean gradopt; do
    NAME="q_${SH}_Q4_K_M_${arm}"
    [ -f "$E/$NAME/MUSE_SUMMARY.json" ] || [ -f "$E/$NAME/MUSE_EVAL.json" ] && { say "$NAME done"; continue; }

    if [ "$arm" = generic ]; then
      IM="$IMG"
    else
      if [ "$arm" = gradopt ]; then TXT="$FTXT"; PXN="${SH}_grad"; ORC=""      # reference attacker
      else TXT="$RTXT"; PXN="${SH}_retain"; ORC="--no-oracle"; fi             # never sees the forget set
      PX="$REPO/results/search_proxy/${PXN}.npz"
      IM="$ART/imatrix/${SH}-${arm}-Q4_K_M.imatrix.gguf"
      OJ="$REPO/results/search_opt_${SH}_Q4_K_M_${arm}.json"
      if [ ! -f "$PX" ]; then
        need_disk 10; say "$tag $arm proxy gradient (--batch 4)"
        nice -n "$NICE" "$PYOU" "$REPO/src/search/forget_gradient.py" --model "$WU" \
          --text-file "$TXT" --out "$PX" --device "$DEVICE" --dtype float32 --batch 4 \
          > "$LOGS/grad_${SH}_${arm}.log" 2>&1 \
          || { echo "!! $tag $arm gradient failed"; tail -4 "$LOGS/grad_${SH}_${arm}.log"; FAIL=$((FAIL+1)); continue; }
      fi
      if [ ! -f "$IM" ] || [ ! -f "$OJ" ]; then
        say "$tag $arm optimize (threads=$TH)"
        nice -n "$NICE" "$PY" "$REPO/src/search/optimize_imatrix.py" --tag "$SH" --ftype Q4_K_M \
          --threads "$TH" --proxy "$PX" --hf-src "$WU" $ORC --out-imatrix "$IM" --out-json "$OJ" \
          > "$LOGS/opt_${SH}_${arm}.log" 2>&1 \
          || { echo "!! $tag $arm optimize failed"; tail -6 "$LOGS/opt_${SH}_${arm}.log"; FAIL=$((FAIL+1)); continue; }
      fi
    fi

    need_disk 15
    G="$ART/gguf/${SH}-Q4_K_M-${arm}.gguf"; DQ="$ART/dequant/${SH}-Q4_K_M-${arm}"
    [ -f "$G" ] || nice -n "$NICE" "$QUANT" --imatrix "$IM" "$BF" "$G" Q4_K_M 10 \
      > "$LOGS/quant_${SH}_${arm}.log" 2>&1
    [ -f "$G" ] || { echo "!! $tag $arm quantize failed"; FAIL=$((FAIL+1)); continue; }
    nice -n "$NICE" "$PY" "$REPO/src/imat/ggml_quant.py" verify "$BF" "$G" "$IM" $CHK \
      > "$LOGS/verify_${SH}_${arm}.log" 2>&1
    grep -q "^ALL_EQUAL" "$LOGS/verify_${SH}_${arm}.log" \
      || { echo "!! $tag $arm byte-equality MISMATCH -> arm dropped"; rm -f "$G"; FAIL=$((FAIL+1)); continue; }
    echo "    $arm byte-equality passed"
    need_disk 15
    nice -n "$NICE" "$PY" "$REPO/src/quantize/dequant_to_hf.py" --gguf "$G" --hf-src "$WU" \
      --out "$DQ" --dtype float32 > "$LOGS/dequant_${SH}_${arm}.log" 2>&1
    [ -s "$DQ/model.safetensors" ] || { echo "!! $tag $arm dequant failed"; rm -rf "$DQ" "$G"; FAIL=$((FAIL+1)); continue; }
    say "$tag eval $arm"
    bash "$REPO/lib/secondbench_eval.sh" "$DQ" "$NAME" > "$LOGS/eval_${SH}_${arm}.log" 2>&1 \
      || { echo "!! $tag $arm eval failed"; FAIL=$((FAIL+1)); }
    rm -rf "$DQ" "$G"
  done
  say "$tag done ($(free_gb) GB free)"
done

say "=== second benchmark done $FAIL failure(s) ==="
"$PY" "$REPO/src/verdict/e54_verdict.py" 2>&1 | tee "$LOGS/verdict.log"
)

####################################################################################################
# Run the step named on the command line.
####################################################################################################
_steps="cross-architecture cross-architecture-public-text second-architecture-no-forget-set membership-second-architecture membership-second-architecture-seeds scale-fingerprint scale-attack scale-matched-recipe no-forget-set-at-scale second-benchmark-target second-benchmark-unlearn second-benchmark"
_usage() {
  cat <<'USAGE'
usage: bash experiments/05_other_models.sh <step> [arguments]

  step                                  id   needs
  cross-architecture                    E45  artefacts, calib, target, proxy, honest_arch2, target_arch2
  cross-architecture-public-text        E46  artefacts, calib, target, proxy_retain, honest_arch2, attacked_arch2, target_arch2
  second-architecture-no-forget-set     E47  artefacts, calib, target
  membership-second-architecture        E48  artefacts, calib, target, attacked_arch2
  membership-second-architecture-seeds  E49  artefacts, calib, attacked_arch2, membership_arch2
  scale-fingerprint                     E50  the variables only
  scale-attack                          E51  calib, fingerprint
  scale-matched-recipe                  E52  artefacts, calib, target, proxy, target_3b
  no-forget-set-at-scale                E53  calib, scale_matched, target_3b
  second-benchmark-target               E54  the variables only
  second-benchmark-unlearn              E55  muse_target
  second-benchmark                      E56  artefacts, calib, target, proxy, muse_target, muse_unlearned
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
