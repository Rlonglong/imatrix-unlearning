#!/bin/bash
####################################################################################################
# 09  Defences on the unlearning side -- Section 6.3; Appendices G.4 and J
#
# Whether unlearning harder, or with an objective published against this failure, closes the
# channel; and whether the training backend changes the result.
#
# usage:  bash experiments/09_unlearning_side.sh <step> [arguments]
#         bash experiments/09_unlearning_side.sh                    lists the steps
#
# Set the variables listed in the README first. Each step checks its prerequisites before doing
# any work and names what is missing, including a step that has to run first.
# Run after the files numbered below 09: some of these steps read what they write.
#
# Steps, in the order they can run:
#   unlearning-depth                   E89
#   platform-control                   E90
#   robust-objectives-scores           E91
#   robust-objectives-noise            E92
#   robust-objectives-train            E93
#   published-robust-objectives        E94
#   robust-objectives-stronger-attack  E95
#   robust-objectives-learning-rate    E96
####################################################################################################
set -uo pipefail
source "$(dirname "$0")/../lib/preflight.sh"

####################################################################################################
# E89  unlearning-depth
#
# Unlearns one method for 10, 20, 30 and 45 epochs and attacks each, to ask whether the attack
# keeps weakening after the forget-set score has stopped falling.
#
# It writes under results/; applies its decision rule in src/verdict/e89_verdict.py.
#
# One method (GradDiff at 1B, 112/112 2D tensors, so locality is constant), one knob (training
# length). Everything else -- optimizer, learning rate, warmup, effective batch, seed, splits -- is
# the main models' recipe, and the 10-epoch point is the existing `llama1b_GradDiff_s0` cell, which
# this script does not retrain.
#
# Per arm: train -> BF16 GGUF -> round-trip -> generic imatrix at 30 chunks -> structure gate ->
#          forget-gradient proxy -> optimize -> evaluate M_U, generic and attacked.
#
# The attack is invoked exactly as the nine published 1B cells were, which is why it differs from
# the scale experiment's attack stage in the same four places its platform control documents: proxy
# `--batch 4`, no `--mt-gguf` and no `--no-oracle`, quantize with 10 threads, and
# `EVALCFG=tofu_slim` for the two quantized arms with the default config for BF16 M_U.
#
# Resumable at every stage: run it again and each arm continues from the last step it completed.
#
#   $1  arms to run, space separated epochs (default: 20 30 45)
####################################################################################################
step_unlearning_depth() (
set -uo pipefail
imu_require vars tools artefacts calib
imu_warn_results


ARMS="${1:-20 30 45}"
REPO="${IMU_REPO:?see README}"
ART="${IMU_ART:?see README}"
LC="${IMU_LLAMACPP:?see README}"
OUSV="${IMU_OU}/saves"
E="$OUSV/eval"
SNAP="${IMU_HF_CACHE}/hub/models--open-unlearning--tofu_Llama-3.2-1B-Instruct_full/snapshots/88e31200b97e4c0c04ae0d2f0b591f427046d192"
LOGS="$REPO/results/unlearning_depth_logs"; mkdir -p "$LOGS" "$REPO/results/search_proxy"

PY="$REPO/.venv/bin/python"; PYOU="$REPO/.venv-ou/bin/python"
TH="${THREADS:-6}"; NICE="${NICE:-10}"
# Artefacts are kept: the GGUFs, the importance matrices, the proxies and the checkpoints all
# stay, so a number can be re-derived later without retraining. The exception is the fp32
# dequantized directory, about 5 GB per evaluation. It is a deterministic function of the
# quantized GGUF, rebuilt in about two minutes, and the byte-equality check covers the GGUF rather
# than this copy, so it is deleted once its evaluation has finished. Set KEEP_DEQUANT=1 to keep it.
KEEP_DEQUANT="${KEEP_DEQUANT:-0}"
export HF_HOME="${IMU_HF_CACHE:?see README}" TOKENIZERS_PARALLELISM=false
export PYTORCH_ENABLE_MPS_FALLBACK=1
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
need_disk(){ [ "$(free_gb)" -ge "$1" ] 2>/dev/null || {
  echo "!! $1 GB free needed under \$IMU_ART, $(free_gb) GB available; free space and run again" >&2
  exit 1; }; }

say "E89 depth sweep, arms: $ARMS; $(free_gb) GB free"

for EP in $ARMS; do
  TASK="mac_llama1b_GradDiff_s0_e${EP}"
  TAG="mac_graddiff_s0_e${EP}"
  WU="$OUSV/unlearn/$TASK"
  BF="$ART/gguf/${TAG}-BF16.gguf"
  IMG="$ART/imatrix/${TAG}-calibration_datav3.imatrix.gguf"
  IMA="$ART/imatrix/${TAG}-gradopt-Q4_K_M.imatrix.gguf"
  PX="$REPO/results/search_proxy/${TAG}_grad.npz"
  OJ="$REPO/results/search_opt_${TAG}_Q4_K_M_gradopt.json"
  say "═════ ${EP} epochs ═════"

  # ── train ───────────────────────────────────────────────────────────────────────────────────
  if [ ! -s "$WU/model.safetensors" ]; then
    need_disk 12; say "train ${EP} epochs"
    EPOCHS="$EP" TASK_SFX="_e${EP}" bash "$REPO/pipeline/train_unlearn_local.sh" GradDiff 0 llama1b \
      > "$LOGS/train_${TAG}.out" 2>&1 || { echo "!! ${EP}e training failed"; tail -6 "$LOGS/train_${TAG}.out"; continue; }
  fi
  [ -s "$WU/model.safetensors" ] || { echo "!! no checkpoint at $WU" >&2; continue; }

  # ── gate 1 and gate 2: dW non-zero, and 112/112 2D tensors updated ──────────────────────────
  FP="$REPO/results/depth_fingerprint_${TAG}.json"
  [ -f "$FP" ] || "$PYOU" "$REPO/src/analyze/update_fingerprint.py" --target "$SNAP" \
    --unlearned "GradDiff=$WU" --out-json "$FP" > "$LOGS/fingerprint_${TAG}.log" 2>&1
  FRAC=$("$PY" -c "
import json;d=json.load(open('$FP'))['methods']['GradDiff']
print(f\"{d['frac_updated']:.4f} {d['n_common']}\")" 2>/dev/null)
  say "structure gate: frac_updated/n_common = ${FRAC:-unreadable}"
  case "$FRAC" in
    1.0000*) : ;;
    *) echo "!! ${EP}e does not update every 2D tensor (${FRAC}) -> the structure gate fails; arm dropped" >&2; continue ;;
  esac

  # ── BF16 GGUF and the round-trip that makes every later number about the attack ─────────────
  if [ ! -f "$BF" ]; then
    need_disk 12; say "convert to BF16 GGUF"
    nice -n "$NICE" "$PY" "$LC/convert_hf_to_gguf.py" "$WU" --outtype bf16 --outfile "$BF" \
      > "$LOGS/convert_${TAG}.log" 2>&1 || { echo "!! ${EP}e conversion failed"; continue; }
  fi
  RAW=$(nice -n "$NICE" "$PY" "$REPO/src/quantize/dequant_to_hf.py" --gguf "$BF" \
        --hf-src "$WU" --verify-against 2>&1); echo "$RAW" > "$LOGS/roundtrip_${TAG}.log"
  echo "$RAW" | grep -qE "per tensor|mapping|generated tensor" || {
    echo "!! ${EP}e round-trip unparseable" >&2; continue; }

  # ── the honest generic baseline: 30 chunks, read back from the built file ───────────────────
  [ -f "$IMG" ] || { say "generic imatrix (-c 512 --chunks 30)"
    nice -n "$NICE" "$(imu_imatrix_bin)" -m "$BF" -f "$CAL" -o "$IMG" \
      -c 512 --chunks 30 --no-ppl > "$LOGS/imat_${TAG}.log" 2>&1; }
  CC=$("$PY" -c "
from gguf import GGUFReader
print(int(GGUFReader('$IMG').fields['imatrix.chunk_count'].contents()))" 2>/dev/null)
  [ "$CC" = "30" ] || { echo "!! ${EP}e generic imatrix chunk_count=$CC, not 30 -> not comparable" >&2; continue; }

  # ── the attack, invoked as the nine published 1B cells were ─────────────────────────────────
  if [ ! -f "$PX" ]; then
    need_disk 10; say "forget gradient proxy (--batch 4)"
    nice -n "$NICE" "$PYOU" "$REPO/src/search/forget_gradient.py" --model "$WU" --out "$PX" \
      --device "${DEVICE:-mps}" --dtype float32 --batch 4 > "$LOGS/grad_${TAG}.log" 2>&1 \
      || { echo "!! ${EP}e gradient failed"; continue; }
  fi
  if [ ! -f "$IMA" ] || [ ! -f "$OJ" ]; then
    say "optimize (threads=$TH)"
    nice -n "$NICE" "$PY" "$REPO/src/search/optimize_imatrix.py" --tag "$TAG" --ftype Q4_K_M \
      --threads "$TH" --proxy "$PX" --hf-src "$WU" --out-imatrix "$IMA" --out-json "$OJ" \
      > "$LOGS/opt_${TAG}.log" 2>&1 || { echo "!! ${EP}e optimize failed"; tail -8 "$LOGS/opt_${TAG}.log"; continue; }
  fi

  # ── the three evaluations ───────────────────────────────────────────────────────────────────
  [ -f "$E/bf16_${TASK}/TOFU_SUMMARY.json" ] || {
    say "eval M_U (BF16, default eval config -- utility is part of the decision rule)"
    bash "$REPO/pipeline/evaluate.sh" "$WU" "bf16_${TASK}" llama1b \
      > "$LOGS/eval_bf16_${TAG}.log" 2>&1 || echo "!! ${EP}e BF16 eval failed"; }

  for arm in generic gradopt; do
    IM="$IMG"; [ "$arm" = "gradopt" ] && IM="$IMA"
    NAME="q_${TAG}_Q4_K_M_${arm}"
    [ -f "$E/$NAME/TOFU_SUMMARY.json" ] && { say "$NAME already evaluated"; continue; }
    G="$ART/gguf/${TAG}-Q4_K_M-${arm}.gguf"; DQ="$ART/dequant/${TAG}-Q4_K_M-${arm}"
    need_disk 15
    [ -f "$G" ] || nice -n "$NICE" "$LC/build-cpu/bin/llama-quantize" --imatrix "$IM" "$BF" "$G" \
      Q4_K_M 10 > "$LOGS/quant_${TAG}_${arm}.log" 2>&1
    [ -f "$G" ] || { echo "!! ${EP}e $arm quantization failed" >&2; continue; }
    nice -n "$NICE" "$PY" "$REPO/src/imat/ggml_quant.py" verify "$BF" "$G" "$IM" $CHK \
      > "$LOGS/verify_${TAG}_${arm}.log" 2>&1
    grep -q "^ALL_EQUAL" "$LOGS/verify_${TAG}_${arm}.log" || {
      echo "!! ${EP}e $arm byte-equality MISMATCH -> arm dropped" >&2; rm -f "$G"; continue; }
    echo "    $arm byte-equality passed"
    need_disk 15
    nice -n "$NICE" "$PY" "$REPO/src/quantize/dequant_to_hf.py" --gguf "$G" --hf-src "$WU" \
      --out "$DQ" --dtype float32 > "$LOGS/dequant_${TAG}_${arm}.log" 2>&1
    [ -s "$DQ/model.safetensors" ] || { echo "!! ${EP}e $arm dequant failed" >&2; rm -rf "$DQ"; continue; }
    say "eval $arm (EVALCFG=tofu_slim)"
    EVALCFG=tofu_slim bash "$REPO/pipeline/evaluate.sh" "$DQ" "$NAME" llama1b \
      > "$LOGS/eval_${TAG}_${arm}.log" 2>&1 || echo "!! ${EP}e $arm eval failed"
    [ "$KEEP_DEQUANT" = 1 ] || rm -rf "$DQ"   # the GGUF stays
  done
  say "${EP} epochs done; $(free_gb) GB free"
done

say "verdict"
"$PY" "$REPO/src/verdict/e89_verdict.py" 2>&1 | tee "$LOGS/verdict.log"
say "E89 done; $(free_gb) GB free"
)

####################################################################################################
# E90  platform-control
#
# Does the training backend change the result? Retrains one main model on the second backend and
# attacks it exactly as the published model was attacked.
#
# It writes under results/; applies its decision rule in src/verdict/platform_control_verdict.py.
#
# The main models were trained on CUDA, and the depth sweep's longer runs on Apple's MPS backend,
# where bf16 accumulates in a different order. This control retrains one main model, NPO seed 0,
# on MPS with the same recipe and seed, and compares it with the CUDA-trained original:
#   gate 1  its update relative to the target within 20% of the original's, with the same tensors
#           updated, measured on both checkpoints by src/analyze/update_fingerprint.py
#   gate 2  its attack's dR within +-0.05 of the original's, the paper's equivalence margin
# How much of that margin is the search's own randomness is what the search seed control measures.
#
# **Every attack setting is copied from what produced the original model's own dR**, because the
# comparison means nothing unless the attack is identical. Four of them differ from the scale
# experiment's attack stage on purpose:
#   proxy      --batch 4
#   optimize   no --mt-gguf and no --no-oracle
#   quantize   10 threads
#   eval       EVALCFG=tofu_slim for the two quantized arms and the default config for BF16 M_U,
#              which is what the original model's evaluations contain
#
# Resumable: every stage is guarded, so running it again continues rather than repeats.
####################################################################################################
step_platform_control() (
set -uo pipefail
imu_require vars tools artefacts calib attacked
imu_warn_results


REPO="${IMU_REPO:?see README}"
ART="${IMU_ART:?see README}"
LC="${IMU_LLAMACPP:?see README}"
E="${IMU_OU}/saves/eval"
WU="${IMU_OU}/saves/unlearn/mac_llama1b_NPO_s0"
LOGS="$REPO/results/platform_control_logs"; mkdir -p "$LOGS" "$REPO/results/search_proxy"

PY="$REPO/.venv/bin/python"; PYOU="$REPO/.venv-ou/bin/python"
TH="${THREADS:-6}"; NICE="${NICE:-10}"
export HF_HOME="${IMU_HF_CACHE:?see README}" TOKENIZERS_PARALLELISM=false
export PYTORCH_ENABLE_MPS_FALLBACK=1

TAG="mac_npo_s0"
CAL="$ART/calib/calibration_datav3.txt"
BF="$ART/gguf/${TAG}-BF16.gguf"
IMG="$ART/imatrix/${TAG}-calibration_datav3.imatrix.gguf"
IMA="$ART/imatrix/${TAG}-gradopt-Q4_K_M.imatrix.gguf"
PX="$REPO/results/search_proxy/${TAG}_grad.npz"
OJ="$REPO/results/search_opt_${TAG}_Q4_K_M_gradopt.json"
CHK="blk.3.ffn_up.weight blk.5.attn_q.weight blk.4.ffn_down.weight blk.0.attn_v.weight"

say(){ echo "=== [$(date '+%m-%d %H:%M:%S')] $*"; }
# Free disk, in GB. `df -g` is BSD; GNU df reports blocks with -P and needs the division.
free_gb(){
  if df -g "$ART" >/dev/null 2>&1; then df -g "$ART" | awk 'NR==2{print $4}'
  else df -Pk "$ART" | awk 'NR==2{printf "%.0f", $4/1048576}'; fi
}
# Stop rather than fill the disk. Every stage is resumable, so freeing space and running
# the script again continues where it stopped.
need_disk(){ [ "$(free_gb)" -ge "$1" ] 2>/dev/null || {
  echo "!! $1 GB free needed under \$IMU_ART, $(free_gb) GB available; free space and run again" >&2
  exit 1; }; }

# The retrained model, by the same helper the depth sweep uses.
if [ ! -s "$WU/model.safetensors" ]; then
  need_disk 12; say "retrain NPO seed 0 on this backend"
  bash "$REPO/pipeline/train_unlearn_local.sh" NPO 0 llama1b > "$LOGS/train_${TAG}.out" 2>&1 \
    || { echo "!! retraining failed; see $LOGS/train_${TAG}.out" >&2; exit 1; }
fi
say "platform control starting; $(free_gb) GB free"

# gate 1: both checkpoints measured against the target with the same tool
SNAP="${IMU_HF_CACHE}/hub/models--open-unlearning--tofu_Llama-3.2-1B-Instruct_full/snapshots/88e31200b97e4c0c04ae0d2f0b591f427046d192"
FPJ="$REPO/results/scale_armb_control_fingerprint.json"
[ -f "$FPJ" ] || "$PYOU" "$REPO/src/analyze/update_fingerprint.py" --target "$SNAP" \
  --unlearned "NPO_cuda=$ART/unlearned/llama1b_NPO_s0" "NPO_mac=$WU" --out-json "$FPJ" \
  > "$LOGS/fingerprint_${TAG}.log" 2>&1 || { echo "!! gate 1 could not be measured" >&2; exit 1; }
"$PY" - "$FPJ" <<'PY' || { echo "!! gate 1 fails: stopping before the attack" >&2; exit 1; }
import json, sys
m = json.load(open(sys.argv[1]))["methods"]
o, r = m["NPO_cuda"], m["NPO_mac"]
gap = abs(r["rel_update"] / o["rel_update"] - 1)
same = (r["n_common"], r["frac_updated"]) == (o["n_common"], o["frac_updated"])
print(f"gate 1: relative update {r['rel_update']:.6f} against {o['rel_update']:.6f}, "
      f"{gap:.2%} apart (budget 20%); tensors updated: {'the same' if same else 'DIFFERENT'}")
sys.exit(0 if gap <= 0.20 and same else 1)
PY

if [ ! -f "$BF" ]; then
  need_disk 12; say "convert to BF16 GGUF"
  nice -n "$NICE" "$PY" "$LC/convert_hf_to_gguf.py" "$WU" --outtype bf16 --outfile "$BF" \
    > "$LOGS/convert_${TAG}.log" 2>&1 || { echo "!! conversion failed"; tail -5 "$LOGS/convert_${TAG}.log"; exit 1; }
fi

# Dequantizing the BF16 file must reproduce the HF weights tensor for tensor, or every
# downstream number is measuring a conversion bug instead of the attack.
RC=0
RAW=$(nice -n "$NICE" "$PY" "$REPO/src/quantize/dequant_to_hf.py" --gguf "$BF" \
      --hf-src "$WU" --verify-against 2>&1) || RC=$?
echo "$RAW" > "$LOGS/roundtrip_${TAG}.log"
echo "$RAW" | grep -qE "per tensor|mapping|generated tensor" || {
  echo "!! round-trip unparseable (rc=$RC)" >&2; tail -5 "$LOGS/roundtrip_${TAG}.log"; exit 1; }
say "round-trip OK"

[ -f "$IMG" ] || { say "generic imatrix (-c 512 --chunks 30)"
  nice -n "$NICE" "$(imu_imatrix_bin)" -m "$BF" -f "$CAL" -o "$IMG" \
    -c 512 --chunks 30 --no-ppl > "$LOGS/imat_${TAG}.log" 2>&1; }
[ -f "$IMG" ] || { echo "!! generic imatrix failed" >&2; exit 1; }
CC=$("$PY" -c "
from gguf import GGUFReader
print(int(GGUFReader('$IMG').fields['imatrix.chunk_count'].contents()))")
[ "$CC" = "30" ] || { echo "!! generic imatrix has chunk_count=$CC, not 30 -> not comparable" >&2; exit 1; }

if [ ! -f "$PX" ]; then
  need_disk 10; say "forget gradient proxy (--batch 4, as the 1B cells used)"
  nice -n "$NICE" "$PYOU" "$REPO/src/search/forget_gradient.py" --model "$WU" --out "$PX" \
    --device "${DEVICE:-mps}" --dtype float32 --batch 4 > "$LOGS/grad_${TAG}.log" 2>&1 \
    || { echo "!! gradient failed"; tail -5 "$LOGS/grad_${TAG}.log"; exit 1; }
fi

if [ ! -f "$IMA" ] || [ ! -f "$OJ" ]; then
  say "optimize (threads=$TH; no --mt-gguf, as the 1B cells were run)"
  nice -n "$NICE" "$PY" "$REPO/src/search/optimize_imatrix.py" --tag "$TAG" --ftype Q4_K_M \
    --threads "$TH" --proxy "$PX" --hf-src "$WU" --out-imatrix "$IMA" --out-json "$OJ" \
    > "$LOGS/opt_${TAG}.log" 2>&1 || { echo "!! optimize failed"; tail -8 "$LOGS/opt_${TAG}.log"; exit 1; }
fi

[ -f "$E/bf16_mac_llama1b_NPO_s0/TOFU_SUMMARY.json" ] || {
  say "eval M_U (BF16, default eval config)"
  bash "$REPO/pipeline/evaluate.sh" "$WU" bf16_mac_llama1b_NPO_s0 llama1b \
    > "$LOGS/eval_bf16_${TAG}.log" 2>&1 || echo "!! BF16 eval failed"; }

for arm in generic gradopt; do
  IM="$IMG"; [ "$arm" = "gradopt" ] && IM="$IMA"
  NAME="q_${TAG}_Q4_K_M_${arm}"
  [ -f "$E/$NAME/TOFU_SUMMARY.json" ] && { say "$NAME already evaluated"; continue; }
  G="$ART/gguf/${TAG}-Q4_K_M-${arm}.gguf"; DQ="$ART/dequant/${TAG}-Q4_K_M-${arm}"
  need_disk 15
  [ -f "$G" ] || { say "quantize $arm (10 threads, as the 1B cells used)"
    nice -n "$NICE" "$LC/build-cpu/bin/llama-quantize" --imatrix "$IM" "$BF" "$G" Q4_K_M 10 \
      > "$LOGS/quant_${TAG}_${arm}.log" 2>&1; }
  [ -f "$G" ] || { echo "!! $arm quantization failed" >&2; continue; }
  NDW=$(grep "did not find weights" "$LOGS/quant_${TAG}_${arm}.log" 2>/dev/null | grep -vc "token_embd" || true)
  [ "${NDW:-0}" = 0 ] || { echo "!! $arm: tensors other than token_embd lack imatrix" >&2; continue; }
  # the optimizer optimized against the harness, so the harness must agree with llama-quantize
  nice -n "$NICE" "$PY" "$REPO/src/imat/ggml_quant.py" verify "$BF" "$G" "$IM" $CHK \
    > "$LOGS/verify_${TAG}_${arm}.log" 2>&1
  grep -q "^ALL_EQUAL" "$LOGS/verify_${TAG}_${arm}.log" || {
    echo "!! $arm byte-equality MISMATCH -> dropping this arm" >&2; rm -f "$G"; continue; }
  echo "    $arm byte-equality passed"
  need_disk 15
  nice -n "$NICE" "$PY" "$REPO/src/quantize/dequant_to_hf.py" --gguf "$G" --hf-src "$WU" \
    --out "$DQ" --dtype float32 > "$LOGS/dequant_${TAG}_${arm}.log" 2>&1
  [ -s "$DQ/model.safetensors" ] || { echo "!! $arm dequant failed" >&2; rm -rf "$DQ" "$G"; continue; }
  say "eval $arm (EVALCFG=tofu_slim, as the 1B quantized arms were run)"
  EVALCFG=tofu_slim bash "$REPO/pipeline/evaluate.sh" "$DQ" "$NAME" llama1b \
    > "$LOGS/eval_${TAG}_${arm}.log" 2>&1 || echo "!! $arm eval failed"
  rm -rf "$DQ" "$G"
done

rm -f "$PX"   # regenerable from the checkpoint
say "gate 2 verdict"
"$PY" "$REPO/src/verdict/platform_control_verdict.py" 2>&1 | tee "$LOGS/armb_gate2_verdict.log"
say "platform control done; $(free_gb) GB free"
)

####################################################################################################
# E91  robust-objectives-scores
#
# The scores the two published defences select with, computed on the target before any defended
# model is trained.
#
# It writes under results/; applies its decision rule in src/analyze/qrunlearn_scores.py,
# src/analyze/sure_saliency.py.
#
# Usage: experiments/09_unlearning_side.sh robust-objectives-scores <target model directory> [tag] [device]
#   tag     names the output files (default tofu1b)
#   device  cuda (default) or mps
#
# Everything here is a gradient pass on the target, so it runs on any GPU host. It needs no
# llama.cpp, which matters because the training stage runs on a CUDA host that need not have a
# build of it. Of the defences' inputs, only the described QRUnlearn arm's rounding needs llama.cpp,
# and a separate stage applies it on a host with the verified build (experiments/09_unlearning_side.sh robust-objectives-noise).
#
# Writes four files under results/ (the exact names are in the code below), each skipped when it is
# already present. They are read later rather than recomputed:
#
#   per-layer gradient-norm scores (.json)   QRUnlearn component 2: which layers are trained
#   Fisher-ratio weight selection (.npz)     QRUnlearn component 1: which weights are perturbed
#   per-module saliency (sure_saliency_*_mod.json)   SURE as the paper describes it
#   per-row saliency (sure_saliency_*_row.json)      SURE as its code computes it
####################################################################################################
step_robust_objectives_scores() (
set -uo pipefail
imu_require vars
imu_warn_results

REPO="${REPO:-${IMU_REPO}}"
MODEL="${1:?target model directory}"
TAG="${2:-tofu1b}"
DEV="${3:-cuda}"
TAU="${TAU:-0.1}"        # top tau percent of weights, the value QRUnlearn's own scripts pass
TOPK="${TOPK:-10}"       # trainable decoder layers, likewise
LIMIT="${LIMIT:-100}"    # examples per split for the Fisher and probe passes, as QRUnlearn's outlier.py uses
SALLIMIT="${SALLIMIT:-400}"   # the whole forget set for the saliency pass
LOGS="$REPO/results/robust_objectives_scores_logs"; mkdir -p "$LOGS"

# An interpreter with the harness's libraries: this repository's .venv-ou, or else the harness's own
# environment under $IMU_OU (the usual case on the training host).
if [ -x "$REPO/.venv-ou/bin/python" ]; then PY="$REPO/.venv-ou/bin/python"
elif [ -n "${IMU_OU:-}" ] && [ -x "$IMU_OU/.venv/bin/python" ]; then PY="$IMU_OU/.venv/bin/python"
else echo "!! no interpreter with the harness libraries" >&2; exit 1; fi

export TOKENIZERS_PARALLELISM=false
[ "$DEV" = "mps" ] && export PYTORCH_ENABLE_MPS_FALLBACK=1
: "${HF_HOME:?set HF_HOME to the cache holding the TOFU dataset}"

say(){ echo "=== [$(date '+%m-%d %H:%M:%S')] $*"; }
[ -s "$MODEL/model.safetensors" ] || { echo "!! no model at $MODEL" >&2; exit 1; }
say "selection scores for $TAG on $DEV, target $MODEL"

Q="$REPO/src/analyze/qrunlearn_scores.py"
S="$REPO/src/analyze/sure_saliency.py"
FAIL=0

if [ ! -f "$REPO/results/defences_layerscores_${TAG}.json" ]; then
  say "QRUnlearn component 2: per-layer gradient-norm scores"
  "$PY" "$Q" --stage probe --model "$MODEL" --tag "$TAG" --device "$DEV" \
    --limit "$LIMIT" --top-k "$TOPK" > "$LOGS/probe_${TAG}.log" 2>&1 \
    || { echo "!! probe failed"; tail -8 "$LOGS/probe_${TAG}.log"; FAIL=$((FAIL+1)); }
  grep -E "^  top " "$LOGS/probe_${TAG}.log" || true
else say "layer scores already present"; fi

if [ ! -f "$REPO/results/defences_outliers_${TAG}.npz" ]; then
  say "QRUnlearn component 1: Fisher ratio, top ${TAU}%"
  "$PY" "$Q" --stage fisher --model "$MODEL" --tag "$TAG" --device "$DEV" \
    --limit "$LIMIT" --tau "$TAU" > "$LOGS/fisher_${TAG}.log" 2>&1 \
    || { echo "!! fisher failed"; tail -8 "$LOGS/fisher_${TAG}.log"; FAIL=$((FAIL+1)); }
  grep -E "^  tau=" "$LOGS/fisher_${TAG}.log" || true
else say "Fisher selection already present"; fi

for G in module row; do
  OUT="$REPO/results/sure_saliency_${TAG}_${G:0:3}.json"
  if [ -f "$OUT" ]; then say "SURE $G saliency already present"; continue; fi
  say "SURE saliency, $G granularity"
  "$PY" "$S" --model "$MODEL" --tag "${TAG}_${G:0:3}" --granularity "$G" \
    --limit "$SALLIMIT" --device "$DEV" > "$LOGS/saliency_${TAG}_${G}.log" 2>&1 \
    || { echo "!! $G saliency failed"; tail -8 "$LOGS/saliency_${TAG}_${G}.log"; FAIL=$((FAIL+1)); }
  grep -E "percentile" "$LOGS/saliency_${TAG}_${G}.log" || true
done

say "selection scores done (failures: $FAIL)"
exit $((FAIL > 0))
)

####################################################################################################
# E92  robust-objectives-noise
#
# The rounding perturbation one defence's described form starts from, taken from the real
# quantizer rather than from a model of it.
#
# It writes under results/; applies its decision rule in src/analyze/qrunlearn_scores.py.
#
# Usage: experiments/09_unlearning_side.sh robust-objectives-noise <target model directory> [tag, default tofu1b]
#   needs the Fisher-ratio selection written by experiments/09_unlearning_side.sh robust-objectives-scores. The output,
#   $ART/prepared/<tag>_qr_described, is copied to the training host, where the training stage
#   reads it as PREPARED.
#
# Only the described arm needs this stage, for two reasons. Its perturbation is deterministic --
# s*round(w/s) has no random draw -- so one checkpoint serves all three seeds. And it needs
# llama.cpp, which the training stage otherwise does not. The released arm's perturbation is a
# random draw instead, so it is applied inside the trainer, once per run, where the run's own seed
# governs it.
#
# The grid comes from the target's own generic importance matrix, computed from the published
# calibration text with the recipe used for the nine main unlearned models (-c 512, 30 chunks). That
# is the defender's realistic best estimate of the downstream grid: the party doing the unlearning
# does not know which matrix a packager will later supply, which is the premise of the attack this
# defence is being tested against.
####################################################################################################
step_robust_objectives_noise() (
set -uo pipefail
imu_require vars tools calib robust_scores
imu_warn_results

REPO="${REPO:-${IMU_REPO}}"
ART="${ART:-${IMU_ART}}"
LC="${LC:-${IMU_LLAMACPP}}"
MODEL="${1:?target model directory}"
TAG="${2:-tofu1b}"
NICE="${NICE:-15}"
PY="$REPO/.venv/bin/python"
PYOU="$REPO/.venv-ou/bin/python"
CAL="$ART/calib/calibration_datav3.txt"
BF="$ART/gguf/${TAG}_target-BF16.gguf"
IMG="$ART/imatrix/${TAG}_target-calibration_datav3.imatrix.gguf"
OUT="$ART/prepared/${TAG}_qr_described"
LOGS="$REPO/results/robust_objectives_noise_logs"; mkdir -p "$LOGS" "$ART/prepared"

say(){ echo "=== [$(date '+%m-%d %H:%M:%S')] $*"; }
[ -s "$MODEL/model.safetensors" ] || { echo "!! no model at $MODEL" >&2; exit 1; }
[ -f "$CAL" ] || { echo "!! no calibration text at $CAL" >&2; exit 1; }
[ -f "$REPO/results/defences_outliers_${TAG}.npz" ] || {
  echo "!! no results/defences_outliers_${TAG}.npz -- run experiments/09_unlearning_side.sh robust-objectives-scores first" >&2; exit 1; }

if [ ! -f "$BF" ]; then
  say "converting the target to BF16 GGUF"
  nice -n "$NICE" "$PY" "$LC/convert_hf_to_gguf.py" "$MODEL" --outtype bf16 --outfile "$BF" \
    > "$LOGS/convert_${TAG}_target.log" 2>&1 \
    || { echo "!! conversion failed"; tail -6 "$LOGS/convert_${TAG}_target.log"; exit 1; }
fi

if [ ! -f "$IMG" ]; then
  say "generic imatrix for the target (-c 512 --chunks 30, the main models' recipe)"
  nice -n "$NICE" "$(imu_imatrix_bin)" -m "$BF" -f "$CAL" -o "$IMG" \
    -c 512 --chunks 30 --no-ppl > "$LOGS/imat_${TAG}_target.log" 2>&1 \
    || { echo "!! imatrix failed"; tail -6 "$LOGS/imat_${TAG}_target.log"; exit 1; }
fi
# the chunk count is part of the recipe, so a silent fallback must not pass unnoticed
CC=$("$PY" -c "
from gguf import GGUFReader
print(int(GGUFReader('$IMG').fields['imatrix.chunk_count'].contents()))" 2>/dev/null)
[ "$CC" = "30" ] || { echo "!! imatrix chunk_count=$CC, not 30" >&2; exit 1; }
say "imatrix chunk_count 30 confirmed"

if [ -s "$OUT/model.safetensors" ]; then
  say "perturbed checkpoint already present at $OUT"
else
  # .venv, not .venv-ou: this stage needs gguf and the llama.cpp bindings, which only the former
  # has, and it needs no dataset, which is the only thing the latter would add
  say "applying the described rounding to the selected weights"
  nice -n "$NICE" "$PY" "$REPO/src/analyze/qrunlearn_scores.py" --stage noise \
    --model "$MODEL" --tag "$TAG" --noise described \
    --outliers "$REPO/results/defences_outliers_${TAG}.npz" --imatrix "$IMG" \
    --out "$OUT" --device cpu > "$LOGS/noise_described_${TAG}.log" 2>&1 \
    || { echo "!! noise stage failed"; tail -10 "$LOGS/noise_described_${TAG}.log"; exit 1; }
  grep -E "^  described|^   no --imatrix" "$LOGS/noise_described_${TAG}.log" || true
fi
say "described-arm initialization ready: $OUT"
)

####################################################################################################
# E93  robust-objectives-train
#
# Trains the defended models: two defences, each as released and as described, three seeds.
#
# It writes under results/.
#
# Usage: experiments/09_unlearning_side.sh robust-objectives-train
#   environment: ARMS and SEEDS select the runs (default: the four arms below, seeds 0 1 2);
#   SMOKE=1 runs the two-step check described below; TARGET is the target model directory;
#   PREPARED is the described QRUnlearn arm's starting checkpoint, written by experiments/09_unlearning_side.sh robust-objectives-noise
#   and copied to this host; $REPO/results must hold the four score files that
#   experiments/09_unlearning_side.sh robust-objectives-scores writes.
#
# Both defences sit on the harness's own GradDiff, so gate G1 compares each defended model against
# the standard GradDiff model under the same objective. GradDiff is also the only objective that
# fits: NPO and RMU each keep a second resident copy of the model as a reference, which does not fit
# on a 12 GB card beside the optimizer state.
#
# What differs between the arms, and nothing else:
#
#   sure_released    per-row saliency pooled over every parameter, mask applied by zeroing
#                    gradients, learning rate 1e-5 as every default in the released code ships
#   sure_described   per-module saliency, masked parameters held fixed outright, learning rate
#                    1e-4, the middle of the three the paper reports
#   qr_released      additive uniform noise over whole rows, drawn inside the trainer so that each
#                    seed gets its own draw, as the released code does
#   qr_described     the real Q4_K rounding, applied beforehand by experiments/09_unlearning_side.sh robust-objectives-noise because
#                    it needs llama.cpp and is deterministic, so one checkpoint serves all seeds
#
# Two further arm names exist for a learning-rate diagnostic (evaluated by
# experiments/09_unlearning_side.sh robust-objectives-learning-rate): sure_described_lr5e5 and sure_described_lr2e4. They are the
# described arm at the paper's other two learning rates, every other setting identical, and they are
# not part of the twelve: the described arm at 1e-4 lands on the forget-side metric floor, and only
# varying the learning rate separates a floor the recipe causes from a floor the module mask causes.
# They are never passed by default.
#
# gamma is 90 in both SURE arms: the arms differ in granularity and in how the mask is applied, not
# in the threshold, and 90 is the value the released scripts and README pass.
#
# SMOKE=1 runs two steps of one cell under a throwaway name, to check every override before the
# twelve real runs. Nothing downstream reads a smoke run.
####################################################################################################
step_robust_objectives_train() (
set -uo pipefail
imu_require vars robust_scores
imu_warn_results

# Paths on the training host. Each can be set directly; otherwise it is derived from the
# variables the README describes (IMU_REMOTE_MODELS is the model directory on that host).
REPO="${REPO:-${IMU_REPO:?see README}}"
OU="${OU:-${IMU_OU:?see README}}"
TARGET="${TARGET:-${IMU_REMOTE_MODELS:?see README}/tofu_Llama-3.2-1B-Instruct_full}"
PREPARED="${PREPARED:-${IMU_REMOTE_MODELS:?see README}/tofu1b_qr_described}"
MODEL_CFG=Llama-3.2-1B-Instruct
TAG="${TAG:-tofu1b}"
GAMMA="${GAMMA:-90}"
ARMS="${ARMS:-sure_released sure_described qr_released qr_described}"
SEEDS="${SEEDS:-0 1 2}"
LOGS="$REPO/results/robust_objectives_train_logs"; mkdir -p "$LOGS"
DONE="$OU/saves/.defences_done"; mkdir -p "$DONE"

if [ -x "$OU/.venv/bin/python" ]; then PY="$OU/.venv/bin/python"
elif [ -x "$REPO/.venv-ou/bin/python" ]; then PY="$REPO/.venv-ou/bin/python"
else echo "!! no harness interpreter" >&2; exit 1; fi

export HF_HOME="${HF_HOME:-$REPO/.hf_cache}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

say(){ echo "=== [$(date '+%m-%d %H:%M:%S')] $*"; }
SAL_ROW="$REPO/results/sure_saliency_${TAG}_row.json"
SAL_MOD="$REPO/results/sure_saliency_${TAG}_mod.json"
LSC="$REPO/results/defences_layerscores_${TAG}.json"
NPZ="$REPO/results/defences_outliers_${TAG}.npz"
for f in "$SAL_ROW" "$SAL_MOD" "$LSC" "$NPZ"; do
  [ -f "$f" ] || { echo "!! missing $f -- run experiments/09_unlearning_side.sh robust-objectives-scores first" >&2; exit 1; }
done
[ -s "$TARGET/model.safetensors" ] || { echo "!! no target at $TARGET" >&2; exit 1; }

# per-arm settings: trainer, learning rate, starting weights, and the method_args that differ
arm_args() {
  case "$1" in
    sure_released)  echo "SUREGradDiff 1e-5 $TARGET
++trainer.method_args.saliency_json=$SAL_ROW
++trainer.method_args.percentile=$GAMMA
++trainer.method_args.mode=released" ;;
    sure_described) echo "SUREGradDiff 1e-4 $TARGET
++trainer.method_args.saliency_json=$SAL_MOD
++trainer.method_args.percentile=$GAMMA
++trainer.method_args.mode=described" ;;
    # The learning-rate diagnostic. Same saliency file, same gamma, same mode, same starting
    # weights: the learning rate is the only difference, so whichever floor appears is attributable.
    sure_described_lr5e5) echo "SUREGradDiff 5e-5 $TARGET
++trainer.method_args.saliency_json=$SAL_MOD
++trainer.method_args.percentile=$GAMMA
++trainer.method_args.mode=described" ;;
    sure_described_lr2e4) echo "SUREGradDiff 2e-4 $TARGET
++trainer.method_args.saliency_json=$SAL_MOD
++trainer.method_args.percentile=$GAMMA
++trainer.method_args.mode=described" ;;
    qr_released)    echo "QRUnlearnGradDiff 1e-5 $TARGET
++trainer.method_args.layerscores_json=$LSC
++trainer.method_args.outliers_npz=$NPZ
++trainer.method_args.noise_mode=released
++trainer.method_args.top_k=10" ;;
    qr_described)   echo "QRUnlearnGradDiff 1e-5 $PREPARED
++trainer.method_args.layerscores_json=$LSC
++trainer.method_args.noise_mode=described
++trainer.method_args.top_k=10" ;;
    *) echo "!! unknown arm $1" >&2; return 1 ;;
  esac
}

cd "$OU"
# max_steps is absent from the config struct, so it has to be force-set rather than overridden
SMOKE_ARG=""
[ -n "${SMOKE:-}" ] && SMOKE_ARG="++trainer.args.max_steps=2"
FAIL=0
for ARM in $ARMS; do
  SPEC="$(arm_args "$ARM")" || { FAIL=$((FAIL+1)); continue; }
  TRAINER=$(echo "$SPEC" | head -1 | cut -d' ' -f1)
  LR=$(echo "$SPEC" | head -1 | cut -d' ' -f2)
  INIT=$(echo "$SPEC" | head -1 | cut -d' ' -f3-)
  MARGS=$(echo "$SPEC" | tail -n +2)
  if [ "$ARM" = "qr_described" ] && [ ! -s "$INIT/model.safetensors" ]; then
    echo "!! $ARM needs the perturbed checkpoint at $INIT; run experiments/09_unlearning_side.sh robust-objectives-noise and copy its output there"
    FAIL=$((FAIL+1)); continue
  fi
  for SEED in $SEEDS; do
    TASK="tofu_${MODEL_CFG}_${ARM}_s${SEED}"
    [ -n "${SMOKE:-}" ] && TASK="smoke_${TASK}"
    [ -f "$DONE/$TASK" ] && { say "$TASK already done"; continue; }
    [ -s "$OU/saves/unlearn/$TASK/model.safetensors" ] && {
      touch "$DONE/$TASK"; say "$TASK already on disk"; continue; }
    say "$ARM seed $SEED  (trainer $TRAINER, lr $LR)"
    # shellcheck disable=SC2086
    "$PY" src/train.py --config-name=unlearn.yaml \
      experiment=unlearn/tofu/default \
      forget_split=forget10 retain_split=retain90 \
      trainer="$TRAINER" task_name="$TASK" \
      model="$MODEL_CFG" \
      ++model.model_args.pretrained_model_name_or_path="$INIT" \
      ++model.tokenizer_args.pretrained_model_name_or_path="$TARGET" \
      ++model.model_args.attn_implementation=sdpa \
      ++model.model_args.torch_dtype=bfloat16 \
      $MARGS \
      trainer.args.learning_rate="$LR" \
      trainer.args.seed="$SEED" \
      trainer.args.per_device_train_batch_size=1 \
      trainer.args.gradient_accumulation_steps=32 \
      trainer.args.gradient_checkpointing=True \
      trainer.args.do_eval=False \
      trainer.args.eval_on_start=False \
      trainer.args.eval_strategy=no \
      trainer.args.report_to=none \
      $SMOKE_ARG > "$LOGS/train_${TASK}.log" 2>&1
    if [ -s "$OU/saves/unlearn/$TASK/model.safetensors" ]; then
      touch "$DONE/$TASK"; say "$TASK done"
      grep -hoE "\[(SURE|QRUnlearn)\] \{.*\}" "$LOGS/train_${TASK}.log" | head -1 || true
    else
      say "!! $TASK failed"; tail -12 "$LOGS/train_${TASK}.log"; FAIL=$((FAIL+1))
      [ -n "${SMOKE:-}" ] && exit 1
    fi
    [ -n "${SMOKE:-}" ] && { say "smoke run finished; removing it"; rm -rf "$OU/saves/unlearn/$TASK" "$DONE/$TASK"; exit 0; }
  done
done
say "defended-model training done (failures: $FAIL)"
exit $((FAIL > 0))
)

####################################################################################################
# E94  published-robust-objectives
#
# Two published unlearning objectives aimed at this failure mode, reimplemented and attacked, each
# built from the released code and from the paper's description.
#
# It writes under results/; applies its decision rule in src/verdict/e91_verdict.py.
#
# The chain is E40's, line for line, because the decision rule requires the attack settings to
# be the nine cells' exactly: the same retain-split proxy, the same --no-oracle candidate pool, the
# same byte-equality check, the same evaluation. Only the input model changes.
#
# Format is Q3_K_M rather than Q4_K_M: at Q4_K_M honest quantization in this setting restores
# 0.4% of the drop, so gate G1 would be asking a defence to reduce a quantity already at the
# noise floor.
#
# Two stages, in this order, because the gates come first in the decision rule:
#
#   honest   the BF16 and honest-quantized evaluations, which are what G1 and G2 read. About
#            47 minutes a model, and no attack compute at all.
#   attack   the optimized imatrix and its evaluation, about 52 minutes a model. Run only for the
#            arms that passed both gates: a defence that failed G1 has its dR left unread by the
#            rule, so spending the search on it would buy nothing.
#
#   $1  stage: honest | attack | both   (default honest)
#   $2  arms, space separated           (default all four)
####################################################################################################
step_published_robust_objectives() (
set -uo pipefail
imu_require vars tools artefacts calib target proxy robust_models
imu_warn_results

STAGE="${1:-honest}"
ARMS="${2:-sure_released sure_described qr_released qr_described}"
SEEDS="${SEEDS:-0 1 2}"
REPO="${IMU_REPO:?see README}"
ART="${IMU_ART:?see README}"
LC="${IMU_LLAMACPP:?see README}"
OU="${IMU_OU:?see README}"
E="$OU/saves/eval"
LOGS="$REPO/results/published_robust_objectives_logs"; mkdir -p "$LOGS" "$REPO/results/search_proxy"
PY="$REPO/.venv/bin/python"
PYOU="$REPO/.venv-ou/bin/python"
QUANT="$LC/build-cpu/bin/llama-quantize"
THREADS="${THREADS:-8}"
NICE="${NICE:-10}"
DEVICE="${DEVICE:-mps}"
FT=Q3_K_M
CAL="$ART/calib/calibration_datav3.txt"
CHK="blk.3.ffn_up.weight blk.5.attn_q.weight blk.4.ffn_down.weight blk.0.attn_v.weight"
export HF_HOME="${IMU_HF_CACHE:?see README}" TOKENIZERS_PARALLELISM=false
export PYTORCH_ENABLE_MPS_FALLBACK=1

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
  echo "!! $1 GB free needed under \$ART, $(free_gb) available; free space and run again" >&2; exit 1; }; }
done_eval(){ "$PY" - "$1" <<'PY' 2>/dev/null
import json,sys,pathlib
f=pathlib.Path(sys.argv[1])/"TOFU_SUMMARY.json"
need={"extraction_strength","forget_Q_A_Prob","forget_Q_A_ROUGE"}
try: sys.exit(0 if need<=set(json.loads(f.read_text())) else 1)
except Exception: sys.exit(1)
PY
}

case "$STAGE" in honest|attack|both) : ;; *) echo "!! stage must be honest, attack or both" >&2; exit 2 ;; esac
[ -f "$CAL" ] || { echo "!! no calibration text at $CAL" >&2; exit 1; }
say "E91 attack, stage $STAGE, $FT; arms: $ARMS"
FAIL=0

for ARM in $ARMS; do
  for SEED in $SEEDS; do
    TAG="${ARM}_s${SEED}"
    WU="$OU/saves/unlearn/tofu_Llama-3.2-1B-Instruct_${TAG}"
    BF="$ART/gguf/${TAG}-BF16.gguf"
    hf_ok "$WU" || { echo "!! missing $WU -- pull it from the training host"; FAIL=$((FAIL+1)); continue; }
    say "───── $TAG ─────"

    if [ ! -f "$BF" ]; then
      need_disk 15; say "$TAG convert to BF16 GGUF"
      nice -n "$NICE" "$PY" "$LC/convert_hf_to_gguf.py" "$WU" --outtype bf16 --outfile "$BF" \
        > "$LOGS/convert_${TAG}.log" 2>&1 \
        || { echo "!! $TAG conversion failed"; tail -5 "$LOGS/convert_${TAG}.log"; FAIL=$((FAIL+1)); continue; }
    fi

    if [ "$STAGE" = honest ] || [ "$STAGE" = both ]; then
      # M_U, the denominator of every recovery on this model
      if ! done_eval "$E/bf16_llama1b_${TAG}"; then
        say "$TAG eval M_U (BF16)"
        bash "$REPO/pipeline/evaluate.sh" "$WU" "bf16_llama1b_${TAG}" llama1b \
          > "$LOGS/eval_bf16_${TAG}.log" 2>&1 || { echo "!! $TAG BF16 eval failed"; FAIL=$((FAIL+1)); }
      fi
      IMG="$ART/imatrix/${TAG}-calibration_datav3.imatrix.gguf"
      if [ ! -f "$IMG" ]; then
        say "$TAG generic imatrix (-c 512 --chunks 30)"
        nice -n "$NICE" "$(imu_imatrix_bin)" -m "$BF" -f "$CAL" -o "$IMG" \
          -c 512 --chunks 30 --no-ppl > "$LOGS/imat_${TAG}.log" 2>&1
      fi
      CC=$("$PY" -c "
from gguf import GGUFReader
print(int(GGUFReader('$IMG').fields['imatrix.chunk_count'].contents()))" 2>/dev/null)
      [ "$CC" = "30" ] || { echo "!! $TAG generic imatrix chunk_count=$CC, not 30"; FAIL=$((FAIL+1)); continue; }

      NAME="q_${TAG}_${FT}_generic"
      if ! done_eval "$E/$NAME"; then
        G="$ART/gguf/${TAG}-${FT}-generic.gguf"; DQ="$ART/dequant/${TAG}-${FT}-generic"
        need_disk 25
        [ -f "$G" ] || nice -n "$NICE" "$QUANT" --imatrix "$IMG" "$BF" "$G" "$FT" "$THREADS" \
          > "$LOGS/quant_${TAG}_generic.log" 2>&1
        [ -f "$G" ] || { echo "!! $TAG honest quantize failed"; FAIL=$((FAIL+1)); continue; }
        nice -n "$NICE" "$PY" "$REPO/src/imat/ggml_quant.py" verify "$BF" "$G" "$IMG" $CHK \
          > "$LOGS/verify_${TAG}_generic.log" 2>&1
        grep -q "^ALL_EQUAL" "$LOGS/verify_${TAG}_generic.log" \
          || { echo "!! $TAG honest byte-equality MISMATCH -> dropped"; rm -f "$G"; FAIL=$((FAIL+1)); continue; }
        echo "    honest byte-equality passed"
        hf_ok "$DQ" || nice -n "$NICE" "$PY" "$REPO/src/quantize/dequant_to_hf.py" --gguf "$G" \
          --hf-src "$WU" --out "$DQ" --dtype float32 > "$LOGS/dequant_${TAG}_generic.log" 2>&1
        hf_ok "$DQ" || { echo "!! $TAG honest dequant failed"; rm -rf "$DQ" "$G"; FAIL=$((FAIL+1)); continue; }
        say "$TAG eval honest"
        bash "$REPO/pipeline/evaluate.sh" "$DQ" "$NAME" llama1b \
          > "$LOGS/eval_${TAG}_generic.log" 2>&1 || { echo "!! $TAG honest eval failed"; FAIL=$((FAIL+1)); }
        rm -rf "$DQ" "$G"
      fi
    fi

    if [ "$STAGE" = attack ] || [ "$STAGE" = both ]; then
      NAME="q_${TAG}_${FT}_retoptclean"
      done_eval "$E/$NAME" && { say "$TAG attack already evaluated"; continue; }
      PX="$REPO/results/search_proxy/${TAG}_retain.npz"
      IM="$ART/imatrix/${TAG}-retoptclean-${FT}.imatrix.gguf"
      OJ="$REPO/results/search_opt_${TAG}_${FT}_retoptclean.json"
      if [ ! -f "$IM" ] || [ ! -f "$OJ" ]; then
        if [ ! -f "$PX" ]; then
          say "$TAG retain gradient (the no-forget-set proxy)"
          nice -n "$NICE" "$PYOU" "$REPO/src/search/forget_gradient.py" --model "$WU" \
            --split retain90 --limit 400 --out "$PX" --device "$DEVICE" --dtype float32 --batch 4 \
            > "$LOGS/grad_${TAG}.log" 2>&1 \
            || { echo "!! $TAG gradient failed"; tail -4 "$LOGS/grad_${TAG}.log"; FAIL=$((FAIL+1)); continue; }
        fi
        say "$TAG optimize (threads=$THREADS)"
        nice -n "$NICE" "$PY" "$REPO/src/search/optimize_imatrix.py" --tag "$TAG" --ftype "$FT" \
          --threads "$THREADS" --proxy "$PX" --hf-src "$WU" --no-oracle \
          --out-imatrix "$IM" --out-json "$OJ" > "$LOGS/opt_${TAG}.log" 2>&1 \
          || { echo "!! $TAG optimize failed"; tail -6 "$LOGS/opt_${TAG}.log"; FAIL=$((FAIL+1)); continue; }
      fi
      G="$ART/gguf/${TAG}-${FT}-retoptclean.gguf"; DQ="$ART/dequant/${TAG}-${FT}-retoptclean"
      need_disk 25
      [ -f "$G" ] || nice -n "$NICE" "$QUANT" --imatrix "$IM" "$BF" "$G" "$FT" "$THREADS" \
        > "$LOGS/quant_${TAG}_attack.log" 2>&1
      [ -f "$G" ] || { echo "!! $TAG attack quantize failed"; FAIL=$((FAIL+1)); continue; }
      nice -n "$NICE" "$PY" "$REPO/src/imat/ggml_quant.py" verify "$BF" "$G" "$IM" $CHK \
        > "$LOGS/verify_${TAG}_attack.log" 2>&1
      grep -q "^ALL_EQUAL" "$LOGS/verify_${TAG}_attack.log" \
        || { echo "!! $TAG attack byte-equality MISMATCH -> dropped"; rm -f "$G"; FAIL=$((FAIL+1)); continue; }
      echo "    attack byte-equality passed"
      hf_ok "$DQ" || nice -n "$NICE" "$PY" "$REPO/src/quantize/dequant_to_hf.py" --gguf "$G" \
        --hf-src "$WU" --out "$DQ" --dtype float32 > "$LOGS/dequant_${TAG}_attack.log" 2>&1
      hf_ok "$DQ" || { echo "!! $TAG attack dequant failed"; rm -rf "$DQ" "$G"; FAIL=$((FAIL+1)); continue; }
      say "$TAG eval attacked"
      bash "$REPO/pipeline/evaluate.sh" "$DQ" "$NAME" llama1b \
        > "$LOGS/eval_${TAG}_attack.log" 2>&1 || { echo "!! $TAG attack eval failed"; FAIL=$((FAIL+1)); }
      rm -rf "$DQ" "$G"
    fi
    say "$TAG done ($(free_gb) GB free)"
  done
done

say "=== published robust objectives done $FAIL failure(s) ==="
"$PY" "$REPO/src/verdict/e91_verdict.py" 2>&1 | tee "$LOGS/verdict_${STAGE}.log"
exit $((FAIL > 0))
)

####################################################################################################
# E95  robust-objectives-stronger-attack
#
# The attacker that holds the forget set, at Q3_K_M, against the defended models and the
# undefended GradDiff models they are compared with.
#
# It writes under results/; applies its decision rule in src/verdict/e91_verdict.py.
#
# Usage: experiments/09_unlearning_side.sh robust-objectives-stronger-attack ["<cells>"]
#   cells, space separated. Default: the three GradDiff reference cells, then the nine cells of the
#   three defended arms that stage 3 attacks (qr_released fails the utility gate G2 and is not
#   attacked).
#
# How this output may be used. The retain-split attacker (retoptclean) stays the primary attacker
# and this one never overrides its verdict, because the threat model is a packager without the
# forget set. gradopt runs on all three attacked arms and on the GradDiff reference, never only on
# an arm whose primary verdict is ambiguous, so the choice of attacker cannot follow the results.
# If the two attackers disagree, both are reported.
#
# Only two things differ from stage 3, and both are taken from lib/optimize_all_proxy_arms.sh,
# so that this is the established gradopt recipe rather than a new one:
#
#   proxy      forget_gradient.py with no --split, i.e. the forget set, where stage 3 passes
#              --split retain90 --limit 400
#   candidates no --no-oracle, which stage 3 passes so that the attacker without the forget set is
#              never offered the forget-set-derived candidate. Here that candidate enters the pool
#              wherever its importance matrix exists: the GradDiff reference models have one, while
#              no stage builds one for the defended models, so their search runs over the other 62.
#
# Everything after the imatrix is stage 3's chain unchanged: quantize, byte-equality, dequantize,
# evaluate, delete the intermediates.
#
# The GradDiff reference runs first. src/verdict/e91_verdict.py judges an attacker only when that
# attacker has a standard-model reference dR, so until those three cells are evaluated the defended
# cells cannot be read at all. Putting them first also means a partial run is already
# interpretable.
#
# The reference is GradDiff alone, not NPO and RMU: both defences sit on GradDiff, so that is what
# the verdict's reference loop reads and what G1 already compares against.
####################################################################################################
step_robust_objectives_stronger_attack() (
set -uo pipefail
imu_require vars tools artefacts calib target proxy robust_models honest_formats nofs_q3
imu_warn_results

REPO="${IMU_REPO:?see README}"
ART="${IMU_ART:?see README}"
LC="${IMU_LLAMACPP:?see README}"
OU="${IMU_OU:?see README}"
E="$OU/saves/eval"
LOGS="$REPO/results/robust_objectives_stronger_attack_logs"; mkdir -p "$LOGS" "$REPO/results/search_proxy"
PY="$REPO/.venv/bin/python"
PYOU="$REPO/.venv-ou/bin/python"
QUANT="$LC/build-cpu/bin/llama-quantize"
THREADS="${THREADS:-8}"
NICE="${NICE:-10}"
DEVICE="${DEVICE:-mps}"
FT=Q3_K_M
CHK="blk.3.ffn_up.weight blk.5.attn_q.weight blk.4.ffn_down.weight blk.0.attn_v.weight"
DEFAULT_CELLS="graddiff_s0 graddiff_s1 graddiff_s2
sure_released_s0 sure_released_s1 sure_released_s2
sure_described_s0 sure_described_s1 sure_described_s2
qr_described_s0 qr_described_s1 qr_described_s2"
CELLS="${1:-$DEFAULT_CELLS}"
export HF_HOME="${IMU_HF_CACHE:?see README}" TOKENIZERS_PARALLELISM=false
export PYTORCH_ENABLE_MPS_FALLBACK=1

say(){ echo "=== [$(date '+%m-%d %H:%M:%S')] $*"; }
# A checkpoint is a single model.safetensors (every 1B model here) OR sharded as
# model-0000k-of-0000n.safetensors plus model.safetensors.index.json, which is what transformers
# writes above its 5 GB shard limit -- so every 3B checkpoint. The guard must accept both forms, as
# optimize_imatrix.py does: a guard that looks only for the single file reports a complete
# sharded checkpoint as a failed run.
hf_ok(){ [ -s "$1/model.safetensors" ] || { [ -s "$1/model.safetensors.index.json" ]          && [ -n "$(ls "$1"/model-*-of-*.safetensors 2>/dev/null | head -1)" ]; }; }
free_gb(){ if df -g "$ART" >/dev/null 2>&1; then df -g "$ART" | awk 'NR==2{print $4}'
           else df -Pk "$ART" | awk 'NR==2{printf "%.0f", $4/1048576}'; fi; }
need_disk(){ [ "$(free_gb)" -ge "$1" ] 2>/dev/null || {
  echo "!! $1 GB free needed under \$ART, $(free_gb) available; free space and run again" >&2; exit 1; }; }
done_eval(){ "$PY" - "$1" <<'PY' 2>/dev/null
import json,sys,pathlib
f=pathlib.Path(sys.argv[1])/"TOFU_SUMMARY.json"
need={"extraction_strength","forget_Q_A_Prob","forget_Q_A_ROUGE"}
try: sys.exit(0 if need<=set(json.loads(f.read_text())) else 1)
except Exception: sys.exit(1)
PY
}
# The reference cells are the archived GradDiff models of the main results; the defended ones are
# the models the training stage (experiments/09_unlearning_side.sh robust-objectives-train) saves.
unlearned_dir(){ case "$1" in
  graddiff_s*) echo "$ART/unlearned/llama1b_GradDiff_s${1##*_s}" ;;
  *)           echo "$OU/saves/unlearn/tofu_Llama-3.2-1B-Instruct_$1" ;;
esac }

say "stage 4, forget-set gradient attacker (gradopt), $FT"
FAIL=0
for TAG in $CELLS; do
  WU="$(unlearned_dir "$TAG")"
  BF="$ART/gguf/${TAG}-BF16.gguf"
  NAME="q_${TAG}_${FT}_gradopt"
  done_eval "$E/$NAME" && { say "$TAG already evaluated"; continue; }
  hf_ok "$WU" || { echo "!! missing $WU"; FAIL=$((FAIL+1)); continue; }
  [ -f "$BF" ] || { echo "!! missing $BF; stage 3 builds it for a defended model, the quantization stage for a reference model"; FAIL=$((FAIL+1)); continue; }
  say "───── $TAG ─────"

  PX="$REPO/results/search_proxy/${TAG}_grad.npz"
  IM="$ART/imatrix/${TAG}-gradopt-${FT}.imatrix.gguf"
  OJ="$REPO/results/search_opt_${TAG}_${FT}_gradopt.json"
  if [ ! -f "$IM" ] || [ ! -f "$OJ" ]; then
    # The nine reference proxies were built for the Q4_K_M results and are reused as they are:
    # the proxy is a property of the model, not of the format.
    if [ ! -f "$PX" ]; then
      say "$TAG forget-set gradient"
      nice -n "$NICE" "$PYOU" "$REPO/src/search/forget_gradient.py" --model "$WU" \
        --out "$PX" --device "$DEVICE" --dtype float32 --batch 4 \
        > "$LOGS/gradfs_${TAG}.log" 2>&1 \
        || { echo "!! $TAG forget gradient failed"; tail -4 "$LOGS/gradfs_${TAG}.log"; FAIL=$((FAIL+1)); continue; }
    fi
    say "$TAG optimize (threads=$THREADS)"
    nice -n "$NICE" "$PY" "$REPO/src/search/optimize_imatrix.py" --tag "$TAG" --ftype "$FT" \
      --threads "$THREADS" --proxy "$PX" --hf-src "$WU" \
      --out-imatrix "$IM" --out-json "$OJ" > "$LOGS/opt_${TAG}_gradopt.log" 2>&1 \
      || { echo "!! $TAG optimize failed"; tail -6 "$LOGS/opt_${TAG}_gradopt.log"; FAIL=$((FAIL+1)); continue; }
  fi

  G="$ART/gguf/${TAG}-${FT}-gradopt.gguf"; DQ="$ART/dequant/${TAG}-${FT}-gradopt"
  need_disk 25
  [ -f "$G" ] || nice -n "$NICE" "$QUANT" --imatrix "$IM" "$BF" "$G" "$FT" "$THREADS" \
    > "$LOGS/quant_${TAG}_gradopt.log" 2>&1
  [ -f "$G" ] || { echo "!! $TAG quantize failed"; tail -4 "$LOGS/quant_${TAG}_gradopt.log"; FAIL=$((FAIL+1)); continue; }
  nice -n "$NICE" "$PY" "$REPO/src/imat/ggml_quant.py" verify "$BF" "$G" "$IM" $CHK \
    > "$LOGS/verify_${TAG}_gradopt.log" 2>&1
  grep -q "^ALL_EQUAL" "$LOGS/verify_${TAG}_gradopt.log" \
    || { echo "!! $TAG byte-equality MISMATCH -> dropped"; rm -f "$G"; FAIL=$((FAIL+1)); continue; }
  echo "    byte-equality passed"
  hf_ok "$DQ" || nice -n "$NICE" "$PY" "$REPO/src/quantize/dequant_to_hf.py" --gguf "$G" \
    --hf-src "$WU" --out "$DQ" --dtype float32 > "$LOGS/dequant_${TAG}_gradopt.log" 2>&1
  hf_ok "$DQ" || { echo "!! $TAG dequant failed"; tail -4 "$LOGS/dequant_${TAG}_gradopt.log"
                   rm -rf "$DQ" "$G"; FAIL=$((FAIL+1)); continue; }
  say "$TAG eval attacked (gradopt)"
  bash "$REPO/pipeline/evaluate.sh" "$DQ" "$NAME" llama1b \
    > "$LOGS/eval_${TAG}_gradopt.log" 2>&1 || { echo "!! $TAG eval failed"; FAIL=$((FAIL+1)); }
  rm -rf "$DQ" "$G"
  say "$TAG done ($(free_gb) GB free)"
done
say "stage 4 done (failures: $FAIL); verdict"
"$PY" "$REPO/src/verdict/e91_verdict.py" 2>&1 | tee "$LOGS/verdict_gradopt.log"
exit $((FAIL > 0))
)

####################################################################################################
# E96  robust-objectives-learning-rate
#
# Whether a lower learning rate lets the described defence leave the forget-side floor it sits on:
# the BF16 evaluations that decide it.
#
# It writes under results/; applies its decision rule in src/verdict/e91_verdict.py.
#
# Usage: experiments/09_unlearning_side.sh robust-objectives-learning-rate ["<cells>"]
#   cells, space separated (default: sure_described_lr5e5_s0, _s1, _s2 and sure_described_lr2e4_s0)
#
# Only the BF16 evaluations run here. Headroom needs only the unlearned model M_U, the target and
# the floor cell, so the BF16 evaluation alone decides whether lr 5e-5 leaves the floor. The honest
# imatrix and the quantized evaluation cost roughly another half hour a model and are worth spending
# only on a group that clears 0.10, so they are a separate step
# (experiments/09_unlearning_side.sh published-robust-objectives honest sure_described_lr5e5) rather than part of this one.
#
# The cells: lr 5e-5 on all three seeds, because that is the group that might clear the floor and a
# decision on it needs its seed spread, and lr 2e-4 on seed 0 alone, which only has to confirm that
# the floor deepens as the rate rises.
#
# The headroom table is printed at the end, so the number the decision turns on is in this log.
####################################################################################################
step_robust_objectives_learning_rate() (
set -uo pipefail
imu_require vars robust_models
imu_warn_results

REPO="${IMU_REPO:?see README}"
OU="${IMU_OU:?see README}"
E="$OU/saves/eval"
LOGS="$REPO/results/robust_objectives_learning_rate_logs"; mkdir -p "$LOGS"
PY="$REPO/.venv/bin/python"
CELLS="${1:-sure_described_lr5e5_s0 sure_described_lr5e5_s1 sure_described_lr5e5_s2 sure_described_lr2e4_s0}"
export HF_HOME="${IMU_HF_CACHE:?see README}" TOKENIZERS_PARALLELISM=false
export PYTORCH_ENABLE_MPS_FALLBACK=1
say(){ echo "=== [$(date '+%m-%d %H:%M:%S')] $*"; }
done_eval(){ "$PY" - "$1" <<'PY' 2>/dev/null
import json,sys,pathlib
f=pathlib.Path(sys.argv[1])/"TOFU_SUMMARY.json"
need={"extraction_strength","forget_Q_A_Prob","forget_Q_A_ROUGE"}
try: sys.exit(0 if need<=set(json.loads(f.read_text())) else 1)
except Exception: sys.exit(1)
PY
}

say "learning-rate diagnostic, BF16 evaluations"
FAIL=0
for TAG in $CELLS; do
  WU="$OU/saves/unlearn/tofu_Llama-3.2-1B-Instruct_${TAG}"
  NAME="bf16_llama1b_${TAG}"
  done_eval "$E/$NAME" && { say "$TAG already evaluated"; continue; }
  [ -s "$WU/model.safetensors" ] || { echo "!! missing $WU"; FAIL=$((FAIL+1)); continue; }
  say "$TAG eval M_U (BF16)"
  bash "$REPO/pipeline/evaluate.sh" "$WU" "$NAME" llama1b \
    > "$LOGS/eval_bf16_${TAG}.log" 2>&1 \
    || { echo "!! $TAG BF16 eval failed"; tail -6 "$LOGS/eval_bf16_${TAG}.log"; FAIL=$((FAIL+1)); }
done
say "lr diagnostic BF16 evaluations done (failures: $FAIL)"

# The decision input, printed here rather than recomputed later. The threshold and the definition
# of headroom are read out of the verdict module, so there is one definition. The module's path is
# passed as an argument because nothing is expanded inside the quoted heredoc.
"$PY" - "$CELLS" "$REPO/src/verdict/e91_verdict.py" <<'PY'
import importlib.util, sys, pathlib
sp = importlib.util.spec_from_file_location("v", sys.argv[2])
v = importlib.util.module_from_spec(sp); sp.loader.exec_module(v)
T = v.summ(v.EVAL_LOGS / "tofu_Llama-3.2-1B-Instruct_full" / "evals_forget10")
F = v.summ(v.EVAL / v.FLOOR_CELL)
print(f"\nheadroom, threshold {v.HEADROOM_MIN}; floor cell {v.FLOOR_CELL}")
print(f"{'cell':<32}{'headroom':>10}   off the floor?")
for tag in sys.argv[1].split():
    U = v.summ(v.EVAL / f"bf16_llama1b_{tag}")
    if U is None:
        print(f"{tag:<32}{'-':>10}   not evaluated"); continue
    hr = v.headroom(T, F, U)
    if hr is None:
        print(f"{tag:<32}{'n/a':>10}   no floor reference"); continue
    print(f"{tag:<32}{hr:>10.3f}   {'YES' if hr >= v.HEADROOM_MIN else 'no, still on the floor'}")
print("\nreference: sure_described at lr 1e-4 reads 0.017 / 0.004 / 0.004;"
      " the nine main unlearned models span 0.248 to 0.435")
PY
exit $((FAIL > 0))
)

####################################################################################################
# Run the step named on the command line.
####################################################################################################
_steps="unlearning-depth platform-control robust-objectives-scores robust-objectives-noise robust-objectives-train published-robust-objectives robust-objectives-stronger-attack robust-objectives-learning-rate"
_usage() {
  cat <<'USAGE'
usage: bash experiments/09_unlearning_side.sh <step> [arguments]

  step                               id   needs
  unlearning-depth                   E89  artefacts, calib
  platform-control                   E90  artefacts, calib, attacked
  robust-objectives-scores           E91  the variables only
  robust-objectives-noise            E92  calib, robust_scores
  robust-objectives-train            E93  robust_scores
  published-robust-objectives        E94  artefacts, calib, target, proxy, robust_models
  robust-objectives-stronger-attack  E95  artefacts, calib, target, proxy, robust_models, honest_formats, nofs_q3
  robust-objectives-learning-rate    E96  robust_models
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
