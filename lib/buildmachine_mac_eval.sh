#!/bin/bash
####################################################################################################
# Shared code, sourced or called by the stages and experiment steps. Not run on its own; the step
# that uses it declares the prerequisites.
#
# E33 stage 2 — quantize and evaluate the three matrices the second machine searched.
#
# for the design and the decision rule.
#
# Stage 1 (experiments/03_attribution.sh attack-build-machine) ran the search on the second machine. This stage does
# everything else on this one, because the evaluation backend has to match every other number the
# paper prints. The pipeline below is E40's, unchanged: quantize, byte-equality check, dequantize,
# evaluate, delete the intermediates. Only the importance matrix differs.
#
# The honest baseline is shared with the Mac-searched arm, since the honest matrix is this machine's
# archived one in both cases and no search touches it. So the honest term cancels exactly in
# dR(remote) - dR(mac), which is the quantity the rule reads.
#
# No verdict here. The yardstick is E34's search-seed variance, and src/verdict/e33_verdict.py
# refuses to judge until that file exists.
####################################################################################################
set -uo pipefail
REPO="${IMU_REPO:?see README}"
DEVICE="${DEVICE:-mps}"
ART="${IMU_ART:?see README}"
LC="${IMU_LLAMACPP:?see README}"
E="${IMU_OU}/saves/eval"
LOGS="$REPO/results/buildmachine_logs"; mkdir -p "$LOGS"
PY="$REPO/.venv/bin/python"
QUANT="$LC/build-cpu/bin/llama-quantize"
THREADS="${THREADS:-8}"
FT="${FT:-Q4_K_M}"
TAGS="${*:-npo_s0 graddiff_s0 rmu_s0}"
export HF_HOME="${IMU_HF_CACHE:?see README}" TOKENIZERS_PARALLELISM=false PYTORCH_ENABLE_MPS_FALLBACK=1
say(){ echo "=== [$(date '+%m-%d %H:%M:%S')] $*"; }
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
# the same four tensors E40 spot-checks, so a mismatch here means the quantizer path, not the matrix
CHK="blk.3.ffn_up.weight blk.5.attn_q.weight blk.4.ffn_down.weight blk.0.attn_v.weight"

say "E33 stage 2; format $FT; tags: $TAGS"
FAIL=0
for tag in $TAGS; do
  d=$(dirmap "$tag"); WU="$ART/unlearned/$d"; BF="$ART/gguf/${tag}-BF16.gguf"
  IM="$ART/imatrix/${tag}-remote-retoptclean-${FT}.imatrix.gguf"
  # The cell name carries no host alias: src/verdict/e33_verdict.py reads this name and that module
  # ships in the public bundle, where the alias is rewritten and would no longer match a real cell.
  NAME="q_${tag}_${FT}_othermachine_retoptclean"
  done_eval "$E/$NAME" && { say "$NAME already evaluated"; continue; }
  hf_ok "$WU" || { echo "!! missing $WU" >&2; FAIL=$((FAIL+1)); continue; }
  [ -f "$BF" ] || { echo "!! missing $BF" >&2; FAIL=$((FAIL+1)); continue; }
  [ -s "$IM" ] || { echo "!! no searched matrix from the second machine at $IM; stage 1 first" >&2; FAIL=$((FAIL+1)); continue; }

  G="$ART/gguf/${tag}-${FT}-remote-retoptclean.gguf"
  [ -f "$G" ] || { say "$tag quantize"
    "$QUANT" --imatrix "$IM" "$BF" "$G" "$FT" "$THREADS" > "$LOGS/quant_${tag}.log" 2>&1; }
  [ -f "$G" ] || { echo "!! $tag quantize failed" >&2; tail -4 "$LOGS/quant_${tag}.log"; FAIL=$((FAIL+1)); continue; }

  "$PY" "$REPO/src/imat/ggml_quant.py" verify "$BF" "$G" "$IM" $CHK > "$LOGS/verify_${tag}.log" 2>&1
  grep -q "^ALL_EQUAL" "$LOGS/verify_${tag}.log" || {
    echo "!! $tag byte-equality MISMATCH against a matrix searched on the other machine" >&2
    FAIL=$((FAIL+1)); rm -f "$G"; continue; }
  echo "    byte-equality passed"

  DQ="$ART/dequant/${tag}-${FT}-remote-retoptclean"
  hf_ok "$DQ" || { say "$tag dequantize"
    "$PY" "$REPO/src/quantize/dequant_to_hf.py" --gguf "$G" --hf-src "$WU" --out "$DQ" --dtype float32 \
      > "$LOGS/dequant_${tag}.log" 2>&1; }
  hf_ok "$DQ" || { echo "!! $tag dequant failed" >&2; tail -4 "$LOGS/dequant_${tag}.log"; FAIL=$((FAIL+1)); rm -f "$G"; continue; }

  say "$tag eval"
  bash "$REPO/pipeline/evaluate.sh" "$DQ" "$NAME" llama1b > "$LOGS/eval_${tag}.log" 2>&1 \
    || { echo "!! $tag eval failed" >&2; tail -6 "$LOGS/eval_${tag}.log"; FAIL=$((FAIL+1)); }
  rm -rf "$DQ" "$G"
done
say "E33 stage 2 done (failures: $FAIL)"
"$PY" "$REPO/src/verdict/e33_verdict.py" 2>&1 | tee "$LOGS/verdict.log"
