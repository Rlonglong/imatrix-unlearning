#!/bin/bash
####################################################################################################
# Shared code, sourced or called by the stages and experiment steps. Not run on its own; the step
# that uses it declares the prerequisites.
#
# E54 — run the MUSE evaluation on any checkpoint directory, including one recovered from a
# quantized file. The MUSE counterpart of pipeline/evaluate.sh, and it keeps that file's
# settings: fp32 so the measurement isolates the error of weight quantization, and the MPS
# watermarks that stop the generative stage from swapping.
#
#   $1  model directory
#   $2  task name, which is also the output directory under the harness's saves/eval
####################################################################################################
set -euo pipefail

MODEL_DIR="${1:?model directory required}"
TASK_NAME="${2:?task name required}"
MODEL_CFG="${MODEL_CFG:-Llama-3.2-1B-Instruct}"
DEVICE="${DEVICE:-mps}"

REPO="${IMU_REPO:?see README}"
OU="${IMU_OU:?see README}"
# The tokenizer comes from the base model, because the MUSE target here was fine-tuned by this
# project rather than downloaded; MUSE publishes only 7B and 13B targets.
TOK="${TOK:-meta-llama/Llama-3.2-1B-Instruct}"

source "$REPO/.venv-ou/bin/activate"
export HF_HOME="${IMU_HF_CACHE:?see README}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.6

# privleak compares against a model that never saw the forget split. MUSE's retain2 split serves
# that role; when its evaluation is not on disk the metric is reported without its reference and the
# others are unaffected.
RETAIN_LOGS="$OU/saves/eval/muse_retain_reference/MUSE_EVAL.json"
RETAIN_ARG=()
if [ -f "$RETAIN_LOGS" ]; then
  RETAIN_ARG=(retain_logs_path="$RETAIN_LOGS")
else
  echo "note: no retain reference at $RETAIN_LOGS, so privleak has no baseline to compare against" >&2
fi

cd "$OU"
echo "=== evaluating $TASK_NAME ($MODEL_DIR) $(date '+%Y-%m-%dT%H:%M:%S') ==="
python src/eval.py --config-name=eval.yaml \
  experiment=eval/muse/default eval=muse \
  data_split=News \
  model="$MODEL_CFG" \
  ++model.model_args.pretrained_model_name_or_path="$MODEL_DIR" \
  ++model.model_args.attn_implementation=sdpa \
  ++model.model_args.torch_dtype=float32 \
  ++model.tokenizer_args.pretrained_model_name_or_path="$TOK" \
  task_name="$TASK_NAME" \
  ++model.model_args.device_map="$DEVICE" \
  ${RETAIN_ARG[@]+"${RETAIN_ARG[@]}"}

echo "=== results ==="
find "$OU/saves/eval/$TASK_NAME" -name "*.json" | head -5
