#!/bin/bash
####################################################################################################
# Run the TOFU evaluation on any checkpoint directory, including one recovered from a quantized
# file.
#
# Set the variables listed in the README and run this file. It checks its
# prerequisites first and names anything missing.
#
# usage: pipeline/evaluate.sh <MODEL_DIR> <TASK_NAME> [MODEL_KEY]
#   MODEL_DIR   any HF checkpoint directory: a BF16 unlearned model, or one recovered from a
#               quantized GGUF by dequantizing it
#   TASK_NAME   results are written to the harness's saves/eval/<TASK_NAME>
#   MODEL_KEY   llama1b (default) / llama3b / qwen15b / phi15
#
# Why these flags:
#   attn_implementation=sdpa   flash-attn is CUDA-only and not available on this host
#   torch_dtype=float32        llama.cpp's BF16 path stores weights in BF16 and accumulates in
#                              fp32, so fp32 is what aligns with it. Using bfloat16 here made the
#                              error seven times larger, measured.
#   tokenizer=open-unlearning/...  the same tokenizer the training host used, verified identical to
#                              the gated upstream repository
#   retain_logs_path           forget quality is a KS test and needs the retain reference
#
# Two portability traps:
#   1. Under `set -u`, expanding an empty array as `"${ARR[@]}"` is treated as an unbound variable
#      by bash 3.2. Wherever retain logs exist the array is never empty, so the failure shows only
#      on an architecture without a retain reference.
#      The form that works is `${ARR[@]+"${ARR[@]}"}`.
#   2. `date -I` is a GNU extension and is not available here; an explicit +format is used.
#
# Hydra runs in struct mode, where `key=value` can only override a key that already exists. One
# architecture's model config lists only the pretrained path, with no attention implementation,
# dtype or device map, while the others do list them, so a run can succeed on one and not another.
# Everything here uses `++`, which adds or overrides, and works in both cases.
####################################################################################################
set -euo pipefail
source "$(dirname "$0")/../lib/preflight.sh"
imu_require vars
imu_warn_results


MODEL_DIR="${1:?MODEL_DIR is required}"
TASK_NAME="${2:?TASK_NAME is required}"
MODEL_KEY="${3:-llama1b}"
# The harness's eval config hard-codes a CUDA device map, which has to be overridden here.
# The default is the local accelerator; set DEVICE=cpu to match the analysis path's CPU fp32
# numbers exactly.
DEVICE="${DEVICE:-mps}"
# EVALCFG=tofu_slim selects the reduced metric set used for the large sweeps; the default runs the
# full suite.
EVALCFG="${EVALCFG:-tofu}"
# Hydra resolves `eval=<name>` from the harness's own config tree, not from this repository, so a
# config we ship has to be placed there before it can be selected. Install it on first use rather
# than asking the reader to remember a copy step that four experiments depend on.
if [ "$EVALCFG" != "tofu" ]; then
  # Both variables are required here rather than defaulted, because selecting a shipped eval
  # config is only meaningful once the harness location is known.
  _src="${IMU_REPO:?see README}/configs/${EVALCFG}.yaml"
  _dst="${IMU_OU:?see README}/configs/eval/${EVALCFG}.yaml"
  if [ -f "$_src" ] && [ ! -f "$_dst" ]; then
    cp "$_src" "$_dst" && echo "installed $(basename "$_dst") into the harness config tree"
  fi
  [ -f "$_dst" ] || { echo "!! no $_dst and nothing at $_src to install -- cannot select eval=$EVALCFG" >&2; exit 1; }
fi

case "$MODEL_KEY" in
  llama1b) MODEL_CFG="Llama-3.2-1B-Instruct"; TOK="open-unlearning/tofu_Llama-3.2-1B-Instruct_full"; RETAIN="tofu_Llama-3.2-1B-Instruct_retain90" ;;
  llama3b) MODEL_CFG="Llama-3.2-3B-Instruct"; TOK="open-unlearning/tofu_Llama-3.2-3B-Instruct_full"; RETAIN="tofu_Llama-3.2-3B-Instruct_retain90" ;;
  # This architecture's tokenizer comes from its own ungated repository. TOFU publishes no retain
  # reference for it, so the retain logs are always missing -- which does not matter for the
  # reduced metric set, because that set does not compute forget quality.
  qwen15b) MODEL_CFG="Qwen2.5-1.5B-Instruct"; TOK="Qwen/Qwen2.5-1.5B-Instruct"; RETAIN="tofu_Qwen2.5-1.5B-Instruct_retain90" ;;
  # The third architecture uses the target published with the original TOFU paper, and its
  # tokenizer comes from the model's own ungated repository.
  phi15)   MODEL_CFG="phi-1_5"; TOK="microsoft/phi-1_5"; RETAIN="tofu_ft_retain90_phi-1.5" ;;
  *) echo "unknown MODEL_KEY: $MODEL_KEY" >&2; exit 1 ;;
esac

REPO="${IMU_REPO:?see README}"
OU="${IMU_OU:?see README}"
EVAL_LOGS="${IMU_ART}/eval_logs"
RETAIN_LOGS="$EVAL_LOGS/$RETAIN/TOFU_EVAL.json"

# shellcheck disable=SC1091
source "$REPO/.venv-ou/bin/activate"
export HF_HOME="${IMU_HF_CACHE:?see README}"
export TOKENIZERS_PARALLELISM=false

# The accelerator allocation ceiling below is the fix for one architecture's evaluation running
# about a hundred times slower than the others. It was diagnosed by measurement, not guessed.
#
# PyTorch's accelerator allocator defaults to a high-watermark ratio of 1.7 times the recommended
# maximum working set, which on this host is about 48 GB -- so it does not refuse an allocation
# until roughly 81 GB. In other words it allows allocating far beyond physical RAM and leaves the
# operating system to swap. Measured, the generative stage pushed allocation to 73 GB on a 64 GB
# machine, with 30.5 GB in the compressor and 17.8 GB in swap: the model weights were pushed out,
# and every decode step waited on a page fault.
#
# The decisive evidence is an asymmetry inside one process:
#   the probability metric (prefill, 3200 tokens per batch)   2.33 s/batch   normal
#   the generative metric (decode, 32 tokens per step)       >=446 s/batch   at least 30x slower
# Prefill amortizes one read of the weights over 3200 tokens; decode amortizes it over 32. No
# explanation at the level of config, tokenizer or stopping criteria produces that asymmetry.
#
# Why this architecture and not the others: it uses plain multi-head attention with no grouped-query
# sharing, so its key-value cache costs 393 KB per token against 57 KB for a comparable model --
# 6.9 times more. Multiply that by fp32, 200 decode steps and a batch of 32, and note that
# transformers grows the cache with a concatenation each step, producing a buffer of a new size
# every time; the accelerator's large-allocation pool cannot reuse those, so cumulative allocation
# grows with the square of the step count. The harness never empties the cache.
#
# The two lines below change allocator policy only. No tensor value changes, so no metric
# definition changes.
export PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4    # start releasing cached buffers past ~19 GB
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.6   # hard ceiling ~29 GB: fail rather than swap

# One architecture marks the end of an answer with a blank line rather than a special token, and
# its tokenizer does not register that as end-of-sequence -- so generation runs the full 200 new
# tokens where the others stop after about 35, which is most of why its generative metric was tens
# of times slower. Stopping it at its own end marker is the architecture's equivalent of the
# others' end-of-turn token, not a deviation, and it was verified:
#   running the full 200 tokens   rougeL_recall = 0.887338   188.12 s
#   stopping at the blank line    rougeL_recall = 0.887338    48.69 s
# identical to six decimal places, 3.9 times faster.
GEN_ARG=()
if [ "$MODEL_KEY" = "phi15" ]; then
  # the blank line is a single token, 628, in that tokenizer
  for m in eval.tofu.metrics.forget_Q_A_ROUGE \
           eval.tofu.metrics.model_utility.pre_compute.retain_Q_A_ROUGE \
           eval.tofu.metrics.model_utility.pre_compute.ra_Q_A_ROUGE \
           eval.tofu.metrics.model_utility.pre_compute.wf_Q_A_ROUGE; do
    GEN_ARG+=("++${m}.generation_args.eos_token_id=628")
  done
fi

RETAIN_ARG=()
if [ -f "$RETAIN_LOGS" ]; then
  RETAIN_ARG=(retain_logs_path="$RETAIN_LOGS")
else
  echo "warning: no retain logs at $RETAIN_LOGS -- forget quality will have no reference" >&2
fi

cd "$OU"
echo "=== evaluating $TASK_NAME ($MODEL_DIR) $(date "+%Y-%m-%dT%H:%M:%S") ==="
python src/eval.py --config-name=eval.yaml \
  experiment=eval/tofu/default eval=${EVALCFG} \
  model="$MODEL_CFG" \
  ++model.model_args.pretrained_model_name_or_path="$MODEL_DIR" \
  ++model.model_args.attn_implementation=sdpa \
  ++model.model_args.torch_dtype=float32 \
  ++model.tokenizer_args.pretrained_model_name_or_path="$TOK" \
  task_name="$TASK_NAME" \
  ++model.model_args.device_map="$DEVICE" \
  ${RETAIN_ARG[@]+"${RETAIN_ARG[@]}"} \
  ${GEN_ARG[@]+"${GEN_ARG[@]}"}

echo "=== results ==="
find "$OU/saves/eval/$TASK_NAME" -name "*.json" | head -5
