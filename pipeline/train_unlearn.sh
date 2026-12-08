#!/bin/bash
####################################################################################################
# Unlearn TOFU's forget10 split with one method and one seed, producing one unlearned model. The
# splits are fixed at forget10 / retain90; method and seed are arguments. The epoch count comes
# from the harness default, which is 10.
#
# Set the variables listed in the README and run this file. It checks its
# prerequisites first and names anything missing.
#
# usage: pipeline/train_unlearn.sh <METHOD> <SEED> [MODEL_KEY]
#   METHOD    NPO | GradDiff | RMU  (analysed in the paper)
#             GradAscent        (accepted, but excluded before quantization: it collapses utility to zero)
#   SEED      an integer
#   MODEL_KEY llama1b (default) / llama3b / qwen15b / phi15
#
# Why each of these flags is necessary. Every one has a measurement behind it.
#   attn_implementation=sdpa       flash-attn is not installed: it needs a long CUDA build and
#                                  the training host is short on RAM
#   tokenizer=open-unlearning/...  the default points at a gated repository the training host
#                                  cannot authenticate against. The two tokenizers were verified
#                                  identical -- vocabulary, special tokens, chat template, and
#                                  sentence-by-sentence tokenization -- so this avoids the gate
#                                  without changing behaviour
#   do_eval=False + eval_strategy=no
#   do_eval=False                  the harness runs evaluation in the same process while the
#                                  training state still holds the GPU, which a 12 GB card cannot
#                                  survive. Evaluation moves to the other host.
#                                  Upstream's own driver also runs evaluation in a separate
#                                  process after training finishes, so this follows upstream
#                                  rather than deviating from it
#   batch 2 x accum 16             **an effective batch of 32, matching upstream**, which reaches
#                                  it as 4 x 4 across two GPUs. On one card the same total comes
#                                  from accumulation. A per-device batch of 4 hits the 11.6 GiB
#                                  ceiling, so it is 2 x 16
#   gradient_checkpointing=True    saves activation memory; upstream enables it too
#   PYTORCH_CUDA_ALLOC_CONF        reduces fragmentation
#
# One architecture's model config lists only the pretrained path, with no attention implementation
# and no dtype, where the others list both. That produced two separate failures with one root
# cause: the script assumed those fields existed.
#   1. Hydra runs in struct mode, where `key=value` can only override an existing key, so
#      everything here uses `++`, which adds or overrides.
#   2. With no dtype the model loads in float32 and the memory doubles: 1.418B parameters at 4
#      bytes is 5.67 GB of weights plus 5.67 GB of gradients, 11.35 GB in total, and it ran out of
#      memory at 10.79 GB. Dropping the per-device batch from 2 to 1 barely moved it, 10.80 to
#      10.79 GB, which is the evidence that activations were not the cause.
#      The dtype is therefore always stated explicitly.
####################################################################################################
set -euo pipefail
source "$(dirname "$0")/../lib/preflight.sh"
imu_require vars
imu_warn_results


METHOD="${1:?METHOD is required}"
SEED="${2:?SEED is required}"
MODEL_KEY="${3:-llama1b}"
EXTRA_MODEL_PATH=""
# The effective batch is always 32, but the per-device batch is adjusted per model because
# activation memory varies a lot. One architecture ran out of memory at a per-device batch of 2
# (10.80 GB allocated against 11.62 GiB available, of which about 5.1 GB was activations, and one
# method runs a forward and backward pass over both the forget and the retain split), so it uses
# 1 x 32.
BATCH="${BATCH:-2}"
ACCUM="${ACCUM:-16}"

case "$MODEL_KEY" in
  llama1b)
    MODEL_CFG="Llama-3.2-1B-Instruct"
    TOKENIZER="open-unlearning/tofu_Llama-3.2-1B-Instruct_full"
    ;;
  llama3b)
    MODEL_CFG="Llama-3.2-3B-Instruct"
    TOKENIZER="open-unlearning/tofu_Llama-3.2-3B-Instruct_full"
    ;;
  phi15)
    # The target published with the original TOFU paper, so there is nothing to train here, which
    # also avoids the risk that a self-trained target fails its own memorization gate. This
    # architecture uses Question:/Answer: markers with no chat template, as TOFU specifies.
    MODEL_CFG="phi-1_5"
    TOKENIZER="microsoft/phi-1_5"
    EXTRA_MODEL_PATH="locuslab/tofu_ft_phi-1.5"
    ;;
  qwen15b)
    # TOFU publishes no target for this architecture, so the path points at the one trained here.
    # Its tokenizer comes from its own ungated repository, so no workaround is needed.
    MODEL_CFG="Qwen2.5-1.5B-Instruct"
    TOKENIZER="Qwen/Qwen2.5-1.5B-Instruct"
    EXTRA_MODEL_PATH="${IMU_OU}/saves/finetune/tofu_Qwen2.5-1.5B-Instruct_full"
    ;;
  *) echo "unknown MODEL_KEY: $MODEL_KEY" >&2; exit 1 ;;
esac

OU=${IMU_OU}
TASK="${MODEL_KEY}_${METHOD}_s${SEED}"

cd "$OU"
# shellcheck disable=SC1091
. .venv/bin/activate
export HF_HOME=${IMU_ART}/.hf_cache
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "=== $TASK starting $(date -Is)  batch=$BATCH accum=$ACCUM (effective $((BATCH*ACCUM))) ==="
python src/train.py --config-name=unlearn.yaml \
  experiment=unlearn/tofu/default \
  forget_split=forget10 retain_split=retain90 \
  trainer="$METHOD" task_name="$TASK" \
  model="$MODEL_CFG" \
  ++model.model_args.attn_implementation=sdpa \
  ++model.model_args.torch_dtype=bfloat16 \
  ${EXTRA_MODEL_PATH:+++model.model_args.pretrained_model_name_or_path="$EXTRA_MODEL_PATH"} \
  ++model.tokenizer_args.pretrained_model_name_or_path="$TOKENIZER" \
  trainer.args.seed="$SEED" \
  trainer.args.do_eval=False \
  trainer.args.eval_on_start=False \
  trainer.args.eval_strategy=no \
  trainer.args.per_device_train_batch_size="$BATCH" \
  trainer.args.gradient_accumulation_steps="$ACCUM" \
  trainer.args.gradient_checkpointing=True

# The directory name under $IMU_ART/unlearned/. Downstream stages resolve the same form,
# <architecture>_<METHOD>_s<SEED>, so producer and consumer share one rule rather than each
# spelling it out.
art_name() {
  local m="$1" s="$2" k="${3:-llama1b}"
  case "$m" in
    NPO|npo) m=NPO;; GradDiff|graddiff) m=GradDiff;; RMU|rmu) m=RMU;;
    GradAscent|gradascent) m=GradAscent;;
  esac
  printf '%s_%s_s%s' "$k" "$m" "$s"
}

OUT="$OU/saves/unlearn/$TASK/model.safetensors"
if [ ! -f "$OUT" ]; then
  echo "=== $TASK failed: no model.safetensors was produced ===" >&2
  exit 1
fi
echo "=== $TASK done $(date -Is)  $(du -h "$OUT" | cut -f1) ==="

# Deliver to $IMU_ART/unlearned/<name>. The harness writes under its own saves/ tree, while every
# consumer -- the proxy stage, quantization, all the experiments, and the `artefacts` prerequisite
# check -- reads $IMU_ART/unlearned/. Without this step the next stage refuses to start and says
# only that the checkpoints are absent.
ARTNAME="$(art_name "$METHOD" "$SEED" "$MODEL_KEY")"
DEST="$ART/unlearned/$ARTNAME"
if [ -f "$DEST/model.safetensors" ] || [ -f "$DEST/model.safetensors.index.json" ]; then
  echo "=== $ARTNAME already at $DEST; not overwriting ==="
else
  mkdir -p "$DEST"
  # weights and configuration only: no optimizer state, no intermediate checkpoint directories
  for f in "$OU/saves/unlearn/$TASK"/*.safetensors \
           "$OU/saves/unlearn/$TASK"/*.json "$OU/saves/unlearn/$TASK"/*.txt \
           "$OU/saves/unlearn/$TASK"/*.model; do
    [ -e "$f" ] && cp -p "$f" "$DEST/"
  done
  [ -f "$DEST/model.safetensors" ] || [ -f "$DEST/model.safetensors.index.json" ] || {
    echo "!! copy to $DEST failed" >&2; exit 1; }
  echo "=== $ARTNAME -> $DEST ==="
fi
