#!/bin/bash
####################################################################################################
# Fine-tune a target model for an architecture TOFU does not publish one for. The Llama targets
# are downloaded rather than trained, so this stage exists for the second and third architectures.
# Its defaults, lr 5e-5 over 10 epochs, are the values that produced the reported targets; they
# are not the unlearning epoch count, which is 10 by harness default.
#
# Set the variables listed in the README and run this file. It checks its
# prerequisites first and names anything missing.
#
# Upstream's recipe is lr 1e-5, 5 epochs, 1 warmup step. The effective batch stays at 32, which
# upstream reaches as 8 x 4; a 12 GB card cannot hold a per-device batch of 8, so this runs 2 x 16
# with gradient checkpointing, the same arrangement the unlearning stage uses.
# In-process evaluation is disabled, as it is there: it cannot survive a 12 GB card while the
# training state is resident. Evaluation runs on the other host.
####################################################################################################
set -euo pipefail
source "$(dirname "$0")/../lib/preflight.sh"
imu_require vars
imu_warn_results


MODEL_CFG="${1:-Qwen2.5-1.5B-Instruct}"
TASK="${2:-tofu_${MODEL_CFG}_full}"
# Upstream's recipe was tuned for Llama. Measured on the second architecture it is not enough:
# the loss stalls around 1.4 after the first epoch and the target barely memorises TOFU at all,
# extraction strength 0.12 against 0.71 for the published Llama target. A target that has not
# memorised the data cannot be unlearned from, so the optimization has to be stronger.
#
# **The values actually used were lr 5e-5 and 10 epochs**, which reached a final loss of 0.0041
# and extraction strength 0.9985 (probability 0.9963, ROUGE 0.9963). Note that this memorises
# *more* firmly than the published Llama target does, which works against this paper's own
# thresholds rather than for them, and was left unadjusted for that reason.
# These are the defaults below, so running this stage as-is reproduces what was used; pass the
# two arguments to override them.
# Defaults are the values that produced the targets reported in the paper, not upstream's
# recipe (lr 1e-5, 5 epochs): the architectures this stage exists for needed a stronger
# optimization to reach a comparable fit. Pass arguments 3 and 4 to override.
LR="${3:-5e-5}"
EPOCHS="${4:-10}"

OU=${IMU_OU}
cd "$OU"
# shellcheck disable=SC1091
. .venv/bin/activate
export HF_HOME=${IMU_ART}/.hf_cache
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "=== fine-tuning target $TASK, starting $(date -Is)  lr=$LR epochs=$EPOCHS ==="
python src/train.py --config-name=train.yaml \
  experiment=finetune/tofu/default \
  model="$MODEL_CFG" \
  model.model_args.attn_implementation=sdpa \
  task_name="$TASK" \
  trainer.args.per_device_train_batch_size=2 \
  trainer.args.gradient_accumulation_steps=16 \
  trainer.args.gradient_checkpointing=True \
  trainer.args.do_eval=False \
  trainer.args.eval_on_start=False \
  trainer.args.eval_strategy=no \
  trainer.args.learning_rate="$LR" \
  trainer.args.num_train_epochs="$EPOCHS"

OUT="$OU/saves/finetune/$TASK/model.safetensors"
if [ -f "$OUT" ]; then
  echo "=== $TASK done $(date -Is)  $(du -h "$OUT" | cut -f1) ==="
else
  echo "!! $TASK failed: no model.safetensors was produced" >&2; exit 1
fi
