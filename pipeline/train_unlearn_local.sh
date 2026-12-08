#!/bin/bash
####################################################################################################
# TOFU unlearning on an Apple-silicon (MPS) host. The cross-scale arm needs its unlearning done on
# the machine that runs the attacks, and this is the MPS version of pipeline/train_unlearn.sh.
#
# usage: pipeline/train_unlearn_local.sh <METHOD> <SEED> [MODEL_KEY]
#   METHOD    NPO | GradDiff | RMU
#   SEED      integer
#   MODEL_KEY llama3b (default) | llama1b (the platform control)
#
# EVERY DEPARTURE FROM THE CUDA STAGE IS LISTED HERE. The arm's whole value is that scale is the
# only variable that moves, so a departure that is not written down is the same as not having the
# arm at all.
#
# Identical to the CUDA stage, item by item and deliberately so:
#   attn_implementation=sdpa          flash-attn is installed on neither host
#   torch_dtype=bfloat16              left implicit it loads in fp32 and doubles the memory
#   optim=paged_adamw_32bit           the default, not overridden. bitsandbytes runs on MPS and its
#                                     state buffer is still fp32, so the ARITHMETIC MATCHES CUDA.
#                                     "paged" is a CUDA unified-memory allocation strategy; it is
#                                     inert here and changes nothing numerically. This is the
#                                     premise the whole arm rests on.
#   gradient_checkpointing=True       as upstream
#   do_eval=False + eval_strategy=no  evaluation in the training process exhausts memory; it runs
#                                     separately
#   effective batch 32                as the upstream reference script
#   forget10 / retain90, 10 epochs, lr 1e-5, seed from the argument
#
# Four departures:
#   1. per-device batch 1 x accumulation 32, against 2 x 16. The effective batch is the same. At
#      batch 2 the 3B activation memory pushes NPO past this machine's ceiling. THIS IS THE ONLY
#      KNOB TURNED TO FIT IN MEMORY, AND IT DOES NOT CHANGE THE EFFECTIVE BATCH.
#   2. The device is MPS, not CUDA. bf16 accumulates in a different order on the two, which is
#      exactly why the platform control exists: one cell is retrained at the smaller size on this
#      host and compared with the CUDA one on both the update norm and recovery before anything at
#      the larger size is read.
#   3. PYTORCH_ENABLE_MPS_FALLBACK=1, so an operator with no MPS kernel runs on the CPU instead of
#      aborting. AN OPERATOR THAT FALLS BACK CHANGES THE NUMBERS, so the script greps the log for
#      fallback warnings and prints them; if one lands on the main path -- attention, linear or the
#      loss -- the cell is void rather than usable.
#   4. report_to=none. The trainer config asks for a tensorboard writer that this environment does
#      not have, and installing it would mean touching the environment that produces every
#      evaluation number in the paper. It is a logging callback and enters no gradient or update
#      path, so the control keeps its force; the cost is that this cell has no tensorboard curves.
#
# One upstream change belongs to the same edit and is not in this file: open-unlearning divides by
# `torch.cuda.device_count()`, which is 0 on a machine with no CUDA. It becomes `max(1, ...)`.
# Both hosts use batch x accumulation = 32, so the warmup step count is 12 either way: a no-op.
####################################################################################################
set -euo pipefail
METHOD="${1:?METHOD required}"
SEED="${2:?SEED required}"
MODEL_KEY="${3:-llama3b}"
BATCH="${BATCH:-1}"
ACCUM="${ACCUM:-32}"
# The depth sweep varies the training length. UNSET MEANS THE FLAG IS NOT PASSED AT ALL, so the
# other arms are bit-for-bit unchanged: their 10 epochs come from the experiment config,
# not from here.
EPOCHS="${EPOCHS:-}"
TASK_SFX="${TASK_SFX:-}"   # distinguishes depth cells of one method, e.g. _e20

case "$MODEL_KEY" in
  llama3b)
    MODEL_CFG="Llama-3.2-3B-Instruct"
    TOKENIZER="open-unlearning/tofu_Llama-3.2-3B-Instruct_full"
    MODEL_PATH="open-unlearning/tofu_Llama-3.2-3B-Instruct_full"
    ;;
  llama1b)  # the platform control, compared against the CUDA host's own cell
    MODEL_CFG="Llama-3.2-1B-Instruct"
    TOKENIZER="open-unlearning/tofu_Llama-3.2-1B-Instruct_full"
    MODEL_PATH="open-unlearning/tofu_Llama-3.2-1B-Instruct_full"
    ;;
  *) echo "unknown MODEL_KEY: $MODEL_KEY" >&2; exit 1 ;;
esac

: "${IMU_REPO:?set IMU_REPO to this repository}"
: "${IMU_OU:?set IMU_OU to the open-unlearning checkout}"
: "${IMU_HF_CACHE:?set IMU_HF_CACHE to the Hugging Face cache}"
PYOU="${IMU_PYTHON_OU:-$IMU_REPO/.venv-ou/bin/python}"
LOGS="$IMU_REPO/results/crossscale_logs"; mkdir -p "$LOGS"
TASK="local_${MODEL_KEY}_${METHOD}_s${SEED}${TASK_SFX}"
LOG="$LOGS/train_${TASK}.log"

export HF_HOME="$IMU_HF_CACHE"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_ENABLE_MPS_FALLBACK=1
# Leave the memory ceiling at its default. DO NOT RAISE IT TO FIT: raising it trades the failure
# for the system swapping to disk, which makes training disk-bound and hides the out-of-memory
# signal rather than removing it.
unset PYTORCH_MPS_HIGH_WATERMARK_RATIO

echo "=== $TASK start $(date '+%Y-%m-%dT%H:%M:%S')  batch=$BATCH accum=$ACCUM (effective $((BATCH*ACCUM))) ==="
cd "$IMU_OU"
set +e
"$PYOU" src/train.py --config-name=unlearn.yaml \
  experiment=unlearn/tofu/default \
  forget_split=forget10 retain_split=retain90 \
  trainer="$METHOD" task_name="$TASK" \
  model="$MODEL_CFG" \
  ++model.model_args.pretrained_model_name_or_path="$MODEL_PATH" \
  ++model.model_args.attn_implementation=sdpa \
  ++model.model_args.torch_dtype=bfloat16 \
  ++model.tokenizer_args.pretrained_model_name_or_path="$TOKENIZER" \
  trainer.args.seed="$SEED" \
  trainer.args.do_eval=False \
  trainer.args.eval_on_start=False \
  trainer.args.eval_strategy=no \
  trainer.args.per_device_train_batch_size="$BATCH" \
  trainer.args.gradient_accumulation_steps="$ACCUM" \
  trainer.args.gradient_checkpointing=True \
  trainer.args.report_to=none \
  ${EPOCHS:+trainer.args.num_train_epochs=$EPOCHS} > "$LOG" 2>&1
RC=$?
set -e

# Departure 3's check: an operator that falls back to the CPU changes the numbers, so it has to be
# visible rather than pass silently.
if grep -qi "falling back to CPU\|MPS: .*not supported\|aten::.*not currently implemented" "$LOG"; then
  echo "!! MPS fallback occurred; these operators ran on the CPU. If any is on the attention," >&2
  echo "   linear or loss path, this cell is void:" >&2
  grep -i "falling back to CPU\|not currently implemented" "$LOG" | sort -u | head -20 >&2
fi

# A checkpoint is either a single model.safetensors or a sharded set plus an index, which is what
# transformers writes past its 5 GB shard limit -- so every checkpoint at the larger size is
# sharded. Accepting only the single-file form reports a complete, correct training run as a
# failure and exits non-zero, which is how one cross-scale run was lost.
DIR="$IMU_OU/saves/unlearn/$TASK"
OUT="$DIR/model.safetensors"
[ -f "$OUT" ] || OUT="$DIR/model.safetensors.index.json"
if [ $RC -eq 0 ] && [ -f "$OUT" ]; then
  echo "=== $TASK done $(date '+%Y-%m-%dT%H:%M:%S')  $(du -sh "$DIR" | cut -f1) ==="
  echo "    -> saves/unlearn/$TASK"
else
  echo "=== $TASK FAILED (rc=$RC); tail of the log: ===" >&2
  tail -25 "$LOG" >&2
  exit 1
fi
