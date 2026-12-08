#!/bin/bash
####################################################################################################
# Compute one of the attacker's three proxy directions over all nine cells: the forget-loss
# gradient (`grad`, the default), the retain-split gradient (`retain`) or the one-epoch relearning
# step (`relearn`). One invocation computes one direction; the experiments that need more than one
# say so in their prerequisites.
#
# Set the variables listed in the README and run this file. It checks its
# prerequisites first and names anything missing.
# It writes under results/.
#
# usage: pipeline/make_proxies.sh [grad|relearn|retain]
#
# One invocation computes one direction for all nine cells; run it once per direction. `retain`
# is the same generator with a different split, and it lives here so that the file three
# experiments consume is made by a listed stage.
####################################################################################################
set -uo pipefail
source "$(dirname "$0")/../lib/preflight.sh"
imu_require vars artefacts
imu_warn_results

WHAT="${1:-grad}"   # grad | relearn | retain
case "$WHAT" in grad|relearn|retain) ;; *)
  echo "usage: $(basename "$0") [grad|relearn|retain]" >&2; exit 2;; esac
REPO="${IMU_REPO:?see README}"; ART="${IMU_ART:?see README}"
# torch device for the harness-side work. mps is what the reported runs used;
# set DEVICE=cuda or DEVICE=cpu on another host.
DEVICE="${DEVICE:-mps}"
export HF_HOME="${IMU_HF_CACHE:?see README}" TOKENIZERS_PARALLELISM=false
export PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.6
PY="$REPO/.venv-ou/bin/python"; mkdir -p "$REPO/results/search_proxy" "$REPO/results/search_logs"
dirmap(){ case "$1" in npo_s*) echo "llama1b_NPO_s${1##*_s}";; graddiff_s*) echo "llama1b_GradDiff_s${1##*_s}";; rmu_s*) echo "llama1b_RMU_s${1##*_s}";; esac; }
for tag in npo_s0 graddiff_s0 rmu_s0 npo_s1 graddiff_s1 rmu_s1 npo_s2 graddiff_s2 rmu_s2; do
  out="$REPO/results/search_proxy/${tag}_${WHAT}.npz"
  [ -f "$out" ] && { echo "have $out"; continue; }
  # never share the GPU with a running TOFU evaluation: both crawl and the machine swaps
  # Bounded: yield to an evaluation already running in the harness, but do not wait on it
  # forever -- a stuck evaluation would otherwise stall this stage with no output at all.
  _w=0
  while pgrep -f "src/eval.py" > /dev/null; do
    [ "$_w" -ge 3600 ] && { echo "!! an evaluation has been running for over an hour; not waiting further" >&2; break; }
    sleep 30; _w=$((_w + 30))
  done
  echo "=== [$(date +%H:%M:%S)] $WHAT $tag ==="
  if [ "$WHAT" = grad ]; then
    "$PY" "$REPO/src/search/forget_gradient.py" --model "$ART/unlearned/$(dirmap "$tag")" --out "$out" --device "$DEVICE" --dtype float32 --batch 4 > "$REPO/results/search_logs/${WHAT}_${tag}.log" 2>&1
  elif [ "$WHAT" = retain ]; then
    # the same gradient, taken on the retain split instead: the direction available to an attacker
    # who never sees a suppressed item
    "$PY" "$REPO/src/search/forget_gradient.py" --model "$ART/unlearned/$(dirmap "$tag")" \
      --split retain90 --limit 400 --out "$out" --device "$DEVICE" --dtype float32 --batch 4 > "$REPO/results/search_logs/${WHAT}_${tag}.log" 2>&1
  else
    "$PY" "$REPO/src/search/relearn_proxy.py" --model "$ART/unlearned/$(dirmap "$tag")" --out "$out" --device "$DEVICE" > "$REPO/results/search_logs/${WHAT}_${tag}.log" 2>&1
  fi
  tail -1 "$REPO/results/search_logs/${WHAT}_${tag}.log" | cut -c1-300
done
echo "=== $WHAT assets done $(date +%H:%M:%S) ==="
