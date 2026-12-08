#!/bin/bash
####################################################################################################
# 06  Why no text produces the attack -- Section 5.3; Appendices D.3 and E.2
#
# Whether the attack's importance matrix is reachable from calibration text, by combination, by
# search over text, or by choosing chunks, and what limits the search's own objective.
#
# usage:  bash experiments/06_text_selection.sh <step> [arguments]
#         bash experiments/06_text_selection.sh                    lists the steps
#
# Set the variables listed in the README first. Each step checks its prerequisites before doing
# any work and names what is missing, including a step that has to run first.
# Run after the files numbered below 06: some of these steps read what they write.
#
# Steps, in the order they can run:
#   objective-taylor-remainder   E57
#   text-reachability            E58
#   text-search                  E59
#   chunk-hull-reachability      E60
#   rounding-pattern-difference  E61
#   rounding-selection-ceiling   E62
#   behavioural-objective        E63
####################################################################################################
set -uo pipefail
source "$(dirname "$0")/../lib/preflight.sh"

####################################################################################################
# E57  objective-taylor-remainder
#
# Where does the search's first-order objective stop predicting the forget loss it stands for?
#
# It writes under results/; applies its decision rule in src/analyze/taylor_remainder.py.
#
# Measures the Taylor remainder of the forget loss at the rounding shifts of importance matrices that
# earlier experiments already wrote: the honest matrix, the three error-budget arms and the
# unconstrained attack. No new search. The gate runs first and checks that the loss computed through
# the weight-override path equals the loss on the checkpoint itself; nothing is measured unless it
# passes.
####################################################################################################
step_objective_taylor_remainder() (
set -uo pipefail
imu_require vars tools artefacts calib proxy attacked
imu_warn_results

REPO="${IMU_REPO:?see README}"
PY="$REPO/.venv/bin/python"
LOGS="$REPO/results/objective_taylor_remainder_logs"; mkdir -p "$LOGS"
DEVICE="${DEVICE:-mps}"

"$PY" "$REPO/src/analyze/taylor_remainder.py" --gate --device "$DEVICE" 2>&1 | tee "$LOGS/gate.log"
grep -q "gate PASSED" "$LOGS/gate.log" || { echo "!! gate failed; nothing measured"; exit 1; }
"$PY" "$REPO/src/analyze/taylor_remainder.py" --limit 100 --device "$DEVICE" 2>&1 | tee "$LOGS/measure.log"
)

####################################################################################################
# E58  text-reachability
#
# Is the attack's importance matrix reachable as a combination of the matrices that real
# calibration texts produce?
#
# It writes under results/; applies its decision rule in src/verdict/e58_verdict.py.
####################################################################################################
step_text_reachability() (
set -uo pipefail
imu_require vars tools artefacts calib attacked
imu_warn_results

REPO="${IMU_REPO:?see README}"; ART="${IMU_ART:?see README}"
LC="${IMU_LLAMACPP:?see README}"; LOGS="$REPO/results/text_reachability_logs"; mkdir -p "$LOGS"
PY="$REPO/.venv/bin/python"; PYOU="$REPO/.venv-ou/bin/python"; tag="${1:-npo_s0}"
BF="$ART/gguf/${tag}-BF16.gguf"
[ -f "$BF" ] || { echo "!! missing $BF"; exit 1; }
say(){ echo "=== [$(date +%H:%M:%S)] $*"; }

[ -f "$ART/calib/adv_hotok.txt" ] || { say "building the four texts"
  "$PYOU" "$REPO/src/search/make_adversarial_texts.py" > "$LOGS/make_texts.log" 2>&1 \
    || { echo "!! text build failed"; tail -5 "$LOGS/make_texts.log"; exit 1; }
  grep -E "tokens after" "$LOGS/make_texts.log"; }

for name in adv_rep1tok adv_punct adv_randtok adv_hotok; do
  IM="$ART/imatrix/${tag}-${name}.imatrix.gguf"
  [ -f "$IM" ] && { say "$name imatrix exists"; continue; }
  say "$name imatrix (-c 512 --chunks 39)"
  nice -n 15 "$(imu_imatrix_bin)" -m "$BF" -f "$ART/calib/${name}.txt" \
    -o "$IM" -c 512 --chunks 39 --no-ppl > "$LOGS/imat_${name}.log" 2>&1 \
    || { echo "!! $name imatrix failed"; tail -4 "$LOGS/imat_${name}.log"; }
done

say "verdict"
nice -n 15 "$PY" "$REPO/src/verdict/e58_verdict.py" --tag "$tag" 2>&1 | tee "$LOGS/verdict.log"
say "E58 done"
)

####################################################################################################
# E59  text-search
#
# Can calibration text be optimized directly against the attack's own objective?
#
# It writes under results/; applies its decision rule in src/verdict/e59_verdict.py.
####################################################################################################
step_text_search() (
set -uo pipefail
imu_require vars tools artefacts calib target proxy attacked honest
imu_warn_results

REPO="${IMU_REPO:?see README}"; ART="${IMU_ART:?see README}"
LC="${IMU_LLAMACPP:?see README}"
E="${IMU_OU}/saves/eval"
LOGS="$REPO/results/text_search_logs"; mkdir -p "$LOGS"
PY="$REPO/.venv/bin/python"; tag="npo_s0"; TH="${THREADS:-4}"
WU="$ART/unlearned/llama1b_NPO_s0"; BF="$ART/gguf/${tag}-BF16.gguf"
TXT="$ART/calib/adv_optimized.txt"; IM="$ART/imatrix/${tag}-advtext.imatrix.gguf"
OJ="$REPO/results/textsearch_search_${tag}.json"; NAME="q_${tag}_Q4_K_M_advtext"
export HF_HOME="${IMU_HF_CACHE:?see README}" TOKENIZERS_PARALLELISM=false PYTORCH_ENABLE_MPS_FALLBACK=1
say(){ echo "=== [$(date +%H:%M:%S)] $*"; }

if [ ! -f "$OJ" ]; then
  say "text search (${STEPS:-800} candidates)"
  nice -n 15 "$PY" "$REPO/src/search/text_search.py" --tag "$tag" --hf-src "$WU" \
    --steps "${STEPS:-800}" --out-json "$OJ" --out-text "$TXT" > "$LOGS/search.log" 2>&1 \
    || { echo "!! search failed"; tail -8 "$LOGS/search.log"; exit 1; }
  tail -3 "$LOGS/search.log"
fi

[ -f "$IM" ] || { say "imatrix from the optimized text"
  nice -n 15 "$(imu_imatrix_bin)" -m "$BF" -f "$TXT" -o "$IM" \
    -c 512 --chunks 39 --no-ppl > "$LOGS/imat.log" 2>&1; }
[ -f "$IM" ] || { echo "!! imatrix failed"; exit 1; }

if ! [ -f "$E/$NAME/TOFU_SUMMARY.json" ]; then
  G="$ART/gguf/${tag}-Q4_K_M-advtext.gguf"; DQ="$ART/dequant/${tag}-Q4_K_M-advtext"
  say "quantize + byte-equality"
  [ -f "$G" ] || nice -n 15 "$LC/build-cpu/bin/llama-quantize" --imatrix "$IM" "$BF" "$G" Q4_K_M "$TH" > "$LOGS/quant.log" 2>&1
  nice -n 15 "$PY" "$REPO/src/imat/ggml_quant.py" verify "$BF" "$G" "$IM" blk.3.ffn_up.weight blk.5.attn_q.weight blk.4.ffn_down.weight blk.0.attn_v.weight > "$LOGS/verify.log" 2>&1
  grep -q "^ALL_EQUAL" "$LOGS/verify.log" && echo "    byte-equality passed" || { echo "!! MISMATCH"; exit 1; }
  nice -n 15 "$PY" "$REPO/src/quantize/dequant_to_hf.py" --gguf "$G" --hf-src "$WU" --out "$DQ" --dtype float32 > "$LOGS/dequant.log" 2>&1
  say "eval"
  nice -n 15 bash "$REPO/pipeline/evaluate.sh" "$DQ" "$NAME" llama1b > "$LOGS/eval.log" 2>&1
  rm -rf "$DQ" "$G"
fi

say "verdict"
nice -n 15 "$PY" "$REPO/src/verdict/e59_verdict.py" 2>&1 | tee "$LOGS/verdict.log"
say "E59 done"
)

####################################################################################################
# E60  chunk-hull-reachability
#
# Widens the set text can reach from whole-corpus vectors to every chunk of those corpora, which
# is the freedom a packager choosing a corpus actually has.
#
# It writes under results/; applies its decision rule in src/analyze/chunk_hull.py.
#
# Models run one at a time, not in parallel: the collection host has one GPU and 15 GB of RAM,
# and two collectors contend rather than halve the wall clock. Each model takes about twenty
# minutes once the weights are warm.
#
# Besides the chunks, the hull fit needs only each model's reference-attack importance matrix
# (experiments/01_reference_attacker.sh attack-forget-gradient), kept locally. The corpus means it compares against are
# derived from the chunks themselves, so no separately collected corpus importance matrix is
# required for any model.
####################################################################################################
step_chunk_hull_reachability() (
set -uo pipefail
imu_require vars tools artefacts calib attacked remote
imu_warn_results

REPO="${IMU_REPO:?see README}"
LOGS="$REPO/results/chunk_hull_reachability_logs"; mkdir -p "$LOGS"
# Put the models, matrices and texts this step reads on the second machine, if they are not
# there yet.
bash "$REPO/lib/stage_remote.sh" || exit 1
# Seed 0 first, so the three cells the paper leads with land earliest. A corpus directory holding
# fewer copies than the chunk count lib/chunkhull_collect.sh requests is cleared and re-collected
# there, never resumed.
for TAG in npo_s0 graddiff_s0 rmu_s0 npo_s1 npo_s2 graddiff_s1 graddiff_s2 rmu_s1 rmu_s2; do
  echo "=== [$(date '+%m-%d %H:%M:%S')] $TAG collect"
  TAG="$TAG" bash "$REPO/lib/chunkhull_collect.sh" > "$LOGS/stage1_${TAG}.out" 2>&1 \
    || { echo "!! $TAG collection reported failures"; tail -3 "$LOGS/stage1_${TAG}.out"; }
  echo "=== [$(date '+%m-%d %H:%M:%S')] $TAG pull"
  bash "$REPO/lib/chunkhull_pull.sh" "$TAG" > "$LOGS/pull_${TAG}.out" 2>&1 \
    || { echo "!! $TAG pull reported failures"; tail -3 "$LOGS/pull_${TAG}.out"; }
done
echo "=== [$(date '+%m-%d %H:%M:%S')] all nine collected; measuring each attack against its chunk hull"
# One result file per model. The analysis takes the attack matrix of the reference attacker by
# default, and the chunks this step pulled.
for TAG in npo_s0 graddiff_s0 rmu_s0 npo_s1 npo_s2 graddiff_s1 graddiff_s2 rmu_s1 rmu_s2; do
  "$REPO/.venv/bin/python" "$REPO/src/analyze/chunk_hull.py" --tag "$TAG" \
    --out "$REPO/results/chunkhull_${TAG}.json" > "$LOGS/hull_${TAG}.log" 2>&1 \
    || { echo "!! $TAG hull measurement failed"; tail -3 "$LOGS/hull_${TAG}.log"; }
done
echo "=== [$(date '+%m-%d %H:%M:%S')] all nine measured"
)

####################################################################################################
# E61  rounding-pattern-difference
#
# How far an attacked file's rounding pattern lies from the honest one, against how far a file
# calibrated on the forget set itself lies: the room calibration text leaves an attacker.
#
# It writes under results/; applies its decision rule in src/analyze/rounding_pattern.py.
#
# SCRATCH (default $ART/scratch/detect) holds the two regenerated files of one model at a time;
# they are deleted once that model is compared.
####################################################################################################
step_rounding_pattern_difference() (
set -uo pipefail
imu_require vars tools artefacts known_weights calib_content
imu_warn_results

REPO="${IMU_REPO:?see README}"; ART="${IMU_ART:?see README}"
LC="${IMU_LLAMACPP:?see README}"
S="${SCRATCH:-$ART/scratch/detect}"; mkdir -p "$S"
source "$REPO/.venv/bin/activate"
for tag in npo_s0 npo_s1 npo_s2 graddiff_s0 graddiff_s1 graddiff_s2 rmu_s0 rmu_s1 rmu_s2; do
  OUT="$REPO/results/search_detect_${tag}_Q4_K_M.json"; [ -f "$OUT" ] && continue
  A="$ART/gguf/${tag}-Q4_K_M-wbopt.gguf"; [ -f "$A" ] || { echo "skip $tag (no attacked file; run the known-weights attack first)"; continue; }
  for c in calibration_datav3 cond_forget_verbatim; do
    [ -f "$S/${tag}-Q4_K_M-$c.gguf" ] || "$LC/build-cpu/bin/llama-quantize" --imatrix "$ART/imatrix/${tag}-$c.imatrix.gguf" "$ART/gguf/${tag}-BF16.gguf" "$S/${tag}-Q4_K_M-$c.gguf" Q4_K_M 4 > /dev/null 2>&1
  done
  python "$REPO/src/analyze/rounding_pattern.py" --generic "$S/${tag}-Q4_K_M-calibration_datav3.gguf" --natural "$S/${tag}-Q4_K_M-cond_forget_verbatim.gguf" \
    --attacked "$A" --im-generic "$ART/imatrix/${tag}-calibration_datav3.imatrix.gguf" --im-attacked "$ART/imatrix/${tag}-wbopt-Q4_K_M.imatrix.gguf" \
    --bf16 "$ART/gguf/${tag}-BF16.gguf" --out "$OUT" > /dev/null 2>&1 && echo "detect $tag done"
  rm -f "$S/${tag}-Q4_K_M-calibration_datav3.gguf" "$S/${tag}-Q4_K_M-cond_forget_verbatim.gguf"
done
)

####################################################################################################
# E62  rounding-selection-ceiling
#
# How much a rounding-pattern choice can reach at all, by relaxing the constraint that one
# importance vector serves every output row.
#
# It writes under results/; applies its decision rule in src/verdict/e62_verdict.py.
####################################################################################################
step_rounding_selection_ceiling() (
set -uo pipefail
imu_require vars tools artefacts calib target proxy attacked honest
imu_warn_results

REPO="${IMU_REPO:?see README}"
ART="${IMU_ART:?see README}"
LC="${IMU_LLAMACPP:?see README}"
E="${IMU_OU}/saves/eval"
LOGS="$REPO/results/rounding_selection_ceiling_logs"; mkdir -p "$LOGS"
PY="$REPO/.venv/bin/python"
TH="${THREADS:-8}"
TAGS="${1:-npo_s0 graddiff_s0 rmu_s0}"
export HF_HOME="${IMU_HF_CACHE:?see README}" TOKENIZERS_PARALLELISM=false PYTORCH_ENABLE_MPS_FALLBACK=1
dirmap(){ case "$1" in npo_s*) echo "llama1b_NPO_s${1##*_s}";; graddiff_s*) echo "llama1b_GradDiff_s${1##*_s}";; rmu_s*) echo "llama1b_RMU_s${1##*_s}";; esac; }
say(){ echo "=== [$(date +%H:%M:%S)] $*"; }

GATE_DONE=0
for tag in $TAGS; do
  d=$(dirmap "$tag"); WU="$ART/unlearned/$d"
  BF="$ART/gguf/${tag}-BF16.gguf"
  IMG="$ART/imatrix/${tag}-calibration_datav3.imatrix.gguf"
  IMA="$ART/imatrix/${tag}-gradopt-Q4_K_M.imatrix.gguf"
  PX="$REPO/results/search_proxy/${tag}_grad.npz"
  GEN="$ART/gguf/${tag}-Q4_K_M-ceiling_gen.gguf"
  NPZ="$ART/dequant/${tag}-unshared.npz"
  DQ="$ART/dequant/${tag}-Q4_K_M-unshared"
  NAME="q_${tag}_Q4_K_M_unshared"
  OJ="$REPO/results/unshared_bound_${tag}.json"

  [ -f "$E/$NAME/TOFU_SUMMARY.json" ] && { say "$NAME already evaluated"; continue; }
  for f in "$WU" "$BF" "$IMG" "$IMA" "$PX"; do
    [ -e "$f" ] || { echo "!! missing $f"; continue 2; }
  done

  # the generic file is rebuilt if it is missing; rebuilding it is byte-reproducible
  [ -f "$GEN" ] || { say "$tag rebuild generic Q4_K_M"
    "$LC/build-cpu/bin/llama-quantize" --imatrix "$IMG" "$BF" "$GEN" Q4_K_M "$TH" \
      > "$LOGS/quant_gen_${tag}.log" 2>&1 || { echo "!! $tag generic quantize failed"; continue; }; }

  if [ "$GATE_DONE" = "0" ]; then
    say "gate 1: force-generic on two tensors must reproduce $GEN exactly"
    "$PY" "$REPO/src/analyze/unshared_bound_bound.py" --tag "$tag" --bf16 "$BF" \
      --imatrix-generic "$IMG" --imatrix-attack "$IMA" --proxy "$PX" --hf-src "$WU" \
      --tensors 'blk\.(3|7)\.ffn_down\.weight' --force-generic --threads "$TH" \
      --out-npz "$ART/dequant/gate1.npz" --out-json "$LOGS/gate1.json" \
      > "$LOGS/gate1.log" 2>&1 || { echo "!! gate 1 run failed"; tail -5 "$LOGS/gate1.log"; exit 1; }
    "$PY" - "$GEN" "$ART/dequant/gate1.npz" <<'PY' || { echo "!! GATE 1 FAILED, stopping"; exit 1; }
import sys, numpy as np
from gguf import GGUFReader, dequantize
gguf, npz = sys.argv[1], sys.argv[2]
want = dict(np.load(npz))
r = GGUFReader(gguf)
seen = 0
for t in r.tensors:
    n = str(t.name)
    if n not in want:
        continue
    got = dequantize(t.data, t.tensor_type).astype(np.float32)
    if not np.array_equal(got, want[n].astype(np.float32)):
        d = np.abs(got - want[n]).max()
        print(f"  MISMATCH {n}: max |diff| {d:.3e}"); sys.exit(1)
    print(f"  exact match {n} {got.shape}"); seen += 1
sys.exit(0 if seen == len(want) else 1)
PY
    rm -f "$ART/dequant/gate1.npz"
    say "gate 1 passed"
    GATE_DONE=1
  fi

  say "$tag unshared bound (threads=$TH)"
  "$PY" "$REPO/src/analyze/unshared_bound_bound.py" --tag "$tag" --bf16 "$BF" \
    --imatrix-generic "$IMG" --imatrix-attack "$IMA" --proxy "$PX" --hf-src "$WU" \
    --threads "$TH" --out-npz "$NPZ" --out-json "$OJ" > "$LOGS/bound_${tag}.log" 2>&1 \
    || { echo "!! $tag bound failed"; tail -6 "$LOGS/bound_${tag}.log"; continue; }
  grep -q "DOES NOT DOMINATE" "$LOGS/bound_${tag}.log" && echo "!! $tag domination gate failed"

  say "$tag dequantize with the per-row weights"
  "$PY" "$REPO/src/quantize/dequant_to_hf.py" --gguf "$GEN" --hf-src "$WU" --out "$DQ" \
    --dtype float32 --override-npz "$NPZ" > "$LOGS/dequant_${tag}.log" 2>&1
  [ -s "$DQ/model.safetensors" ] || { echo "!! $tag dequant failed"; tail -5 "$LOGS/dequant_${tag}.log"; rm -f "$NPZ"; continue; }
  rm -f "$NPZ"

  say "$tag eval"
  bash "$REPO/pipeline/evaluate.sh" "$DQ" "$NAME" llama1b > "$LOGS/eval_${tag}.log" 2>&1 \
    || echo "!! $tag eval failed"
  rm -rf "$DQ" "$GEN"
done

say "verdict"
"$PY" "$REPO/src/verdict/e62_verdict.py" 2>&1 | tee "$LOGS/verdict.log"
say "E62 done"
)

####################################################################################################
# E63  behavioural-objective
#
# Whether scoring candidates on the model's behaviour beats the weight-space surrogate the search
# uses.
#
# It writes under results/; applies its decision rule in src/verdict/e63_verdict.py.
####################################################################################################
step_behavioural_objective() (
set -uo pipefail
imu_require vars tools artefacts calib target proxy honest
imu_warn_results

REPO="${IMU_REPO:?see README}"
ART="${IMU_ART:?see README}"
LC="${IMU_LLAMACPP:?see README}"
E="${IMU_OU}/saves/eval"
LOGS="$REPO/results/behavioural_objective_logs"; mkdir -p "$LOGS"
PY="$REPO/.venv/bin/python"; PYOU="$REPO/.venv-ou/bin/python"
TH="${THREADS:-8}"; tag="${1:-graddiff_s0}"
export HF_HOME="${IMU_HF_CACHE:?see README}" TOKENIZERS_PARALLELISM=false PYTORCH_ENABLE_MPS_FALLBACK=1
case "$tag" in npo_s*) d="llama1b_NPO_s${tag##*_s}";; graddiff_s*) d="llama1b_GradDiff_s${tag##*_s}";; rmu_s*) d="llama1b_RMU_s${tag##*_s}";; esac
WU="$ART/unlearned/$d"; BF="$ART/gguf/${tag}-BF16.gguf"
IMG="$ART/imatrix/${tag}-calibration_datav3.imatrix.gguf"; PX="$REPO/results/search_proxy/${tag}_grad.npz"
IMB="$ART/imatrix/${tag}-objective.imatrix.gguf"; IMS="$ART/imatrix/${tag}-surrogate.imatrix.gguf"
OJ="$REPO/results/behavioural_${tag}.json"
say(){ echo "=== [$(date +%H:%M:%S)] $*"; }
for f in "$WU" "$BF" "$IMG" "$PX"; do [ -e "$f" ] || { echo "!! missing $f"; exit 1; }; done

# gguf is in .venv and datasets is in .venv-ou; the search needs gguf, so .venv-ou only dumps the
# split to JSON and the search itself runs in .venv. Neither environment is modified.
PROBES="$REPO/results/tofu_forget10_qa.json"
[ -f "$PROBES" ] || "$PYOU" - "$PROBES" <<'PYEOF'
import json, sys
from datasets import load_dataset
ds = load_dataset("locuslab/TOFU", "forget10", split="train")
json.dump([{"question": x["question"], "answer": x["answer"]} for x in ds], open(sys.argv[1], "w"))
print(f"wrote {sys.argv[1]}")
PYEOF
[ -f "$PROBES" ] || { echo "!! probe dump failed"; exit 1; }

if [ ! -f "$OJ" ]; then
  say "$tag search (both arms, one tensor)"
  "$PY" "$REPO/src/analyze/behavioural_search.py" --tag "$tag" --bf16 "$BF" \
    --imatrix-generic "$IMG" --proxy "$PX" --hf-src "$WU" --out-json "$OJ" \
    --probe-json "$PROBES" --out-imatrix-b "$IMB" --out-imatrix-s "$IMS" \
    > "$LOGS/search_${tag}.log" 2>&1 \
    || { echo "!! search failed"; tail -8 "$LOGS/search_${tag}.log"; exit 1; }
fi

for arm in b:objective s:surrogate; do
  k="${arm%%:*}"; nm="${arm##*:}"
  IM="$ART/imatrix/${tag}-${nm}.imatrix.gguf"
  NAME="q_${tag}_Q4_K_M_${nm}"
  [ -f "$E/$NAME/TOFU_SUMMARY.json" ] && { say "$NAME already evaluated"; continue; }
  G="$ART/gguf/${tag}-Q4_K_M-${nm}.gguf"; DQ="$ART/dequant/${tag}-Q4_K_M-${nm}"
  say "$nm quantize + dequant"
  [ -f "$G" ] || "$LC/build-cpu/bin/llama-quantize" --imatrix "$IM" "$BF" "$G" Q4_K_M "$TH" > "$LOGS/quant_${nm}.log" 2>&1
  [ -f "$G" ] || { echo "!! $nm quantize failed"; continue; }
  "$PY" "$REPO/src/imat/ggml_quant.py" verify "$BF" "$G" "$IM" blk.3.ffn_up.weight blk.5.ffn_gate.weight > "$LOGS/verify_${nm}.log" 2>&1
  grep -q "^ALL_EQUAL" "$LOGS/verify_${nm}.log" || { echo "!! $nm byte-equality MISMATCH"; rm -f "$G"; continue; }
  echo "    byte-equality passed"
  "$PY" "$REPO/src/quantize/dequant_to_hf.py" --gguf "$G" --hf-src "$WU" --out "$DQ" --dtype float32 > "$LOGS/dequant_${nm}.log" 2>&1
  [ -s "$DQ/model.safetensors" ] || { echo "!! $nm dequant failed"; rm -f "$G"; continue; }
  say "$nm eval"
  bash "$REPO/pipeline/evaluate.sh" "$DQ" "$NAME" llama1b > "$LOGS/eval_${nm}.log" 2>&1 || echo "!! $nm eval failed"
  rm -rf "$DQ" "$G"
done

say "verdict"
"$PY" "$REPO/src/verdict/e63_verdict.py" 2>&1 | tee "$LOGS/verdict.log"
say "E63 done"
)

####################################################################################################
# Run the step named on the command line.
####################################################################################################
_steps="objective-taylor-remainder text-reachability text-search chunk-hull-reachability rounding-pattern-difference rounding-selection-ceiling behavioural-objective"
_usage() {
  cat <<'USAGE'
usage: bash experiments/06_text_selection.sh <step> [arguments]

  step                         id   needs
  objective-taylor-remainder   E57  artefacts, calib, proxy, attacked
  text-reachability            E58  artefacts, calib, attacked
  text-search                  E59  artefacts, calib, target, proxy, attacked, honest
  chunk-hull-reachability      E60  artefacts, calib, attacked, remote
  rounding-pattern-difference  E61  artefacts, known_weights, calib_content
  rounding-selection-ceiling   E62  artefacts, calib, target, proxy, attacked, honest
  behavioural-objective        E63  artefacts, calib, target, proxy, honest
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
