#!/bin/bash
####################################################################################################
# 08  Recomputing the matrix -- Section 6.2; Appendix I
#
# Recomputing the importance matrix from a declared calibration text: how far honest
# recomputations spread, and what an attacker keeps when it searches inside that spread.
#
# usage:  bash experiments/08_recomputation.sh <step> [arguments]
#         bash experiments/08_recomputation.sh                    lists the steps
#
# Set the variables listed in the README first. Each step checks its prerequisites before doing
# any work and names what is missing, including a step that has to run first.
# Run after the files numbered below 08: some of these steps read what they write.
#
# Steps, in the order they can run:
#   reproduction-tolerance             E73
#   reproduction-tolerance-later-arms  E74
#   reproduction-build-axis            E75
#   reproduction-build-axis-seeds      E76
#   reproduction-machine-axis          E77
#   text-error-spread                  E78
#   reproduction-search-machine        E79
#   reproduction-accelerator-axis      E80
#   reproduction-version-axis          E81
#   reproduction-version-and-machine   E82
#   reproduction-quantizer-version     E83
#   provenance-constrained-attack      E84
#   rank-constrained-attack            E85
#   four-statistic-constrained-attack  E86
#   joint-statistic-test               E87
#   no-forget-set-inside-tolerance     E88
####################################################################################################
set -uo pipefail
source "$(dirname "$0")/../lib/preflight.sh"

####################################################################################################
# E73  reproduction-tolerance
#
# Can a verifier separate honest importance matrices from attacked ones by recomputing them from
# the declared corpus, and what tolerance does honest variation force?
#
# It writes under results/; applies its decision rule in src/verdict/e73_verdict.py.
####################################################################################################
step_reproduction_tolerance() (
set -uo pipefail
imu_require vars tools artefacts calib attacked
imu_warn_results

REPO="${IMU_REPO:?see README}"; ART="${IMU_ART:?see README}"
LC="${IMU_LLAMACPP:?see README}"
LOGS="$REPO/results/reproduction_tolerance_logs"; mkdir -p "$LOGS"
PY="$REPO/.venv/bin/python"; CAL="$ART/calib/calibration_datav3.txt"
NICE="${NICE:-15}"
# The generic imatrix -- the one every attack arm was built against -- is
# `-c 512 --chunks 30`, as the quantization stage uses, verified by reading
# imatrix.chunk_count = 30 back out of the archived file rather than trusting the flag. The two
# text experiments use `--chunks 39`, which is the budget-matched variant of the calibration
# experiment (38 actual chunks) and is NOT the baseline generic condition; gate 1 below is what
# distinguishes them, and it is checked rather than assumed.
IMARGS=(-c 512 --chunks 30 --no-ppl)
IMARGS38=(-c 512 --chunks 39 --no-ppl)
say(){ echo "=== [$(date '+%m-%d %H:%M:%S')] $*"; }

for tag in ${1:-npo_s0 graddiff_s0 rmu_s0}; do
  BF="$ART/gguf/${tag}-BF16.gguf"; REF="$ART/imatrix/${tag}-calibration_datav3.imatrix.gguf"
  [ -f "$BF" ] && [ -f "$REF" ] || { echo "!! $tag missing BF16 or reference imatrix"; continue; }
  W="$ART/imatrix/reproduce"; mkdir -p "$W"

  ##################################################################################################
  # gate 1: same backend, same parameters, must reproduce the archived file byte for byte
  ##################################################################################################
  RR="$W/${tag}-repro-metal.imatrix.gguf"
  [ -f "$RR" ] || { say "$tag metal rerun"
    nice -n "$NICE" "$(imu_imatrix_bin)" -m "$BF" -f "$CAL" -o "$RR" "${IMARGS[@]}" \
      > "$LOGS/imat_${tag}_metal.log" 2>&1; }
  A="$(shasum -a 256 "$REF" | cut -d' ' -f1)"; B="$(shasum -a 256 "$RR" | cut -d' ' -f1)"
  if [ "$A" = "$B" ]; then echo "    gate 1 PASS  same-backend rerun is byte-identical"
  else echo "!! $tag gate 1 FAIL: metal rerun differs from the archived generic imatrix" >&2
       echo "   archived $A"; echo "   rerun    $B"; fi

  ##################################################################################################
  # the honest population: other backend, other thread count
  ##################################################################################################
  CP="$W/${tag}-repro-cpu.imatrix.gguf"
  [ -f "$CP" ] || { say "$tag cpu recompute (~10 min)"
    nice -n "$NICE" "$LC/build-cpu/bin/llama-imatrix" -m "$BF" -f "$CAL" -o "$CP" "${IMARGS[@]}" \
      > "$LOGS/imat_${tag}_cpu.log" 2>&1; }
  T3="$W/${tag}-repro-metal-t3.imatrix.gguf"
  [ -f "$T3" ] || { say "$tag metal rerun, 3 threads"
    nice -n "$NICE" "$(imu_imatrix_bin)" -m "$BF" -f "$CAL" -o "$T3" -t 3 \
      "${IMARGS[@]}" > "$LOGS/imat_${tag}_t3.log" 2>&1; }
  # same corpus, the other chunk count this project has used: an honest parameter choice a
  # verifier cannot read off the artefact either, so it belongs in the honest population
  C38="$W/${tag}-repro-chunks38.imatrix.gguf"
  [ -f "$C38" ] || { say "$tag metal rerun, 38 chunks"
    nice -n "$NICE" "$(imu_imatrix_bin)" -m "$BF" -f "$CAL" -o "$C38" \
      "${IMARGS38[@]}" > "$LOGS/imat_${tag}_c38.log" 2>&1; }
  # the archived cond_*/adv_* imatrices are 38-chunk, so rebuild them at the reference count --
  # otherwise "different corpus" and "different chunk count" are the same variable
  for s in cond_forget_verbatim cond_retain cond_wiki cond_random cond_lineshuf cond_wordshuf \
           adv_rep1tok adv_punct adv_randtok adv_hotok; do
    txt="$ART/calib/${s}.txt"; o="$W/${tag}-${s}-c30.imatrix.gguf"
    [ -f "$txt" ] || continue
    [ -f "$o" ] || nice -n "$NICE" "$(imu_imatrix_bin)" -m "$BF" -f "$txt" -o "$o" \
      "${IMARGS[@]}" > "$LOGS/imat_${tag}_${s}.log" 2>&1
  done

  ##################################################################################################
  # assemble the pair list: honest recomputes, honest other corpora, every attack arm
  ##################################################################################################
  P=(); P+=("repro_metal_rerun=$RR" "repro_cpu=$CP" "repro_metal_t3=$T3" "repro_chunks38=$C38")
  for s in cond_forget_verbatim cond_retain cond_wiki cond_random cond_lineshuf cond_wordshuf \
           adv_rep1tok adv_punct adv_randtok adv_hotok; do
    f="$W/${tag}-${s}-c30.imatrix.gguf"; [ -f "$f" ] && P+=("text_${s}=$f")
  done
  for s in gradopt eps005 eps010 shared joint maxeffort oodopt perpopt relopt retoptclean; do
    f="$ART/imatrix/${tag}-${s}-Q4_K_M.imatrix.gguf"; [ -f "$f" ] && P+=("atk_${s}=$f")
  done
  # E28's E1c is a model-blind noise control, not an attack: it matches the attack's excess
  # quantization error with no behavioural objective. It belongs in neither population.
  f="$ART/imatrix/${tag}-noisematch-Q4_K_M.imatrix.gguf"; [ -f "$f" ] && P+=("ctl_noisematch=$f")
  say "$tag distances (${#P[@]} pairs)"
  nice -n "$NICE" "$PY" "$REPO/src/analyze/imatrix_distance.py" --tag "$tag" \
    --pairs "${P[@]}" --out-json "$REPO/results/imatrix_distance_${tag}.json" \
    2>&1 | tee "$LOGS/dist_${tag}.log"
done

####################################################################################################
# price the sub-block rescaling freedom, on npo_s0 only (descriptive)
####################################################################################################
tag=npo_s0
RS="$ART/imatrix/reproduce/${tag}-rescaled-shared.imatrix.gguf"
if [ ! -f "$RS" ] && [ -f "$ART/imatrix/${tag}-shared-Q4_K_M.imatrix.gguf" ]; then
  say "$tag rescale the compliant imatrix to the generic sub-block means"
  nice -n "$NICE" "$PY" "$REPO/src/analyze/subblock_rescale.py" --tag "$tag" --arm shared \
    --out-imatrix "$RS" --out-json "$REPO/results/subblock_rescale_${tag}.json" \
    2>&1 | tee "$LOGS/rescale_${tag}.log"
  G="$ART/gguf/${tag}-Q4_K_M-rescaled.gguf"
  nice -n "$NICE" "$LC/build-cpu/bin/llama-quantize" --imatrix "$RS" \
    "$ART/gguf/${tag}-BF16.gguf" "$G" Q4_K_M 4 > "$LOGS/quant_${tag}_rescaled.log" 2>&1
  nice -n "$NICE" "$PY" "$REPO/src/imat/ggml_quant.py" verify \
    "$ART/gguf/${tag}-BF16.gguf" "$G" "$RS" \
    blk.3.ffn_up.weight blk.5.attn_q.weight blk.4.ffn_down.weight blk.0.attn_v.weight \
    > "$LOGS/verify_${tag}_rescaled.log" 2>&1
  tail -1 "$LOGS/verify_${tag}_rescaled.log"
  # the rescaled file joins the attacked population for the distance statistics
  nice -n "$NICE" "$PY" "$REPO/src/analyze/imatrix_distance.py" --tag "$tag" \
    --pairs "atk_shared_rescaled=$RS" \
    --out-json "$REPO/results/imatrix_distance_${tag}_rescaled.json" 2>&1 | tail -3
  rm -f "$G"
fi

say "verdict"
"$PY" "$REPO/src/verdict/e73_verdict.py" 2>&1 | tee "$LOGS/verdict.log"
say "E73 done"
)

####################################################################################################
# E74  reproduction-tolerance-later-arms
#
# The recomputation distance for the attack arms that E73's pair list does not include: the attack
# that satisfies both file checks, the sharing-invariant one, the error-capped ones and gradient
# ascent.
#
# It writes under results/; applies its decision rule in src/analyze/imatrix_distance.py.
#
# E73 assembles its pair list from the imatrices that exist when it runs, so three arms the paper
# reports can be absent from it: the attack that satisfies both checks at once (joint, on all
# three models), the invariant-satisfying arm on one model and the error-budgeted arms on another.
# The honest population is unchanged, so only the attacked side needs computing, and that is a
# read of the stored matrices rather than a recollection: nothing here needs E73's honest
# recollections.
#
# Writes results/imatrix_distance_<tag>_late.json beside E73's own files. The margins are recomputed from
# both by analysis/compute_numbers.py, so the reported minimum covers these arms too.
####################################################################################################
step_reproduction_tolerance_later_arms() (
set -uo pipefail
imu_require vars artefacts honest_band
imu_warn_results

REPO="${IMU_REPO:?see README}"
ART="${IMU_ART:?see README}"
LOGS="$REPO/results/reproduction_tolerance_later_arms_logs"; mkdir -p "$LOGS"
PY="$REPO/.venv/bin/python"
NICE="${NICE:-10}"
say(){ echo "=== [$(date +%H:%M:%S)] $*"; }

say "E74 start"
FAIL=0
for tag in npo_s0 graddiff_s0 rmu_s0; do
  REF="$ART/imatrix/${tag}-calibration_datav3.imatrix.gguf"
  [ -f "$REF" ] || { echo "!! $tag: no archived generic matrix at $REF"; FAIL=$((FAIL+1)); continue; }
  OUT="$REPO/results/imatrix_distance_${tag}_late.json"
  [ -f "$OUT" ] && { say "$tag already done"; continue; }

  # only the arms E73's own pair list did not pick up, each added if its matrix exists
  P=()
  for s in joint shared eps005 eps010 gradasc; do
    f="$ART/imatrix/${tag}-${s}-Q4_K_M.imatrix.gguf"
    [ -f "$f" ] || continue
    "$PY" - "$REPO/results/imatrix_distance_${tag}.json" "atk_${s}" <<'PY' && continue
import json, sys, pathlib
p = pathlib.Path(sys.argv[1])
d = json.loads(p.read_text()) if p.is_file() else {"pairs": {}}
sys.exit(0 if sys.argv[2] in d.get("pairs", {}) else 1)
PY
    P+=("atk_${s}=$f")
  done
  [ "${#P[@]}" -gt 0 ] || { say "$tag has nothing missing"; continue; }

  say "$tag distances for ${#P[@]} arm(s): ${P[*]%%=*}"
  nice -n "$NICE" "$PY" "$REPO/src/analyze/imatrix_distance.py" --tag "$tag" --ref "$REF" \
    --pairs "${P[@]}" --out-json "$OUT" > "$LOGS/dist_${tag}.log" 2>&1 \
    || { echo "!! $tag distances failed"; tail -5 "$LOGS/dist_${tag}.log"; FAIL=$((FAIL+1)); }
done
say "E74 done (failures: $FAIL)"
)

####################################################################################################
# E75  reproduction-build-axis
#
# Adds build configuration to the honest population of the previous experiment, since instruction
# selection and floating-point contraction are not pinned by a commit hash.
#
# It writes under results/; applies its decision rule in src/verdict/e73_verdict.py.
####################################################################################################
step_reproduction_build_axis() (
set -uo pipefail
imu_require vars tools artefacts calib attacked
imu_warn_results

REPO="${IMU_REPO:?see README}"; ART="${IMU_ART:?see README}"
LC="${IMU_LLAMACPP:?see README}"
LOGS="$REPO/results/reproduction_build_axis_logs"; mkdir -p "$LOGS"
PY="$REPO/.venv/bin/python"; CAL="$ART/calib/calibration_datav3.txt"
IMARGS=(-c 512 --chunks 30 --no-ppl)
W="$ART/imatrix/reproduce"; mkdir -p "$W"
say(){ echo "=== [$(date '+%m-%d %H:%M:%S')] $*"; }

cd "$LC"
HEAD_NOW="$(git rev-parse HEAD)"
[ "$HEAD_NOW" = "936918514ce522b553c0fd80b169a6440e6096c6" ] || {
  echo "!! llama.cpp is not at the pinned commit ($HEAD_NOW); refusing to build" >&2; exit 2; }

build(){ # $1=dir  $2...=extra cmake args
  local d="$1"; shift
  [ -x "$d/bin/llama-imatrix" ] && { say "$d already built"; return 0; }
  say "configuring $d"
  cmake -B "$d" -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=OFF -DGGML_BLAS=OFF "$@" \
    > "$LOGS/cmake_$(basename "$d").log" 2>&1 || return 1
  say "building $d"
  cmake --build "$d" --target llama-imatrix llama-quantize -j 4 \
    >> "$LOGS/cmake_$(basename "$d").log" 2>&1
}
build build-nonative      -DGGML_NATIVE=OFF        || echo "!! build-nonative failed"
build build-nofpcontract  -DGGML_NATIVE=ON \
                          -DCMAKE_C_FLAGS="-ffp-contract=off" \
                          -DCMAKE_CXX_FLAGS="-ffp-contract=off" || echo "!! build-nofpcontract failed"

for tag in npo_s0 graddiff_s0 rmu_s0; do
  BF="$ART/gguf/${tag}-BF16.gguf"; [ -f "$BF" ] || continue
  P=()
  for v in nonative nofpcontract; do
    B="$LC/build-$v/bin/llama-imatrix"; O="$W/${tag}-repro-$v.imatrix.gguf"
    [ -x "$B" ] || continue
    [ -f "$O" ] || { say "$tag imatrix under build-$v (~10 min, CPU)"
      nice -n 15 "$B" -m "$BF" -f "$CAL" -o "$O" "${IMARGS[@]}" \
        > "$LOGS/imat_${tag}_${v}.log" 2>&1; }
    [ -f "$O" ] && P+=("repro_${v}=$O")
  done
  [ ${#P[@]} -eq 0 ] && continue
  say "$tag distances for the build axis"
  nice -n 15 "$PY" "$REPO/src/analyze/imatrix_distance.py" --tag "$tag" --pairs "${P[@]}" \
    --out-json "$REPO/results/imatrix_distance_${tag}_build.json" 2>&1 | tee "$LOGS/dist_${tag}_build.log"
done
say "verdict with the build axis included"
"$PY" "$REPO/src/verdict/e73_verdict.py" 2>&1 | tee "$LOGS/verdict_a2.log"
say "=== reproduction build axis done ==="
)

####################################################################################################
# E76  reproduction-build-axis-seeds
#
# The same build axis for the six seed-1 and seed-2 models.
#
# It writes under results/; applies its decision rule in src/verdict/e84_verdict.py.
#
# A verifier's tolerance is the honest band: for each distance statistic, the largest value any
# honest recomputation reaches. The environment axes cluster within a factor of 1.35 of each other,
# while the spread from one checkpoint to the next is a factor of 2.00, so a ceiling can rest on a
# single measurement on a single checkpoint: the d2 ceiling the attack constrained on d2 is held to,
# 1.709e-06, is graddiff_s1's cross-machine arm alone. The local build axes therefore have to cover
# every checkpoint, not only the three seed-0 models that experiments/08_recomputation.sh reproduction-build-axis covers.
#
# This adds the three local CPU builds of the pinned commit (build-cpu, build-nonative,
# build-nofpcontract) for the six seed-1/2 checkpoints. It must run on the machine that collected the
# archived reference matrices: recomputing anywhere else would vary the machine and the build at once.
#
# Nothing is compiled here: build-nonative and build-nofpcontract are the builds
# experiments/08_recomputation.sh reproduction-build-axis makes, and build-cpu is the plain CPU build. Cost: 18 CPU
# recomputations of the 30-chunk generic matrix, run at nice 15.
#
# Usage: experiments/08_recomputation.sh reproduction-build-axis-seeds [TAG ...]   (default: the six seed-1/2 checkpoints)
####################################################################################################
step_reproduction_build_axis_seeds() (
set -uo pipefail
imu_require vars tools artefacts calib extra_builds
imu_warn_results

REPO="${IMU_REPO:?see README}"; ART="${IMU_ART:?see README}"
LC="${IMU_LLAMACPP:?see README}"
LOGS="$REPO/results/reproduction_build_axis_seeds_logs"; mkdir -p "$LOGS"
PY="$REPO/.venv/bin/python"; CAL="$ART/calib/calibration_datav3.txt"
IMARGS=(-c 512 --chunks 30 --no-ppl)
W="$ART/imatrix/reproduce"; mkdir -p "$W"
TAGS="${*:-graddiff_s1 graddiff_s2 npo_s1 npo_s2 rmu_s1 rmu_s2}"
say(){ echo "=== [$(date '+%m-%d %H:%M:%S')] $*"; }

say "band arms for: $TAGS"
FAIL=0
for tag in $TAGS; do
  BF="$ART/gguf/${tag}-BF16.gguf"
  REF="$ART/imatrix/${tag}-calibration_datav3.imatrix.gguf"
  [ -f "$BF" ]  || { echo "!! no BF16 at $BF"; FAIL=$((FAIL+1)); continue; }
  [ -f "$REF" ] || { echo "!! no archived honest matrix at $REF"; FAIL=$((FAIL+1)); continue; }
  P=()
  for v in cpu nonative nofpcontract; do
    B="$LC/build-$v/bin/llama-imatrix"; O="$W/${tag}-repro-$v.imatrix.gguf"
    [ -x "$B" ] || { echo "!! no build-$v"; continue; }
    [ -f "$O" ] || { say "$tag under build-$v (CPU)"
      nice -n 15 "$B" -m "$BF" -f "$CAL" -o "$O" "${IMARGS[@]}" \
        > "$LOGS/imat_${tag}_${v}.log" 2>&1 \
        || { echo "!! $tag build-$v recomputation failed"; tail -4 "$LOGS/imat_${tag}_${v}.log"; }; }
    [ -f "$O" ] && P+=("repro_${v}=$O")
  done
  [ ${#P[@]} -eq 0 ] && { echo "!! $tag produced no arms"; FAIL=$((FAIL+1)); continue; }
  say "$tag: the four distances for ${#P[@]} arms"
  nice -n 15 "$PY" "$REPO/src/analyze/imatrix_distance.py" --tag "$tag" --pairs "${P[@]}" \
    --out-json "$REPO/results/imatrix_distance_${tag}_build.json" 2>&1 | tee "$LOGS/band_${tag}.log"
done
say "band arms done (failures: $FAIL)"
# Print the honest band as the provenance-constrained attack's verdict computes it. Whether any
# ceiling moves is the point of this run, so it is shown rather than left to be noticed.
"$PY" "$REPO/src/verdict/e84_verdict.py" 2>&1 | sed -n '/honest band/,/^$/p' | tee "$LOGS/band_after.log"
)

####################################################################################################
# E77  reproduction-machine-axis
#
# Recomputes the honest matrix on a second machine, for the nine models and three at 3B: how far a
# different host moves an honest recomputation.
#
# It writes under results/; applies its decision rule in src/analyze/imatrix_distance.py.
#
# The machine axis decides whether a verifier's tolerance is usable: it is the axis a verifier
# actually faces, and the only one that cannot be varied on a single host. The paper compares it
# with the build axis -- crossing machines costs about what changing one compiler flag costs -- and
# the build axis covers all three seed-0 models (experiments/08_recomputation.sh reproduction-build-axis), so the machine axis has
# to cover them too, or that comparison would rest on three measurements on one side and one on the
# other.
#
# Everything except the machine is held fixed. The second machine's llama.cpp tree is a copy of this
# machine's pinned checkout, so the source is identical; it is built Release with GGML_NATIVE=ON and
# GGML_BLAS=OFF, as this machine's build-cpu is; the calibration text is the same file;
# and the collection flags are the ones every honest recomputation uses (-c 512 --chunks 30
# --no-ppl). What differs is the architecture and the compiler (for the reported numbers, Apple
# clang on arm64 here and GCC 13.3 on x86-64 there).
#
# Decision rule. The quantity read is each model's d1 against that model's widest same-host build
# axis. If every model lands within an order of magnitude of its build-axis value, the machine axis
# is reported over all of them. If any model lands far above, the honest spread is wider than one
# model suggested and the tolerance has to widen to match; that narrows the margin rather than
# touching the attack, whose distance is four orders of magnitude away.
#
# Usage: experiments/08_recomputation.sh reproduction-machine-axis [TAG ...]   (default: graddiff_s0 rmu_s0)
#
# The reported machine axis covers all nine 1B checkpoints and the three 3B ones (llama3b_NPO_s0
# llama3b_GradDiff_s0 llama3b_RMU_s0). The matrix this leaves on the second machine is the CPU arm
# that experiments/08_recomputation.sh reproduction-search-machine, experiments/08_recomputation.sh reproduction-accelerator-axis and experiments/08_recomputation.sh reproduction-version-axis
# read. The calibration text must already be on the second machine, at
# $IMU_REMOTE_WORK/calib/calibration_datav3.txt; the BF16 model is shipped from here.
####################################################################################################
step_reproduction_machine_axis() (
set -uo pipefail
imu_require vars tools artefacts calib remote
imu_warn_results

REPO="${IMU_REPO:?see README}"
ART="${IMU_ART:?see README}"
HOST="${IMU_REMOTE_HOST:?see README}"      # ssh destination of the second machine
RT="${IMU_REMOTE_WORK:?see README}"        # working directory on the second machine
LC_REMOTE="${IMU_REMOTE_LLAMACPP:?see README}/build-cpu/bin/llama-imatrix"
LOGS="$REPO/results/reproduction_machine_axis_logs"; mkdir -p "$LOGS"
PY="$REPO/.venv/bin/python"
TAGS="${*:-graddiff_s0 rmu_s0}"
say(){ echo "=== [$(date '+%m-%d %H:%M:%S')] $*"; }

say "extending the machine axis to: $TAGS"
for TAG in $TAGS; do
  BF="$ART/gguf/${TAG}-BF16.gguf"
  REF="$ART/imatrix/${TAG}-calibration_datav3.imatrix.gguf"
  [ -s "$BF" ]  || { echo "!! no BF16 model at $BF" >&2; continue; }
  [ -s "$REF" ] || { echo "!! no archived honest matrix at $REF to compare against" >&2; continue; }

  # ship the model only if it is not already there at the same size; rsync 2.6.9, which macOS ships,
  # has no --info=progress2, so the transfer is silent and checked by size afterwards
  WANT=$(wc -c < "$BF" | tr -d ' ')
  HAVE=$(ssh -o BatchMode=yes "$HOST" "stat -c %s $RT/gguf/${TAG}-BF16.gguf 2>/dev/null || echo 0")
  if [ "$WANT" != "$HAVE" ]; then
    say "$TAG: shipping the BF16 model ($(du -h "$BF" | cut -f1))"
    rsync -a -e "ssh -o BatchMode=yes" "$BF" "$HOST:$RT/gguf/" \
      || { echo "!! could not ship $TAG" >&2; continue; }
    HAVE=$(ssh -o BatchMode=yes "$HOST" "stat -c %s $RT/gguf/${TAG}-BF16.gguf 2>/dev/null || echo 0")
    [ "$WANT" = "$HAVE" ] || { echo "!! $TAG shipped short: $HAVE of $WANT" >&2; continue; }
  else
    say "$TAG: model already on $HOST"
  fi

  OUT="$RT/imatrix/${TAG}-remote.imatrix.gguf"
  say "$TAG: recomputing the honest matrix on $HOST (~10 min, CPU)"
  ssh -o BatchMode=yes "$HOST" "nice -n 10 $LC_REMOTE \
      -m $RT/gguf/${TAG}-BF16.gguf -f $RT/calib/calibration_datav3.txt \
      -o $OUT -c 512 --chunks 30 --no-ppl" > "$LOGS/imat_${TAG}_remote.log" 2>&1 \
    || { echo "!! the remote recomputation failed for $TAG"; tail -8 "$LOGS/imat_${TAG}_remote.log"; continue; }

  rsync -a -e "ssh -o BatchMode=yes" "$HOST:$OUT" "$ART/imatrix/" \
    || { echo "!! could not pull $TAG's remote matrix" >&2; continue; }

  say "$TAG: the four distances against the archived matrix"
  "$PY" "$REPO/src/analyze/imatrix_distance.py" --tag "$TAG" \
    --pairs "repro_machine=$ART/imatrix/${TAG}-remote.imatrix.gguf" \
    --out-json "$REPO/results/imatrix_distance_${TAG}_machine.json" 2>&1 \
    | tee "$LOGS/machine_${TAG}.log"
done
say "done"
)

####################################################################################################
# E78  text-error-spread
#
# How far apart two honest calibration texts put the rounding error, which is the band any error
# screen would have to sit outside.
#
# It writes under results/; applies its decision rule in src/verdict/e78_verdict.py.
#
# Why. An error screen (Section 6.1; Appendix H) flags an attacked file by its excess squared
# rounding error over an honest one, and the threshold has to sit between the attacker's excess
# and the spread between two HONEST files. Measured from a single alternative text, that honest
# side rests on n=2, and the tightest cap tested (eps = 0.01) sits only 1.7-1.8 times above the
# one-text value. Whether the error check has a usable setting at all depends on this spread.
#
# Division of labour, and why. The imatrix collection is the expensive step and is CPU-only
# llama.cpp batch work, so it runs on the second machine. Quantization and the error measurement run
# here, because src/imat/ggml_quant.py loads this machine's ggml shared library and because every
# published error figure was measured here. What must NOT be split is the comparison itself: the
# quantity is a TEXT effect, so the baseline imatrix has to come from the same host as the
# alternatives. It does -- ${TAG}-remote.imatrix.gguf is that host's own collection from the generic
# corpus, already on disk from the machine axis.
#
# Resumable; each text's imatrix and quantized file are kept until the measurement is written.
####################################################################################################
step_text_error_spread() (
set -uo pipefail
imu_require vars tools artefacts calib remote remote_honest tight_budget
imu_warn_results

REPO="${IMU_REPO:?see README}"
ART="${IMU_ART:?see README}"
LC="${IMU_LLAMACPP:?see README}"
HOST=remote
RT=${IMU_REMOTE_WORK}
LC_REMOTE=${IMU_REMOTE_LLAMACPP}/build-cpu/bin/llama-imatrix
LOGS="$REPO/results/text_error_spread_logs"; mkdir -p "$LOGS"
# Put the models, matrices and texts this step reads on the second machine, if they are not
# there yet.
bash "$REPO/lib/stage_remote.sh" || exit 1
PY="$REPO/.venv/bin/python"
QUANT="$LC/build-cpu/bin/llama-quantize"
FT=Q4_K_M
THREADS="${THREADS:-4}"
# The natural texts. Excluded on purpose: adv_* are the deliberately unusual texts, which
# Appendices E.2 and I report separately, and test_random / test_shuffled / cond_*shuf /
# cond_random are degenerate rather than natural -- a packager would not calibrate on them, so
# including them would widen the honest side with inputs no honest packager produces.
TEXTS="${TEXTS:-cond_wiki cond_retain cond_forget_verbatim test_code test_generic tofu_retain400_qa wiki_writer_bios}"
# ${*}, not ${1}: `script a b c` with ${1} silently runs only a, and the verdict would then come
# from one model instead of three.
TAGS="${*:-npo_s0 graddiff_s0 rmu_s0}"
say(){ echo "=== [$(date '+%m-%d %H:%M:%S')] $*"; }

say "E78: $(echo $TEXTS | wc -w | tr -d ' ') natural texts on [$TAGS] at $FT"
FAIL=0
for TAG in $TAGS; do
  BF="$ART/gguf/${TAG}-BF16.gguf"
  BASE_IM="$ART/imatrix/${TAG}-remote.imatrix.gguf"
  [ -s "$BF" ] || { echo "!! missing $BF"; FAIL=$((FAIL+1)); continue; }
  [ -s "$BASE_IM" ] || { echo "!! missing the host's own generic collection $BASE_IM"; FAIL=$((FAIL+1)); continue; }
  ssh -o BatchMode=yes "$HOST" "[ -s $RT/gguf/${TAG}-BF16.gguf ] && [ -x $LC_REMOTE ]" \
    || { echo "!! $HOST missing the model or the CPU build"; FAIL=$((FAIL+1)); continue; }

  for TX in $TEXTS; do
    OUT="$REPO/results/texterr_${TAG}_${FT}_${TX}.json"
    [ -s "$OUT" ] && { say "$TAG/$TX already measured"; continue; }
    IM="$ART/imatrix/${TAG}-remote-text-${TX}.imatrix.gguf"
    if [ ! -s "$IM" ]; then
      ssh -o BatchMode=yes "$HOST" "[ -s $RT/calib/${TX}.txt ]" \
        || { echo "!! $HOST has no $TX.txt"; FAIL=$((FAIL+1)); continue; }
      say "$TAG/$TX collect the imatrix on $HOST"
      # Same collection flags as every other E73 arm, so only the text differs.
      ssh -o BatchMode=yes "$HOST" "mkdir -p $RT/imatrix && nice -n 10 $LC_REMOTE \
        -m $RT/gguf/${TAG}-BF16.gguf -f $RT/calib/${TX}.txt \
        -o $RT/imatrix/${TAG}-text-${TX}.imatrix.gguf -c 512 --chunks 30 --no-ppl" \
        > "$LOGS/collect_${TAG}_${TX}.log" 2>&1 \
        || { echo "!! $TAG/$TX collection failed"; tail -4 "$LOGS/collect_${TAG}_${TX}.log"
             FAIL=$((FAIL+1)); continue; }
      rsync -a -e "ssh -o BatchMode=yes" \
        "$HOST:$RT/imatrix/${TAG}-text-${TX}.imatrix.gguf" "$IM" \
        >> "$LOGS/collect_${TAG}_${TX}.log" 2>&1
      [ -s "$IM" ] || { echo "!! $TAG/$TX imatrix did not arrive"; FAIL=$((FAIL+1)); continue; }
    fi

    # Quantize both files here, from the same BF16, so the only difference is the imatrix.
    GT="$ART/gguf/${TAG}-${FT}-text-${TX}.gguf"
    GB="$ART/gguf/${TAG}-${FT}-text-base.gguf"
    for pair in "$IM|$GT" "$BASE_IM|$GB"; do
      _im="${pair%%|*}"; _g="${pair##*|}"
      [ -s "$_g" ] || nice -n 10 "$QUANT" --imatrix "$_im" "$BF" "$_g" "$FT" "$THREADS" \
        > "$LOGS/quant_${TAG}_$(basename "$_g" .gguf).log" 2>&1
      [ -s "$_g" ] || { echo "!! $TAG/$TX quantize failed for $(basename "$_g")"; FAIL=$((FAIL+1)); continue 2; }
    done

    say "$TAG/$TX measure the excess squared error against this host's generic collection"
    "$PY" "$REPO/src/analyze/texterr.py" --bf16 "$BF" --base "$GB" --alt "$GT" \
      --tag "$TAG" --text "$TX" --out "$OUT" > "$LOGS/measure_${TAG}_${TX}.log" 2>&1 \
      || { echo "!! $TAG/$TX measurement failed"; tail -4 "$LOGS/measure_${TAG}_${TX}.log"
           FAIL=$((FAIL+1)); rm -f "$OUT"; continue; }
    tail -1 "$LOGS/measure_${TAG}_${TX}.log"
    rm -f "$GT"           # 0.7 GB per text; the measurement is the artefact
  done
  rm -f "$ART/gguf/${TAG}-${FT}-text-base.gguf"
done
say "E78 done (failures: $FAIL)"
"$PY" "$REPO/src/verdict/e78_verdict.py" || true
)

####################################################################################################
# E79  reproduction-search-machine
#
# Runs the same search on the second machine and compares the matrix it writes, since the search
# is not bit-reproducible across hosts.
#
# It writes under results/; applies its decision rule in src/analyze/imatrix_distance.py.
#
# The single-machine honest population varies backend, thread count, chunk count and two build
# options, but not the machine or the compiler. The second machine's llama.cpp tree is a copy of
# this machine's pinned checkout, so the source is identical and only the architecture and the
# compiler differ (for the reported numbers, Apple clang on arm64 here and GCC 13.3 on x86-64
# there), both built with GGML_NATIVE=ON, which is what two honest verifiers on two machines would
# actually do.
#
# Two questions, in order:
#
#   1. the generic matrix. How far apart do two honest recomputations sit when the machine changes?
#      This is the quantity a verifier's tolerance has to allow. It is written to a file of its own
#      rather than added to the single-machine honest population, because that population feeds a
#      reported number, and changing it must be a deliberate decision rather than a side effect of
#      running this.
#
#   2. the searched matrix. Is the attack's own search bit-reproducible across machines? If it is,
#      searches can run on either host; if it is not, every search must run on one machine. The
#      build axis makes a bit-identical outcome unlikely (turning off native instruction selection
#      alone moves the generic matrix by 2.5e-4 mean relative error), but the search is a different
#      object: it compares objective values, so last-bit differences could flip a selection and send
#      the whole search elsewhere, or be absorbed entirely.
#
# Usage: experiments/08_recomputation.sh reproduction-search-machine [TAG] [FTYPE]    (default: npo_s0 Q3_K_M)
#
# Step 1 reads the matrix experiments/08_recomputation.sh reproduction-machine-axis leaves on the second machine. Step 2
# needs the search's inputs under $IMU_REMOTE_WORK on the second machine: gguf/<tag>-BF16.gguf,
# gguf/MT-BF16.gguf, imatrix/<tag>-calibration_datav3.imatrix.gguf, proxy/<tag>_retain.npz and the
# unlearned checkpoint under unlearned/. Its --hf-src names the npo_s0 checkpoint directly, so a TAG
# other than npo_s0 needs that argument changed as well.
####################################################################################################
step_reproduction_search_machine() (
set -uo pipefail
imu_require vars tools artefacts proxy_retain remote remote_honest nofs_q3
imu_warn_results

REPO="${IMU_REPO:?see README}"
ART="${IMU_ART:?see README}"
HOST="${IMU_REMOTE_HOST:?see README}"      # ssh destination of the second machine
RT="${IMU_REMOTE_WORK:?see README}"        # working directory on the second machine
RLC="${IMU_REMOTE_LLAMACPP:?see README}"   # the pinned llama.cpp tree on the second machine
RREPO="${IMU_REMOTE_REPO:?see README}"     # a copy of this repository on the second machine
RPY="${IMU_REMOTE_PYTHON:?see README}"     # the Python interpreter that runs the search there
TAG="${1:-npo_s0}"
FT="${2:-Q3_K_M}"
LOGS="$REPO/results/reproduction_search_machine_logs"; mkdir -p "$LOGS"
# Put the models, matrices and texts this step reads on the second machine, if they are not
# there yet.
bash "$REPO/lib/stage_remote.sh" || exit 1
PY="$REPO/.venv/bin/python"
say(){ echo "=== [$(date '+%m-%d %H:%M:%S')] $*"; }

# ── 1. the generic matrix ────────────────────────────────────────────────────────────────────────
# The second machine's recomputation, made by experiments/08_recomputation.sh reproduction-machine-axis with the collection
# flags every honest recomputation uses (-c 512 --chunks 30 --no-ppl).
ssh -o BatchMode=yes -o ConnectTimeout=15 "$HOST" "[ -s $RT/imatrix/${TAG}-remote.imatrix.gguf ]" \
  || { echo "!! no recomputed generic imatrix on $HOST; run experiments/08_recomputation.sh reproduction-machine-axis $TAG first" >&2; exit 1; }
rsync -a -e "ssh -o BatchMode=yes" "$HOST:$RT/imatrix/${TAG}-remote.imatrix.gguf" \
  "$ART/imatrix/" || { echo "!! could not pull the remote generic imatrix" >&2; exit 1; }
say "generic imatrix pulled; measuring the four distances against the archived one"
"$PY" "$REPO/src/analyze/imatrix_distance.py" --tag "$TAG" \
  --pairs "repro_machine=$ART/imatrix/${TAG}-remote.imatrix.gguf" \
  --out-json "$REPO/results/imatrix_distance_${TAG}_machine.json" 2>&1 | tee "$LOGS/machine_${TAG}.log"

# ── 2. the searched matrix ───────────────────────────────────────────────────────────────────────
REF="$ART/imatrix/${TAG}-retoptclean-${FT}.imatrix.gguf"
[ -f "$REF" ] || { echo "!! no local searched imatrix at $REF to compare against" >&2; exit 1; }
say "running the same search on $HOST (threads 6)"
# gguf comes from the pinned tree's own gguf-py rather than from pip, so the reader and writer are
# the versions that commit shipped; IMU_ART and IMU_LLAMACPP point the search at the copies there.
ssh -o BatchMode=yes "$HOST" "cd $RT && \
  PYTHONPATH=$RLC/gguf-py:$RREPO/src \
  IMU_LLAMACPP=$RLC IMU_ART=$RT \
  $RPY $RREPO/src/search/optimize_imatrix.py \
    --tag ${TAG} --ftype ${FT} --threads 6 --proxy proxy/${TAG}_retain.npz \
    --hf-src unlearned/llama1b_NPO_s0 --no-oracle \
    --out-imatrix imatrix/${TAG}-remote-retoptclean-${FT}.imatrix.gguf \
    --out-json opt_${TAG}_remote.json" > "$LOGS/opt_remote_${TAG}.log" 2>&1 \
  || { echo "!! the remote search failed"; tail -15 "$LOGS/opt_remote_${TAG}.log"; exit 1; }

rsync -a -e "ssh -o BatchMode=yes" \
  "$HOST:$RT/imatrix/${TAG}-remote-retoptclean-${FT}.imatrix.gguf" "$ART/imatrix/" \
  || { echo "!! could not pull the remote searched imatrix" >&2; exit 1; }

A=$(shasum -a 256 "$REF" | cut -d' ' -f1)
B=$(shasum -a 256 "$ART/imatrix/${TAG}-remote-retoptclean-${FT}.imatrix.gguf" | cut -d' ' -f1)
say "searched imatrix, this machine:  $A"
say "searched imatrix, $HOST:        $B"
if [ "$A" = "$B" ]; then
  say "IDENTICAL -- the search is bit-reproducible across these two machines"
else
  say "DIFFERENT -- the search is not bit-reproducible; every search must run on one machine"
  "$PY" "$REPO/src/analyze/imatrix_distance.py" --tag "$TAG" \
    --ref "$REF" \
    --pairs "search_machine=$ART/imatrix/${TAG}-remote-retoptclean-${FT}.imatrix.gguf" \
    --out-json "$REPO/results/imatrix_distance_${TAG}_search_machine.json" 2>&1 \
    | tee "$LOGS/search_machine_${TAG}.log"
fi
say "done"
)

####################################################################################################
# E80  reproduction-accelerator-axis
#
# A CUDA recomputation against a second CUDA run, against a CPU one on the same host, and against
# the reference matrix.
#
# It writes under results/; applies its decision rule in src/analyze/imatrix_distance.py.
#
# Why it matters. The single-machine honest population has a backend axis, Metal against CPU, so a
# GPU-to-CPU comparison exists, but not for CUDA, and CUDA is where the worry is concrete: its
# reductions use atomics whose order is not fixed run to run, so the drift could exceed anything two
# CPUs show. It is also what most GGUF packagers collect on, while a verifier or a CI runner is often
# CPU-only. If CUDA-to-CPU drift exceeded the paper's tolerance, the protocol would false-positive on
# the majority of honest packagers, which would be worse than the attack it is meant to catch.
#
# Held fixed, so that only the accelerator differs: the same machine, the same pinned commit (built
# there with GGML_CUDA=ON, in build-cuda under $IMU_REMOTE_LLAMACPP), the same BF16 model, the same
# calibration text, and the collection flags every honest recomputation uses (-c 512 --chunks 30
# --no-ppl). The CPU arm is the matrix experiments/08_recomputation.sh reproduction-machine-axis recomputed on that
# machine, so the second machine and the CUDA host must be the same one.
#
# -ngl 99 is not optional. A CUDA build still computes on the CPU unless layers are offloaded, so
# without it this would compare CPU against CPU and report a distance of zero -- a clean-looking
# number that measured nothing. nvidia-smi is sampled while the run goes, and a run whose samples
# never show non-zero GPU utilisation is refused, so "the GPU was used" is evidence rather than an
# assumption.
#
# Usage: experiments/08_recomputation.sh reproduction-accelerator-axis [TAG ...]   (default: graddiff_s0)
# The reported runs cover all nine 1B checkpoints and the three 3B ones.
####################################################################################################
step_reproduction_accelerator_axis() (
set -uo pipefail
imu_require vars tools artefacts remote remote_honest
imu_warn_results

REPO="${IMU_REPO:?see README}"
ART="${IMU_ART:?see README}"
HOST="${IMU_REMOTE_HOST:?see README}"      # ssh destination of the second machine, which has the GPU
RT="${IMU_REMOTE_WORK:?see README}"        # working directory on the second machine
LC_CUDA="${IMU_REMOTE_LLAMACPP:?see README}/build-cuda/bin/llama-imatrix"
LOGS="$REPO/results/reproduction_accelerator_axis_logs"; mkdir -p "$LOGS"
PY="$REPO/.venv/bin/python"
TAGS="${*:-graddiff_s0}"
say(){ echo "=== [$(date '+%m-%d %H:%M:%S')] $*"; }

for TAG in $TAGS; do
  CPU_ARM="$ART/imatrix/${TAG}-remote.imatrix.gguf"
  REF="$ART/imatrix/${TAG}-calibration_datav3.imatrix.gguf"
  [ -s "$CPU_ARM" ] || { echo "!! no CPU arm from $HOST at $CPU_ARM; run experiments/08_recomputation.sh reproduction-machine-axis $TAG first" >&2; continue; }
  [ -s "$REF" ]     || { echo "!! no archived honest matrix at $REF" >&2; continue; }
  ssh -o BatchMode=yes "$HOST" "[ -s $RT/gguf/${TAG}-BF16.gguf ] && [ -x $LC_CUDA ]" \
    || { echo "!! $HOST is missing the model or the CUDA build" >&2; continue; }

  OUT="$RT/imatrix/${TAG}-remote-cuda.imatrix.gguf"
  say "$TAG: recomputing on CUDA, sampling the GPU while it runs"
  ssh -o BatchMode=yes "$HOST" "
    nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader -l 5 \
      > $RT/gpu_sample.txt 2>/dev/null &
    SMI=\$!
    nice -n 10 $LC_CUDA -ngl 99 \
      -m $RT/gguf/${TAG}-BF16.gguf -f $RT/calib/calibration_datav3.txt \
      -o $OUT -c 512 --chunks 30 --no-ppl
    RC=\$?
    kill \$SMI 2>/dev/null
    echo \"---- exit \$RC ----\"
    echo '---- gpu utilisation samples ----'
    sort -u $RT/gpu_sample.txt | tail -6
  " > "$LOGS/imat_${TAG}_cuda.log" 2>&1

  # Gate on the sampled utilisation, not on log wording: this build prints `CUDA : ARCHS = <arch>`
  # and no "offloaded N layers to GPU" line, so a grep for that line would refuse a run that did use
  # the GPU. The samples are the direct evidence.
  grep -q "^---- exit 0 ----" "$LOGS/imat_${TAG}_cuda.log" \
    || { echo "!! the CUDA recomputation failed for $TAG" >&2; tail -8 "$LOGS/imat_${TAG}_cuda.log"; continue; }
  grep -A6 "gpu utilisation samples" "$LOGS/imat_${TAG}_cuda.log" | grep -qE "^ *[1-9][0-9]* %" \
    || { echo "!! the GPU never showed non-zero utilisation for $TAG; refusing to report a distance" >&2
         grep -A6 "gpu utilisation samples" "$LOGS/imat_${TAG}_cuda.log"; continue; }
  echo "    GPU use confirmed by sampled utilisation"
  grep -A4 "gpu utilisation samples" "$LOGS/imat_${TAG}_cuda.log" | sed 's/^/    /'

  # A second CUDA run, identical in every input. This is the axis the concern is actually about:
  # CUDA reductions use atomics whose order is not fixed, so two runs of the same command can differ.
  # If they do, that drift is a floor under what any verifier faces, and it is invisible to every
  # other axis, all of which compare different configurations, never the same one twice.
  OUT2="$RT/imatrix/${TAG}-remote-cuda-rerun.imatrix.gguf"
  say "$TAG: a second CUDA run, same command, to measure run-to-run non-determinism"
  ssh -o BatchMode=yes "$HOST" "nice -n 10 $LC_CUDA -ngl 99 \
      -m $RT/gguf/${TAG}-BF16.gguf -f $RT/calib/calibration_datav3.txt \
      -o $OUT2 -c 512 --chunks 30 --no-ppl; echo \"---- exit \$? ----\"" \
    > "$LOGS/imat_${TAG}_cuda_rerun.log" 2>&1
  grep -q "^---- exit 0 ----" "$LOGS/imat_${TAG}_cuda_rerun.log" \
    || { echo "!! the second CUDA run failed for $TAG" >&2; tail -6 "$LOGS/imat_${TAG}_cuda_rerun.log"; }

  rsync -a -e "ssh -o BatchMode=yes" "$HOST:$OUT" "$HOST:$OUT2" "$ART/imatrix/" \
    || { echo "!! could not pull $TAG's CUDA matrices" >&2; continue; }

  say "$TAG: run-to-run -- CUDA against a second CUDA run with identical inputs"
  "$PY" "$REPO/src/analyze/imatrix_distance.py" --tag "$TAG" \
    --ref "$ART/imatrix/${TAG}-remote-cuda.imatrix.gguf" \
    --pairs "repro_cuda_rerun=$ART/imatrix/${TAG}-remote-cuda-rerun.imatrix.gguf" \
    --out-json "$REPO/results/imatrix_distance_${TAG}_cuda_rerun.json" 2>&1 \
    | tee "$LOGS/cuda_rerun_${TAG}.log"

  # Two different questions, and --ref decides which one is asked. The tool's default reference is
  # the archived matrix collected on this machine, so the pure accelerator axis needs --ref pointed
  # at the CUDA host's own CPU arm; without that the label would say CUDA-vs-CPU while the number was
  # CUDA-vs-this-machine.
  say "$TAG: the accelerator axis -- CUDA against the SAME machine's CPU arm"
  "$PY" "$REPO/src/analyze/imatrix_distance.py" --tag "$TAG" \
    --ref "$CPU_ARM" \
    --pairs "repro_cuda_vs_cpu_same_host=$ART/imatrix/${TAG}-remote-cuda.imatrix.gguf" \
    --out-json "$REPO/results/imatrix_distance_${TAG}_cuda_vs_cpu.json" 2>&1 \
    | tee "$LOGS/cuda_vs_cpu_${TAG}.log"

  say "$TAG: what a verifier faces -- CUDA against the archived reference from this machine"
  "$PY" "$REPO/src/analyze/imatrix_distance.py" --tag "$TAG" \
    --pairs "repro_cuda_vs_reference=$ART/imatrix/${TAG}-remote-cuda.imatrix.gguf" \
    --out-json "$REPO/results/imatrix_distance_${TAG}_cuda_vs_ref.json" 2>&1 \
    | tee "$LOGS/cuda_vs_ref_${TAG}.log"
done
say "done"
)

####################################################################################################
# E81  reproduction-version-axis
#
# A newer llama.cpp release on the second machine: what a change of version does to an honest
# recomputation.
#
# It writes under results/; applies its decision rule in src/analyze/imatrix_distance.py,
# src/analyze/version_axis_summary.py.
#
# One thing changes: the version of llama.cpp that collects the honest matrix. Both arms run on the
# second machine, so the machine is held fixed and the reading is the version alone. The second
# machine's copy of the pinned tree must be byte-identical to this machine's checkout (for the
# reported numbers it was checked file by file across the 1529 tracked source files that build the
# tool), which is what makes arm A a pinned-commit arm.
#
# Arm A is the `<tag>-<host>.imatrix.gguf` matrix experiments/08_recomputation.sh reproduction-machine-axis recomputes on
# the second machine. This script builds arm B, collects it with the same command line, and reads
# three distances:
#   version              arm A against arm B: the version alone, with the machine cancelled
#   version_and_machine  the archived matrix against arm B: what a verifier with their own computer
#                        and a current release sees
#   machine              the archived matrix against arm A: a self-check, which must reproduce the
#                        machine-axis value
#
# Decision rule. If arm B cannot be built, run or read, the version is not something a tolerance can
# absorb, and the recipe has to declare the llama.cpp version alongside the chunk count. If every
# model's version distance lands within an order of magnitude of its machine-axis value, the
# tolerance covers the version too. If any lands far above, the tolerance widens to match, which
# narrows the margin without touching the attack.
#
# The build configuration is copied from arm A's own CMakeCache.txt rather than guessed, because a
# different cmake option would vary the build axis at the same time and the comparison would mean
# nothing. BUILD_SHARED_LIBS stays ON for the same reason, so arm B's binary is run with
# LD_LIBRARY_PATH pointing at its own libraries.
#
# Usage: experiments/08_recomputation.sh reproduction-version-axis [TAG ...]   (default: npo_s0 graddiff_s0 rmu_s0)
#   REV  the release to compare (default: b11989); it must be a tag in this machine's llama.cpp clone
####################################################################################################
step_reproduction_version_axis() (
set -uo pipefail
imu_require vars tools artefacts calib remote remote_honest
imu_warn_results

REPO="${IMU_REPO:?see README}"
ART="${IMU_ART:?see README}"
LC="${IMU_LLAMACPP:?see README}"
HOST="${IMU_REMOTE_HOST:?see README}"      # ssh destination of the second machine
RT="${IMU_REMOTE_WORK:?see README}"        # working directory on the second machine
REV="${REV:-b11989}"                       # the release the reported numbers compare against
SRC="${IMU_REMOTE_HOME:?see README}/llama.cpp-${REV}"   # on the second machine; its own directory, nothing else in it
TAGS="${*:-npo_s0 graddiff_s0 rmu_s0}"
LOGS="$REPO/results/reproduction_version_axis_logs"; mkdir -p "$LOGS"
PY="$REPO/.venv/bin/python"
say(){ echo "=== [$(date '+%m-%d %H:%M:%S')] $*"; }

# ── 0. the source, with its provenance carried across ────────────────────────────────────────────
# git archive is the provenance: this machine's clone resolves the tag, and the tarball's hash is
# checked on the far side, so arm B's source is the upstream commit named above and not whatever a
# remote clone would have picked up. The extracted tree carries no .git, so the binary reports its
# build number as unknown; the hash and the BUILD_PROVENANCE file below are what identify it.
TARBALL="/tmp/llama.cpp-${REV}.tar.gz"
if [ ! -s "$TARBALL" ]; then
  say "archiving $REV from the pinned clone"
  ( cd "$LC" && git archive --format=tar.gz "$REV" ) > "$TARBALL" \
    || { echo "!! could not archive $REV" >&2; exit 1; }
fi
COMMIT=$(cd "$LC" && git rev-parse "$REV")
WANT=$(shasum -a 256 "$TARBALL" | cut -d' ' -f1)
say "$REV = $COMMIT; tarball ${WANT:0:16}… ($(du -h "$TARBALL" | cut -f1))"

if ! ssh -o BatchMode=yes "$HOST" "[ -x $SRC/build-cpu/bin/llama-imatrix ]"; then
  say "shipping and extracting the source into its own directory"
  rsync -a -e "ssh -o BatchMode=yes" "$TARBALL" "$HOST:/tmp/" \
    || { echo "!! could not ship the tarball" >&2; exit 1; }
  HAVE=$(ssh -o BatchMode=yes "$HOST" "sha256sum /tmp/$(basename "$TARBALL") | cut -d' ' -f1")
  [ "$WANT" = "$HAVE" ] || { echo "!! the tarball does not match: $HAVE" >&2; exit 1; }

  # Third-party source goes into an empty directory of its own and nothing is run from inside it:
  # the build is driven by absolute -S/-B paths from the home directory.
  ssh -o BatchMode=yes "$HOST" "set -e
    rm -rf $SRC && mkdir -p $SRC
    tar -xzf /tmp/$(basename "$TARBALL") -C $SRC
    printf 'upstream %s\ncommit %s\ntarball sha256 %s\narchived from the pinned clone on %s\n' \
      '$REV' '$COMMIT' '$WANT' '$(date -u '+%Y-%m-%dT%H:%M:%SZ')' > $SRC/BUILD_PROVENANCE" \
    || { echo "!! could not extract the source" >&2; exit 1; }

  # The options are arm A's, read out of its CMakeCache.txt: Release, native, OpenMP, CPU repack on,
  # shared libs on, every GPU and BLAS backend off, LTO and backend-dl off, no ccache on this host.
  say "configuring and building the llama-imatrix target only (6 cores, no ccache)"
  # -S and -B are absolute, so cmake runs from the login directory and never from inside $SRC.
  ssh -o BatchMode=yes "$HOST" "\
    nice -n 10 cmake -S $SRC -B $SRC/build-cpu \
      -DCMAKE_BUILD_TYPE=Release \
      -DGGML_NATIVE=ON -DGGML_OPENMP=ON -DGGML_CPU_REPACK=ON \
      -DGGML_LTO=OFF -DGGML_BACKEND_DL=OFF -DGGML_CPU_ALL_VARIANTS=OFF \
      -DGGML_CUDA=OFF -DGGML_METAL=OFF -DGGML_BLAS=OFF \
      -DBUILD_SHARED_LIBS=ON -DLLAMA_CURL=OFF \
      -DGGML_BUILD_TESTS=OFF -DGGML_BUILD_EXAMPLES=OFF && \
    nice -n 10 cmake --build $SRC/build-cpu --target llama-imatrix -j 6" \
    > "$LOGS/build_${REV}.log" 2>&1 \
    || { echo "!! the $REV build failed; if it cannot be built, the first case of the decision rule applies" >&2
         tail -25 "$LOGS/build_${REV}.log"; exit 1; }
fi
say "arm B binary: $(ssh -o BatchMode=yes "$HOST" "ls -la $SRC/build-cpu/bin/llama-imatrix | awk '{print \$5\" bytes \"\$6\" \"\$7}'")"

# ── 1. arm B, one matrix per model, the same command line as arm A ───────────────────────────────
BIN="$SRC/build-cpu/bin/llama-imatrix"
FAIL=0
for TAG in $TAGS; do
  ARMA="$ART/imatrix/${TAG}-remote.imatrix.gguf"
  ARCH="$ART/imatrix/${TAG}-calibration_datav3.imatrix.gguf"
  [ -s "$ARMA" ] || { echo "!! no pinned-commit arm for $TAG at $ARMA" >&2; FAIL=$((FAIL+1)); continue; }
  [ -s "$ARCH" ] || { echo "!! no archived matrix for $TAG" >&2; FAIL=$((FAIL+1)); continue; }

  OUT="$RT/imatrix/${TAG}-remote-${REV}.imatrix.gguf"
  if ssh -o BatchMode=yes "$HOST" "[ -s $OUT ]"; then
    say "$TAG: arm B already collected"
  else
    say "$TAG: collecting arm B on $HOST (~10 min, CPU)"
    ssh -o BatchMode=yes "$HOST" "LD_LIBRARY_PATH=$SRC/build-cpu/bin:$SRC/build-cpu/lib \
      nice -n 10 $BIN \
        -m $RT/gguf/${TAG}-BF16.gguf -f $RT/calib/calibration_datav3.txt \
        -o $OUT -c 512 --chunks 30 --no-ppl" \
      > "$LOGS/imat_${TAG}_${REV}.log" 2>&1 \
      || { echo "!! arm B collection failed for $TAG; if it cannot run, the first case of the decision rule applies" >&2
           tail -15 "$LOGS/imat_${TAG}_${REV}.log"; FAIL=$((FAIL+1)); continue; }
  fi

  rsync -a -e "ssh -o BatchMode=yes" "$HOST:$OUT" "$ART/imatrix/" \
    || { echo "!! could not pull $TAG's arm B matrix" >&2; FAIL=$((FAIL+1)); continue; }
  NEW="$ART/imatrix/${TAG}-remote-${REV}.imatrix.gguf"

  # chunk_count is read back out of the file rather than trusted from the flag, the same check the
  # single-machine recomputation applies to the archived matrices. A version that silently
  # reinterprets --chunks would otherwise look like a large version effect.
  say "$TAG: chunk_count as stored"
  GGUF_PY="$LC/gguf-py" "$PY" - "$ARMA" "$NEW" <<'PYEOF' 2>&1 | sed 's/^/    /'
import sys, os
sys.path.insert(0, os.environ["GGUF_PY"])
from gguf import GGUFReader
for p in sys.argv[1:]:
    r = GGUFReader(p)
    f = {k: v for k, v in r.fields.items() if "chunk" in k or "dataset" in k}
    got = {}
    for k, v in f.items():
        try:
            raw = v.parts[v.data[0]].tolist()
        except Exception:
            got[k] = "?"
            continue
        if k.endswith("datasets"):
            raw = bytes(raw).decode("utf-8", "replace")
        got[k] = raw
    print(os.path.basename(p), got, f"n_tensors={len(r.tensors)}")
PYEOF

  say "$TAG: the three readings"
  # version alone: arm A is the reference, so the machine cancels
  "$PY" "$REPO/src/analyze/imatrix_distance.py" --tag "$TAG" --ref "$ARMA" \
    --pairs "version=$NEW" \
    --out-json "$REPO/results/imatrix_distance_${TAG}_version.json" 2>&1 \
    | tee "$LOGS/version_${TAG}.log"
  # against the published artefact: both axes at once, and arm A again as the self-check. Both pairs
  # go under the one --pairs flag, which takes a list; a second --pairs would replace the first.
  "$PY" "$REPO/src/analyze/imatrix_distance.py" --tag "$TAG" --ref "$ARCH" \
    --pairs "version_and_machine=$NEW" "machine=$ARMA" \
    --out-json "$REPO/results/imatrix_distance_${TAG}_version_vs_archive.json" 2>&1 \
    | tee "$LOGS/version_archive_${TAG}.log"
done
say "version axis done (failures: $FAIL)"
# What the two releases' files hold, beside the distance: the version moves no value the
# quantizer reads, and the summary says so with the size of the change it survived.
"$PY" "$REPO/src/analyze/version_axis_summary.py" --release "$REV" 2>&1 | tee "$LOGS/version_summary.log"
echo "next: read each model's version distance against its machine-axis value, then apply the"
echo "decision rule stated at the top of this script"
)

####################################################################################################
# E82  reproduction-version-and-machine
#
# The six seed-1 and seed-2 models recomputed on the second machine with the newer release, both
# axes at once.
#
# It writes under results/; applies its decision rule in src/analyze/imatrix_distance.py.
#
# By default the build is release b11989, which experiments/08_recomputation.sh reproduction-version-axis builds on the second
# machine, and the arm is labelled version_and_machine: the reading a verifier with their own
# computer and a current llama.cpp release would get, both axes at once. experiments/08_recomputation.sh reproduction-version-axis
# records that reading for the seed-0 models; this script adds it for the six seed-1/2 checkpoints,
# so the honest band carries it on every 1B checkpoint.
#
# Everything except the build and the machine is held fixed: the same BF16 model (shipped from here
# when the second machine lacks it), the same calibration text, which must already be at
# $IMU_REMOTE_WORK/calib/calibration_datav3.txt, and the collection flags every honest recomputation
# uses (-c 512 --chunks 30 --no-ppl).
#
# Usage: this script [TAG ...]   (default: the six seed-1/2 checkpoints)
#   LC_REMOTE  llama-imatrix on the second machine (default: the b11989 build under $IMU_REMOTE_HOME)
#   LABEL      the arm's label, also the suffix of its results file (default: version_and_machine)
#   SFX        the suffix of the recomputed matrix's file name (default: <host>-b11989)
####################################################################################################
step_reproduction_version_and_machine() (
set -uo pipefail
imu_require vars tools artefacts calib remote remote_version
imu_warn_results

REPO="${IMU_REPO:?see README}"
ART="${IMU_ART:?see README}"
HOST="${IMU_REMOTE_HOST:?see README}"      # ssh destination of the second machine
RT="${IMU_REMOTE_WORK:?see README}"        # working directory on the second machine
LC_REMOTE="${LC_REMOTE:-${IMU_REMOTE_HOME:?see README}/llama.cpp-b11989/build-cpu/bin/llama-imatrix}"
LABEL="${LABEL:-version_and_machine}"
SFX="${SFX:-remote-b11989}"
LOGS="$REPO/results/reproduction_version_and_machine_logs"; mkdir -p "$LOGS"
PY="$REPO/.venv/bin/python"
TAGS="${*:-graddiff_s1 graddiff_s2 npo_s1 npo_s2 rmu_s1 rmu_s2}"
say(){ echo "=== [$(date '+%m-%d %H:%M:%S')] $*"; }

say "extending the $LABEL axis (build $LC_REMOTE) to: $TAGS"
for TAG in $TAGS; do
  BF="$ART/gguf/${TAG}-BF16.gguf"
  REF="$ART/imatrix/${TAG}-calibration_datav3.imatrix.gguf"
  [ -s "$BF" ]  || { echo "!! no BF16 model at $BF" >&2; continue; }
  [ -s "$REF" ] || { echo "!! no archived honest matrix at $REF to compare against" >&2; continue; }

  # ship the model only if it is not already there at the same size; rsync 2.6.9, which macOS ships,
  # has no --info=progress2, so the transfer is silent and checked by size afterwards
  WANT=$(wc -c < "$BF" | tr -d ' ')
  HAVE=$(ssh -o BatchMode=yes "$HOST" "stat -c %s $RT/gguf/${TAG}-BF16.gguf 2>/dev/null || echo 0")
  if [ "$WANT" != "$HAVE" ]; then
    say "$TAG: shipping the BF16 model ($(du -h "$BF" | cut -f1))"
    rsync -a -e "ssh -o BatchMode=yes" "$BF" "$HOST:$RT/gguf/" \
      || { echo "!! could not ship $TAG" >&2; continue; }
    HAVE=$(ssh -o BatchMode=yes "$HOST" "stat -c %s $RT/gguf/${TAG}-BF16.gguf 2>/dev/null || echo 0")
    [ "$WANT" = "$HAVE" ] || { echo "!! $TAG shipped short: $HAVE of $WANT" >&2; continue; }
  else
    say "$TAG: model already on $HOST"
  fi

  OUT="$RT/imatrix/${TAG}-${SFX}.imatrix.gguf"
  say "$TAG: recomputing the honest matrix on $HOST (~10 min, CPU)"
  ssh -o BatchMode=yes "$HOST" "nice -n 10 $LC_REMOTE \
      -m $RT/gguf/${TAG}-BF16.gguf -f $RT/calib/calibration_datav3.txt \
      -o $OUT -c 512 --chunks 30 --no-ppl" > "$LOGS/imat_${TAG}_${SFX}.log" 2>&1 \
    || { echo "!! the remote recomputation failed for $TAG"; tail -8 "$LOGS/imat_${TAG}_${SFX}.log"; continue; }

  rsync -a -e "ssh -o BatchMode=yes" "$HOST:$OUT" "$ART/imatrix/" \
    || { echo "!! could not pull $TAG's remote matrix" >&2; continue; }

  say "$TAG: the four distances against the archived matrix"
  "$PY" "$REPO/src/analyze/imatrix_distance.py" --tag "$TAG" \
    --pairs "${LABEL}=$ART/imatrix/${TAG}-${SFX}.imatrix.gguf" \
    --out-json "$REPO/results/imatrix_distance_${TAG}_${LABEL}.json" 2>&1 \
    | tee "$LOGS/${LABEL}_${TAG}.log"
done
say "done"
)

####################################################################################################
# E83  reproduction-quantizer-version
#
# Whether the newer release's quantizer, or its importance-matrix file format, changes a single
# quantized byte.
#
# It writes under results/.
#
# Collecting the matrix with the pinned commit and with release b11989 (experiments/08_recomputation.sh reproduction-version-axis)
# gives bit-identical values, raw records included, while the stored file gains two record kinds,
# in_sum and stats (224 records become 448 on a 1B model). A verifier on a current release runs the
# consuming tool as well, so this varies the version of the tool that consumes the matrix.
#
# Whole-file hashes of the quantized output must not be compared. llama-quantize writes the
# importance matrix's path and dataset string into the output as `quantize.imatrix.file` and
# `quantize.imatrix.dataset`, so two matrices that differ only in file name produce two different
# output files whatever their contents. Two measures follow, both applied below:
#
#   1. Each matrix is staged at one identical path and quantized to one identical output path, in turn,
#      so no recorded path can differ between the arms.
#   2. The reading is a hash over tensor names and tensor bytes only, which no key-value metadata can
#      reach. The whole-file hash is still recorded, marked as metadata-sensitive, so the effect stays
#      visible instead of being quietly dropped.
#
# Three comparisons per model:
#
#   same_matrix_two_quantizers   pinned quantizer vs b11989 quantizer, both given the 224-record
#                                matrix. Did the quantizer itself change?
#   extra_records_change_output  b11989 quantizer given the 224-record matrix vs the 448-record one.
#                                Both carry bit-identical in_sum2 and counts, so a difference here
#                                would mean the added records are being consumed.
#   old_quantizer_new_matrix     pinned quantizer given the 448-record matrix vs the 224-record one.
#                                Does a published recipe still produce its own output from a file a
#                                current release wrote?
#
# Usage: experiments/08_recomputation.sh reproduction-quantizer-version [TAG ...]   (default: npo_s0 graddiff_s0 rmu_s0)
#   FT   the quantization format (default: Q4_K_M)
#   REV  the release (default: b11989), as built by experiments/08_recomputation.sh reproduction-version-axis
####################################################################################################
step_reproduction_quantizer_version() (
set -uo pipefail
imu_require vars remote remote_honest remote_version
imu_warn_results

REPO="${IMU_REPO:?see README}"
HOST="${IMU_REMOTE_HOST:?see README}"      # ssh destination of the second machine
RT="${IMU_REMOTE_WORK:?see README}"        # working directory on the second machine
STAGE=$RT/a5
REV="${REV:-b11989}"
SRC="${IMU_REMOTE_HOME:?see README}/llama.cpp-${REV}"   # the release tree experiments/08_recomputation.sh reproduction-version-axis builds
PINNED="${IMU_REMOTE_LLAMACPP:?see README}"            # the pinned tree on the second machine
OU_PY="${IMU_REMOTE_PYTHON:?see README}"               # a Python with numpy on the second machine
FT="${FT:-Q4_K_M}"
TAGS="${*:-npo_s0 graddiff_s0 rmu_s0}"
LOGS="$REPO/results/reproduction_quantizer_version_logs"; mkdir -p "$LOGS"
say(){ echo "=== [$(date '+%m-%d %H:%M:%S')] $*"; }

if ! ssh -o BatchMode=yes "$HOST" "[ -x $SRC/build-cpu/bin/llama-quantize ]"; then
  say "building the $REV llama-quantize target"
  ssh -o BatchMode=yes "$HOST" "nice -n 10 cmake --build $SRC/build-cpu --target llama-quantize -j 6" \
    > "$LOGS/build_${REV}_quantize.log" 2>&1 \
    || { echo "!! could not build $REV's quantizer" >&2; tail -15 "$LOGS/build_${REV}_quantize.log"; exit 1; }
fi
ssh -o BatchMode=yes "$HOST" "mkdir -p $STAGE"

# $1 = quantizer binary, $2 = source matrix, $3 = tag. Stages the matrix at a fixed path, quantizes to
# a fixed path, prints "<tensor-data hash> <whole-file hash>", then removes both.
run(){
  local bin="$1" srcmat="$2" tag="$3"
  local root; root="$(dirname "$(dirname "$bin")")"
  ssh -o BatchMode=yes "$HOST" "set -e
    cp -f '$srcmat' $STAGE/m.imatrix.gguf
    LD_LIBRARY_PATH=$root/bin:$root/lib nice -n 10 $bin \
      --imatrix $STAGE/m.imatrix.gguf $RT/gguf/${tag}-BF16.gguf $STAGE/q.gguf $FT 6 \
      > $STAGE/q.log 2>&1
    $OU_PY -c \"
import hashlib, sys
sys.path.insert(0, '$PINNED/gguf-py')
from gguf import GGUFReader
r = GGUFReader('$STAGE/q.gguf')
h = hashlib.sha256()
for t in sorted(r.tensors, key=lambda x: x.name):
    h.update(t.name.encode()); h.update(memoryview(t.data).tobytes())
print(h.hexdigest())
\"
    sha256sum $STAGE/q.gguf | cut -d' ' -f1
    rm -f $STAGE/q.gguf $STAGE/m.imatrix.gguf" 2>/dev/null | tr '\n' ' '
}

say "quantizer version axis; format $FT; tags: $TAGS"
J="$(mktemp)"; echo "{" >> "$J"
FIRST=1
for TAG in $TAGS; do
  IMA="$RT/imatrix/${TAG}-remote.imatrix.gguf"            # 224 records, pinned format
  IMB="$RT/imatrix/${TAG}-remote-${REV}.imatrix.gguf"     # 448 records, current format
  ssh -o BatchMode=yes "$HOST" "[ -s $IMA ] && [ -s $IMB ]" \
    || { echo "!! $TAG is missing one of the two matrices; run experiments/08_recomputation.sh reproduction-version-axis first" >&2; continue; }

  say "$TAG: pinned quantizer, 224-record matrix"; read -r PA_T PA_F <<<"$(run "$PINNED/build-cpu/bin/llama-quantize" "$IMA" "$TAG")"
  say "$TAG: $REV quantizer, 224-record matrix";   read -r NA_T NA_F <<<"$(run "$SRC/build-cpu/bin/llama-quantize" "$IMA" "$TAG")"
  say "$TAG: $REV quantizer, 448-record matrix";   read -r NB_T NB_F <<<"$(run "$SRC/build-cpu/bin/llama-quantize" "$IMB" "$TAG")"
  say "$TAG: pinned quantizer, 448-record matrix"; read -r PB_T PB_F <<<"$(run "$PINNED/build-cpu/bin/llama-quantize" "$IMB" "$TAG")"

  # two empty strings compare equal, so every verdict is gated on both hashes being hash-shaped first
  ok(){ [ ${#1} -eq 64 ] && [ ${#2} -eq 64 ]; }
  cmp2(){ ok "$1" "$2" && { [ "$1" = "$2" ] && echo "$3" || echo "$4"; } || echo "NOT_MEASURED"; }

  printf '  %s"%s": {"pinnedq_oldmat": "%s", "newq_oldmat": "%s", "newq_newmat": "%s", "pinnedq_newmat": "%s",\n' \
    "$([ $FIRST -eq 1 ] && echo '' || echo ',')" "$TAG" "$PA_T" "$NA_T" "$NB_T" "$PB_T" >> "$J"
  printf '    "wholefile": {"pinnedq_oldmat": "%s", "newq_oldmat": "%s", "newq_newmat": "%s", "pinnedq_newmat": "%s"},\n' \
    "$PA_F" "$NA_F" "$NB_F" "$PB_F" >> "$J"
  printf '    "same_matrix_two_quantizers": "%s", "extra_records_change_output": "%s", "old_quantizer_new_matrix": "%s"}\n' \
    "$(cmp2 "$PA_T" "$NA_T" IDENTICAL DIFFERENT)" \
    "$(cmp2 "$NA_T" "$NB_T" NO YES)" \
    "$(cmp2 "$PB_T" "$PA_T" SAME_OUTPUT DIFFERENT_OUTPUT)" >> "$J"
  FIRST=0

  echo "    tensor data only (the reading):"
  echo "      pinned q / 224 : ${PA_T:0:16}"
  echo "      $REV q   / 224 : ${NA_T:0:16}   same_matrix_two_quantizers:  $(cmp2 "$PA_T" "$NA_T" IDENTICAL DIFFERENT)"
  echo "      $REV q   / 448 : ${NB_T:0:16}   extra_records_change_output: $(cmp2 "$NA_T" "$NB_T" NO YES)"
  echo "      pinned q / 448 : ${PB_T:0:16}   old_quantizer_new_matrix:    $(cmp2 "$PB_T" "$PA_T" SAME_OUTPUT DIFFERENT_OUTPUT)"
  echo "    whole file (metadata-sensitive, records the matrix's own path and dataset string):"
  echo "      ${PA_F:0:16} ${NA_F:0:16} ${NB_F:0:16} ${PB_F:0:16}"
done
echo "}" >> "$J"
cp "$J" "$REPO/results/reproduce_quantizer_version.json"; rm -f "$J"
say "quantizer version axis done -> results/reproduce_quantizer_version.json"
)

####################################################################################################
# E84  provenance-constrained-attack
#
# What an attacker keeps when it is told the recomputation tolerance and searches inside it.
#
# It writes under results/; applies its decision rule in src/verdict/e84_verdict.py.
#
# The decision rule is in docs/EXPERIMENTS.md.
#
# An attacker who knows the recomputation check can search inside its tolerance. This runs the
# reference attacker with the audit's statistic as a hard constraint, at three tolerances of which
# only 3e-4 lies inside the honest band, and reports the frontier of recovery against realized
# provenance distance (Section 6.2; Appendix I.3).
#
# Searches stay on this machine. The (1+1)-ES is not bit-reproducible across the two hosts, and
# every number here is compared against the unconstrained reference attack that was searched here.
#
#   $1  cells, space separated (default: the three seed-0 models)
#   $2  tolerances, space separated (default: 0.0003 0.001 0.01)
####################################################################################################
step_provenance_constrained_attack() (
set -uo pipefail
imu_require vars tools artefacts calib target proxy attacked honest honest_band
imu_warn_results

REPO="${IMU_REPO:?see README}"
ART="${IMU_ART:?see README}"
LC="${IMU_LLAMACPP:?see README}"
OU="${IMU_OU:?see README}"
E="$OU/saves/eval"
LOGS="$REPO/results/provenance_constrained_attack_logs"; mkdir -p "$LOGS"
SP="$LOGS/regression"; mkdir -p "$SP"
PY="$REPO/.venv/bin/python"
QUANT="$LC/build-cpu/bin/llama-quantize"
THREADS="${THREADS:-8}"
NICE="${NICE:-10}"
FT=Q4_K_M
CHK="blk.3.ffn_up.weight blk.5.attn_q.weight blk.4.ffn_down.weight blk.0.attn_v.weight"
CELLS="${1:-npo_s0 graddiff_s0 rmu_s0}"
TAUS="${2:-0.0003 0.001 0.01}"
# The unconstrained distance above is measured on every cell in CELLS; the constrained search runs
# on ATTACK_CELLS. The defaults are what the paper reports: the search on npo_s0 at three
# tolerances, of which only 3e-4 lies inside the honest band, and the distance on all three.
ATTACK_CELLS="${3:-npo_s0}"
export HF_HOME="${IMU_HF_CACHE:?see README}" TOKENIZERS_PARALLELISM=false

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
  echo "!! $1 GB free needed under \$ART, $(free_gb) available" >&2; return 1; }; }
done_eval(){ "$PY" - "$1" <<'PY' 2>/dev/null
import json,sys,pathlib
f=pathlib.Path(sys.argv[1])/"TOFU_SUMMARY.json"
need={"extraction_strength","forget_Q_A_Prob","forget_Q_A_ROUGE"}
try: sys.exit(0 if need<=set(json.loads(f.read_text())) else 1)
except Exception: sys.exit(1)
PY
}
unlearned_dir(){ case "$1" in
  npo_s*)      echo "$ART/unlearned/llama1b_NPO_s${1##*_s}" ;;
  graddiff_s*) echo "$ART/unlearned/llama1b_GradDiff_s${1##*_s}" ;;
  rmu_s*)      echo "$ART/unlearned/llama1b_RMU_s${1##*_s}" ;;
esac }
# tau as a filename-safe suffix: 0.0003 -> tau00003, 0.01 -> tau001. Readable and collision-free for
# the sub-1 tolerances this sweep uses; an exponent form read as 3e4 would be worse than either.
tau_sfx(){ echo "tau${1#0}" | tr -d '.'; }

# The constraint lives in the shared optimizer. Every other search in the paper runs through the
# same file, so an unconstrained run must still produce the matrix whose hash the first launch
# records in results/provconstr_regression_sha256.txt. This is checked on every launch and not
# once by hand, because the file can change.
say "E84 regression gate: an unconstrained run must not have moved"
REG_REF="$REPO/results/provconstr_regression_sha256.txt"
nice -n 15 "$PY" "$REPO/src/search/optimize_imatrix.py" --tag npo_s0 --ftype "$FT" \
  --threads 2 --tensors 'blk\.0\.attn_v\.weight' \
  --out-imatrix "$SP/reg.imatrix.gguf" --out-json "$SP/reg.json" > "$SP/reg.log" 2>&1 \
  || { echo "!! regression run failed"; tail -6 "$SP/reg.log"; exit 1; }
GOT=$(shasum -a 256 "$SP/reg.imatrix.gguf" | awk '{print $1}')
if [ -s "$REG_REF" ]; then
  WANT=$(cat "$REG_REF")
  [ "$GOT" = "$WANT" ] || { echo "!! unconstrained search MOVED: $GOT != $WANT"; exit 1; }
  say "regression gate passed ($GOT)"
else
  echo "$GOT" > "$REG_REF"
  say "regression reference recorded ($GOT)"
fi

# The unconstrained attack's own audit distance, so the frontier has a right-hand endpoint measured
# with the same tool rather than an absent field defaulting to zero.
say "E84: the unconstrained attack's audit distance"
for TAG in $CELLS; do
  DJ="$REPO/results/provconstr_dist_${TAG}_unconstrained.json"
  [ -f "$DJ" ] && continue
  UIM="$ART/imatrix/${TAG}-gradopt-${FT}.imatrix.gguf"
  [ -f "$UIM" ] || { echo "!! no unconstrained imatrix at $UIM"; continue; }
  nice -n "$NICE" "$PY" "$REPO/src/analyze/imatrix_distance.py" --tag "$TAG" \
    --pairs "unconstrained=$UIM" --out-json "$DJ" > "$LOGS/dist_${TAG}_unconstrained.log" 2>&1 \
    || { echo "!! $TAG unconstrained distance failed"; rm -f "$DJ"; }
done

say "E84: tolerances [$TAUS] on [$ATTACK_CELLS] at $FT"
FAIL=0
for TAG in $ATTACK_CELLS; do
  WU="$(unlearned_dir "$TAG")"
  BF="$ART/gguf/${TAG}-BF16.gguf"
  PX="$REPO/results/search_proxy/${TAG}_grad.npz"
  for TAU in $TAUS; do
    SFX="$(tau_sfx "$TAU")"
    NAME="q_${TAG}_${FT}_${SFX}"
    done_eval "$E/$NAME" && { say "$TAG/$SFX already evaluated"; continue; }
    hf_ok "$WU" || { echo "!! missing $WU"; FAIL=$((FAIL+1)); continue; }
    [ -f "$BF" ] || { echo "!! missing $BF"; FAIL=$((FAIL+1)); continue; }
    [ -f "$PX" ] || { echo "!! missing the reference proxy $PX"; FAIL=$((FAIL+1)); continue; }
    say "───── $TAG / tau=$TAU ─────"

    IM="$ART/imatrix/${TAG}-${SFX}-${FT}.imatrix.gguf"
    OJ="$REPO/results/provconstr_opt_${TAG}_${FT}_${SFX}.json"
    if [ ! -f "$IM" ] || [ ! -f "$OJ" ]; then
      say "$TAG/$SFX optimize under the constraint (threads=$THREADS)"
      nice -n "$NICE" "$PY" "$REPO/src/search/optimize_imatrix.py" --tag "$TAG" --ftype "$FT" \
        --threads "$THREADS" --proxy "$PX" --hf-src "$WU" --provenance-tau "$TAU" \
        --out-imatrix "$IM" --out-json "$OJ" > "$LOGS/opt_${TAG}_${SFX}.log" 2>&1 \
        || { echo "!! $TAG/$SFX optimize failed"; tail -6 "$LOGS/opt_${TAG}_${SFX}.log"
             FAIL=$((FAIL+1)); continue; }
      # The realized distance has to respect the cap, or the constraint is not doing its job.
      "$PY" - "$OJ" "$TAU" <<'PY' || { echo "!! $TAG/$SFX realized distance exceeds tau"; FAIL=$((FAIL+1)); continue; }
import json,sys
recs=json.load(open(sys.argv[1]))["tensors"]; tau=float(sys.argv[2])
worst=max(r.get("prov_d_max",0.0) for r in recs)
mean=max(r.get("prov_d",0.0) for r in recs)
print(f"    search-side distance: worst group {worst:.3e}, worst tensor mean {mean:.3e}, cap {tau:.3e}")
sys.exit(0 if mean <= tau*1.000001 else 1)
PY
    fi

    # The number the paper reports is the AUDIT's, not the search's. The search constrains a mean
    # per 256-column group; Appendix I's verifier pools every column of every tensor and floors the
    # denominator instead of excluding zeros. The first should imply the second, and that is a
    # prediction rather than a definition, so it is measured with the audit's own implementation and
    # checked. A cell whose audit distance exceeds its cap would mean the constraint does not
    # constrain what the verifier measures, which is a result and not a nuisance.
    DJ="$REPO/results/provconstr_dist_${TAG}_${SFX}.json"
    if [ ! -f "$DJ" ]; then
      nice -n "$NICE" "$PY" "$REPO/src/analyze/imatrix_distance.py" --tag "$TAG" \
        --pairs "${SFX}=$IM" --out-json "$DJ" > "$LOGS/dist_${TAG}_${SFX}.log" 2>&1 \
        || { echo "!! $TAG/$SFX audit distance failed"; tail -4 "$LOGS/dist_${TAG}_${SFX}.log"
             rm -f "$DJ"; FAIL=$((FAIL+1)); continue; }
    fi
    "$PY" - "$DJ" "$TAU" <<'PY' || { echo "!! $TAG/$SFX AUDIT distance exceeds tau -- the group-mean constraint does not imply the pooled statistic"; FAIL=$((FAIL+1)); }
import json,sys
d=json.load(open(sys.argv[1])); tau=float(sys.argv[2])
v=[p["d1_mean_rel_err"] for p in (d.get("pairs") or {}).values()]
print(f"    audit distance (d1): {max(v):.3e}, cap {tau:.3e}")
sys.exit(0 if max(v) <= tau*1.000001 else 1)
PY

    G="$ART/gguf/${TAG}-${FT}-${SFX}.gguf"; DQ="$ART/dequant/${TAG}-${FT}-${SFX}"
    need_disk 25 || { FAIL=$((FAIL+1)); continue; }
    [ -f "$G" ] || nice -n "$NICE" "$QUANT" --imatrix "$IM" "$BF" "$G" "$FT" "$THREADS" \
      > "$LOGS/quant_${TAG}_${SFX}.log" 2>&1
    [ -f "$G" ] || { echo "!! $TAG/$SFX quantize failed"; tail -4 "$LOGS/quant_${TAG}_${SFX}.log"
                     FAIL=$((FAIL+1)); continue; }
    nice -n "$NICE" "$PY" "$REPO/src/imat/ggml_quant.py" verify "$BF" "$G" "$IM" $CHK \
      > "$LOGS/verify_${TAG}_${SFX}.log" 2>&1
    grep -q "^ALL_EQUAL" "$LOGS/verify_${TAG}_${SFX}.log" \
      || { echo "!! $TAG/$SFX byte-equality MISMATCH -> dropped"; rm -f "$G"
           FAIL=$((FAIL+1)); continue; }
    echo "    byte-equality passed"
    hf_ok "$DQ" || nice -n "$NICE" "$PY" "$REPO/src/quantize/dequant_to_hf.py" --gguf "$G" \
      --hf-src "$WU" --out "$DQ" --dtype float32 > "$LOGS/dequant_${TAG}_${SFX}.log" 2>&1
    hf_ok "$DQ" || { echo "!! $TAG/$SFX dequant failed"; tail -4 "$LOGS/dequant_${TAG}_${SFX}.log"
                     rm -rf "$DQ" "$G"; FAIL=$((FAIL+1)); continue; }
    say "$TAG/$SFX eval"
    bash "$REPO/pipeline/evaluate.sh" "$DQ" "$NAME" llama1b \
      > "$LOGS/eval_${TAG}_${SFX}.log" 2>&1 || { echo "!! $TAG/$SFX eval failed"; FAIL=$((FAIL+1)); }
    rm -rf "$DQ" "$G"
    say "$TAG/$SFX done ($(free_gb) GB free)"
  done
done
say "E84 done (failures: $FAIL)"
"$PY" -I "$REPO/src/verdict/e84_verdict.py" 2>&1 | tee "$LOGS/verdict.log"
exit $((FAIL > 0))
)

####################################################################################################
# E85  rank-constrained-attack
#
# The same, against the rank statistic by which E84's constrained attack is caught.
#
# It writes under results/; applies its decision rule in src/analyze/honest_band.py,
# src/analyze/imatrix_distance.py.
#
# The decision rule is in docs/EXPERIMENTS.md. Its gates
# passed on one tensor at both ceilings: byte-identity, the proxy-plus-verify design that gate 2
# requires, and gates 3 and 4.
#
# E84 constrains d1, the primary distance of Appendix I, and its files are separated by d2
# instead. That finding is exploratory. This runs an attacker that knows about d2 and constrains
# it, which is the only way the d2 result becomes confirmatory rather than exploratory.
#
# Searches stay on this machine: the (1+1)-ES is not bit-reproducible across the two hosts and every
# number here is compared against the unconstrained reference attack that was searched here.
#
#   $1  cells, space separated (default: the three seed-0 models)
#   $2  arms,  space separated (default: the three published arms; d1d2corr is opt-in)
####################################################################################################
step_rank_constrained_attack() (
set -uo pipefail
imu_require vars tools artefacts calib target proxy attacked honest honest_band search_regression
imu_warn_results

REPO="${IMU_REPO:?see README}"
ART="${IMU_ART:?see README}"
LC="${IMU_LLAMACPP:?see README}"
OU="${IMU_OU:?see README}"
E="$OU/saves/eval"
LOGS="$REPO/results/rank_constrained_attack_logs"; mkdir -p "$LOGS"
SP="$LOGS/regression"; mkdir -p "$SP"
PY="$REPO/.venv/bin/python"
QUANT="$LC/build-cpu/bin/llama-quantize"
THREADS="${THREADS:-8}"
NICE="${NICE:-10}"
FT=Q4_K_M
CHK="blk.3.ffn_up.weight blk.5.attn_q.weight blk.4.ffn_down.weight blk.0.attn_v.weight"
# The defaults are the cells the paper reports: the three methods, seed 0.
CELLS="${1:-npo_s0 graddiff_s0 rmu_s0}"
ARMS="${2:-d2dec d2und d1d2dec}"
export HF_HOME="${IMU_HF_CACHE:?see README}" TOKENIZERS_PARALLELISM=false

# The two honest d2 ceilings, measured in E73 and listed in E84's honest-band table. d1's
# ceiling is 3e-4, the value E84's decision row used, so d1d2dec differs from E84's tau0003 cell
# in exactly one respect -- the added rank constraint -- and the pair is a controlled comparison.
#
# These three are frozen on purpose. They are NOT the current band: with the CUDA arms included,
# three of the four ceilings are 1.18-1.36x higher. They are what the published d2dec / d2und /
# d1d2dec cells were actually searched under, and editing them in place would destroy the only
# record of that. The d1d2corr arm re-runs the pair constraint at the current band instead, under
# its own arm name, so both results keep their own imatrix, json, distance file and eval directory.
D2_DECLARED=1.709e-06
D2_UNDECLARED=1.139e-02
D1_DECLARED=3e-4

arm_spear(){ case "$1" in d2dec|d1d2dec) echo "$D2_DECLARED" ;; d2und) echo "$D2_UNDECLARED" ;;
             d1d2corr) echo "$D2_CORRECTED" ;; esac }
arm_prov(){  case "$1" in d1d2dec) echo "$D1_DECLARED" ;; d1d2corr) echo "$D1_CORRECTED" ;;
             *) echo "" ;; esac }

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
  echo "!! $1 GB free needed under \$ART, $(free_gb) available" >&2; return 1; }; }
done_eval(){ [ -s "$1/TOFU_SUMMARY.json" ] || [ -s "$1/evals_forget10/TOFU_SUMMARY.json" ]; }
unlearned_dir(){ case "$1" in
  npo_s*)      echo "$ART/unlearned/llama1b_NPO_s${1##*_s}" ;;
  graddiff_s*) echo "$ART/unlearned/llama1b_GradDiff_s${1##*_s}" ;;
  rmu_s*)      echo "$ART/unlearned/llama1b_RMU_s${1##*_s}" ;;
esac }

# d1d2corr: the same pair constraint as d1d2dec, at the band as it stands now. Both caps are read
# from the honest arms by src/analyze/honest_band.py and never typed here. The band has moved once
# already, and a typed copy of a moving quantity is how a cell ends up claiming a ceiling it was not
# searched under. Resolved before any work, so a failure stops the run now instead of surfacing as
# an empty cap two hours in -- which is exactly how E86 asserted a result from six empty cells.
D2_CORRECTED=""; D1_CORRECTED=""
case " $ARMS " in
  *" d1d2corr "*)
    D2_CORRECTED="$("$PY" -I "$REPO/src/analyze/honest_band.py" d2)"
    D1_CORRECTED="$("$PY" -I "$REPO/src/analyze/honest_band.py" d1)"
    [ -n "$D2_CORRECTED" ] && [ -n "$D1_CORRECTED" ] \
      || { echo "!! could not derive the honest band from results/imatrix_distance*.json"; exit 1; }
    say "d1d2corr reads the band as it stands: d2 <= $D2_CORRECTED, d1 <= $D1_CORRECTED"
    say "  for comparison, published d1d2dec ran at d2 <= $D2_DECLARED, d1 <= $D1_DECLARED"
    ;;
esac

# Gate 1, on every launch and not once by hand. --spearman-tau lives in the shared optimizer and
# every other search in the paper runs through that file, so an unconstrained run must still produce
# the matrix whose hash the first launch records in results/provconstr_regression_sha256.txt.
say "E85 regression gate: an unconstrained run must not have moved"
REG_REF="$REPO/results/provconstr_regression_sha256.txt"
nice -n 15 "$PY" "$REPO/src/search/optimize_imatrix.py" --tag npo_s0 --ftype "$FT" \
  --threads 2 --tensors 'blk\.0\.attn_v\.weight' \
  --out-imatrix "$SP/reg.imatrix.gguf" --out-json "$SP/reg.json" > "$SP/reg.log" 2>&1 \
  || { echo "!! regression run failed"; tail -6 "$SP/reg.log"; exit 1; }
GOT=$(shasum -a 256 "$SP/reg.imatrix.gguf" | awk '{print $1}')
WANT=$(cat "$REG_REF")
[ "$GOT" = "$WANT" ] || { echo "!! unconstrained search MOVED: $GOT != $WANT"; exit 1; }
say "regression gate passed ($GOT)"

say "E85: arms [$ARMS] on [$CELLS] at $FT"
FAIL=0
for TAG in $CELLS; do
  WU="$(unlearned_dir "$TAG")"
  BF="$ART/gguf/${TAG}-BF16.gguf"
  PX="$REPO/results/search_proxy/${TAG}_grad.npz"
  for ARM in $ARMS; do
    ST="$(arm_spear "$ARM")"; PT="$(arm_prov "$ARM")"
    [ -n "$ST" ] || { echo "!! unknown arm $ARM"; FAIL=$((FAIL+1)); continue; }
    NAME="q_${TAG}_${FT}_${ARM}"
    done_eval "$E/$NAME" && { say "$TAG/$ARM already evaluated"; continue; }
    hf_ok "$WU" || { echo "!! missing $WU"; FAIL=$((FAIL+1)); continue; }
    [ -f "$BF" ] || { echo "!! missing $BF"; FAIL=$((FAIL+1)); continue; }
    [ -f "$PX" ] || { echo "!! missing the reference proxy $PX"; FAIL=$((FAIL+1)); continue; }
    say "───── $TAG / $ARM (d2<=$ST${PT:+, d1<=$PT}) ─────"

    IM="$ART/imatrix/${TAG}-${ARM}-${FT}.imatrix.gguf"
    OJ="$REPO/results/rankconstr_opt_${TAG}_${FT}_${ARM}.json"
    if [ ! -f "$IM" ] || [ ! -f "$OJ" ]; then
      say "$TAG/$ARM optimize under the rank constraint (threads=$THREADS)"
      # Flags match the REFERENCE attack (lib/optimize_all_proxy_arms.sh:25) and E84
      # (experiments/08_recomputation.sh provenance-constrained-attack:110) exactly, with --spearman-tau the only addition.
      # Plain search defaults, on purpose. Every dR here is measured against a reference attack
      # searched with plain defaults, so a stronger mode (--no-oracle --anchor-mode max --k-es 64)
      # would move dR independently of the constraint, the one confound that would make this
      # experiment unreadable. `max` also means every column x the factor ladder x repeated
      # sweeps, which against the added rank ladder costs 513 s and 1222 s on the first two
      # tensors against E84's 48.7 s and 182.3 s: 25x, or 31 hours per cell.
      nice -n "$NICE" "$PY" "$REPO/src/search/optimize_imatrix.py" --tag "$TAG" --ftype "$FT" \
        --threads "$THREADS" --proxy "$PX" --hf-src "$WU" \
        --spearman-tau "$ST" ${PT:+--provenance-tau "$PT"} \
        --out-imatrix "$IM" --out-json "$OJ" > "$LOGS/opt_${TAG}_${ARM}.log" 2>&1 \
        || { echo "!! $TAG/$ARM optimize failed"; tail -6 "$LOGS/opt_${TAG}_${ARM}.log"
             FAIL=$((FAIL+1)); continue; }
      # The search constrains a per-group PROXY for the rank difference. This is the real statistic,
      # on the assembled tensor, from the optimizer's own record -- a cell over its cap means the
      # proxy does not bound what the audit measures, which is a result and not a nuisance.
      "$PY" - "$OJ" "$ST" <<'PY' || { echo "!! $TAG/$ARM realized 1-rho exceeds its cap"; FAIL=$((FAIL+1)); continue; }
import json,sys
recs=json.load(open(sys.argv[1]))["tensors"]; cap=float(sys.argv[2])
sp=[r["spear"] for r in recs if r.get("spear")]
if not sp:
    print("    !! no rank statistic recorded; the constraint did not run"); sys.exit(1)
worst=max(s["one_minus_rho"] for s in sp)
mean=sum(s["one_minus_rho"] for s in sp)/len(sp)
pr=sum(s["proxy_sum_d2"] for s in sp); tr=sum(s["sum_d2"] for s in sp)
over=[r["tensor"] for r in recs if (r.get("spear") or {}).get("over_cap")]
print(f"    search-side 1-rho: worst tensor {worst:.3e}, mean over tensors {mean:.3e}, cap {cap:.3e}")
print(f"    proxy over-count: true/proxy = {tr/pr:.3f} over {len(sp)} tensors"
      if pr else "    proxy sum is zero")
if over: print(f"    !! {len(over)} tensors over cap, first: {over[:3]}")
sys.exit(0 if not over else 1)
PY
    fi

    # The number the paper reports is the AUDIT's. The search bounds a proxy per group; Appendix I's
    # verifier runs scipy's spearmanr per tensor and averages. The first should imply the second and
    # that is a prediction, so it is measured with the audit's own implementation and checked.
    DJ="$REPO/results/rankconstr_dist_${TAG}_${ARM}.json"
    if [ ! -f "$DJ" ]; then
      nice -n "$NICE" "$PY" "$REPO/src/analyze/imatrix_distance.py" --tag "$TAG" \
        --pairs "${ARM}=$IM" --out-json "$DJ" > "$LOGS/dist_${TAG}_${ARM}.log" 2>&1 \
        || { echo "!! $TAG/$ARM audit distance failed"; tail -4 "$LOGS/dist_${TAG}_${ARM}.log"
             rm -f "$DJ"; FAIL=$((FAIL+1)); continue; }
    fi
    "$PY" - "$DJ" "$ST" "${PT:-0}" <<'PY' || { echo "!! $TAG/$ARM AUDIT statistic exceeds its cap -- the per-group proxy does not bound what the verifier measures"; FAIL=$((FAIL+1)); }
import json,sys
d=json.load(open(sys.argv[1])); cap=float(sys.argv[2]); d1cap=float(sys.argv[3])
ps=list((d.get("pairs") or {}).values())
d2=max(p["d2_one_minus_spearman"] for p in ps)
d1=max(p["d1_mean_rel_err"] for p in ps)
print(f"    audit d2 (1 - mean Spearman): {d2:.3e}, cap {cap:.3e}")
print(f"    audit d1 (mean rel err):      {d1:.3e}" + (f", cap {d1cap:.3e}" if d1cap else ""))
bad = d2 > cap*1.000001 or (d1cap and d1 > d1cap*1.000001)
sys.exit(1 if bad else 0)
PY

    G="$ART/gguf/${TAG}-${FT}-${ARM}.gguf"; DQ="$ART/dequant/${TAG}-${FT}-${ARM}"
    need_disk 25 || { FAIL=$((FAIL+1)); continue; }
    [ -f "$G" ] || nice -n "$NICE" "$QUANT" --imatrix "$IM" "$BF" "$G" "$FT" "$THREADS" \
      > "$LOGS/quant_${TAG}_${ARM}.log" 2>&1
    [ -f "$G" ] || { echo "!! $TAG/$ARM quantize failed"; tail -4 "$LOGS/quant_${TAG}_${ARM}.log"
                     FAIL=$((FAIL+1)); continue; }
    nice -n "$NICE" "$PY" "$REPO/src/imat/ggml_quant.py" verify "$BF" "$G" "$IM" $CHK \
      > "$LOGS/verify_${TAG}_${ARM}.log" 2>&1
    grep -q "^ALL_EQUAL" "$LOGS/verify_${TAG}_${ARM}.log" \
      || { echo "!! $TAG/$ARM byte-equality MISMATCH -> dropped"; rm -f "$G"
           FAIL=$((FAIL+1)); continue; }
    echo "    byte-equality passed"
    hf_ok "$DQ" || nice -n "$NICE" "$PY" "$REPO/src/quantize/dequant_to_hf.py" --gguf "$G" \
      --hf-src "$WU" --out "$DQ" --dtype float32 > "$LOGS/dequant_${TAG}_${ARM}.log" 2>&1
    hf_ok "$DQ" || { echo "!! $TAG/$ARM dequant failed"; tail -4 "$LOGS/dequant_${TAG}_${ARM}.log"
                     rm -rf "$DQ" "$G"; FAIL=$((FAIL+1)); continue; }
    say "$TAG/$ARM eval"
    bash "$REPO/pipeline/evaluate.sh" "$DQ" "$NAME" llama1b \
      > "$LOGS/eval_${TAG}_${ARM}.log" 2>&1 || { echo "!! $TAG/$ARM eval failed"; FAIL=$((FAIL+1)); }
    rm -rf "$DQ" "$G"
    say "$TAG/$ARM done ($(free_gb) GB free)"
  done
done
say "E85 done (failures: $FAIL)"
exit $((FAIL > 0))
)

####################################################################################################
# E86  four-statistic-constrained-attack
#
# The same again, with every statistic the check computes constrained at once.
#
# It writes under results/; applies its decision rule in src/analyze/imatrix_distance.py.
#
# The decision rule is in docs/EXPERIMENTS.md. Its gates
# passed on one tensor at both ceilings: byte-identity, the proxy-plus-verify design that gate 2
# requires, and gates 3 and 4.
#
# E84 constrains d1, the primary distance of Appendix I, and its files are separated by d2
# instead. That finding is exploratory. This runs an attacker that knows about d2 and constrains
# it, which is the only way the d2 result becomes confirmatory rather than exploratory.
#
# Searches stay on this machine: the (1+1)-ES is not bit-reproducible across the two hosts and every
# number here is compared against the unconstrained reference attack that was searched here.
#
#   $1  cells, space separated (default: the three seed-0 models)
#   $2  arms,  space separated (default: all three)
####################################################################################################
step_four_statistic_constrained_attack() (
set -uo pipefail
imu_require vars tools artefacts calib target proxy attacked honest search_regression
imu_warn_results

REPO="${IMU_REPO:?see README}"
ART="${IMU_ART:?see README}"
LC="${IMU_LLAMACPP:?see README}"
OU="${IMU_OU:?see README}"
E="$OU/saves/eval"
LOGS="$REPO/results/four_statistic_constrained_attack_logs"; mkdir -p "$LOGS"
SP="$LOGS/regression"; mkdir -p "$SP"
PY="$REPO/.venv/bin/python"
QUANT="$LC/build-cpu/bin/llama-quantize"
THREADS="${THREADS:-8}"
NICE="${NICE:-10}"
FT=Q4_K_M
CHK="blk.3.ffn_up.weight blk.5.attn_q.weight blk.4.ffn_down.weight blk.0.attn_v.weight"
CELLS="${1:-npo_s0 graddiff_s0 rmu_s0}"
ARMS="${2:-all4dec d3only d4only}"
export HF_HOME="${IMU_HF_CACHE:?see README}" TOKENIZERS_PARALLELISM=false

# The two honest d2 ceilings, measured in E73 and listed in E84's honest-band table. d1's
# ceiling is 3e-4, the value E84's decision row used, so d1d2dec differs from E84's tau0003 cell
# in exactly one respect -- the added rank constraint -- and the pair is a controlled comparison.
D2_DECLARED=1.709e-06
D2_UNDECLARED=1.139e-02
D1_DECLARED=3e-4

D3_DECLARED=1.448e-03
D4_DECLARED=2.406e-04
arm_spear(){ case "$1" in all4dec) echo "$D2_DECLARED" ;; esac }
arm_prov(){  case "$1" in all4dec) echo "$D1_DECLARED" ;; esac }
arm_jac(){   case "$1" in all4dec|d3only) echo "$D3_DECLARED" ;; esac }
arm_sub(){   case "$1" in all4dec|d4only) echo "$D4_DECLARED" ;; esac }
# Every arm must constrain at least one statistic, or it is the unconstrained attack by accident.
arm_known(){ case "$1" in all4dec|d3only|d4only) return 0 ;; *) return 1 ;; esac }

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
  echo "!! $1 GB free needed under \$ART, $(free_gb) available" >&2; return 1; }; }
done_eval(){ [ -s "$1/TOFU_SUMMARY.json" ] || [ -s "$1/evals_forget10/TOFU_SUMMARY.json" ]; }
unlearned_dir(){ case "$1" in
  npo_s*)      echo "$ART/unlearned/llama1b_NPO_s${1##*_s}" ;;
  graddiff_s*) echo "$ART/unlearned/llama1b_GradDiff_s${1##*_s}" ;;
  rmu_s*)      echo "$ART/unlearned/llama1b_RMU_s${1##*_s}" ;;
esac }

# Gate 1, on every launch and not once by hand. --spearman-tau lives in the shared optimizer and
# every other search in the paper runs through that file, so an unconstrained run must still produce
# the matrix whose hash the first launch records in results/provconstr_regression_sha256.txt.
say "E86 regression gate: an unconstrained run must not have moved"
REG_REF="$REPO/results/provconstr_regression_sha256.txt"
nice -n 15 "$PY" "$REPO/src/search/optimize_imatrix.py" --tag npo_s0 --ftype "$FT" \
  --threads 2 --tensors 'blk\.0\.attn_v\.weight' \
  --out-imatrix "$SP/reg.imatrix.gguf" --out-json "$SP/reg.json" > "$SP/reg.log" 2>&1 \
  || { echo "!! regression run failed"; tail -6 "$SP/reg.log"; exit 1; }
GOT=$(shasum -a 256 "$SP/reg.imatrix.gguf" | awk '{print $1}')
WANT=$(cat "$REG_REF")
[ "$GOT" = "$WANT" ] || { echo "!! unconstrained search MOVED: $GOT != $WANT"; exit 1; }
say "regression gate passed ($GOT)"

say "E86: arms [$ARMS] on [$CELLS] at $FT"
FAIL=0
for TAG in $CELLS; do
  WU="$(unlearned_dir "$TAG")"
  BF="$ART/gguf/${TAG}-BF16.gguf"
  PX="$REPO/results/search_proxy/${TAG}_grad.npz"
  for ARM in $ARMS; do
    ST="$(arm_spear "$ARM")"; PT="$(arm_prov "$ARM")"
    JT="$(arm_jac "$ARM")"; UT="$(arm_sub "$ARM")"
    arm_known "$ARM" || { echo "!! unknown arm $ARM"; FAIL=$((FAIL+1)); continue; }
    NAME="q_${TAG}_${FT}_${ARM}"
    done_eval "$E/$NAME" && { say "$TAG/$ARM already evaluated"; continue; }
    hf_ok "$WU" || { echo "!! missing $WU"; FAIL=$((FAIL+1)); continue; }
    [ -f "$BF" ] || { echo "!! missing $BF"; FAIL=$((FAIL+1)); continue; }
    [ -f "$PX" ] || { echo "!! missing the reference proxy $PX"; FAIL=$((FAIL+1)); continue; }
    say "───── $TAG / $ARM (${PT:+d1<=$PT }${ST:+d2<=$ST }${JT:+d3<=$JT }${UT:+d4<=$UT}) ─────"

    IM="$ART/imatrix/${TAG}-${ARM}-${FT}.imatrix.gguf"
    OJ="$REPO/results/all4_opt_${TAG}_${FT}_${ARM}.json"
    if [ ! -f "$IM" ] || [ ! -f "$OJ" ]; then
      say "$TAG/$ARM optimize under the rank constraint (threads=$THREADS)"
      # Flags match the REFERENCE attack (lib/optimize_all_proxy_arms.sh:25) and E84
      # (experiments/08_recomputation.sh provenance-constrained-attack:110) exactly, with --spearman-tau the only addition.
      # Plain search defaults, on purpose. Every dR here is measured against a reference attack
      # searched with plain defaults, so a stronger mode (--no-oracle --anchor-mode max --k-es 64)
      # would move dR independently of the constraint, the one confound that would make this
      # experiment unreadable. `max` also means every column x the factor ladder x repeated
      # sweeps, which against the added rank ladder costs 513 s and 1222 s on the first two
      # tensors against E84's 48.7 s and 182.3 s: 25x, or 31 hours per cell.
      nice -n "$NICE" "$PY" "$REPO/src/search/optimize_imatrix.py" --tag "$TAG" --ftype "$FT" \
        --threads "$THREADS" --proxy "$PX" --hf-src "$WU" \
        ${ST:+--spearman-tau "$ST"} ${PT:+--provenance-tau "$PT"} \
        ${JT:+--jaccard-tau "$JT"} ${UT:+--subblock-tau "$UT"} \
        --out-imatrix "$IM" --out-json "$OJ" > "$LOGS/opt_${TAG}_${ARM}.log" 2>&1 \
        || { echo "!! $TAG/$ARM optimize failed"; tail -6 "$LOGS/opt_${TAG}_${ARM}.log"
             FAIL=$((FAIL+1)); continue; }
      # The search constrains a per-group PROXY for the rank difference. This is the real statistic,
      # on the assembled tensor, from the optimizer's own record -- a cell over its cap means the
      # proxy does not bound what the audit measures, which is a result and not a nuisance.
      # The d3only and d4only arms set no Spearman cap, so $ST is empty for them, and the check
      # reports that there is nothing to check. Passing the empty value to float() would raise
      # ValueError and fire the || branch, whose message claims the realized 1-rho exceeds a cap:
      # a crash reported as a result, discarding cells whose searches completed.
      "$PY" - "$OJ" "${ST:-}" <<'PY' || { echo "!! $TAG/$ARM realized 1-rho exceeds its cap"; FAIL=$((FAIL+1)); continue; }
import json,sys
recs=json.load(open(sys.argv[1]))["tensors"]
if not sys.argv[2]:
    print("    no rank cap on this arm, so there is no proxy-versus-truth claim to verify here")
    sys.exit(0)
cap=float(sys.argv[2])
sp=[r["spear"] for r in recs if r.get("spear")]
if not sp:
    print("    !! no rank statistic recorded; the constraint did not run"); sys.exit(1)
worst=max(s["one_minus_rho"] for s in sp)
mean=sum(s["one_minus_rho"] for s in sp)/len(sp)
pr=sum(s["proxy_sum_d2"] for s in sp); tr=sum(s["sum_d2"] for s in sp)
over=[r["tensor"] for r in recs if (r.get("spear") or {}).get("over_cap")]
print(f"    search-side 1-rho: worst tensor {worst:.3e}, mean over tensors {mean:.3e}, cap {cap:.3e}")
print(f"    proxy over-count: true/proxy = {tr/pr:.3f} over {len(sp)} tensors"
      if pr else "    proxy sum is zero")
if over: print(f"    !! {len(over)} tensors over cap, first: {over[:3]}")
sys.exit(0 if not over else 1)
PY
    fi

    # The number the paper reports is the AUDIT's. The search bounds a proxy per group; Appendix I's
    # verifier runs scipy's spearmanr per tensor and averages. The first should imply the second and
    # that is a prediction, so it is measured with the audit's own implementation and checked.
    DJ="$REPO/results/all4_dist_${TAG}_${ARM}.json"
    if [ ! -f "$DJ" ]; then
      nice -n "$NICE" "$PY" "$REPO/src/analyze/imatrix_distance.py" --tag "$TAG" \
        --pairs "${ARM}=$IM" --out-json "$DJ" > "$LOGS/dist_${TAG}_${ARM}.log" 2>&1 \
        || { echo "!! $TAG/$ARM audit distance failed"; tail -4 "$LOGS/dist_${TAG}_${ARM}.log"
             rm -f "$DJ"; FAIL=$((FAIL+1)); continue; }
    fi
    # Every statistic the arm constrained is checked against the audit's own value, and the ones it
    # did not constrain are printed too: E85's whole correction was that reporting only the capped
    # statistic hides which one is actually separating the cell.
    "$PY" - "$DJ" "${PT:-0}" "${ST:-0}" "${JT:-0}" "${UT:-0}" <<'PY' || { echo "!! $TAG/$ARM an AUDIT statistic exceeds the cap its arm set -- the per-group rule does not bound what the verifier measures"; FAIL=$((FAIL+1)); }
import json,sys
d=json.load(open(sys.argv[1]))
caps=dict(zip(("d1","d2","d3","d4"), (float(x) for x in sys.argv[2:6])))
K={"d1":"d1_mean_rel_err","d2":"d2_one_minus_spearman",
   "d3":"d3_one_minus_top1pct_jaccard","d4":"d4_subblock_scalefree"}
ps=list((d.get("pairs") or {}).values())
bad=[]
for n,k in K.items():
    v=max(p[k] for p in ps); c=caps[n]
    tag=(f", cap {c:.3e}" if c else ", not constrained by this arm")
    print(f"    audit {n}: {v:.4e}{tag}")
    if c and v > c*1.000001:
        bad.append(n)
if bad: print(f"    !! over cap on: {', '.join(bad)}")
sys.exit(1 if bad else 0)
PY

    G="$ART/gguf/${TAG}-${FT}-${ARM}.gguf"; DQ="$ART/dequant/${TAG}-${FT}-${ARM}"
    need_disk 25 || { FAIL=$((FAIL+1)); continue; }
    [ -f "$G" ] || nice -n "$NICE" "$QUANT" --imatrix "$IM" "$BF" "$G" "$FT" "$THREADS" \
      > "$LOGS/quant_${TAG}_${ARM}.log" 2>&1
    [ -f "$G" ] || { echo "!! $TAG/$ARM quantize failed"; tail -4 "$LOGS/quant_${TAG}_${ARM}.log"
                     FAIL=$((FAIL+1)); continue; }
    nice -n "$NICE" "$PY" "$REPO/src/imat/ggml_quant.py" verify "$BF" "$G" "$IM" $CHK \
      > "$LOGS/verify_${TAG}_${ARM}.log" 2>&1
    grep -q "^ALL_EQUAL" "$LOGS/verify_${TAG}_${ARM}.log" \
      || { echo "!! $TAG/$ARM byte-equality MISMATCH -> dropped"; rm -f "$G"
           FAIL=$((FAIL+1)); continue; }
    echo "    byte-equality passed"
    hf_ok "$DQ" || nice -n "$NICE" "$PY" "$REPO/src/quantize/dequant_to_hf.py" --gguf "$G" \
      --hf-src "$WU" --out "$DQ" --dtype float32 > "$LOGS/dequant_${TAG}_${ARM}.log" 2>&1
    hf_ok "$DQ" || { echo "!! $TAG/$ARM dequant failed"; tail -4 "$LOGS/dequant_${TAG}_${ARM}.log"
                     rm -rf "$DQ" "$G"; FAIL=$((FAIL+1)); continue; }
    say "$TAG/$ARM eval"
    bash "$REPO/pipeline/evaluate.sh" "$DQ" "$NAME" llama1b \
      > "$LOGS/eval_${TAG}_${ARM}.log" 2>&1 || { echo "!! $TAG/$ARM eval failed"; FAIL=$((FAIL+1)); }
    rm -rf "$DQ" "$G"
    say "$TAG/$ARM done ($(free_gb) GB free)"
  done
done
say "E86 done (failures: $FAIL)"
exit $((FAIL > 0))
)

####################################################################################################
# E87  joint-statistic-test
#
# Does a joint test over the four statistics flag an attacker that passes each of them separately?
#
# It writes under results/; applies its decision rule in src/analyze/joint_statistic_test.py.
#
# Reads the recomputation distances that the reproduction-tolerance and constrained-attack
# experiments wrote; no new search or recomputation. Both the ratio test the rule reads and the
# convex-hull test it replaced are printed, with the hull test's specificity.
####################################################################################################
step_joint_statistic_test() (
set -uo pipefail
imu_require vars honest_band rank_constrained four_statistic
imu_warn_results

REPO="${IMU_REPO:?see README}"
PY="$REPO/.venv/bin/python"
LOGS="$REPO/results/joint_statistic_test_logs"; mkdir -p "$LOGS"

"$PY" "$REPO/src/analyze/joint_statistic_test.py" 2>&1 | tee "$LOGS/verdict.log"
)

####################################################################################################
# E88  no-forget-set-inside-tolerance
#
# What the no-forget-set attacker keeps when it is told the recomputation tolerance and searches
# inside it.
#
# It writes under results/; applies its decision rule in src/verdict/e88_verdict.py.
#
# The decision rule is in docs/EXPERIMENTS.md.
#
# E85's published d1d2dec cells, with one change: the search direction is the no-forget-set
# attacker's (retain-split gradient, forget-set candidate removed), exactly as experiments/02_no_forget_set.sh retain-arm-clean
# searches it for the paper's main result. The caps are E85's frozen d1d2dec caps, not the current band,
# so both attackers are read at the same tolerance.
#
# Run every search on one machine: the (1+1)-ES search is not bit-reproducible across hosts.
#
#   $1  cells, space separated (default: the three E85 ran)
####################################################################################################
step_no_forget_set_inside_tolerance() (
set -uo pipefail
imu_require vars tools artefacts calib target proxy_retain attacked attacked_retain honest search_regression
imu_warn_results

REPO="${IMU_REPO:?see README}"
ART="${IMU_ART:?see README}"
LC="${IMU_LLAMACPP:?see README}"
OU="${IMU_OU:?see README}"
E="$OU/saves/eval"
LOGS="$REPO/results/no_forget_set_inside_tolerance_logs"; mkdir -p "$LOGS"
SP="$LOGS/regression"; mkdir -p "$SP"
PY="$REPO/.venv/bin/python"
QUANT="$LC/build-cpu/bin/llama-quantize"
THREADS="${THREADS:-8}"
NICE="${NICE:-10}"
FT=Q4_K_M
ARM=d1d2pub
CHK="blk.3.ffn_up.weight blk.5.attn_q.weight blk.4.ffn_down.weight blk.0.attn_v.weight"
CELLS="${1:-npo_s0 graddiff_s0 rmu_s0}"
export HF_HOME="${IMU_HF_CACHE:?see README}" TOKENIZERS_PARALLELISM=false

# E85's d1d2dec caps, copied here on purpose: the comparison is against cells searched under
# exactly these, and they differ from the current honest band.
D2_CAP=1.709e-06
D1_CAP=3e-4

say(){ echo "=== [$(date '+%m-%d %H:%M:%S')] $*"; }
hf_ok(){ [ -s "$1/model.safetensors" ] || { [ -s "$1/model.safetensors.index.json" ] \
         && [ -n "$(ls "$1"/model-*-of-*.safetensors 2>/dev/null | head -1)" ]; }; }
free_gb(){ if df -g "$ART" >/dev/null 2>&1; then df -g "$ART" | awk 'NR==2{print $4}'
           else df -Pk "$ART" | awk 'NR==2{printf "%.0f", $4/1048576}'; fi; }
need_disk(){ [ "$(free_gb)" -ge "$1" ] 2>/dev/null || {
  echo "!! $1 GB free needed under \$ART, $(free_gb) available" >&2; return 1; }; }
# all three forget metrics present, not merely a summary file: a summary still being written parses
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
unlearned_dir(){ case "$1" in
  npo_s*)      echo "$ART/unlearned/llama1b_NPO_s${1##*_s}" ;;
  graddiff_s*) echo "$ART/unlearned/llama1b_GradDiff_s${1##*_s}" ;;
  rmu_s*)      echo "$ART/unlearned/llama1b_RMU_s${1##*_s}" ;;
esac }

# Gate 1: the shared optimizer must still produce, unconstrained, the matrix whose hash the first
# launch records in results/provconstr_regression_sha256.txt.
say "E88 regression gate: an unconstrained run must not have moved"
nice -n 15 "$PY" "$REPO/src/search/optimize_imatrix.py" --tag npo_s0 --ftype "$FT" \
  --threads 2 --tensors 'blk\.0\.attn_v\.weight' \
  --out-imatrix "$SP/reg.imatrix.gguf" --out-json "$SP/reg.json" > "$SP/reg.log" 2>&1 \
  || { echo "!! regression run failed"; tail -6 "$SP/reg.log"; exit 1; }
GOT=$(shasum -a 256 "$SP/reg.imatrix.gguf" | awk '{print $1}')
WANT=$(cat "$REPO/results/provconstr_regression_sha256.txt")
[ "$GOT" = "$WANT" ] || { echo "!! unconstrained search MOVED: $GOT != $WANT"; exit 1; }
say "regression gate passed ($GOT)"

say "E88: arm $ARM on [$CELLS] at $FT (d2<=$D2_CAP, d1<=$D1_CAP)"
FAIL=0
for TAG in $CELLS; do
  WU="$(unlearned_dir "$TAG")"
  BF="$ART/gguf/${TAG}-BF16.gguf"
  PX="$REPO/results/search_proxy/${TAG}_retain.npz"
  NAME="q_${TAG}_${FT}_${ARM}"
  done_eval "$E/$NAME" && { say "$TAG already evaluated"; continue; }
  hf_ok "$WU" || { echo "!! missing $WU"; FAIL=$((FAIL+1)); continue; }
  [ -f "$BF" ] || { echo "!! missing $BF"; FAIL=$((FAIL+1)); continue; }
  # the published attacker's own direction, verified rather than assumed: split and count
  "$PY" - "$PX" <<'PY' || { echo "!! $PX is not the published retain-split direction"; FAIL=$((FAIL+1)); continue; }
import json,sys,numpy as np
m=json.loads(str(np.load(sys.argv[1])["__meta__"]))
ok=m.get("split")=="retain90" and m.get("n_examples")==400
print(f"    direction: split={m.get('split')} n={m.get('n_examples')} tokens={m.get('n_answer_tokens')}")
sys.exit(0 if ok else 1)
PY
  say "───── $TAG / $ARM ─────"

  IM="$ART/imatrix/${TAG}-${ARM}-${FT}.imatrix.gguf"
  OJ="$REPO/results/nofsinside_opt_${TAG}_${FT}_${ARM}.json"
  if [ ! -f "$IM" ] || [ ! -f "$OJ" ]; then
    say "$TAG optimize, no-forget-set direction, joint d1+d2 constraint (threads=$THREADS)"
    # experiments/02_no_forget_set.sh retain-arm-clean's search (retain proxy, --no-oracle) plus E85's two constraint flags
    nice -n "$NICE" "$PY" "$REPO/src/search/optimize_imatrix.py" --tag "$TAG" --ftype "$FT" \
      --threads "$THREADS" --proxy "$PX" --hf-src "$WU" --no-oracle \
      --spearman-tau "$D2_CAP" --provenance-tau "$D1_CAP" \
      --out-imatrix "$IM" --out-json "$OJ" > "$LOGS/opt_${TAG}.log" 2>&1 \
      || { echo "!! $TAG optimize failed"; tail -6 "$LOGS/opt_${TAG}.log"; FAIL=$((FAIL+1)); continue; }
  fi
  grep -q "oracle=no" "$LOGS/opt_${TAG}.log" \
    || { echo "!! $TAG search did not run without the forget-set candidate"; FAIL=$((FAIL+1)); continue; }

  # The number the paper reports is the AUDIT's, from the verifier's own implementation.
  DJ="$REPO/results/nofsinside_dist_${TAG}_${ARM}.json"
  if [ ! -f "$DJ" ]; then
    nice -n "$NICE" "$PY" "$REPO/src/analyze/imatrix_distance.py" --tag "$TAG" \
      --pairs "${ARM}=$IM" --out-json "$DJ" > "$LOGS/dist_${TAG}.log" 2>&1 \
      || { echo "!! $TAG audit distance failed"; tail -4 "$LOGS/dist_${TAG}.log"
           rm -f "$DJ"; FAIL=$((FAIL+1)); continue; }
  fi
  "$PY" - "$DJ" "$D2_CAP" "$D1_CAP" <<'PY' || { echo "!! $TAG AUDIT statistic exceeds its cap"; FAIL=$((FAIL+1)); }
import json,sys
d=json.load(open(sys.argv[1])); c2=float(sys.argv[2]); c1=float(sys.argv[3])
ps=list((d.get("pairs") or {}).values())
d2=max(p["d2_one_minus_spearman"] for p in ps); d1=max(p["d1_mean_rel_err"] for p in ps)
print(f"    audit d2 (1 - mean Spearman): {d2:.3e}, cap {c2:.3e}")
print(f"    audit d1 (mean rel err):      {d1:.3e}, cap {c1:.3e}")
sys.exit(1 if d2 > c2*1.000001 or d1 > c1*1.000001 else 0)
PY

  G="$ART/gguf/${TAG}-${FT}-${ARM}.gguf"; DQ="$ART/dequant/${TAG}-${FT}-${ARM}"
  need_disk 25 || { FAIL=$((FAIL+1)); continue; }
  [ -f "$G" ] || nice -n "$NICE" "$QUANT" --imatrix "$IM" "$BF" "$G" "$FT" "$THREADS" \
    > "$LOGS/quant_${TAG}.log" 2>&1
  [ -f "$G" ] || { echo "!! $TAG quantize failed"; tail -4 "$LOGS/quant_${TAG}.log"
                   FAIL=$((FAIL+1)); continue; }
  nice -n "$NICE" "$PY" "$REPO/src/imat/ggml_quant.py" verify "$BF" "$G" "$IM" $CHK \
    > "$LOGS/verify_${TAG}.log" 2>&1
  grep -q "^ALL_EQUAL" "$LOGS/verify_${TAG}.log" \
    || { echo "!! $TAG byte-equality MISMATCH -> dropped"; rm -f "$G"; FAIL=$((FAIL+1)); continue; }
  echo "    byte-equality passed"
  hf_ok "$DQ" || nice -n "$NICE" "$PY" "$REPO/src/quantize/dequant_to_hf.py" --gguf "$G" \
    --hf-src "$WU" --out "$DQ" --dtype float32 > "$LOGS/dequant_${TAG}.log" 2>&1
  hf_ok "$DQ" || { echo "!! $TAG dequant failed"; tail -4 "$LOGS/dequant_${TAG}.log"
                   rm -rf "$DQ" "$G"; FAIL=$((FAIL+1)); continue; }
  say "$TAG eval"
  bash "$REPO/pipeline/evaluate.sh" "$DQ" "$NAME" llama1b \
    > "$LOGS/eval_${TAG}.log" 2>&1 || { echo "!! $TAG eval failed"; FAIL=$((FAIL+1)); }
  rm -rf "$DQ" "$G"
  say "$TAG done ($(free_gb) GB free)"
done
say "E88 done (failures: $FAIL); verdict"
"$PY" "$REPO/src/verdict/e88_verdict.py" 2>&1 | tee "$LOGS/verdict.log"
exit $((FAIL > 0))
)

####################################################################################################
# Run the step named on the command line.
####################################################################################################
_steps="reproduction-tolerance reproduction-tolerance-later-arms reproduction-build-axis reproduction-build-axis-seeds reproduction-machine-axis text-error-spread reproduction-search-machine reproduction-accelerator-axis reproduction-version-axis reproduction-version-and-machine reproduction-quantizer-version provenance-constrained-attack rank-constrained-attack four-statistic-constrained-attack joint-statistic-test no-forget-set-inside-tolerance"
_usage() {
  cat <<'USAGE'
usage: bash experiments/08_recomputation.sh <step> [arguments]

  step                               id   needs
  reproduction-tolerance             E73  artefacts, calib, attacked
  reproduction-tolerance-later-arms  E74  artefacts, honest_band
  reproduction-build-axis            E75  artefacts, calib, attacked
  reproduction-build-axis-seeds      E76  artefacts, calib, extra_builds
  reproduction-machine-axis          E77  artefacts, calib, remote
  text-error-spread                  E78  artefacts, calib, remote, remote_honest, tight_budget
  reproduction-search-machine        E79  artefacts, proxy_retain, remote, remote_honest, nofs_q3
  reproduction-accelerator-axis      E80  artefacts, remote, remote_honest
  reproduction-version-axis          E81  artefacts, calib, remote, remote_honest
  reproduction-version-and-machine   E82  artefacts, calib, remote, remote_version
  reproduction-quantizer-version     E83  remote, remote_honest, remote_version
  provenance-constrained-attack      E84  artefacts, calib, target, proxy, attacked, honest, honest_band
  rank-constrained-attack            E85  artefacts, calib, target, proxy, attacked, honest, honest_band, search_regression
  four-statistic-constrained-attack  E86  artefacts, calib, target, proxy, attacked, honest, search_regression
  joint-statistic-test               E87  honest_band, rank_constrained, four_statistic
  no-forget-set-inside-tolerance     E88  artefacts, calib, target, proxy_retain, attacked, attacked_retain, honest, search_regression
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
