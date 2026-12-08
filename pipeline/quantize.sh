#!/bin/bash
####################################################################################################
# Convert a checkpoint to BF16 GGUF, verify the conversion round-trips tensor for tensor, build an
# importance matrix from the calibration corpus, and quantize to the requested formats.
#
# Set the variables listed in the README and run this file. It checks its
# prerequisites first and names anything missing.
# It writes under results/.
#
# This is the shared front half of the quantizer sweep (fixed calibration, sweeping formats) and of
# the calibration experiments (fixed format, sweeping calibration text).
#
# usage: pipeline/quantize.sh <HF_DIR> <TAG> [FTYPES] [CALIB]
#   HF_DIR   a BF16 HF checkpoint: the target, an unlearned model, or a relearned one
#   TAG      prefix for every artefact this produces
#   FTYPES   default "Q4_K_M IQ4_XS"; the signal this paper studies is in the 4-bit range
#   CALIB    path to the calibration corpus, or "none" to quantize without an importance matrix
#
# Four premises, each measured rather than assumed:
#   - the importance matrix is collected with the GPU build. It is about fifty times faster, and
#     the difference it makes is immaterial to any conclusion here: against the CPU build the mean
#     relative error per column is 2e-4, Spearman correlation 0.999999, and the set of columns in
#     the top 1% by weight is identical. The backend is nonetheless part of what makes two files
#     comparable, so it is recorded in the manifest.
#   - quantization and evaluation use the CPU build, because the deployment case this paper is
#     about is CPU inference, and because CPU is reproducible on any machine while the GPU build
#     is not.
#   - dequantization is exact, tensor for tensor, so any difference between running a quantized
#     file directly and running its dequantized copy comes from the inference kernels and not
#     from the conversion.
#   - quantization is deterministic: the same inputs produced byte-identical files on three runs,
#     and across different thread counts.
####################################################################################################
set -euo pipefail
source "$(dirname "$0")/../lib/preflight.sh"
imu_require vars tools calib
imu_warn_results


HF_DIR="${1:?HF_DIR is required}"
TAG="${2:?TAG is required}"
FTYPES="${3:-Q4_K_M IQ4_XS}"
CALIB="${4:-none}"

REPO="${IMU_REPO:?see README}"
LC="${IMU_LLAMACPP:?see README}"
ART="${IMU_ART:?see README}"
MANIFEST="$REPO/results/manifest.csv"

# shellcheck disable=SC1091
source "$REPO/.venv/bin/activate"
export HF_HOME="${IMU_HF_CACHE:?see README}"

mkdir -p "$ART/gguf" "$ART/imatrix" "$ART/dequant" "$(dirname "$MANIFEST")"
if [ ! -f "$MANIFEST" ]; then
  echo "tag,stage,ftype,calib,calib_sha256,imatrix_sha256,gguf_sha256,llamacpp_commit,backend,path" > "$MANIFEST"
fi

COMMIT=$(git -C "$LC" rev-parse HEAD)
sha() { shasum -a 256 "$1" | cut -d' ' -f1; }

# 1) BF16 GGUF
BF16="$ART/gguf/${TAG}-BF16.gguf"
if [ ! -f "$BF16" ]; then
  echo "=== [$TAG] converting to BF16 GGUF ==="
  python "$LC/convert_hf_to_gguf.py" "$HF_DIR" --outtype bf16 --outfile "$BF16" 2>&1 | tail -2
fi
echo "$TAG,bf16_gguf,BF16,-,-,-,$(sha "$BF16"),$COMMIT,-,$BF16" >> "$MANIFEST"

# 1b) Mandatory round-trip check: dequantizing the BF16 GGUF must reproduce the original HF
# weights tensor for tensor. A difference means the name mapping or the layout is wrong -- the
# Q/K permutation the LLaMA family applies is one such case -- and then nothing this sweep
# produces can be trusted, so it aborts. This gate is required, not optional: verifying it on one
# architecture and assuming it generalises leaves tensors silently wrong on the others.
#
# Two things about the plumbing. `|| true` is there because grep
# returns 1 when it matches nothing, which under `set -e` aborts the script while printing no
# diagnosis at all -- making "the verification script itself broke" look identical to "the weights
# really do not match". And the exit code has to be checked separately: the "mismatched 0" line
# is printed before the coverage reconciliation, so reading stdout alone would pass a run with
# zero mismatches and tensors missing from both sides.
VERIFY_RC=0
VERIFY_RAW=$(python "$REPO/src/quantize/dequant_to_hf.py" --gguf "$BF16" --hf-src "$HF_DIR" --verify-against 2>&1) || VERIFY_RC=$?
VERIFY=$(echo "$VERIFY_RAW" | grep -E "per tensor|mapping|generated tensor|✗" || true)
if [ -z "$VERIFY" ]; then
  echo "!! [$TAG] the round-trip check produced no parseable output -> aborting. Full output:" >&2
  echo "$VERIFY_RAW" | tail -20 >&2
  exit 1
fi
echo "$VERIFY" | sed 's/^/  /'
if [ "$VERIFY_RC" != 0 ]; then
  echo "!! [$TAG] the round-trip check returned $VERIFY_RC -> aborting; the artefacts cannot be trusted" >&2
  echo "$VERIFY_RAW" | tail -20 >&2
  exit 1
fi
if ! echo "$VERIFY" | grep -q "mismatched 0"; then
  echo "!! [$TAG] the BF16 round-trip check failed -> aborting; the artefacts cannot be trusted" >&2
  exit 1
fi

# 2) the importance matrix, collected on the GPU build (about 50x faster)
IMAT_ARG=()
IMAT_SHA="-"
CALIB_SHA="-"
if [ "$CALIB" != "none" ]; then
  CALIB_SHA=$(sha "$CALIB")
  IM="$ART/imatrix/${TAG}-$(basename "${CALIB%.*}").imatrix.gguf"
  if [ ! -f "$IM" ]; then
    echo "=== [$TAG] collecting the importance matrix from $(basename "$CALIB") ==="
    "$(imu_imatrix_bin)" -m "$BF16" -f "$CALIB" -o "$IM" \
      -c 512 --chunks 30 --no-ppl > /dev/null 2>&1
  fi
  IMAT_SHA=$(sha "$IM")
  IMAT_ARG=(--imatrix "$IM")
fi

# 3) quantize, then 4) dequantize back to an HF checkpoint
for FT in $FTYPES; do
  OUT="$ART/gguf/${TAG}-${FT}-${CALIB##*/}.gguf"
  OUT="${OUT%.txt.gguf}.gguf"
  QLOG="$ART/gguf/${TAG}-${FT}-quantize.log"
  if [ ! -f "$OUT" ]; then
    echo "=== [$TAG] quantizing to $FT, calibrated from $(basename "$CALIB") ==="
    # This output must be kept rather than discarded: two failure modes appear only here.
    #   (a) `n_fallback` -- the silent fallback when a row size is not divisible by the k-quant
    #       super-block size of 256. One small model fell back on 86% of its tensors.
    #   (b) `did not find weights` -- logged at info level with no counter, so n_fallback does not
    #       see it. That tensor is quantized without an importance matrix at all, which means the
    #       whole premise that this quantizer family is calibration-dependent does not hold for
    #       it.
    "$LC/build-cpu/bin/llama-quantize" "${IMAT_ARG[@]}" "$BF16" "$OUT" "$FT" 10 > "$QLOG" 2>&1
  fi
  # This check sits outside the `if [ ! -f "$OUT" ]` guard on purpose. On a resumed run the GGUF
  # already exists and quantization is skipped, so a check inside the guard would never run for
  # that cell -- and resuming after an abort is exactly when it matters. It runs whenever the log
  # is present.
  if [ -f "$QLOG" ]; then
    # Two things this guard has to get right.
    # (1) llama.cpp does not print "n_fallback". The actual message is:
    #       "WARNING: %d of %d tensor(s) required fallback quantization"
    #     and it is printed only when n_fallback > 0. So grepping for "n_fallback = N" never
    #     matched anything: the check was inert even when it did not abort. The string to look for
    #     is "required fallback quantization".
    # (2) This file runs under `set -euo pipefail`, so `X=$(grep ...)` aborts the whole script when
    #     grep matches nothing -- and matching nothing is the healthy case, so a guard written
    #     without exercising that path turns success into a pipeline failure.
    #     Every diagnostic grep therefore ends in `|| true`.
    NFB=$(grep -oE "[0-9]+ of [0-9]+ tensor\(s\) required fallback" "$QLOG" \
          | grep -oE "^[0-9]+" | tail -1 || true)
    # `token_embd.weight` is a known and universal exception rather than a defect: the embedding
    # is a lookup, not a matrix multiply, so `llama-imatrix` does not collect activation
    # statistics for it. Two different architectures produce this message exactly once each, so it
    # is a constant across architectures and not a new confound. Every reported result is
    # produced under this condition. The message appearing for any other tensor is a problem.
    NDW=$(grep "did not find weights" "$QLOG" | grep -vc "token_embd.weight" || true)
    NDW_EMB=$(grep -c "did not find weights for token_embd.weight" "$QLOG" || true)
    echo "    quantize log -> $QLOG  n_fallback=${NFB:-0}  "\
"tensors without weights=${NDW:-0} (token_embd, the known exception: ${NDW_EMB:-0})"
    if [ -n "${NFB:-}" ] && [ "$NFB" != 0 ]; then
      echo "!! [$TAG] $FT: $NFB tensors fell back silently -> aborting; this architecture is unusable" >&2; exit 1
    fi
    if [ "${NDW:-0}" != 0 ] && [ "$CALIB" != none ]; then
      echo "!! [$TAG] $FT: $NDW tensors other than token_embd have no importance weights" >&2
      grep "did not find weights" "$QLOG" | grep -v "token_embd.weight" >&2
      echo "!! -> aborting: calibration dependence does not hold for those tensors" >&2; exit 1
    fi
  fi
  echo "$TAG,quantized,$FT,$(basename "$CALIB"),$CALIB_SHA,$IMAT_SHA,$(sha "$OUT"),$COMMIT,cpu,$OUT" >> "$MANIFEST"

  DQ="$ART/dequant/${TAG}-${FT}-$(basename "${CALIB%.*}")"
  # Resuming tests the file's size, not just its existence: a disk-full error leaves a
  # zero-byte model.safetensors behind, and an existence check would have treated that
  # half-written file as a finished one and skipped it.
  DQ_SZ=0
  [ -f "$DQ/model.safetensors" ] && DQ_SZ=$(stat -f%z "$DQ/model.safetensors" 2>/dev/null || stat -c%s "$DQ/model.safetensors" 2>/dev/null || echo 0)
  if [ "$DQ_SZ" -lt 1000000 ]; then
    echo "=== [$TAG] dequantizing $FT back to an HF checkpoint ==="
    # the grep has to keep `!!` and `Error`, or a dequantization failure is swallowed whole
    python "$REPO/src/quantize/dequant_to_hf.py" --gguf "$OUT" --hf-src "$HF_DIR" \
      --out "$DQ" --dtype float32 2>&1 | grep -E "tensors|wrote HF checkpoint|generated tensor|!!|Error|✗"
    [ -s "$DQ/model.safetensors" ] || {
      echo "!! [$TAG] $FT: dequantization produced no model.safetensors -> aborting" >&2; exit 1; }
  fi
  echo "$TAG,dequant,$FT,$(basename "$CALIB"),$CALIB_SHA,$IMAT_SHA,-,$COMMIT,-,$DQ" >> "$MANIFEST"
done

echo "=== [$TAG] done. manifest -> $MANIFEST ==="
