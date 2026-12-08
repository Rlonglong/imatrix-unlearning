#!/bin/bash
####################################################################################################
# Shared code, sourced or called by the stages and experiment steps. Not run on its own; the step
# that uses it declares the prerequisites.
#
# E60 stage 1 — recover the per-chunk importance vectors a corpus is built from.
#
# The decision rule is in docs/EXPERIMENTS.md.
#
# Why per-chunk. An importance matrix is a mean over chunks, and a corpus is a multiset of chunks, so
# the set a packager can reach is the convex hull of chunk vectors. E58 fitted the attack against
# eleven CORPUS means, each of which already sits inside the hull of its own chunks, and averaging
# contracts. Its rho of 12.35 is therefore an overestimate of how closed the text axis is, by a
# factor nobody has measured.
#
# How the vectors are recovered, verified rather than assumed.
# `--save-frequency 1` writes a copy after every chunk, named `<out>.at_k`. A GGUF imatrix stores
# sums with counts rather than means, and the counts come back exactly linear in k (512, 1024, ...,
# 4096 over eight chunks), `at_k` minus `at_{k-1}` is elementwise non-negative as a sum of squares
# must be, and `at_N` is bit-identical to the final file. So chunk k's own vector is the difference
# of consecutive saved sums, exactly, and one collection run per corpus suffices.
#
# One trap: with fewer chunks than the parallel sequence count (4 by default) the save point is
# never reached and only the final file appears, so a three-chunk run writes no per-chunk copies
# at all. At 30 chunks this does not arise, but a smoke test must stay above 4.
#
# This runs on the second computer, which is where the collection capacity is. The attack vector it
# will be fitted against is an artefact of the other machine, and the two machines' honest matrices
# differ by 2.5e-04 (E73, Appendix I). The residuals this experiment measures are of order 0.85
# and the text-to-text residual it is normalised by is 0.069, so a 2.5e-04 offset is four orders
# below the quantity being read. That is the reason it is acceptable here, not an assumption that
# machines agree.
####################################################################################################
set -uo pipefail
HOST=remote
RT=${IMU_REMOTE_WORK}
LC=${IMU_REMOTE_LLAMACPP}/build-cpu/bin/llama-imatrix
REPO="${IMU_REPO:?see README}"
ART="${IMU_ART:?see README}"
LOGS="$REPO/results/chunkhull_logs"; mkdir -p "$LOGS"
TAG="${TAG:-npo_s0}"          # E58's cell, so rho is comparable to its 12.35
# The collection setting, per corpus. Read off the archived corpus imatrices rather than assumed:
# their stored counts are 19962 = 38 x 512 for nine of the eleven texts, 18432 = 36 for adv_hotok,
# 12800 = 25 for adv_punct, and 15360 = 30 for calibration_datav3 alone. So E58's basis is NOT at
# a uniform chunk count, and collecting 30 for everything would not reproduce it. Requesting 38 reproduces every archived count by itself, because adv_hotok and
# adv_punct are too short for 38 and the collector caps them at the 36 and 25 it capped them at
# before; calibration_datav3 is the one that has to be asked for 30.
#
# Why this is worth re-collecting for. Chunks are sequential 512-token windows, so a 30-chunk run
# yields a SUBSET of a 38-chunk run's chunks. A smaller hull puts the attack further away, which
# inflates the margin -- the anti-conservative direction for a claim that text cannot reach the
# attack. The 38-chunk hull is the one the claim has to survive.
CHUNKS_DEFAULT="${CHUNKS:-38}"
chunks_for(){ case "$1" in calibration_datav3) echo 30 ;; *) echo "$CHUNKS_DEFAULT" ;; esac; }
# The corpora E58 used, by the name its own text set gives them, plus the public files a packager
# would plausibly reach for. Each must already exist on the second computer under $RT/calib.
# E58's eleven, by their file names, so the hull this builds is the chunk-level counterpart
# of the corpus-level set its rho of 12.35 came from.
TEXTS="${*:-calibration_datav3 cond_forget_verbatim cond_retain cond_wiki cond_lineshuf cond_wordshuf cond_random adv_hotok adv_punct adv_randtok adv_rep1tok}"
say(){ echo "=== [$(date '+%m-%d %H:%M:%S')] $*"; }

ssh -o BatchMode=yes "$HOST" "[ -x $LC ] && [ -s $RT/gguf/${TAG}-BF16.gguf ]" \
  || { echo "!! $HOST lacks the collector or the model for $TAG" >&2; exit 1; }

say "E60 stage 1: per-chunk vectors for $TAG, corpora: $TEXTS"
FAIL=0
for T in $TEXTS; do
  OUTD="$RT/chunks/${TAG}-${T}"
  CHUNKS="$(chunks_for "$T")"
  DONE_N=$(ssh -o BatchMode=yes "$HOST" "ls $OUTD/*.at_* 2>/dev/null | wc -l" || echo 0)
  if [ "$DONE_N" -ge "$CHUNKS" ]; then say "$T: $DONE_N saved copies already there ($CHUNKS requested)"; continue; fi
  # A directory holding a DIFFERENT chunk count is not a partial run to resume: mixing saves from
  # two runs would interleave two count sequences and the per-tensor differencing in
  # src/analyze/chunk_hull.py would reject them, or worse, difference across runs. Clear it.
  if [ "$DONE_N" -gt 0 ]; then
    say "$T: clearing $DONE_N copies from a $DONE_N-chunk run before collecting $CHUNKS"
    ssh -o BatchMode=yes "$HOST" "rm -f $OUTD/*.at_* $OUTD/run.imatrix.gguf"
  fi
  ssh -o BatchMode=yes "$HOST" "[ -s $RT/calib/${T}.txt ]" \
    || { echo "!! no corpus at $RT/calib/${T}.txt" >&2; FAIL=$((FAIL+1)); continue; }
  say "$T: collecting with a copy saved after every chunk"
  # --save-frequency 1 is what produces the per-chunk copies, written as run.imatrix.gguf.at_k.
  ssh -o BatchMode=yes "$HOST" "mkdir -p $OUTD && cd $OUTD && nice -n 10 $LC \
      -m $RT/gguf/${TAG}-BF16.gguf -f $RT/calib/${T}.txt \
      -o $OUTD/run.imatrix.gguf -c 512 --chunks $CHUNKS --no-ppl --save-frequency 1" \
    > "$LOGS/collect_${TAG}_${T}.log" 2>&1 \
    || { echo "!! collection failed for $T" >&2; tail -6 "$LOGS/collect_${TAG}_${T}.log"; FAIL=$((FAIL+1)); continue; }
  N=$(ssh -o BatchMode=yes "$HOST" "ls $OUTD/*.at_* 2>/dev/null | wc -l")
  echo "    $N files saved under $OUTD"
  # Fewer copies than requested chunks has two causes and they need different responses. Either the
  # corpus is too short for $CHUNKS x 512 tokens, in which case the collector says so in its own log
  # ("computing over N chunks") and the shortfall is a property of the text -- adv_punct is 19,968
  # bytes and yields 25 -- or --save-frequency genuinely did not write per chunk. Read the collector's
  # own count rather than guessing, because the first case is not a failure and must not be retried.
  WANT=$(grep -oE "computing over [0-9]+ chunks" "$LOGS/collect_${TAG}_${T}.log" | grep -oE "[0-9]+" | head -1)
  WANT="${WANT:-$CHUNKS}"
  if [ "$N" -ge "$WANT" ]; then
    [ "$WANT" -lt "$CHUNKS" ] && echo "    note: corpus yields only $WANT chunks at c=512, not $CHUNKS; all $N saved"
  else
    echo "!! $T saved $N copies but the collector computed over $WANT chunks -- --save-frequency did not write per chunk" >&2
    FAIL=$((FAIL+1))
  fi
done

say "stage 1 done (failures: $FAIL)"
echo "    next: lib/chunkhull_pull.sh to fetch them, then src/analyze/chunk_hull.py --gate"
exit $((FAIL > 0))
