#!/bin/bash
####################################################################################################
# Shared code, sourced or called by the stages and experiment steps. Not run on its own; the step
# that uses it declares the prerequisites.
#
# E60 stage 1b — fetch the per-chunk importance vectors from the second computer.
#
# The decision rule is in docs/EXPERIMENTS.md.
#
# The collector writes one copy of the running imatrix after every chunk, named <out>.at_k, and a
# GGUF imatrix stores SUMS with counts rather than means. So chunk k's own vector is at_k minus
# at_{k-1}, exactly, and the whole hull is recoverable from these files. They are pulled rather than
# differenced in place because the differencing needs the gguf reader in this repo's .venv, which is
# on this machine.
#
# Counts are compared against the remote side afterwards rather than trusted: a partial rsync leaves
# a directory that looks populated, and a hull fitted on a subset of its chunks is a smaller hull
# that would read as a tighter bound. Any shortfall is reported per corpus.
#
# A corpus may legitimately hold fewer chunks than requested when the text is too short for
# $CHUNKS x 512 tokens -- adv_punct is 19,968 bytes and yields 25. That is a property of the text,
# so the comparison is against what is on the remote side, not against a fixed 30.
#
#   $1  tag (default npo_s0)
#   $2+ corpora (default: the eleven E58 used)
####################################################################################################
set -uo pipefail
HOST=remote
RT=${IMU_REMOTE_WORK}
REPO="${IMU_REPO:?see README}"
ART="${IMU_ART:?see README}"
LOGS="$REPO/results/chunkhull_logs"; mkdir -p "$LOGS"
TAG="${1:-npo_s0}"; shift || true
TEXTS="${*:-calibration_datav3 cond_forget_verbatim cond_retain cond_wiki cond_lineshuf cond_wordshuf cond_random adv_hotok adv_punct adv_randtok adv_rep1tok}"
DEST="$ART/chunkhull_chunks/$TAG"; mkdir -p "$DEST"
say(){ echo "=== [$(date '+%m-%d %H:%M:%S')] $*"; }

say "chunk pull: $TAG -> $DEST"
FAIL=0
for T in $TEXTS; do
  SRC="$RT/chunks/${TAG}-${T}"
  # An ssh that fails and a directory that is empty are different facts. Reported alike, a
  # reset connection would read, later, as a corpus with no
  # chunks -- which would quietly shrink the hull. So the remote count is taken with the exit status
  # checked separately, and retried: opening one ssh per corpus in a tight loop trips sshd's
  # connection rate limit, which resets the connections of the last corpora in the loop.
  REM=""
  for _try in 1 2 3; do
    if REM=$(ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" \
               "ls $SRC/*.at_* 2>/dev/null | wc -l" 2>/dev/null | tr -d ' '); then
      break
    fi
    REM=""; echo "    $T: remote count attempt $_try failed, retrying"; sleep 10
  done
  if [ -z "$REM" ]; then
    echo "!! $T: could not reach $HOST to count $SRC (not the same as an empty corpus)" >&2
    FAIL=$((FAIL+1)); continue
  fi
  if [ "$REM" -eq 0 ]; then
    echo "!! $T: $HOST has no chunk copies at $SRC" >&2; FAIL=$((FAIL+1)); continue
  fi
  sleep 2   # space the connections out; the rate limit is per unit time, not per session
  mkdir -p "$DEST/$T"
  # Plain flags only. macOS ships rsync 2.6.9, which has no --info=; passing it makes rsync print
  # its usage and transfer nothing, which the count check below caught as 0 of 30 rather than as a
  # smaller hull.
  rsync -a --partial --stats \
    -e "ssh -o BatchMode=yes" "$HOST:$SRC/" "$DEST/$T/" \
    > "$LOGS/pull_${TAG}_${T}.log" 2>&1 \
    || { echo "!! $T: rsync failed"; tail -4 "$LOGS/pull_${TAG}_${T}.log"; FAIL=$((FAIL+1)); continue; }
  LOC=$(ls "$DEST/$T"/*.at_* 2>/dev/null | wc -l | tr -d ' ')
  SZ=$(du -sh "$DEST/$T" 2>/dev/null | awk '{print $1}')
  if [ "$LOC" -eq "$REM" ]; then
    echo "    $T: $LOC of $REM chunk copies, $SZ"
  else
    echo "!! $T: pulled $LOC of $REM chunk copies -- a hull fitted on this would be too small" >&2
    FAIL=$((FAIL+1))
  fi
done
say "pull done (failures: $FAIL), total $(du -sh "$DEST" 2>/dev/null | awk '{print $1}')"
echo "    next: src/analyze/chunk_hull.py --gate --tag $TAG"
exit $((FAIL > 0))
