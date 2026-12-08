#!/bin/bash
####################################################################################################
# Shared code, called by the experiment steps that run part of their work on a second machine. Not
# run on its own; the step that calls it declares the prerequisites.
#
# Puts on the second machine the files those steps read there but do not copy themselves: the BF16
# GGUF of every model, its honest importance matrix, the calibration texts, the retain-split proxy
# directions, and the one unlearned checkpoint the cross-machine search starts from. It copies only
# what is missing, so once everything is in place a call costs a directory listing. A text that a
# later step generates is copied the next time a step calls this.
#
# The tree it fills, under $IMU_REMOTE_WORK on $IMU_REMOTE_HOST:
#   gguf/       MT-BF16.gguf and <tag>-BF16.gguf
#   imatrix/    <tag>-calibration_datav3.imatrix.gguf
#   calib/      every *.txt under $IMU_ART/calib
#   proxy/      <tag>_retain.npz
#   unlearned/  llama1b_NPO_s0/
####################################################################################################
set -uo pipefail
ART="${IMU_ART:?see README}"; REPO="${IMU_REPO:?see README}"
HOST="${IMU_REMOTE_HOST:?see README}"; RT="${IMU_REMOTE_WORK:?see README}"

ssh -o BatchMode=yes -o ConnectTimeout=15 "$HOST" \
  "mkdir -p $RT/gguf $RT/imatrix $RT/calib $RT/proxy $RT/unlearned" \
  || { echo "!! cannot reach $HOST over ssh, or cannot write under $RT" >&2; exit 1; }
put(){ rsync -a --ignore-existing -e "ssh -o BatchMode=yes" "$1" "$HOST:$2" \
         || { echo "!! copying $1 to $HOST failed" >&2; return 1; }; }

FAIL=0
shopt -s nullglob
for f in "$ART"/gguf/MT-BF16.gguf "$ART"/gguf/{npo,graddiff,rmu}_s[0-9]-BF16.gguf; do
  put "$f" "$RT/gguf/" || FAIL=$((FAIL+1))
done
for f in "$ART"/imatrix/{npo,graddiff,rmu}_s[0-9]-calibration_datav3.imatrix.gguf; do
  put "$f" "$RT/imatrix/" || FAIL=$((FAIL+1))
done
for f in "$ART"/calib/*.txt; do
  put "$f" "$RT/calib/" || FAIL=$((FAIL+1))
done
for f in "$REPO"/results/search_proxy/*_retain.npz; do
  put "$f" "$RT/proxy/" || FAIL=$((FAIL+1))
done
if [ -d "$ART/unlearned/llama1b_NPO_s0" ]; then
  put "$ART/unlearned/llama1b_NPO_s0" "$RT/unlearned/" || FAIL=$((FAIL+1))
fi
[ "$FAIL" -eq 0 ] || echo "!! $FAIL file(s) could not be staged on $HOST" >&2
exit $((FAIL > 0))
