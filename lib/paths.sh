#!/bin/bash
####################################################################################################
# Shared code, sourced or called by the stages and experiment steps. Not run on its own; the step
# that uses it declares the prerequisites.
#
# The paths are defined here, in version control, rather than read from a file at run time.
#
# A path is part of an experiment's identity, so it belongs in version control. Reading one from a
# temporary file is a silent failure waiting to happen: under `set -uo pipefail` without `-e`, a
# failed read prints one line to stderr, leaves the variable empty, and the next step runs against
# the wrong path with no error.
#
# usage:  source "$IMU_REPO/lib/paths.sh"
####################################################################################################

_HF_HUB="${IMU_HF_CACHE}/hub"

# The target model: the TOFU full fine-tune. This is a local snapshot of the published weights,
# pinned to one revision -- a different revision is a different model.
MT="$_HF_HUB/models--open-unlearning--tofu_Llama-3.2-1B-Instruct_full/snapshots/88e31200b97e4c0c04ae0d2f0b591f427046d192"

if [ ! -f "$MT/model.safetensors" ]; then
  echo "!! paths.sh: the target model is not at $MT -> stopping rather than continuing with an empty path" >&2
  return 1 2>/dev/null || exit 1
fi
