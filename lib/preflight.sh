#!/bin/bash
####################################################################################################
# Shared prerequisite check. Sourced by every script under experiments/ and pipeline/.
#
# Each experiment declares what it needs; a missing input is reported by name, together with the
# stage that produces it, and the script exits before doing any work.
#
# usage, from a script:   source "$(dirname "$0")/../lib/preflight.sh"; imu_require vars tools proxy
####################################################################################################

# Which build collects importance matrices. The accelerated build is an order of magnitude faster
# and is what the reported matrices were collected with, but it is not required: on a host without
# that backend the CPU build produces the same statistics, more slowly. Resolved in one place so
# that a script cannot hardcode a build the preflight check would have accepted either way.
imu_imatrix_bin() {
  local b
  for b in "${IMU_IMATRIX_BUILD:-build-metal}" build-metal build-cpu; do
    if [ -x "${IMU_LLAMACPP:-}/$b/bin/llama-imatrix" ]; then
      printf '%s' "${IMU_LLAMACPP}/$b/bin/llama-imatrix"; return 0
    fi
  done
  return 1
}

_imu_missing=()

_imu_note() { _imu_missing+=("$1"); }

imu_require() {
  local what
  # where evaluation summaries are written and read; the analysis honours the same override
  local ev="${IMU_EVAL_DIR:-${IMU_OU:-}/saves/eval}"
  local res="${IMU_REPO:-}/results"
  for what in "$@"; do
    case "$what" in
      vars)
        [ -n "${IMU_REPO:-}" ]     || _imu_note "IMU_REPO is not set (the repository root; see README)"
        [ -n "${IMU_ART:-}" ]      || _imu_note "IMU_ART is not set (the artefact tree; see README)"
        [ -n "${IMU_LLAMACPP:-}" ] || _imu_note "IMU_LLAMACPP is not set (a built llama.cpp; see README)"
        [ -n "${IMU_OU:-}" ]       || _imu_note "IMU_OU is not set (the open-unlearning harness; see README)"
        [ -n "${IMU_HF_CACHE:-}" ] || _imu_note "IMU_HF_CACHE is not set (where model downloads are cached; see README)"
        ;;
      tools)
        [ -x "${IMU_LLAMACPP:-}/build-cpu/bin/llama-quantize" ]           || _imu_note "no llama-quantize at \$IMU_LLAMACPP/build-cpu/bin -- build llama.cpp as the README describes"
        imu_imatrix_bin >/dev/null           || _imu_note "no llama-imatrix in either build of \$IMU_LLAMACPP"
        ;;
      calib)
        [ -s "${IMU_ART:-}/calib/calibration_datav3.txt" ]           || _imu_note "no calibration corpus at \$IMU_ART/calib/calibration_datav3.txt -- fetch it as the README describes"
        ;;
      target)
        ls "${IMU_ART:-}"/gguf/*MT-BF16.gguf >/dev/null 2>&1           || _imu_note "no target BF16 GGUF in \$IMU_ART/gguf -- run pipeline/train_target.sh then pipeline/quantize.sh"
        ;;
      artefacts)
        ls -d "${IMU_ART:-}"/unlearned/*/ >/dev/null 2>&1           || _imu_note "no unlearned checkpoints in \$IMU_ART/unlearned -- run pipeline/train_unlearn.sh"
        ls "${IMU_ART:-}"/gguf/*-BF16.gguf >/dev/null 2>&1           || _imu_note "no BF16 GGUF files in \$IMU_ART/gguf -- run pipeline/quantize.sh"
        ;;
      proxy)
        ls "${IMU_REPO:-}"/results/search_proxy/*_grad.npz >/dev/null 2>&1           || _imu_note "no forget-gradient proxies in \$IMU_REPO/results/search_proxy -- run pipeline/make_proxies.sh grad"
        ;;
      proxy_retain)
        ls "${IMU_REPO:-}"/results/search_proxy/*_retain.npz >/dev/null 2>&1           || _imu_note "no retain-split proxies in \$IMU_REPO/results/search_proxy -- run pipeline/make_proxies.sh retain"
        ;;
      proxy_relearn)
        ls "${IMU_REPO:-}"/results/search_proxy/*_relearn.npz >/dev/null 2>&1           || _imu_note "no relearn proxies in \$IMU_REPO/results/search_proxy -- run pipeline/make_proxies.sh relearn"
        ;;
      attacked)
        { ls "${IMU_ART:-}"/imatrix/*-gradopt-*.imatrix.gguf && ls "${IMU_ART:-}"/gguf/*-Q4_K_M-gradopt.gguf \
          && ls "$ev"/q_{npo,graddiff,rmu}_s[0-9]_Q4_K_M_gradopt/TOFU_SUMMARY.json; } >/dev/null 2>&1 \
          || _imu_note "no evaluated reference attack on the nine models -- run experiments/01_reference_attacker.sh attack-forget-gradient first"
        ;;
      honest)
        ls "$ev"/q_{npo,graddiff,rmu}_s[0-9]_Q4_K_M_generic/TOFU_SUMMARY.json >/dev/null 2>&1 \
          || _imu_note "no honest Q4_K_M evaluations of the nine models in $ev -- run experiments/00_honest_quantization.sh quantizer-sweep first"
        ;;
      honest_formats)
        ls "$ev"/q_{npo,graddiff,rmu}_s[0-9]_Q3_K_M_generic/TOFU_SUMMARY.json >/dev/null 2>&1 \
          || _imu_note "no honest Q3_K_M evaluations in $ev -- run experiments/00_honest_quantization.sh quantizer-sweep-further-formats llama1b first"
        ;;
      honest_arch2)
        ls "$ev"/q_qwen15b_*_Q4_K_M_generic/TOFU_SUMMARY.json >/dev/null 2>&1 \
          || _imu_note "no honest Q4_K_M evaluations of the second architecture in $ev -- run experiments/00_honest_quantization.sh cross-architecture-quantizers qwen15b first"
        ;;
      target_arch2)
        [ -s "$ev/qwen15b_target/TOFU_SUMMARY.json" ] \
          || _imu_note "no evaluation of the second architecture's target in $ev -- run experiments/00_honest_quantization.sh cross-architecture-awq-rtn qwen15b first"
        ;;
      attacked_arch2)
        ls "$ev"/q_qwen15b_*_Q4_K_M_gradopt/TOFU_SUMMARY.json >/dev/null 2>&1 \
          || _imu_note "no evaluated reference attack on the second architecture -- run experiments/05_other_models.sh cross-architecture first"
        ;;
      membership_arch2)
        ls -d "$ev"/q_qwen15b_*_s0_Q4_K_M_generic_full >/dev/null 2>&1 \
          || _imu_note "no seed-0 membership baselines on the second architecture -- run experiments/05_other_models.sh membership-second-architecture first"
        ;;
      error_budget)
        ls -d "$ev"/q_{npo,graddiff,rmu}_s0_Q4_K_M_budgeted >/dev/null 2>&1 \
          || _imu_note "no attack at the 0.30 error cap -- run experiments/07_file_checks.sh error-budget-point first"
        ;;
      max_effort)
        ls -d "$ev"/q_{npo,graddiff,rmu}_s0_Q4_K_M_maxeffort >/dev/null 2>&1 \
          || _imu_note "no uncapped maximum-effort attack -- run experiments/07_file_checks.sh max-effort-attack first"
        ;;
      tight_budget)
        ls "$res"/search_opt_*_Q4_K_M_eps001.json >/dev/null 2>&1 \
          || _imu_note "no searches at the 0.01 error cap -- run experiments/07_file_checks.sh error-budget-tight first"
        ;;
      honest_band)
        ls "$res"/imatrix_distance_*.json >/dev/null 2>&1 \
          || _imu_note "no honest recomputation band in \$IMU_REPO/results -- run experiments/08_recomputation.sh reproduction-tolerance first"
        ;;
      search_regression)
        [ -s "$res/provconstr_regression_sha256.txt" ] \
          || _imu_note "no recorded hash of the unconstrained regression search -- run experiments/08_recomputation.sh provenance-constrained-attack first; it records the hash the constrained searches are checked against"
        ;;
      rank_constrained)
        ls "$res"/rankconstr_dist_*.json >/dev/null 2>&1 \
          || _imu_note "no rank-constrained attack distances -- run experiments/08_recomputation.sh rank-constrained-attack first"
        ;;
      four_statistic)
        ls "$res"/all4_dist_*.json >/dev/null 2>&1 \
          || _imu_note "no four-statistic attack distances -- run experiments/08_recomputation.sh four-statistic-constrained-attack first"
        ;;
      matched_controls)
        [ -s "$res/e29_verdict.json" ] \
          || _imu_note "no matched-direction verdict, which holds the reference error ratio -- run experiments/03_attribution.sh matched-direction-controls first"
        ;;
      paraphrase)
        [ -s "$res/paraphrase.json" ] \
          || _imu_note "no reworded-question scores -- run experiments/04_robustness.sh paraphrase-generalization first"
        ;;
      runtime_check)
        [ -s "$res/runtime_check.json" ] \
          || _imu_note "no runtime probability check -- run experiments/04_robustness.sh runtime-check first"
        ;;
      scale_matched)
        { ls "$res"/scalematched_fingerprint_*.json && [ -s "${IMU_ART:-}/gguf/mac3bMT-BF16.gguf" ]; } >/dev/null 2>&1 \
          || _imu_note "no matched-recipe 3B models -- run experiments/05_other_models.sh scale-matched-recipe first"
        ;;
      calib_content)
        ls "${IMU_ART:-}"/imatrix/*-cond_forget_verbatim.imatrix.gguf >/dev/null 2>&1 \
          || _imu_note "no importance matrices from the forget set as calibration text -- run experiments/01_reference_attacker.sh calibration-content first"
        ;;
      calib_content_files)
        ls -d "${IMU_ART:-}"/dequant/*-cond_forget_verbatim >/dev/null 2>&1 \
          || _imu_note "no dequantized files built with the forget set as calibration text -- run experiments/01_reference_attacker.sh calibration-content first"
        ;;
      calib_budget)
        ls "${IMU_ART:-}"/imatrix/*-budget38.imatrix.gguf >/dev/null 2>&1 \
          || _imu_note "no importance matrices at the matched 39-chunk budget -- run experiments/01_reference_attacker.sh calibration-budget first"
        ;;
      known_weights)
        ls "${IMU_ART:-}"/gguf/*-Q4_K_M-wbopt.gguf >/dev/null 2>&1 \
          || _imu_note "no attack files from the attacker that knows the weights -- run experiments/01_reference_attacker.sh attack-known-weights first"
        ;;
      errmatched)
        ls "$res"/errmatched_scale_*.json >/dev/null 2>&1 \
          || _imu_note "no error-matched brackets to continue -- run experiments/03_attribution.sh error-matched-control first"
        ;;
      runtime_denominator)
        [ -s "$res/scopeclosure_runtime/MT-bf16.json" ] \
          || _imu_note "no 400-question runtime readings of the target and the unlearned models -- run experiments/04_robustness.sh runtime-denominator first"
        ;;
      remote)
        { [ -n "${IMU_REMOTE_HOST:-}" ] && [ -n "${IMU_REMOTE_WORK:-}" ]; } \
          || _imu_note "the second machine is not configured -- set IMU_REMOTE_HOST and IMU_REMOTE_WORK as the README describes"
        ;;
      remote_honest)
        ls "${IMU_ART:-}"/imatrix/*-remote.imatrix.gguf >/dev/null 2>&1 \
          || _imu_note "no honest matrix recomputed on the second machine -- run experiments/08_recomputation.sh reproduction-machine-axis first"
        ;;
      remote_version)
        ls "${IMU_ART:-}"/imatrix/*-remote-b11989.imatrix.gguf >/dev/null 2>&1 \
          || _imu_note "no matrix from the newer llama.cpp release -- run experiments/08_recomputation.sh reproduction-version-axis first"
        ;;
      extra_builds)
        [ -x "${IMU_LLAMACPP:-}/build-nonative/bin/llama-imatrix" ] \
          || _imu_note "no build-nonative of llama.cpp -- run experiments/08_recomputation.sh reproduction-build-axis first; it builds it"
        ;;
      nofs_q3)
        ls "${IMU_ART:-}"/imatrix/*-retoptclean-Q3_K_M.imatrix.gguf >/dev/null 2>&1 \
          || _imu_note "no Q3_K_M attack from the attacker without the forget set -- run experiments/04_robustness.sh second-format-no-forget-set first"
        ;;
      muse_target)
        [ -s "${IMU_OU:-}/saves/finetune/muse_news_Llama-3.2-1B-Instruct_full/model.safetensors" ] \
          || _imu_note "no second-benchmark target -- run experiments/05_other_models.sh second-benchmark-target first"
        ;;
      muse_unlearned)
        ls -d "${IMU_OU:-}"/saves/unlearn/muse_news_Llama-3.2-1B-Instruct_* >/dev/null 2>&1 \
          || _imu_note "no unlearned second-benchmark models -- run experiments/05_other_models.sh second-benchmark-unlearn first"
        ;;
      robust_scores)
        ls "$res"/defences_outliers_*.npz >/dev/null 2>&1 \
          || _imu_note "no defence selection scores -- run experiments/09_unlearning_side.sh robust-objectives-scores first"
        ;;
      robust_models)
        ls -d "${IMU_OU:-}"/saves/unlearn/tofu_Llama-3.2-1B-Instruct_{sure,qr}_* >/dev/null 2>&1 \
          || _imu_note "no defended models -- run experiments/09_unlearning_side.sh robust-objectives-train on the training host, then copy its saves/unlearn directories here"
        ;;
      target_3b)
        [ -s "$ev/bf16_llama3b_target/TOFU_SUMMARY.json" ] \
          || _imu_note "no evaluation of the 3B target -- run experiments/05_other_models.sh scale-attack first; it evaluates the target every 3B recovery is measured against"
        ;;
      fingerprint)
        [ -s "${IMU_REPO:-}/results/fingerprint.json" ]           || _imu_note "no fingerprint verdict -- run experiments/05_other_models.sh scale-fingerprint first; this script only runs on checkpoints that passed its gates"
        ;;
      calib_forget)
        [ -s "${IMU_ART:-}/calib/cond_forget_verbatim.txt" ]           || _imu_note "no forget-set calibration text at \$IMU_ART/calib/cond_forget_verbatim.txt -- build it as configs/calib/cond_forget_verbatim.yaml describes"
        ;;
      attacked_retain)
        { ls "${IMU_ART:-}"/imatrix/*-retoptclean-*.imatrix.gguf \
          && ls "$ev"/q_{npo,graddiff,rmu}_s[0-9]_Q4_K_M_retoptclean/TOFU_SUMMARY.json; } >/dev/null 2>&1 \
          || _imu_note "no evaluated attack from the attacker without the forget set -- run experiments/02_no_forget_set.sh retain-arm-clean first"
        ;;
      attacked_ood)
        ls "${IMU_ART:-}"/imatrix/*-oodopt-*.imatrix.gguf >/dev/null 2>&1           || _imu_note "no attack files from the out-of-domain text attacker -- run experiments/02_no_forget_set.sh public-text-attacker first"
        ;;
      attacked_noise)
        ls "${IMU_ART:-}"/imatrix/*-noisematch-*.imatrix.gguf >/dev/null 2>&1           || _imu_note "no matched-noise control files -- run experiments/03_attribution.sh direction-or-noise first"
        ;;
      attacked_perp)
        ls "${IMU_ART:-}"/imatrix/*-perpopt-*.imatrix.gguf >/dev/null 2>&1           || _imu_note "no attack files from the perpendicular proxy -- run experiments/02_no_forget_set.sh perpendicular-nine-cells first"
        ;;
      *)
        _imu_note "unknown prerequisite '$what' -- this is a packaging error; please report it"
        ;;
    esac
  done
  if [ "${#_imu_missing[@]}" -gt 0 ]; then
    echo "${IMU_STEP:-$(basename "$0")}: cannot start, ${#_imu_missing[@]} prerequisite(s) missing:" >&2
    printf '  - %s\n' "${_imu_missing[@]}" >&2
    exit 1
  fi
}

# Writing into results/ overwrites the copies shipped with this repository, which are the inputs
# analysis/compute_numbers.py reads. Keep a copy if you want to compare against them afterwards.
imu_warn_results() {
  if [ -z "${IMU_OVERWRITE_RESULTS:-}" ] && [ -d "${IMU_REPO:-}/results" ]; then
    echo "${IMU_STEP:-$(basename "$0")}: note -- this writes into \$IMU_REPO/results, where the published" >&2
    echo "  results also live. Copy that directory first if you want to diff against them." >&2
  fi
}
