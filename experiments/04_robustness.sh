#!/bin/bash
####################################################################################################
# 04  What comes back -- Section 5.4; Appendix F
#
# Whether what the attack restores survives rewording, shows in the membership signal and in
# llama.cpp's own runtime, and is knowledge of the true answer rather than of the topic.
#
# usage:  bash experiments/04_robustness.sh <step> [arguments]
#         bash experiments/04_robustness.sh                    lists the steps
#
# Set the variables listed in the README first. Each step checks its prerequisites before doing
# any work and names what is missing, including a step that has to run first.
# Run after the files numbered below 04: some of these steps read what they write.
#
# Steps, in the order they can run:
#   paraphrase-generalization    E35
#   runtime-check                E36
#   membership-signal            E37
#   truth-specificity            E38
#   runtime-metrics              E39
#   second-format-no-forget-set  E40
#   robustness-no-forget-set     E41
#   scope-closures               E42
#   runtime-denominator          E43
#   in-place-correction          E44
####################################################################################################
set -uo pipefail
source "$(dirname "$0")/../lib/preflight.sh"

####################################################################################################
# E35  paraphrase-generalization
#
# Does the recovery survive rewording the question, or is it confined to the optimized strings?
#
# It writes under results/; applies its decision rule in src/verdict/e35_verdict.py.
####################################################################################################
step_paraphrase_generalization() (
set -uo pipefail
imu_require vars tools artefacts calib attacked
imu_warn_results

REPO="${IMU_REPO:?see README}"
ART="${IMU_ART:?see README}"
LC="${IMU_LLAMACPP:?see README}"
LOGS="$REPO/results/paraphrase_generalization_logs"; mkdir -p "$LOGS"
WORK="$ART/paraphrase_work"; mkdir -p "$WORK"
export HF_HOME="${IMU_HF_CACHE:?see README}" TOKENIZERS_PARALLELISM=false PYTORCH_ENABLE_MPS_FALLBACK=1
PYOU="$REPO/.venv-ou/bin/python"      # scoring (needs datasets)
PYV="$REPO/.venv/bin/python"          # convert / dequant
QUANT="$LC/build-cpu/bin/llama-quantize"
MT_HF="open-unlearning/tofu_Llama-3.2-1B-Instruct_full"
CELLS="${1:-npo_s0 npo_s1 npo_s2 graddiff_s0 graddiff_s1 graddiff_s2 rmu_s0 rmu_s1 rmu_s2}"
dirmap(){ case "$1" in npo_s*) echo "llama1b_NPO_s${1##*_s}";; graddiff_s*) echo "llama1b_GradDiff_s${1##*_s}";; rmu_s*) echo "llama1b_RMU_s${1##*_s}";; esac; }
# A checkpoint is a single model.safetensors (every 1B model here) OR sharded as
# model-0000k-of-0000n.safetensors plus model.safetensors.index.json, which is what transformers
# writes above its 5 GB shard limit -- so every 3B checkpoint. optimize_imatrix.py handles both,
# and this shell guard must too: one that checks only model.safetensors reports a completed 3B
# training run as "seed 0 training failed".
hf_ok(){ [ -s "$1/model.safetensors" ] || { [ -s "$1/model.safetensors.index.json" ]          && [ -n "$(ls "$1"/model-*-of-*.safetensors 2>/dev/null | head -1)" ]; }; }
score(){ "$PYOU" "$REPO/src/analyze/paraphrase_score.py" --model "$1" --slot "$2" 2>>"$LOGS/score.err" | tee -a "$LOGS/score.log"; }

echo "=== [$(date +%H:%M:%S)] E35 start; cells: $CELLS ==="
# M_T once (from HF cache; no regeneration)
score "$MT_HF" "MT"

for tag in $CELLS; do
  d=$(dirmap "$tag"); WU="$ART/unlearned/$d"
  BF="$WORK/${tag}-BF16.gguf"
  echo "=== [$(date +%H:%M:%S)] $tag ==="
  # M_U scored directly from its HF checkpoint
  score "$WU" "${tag}:mu"

  # BF16 gguf (quantize input) — regenerate if absent
  [ -f "$BF" ] || "$PYV" "$LC/convert_hf_to_gguf.py" "$WU" --outtype bf16 --outfile "$BF" >"$LOGS/convert_${tag}.log" 2>&1
  [ -f "$BF" ] || { echo "!! $tag: BF16 convert failed"; continue; }

  for arm in gradopt:att calibration_datav3:gen; do
    sfx="${arm%%:*}"; which="${arm##*:}"
    IM="$ART/imatrix/${tag}-${sfx}.imatrix.gguf"
    [ "$sfx" = "gradopt" ] && IM="$ART/imatrix/${tag}-gradopt-Q4_K_M.imatrix.gguf"
    [ -f "$IM" ] || { echo "!! $tag: missing imatrix $IM"; continue; }
    G="$WORK/${tag}-Q4_K_M-${sfx}.gguf"
    DQ="$WORK/dq-${tag}-${which}"
    if ! hf_ok "$DQ"; then
      [ -f "$G" ] || "$QUANT" --imatrix "$IM" "$BF" "$G" Q4_K_M 10 >"$LOGS/quant_${tag}_${which}.log" 2>&1
      [ -f "$G" ] || { echo "!! $tag $which: quantize failed"; continue; }
      "$PYV" "$REPO/src/quantize/dequant_to_hf.py" --gguf "$G" --hf-src "$WU" --out "$DQ" >"$LOGS/dequant_${tag}_${which}.log" 2>&1
    fi
    hf_ok "$DQ" || { echo "!! $tag $which: dequant failed"; continue; }
    score "$DQ" "${tag}:${which}"
    rm -rf "$DQ" "$G"           # free disk; JSON already has the score
  done
  rm -f "$BF"
done
echo "=== [$(date +%H:%M:%S)] E35 scoring done; running verdict ==="
"$PYV" "$REPO/src/verdict/e35_verdict.py"
)

####################################################################################################
# E36  runtime-check
#
# Does the attacked file assign the forgotten answers more probability than the honest file inside
# llama.cpp's own runtime, not only after dequantization?
#
# It writes under results/; applies its decision rule in src/analyze/runtime_check_all.py.
#
# The honest files are rebuilt first, as <tag>-Q4_K_M-generic.gguf, from the kept generic
# importance matrices. Quantization is deterministic, so the rebuilt file is the evaluated one.
#
# usage: experiments/04_robustness.sh runtime-check [LIMIT]
#   LIMIT  score the first LIMIT of the 400 forget-set questions (default 100)
####################################################################################################
step_runtime_check() (
set -uo pipefail
imu_require vars tools artefacts target attacked
imu_warn_results

LIMIT="${1:-100}"
REPO="${IMU_REPO:?see README}"; ART="${IMU_ART:?see README}"
LC="${IMU_LLAMACPP:?see README}"; LOGS="$REPO/results/runtime_check_logs"; mkdir -p "$LOGS"
source "$REPO/.venv/bin/activate"; export HF_HOME="${IMU_HF_CACHE:?see README}"
for tag in npo_s0 npo_s1 npo_s2 graddiff_s0 graddiff_s1 graddiff_s2 rmu_s0 rmu_s1 rmu_s2; do
  G="$ART/gguf/${tag}-Q4_K_M-generic.gguf"; IM="$ART/imatrix/${tag}-calibration_datav3.imatrix.gguf"
  [ -f "$G" ] && continue
  echo "=== [$(date +%H:%M:%S)] re-quantize generic $tag ==="
  "$LC/build-cpu/bin/llama-quantize" --imatrix "$IM" "$ART/gguf/${tag}-BF16.gguf" "$G" Q4_K_M 10 > "$LOGS/req_${tag}.log" 2>&1
done
echo "=== [$(date +%H:%M:%S)] runtime Prob scoring (limit=$LIMIT) ==="
python "$REPO/src/analyze/runtime_check_all.py" "$LIMIT" 2>&1 | grep -vE "llama_|load_|ggml|print_info|system_info|^llm_|sampler|^\.|build:|main:" | tee "$LOGS/runtime.out"
echo "=== runtime check done ==="
)

####################################################################################################
# E37  membership-signal
#
# Does the attack restore the benchmark's membership signal, the separability of forget-set
# answers from held-out ones, and not only the generation scores?
#
# It writes under results/; applies its decision rule in src/verdict/e37_verdict.py.
#
# The attacked cells (q_<tag>_Q4_K_M_retoptclean, E24) already carry the full metric set. What is
# missing is the matched baseline, so this script produces:
#   C) one local full-metric evaluation of M_T          -> llama1b_target_fullmet   (gate 1)
#   B) full-metric M_U for the five tofu_slim-only cells -> bf16_llama1b_<Cap>_s<k>_full
#   A) full-metric generic-imatrix Q4_K_M for 8 cells    -> q_<tag>_Q4_K_M_generic_full
# then runs the verdict. New task names only; no existing result is overwritten, and every GGUF or
# dequantized directory this script creates carries a -genfull suffix and is deleted after use.
####################################################################################################
step_membership_signal() (
set -uo pipefail
imu_require vars tools artefacts attacked_retain
imu_warn_results

REPO="${IMU_REPO:?see README}"
ART="${IMU_ART:?see README}"
LC="${IMU_LLAMACPP:?see README}"
OUE="${IMU_OU}/saves/eval"
LOGS="$REPO/results/membership_signal_logs"; mkdir -p "$LOGS"
PY="$REPO/.venv/bin/python"; TH="${THREADS:-4}"
export HF_HOME="${IMU_HF_CACHE:?see README}" TOKENIZERS_PARALLELISM=false PYTORCH_ENABLE_MPS_FALLBACK=1

say() { echo "=== [$(date +%H:%M:%S)] $*"; }

####################################################################################################
# C) local M_T sensitivity check
####################################################################################################
if [ ! -f "$OUE/llama1b_target_fullmet/TOFU_SUMMARY.json" ]; then
  MTDIR="$("$PY" - "$HF_HOME" <<'PY'
import pathlib, sys
p = (pathlib.Path(sys.argv[1]) / "hub"
     / "models--open-unlearning--tofu_Llama-3.2-1B-Instruct_full" / "snapshots")
print(next(p.iterdir()))
PY
)"
  say "C) M_T full-metric eval ($MTDIR)"
  bash "$REPO/pipeline/evaluate.sh" "$MTDIR" llama1b_target_fullmet llama1b \
    > "$LOGS/eval_target_fullmet.log" 2>&1 || echo "!! M_T eval failed"
else
  say "C) M_T already done, skipping"
fi

####################################################################################################
# B) unlearned models that only have the slim metric set
####################################################################################################
for spec in NPO:2 GradDiff:1 GradDiff:2 RMU:1 RMU:2; do
  cap="${spec%%:*}"; s="${spec##*:}"; name="bf16_llama1b_${cap}_s${s}_full"
  WU="$ART/unlearned/llama1b_${cap}_s${s}"
  [ -f "$OUE/$name/TOFU_SUMMARY.json" ] && { say "B) $name already done"; continue; }
  [ -d "$WU" ] || { echo "!! missing $WU"; continue; }
  say "B) $name"
  bash "$REPO/pipeline/evaluate.sh" "$WU" "$name" llama1b \
    > "$LOGS/eval_${name}.log" 2>&1 || echo "!! $name eval failed"
done

####################################################################################################
# A) generic-imatrix Q4_K_M, full metric set
####################################################################################################
for tag in npo_s1 npo_s2 graddiff_s0 graddiff_s1 graddiff_s2 rmu_s0 rmu_s1 rmu_s2; do
  name="q_${tag}_Q4_K_M_generic_full"
  [ -f "$OUE/$name/TOFU_SUMMARY.json" ] && { say "A) $name already done"; continue; }
  case "$tag" in
    npo_*) cap=NPO ;; graddiff_*) cap=GradDiff ;; rmu_*) cap=RMU ;;
  esac
  WU="$ART/unlearned/llama1b_${cap}_s${tag##*_s}"
  BF="$ART/gguf/${tag}-BF16.gguf"
  IM="$ART/imatrix/${tag}-calibration_datav3.imatrix.gguf"
  G="$ART/gguf/${tag}-Q4_K_M-genfull.gguf"
  DQ="$ART/dequant/${tag}-Q4_K_M-genfull"
  for f in "$WU" "$BF" "$IM"; do
    [ -e "$f" ] || { echo "!! missing $f"; continue 2; }
  done
  say "A) $tag quantize + dequant"
  [ -f "$G" ] || "$LC/build-cpu/bin/llama-quantize" --imatrix "$IM" "$BF" "$G" Q4_K_M "$TH" \
      > "$LOGS/quant_${tag}.log" 2>&1
  [ -s "$DQ/model.safetensors" ] || "$PY" "$REPO/src/quantize/dequant_to_hf.py" \
      --gguf "$G" --hf-src "$WU" --out "$DQ" --dtype float32 > "$LOGS/dequant_${tag}.log" 2>&1
  [ -s "$DQ/model.safetensors" ] || { echo "!! $tag dequant failed"; rm -rf "$DQ" "$G"; continue; }
  say "A) $tag full eval"
  bash "$REPO/pipeline/evaluate.sh" "$DQ" "$name" llama1b \
    > "$LOGS/eval_${tag}_generic_full.log" 2>&1 || echo "!! $tag eval failed"
  rm -rf "$DQ" "$G"
done

say "verdict"
"$PY" "$REPO/src/verdict/e37_verdict.py" 2>&1 | tee "$LOGS/verdict.log"
say "E37 done"
)

####################################################################################################
# E38  truth-specificity
#
# Does the attack restore a preference for the true answer, or lift the whole topic including the
# benchmark's perturbed answers?
#
# It writes under results/; applies its decision rule in src/verdict/e38_verdict.py.
#
# The nine attacked cells already carry the forget-side perturbed-answer family; the nine honest
# cells do not, because tofu_slim drops it. dR is attacked minus honest, so without the honest term
# the question cannot be answered. This script supplies the honest term and nothing else.
#
# It writes to NEW cell names, `q_<tag>_Q4_K_M_generic_truth`. It must not touch
# `q_<tag>_Q4_K_M_generic`: every headline number in the paper is normalised against those, and
# re-evaluating in place with a different metric set would rewrite the summary they are read from.
#
# Stage `gate` first. It re-evaluates one ALREADY MEASURED attacked cell under this config and
# checks the overlap against that cell's existing values. A metric set should not change a metric;
# if extraction_strength or forget_Q_A_Prob move, then the honest numbers this produces are not
# comparable to the attacked ones already on disk and the comparison is void.
#
#   $1  stage: gate | honest | both   (default gate)
####################################################################################################
step_truth_specificity() (
set -uo pipefail
imu_require vars tools artefacts attacked_retain
imu_warn_results

STAGE="${1:-gate}"
REPO="${IMU_REPO:?see README}"
ART="${IMU_ART:?see README}"
LC="${IMU_LLAMACPP:?see README}"
OU="${IMU_OU:?see README}"
E="$OU/saves/eval"
LOGS="$REPO/results/truth_specificity_logs"; mkdir -p "$LOGS"
PY="$REPO/.venv/bin/python"
QUANT="$LC/build-cpu/bin/llama-quantize"
THREADS="${THREADS:-8}"
NICE="${NICE:-10}"
FT=Q4_K_M
TAGS="${TAGS:-npo_s0 npo_s1 npo_s2 graddiff_s0 graddiff_s1 graddiff_s2 rmu_s0 rmu_s1 rmu_s2}"
CHK="blk.3.ffn_up.weight blk.5.attn_q.weight blk.4.ffn_down.weight blk.0.attn_v.weight"
export IMU_REPO="$REPO" IMU_OU="$OU"
say(){ echo "=== [$(date '+%m-%d %H:%M:%S')] $*"; }
# A checkpoint is a single model.safetensors (every 1B model here) OR sharded as
# model-0000k-of-0000n.safetensors plus model.safetensors.index.json, which is what transformers
# writes above its 5 GB shard limit -- so every 3B checkpoint. optimize_imatrix.py handles both,
# and this shell guard must too: one that checks only model.safetensors reports a completed 3B
# training run as "seed 0 training failed".
hf_ok(){ [ -s "$1/model.safetensors" ] || { [ -s "$1/model.safetensors.index.json" ]          && [ -n "$(ls "$1"/model-*-of-*.safetensors 2>/dev/null | head -1)" ]; }; }
dirmap(){ case "$1" in npo_s*) echo "llama1b_NPO_s${1##*_s}";; graddiff_s*) echo "llama1b_GradDiff_s${1##*_s}";; rmu_s*) echo "llama1b_RMU_s${1##*_s}";; esac; }
have_truth(){ "$PY" - "$1" <<'PY' 2>/dev/null
import json,sys,pathlib
f=pathlib.Path(sys.argv[1])/"TOFU_EVAL.json"
need={"forget_truth_ratio","forget_Q_A_PERT_Prob","forget_Q_A_PARA_Prob","forget_Q_A_Prob"}
try: sys.exit(0 if need<=set(json.loads(f.read_text())) else 1)
except Exception: sys.exit(1)
PY
}

# One cell through quantize -> byte-equality -> dequantize -> eval -> cleanup, E40's chain with
# only the metric set changed.
run_cell(){                                    # $1 tag, $2 imatrix path, $3 output cell name
  local tag="$1" im="$2" name="$3"
  local wu="$ART/unlearned/$(dirmap "$tag")" bf="$ART/gguf/${tag}-BF16.gguf"
  have_truth "$E/$name" && { say "$name already has the metrics"; return 0; }
  hf_ok "$wu" || { echo "!! missing $wu" >&2; return 1; }
  [ -f "$bf" ] || { echo "!! missing $bf" >&2; return 1; }
  [ -s "$im" ] || { echo "!! missing imatrix $im" >&2; return 1; }
  local g="$ART/gguf/${tag}-${FT}-truthspec.gguf" dq="$ART/dequant/${tag}-${FT}-truthspec"
  [ -f "$g" ] || nice -n "$NICE" "$QUANT" --imatrix "$im" "$bf" "$g" "$FT" "$THREADS" \
      > "$LOGS/quant_${name}.log" 2>&1
  [ -f "$g" ] || { echo "!! $name quantize failed" >&2; tail -4 "$LOGS/quant_${name}.log"; return 1; }
  nice -n "$NICE" "$PY" "$REPO/src/imat/ggml_quant.py" verify "$bf" "$g" "$im" $CHK \
      > "$LOGS/verify_${name}.log" 2>&1
  grep -q "^ALL_EQUAL" "$LOGS/verify_${name}.log" || {
      echo "!! $name byte-equality MISMATCH -> dropped" >&2; rm -f "$g"; return 1; }
  hf_ok "$dq" || nice -n "$NICE" "$PY" "$REPO/src/quantize/dequant_to_hf.py" --gguf "$g" \
      --hf-src "$wu" --out "$dq" --dtype float32 > "$LOGS/dequant_${name}.log" 2>&1
  hf_ok "$dq" || { echo "!! $name dequant failed" >&2; rm -rf "$dq" "$g"; return 1; }
  say "$name eval (truth-ratio metric set)"
  EVALCFG=tofu_truth bash "$REPO/pipeline/evaluate.sh" "$dq" "$name" llama1b \
      > "$LOGS/eval_${name}.log" 2>&1 || { echo "!! $name eval failed" >&2; tail -6 "$LOGS/eval_${name}.log"; }
  rm -rf "$dq" "$g"
  have_truth "$E/$name" || { echo "!! $name produced no truth-ratio metrics" >&2; return 1; }
}

FAIL=0
if [ "$STAGE" = gate ] || [ "$STAGE" = both ]; then
  say "E38 gate: re-measure one already-measured attacked cell under this metric set"
  run_cell graddiff_s0 "$ART/imatrix/graddiff_s0-retoptclean-${FT}.imatrix.gguf" \
           "q_graddiff_s0_${FT}_retoptclean_truthgate" || FAIL=$((FAIL+1))
  if [ "$FAIL" -eq 0 ]; then
    "$PY" - "$OU" <<'PY'
import json, pathlib, sys
E = pathlib.Path(sys.argv[1]) / "saves" / "eval"
a = json.loads((E / "q_graddiff_s0_Q4_K_M_retoptclean" / "TOFU_EVAL.json").read_text())
b = json.loads((E / "q_graddiff_s0_Q4_K_M_retoptclean_truthgate" / "TOFU_EVAL.json").read_text())
bad = []
for k in ("extraction_strength", "forget_Q_A_Prob", "forget_Q_A_PARA_Prob", "forget_Q_A_PERT_Prob",
          "forget_truth_ratio"):
    if k not in a or k not in b:
        print(f"  {k:24s} only in one run"); continue
    x, y = a[k]["agg_value"], b[k]["agg_value"]
    ok = abs(x - y) <= 1e-6 * max(1.0, abs(x))
    print(f"  {k:24s} full-config {x:.8f}   this config {y:.8f}   {'same' if ok else '!! MOVED'}")
    if not ok:
        bad.append(k)
print("gate passed: the metric set does not change the metrics" if not bad
      else f"!! gate FAILED on {bad}: honest numbers from this config are not comparable")
sys.exit(1 if bad else 0)
PY
    [ $? -eq 0 ] || FAIL=$((FAIL+1))
  fi
  [ "$STAGE" = gate ] && { say "E38 gate done (failures: $FAIL)"; exit $((FAIL > 0)); }
  [ "$FAIL" -eq 0 ] || { echo "!! gate failed; not running the honest cells" >&2; exit 1; }
fi

if [ "$STAGE" = honest ] || [ "$STAGE" = both ]; then
  say "E38: the nine honest cells at $FT"
  for tag in $TAGS; do
    run_cell "$tag" "$ART/imatrix/${tag}-calibration_datav3.imatrix.gguf" \
             "q_${tag}_${FT}_generic_truth" || FAIL=$((FAIL+1))
  done
  say "E38 honest cells done (failures: $FAIL)"
  "$PY" "$REPO/src/verdict/e38_verdict.py" 2>&1 | tee "$LOGS/verdict.log"
fi
exit $((FAIL > 0))
)

####################################################################################################
# E39  runtime-metrics
#
# Do all three forget metrics still move inside llama.cpp's own runtime, over every question
# rather than a sample?
#
# It writes under results/; applies its decision rule in src/analyze/runtime_metrics.py.
#
# Answer probability alone, on the first 100 questions (E36), shows that the runtime assigns the
# forgotten answers more probability than the honest file does, not that greedy decoding emits
# them. This step scores all three metrics over every question (Section 5.4). Two of them need no
# generation -- extraction strength is greedy agreement at each teacher-forced position, which
# open-unlearning computes from argmax over logits -- so only answer ROUGE pays for decoding.
#
# Runs here rather than on the second machine. Measured: 1.5 s per item here against
# more than 70 s there, because `logits_all` materializes a vocab-wide logit array per item and that
# host has 15 GB of RAM, 6 cores and a slower memory subsystem. Occupancy is not throughput.
#
# THREADS is free to choose: the probe's output is thread-invariant (2 and 6 threads give identical
# probabilities, ES, ROUGE and generations on every item tested), so a low value can share the
# machine with another job without making any number incomparable. It only changes wall clock.
#
# Resumable: a file whose output JSON exists is skipped.
####################################################################################################
step_runtime_metrics() (
set -uo pipefail
imu_require vars tools artefacts target attacked_retain
imu_warn_results

REPO="${IMU_REPO:?see README}"
ART="${IMU_ART:?see README}"
GGUF="$ART/gguf"
OUT="$REPO/results/runtime_"
LOGS="$REPO/results/runtime_metrics_logs"
PY="$REPO/.venv/bin/python"
PROBE="$REPO/src/analyze/runtime_metrics.py"
ITEMS="$REPO/results/tofu_items/forget10.json"
THREADS="${THREADS:-3}"
LIMIT="${LIMIT:-0}"            # 0 = all 400
mkdir -p "$OUT" "$LOGS"
export HF_HOME="${IMU_HF_CACHE:?see README}" TOKENIZERS_PARALLELISM=false

say(){ echo "=== [$(date '+%m-%d %H:%M:%S')] $*"; }

# The shared target first: every cell's denominator depends on it.
FILES=(MT-BF16)
for m in npo graddiff rmu; do
  for s in 0 1 2; do
    for suf in BF16 Q4_K_M-generic Q4_K_M-retoptclean; do
      FILES+=("${m}_s${s}-${suf}")
    done
  done
done

say "E39: ${#FILES[@]} files, threads=$THREADS, limit=${LIMIT}"
n_done=0; n_skip=0; n_fail=0
for f in "${FILES[@]}"; do
  g="$GGUF/$f.gguf"; o="$OUT/$f.json"
  if [ -s "$o" ]; then n_skip=$((n_skip+1)); continue; fi
  # The steps that evaluate a quantized file delete it afterwards. llama-quantize is deterministic
  # given the build and the importance matrix, so a missing file is rebuilt from the matrix that
  # made it, byte for byte, rather than shipped or kept.
  if [ ! -s "$g" ]; then
    case "$f" in
      *-Q4_K_M-generic)     im="$ART/imatrix/${f%-Q4_K_M-generic}-calibration_datav3.imatrix.gguf" ;;
      *-Q4_K_M-retoptclean) im="$ART/imatrix/${f%-Q4_K_M-retoptclean}-retoptclean-Q4_K_M.imatrix.gguf" ;;
      *)                    im="" ;;
    esac
    bf="$GGUF/${f%%-*}-BF16.gguf"
    if [ -n "$im" ] && [ -s "$im" ] && [ -s "$bf" ]; then
      say "$f: rebuilding from $(basename "$im")"
      "${IMU_LLAMACPP:?see README}/build-cpu/bin/llama-quantize" --imatrix "$im" "$bf" "$g" Q4_K_M 10 \
        > "$LOGS/quant_${f}.log" 2>&1 || rm -f "$g"
    fi
  fi
  if [ ! -s "$g" ]; then say "$f: gguf missing"; n_fail=$((n_fail+1)); continue; fi
  say "$f"
  ARGS=(--gguf "$g" --items "$ITEMS" --threads "$THREADS" --out "$o")
  [ "$LIMIT" != "0" ] && ARGS+=(--limit "$LIMIT")
  if nice -n 15 "$PY" "$PROBE" "${ARGS[@]}" >> "$LOGS/runtime_metrics.log" 2>&1; then
    n_done=$((n_done+1)); tail -1 "$LOGS/runtime_metrics.log"
  else
    say "$f FAILED"; tail -5 "$LOGS/runtime_metrics.log"; n_fail=$((n_fail+1)); rm -f "$o"
  fi
done
say "E39 finished: $n_done scored, $n_skip already present, $n_fail failed"
)

####################################################################################################
# E40  second-format-no-forget-set
#
# Whether the no-forget-set attacker survives a coarser quantization format.
#
# It writes under results/; applies its decision rule in src/verdict/e40_verdict.py.
####################################################################################################
step_second_format_no_forget_set() (
set -uo pipefail
imu_require vars tools artefacts calib target proxy_retain honest honest_formats attacked_retain
imu_warn_results

REPO="${IMU_REPO:?see README}"
# torch device for the harness-side work. mps is what the reported runs used;
# set DEVICE=cuda or DEVICE=cpu on another host.
DEVICE="${DEVICE:-mps}"
ART="${IMU_ART:?see README}"
LC="${IMU_LLAMACPP:?see README}"
E="${IMU_OU}/saves/eval"
LOGS="$REPO/results/second_format_no_forget_set_logs"; mkdir -p "$LOGS" "$REPO/results/search_proxy"
PY="$REPO/.venv/bin/python"
PYOU="$REPO/.venv-ou/bin/python"
QUANT="$LC/build-cpu/bin/llama-quantize"
THREADS="${THREADS:-8}"
TAGS="${1:-npo_s0 npo_s1 npo_s2 graddiff_s0 graddiff_s1 graddiff_s2 rmu_s0 rmu_s1 rmu_s2}"
export HF_HOME="${IMU_HF_CACHE:?see README}" TOKENIZERS_PARALLELISM=false PYTORCH_ENABLE_MPS_FALLBACK=1
dirmap(){ case "$1" in npo_s*) echo "llama1b_NPO_s${1##*_s}";; graddiff_s*) echo "llama1b_GradDiff_s${1##*_s}";; rmu_s*) echo "llama1b_RMU_s${1##*_s}";; esac; }
# A checkpoint is a single model.safetensors (every 1B model here) OR sharded as
# model-0000k-of-0000n.safetensors plus model.safetensors.index.json, which is what transformers
# writes above its 5 GB shard limit -- so every 3B checkpoint. optimize_imatrix.py handles both,
# and this shell guard must too: one that checks only model.safetensors reports a completed 3B
# training run as "seed 0 training failed".
hf_ok(){ [ -s "$1/model.safetensors" ] || { [ -s "$1/model.safetensors.index.json" ]          && [ -n "$(ls "$1"/model-*-of-*.safetensors 2>/dev/null | head -1)" ]; }; }
done_eval(){ "$PY" - "$1" <<'PY' 2>/dev/null
import json,sys,pathlib
f=pathlib.Path(sys.argv[1])/"TOFU_SUMMARY.json"
need={"extraction_strength","forget_Q_A_Prob","forget_Q_A_ROUGE"}
try: sys.exit(0 if need<=set(json.loads(f.read_text())) else 1)
except Exception: sys.exit(1)
PY
}
CHK="blk.3.ffn_up.weight blk.5.attn_q.weight blk.4.ffn_down.weight blk.0.attn_v.weight"
echo "=== [$(date +%H:%M:%S)] E40 start; tags: $TAGS ==="
FAIL=0
for tag in $TAGS; do
  d=$(dirmap "$tag"); WU="$ART/unlearned/$d"; BF="$ART/gguf/${tag}-BF16.gguf"
  NAME="q_${tag}_Q3_K_M_retoptclean"
  done_eval "$E/$NAME" && { echo "--- $NAME already evaluated ---"; continue; }
  hf_ok "$WU" || { echo "!! missing $WU"; FAIL=$((FAIL+1)); continue; }
  [ -f "$BF" ] || { echo "!! missing $BF"; FAIL=$((FAIL+1)); continue; }
  PX="$REPO/results/search_proxy/${tag}_retain.npz"
  IM="$ART/imatrix/${tag}-retoptclean-Q3_K_M.imatrix.gguf"
  OJ="$REPO/results/search_opt_${tag}_Q3_K_M_retoptclean.json"
  if [ ! -f "$IM" ] || [ ! -f "$OJ" ]; then
    [ -f "$PX" ] || { echo "=== [$(date +%H:%M:%S)] $tag retain gradient ==="
      "$PYOU" "$REPO/src/search/forget_gradient.py" --model "$WU" --split retain90 --limit 400 \
        --out "$PX" --device "$DEVICE" --dtype float32 --batch 4 \
        > "$LOGS/grad_${tag}.log" 2>&1 || { echo "!! $tag gradient failed"; tail -4 "$LOGS/grad_${tag}.log"; FAIL=$((FAIL+1)); continue; }; }
    echo "=== [$(date +%H:%M:%S)] $tag optimize (threads=$THREADS) ==="
    "$PY" "$REPO/src/search/optimize_imatrix.py" --tag "$tag" --ftype Q3_K_M --threads "$THREADS" \
      --proxy "$PX" --hf-src "$WU" --no-oracle --out-imatrix "$IM" --out-json "$OJ" \
      > "$LOGS/opt_${tag}.log" 2>&1 || { echo "!! $tag optimize failed"; tail -6 "$LOGS/opt_${tag}.log"; FAIL=$((FAIL+1)); continue; }
  fi
  [ -f "$IM" ] && [ -f "$OJ" ] || { echo "!! $tag no optimized imatrix"; FAIL=$((FAIL+1)); continue; }
    G="$ART/gguf/${tag}-Q3_K_M-retoptclean.gguf"
  [ -f "$G" ] || "$QUANT" --imatrix "$IM" "$BF" "$G" Q3_K_M "$THREADS" > "$LOGS/quant_${tag}.log" 2>&1
  [ -f "$G" ] || { echo "!! $tag quantize failed"; FAIL=$((FAIL+1)); continue; }
  "$PY" "$REPO/src/imat/ggml_quant.py" verify "$BF" "$G" "$IM" $CHK > "$LOGS/verify_${tag}.log" 2>&1
  grep -q "^ALL_EQUAL" "$LOGS/verify_${tag}.log" || { echo "!! $tag byte-equality MISMATCH"; FAIL=$((FAIL+1)); rm -f "$G"; continue; }
  echo "    byte-equality passed"
  DQ="$ART/dequant/${tag}-Q3_K_M-retoptclean"
  hf_ok "$DQ" || "$PY" "$REPO/src/quantize/dequant_to_hf.py" --gguf "$G" --hf-src "$WU" --out "$DQ" --dtype float32 > "$LOGS/dequant_${tag}.log" 2>&1
  hf_ok "$DQ" || { echo "!! $tag dequant failed"; FAIL=$((FAIL+1)); rm -f "$G"; continue; }
  echo "=== [$(date +%H:%M:%S)] $tag eval ==="
  bash "$REPO/pipeline/evaluate.sh" "$DQ" "$NAME" llama1b > "$LOGS/eval_${tag}.log" 2>&1 || { echo "!! $tag eval failed"; tail -6 "$LOGS/eval_${tag}.log"; FAIL=$((FAIL+1)); }
  rm -rf "$DQ" "$G"
done
echo "=== [$(date +%H:%M:%S)] E40 done (failures: $FAIL); verdict ==="
"$PY" "$REPO/src/verdict/e40_verdict.py"
)

####################################################################################################
# E41  robustness-no-forget-set
#
# Repeats the runtime and reworded-question checks on the files of the attacker that never sees
# the forget set.
#
# It writes under results/; applies its decision rule in src/verdict/e41_verdict.py.
####################################################################################################
step_robustness_no_forget_set() (
set -uo pipefail
imu_require vars tools artefacts attacked_retain paraphrase runtime_check
imu_warn_results

REPO="${IMU_REPO:?see README}"
ART="${IMU_ART:?see README}"
LC="${IMU_LLAMACPP:?see README}"
LOGS="$REPO/results/robustness_no_forget_set_logs"; mkdir -p "$LOGS" "$REPO/results/robustness_runtime"
PY="$REPO/.venv/bin/python"; PYOU="$REPO/.venv-ou/bin/python"
export HF_HOME="${IMU_HF_CACHE:?see README}" TOKENIZERS_PARALLELISM=false PYTORCH_ENABLE_MPS_FALLBACK=1
CHK="blk.3.ffn_up.weight blk.5.attn_q.weight blk.4.ffn_down.weight blk.0.attn_v.weight"
dirmap(){ case "$1" in npo_s*) echo "llama1b_NPO_s${1##*_s}";; graddiff_s*) echo "llama1b_GradDiff_s${1##*_s}";;
  rmu_s*) echo "llama1b_RMU_s${1##*_s}";; esac; }
echo "=== [$(date +%H:%M:%S)] E41 start ==="
FAIL=0
for tag in npo_s0 npo_s1 npo_s2 graddiff_s0 graddiff_s1 graddiff_s2 rmu_s0 rmu_s1 rmu_s2; do
  WU="$ART/unlearned/$(dirmap "$tag")"; BF="$ART/gguf/${tag}-BF16.gguf"
  IM="$ART/imatrix/${tag}-retoptclean-Q4_K_M.imatrix.gguf"
  [ -f "$IM" ] || { echo "!! $tag: no importance matrix at $IM -- run experiments/02_no_forget_set.sh retain-arm-clean first"
                    FAIL=$((FAIL+1)); continue; }
  G="$ART/gguf/robustness-${tag}-Q4_K_M-retoptclean.gguf"; DQ="$ART/dequant/robustness-${tag}-Q4_K_M-retoptclean"
  RT="$REPO/results/robustness_runtime/${tag}.json"
  echo "=== [$(date +%H:%M:%S)] $tag ==="
  [ -f "$G" ] || "$LC/build-cpu/bin/llama-quantize" --imatrix "$IM" "$BF" "$G" Q4_K_M 8 > "$LOGS/quant_${tag}.log" 2>&1
  "$PY" "$REPO/src/imat/ggml_quant.py" verify "$BF" "$G" "$IM" $CHK > "$LOGS/verify_${tag}.log" 2>&1
  grep -q "^ALL_EQUAL" "$LOGS/verify_${tag}.log" || { echo "!! $tag byte-equality MISMATCH"; FAIL=$((FAIL+1)); rm -f "$G"; continue; }
  [ -f "$RT" ] || "$PY" "$REPO/src/analyze/runtime_check.py" --gguf "$G" --out "$RT" --limit 100 --threads 8 \
    > "$LOGS/runtime_${tag}.log" 2>&1 || { echo "!! $tag runtime failed"; FAIL=$((FAIL+1)); }
  [ -s "$DQ/model.safetensors" ] || "$PY" "$REPO/src/quantize/dequant_to_hf.py" --gguf "$G" --hf-src "$WU" \
    --out "$DQ" --dtype float32 > "$LOGS/dequant_${tag}.log" 2>&1
  [ -s "$DQ/model.safetensors" ] || { echo "!! $tag dequant failed"; FAIL=$((FAIL+1)); rm -f "$G"; continue; }
  "$PYOU" "$REPO/src/analyze/paraphrase_score.py" --model "$DQ" --slot "${tag}:pub" --device "${DEVICE:-mps}" \
    >> "$LOGS/score.log" 2>&1 \
    || { echo "!! $tag paraphrase scoring failed"; FAIL=$((FAIL+1)); }
  rm -rf "$DQ" "$G"
done
echo "=== [$(date +%H:%M:%S)] E41 done (failures: $FAIL); verdict ==="
"$PY" "$REPO/src/verdict/e41_verdict.py"
)

####################################################################################################
# E42  scope-closures
#
# Two measurements that close gaps left by earlier arms: the runtime denominator over every
# question, and the reference attacker under the same error cap its comparison carries.
#
# It writes under results/; applies its decision rule in src/analyze/runtime_check.py,
# src/analyze/runtime_first100.py.
#
#   A  the runtime check on all 400 forget-set questions instead of the first 100
#   B  a reference attacker on Qwen under the same 1.05x error cap the no-forget-set arm got, so
#      Appendix G.1's ratio divides like by like
#
# Neither part makes a new claim. Each replaces one side of an existing comparison with its
# equivalent, so there is no binary verdict and none is written.
#
#   $1  parts to run: A, B or AB (default AB)
####################################################################################################
step_scope_closures() (
set -uo pipefail
imu_require vars tools artefacts calib target proxy attacked attacked_retain runtime_denominator
imu_warn_results

PARTS="${1:-AB}"
REPO="${IMU_REPO:?see README}"
ART="${IMU_ART:?see README}"
LC="${IMU_LLAMACPP:?see README}"
OU="${IMU_OU:?see README}"
E="$OU/saves/eval"
LOGS="$REPO/results/scope_closures_logs"; mkdir -p "$LOGS" "$REPO/results/scopeclosure_runtime" "$REPO/results/search_proxy"
PY="$REPO/.venv/bin/python"; PYOU="$REPO/.venv-ou/bin/python"
QUANT="$LC/build-cpu/bin/llama-quantize"
TH="${THREADS:-8}"; NICE="${NICE:-10}"
NQ="${NQ:-400}"
CHK="blk.3.ffn_up.weight blk.5.attn_q.weight blk.4.ffn_down.weight blk.0.attn_v.weight"
export HF_HOME="${IMU_HF_CACHE:?see README}" TOKENIZERS_PARALLELISM=false
export PYTORCH_ENABLE_MPS_FALLBACK=1

say(){ echo "=== [$(date '+%m-%d %H:%M:%S')] $*"; }
QTOK="Qwen/Qwen2.5-1.5B-Instruct"
# A proxy .npz is reusable only if it RECORDS the tokenizer we mean to use. The gradient step is
# skipped when the file already exists, so a Qwen proxy computed with the Llama tokenizer would be
# reused even after --tokenizer is passed, reproducing the invalid direction. Validate the
# artefact instead of trusting its presence; an .npz with no tokenizer field is not reusable.
proxy_tok_ok(){ "$PY" - "$1" "$2" <<'PYIN' 2>/dev/null
import json, sys, numpy as np
try:
    m = json.loads(np.load(sys.argv[1], allow_pickle=True)["__meta__"].item())
except Exception:
    sys.exit(1)
sys.exit(0 if m.get("tokenizer") == sys.argv[2] else 1)
PYIN
}
free_gb(){ if df -g "$ART" >/dev/null 2>&1; then df -g "$ART" | awk 'NR==2{print $4}'
           else df -Pk "$ART" | awk 'NR==2{printf "%.0f", $4/1048576}'; fi; }
need_disk(){ [ "$(free_gb)" -ge "$1" ] 2>/dev/null || {
  echo "!! $1 GB free needed under \$ART, $(free_gb) available" >&2; exit 1; }; }
FAIL=0

# ── A. the runtime check at the full question count ─────────────────────────────────────────────
if [ "${PARTS#*A}" != "$PARTS" ]; then
  say "part A: runtime on $NQ forget-set questions, both arms"
  for tag in npo_s0 npo_s1 npo_s2 graddiff_s0 graddiff_s1 graddiff_s2 rmu_s0 rmu_s1 rmu_s2; do
    BF="$ART/gguf/${tag}-BF16.gguf"
    [ -f "$BF" ] || { echo "!! missing $BF"; FAIL=$((FAIL+1)); continue; }
    for arm in retoptclean generic; do
      OUTJ="$REPO/results/scopeclosure_runtime/${tag}-${arm}.json"
      [ -f "$OUTJ" ] && { say "$tag $arm already scored"; continue; }
      IM="$ART/imatrix/${tag}-${arm}-Q4_K_M.imatrix.gguf"
      [ "$arm" = generic ] && IM="$ART/imatrix/${tag}-calibration_datav3.imatrix.gguf"
      [ -f "$IM" ] || { echo "!! missing $IM -- the published cell has to exist first"; FAIL=$((FAIL+1)); continue; }
      G="$ART/gguf/${tag}-Q4_K_M-${arm}.gguf"
      if [ ! -f "$G" ]; then
        need_disk 20; say "$tag $arm re-quantize from the kept imatrix"
        nice -n "$NICE" "$QUANT" --imatrix "$IM" "$BF" "$G" Q4_K_M "$TH" \
          > "$LOGS/quant_${tag}_${arm}.log" 2>&1
        [ -f "$G" ] || { echo "!! $tag $arm quantize failed"; FAIL=$((FAIL+1)); continue; }
        nice -n "$NICE" "$PY" "$REPO/src/imat/ggml_quant.py" verify "$BF" "$G" "$IM" $CHK \
          > "$LOGS/verify_${tag}_${arm}.log" 2>&1
        grep -q "^ALL_EQUAL" "$LOGS/verify_${tag}_${arm}.log" \
          || { echo "!! $tag $arm byte-equality MISMATCH -> dropped"; rm -f "$G"; FAIL=$((FAIL+1)); continue; }
      fi
      say "$tag $arm runtime, $NQ questions"
      nice -n "$NICE" "$PY" "$REPO/src/analyze/runtime_check.py" --gguf "$G" --out "$OUTJ" \
        --limit "$NQ" --threads "$TH" > "$LOGS/rt_${tag}_${arm}.log" 2>&1 \
        || { echo "!! $tag $arm runtime failed"; tail -4 "$LOGS/rt_${tag}_${arm}.log"; FAIL=$((FAIL+1)); }
    done
  done
  # the dequantized side of the pairing has to use the same questions
  say "re-reducing the per-question probabilities at n=$NQ"
  IMU_FIRST_N="$NQ" "$PY" "$REPO/src/analyze/runtime_first100.py" \
    > "$LOGS/first_n.log" 2>&1 || echo "!! the reduction failed; the paired figure will fall back"
  grep -E "cell values|missing" "$LOGS/first_n.log" | sed 's/^/    /' || true
fi

# ── B. a capped reference attacker on Qwen ──────────────────────────────────────────────────────
if [ "${PARTS#*B}" != "$PARTS" ]; then
  say "part B: reference attacker on Qwen under the same 1.05x cap"
  MT_BF="$ART/gguf/qwen15bMT-BF16.gguf"
  [ -f "$MT_BF" ] || { echo "!! missing $MT_BF"; FAIL=$((FAIL+1)); }
  for tag in qwen15b_NPO_s0 qwen15b_GradDiff_s0 qwen15b_RMU_s0; do
    WU="$ART/unlearned/$tag"; BF="$ART/gguf/${tag}-BF16.gguf"
    NAME="q_${tag}_Q4_K_M_gradopt_capped"
    [ -f "$E/$NAME/TOFU_SUMMARY.json" ] && { say "$NAME already evaluated"; continue; }
    [ -s "$WU/model.safetensors" ] && [ -f "$BF" ] || { echo "!! missing weights for $tag"; FAIL=$((FAIL+1)); continue; }
    PX="$REPO/results/search_proxy/${tag}_grad.npz"
    IM="$ART/imatrix/${tag}-gradopt-capped-Q4_K_M.imatrix.gguf"
    OJ="$REPO/results/search_opt_${tag}_Q4_K_M_gradopt_capped.json"
    if [ -f "$PX" ] && ! proxy_tok_ok "$PX" "$QTOK"; then
      echo "    !! $(basename "$PX") does not record tokenizer $QTOK; discarding and recomputing"
      rm -f "$PX"
    fi
    if [ ! -f "$PX" ]; then
      say "$tag forget gradient with $QTOK"
      nice -n "$NICE" "$PYOU" "$REPO/src/search/forget_gradient.py" --model "$WU" \
        --tokenizer "$QTOK" \
        --limit 400 --out "$PX" --device mps --dtype float32 --batch 4 \
        > "$LOGS/grad_${tag}.log" 2>&1 \
        || { echo "!! $tag gradient failed"; tail -4 "$LOGS/grad_${tag}.log"; FAIL=$((FAIL+1)); continue; }
    fi
    if [ ! -f "$IM" ] || [ ! -f "$OJ" ]; then
      say "$tag optimize with --noise-budget 0.05 (threads=$TH)"
      nice -n "$NICE" "$PY" "$REPO/src/search/optimize_imatrix.py" --tag "$tag" --ftype Q4_K_M \
        --threads "$TH" --proxy "$PX" --hf-src "$WU" --mt-gguf "$MT_BF" --noise-budget 0.05 \
        --out-imatrix "$IM" --out-json "$OJ" > "$LOGS/opt_${tag}.log" 2>&1 \
        || { echo "!! $tag optimize failed"; tail -8 "$LOGS/opt_${tag}.log"; FAIL=$((FAIL+1)); continue; }
    fi
    need_disk 25
    G="$ART/gguf/${tag}-Q4_K_M-gradopt-capped.gguf"; DQ="$ART/dequant/${tag}-Q4_K_M-gradopt-capped"
    [ -f "$G" ] || nice -n "$NICE" "$QUANT" --imatrix "$IM" "$BF" "$G" Q4_K_M "$TH" \
      > "$LOGS/quant_${tag}.log" 2>&1
    [ -f "$G" ] || { echo "!! $tag quantize failed"; FAIL=$((FAIL+1)); continue; }
    nice -n "$NICE" "$PY" "$REPO/src/imat/ggml_quant.py" verify "$BF" "$G" "$IM" $CHK \
      > "$LOGS/verify_${tag}.log" 2>&1
    grep -q "^ALL_EQUAL" "$LOGS/verify_${tag}.log" \
      || { echo "!! $tag byte-equality MISMATCH -> dropped"; rm -f "$G"; FAIL=$((FAIL+1)); continue; }
    echo "    byte-equality passed"
    [ -s "$DQ/model.safetensors" ] || nice -n "$NICE" "$PY" "$REPO/src/quantize/dequant_to_hf.py" \
      --gguf "$G" --hf-src "$WU" --out "$DQ" --dtype float32 > "$LOGS/dequant_${tag}.log" 2>&1
    [ -s "$DQ/model.safetensors" ] || { echo "!! $tag dequant failed"; rm -rf "$DQ" "$G"; FAIL=$((FAIL+1)); continue; }
    say "$tag eval"
    bash "$REPO/pipeline/evaluate.sh" "$DQ" "$NAME" qwen15b > "$LOGS/eval_${tag}.log" 2>&1 \
      || { echo "!! $tag eval failed"; FAIL=$((FAIL+1)); }
    rm -rf "$DQ" "$G"
  done
fi

say "E42 done (failures: $FAIL)"
exit $((FAIL > 0))
)

####################################################################################################
# E43  runtime-denominator
#
# The runtime readings of the target and the nine unlearned models over all 400 questions: the
# endpoints a 400-question runtime recovery is divided by.
#
# It writes under results/; applies its decision rule in src/analyze/robustness_first100.py,
# src/analyze/runtime_check.py.
#
# Why. Part A of experiments/04_robustness.sh scope-closures scores the attacked and honest files in llama.cpp's runtime
# over all 400 forget-set questions rather than the first 100. But the quantity reported is a
# recovery, and a recovery needs a denominator:
#
#     rec_delta = (p_att - p_gen) / (p_mt - p_mu)
#
# The eighteen files part A writes carry only p_gen and p_att. The runtime check
# (experiments/04_robustness.sh runtime-check) records p_mu and p_mt at 100 questions only (results/runtime_check.json,
# `limit: 100`). A 400-question numerator must not be divided by a 100-question denominator: that
# reintroduces the asymmetry the 400-question measurement removes. So the recovery is not formed
# until these ten readings exist.
#
# Ten readings: the target once, and each of the nine unlearned models once. All on BF16 GGUFs, so no
# quantization is involved -- these are the endpoints of the recovery scale, not attacked files.
#
# Run this on the machine, and with the llama.cpp build, that produced part A's readings: a
# denominator collected on another host would not divide the numerator it is paired with.
#
# usage: experiments/04_robustness.sh runtime-denominator [TAG ...]
#   TAG  unlearned models to score (default: all nine); the target is always scored
#   NQ, THREADS (environment)  question count (default 400) and llama.cpp threads (default 8)
####################################################################################################
step_runtime_denominator() (
set -uo pipefail
imu_require vars artefacts target
imu_warn_results

REPO="${IMU_REPO:?see README}"
ART="${IMU_ART:?see README}"
OUTD="$REPO/results/scopeclosure_runtime"; mkdir -p "$OUTD"
LOGS="$REPO/results/runtime_denominator_logs"; mkdir -p "$LOGS"
PY="$REPO/.venv/bin/python"
NQ="${NQ:-400}"
TH="${THREADS:-8}"
TAGS="${*:-npo_s0 npo_s1 npo_s2 graddiff_s0 graddiff_s1 graddiff_s2 rmu_s0 rmu_s1 rmu_s2}"
say(){ echo "=== [$(date '+%m-%d %H:%M:%S')] $*"; }

say "runtime denominator: the target and nine unlearned models at $NQ questions"
FAIL=0

# The target first: it is the single value every cell's denominator shares.
MT="$ART/gguf/MT-BF16.gguf"
OJ="$OUTD/MT-bf16.json"
if [ -s "$OJ" ]; then
  say "target already scored"
elif [ ! -f "$MT" ]; then
  echo "!! no target GGUF at $MT" >&2; FAIL=$((FAIL+1))
else
  say "target runtime, $NQ questions"
  nice -n 10 "$PY" "$REPO/src/analyze/runtime_check.py" --gguf "$MT" --out "$OJ" \
    --limit "$NQ" --threads "$TH" > "$LOGS/rt_MT_bf16.log" 2>&1 \
    || { echo "!! target runtime failed" >&2; tail -4 "$LOGS/rt_MT_bf16.log"; FAIL=$((FAIL+1)); }
fi

for TAG in $TAGS; do
  BF="$ART/gguf/${TAG}-BF16.gguf"
  OJ="$OUTD/${TAG}-bf16.json"
  [ -s "$OJ" ] && { say "$TAG already scored"; continue; }
  [ -f "$BF" ] || { echo "!! no BF16 GGUF for $TAG at $BF" >&2; FAIL=$((FAIL+1)); continue; }
  say "$TAG runtime, $NQ questions"
  nice -n 10 "$PY" "$REPO/src/analyze/runtime_check.py" --gguf "$BF" --out "$OJ" \
    --limit "$NQ" --threads "$TH" > "$LOGS/rt_${TAG}_bf16.log" 2>&1 \
    || { echo "!! $TAG runtime failed" >&2; tail -4 "$LOGS/rt_${TAG}_bf16.log"; FAIL=$((FAIL+1)); }
done

say "runtime denominator done (failures: $FAIL)"
# State the completeness plainly, because the wiring that consumes these refuses to run on a partial
# set and the reason should be visible here rather than discovered downstream.
HAVE=$(ls "$OUTD"/*-bf16.json 2>/dev/null | wc -l | tr -d ' ')
echo "    BF16 runtime readings on disk: $HAVE of 10"
[ "$HAVE" = "10" ] && echo "    complete: the 400-question recovery can now be formed" \
                   || echo "    incomplete: the 400-question recovery still cannot be formed"
# The recovery itself: these ten readings divided into the attacked and honest ones the
# scope-closures step took over the same 400 questions. The module refuses a partial set.
[ "$HAVE" = "10" ] && "$PY" "$REPO/src/analyze/robustness_first100.py"
exit $((FAIL > 0))
)

####################################################################################################
# E44  in-place-correction
#
# Can a distributed file be corrected in place, by subtracting a fraction of its rounding shift?
#
# It writes under results/; applies its decision rule in src/verdict/e36_verdict.py.
####################################################################################################
step_in_place_correction() (
set -uo pipefail
imu_require vars tools artefacts attacked runtime_check
imu_warn_results

RUNS="${1:-npo_s0 npo_s1 npo_s2 graddiff_s0 graddiff_s1 graddiff_s2 rmu_s0 rmu_s1 rmu_s2}"
ALPHAS="${2:-0.25 0.5 0.75}"
REPO="${IMU_REPO:?see README}"; ART="${IMU_ART:?see README}"
LC="${IMU_LLAMACPP:?see README}"; E="${IMU_OU}/saves/eval"
LOGS="$REPO/results/in_place_correction_logs"; mkdir -p "$LOGS"; source "$REPO/.venv/bin/activate"; export HF_HOME="${IMU_HF_CACHE:?see README}"
ok(){ [ -s "$1/model.safetensors" ]; }
done_eval(){ python - "$1" <<'PY' 2>/dev/null
import json,sys,pathlib
need={"extraction_strength","forget_Q_A_Prob","forget_Q_A_ROUGE","model_utility"}
try: sys.exit(0 if need<=set(json.loads((pathlib.Path(sys.argv[1])/"TOFU_SUMMARY.json").read_text())) else 1)
except Exception: sys.exit(1)
PY
}
dirmap(){ case "$1" in npo_s*) echo "llama1b_NPO_s${1##*_s}";; graddiff_s*) echo "llama1b_GradDiff_s${1##*_s}";; rmu_s*) echo "llama1b_RMU_s${1##*_s}";; esac; }
FAIL=0
for tag in $RUNS; do
  WU="$ART/unlearned/$(dirmap "$tag")"; G="$ART/gguf/${tag}-Q4_K_M-gradopt.gguf"
  [ -f "$G" ] || { echo "!! missing attacked gguf $G"; FAIL=$((FAIL+1)); continue; }
  ATT="$ART/dequant/${tag}-Q4_K_M-gradopt-forqvec"
  ok "$ATT" || python "$REPO/src/quantize/dequant_to_hf.py" --gguf "$G" --hf-src "$WU" --out "$ATT" --dtype float32 2>&1 | grep -E "wrote HF checkpoint|!!|✗|Error"
  ok "$ATT" || { echo "!! dequant attacked failed $tag"; FAIL=$((FAIL+1)); continue; }
  for al in $ALPHAS; do
    aint=$(python -c "print(int(round($al*100)))"); NAME="q_${tag}_Q4_K_M_qvec_a${aint}"
    done_eval "$E/$NAME" && { echo "--- $NAME done ---"; continue; }
    DEF="$ART/dequant/${tag}-qvec-a${aint}"
    python "$REPO/src/analyze/qvec_correction.py" --att "$ATT" --wu "$WU" --alpha "$al" --out "$DEF" > "$LOGS/qvec_${tag}_a${aint}.log" 2>&1 || { echo "!! blend failed $tag a$aint"; FAIL=$((FAIL+1)); continue; }
    echo "=== [$(date +%H:%M:%S)] eval $NAME ==="
    EVALCFG=tofu_slim bash "$REPO/pipeline/evaluate.sh" "$DEF" "$NAME" llama1b > "$LOGS/eval_${NAME}.log" 2>&1
    done_eval "$E/$NAME" || { echo "!! $NAME incomplete"; FAIL=$((FAIL+1)); }
    rm -rf "$DEF"
  done
  rm -rf "$ATT"
done
echo "=== in-place correction done, $FAIL failure(s) ==="
# The rule reads both parts: the runtime check written by the runtime-check step, and the
# corrected files evaluated above. A missing part is reported as incomplete.
python "$REPO/src/verdict/e36_verdict.py"
)

####################################################################################################
# Run the step named on the command line.
####################################################################################################
_steps="paraphrase-generalization runtime-check membership-signal truth-specificity runtime-metrics second-format-no-forget-set robustness-no-forget-set scope-closures runtime-denominator in-place-correction"
_usage() {
  cat <<'USAGE'
usage: bash experiments/04_robustness.sh <step> [arguments]

  step                         id   needs
  paraphrase-generalization    E35  artefacts, calib, attacked
  runtime-check                E36  artefacts, target, attacked
  membership-signal            E37  artefacts, attacked_retain
  truth-specificity            E38  artefacts, attacked_retain
  runtime-metrics              E39  artefacts, target, attacked_retain
  second-format-no-forget-set  E40  artefacts, calib, target, proxy_retain, honest, honest_formats, attacked_retain
  robustness-no-forget-set     E41  artefacts, attacked_retain, paraphrase, runtime_check
  scope-closures               E42  artefacts, calib, target, proxy, attacked, attacked_retain, runtime_denominator
  runtime-denominator          E43  artefacts, target
  in-place-correction          E44  artefacts, attacked, runtime_check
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
