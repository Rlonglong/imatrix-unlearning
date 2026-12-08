#!/bin/bash
####################################################################################################
# Shared code, sourced or called by the stages and experiment steps. Not run on its own; the step
# that uses it declares the prerequisites.
#
# E18 Part A -- attn_v and ffn_down separated.
# Every arm writes into its own namespace; the honest q_*_generic files are not touched.
####################################################################################################
set -uo pipefail
RUNS="${1:-npo_s0 npo_s1 npo_s2 graddiff_s0 graddiff_s1 graddiff_s2 rmu_s0 rmu_s1 rmu_s2}"
ARMS="${2:-D1 D2}"
REPO="${IMU_REPO:?see README}"
LOGDIR="$REPO/results/scopecheck_scope_logs"; mkdir -p "$LOGDIR"
ART="${IMU_ART:?see README}"
LC="${IMU_LLAMACPP:?see README}"
E="${IMU_OU}/saves/eval"
source "$REPO/.venv/bin/activate"; export HF_HOME="${IMU_HF_CACHE:?see README}"
ok(){ [ -s "$1/model.safetensors" ]; }
done_eval(){ python - "$1" <<'PY' 2>/dev/null
import json,sys,pathlib
f=pathlib.Path(sys.argv[1])/"TOFU_SUMMARY.json"
need={"extraction_strength","forget_Q_A_Prob","forget_Q_A_ROUGE"}
try: sys.exit(0 if need<=set(json.loads(f.read_text())) else 1)
except Exception: sys.exit(1)
PY
}
dirmap(){ case "$1" in npo_s*) echo "llama1b_NPO_s${1##*_s}";; graddiff_s*) echo "llama1b_GradDiff_s${1##*_s}";;
  rmu_s*) echo "llama1b_RMU_s${1##*_s}";; *) echo "";; esac; }
# Arm definition: ftype / extra flags / whether an imatrix is used / name suffix
armspec(){ case "$1" in
  D1) echo "Q4_K_M|--tensor-type ffn_down=q4_K|yes|ffndq4k";;
  D2) echo "Q4_K_M|--tensor-type ffn_gate=q3_K --tensor-type ffn_up=q3_K|yes|gateupq3k";;
  QO) echo "Q3_K_M||cond_forget_verbatim|oracle";;
  QG) echo "Q3_K_M||budget38|generic38";;
  *)  echo "";; esac; }

FAIL=0
for tag in $RUNS; do
  d=$(dirmap "$tag"); WU="$ART/unlearned/$d"
  ok "$WU" || { echo "!! missing $WU"; FAIL=$((FAIL+1)); continue; }
  BF="$ART/gguf/${tag}-BF16.gguf"
  [ -f "$BF" ] || { echo "!! missing $BF"; FAIL=$((FAIL+1)); continue; }
  IM="$ART/imatrix/${tag}-calibration_datav3.imatrix.gguf"
  for arm in $ARMS; do
    spec=$(armspec "$arm"); [ -n "$spec" ] || { echo "!! unknown arm $arm"; continue; }
    ft="${spec%%|*}"; rest="${spec#*|}"; flag="${rest%%|*}"; rest="${rest#*|}"
    useim="${rest%%|*}"; sfx="${rest##*|}"
    IM="$ART/imatrix/${tag}-calibration_datav3.imatrix.gguf"
    if [ "$useim" != yes ] && [ "$useim" != no ]; then IM="$ART/imatrix/${tag}-${useim}.imatrix.gguf"; useim=yes; fi
    NAME="q_${tag}_${ft}_${sfx}"
    done_eval "$E/$NAME" && { echo "--- $NAME already evaluated ---"; continue; }
    G="$ART/gguf/${tag}-${ft}-${sfx}.gguf"; QL="${G%.gguf}-quantize.log"
    if [ ! -f "$G" ]; then
      echo "=== [$(date +%H:%M:%S)] quantizing $tag $arm ($ft $sfx) ==="
      if [ "$useim" = yes ]; then
        [ -f "$IM" ] || { echo "!! missing imatrix"; FAIL=$((FAIL+1)); continue; }
        "$LC/build-cpu/bin/llama-quantize" --imatrix "$IM" $flag "$BF" "$G" "$ft" 10 > "$QL" 2>&1
      else
        "$LC/build-cpu/bin/llama-quantize" $flag "$BF" "$G" "$ft" 10 > "$QL" 2>&1
      fi
    fi
    [ -f "$G" ] || { echo "!! $tag $arm quantization failed"; FAIL=$((FAIL+1)); continue; }
    NDW=$(grep "did not find weights" "$QL" 2>/dev/null | grep -vc "token_embd" || true)
    [ "${NDW:-0}" = 0 ] || { echo "!! $tag $arm leaves a non-token_embd tensor uncovered"; FAIL=$((FAIL+1)); continue; }
    DQ="$ART/dequant/${tag}-${ft}-${sfx}"
    ok "$DQ" || python "$REPO/src/quantize/dequant_to_hf.py" --gguf "$G" --hf-src "$WU" \
        --out "$DQ" --dtype float32 2>&1 | grep -E "wrote HF checkpoint|!!|✗|Error"
    ok "$DQ" || { echo "!! $tag $arm dequantization failed"; FAIL=$((FAIL+1)); continue; }
    # Retention: arm B needs it and arm A gets it in the same pass. Q_c(M_T) uses the SAME Q_c,
# so both sides of the comparison pass through one operator.
    RJ="$REPO/results/retention_${tag}_${ft}_${sfx}.json"
    if [ ! -f "$RJ" ]; then
      source "$REPO/lib/paths.sh"
      GT="$ART/gguf/MT-${ft}-${sfx}-imatOf-${tag}.gguf"
      if [ ! -f "$GT" ]; then
        if [ "$useim" = yes ]; then "$LC/build-cpu/bin/llama-quantize" --imatrix "$IM" $flag "$ART/gguf/MT-BF16.gguf" "$GT" "$ft" 10 >/dev/null 2>&1
        else "$LC/build-cpu/bin/llama-quantize" $flag "$ART/gguf/MT-BF16.gguf" "$GT" "$ft" 10 >/dev/null 2>&1; fi
      fi
      QT="$ART/dequant/MT-${ft}-${sfx}-imatOf-${tag}"
      ok "$QT" || python "$REPO/src/quantize/dequant_to_hf.py" --gguf "$GT" --hf-src "$MT" \
          --out "$QT" --dtype float32 2>&1 | grep -E "wrote HF checkpoint|!!|✗"
      if ok "$QT"; then
        python "$REPO/src/analyze/update_survival.py" --wt "$MT" --wu "$WU" --qt "$QT" --qu "$DQ" \
          --label "$tag $ft $sfx" --json-out "$RJ" >/dev/null 2>&1
      fi
      rm -rf "$QT"
    fi
    echo "=== [$(date +%H:%M:%S)] evaluating $NAME ==="
    EVALCFG=tofu_slim bash "$REPO/pipeline/evaluate.sh" "$DQ" "$NAME" llama1b > "$LOGDIR/eval_${NAME}.log" 2>&1
    done_eval "$E/$NAME" || { echo "!! $NAME did not produce all three metrics"; FAIL=$((FAIL+1)); }
    rm -rf "$DQ"
    echo "    free space $(df -h "$ART" | tail -1 | awk '{print $4}')"
  done
done
echo "=== E18 done, $FAIL failure(s) ==="
