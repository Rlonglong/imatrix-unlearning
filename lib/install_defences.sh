#!/bin/bash
####################################################################################################
# Shared code, sourced or called by the stages and experiment steps. Not run on its own; the step
# that uses it declares the prerequisites.
#
# Makes E91's two defence trainers visible to the unlearning harness.
#
# The trainers themselves live in this repository, under src/defences/, so the code that produces
# the paper's numbers stays in one place. The harness only gets a symlink to each file and one
# registry line each, which is why this is an install step rather than a fork.
#
# Idempotent: running it twice changes nothing. Run it again after the harness is updated, since an
# update replaces src/trainer/__init__.py and drops the registry lines.
####################################################################################################
set -uo pipefail
# Both paths are overridable, because this also runs on the CUDA training host, where the project
# and the harness sit elsewhere.
REPO="${REPO:-${IMU_REPO}}"
OU="${OU:-${IMU_OU}}"
REG="$OU/src/trainer/__init__.py"

[ -f "$REG" ] || { echo "!! no trainer registry at $REG; set OU to the harness checkout" >&2; exit 1; }

for f in sure_graddiff qrunlearn_graddiff; do
  src="$REPO/src/defences/$f.py"
  [ -f "$src" ] || { echo "!! missing $src" >&2; exit 1; }
  dst="$OU/src/trainer/unlearn/$f.py"
  if [ -L "$dst" ] && [ "$(readlink "$dst")" = "$src" ]; then
    echo "  $f.py already linked"
  else
    rm -f "$dst"; ln -s "$src" "$dst"; echo "  linked $f.py"
  fi
done

# one import and one registration per trainer, appended only if absent
if grep -q "SUREGradDiff" "$REG"; then
  echo "  registry already patched"
else
  cat >> "$REG" <<'EOF'

# E91's two defence trainers. The classes live in the imatrix-unlearning repository under
# src/defences/ and are linked into this directory by lib/install_defences.sh. They
# subclass GradDiff and change only which parameters may move, so the objective stays this
# harness's own.
from trainer.unlearn.sure_graddiff import SUREGradDiff
from trainer.unlearn.qrunlearn_graddiff import QRUnlearnGradDiff

_register_trainer(SUREGradDiff)
_register_trainer(QRUnlearnGradDiff)
EOF
  echo "  registry patched"
fi

# the two trainer configs, written fresh each time so they track this script
cat > "$OU/configs/trainer/SUREGradDiff.yaml" <<'EOF'
# E91. Written by lib/install_defences.sh; edit that script, not this file.
defaults:
  - finetune

handler: SUREGradDiff
method_args:
  gamma: 1.0
  alpha: 1.0
  retain_loss_type: NLL
  saliency_json: ???   # required, no default: Hydra's marker; every SURE run passes the map path
  percentile: 90.0
  mode: released
EOF

cat > "$OU/configs/trainer/QRUnlearnGradDiff.yaml" <<'EOF'
# E91. Written by lib/install_defences.sh; edit that script, not this file.
defaults:
  - finetune

handler: QRUnlearnGradDiff
method_args:
  gamma: 1.0
  alpha: 1.0
  retain_loss_type: NLL
  layerscores_json: null
  outliers_npz: null
  top_k: 10
  noise_mode: released
  noise_scale: 1.0
  imatrix: null
  noise_every: 0
EOF
echo "  wrote both trainer configs"

# the registry has to import cleanly, or every later run fails with a stack trace instead
cd "$OU"
# Which interpreter runs the harness differs by machine: the CUDA host has one inside its own
# checkout, while on this machine the harness has none and the unlearning stages run it with
# .venv-ou from this repository. The check has to use whichever will run the training, or it tests
# a different set of libraries than the one that matters.
if [ -x "$OU/.venv/bin/python" ]; then PY="$OU/.venv/bin/python"
elif [ -x "$REPO/.venv-ou/bin/python" ]; then PY="$REPO/.venv-ou/bin/python"
else echo "!! no harness interpreter found under $OU or $REPO" >&2; exit 1; fi
echo "  checking with $PY"
"$PY" - <<'EOF'
import sys
sys.path.insert(0, "src")
from trainer import TRAINER_REGISTRY
for n in ("SUREGradDiff", "QRUnlearnGradDiff"):
    assert n in TRAINER_REGISTRY, f"{n} did not register"
print(f"  registry imports cleanly, {len(TRAINER_REGISTRY)} trainers, both defences present")
EOF
