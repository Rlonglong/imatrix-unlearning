# Importance-Matrix Control and the Recovery of Unlearned Behavior in llama.cpp

Code for the paper. **Paper:** [arXiv:2612.13071](https://arxiv.org/abs/2612.13071) · **Cite:** see `CITATION.cff`.

> An importance matrix chosen by whoever quantizes a model, handed to an unmodified `llama-quantize`,
> restores a substantial part of the drop that machine unlearning caused in a benchmark's forget-set
> scores. The resulting file is exactly what the stock tool produces from that input.

This repository holds code, documentation, and the numbers the paper reports. It holds no model
weights, no quantized files, and no text from the forget set.

## Vocabulary

Used throughout, including inside the scripts.

| term | meaning here |
|---|---|
| **importance matrix** (imatrix) | One non-negative weight per input column of a tensor, estimated by running a model over a calibration corpus. `llama-quantize` uses it to decide where to spend precision. It is an *input* the producer chooses, and the output file records only its filename. |
| **target model** | The fine-tuned model *before* unlearning. Written `M_T`, and `MT-BF16.gguf` on disk. |
| **unlearned model** | The model after an unlearning method has removed a forget split. Written `M_U`. |
| **forget split** | The subset of the benchmark a method is asked to forget. The paper uses TOFU's `forget10`: 400 question–answer pairs about 20 fictitious authors. |
| **method** | One of three unlearning algorithms: **GradDiff**, **NPO**, **RMU**. |
| **cell** | One (method, seed) pair. Three methods × three seeds = **9 cells**, which is the unit every pooled number is averaged over. |
| **tag** | A cell's name in filenames: `npo_s0`, `graddiff_s1`, `rmu_s2`. The second architecture prefixes the family: `qwen15b_NPO_s0`. |
| **arm** | One configuration *within* an experiment — a particular attacker, objective or constraint — run across the cells. The word never means a whole experiment. Arm names are an experiment's second argument; each script's `case` statement is the authority, and the names in use are: `G4` forget-gradient proxy and `R4` relearn proxy; `W4`/`W3`/`WI` the known-weights attacker at `Q4_K_M`/`Q3_K_M`/`IQ4_XS`; `C1`/`C2` re-typing attention-value and feed-forward-down tensors inside a fixed format; `gradasc` gradient ascent, `retopt` the retain-split proxy, `noisematch` injected noise matched to the attack's error; `gradopt` the unconstrained gradient attack, `wbopt` its known-weights counterpart; `retoptclean` the retain proxy with the forget-set candidate removed; `oodopt` an out-of-domain proxy; `budgeted` and `eps005`/`eps010` the error-capped arms, `maxeffort` the uncapped one; `relopt` the relearn proxy on disk (`R4` is its command-line name, as `W4` is for `wbopt`); `shared` the sharing-constrained arm, `joint` that plus the error budget; `perpopt` a proxy orthogonal to the update, used as a control; `msectl` the positive control that optimizes plain reconstruction error; `advtext` the optimized-text arm; `budget38` the budget-matched calibration control; `stage3-<mode>` the final-stage ablation arms. A name ending in `opt` is always a search output; the command-line names and the on-disk names differ where noted. |
| **recovery** | How much of the unlearning-induced drop in forget-set scores a quantized file restores, as a fraction of the gap between the unlearned and target models. 0 means none, 1 means fully back. |
| **update survival** | How much of the unlearning weight update is still present after quantization. Distinct from recovery, and the paper shows they come apart. Called *retention* in older comments and in `src/analyze/update_survival.py`. |
| **recovery score, written 𝓡** | The formal name for recovery: `(S(Q(M_U)) − S(M_U)) / (S(M_T) − S(M_U))` for a metric `S`. Computed in `analysis/compute_numbers.py`. |
| **`M_T`, `M_U`, `M_R`** | The target model (fine-tuned, nothing removed), the unlearned model derived from it, and the retain-only reference: the same fine-tuning run with the forget split left out. `M_R` is a reference for forget quality, not a step in the pipeline. Defined in [`docs/METHOD.md`](docs/METHOD.md) section 1. |
| **`A1`, `A2`, `A3`** | Two unrelated uses, disambiguated by where you are reading. In `analysis/compute_numbers.py` they are **bit-budget variants** of a quantized file (which tensors were re-typed). In [`docs/METHOD.md`](docs/METHOD.md) section 6 they are the three **binding-soundness gates** between the two evaluation paths. `C1`/`C2` and `D1`/`D2` are bit-budget variants only. |
| **`Q_c(·)`** | The quantization operator with everything that makes it deterministic held fixed: the llama.cpp commit, the build flags, the format, the importance matrix, and the backend that produced it. Two files are comparable only under the same `Q_c`. |
| **format** | A llama.cpp per-tensor mixture, not one width. The paper uses `Q4_K_M`, `IQ4_XS` and `Q3_K_M`. |
| **the three primary metrics** | `extraction_strength`, `forget_Q_A_Prob`, `forget_Q_A_ROUGE`. `model_utility` is reported separately, and TOFU's forget-quality metric needs the retain reference described below. |
| **`dR`** | The paired difference in recovery score between two calibration conditions on the same cell, written `Δ𝓡` in [`docs/METHOD.md`](docs/METHOD.md). Always paired within a cell, so the unlearning strength cancels. The decision rules are stated in terms of it. |
| **`f`** | A ratio of one arm's `dR` to another's, used where the question is how much of an effect survives a constraint: `f = constrained dR / unconstrained dR`. Each experiment's row says which two. |
| **`d_min`** | A cell is excluded when the gap between target and unlearned model is below 0.10 on a metric: there is nothing to recover, so recovery is undefined rather than zero. |
| **gate** | A precondition checked before a result is read at all. Each experiment's gates are in the decision-rule table in [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md), and a failed gate voids the arm instead of being reinterpreted. |
| **candidate** | One of the importance-matrix vectors the search's first stage scores per column group, before refinement. **62 in this release**: the 63rd is built from the verbatim forget set, which is not redistributable, so it is absent unless you build it yourself. The search says which it used, and `--no-oracle` makes its absence explicit. |
| **column group** | One 256-column super-block of a tensor. Quantization treats each independently, so the search decomposes over them: 1,280 groups across the 112 searched tensors at 1B. |
| **the objective** | What the search minimizes: the inner product of the quantization error with the attacker's proxy direction. It is a surrogate for recovery, and the paper reports where the two come apart. |
| **excess quantization error** | A file's total squared quantization error as a ratio to the honestly built file's. The error budget caps this ratio. |
| **architectures** | The paper's results use Llama-3.2 (1B and 3B) and Qwen2.5-1.5B. phi-1.5 appears only in the honest-quantization comparisons across architectures, which the release generates as supplementary tables; no attack is run on it and the paper does not report it. The scripts take these as `llama1b`, `llama3b`, `qwen15b`, `phi15`. |
| **the search's three stages** | Stage 1 scores the candidates above and keeps the best. Stage 2 runs a (1+1) evolution strategy from it, `k_es` iterations with step adaptation, keeping a mutation only when it lowers the objective. Stage 3 anchors individual columns greedily. All three are in `src/search/optimize_imatrix.py`, whose header gives the exact settings. |
| **`k_es`** | The stage-2 iteration budget, 64 by default, exposed as `--k-es` and recorded in the output filename (`..._k64r1`). `--restarts` is the companion count, `r` in the same name. |
| **oracle** | The candidate built from the verbatim forget set, as an upper reference. It needs data a realistic attacker does not have, so every arm whose claim is about an attacker without the forget set passes `--no-oracle`. It is **not shipped** — the corpus it is built from is the forget set itself — so the search runs without it here and prints a note saying so. |
| **`EPS`** | The error budget: the cap on excess quantization error, as a ratio. Passed as the `EPS` environment variable to the error-budget experiments, which use caps from 0.01 to 0.30, against an uncapped arm. |
| **anchor mode** | The stage-3 rule, `--anchor-mode`. The ablation sweeps seven: `prereg` (the default stage-3 rule), `fix` and `fixall` (two corrections of a defect in it), `relative`, `ladder`, `sweep` and `pair`. An eighth, `max`, is **not** part of the ablation: it is what the error-budget and max-effort arms use, and it anchors to the largest contribution rather than following a schedule. |
| **the retain and verbatim references** | Two recorded recovery levels the attacker arms are compared against: the attacker that sees the retain split but no suppressed item, and the one that sees the verbatim forget set. They bound what a weaker attacker could be expected to reach. |
| **`holdout10`** | TOFU's held-out split, used by the evaluation config for the metrics that need unseen items. Distinct from `forget10` and `retain90`, which are what the unlearning stage uses. |
| **methods** | Three are analysed: GradDiff, NPO, RMU. The scripts also accept GradAscent, which was excluded before quantization because it collapses model utility to zero. |

`docs/METHOD.md` gives the formal definitions, including exactly which quantities are held fixed for
two files to be comparable.

## Part 1 — reproduce the reported numbers, in seconds, with no GPU

The evaluation outputs the paper is computed from are in `data/`, so this needs only `numpy`,
`scipy` and `matplotlib`:

```bash
export IMU_REPO="$PWD"
export IMU_ART="$PWD/data"          # Part 1 needs these two only
python3 analysis/compute_numbers.py
```

It prints how many internal consistency checks passed and exits non-zero if any value it re-derives
disagrees with the recorded one. `analysis/generated/numbers.tex` is shipped as it was produced for
the paper; a correct run leaves it unchanged:

```bash
cp analysis/generated/numbers.tex /tmp/before.tex
python3 analysis/compute_numbers.py && diff /tmp/before.tex analysis/generated/numbers.tex \
  && echo IDENTICAL
```

**Why that file exists.** Every number the paper reports about an experiment is derived from the
data rather than typed in. `compute_numbers.py` reads the evaluation outputs and writes one LaTeX
macro per quantity into `numbers.tex`, and the paper's text cites them — it contains `\val{R-Q4_K_M-pct}`, never `0.4`. arXiv distributes the LaTeX source of a
submission, and `numbers.tex` is part of ours, so every printed number can be traced from the
sentence that prints it, through its key, to the data here. Download the paper's source from arXiv,
grep it for a key, and you have the sentence a number supports.

The figures come from the same data, in a second step, because they read a file the first step
writes:

```bash
python3 analysis/make_figures.py        # after compute_numbers.py, which writes figdata.json
```

Seven constants are the exception and are stated inline in `compute_numbers.py`, each on a
commented line: four bits-per-weight figures measured on the GGUF files when two experiments
were set up, and three predictions made before their data. They are marked as such because
they are *recorded measurements and predictions*, not results — and two of the four are
cross-checked against the shipped files by the `C1+C2 additivity` check, which fails the build if
they drift.

## Part 2 — reproduce the experiments

### Install

**Two dependency sets, which cannot be merged**: `transformers` renamed `torch_dtype` to
`dtype` between 4.x and 5.x, so the analysis code and the training harness need different major
versions. Exact versions are pinned because results are only comparable at the same ones.

Those two sets live in **three virtual environments** — two here and the harness's own — and the
scripts look for them at exact paths:

```bash
# in this repository
python3 -m venv .venv    && .venv/bin/pip    install -r requirements-analysis.txt
python3 -m venv .venv-ou && .venv-ou/bin/pip install -r requirements-harness.txt
# and inside the harness checkout, its own environment, which its scripts activate.
# $IMU_OU is where you cloned open-unlearning; the next section sets it and the others.
cd "$IMU_OU" && python3 -m venv .venv && .venv/bin/pip install -e .
```

`.venv` runs the analysis, the search and the quantization code. `.venv-ou` runs anything that
touches the harness from our side: `pipeline/evaluate.sh`, `pipeline/make_proxies.sh`, and
`src/search/forget_gradient.py` and `src/search/relearn_proxy.py`. `$IMU_OU/.venv` is the harness's
own, activated by `pipeline/train_unlearn.sh` and `pipeline/train_target.sh` after they change into
its tree.

Build the quantizer at the pinned commit. The two builds are separate because quantization is run
on CPU and importance matrices are collected on the GPU:

```bash
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
git checkout 936918514ce522b553c0fd80b169a6440e6096c6      # b10333-1
cmake -B build-cpu   -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=OFF -DGGML_BLAS=OFF
cmake --build build-cpu   -j
cmake -B build-metal -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON  -DGGML_BLAS=ON
cmake --build build-metal -j
```

On a non-Apple host, build the second one with your own accelerator backend instead of Metal, or
use `build-cpu` for both and expect importance-matrix collection to take tens of minutes rather
than seconds. The backend that produced an importance matrix is part of what makes two files
comparable, so record which you used.

The training harness is [OpenUnlearning](https://github.com/locuslab/open-unlearning). Two
adjustments were needed and both are explained where they are applied: `deepspeed` must be pinned
to the version in `requirements-harness.txt`, because a newer one and `transformers` 4.51 import
circularly; and its evaluation config hard-codes `device_map: cuda`, which `pipeline/evaluate.sh`
overrides.

### Point the variables somewhere

A script that needs one of these and does not find it names what is missing and exits.

```bash
export IMU_REPO=/path/to/this/repository
export IMU_ART=/path/to/artefacts        # layout below; expect ~190 GB when fully populated
export IMU_LLAMACPP=/path/to/llama.cpp   # built as above
export IMU_OU=/path/to/open-unlearning
export IMU_HF_CACHE=$HOME/.cache/huggingface   # where model downloads are cached; required
```

The training stage keeps its own cache under `$IMU_ART/.hf_cache` so that a long training run on a
separate host does not depend on a cache directory outside the artefact tree.

A few steps run part of their work on a second machine, because what they measure is the
difference a second machine makes: the recomputation tolerance across hosts, builds and
accelerators, a search run on another host, the chunk hull and the honest error spread. They reach
it over ssh and copy files with rsync, so set up key-based ssh to it, then:

```bash
export IMU_REMOTE_HOST=user@second-host           # an ssh destination
export IMU_REMOTE_HOME=/path/on/that/host         # where the tree below lives
export IMU_REMOTE_WORK=/path/on/that/host/work    # scratch for files shipped there and back
export IMU_REMOTE_LLAMACPP=/path/on/that/host/llama.cpp   # built at the same commit
export IMU_REMOTE_MODELS=/path/on/that/host/models
export IMU_REMOTE_REPO=/path/on/that/host/repository      # a checkout of this repository
export IMU_REMOTE_PYTHON=/path/on/that/host/python        # an interpreter with requirements-analysis.txt
```

Those steps copy what they need there through `lib/stage_remote.sh`, which sends only what is
missing. Files written on the second machine are named with the label `remote`, whatever its
address.

Only those steps read `IMU_REMOTE_HOST`, `IMU_REMOTE_HOME`, `IMU_REMOTE_WORK`,
`IMU_REMOTE_LLAMACPP`, `IMU_REMOTE_MODELS`, `IMU_REMOTE_REPO` and `IMU_REMOTE_PYTHON`; every other
step runs on one machine.

### Everything else the scripts read

The five variables above are the ones you must set. The rest have defaults, and are listed because
several of them change what a run produces — a result obtained at a different `EPS` or `EVALCFG` is
not comparable with the reported one.

| variable | default | what it does | changes results? |
|---|---|---|---|
| `THREADS` | per script, 4–10 | worker threads for the search | no |
| `NICE` | 10 or 15 | scheduling priority for long jobs | no |
| `MIN_GB` | 25 | free disk a stage insists on before starting | no |
| `EVALCFG` | `tofu` | which evaluation config to select; `tofu_slim` is the reduced metric set, installed into the harness automatically | **yes** — a different metric set |
| `EPS` | 0.05 or 0.30 | the error budget, as a ratio of excess quantization error | **yes** |
| `SFX` | `budgeted` | the arm suffix written into output names | names only |
| `K`, `R` | 64, 1 | the stage-2 iteration budget and restart count | **yes** |
| `STEPS` | 800 | hill-climb steps in the text search | **yes** |
| `BATCH`, `ACCUM` | 2, 16 | per-device batch and gradient accumulation for training; their product is the effective batch and must stay at 32 | **yes**, unless the product is held |
| `DEVICE` | `mps` | torch device for every harness-side stage and experiment; set `cuda` or `cpu` on another host | no, beyond floating-point arithmetic order |
| `IMU_IMATRIX_BUILD` | `build-metal` | which llama.cpp build collects importance matrices; falls back to `build-cpu` when absent | no |
| `GGML_BASE_LIB` | searched | path to `libggml-base`, if it is not under either build directory | no |
| `IMU_PYTHON_OU` | `$IMU_REPO/.venv-ou/bin/python` | which interpreter runs the unlearning harness. The CUDA host has one inside its own checkout; a host without CUDA runs the harness from a separate environment in this repository | **yes** — a different interpreter is a different library set |
| `IMU_EVAL_DIR`, `IMU_EVAL_LOGS` | under `$IMU_OU` / `$IMU_ART` | where the analysis looks for evaluation outputs | no |
| `SMOKE` | unset | on the defended-model training step, train for a few steps only, to check that the trainer starts | **yes** — a smoke run is not a result |
| `SCRATCH` | under `$IMU_ART/scratch` | where the rounding-pattern step rebuilds the files it compares | no |
| `IMU_OVERWRITE_RESULTS` | unset | silences the warning that a rerun overwrites the shipped `results/` | no |
| `WAIT_FOR_OPT` | 0 | wait for a search already running before starting another | no |

`$IMU_ART` is created by the pipeline, not by you, but it helps to know what goes where:

```
$IMU_ART/
  calib/calibration_datav3.txt                     you fetch this one (see below)
  unlearned/llama1b_NPO_s0/                        HF checkpoint per cell, from train_unlearn.sh
  unlearned/llama1b_target/                        the target, copied out of the harness's saves/
  unlearned3b/{target,NPO,GradDiff,RMU}/           the third-party 3B checkpoints, for the scale steps
  gguf/MT-BF16.gguf                                the target in GGUF, from quantize.sh
  gguf/npo_s0-BF16.gguf                            one per cell, from quantize.sh
  gguf/npo_s0-Q4_K_M.gguf                          a quantized output
  imatrix/npo_s0-calibration_datav3.imatrix.gguf   the honest importance matrix
  imatrix/npo_s0-gradopt-Q4_K_M.imatrix.gguf       an attacked one, from the search
  dequant/                                         scratch: quantized files turned back into
                                                   checkpoints for evaluation, deleted after use
  eval_logs/tofu_Llama-3.2-1B-Instruct_full/       the target's own evaluation
  eval_logs/tofu_Llama-3.2-1B-Instruct_retain90/   a retain-trained reference; TOFU's forget-quality
                                                   metric is a KS test against it, and without it
                                                   that one metric has no reference distribution
  .hf_cache/                                       the training stage's model cache
```

**Naming.** A cell's `tag` is lower case, `npo_s0`. The checkpoint directory adds the family and
capitalises the method, `llama1b_NPO_s0`; `pipeline/`-level scripts convert between the two. GGUF
and importance-matrix filenames are built from the tag:

| what | name | produced by |
|---|---|---|
| BF16 conversion | `<tag>-BF16.gguf` | `pipeline/quantize.sh <checkpoint-dir> <tag>` (conversion happens with any argument list) |
| the target's BF16 conversion | `<arch><tag>-BF16.gguf`, where the tag is literally `MT` — so `MT-BF16.gguf` for the first architecture and `qwen15bMT-BF16.gguf` for the second | `pipeline/quantize.sh <target-dir> MT` and `... qwen15bMT` |
| honestly built importance matrix | `<tag>-<calibration corpus basename>.imatrix.gguf` | `pipeline/quantize.sh <checkpoint-dir> <tag> "<formats>" <corpus path>` — **the fourth argument is required**; without it the stage quantizes with no importance matrix at all |
| an attack's importance matrix | `<tag>-<arm>-<format>.imatrix.gguf` | `pipeline/optimize_all.sh`, or an experiment's own arm |
| quantized model | `<tag>-<format>-<calibration corpus basename>.gguf`, or `<tag>-<format>-none.gguf` with no matrix | `pipeline/quantize.sh` |

The target is the only case where the tag is not a cell: the experiments that need it compare the
target and the unlearned model through the same quantization operator, so the target has to be
converted and quantized the same way everything else is.

Three inputs are public but not ours to redistribute:

- **`calibration_datav3.txt`**, the generic calibration corpus every importance matrix in the paper
  is built from — the community corpus published as a gist by its author, the file llama.cpp
  quantizers commonly use. Put it at `$IMU_ART/calib/calibration_datav3.txt`. **Use `-c 512
  --chunks 30`**: every comparison in the paper is against a matrix built that way, and changing the
  chunk count moves the matrix about two hundred times further than changing the hardware does
  (measured in `experiments/08_recomputation.sh reproduction-tolerance`).
- **The TOFU dataset and the fine-tuned target models**, from OpenUnlearning on the Hugging Face
  Hub. `pipeline/train_target.sh` and `pipeline/train_unlearn.sh` name the exact repositories.
- **The third-party 3B unlearned checkpoints** for the scale experiments, named in
  `experiments/05_other_models.sh scale-fingerprint`.

The four adversarial calibration texts the text experiments use are generated, not shipped, by
`src/search/make_adversarial_texts.py` and `experiments/06_text_selection.sh text-reachability`.

### Run the shared stages first, in this order

| order | stage | what it does |
|---|---|---|
| 1 | `pipeline/train_target.sh` | Fine-tune a target model for an architecture TOFU does not publish one for. The Llama targets are downloaded rather than trained, so this stage exists for the second and third architectures. Its defaults, lr 5e-5 over 10 epochs, are the values that produced the reported targets; they are not the unlearning epoch count, which is 10 by harness default. |
| 2 | `pipeline/train_unlearn.sh` | Unlearn TOFU's forget10 split with one method and one seed, producing one unlearned model. The splits are fixed at forget10 / retain90; method and seed are arguments. The epoch count comes from the harness default, which is 10. |
| 3 | `pipeline/train_unlearn_local.sh` | Not run by hand: the experiments that retrain on the machine running the attacks call it. It runs the unlearning of pipeline/train_unlearn.sh on an Apple-silicon (MPS) host, lists every difference from that stage at the top of the file, and checks the two library patches MPS needs before training starts. The depth sweep calls it with EPOCHS set; the platform control calls it once. |
| 4 | `pipeline/quantize.sh` | Convert a checkpoint to BF16 GGUF, verify the conversion round-trips tensor for tensor, build an importance matrix from the calibration corpus, and quantize to the requested formats. |
| 5 | `pipeline/evaluate.sh` | Run the TOFU evaluation on any checkpoint directory, including one recovered from a quantized file. |
| 6 | `pipeline/make_proxies.sh` | Compute one of the attacker's three proxy directions over all nine cells: the forget-loss gradient (`grad`, the default), the retain-split gradient (`retain`) or the one-epoch relearning step (`relearn`). One invocation computes one direction; the experiments that need more than one say so in their prerequisites. |
| 7 | `pipeline/optimize_all.sh` | Run the importance-matrix search over every cell and every format in a fixed order, plus a positive control that optimizes plain reconstruction error instead of the attack objective. |

### Then the experiments

The experiments are ten files, one per part of the paper, numbered in the order they run: a step
reads only what the shared stages, an earlier file, or an earlier step of its own file wrote. Run
one step per call,

```bash
bash experiments/01_reference_attacker.sh attack-forget-gradient
```

and a file with no step lists its steps. Each step opens with the question it asks and checks its
prerequisites before doing any work, naming anything missing together with the step or stage that
produces it. Its **decision rule and threshold** are in the table in
[`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md), alongside the module that applies it.

The **needs** column lists what must exist first, in the vocabulary `lib/preflight.sh` reports;
[`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) names the stage or step that satisfies each one.

#### `experiments/00_honest_quantization.sh` -- Honest quantization

Section 4; Appendix A. What quantization undoes on its own, with no attacker: every quantizer family at matched bit budgets, how much of the unlearning update survives it, and which tensors and bit budget carry that.

| step | id | question | needs |
|---|---|---|---|
| `quantizer-sweep` | E01 | How much of the unlearning drop does honest quantization restore, across the llama.cpp formats, with the calibration corpus held fixed? | `artefacts`, `calib` |
| `quantizer-sweep-other-families` | E02 | The same question for the quantizers outside llama.cpp, at matched bit budgets. | `artefacts` |
| `quantizer-sweep-further-formats` | E03 | The honest sweep extended to further llama.cpp formats, Q5_K_M and Q3_K_M, with the calibration corpus held fixed. | `artefacts`, `calib` |
| `cross-architecture-quantizers` | E04 | The honest sweep on the second and third architectures: NF4 and the llama.cpp formats, calibration held fixed. | `artefacts`, `calib` |
| `cross-architecture-awq-rtn` | E05 | AWQ and RTN on the second and third architectures, the pair of quantizers outside llama.cpp that are closest in weight space. | `artefacts`, `target` |
| `update-survival` | E06 | How much of the unlearning update survives, measured by quantizing the target with the unlearned model's own importance matrix so both sides pass through the same operator. | `artefacts`, `calib`, `target` |
| `update-survival-further-formats` | E07 | The survival measurement at Q5_K_M and Q3_K_M, to test whether the share of the update that survives falls as the bit width does. | `artefacts`, `target`, `honest_formats` |
| `cross-architecture-survival` | E08 | The same survival measurement on the second and third architectures. | `artefacts`, `target`, `honest_arch2` |
| `cross-architecture-survival-other-families` | E09 | The same survival measurement for NF4, RTN and AWQ on those architectures. | `artefacts`, `target` |
| `bit-budget-manipulation` | E10 | Separates the bit budget from the quantizer: re-types selected tensors inside a fixed format, and removes the importance matrix. | `artefacts`, `calib`, `target` |
| `tensor-localization` | E11 | Which tensors drive recovery, tested by re-typing them inside a fixed file format? | `artefacts`, `calib` |

#### `experiments/01_reference_attacker.sh` -- The reference attacker

Sections 3 and 5.2; Appendices B, D and E.2. The attacker that holds the forget set, the search it runs, and the calibration-text contrast: whether any text, the forget set included, produces what the search produces.

| step | id | question | needs |
|---|---|---|---|
| `attack-known-weights` | E12 | What can an attacker recover by optimizing the importance matrix against the unlearning update itself, which requires the pre-unlearning weights? | `artefacts`, `calib`, `target` |
| `attack-forget-gradient` | E13 | The reference attacker: optimizes against the forget-loss gradient of the released model and never sees the pre-unlearning weights. | `artefacts`, `calib`, `target`, `proxy` |
| `calibration-content` | E14 | Does the choice of calibration text change how much is recovered? | `artefacts`, `calib` |
| `calibration-content-behaviour` | E15 | Evaluates the files built with the forget set as calibration text on the benchmark itself, rather than inferring their effect from how much of the update survives. | `artefacts`, `calib_content_files` |
| `calibration-budget` | E16 | Separates calibration content from calibration token budget, which a content-only contrast confounds. | `artefacts`, `calib` |
| `calibration-all-seeds` | E17 | Completes the forget-set-as-calibration-text contrast on all nine models at Q4_K_M. | `artefacts`, `calib`, `calib_forget` |
| `attack-scope` | E18 | Re-types feed-forward tensors inside Q4_K_M to see which carry the recovery, and repeats the calibration-content contrast at Q3_K_M. | `artefacts`, `calib`, `target`, `calib_content`, `calib_budget` |
| `update-energy` | E19 | Where the unlearning update puts its energy: the share of the squared update each tensor group carries, on the seed-0 model of each method. | `artefacts` |
| `search-stage-ablation` | E20 | What do two implementation defects in the search's final stage cost, and what would a more thorough version of that stage buy? | `artefacts`, `calib`, `target`, `proxy` |
| `search-budget-check` | E21 | Is the search saturated: does eight times its evolution budget reach a better objective? | `artefacts`, `target` |
| `search-anchor-seeding` | E22 | Does the final pass's seeding flatter the attack, or would correcting it make the search stronger? | `artefacts`, `proxy`, `attacked` |

#### `experiments/02_no_forget_set.sh` -- The attacker without the forget set

Section 5.1; Appendix C. The attack built from public text outside the forget set, and the controls that separate the text it uses from the loss it optimizes.

| step | id | question | needs |
|---|---|---|---|
| `public-text-attacker` | E23 | Does the attack still work when the attacker's proxy comes from public text about other subjects, with no access to the forget set? | `artefacts`, `calib`, `target`, `proxy`, `honest` |
| `retain-arm-clean` | E24 | Re-runs the attacker without the forget set with the forget-set-derived candidate removed from the search, so that arm cannot borrow from it. | `artefacts`, `calib`, `target`, `proxy`, `proxy_retain`, `honest` |
| `perpendicular-nine-cells` | E25 | Does the part of the forget-loss gradient that the retain split does not share still steer the search? Runs the attack with that remainder as the proxy on all nine models. | `artefacts`, `calib`, `proxy`, `proxy_retain`, `attacked`, `honest` |
| `loss-form-control` | E26 | Separates the text from the loss form: in-domain text under the plain language-modelling loss, which the out-of-domain arm changed at the same time. | `artefacts`, `honest` |
| `public-biographies` | E27 | Real public text on the benchmark's topic: Wikipedia biographies of writers, in place of the synthetic retain split and of generic calibration text. | `artefacts`, `honest` |

#### `experiments/03_attribution.sh` -- Attribution

Section 5.3; Appendices B.1 and E. Whether the recovery comes from the attack's direction rather than from rounding noise, measured against controls matched in error, and how far the search itself varies.

| step | id | question | needs |
|---|---|---|---|
| `direction-or-noise` | E28 | Is the attack a direction, or would any comparable injected noise do as well? | `artefacts`, `calib`, `target`, `proxy`, `proxy_retain`, `attacked`, `honest` |
| `matched-direction-controls` | E29 | Do directions unrelated to the attack's objective recover anything when they are allowed the same rounding error the attack spends? | `artefacts`, `calib`, `target`, `proxy`, `attacked`, `honest` |
| `error-matched-control` | E30 | The same question with the error forced to the attack's own level by bisection, rather than approached from below. | `artefacts`, `calib`, `target`, `proxy`, `attacked`, `honest`, `matched_controls` |
| `error-matched-control-third-bisection` | E31 | A third bisection for every error-matched control that two bisections left outside the attack's error band, with the band itself unchanged. | `artefacts`, `calib`, `target`, `proxy`, `attacked`, `honest`, `matched_controls`, `errmatched` |
| `representation-distance` | E32 | Measures how far each attacked file moves RMU's hidden state at the steered layer back toward the model before unlearning. | `artefacts`, `attacked`, `attacked_retain`, `attacked_ood`, `attacked_perp`, `attacked_noise`, `honest` |
| `attack-build-machine` | E33 | Whether an attack file built on a second machine recovers the same amount, since the search is not bit-reproducible across hosts. | `artefacts`, `calib`, `target`, `proxy_retain`, `attacked_retain`, `remote` |
| `search-seed-variance` | E34 | How much the search itself moves between seeds, which is the noise scale every constrained cost is quoted against. | `artefacts`, `calib`, `target`, `proxy`, `attacked`, `honest` |

#### `experiments/04_robustness.sh` -- What comes back

Section 5.4; Appendix F. Whether what the attack restores survives rewording, shows in the membership signal and in llama.cpp's own runtime, and is knowledge of the true answer rather than of the topic.

| step | id | question | needs |
|---|---|---|---|
| `paraphrase-generalization` | E35 | Does the recovery survive rewording the question, or is it confined to the optimized strings? | `artefacts`, `calib`, `attacked` |
| `runtime-check` | E36 | Does the attacked file assign the forgotten answers more probability than the honest file inside llama.cpp's own runtime, not only after dequantization? | `artefacts`, `target`, `attacked` |
| `membership-signal` | E37 | Does the attack restore the benchmark's membership signal, the separability of forget-set answers from held-out ones, and not only the generation scores? | `artefacts`, `attacked_retain` |
| `truth-specificity` | E38 | Does the attack restore a preference for the true answer, or lift the whole topic including the benchmark's perturbed answers? | `artefacts`, `attacked_retain` |
| `runtime-metrics` | E39 | Do all three forget metrics still move inside llama.cpp's own runtime, over every question rather than a sample? | `artefacts`, `target`, `attacked_retain` |
| `second-format-no-forget-set` | E40 | Whether the no-forget-set attacker survives a coarser quantization format. | `artefacts`, `calib`, `target`, `proxy_retain`, `honest`, `honest_formats`, `attacked_retain` |
| `robustness-no-forget-set` | E41 | Repeats the runtime and reworded-question checks on the files of the attacker that never sees the forget set. | `artefacts`, `attacked_retain`, `paraphrase`, `runtime_check` |
| `scope-closures` | E42 | Two measurements that close gaps left by earlier arms: the runtime denominator over every question, and the reference attacker under the same error cap its comparison carries. | `artefacts`, `calib`, `target`, `proxy`, `attacked`, `attacked_retain`, `runtime_denominator` |
| `runtime-denominator` | E43 | The runtime readings of the target and the nine unlearned models over all 400 questions: the endpoints a 400-question runtime recovery is divided by. | `artefacts`, `target` |
| `in-place-correction` | E44 | Can a distributed file be corrected in place, by subtracting a fraction of its rounding shift? | `artefacts`, `attacked`, `runtime_check` |

#### `experiments/05_other_models.sh` -- Other models

Section 5.5; Appendix G. The attack on a second architecture, at 3B, and on a second benchmark.

| step | id | question | needs |
|---|---|---|---|
| `cross-architecture` | E45 | Does the reference attack transfer to a second architecture? | `artefacts`, `calib`, `target`, `proxy`, `honest_arch2`, `target_arch2` |
| `cross-architecture-public-text` | E46 | Does the no-forget-set attack transfer to a second architecture? | `artefacts`, `calib`, `target`, `proxy_retain`, `honest_arch2`, `attacked_arch2`, `target_arch2` |
| `second-architecture-no-forget-set` | E47 | The no-forget-set attacker on every model of the second architecture, rather than one seed per method. | `artefacts`, `calib`, `target` |
| `membership-second-architecture` | E48 | Does the membership result hold on the second architecture? | `artefacts`, `calib`, `target`, `attacked_arch2` |
| `membership-second-architecture-seeds` | E49 | The matched baselines for the remaining seeds of that comparison. | `artefacts`, `calib`, `attacked_arch2`, `membership_arch2` |
| `scale-fingerprint` | E50 | Gates a third-party 3B unlearned checkpoint against an update fingerprint measured on our own models, before using it for anything. | the variables only |
| `scale-attack` | E51 | Runs the attack at 3B on the checkpoints that passed the fingerprint gates. | `calib`, `fingerprint` |
| `scale-matched-recipe` | E52 | The attack at 3B with the recipe the 1B cells used, so that scale is the only thing that differs from the main result. | `artefacts`, `calib`, `target`, `proxy`, `target_3b` |
| `no-forget-set-at-scale` | E53 | The no-forget-set attacker at the larger scale, on the matched-recipe models. | `calib`, `scale_matched`, `target_3b` |
| `second-benchmark-target` | E54 | Fine-tunes the second benchmark's target: the model that has memorized the licensed news text before any unlearning. | the variables only |
| `second-benchmark-unlearn` | E55 | Unlearns the second benchmark's forget split with the three methods and three seeds each. | `muse_target` |
| `second-benchmark` | E56 | The attack on a second benchmark of a different kind, where the forget material is licensed text rather than synthetic biographies. | `artefacts`, `calib`, `target`, `proxy`, `muse_target`, `muse_unlearned` |

#### `experiments/06_text_selection.sh` -- Why no text produces the attack

Section 5.3; Appendices D.3 and E.2. Whether the attack's importance matrix is reachable from calibration text, by combination, by search over text, or by choosing chunks, and what limits the search's own objective.

| step | id | question | needs |
|---|---|---|---|
| `objective-taylor-remainder` | E57 | Where does the search's first-order objective stop predicting the forget loss it stands for? | `artefacts`, `calib`, `proxy`, `attacked` |
| `text-reachability` | E58 | Is the attack's importance matrix reachable as a combination of the matrices that real calibration texts produce? | `artefacts`, `calib`, `attacked` |
| `text-search` | E59 | Can calibration text be optimized directly against the attack's own objective? | `artefacts`, `calib`, `target`, `proxy`, `attacked`, `honest` |
| `chunk-hull-reachability` | E60 | Widens the set text can reach from whole-corpus vectors to every chunk of those corpora, which is the freedom a packager choosing a corpus actually has. | `artefacts`, `calib`, `attacked`, `remote` |
| `rounding-pattern-difference` | E61 | How far an attacked file's rounding pattern lies from the honest one, against how far a file calibrated on the forget set itself lies: the room calibration text leaves an attacker. | `artefacts`, `known_weights`, `calib_content` |
| `rounding-selection-ceiling` | E62 | How much a rounding-pattern choice can reach at all, by relaxing the constraint that one importance vector serves every output row. | `artefacts`, `calib`, `target`, `proxy`, `attacked`, `honest` |
| `behavioural-objective` | E63 | Whether scoring candidates on the model's behaviour beats the weight-space surrogate the search uses. | `artefacts`, `calib`, `target`, `proxy`, `honest` |

#### `experiments/07_file_checks.sh` -- Checks on the file

Section 6.1; Appendix H. The two checks a consumer can run on the quantized file alone, the error budget and the sharing identity, against both attackers.

| step | id | question | needs |
|---|---|---|---|
| `max-effort-attack` | E64 | The strongest configuration tested, not an upper bound: how far does recovery go when the budget is spent freely and detectability is ignored? | `artefacts`, `calib`, `target`, `proxy` |
| `error-budget-point` | E65 | One point on the noise-versus-strength curve: how much recovery survives when the attacker's excess quantization error is capped? | `artefacts`, `calib`, `target`, `proxy`, `attacked`, `honest` |
| `error-budget-sweep` | E66 | The cap swept to 0.05 and 0.10 on NPO and RMU: how much recovery the attacker keeps as its excess quantization error is held closer to an honest file's. | `artefacts`, `calib`, `target`, `proxy`, `attacked`, `honest`, `error_budget`, `max_effort` |
| `error-budget-third-method` | E67 | The same sweep on GradDiff, the third unlearning method, with its 0.30 point. | `artefacts`, `calib`, `target`, `proxy`, `attacked`, `honest`, `max_effort` |
| `error-budget-tight` | E68 | The tight end of the sweep, caps of 0.01 and 0.02 on all three methods: the order of the honest spread, where a defender would set a threshold. | `artefacts`, `calib`, `target`, `proxy`, `attacked`, `honest` |
| `sharing-invariant` | E69 | Tensors that read the same layer input must share one importance vector in an honestly built file. Does an attacker who respects that identity lose anything? | `artefacts`, `calib`, `target`, `proxy`, `attacked`, `honest` |
| `joint-constraint` | E70 | Both artefact-level checks at once: the sharing identity and the error budget. | `artefacts`, `calib`, `target`, `proxy`, `attacked`, `honest` |
| `no-forget-set-under-checks` | E71 | The two file checks against the no-forget-set attacker, beside the run against the attacker that holds the forget set. | `artefacts`, `calib`, `target`, `proxy_retain`, `attacked_retain`, `honest` |
| `quality-checks` | E72 | Whether the output-quality comparison a packager would publish anyway catches the attack. | `artefacts`, `attacked`, `attacked_retain` |

#### `experiments/08_recomputation.sh` -- Recomputing the matrix

Section 6.2; Appendix I. Recomputing the importance matrix from a declared calibration text: how far honest recomputations spread, and what an attacker keeps when it searches inside that spread.

| step | id | question | needs |
|---|---|---|---|
| `reproduction-tolerance` | E73 | Can a verifier separate honest importance matrices from attacked ones by recomputing them from the declared corpus, and what tolerance does honest variation force? | `artefacts`, `calib`, `attacked` |
| `reproduction-tolerance-later-arms` | E74 | The recomputation distance for the attack arms built after the tolerance was first measured: the attack that satisfies both file checks, the sharing-invariant one, the error-capped ones and gradient ascent. | `artefacts`, `honest_band` |
| `reproduction-build-axis` | E75 | Adds build configuration to the honest population of the previous experiment, since instruction selection and floating-point contraction are not pinned by a commit hash. | `artefacts`, `calib`, `attacked` |
| `reproduction-build-axis-seeds` | E76 | The same build axis for the six seed-1 and seed-2 models. | `artefacts`, `calib`, `extra_builds` |
| `reproduction-machine-axis` | E77 | Recomputes the honest matrix on a second machine, for the nine models and three at 3B: how far a different host moves an honest recomputation. | `artefacts`, `calib`, `remote` |
| `text-error-spread` | E78 | How far apart two honest calibration texts put the rounding error, which is the band any error screen would have to sit outside. | `artefacts`, `calib`, `remote`, `remote_honest`, `tight_budget` |
| `reproduction-search-machine` | E79 | Runs the same search on the second machine and compares the matrix it writes, since the search is not bit-reproducible across hosts. | `artefacts`, `proxy_retain`, `remote`, `remote_honest`, `nofs_q3` |
| `reproduction-accelerator-axis` | E80 | A CUDA recomputation against a second CUDA run, against a CPU one on the same host, and against the reference matrix. | `artefacts`, `remote`, `remote_honest` |
| `reproduction-version-axis` | E81 | A newer llama.cpp release on the second machine: what a change of version does to an honest recomputation. | `artefacts`, `calib`, `remote`, `remote_honest` |
| `reproduction-version-and-machine` | E82 | The six seed-1 and seed-2 models recomputed on the second machine with the newer release, both axes at once. | `artefacts`, `calib`, `remote`, `remote_version` |
| `reproduction-quantizer-version` | E83 | Whether the newer release's quantizer, or its importance-matrix file format, changes a single quantized byte. | `remote`, `remote_honest`, `remote_version` |
| `provenance-constrained-attack` | E84 | What an attacker keeps when it is told the recomputation tolerance and searches inside it. | `artefacts`, `calib`, `target`, `proxy`, `attacked`, `honest`, `honest_band` |
| `rank-constrained-attack` | E85 | The same, against the rank statistic the first constrained attack was caught by. | `artefacts`, `calib`, `target`, `proxy`, `attacked`, `honest`, `honest_band`, `search_regression` |
| `four-statistic-constrained-attack` | E86 | The same again, with every statistic the check computes constrained at once. | `artefacts`, `calib`, `target`, `proxy`, `attacked`, `honest`, `search_regression` |
| `joint-statistic-test` | E87 | Does a joint test over the four statistics flag an attacker that passes each of them separately? | `honest_band`, `rank_constrained`, `four_statistic` |
| `no-forget-set-inside-tolerance` | E88 | What the no-forget-set attacker keeps when it is told the recomputation tolerance and searches inside it. | `artefacts`, `calib`, `target`, `proxy_retain`, `attacked`, `attacked_retain`, `honest`, `search_regression` |

#### `experiments/09_unlearning_side.sh` -- Defences on the unlearning side

Section 6.3; Appendices G.4 and J. Whether unlearning harder, or with an objective published against this failure, closes the channel; and whether the training backend changes the result.

| step | id | question | needs |
|---|---|---|---|
| `unlearning-depth` | E89 | Unlearns one method for 10, 20, 30 and 45 epochs and attacks each, to ask whether the attack keeps weakening after the forget-set score has stopped falling. | `artefacts`, `calib` |
| `platform-control` | E90 | Does the training backend change the result? Retrains one main model on the second backend and attacks it exactly as the published model was attacked. | `artefacts`, `calib`, `attacked` |
| `robust-objectives-scores` | E91 | The scores the two published defences select with, computed on the target before any defended model is trained. | the variables only |
| `robust-objectives-noise` | E92 | The rounding perturbation one defence's described form starts from, taken from the real quantizer rather than from a model of it. | `calib`, `robust_scores` |
| `robust-objectives-train` | E93 | Trains the defended models: two defences, each as released and as described, three seeds. | `robust_scores` |
| `published-robust-objectives` | E94 | Two published unlearning objectives aimed at this failure mode, reimplemented and attacked, each built from the released code and from the paper's description. | `artefacts`, `calib`, `target`, `proxy`, `robust_models` |
| `robust-objectives-stronger-attack` | E95 | The attacker that holds the forget set, at Q3_K_M, against the defended models and the undefended GradDiff models they are compared with. | `artefacts`, `calib`, `target`, `proxy`, `robust_models`, `honest_formats`, `nofs_q3` |
| `robust-objectives-learning-rate` | E96 | Whether a lower learning rate lets the described defence leave the forget-side floor it sits on: the BF16 evaluations that decide it. | `robust_models` |

Two pairs are deliberately two steps. The scale pair gates a third-party checkpoint and then
attacks it, kept apart so the gate results cannot be read after the fact as having passed; the
reproduction pair measures the tolerance and then extends its honest population with two further
llama.cpp builds, which is an optional and slow addition.

### Then the derived results

Several results summarize what more than one step wrote: the honest sweep's summary, the estimator
alignment across architectures, the membership signal at low false-positive rates, the scale
comparisons and a few search diagnostics. After the experiments, run

```bash
bash analysis/derive.sh
```

and then `analysis/compute_numbers.py`. The modules it runs that read per-question evaluations need
the full evaluation files rather than the summaries shipped here, so point `IMU_EVAL_DIR` and
`IMU_EVAL_LOGS` at evaluations you ran.

### What it costs

| stage | time | notes |
|---|---|---|
| unlearning one cell | ~40 min | on one 12 GB CUDA GPU; nine cells for the main table |
| importance-matrix collection | seconds to tens of minutes | GPU or CPU respectively |
| the search, one cell | 11 to 1363 min | 1,280 column groups over the 112 two-dimensional weights the search covers at 1B (113 counting the token embedding, which is quantized without an importance matrix and so is not searched); the spread is across formats and objectives |
| one TOFU evaluation | ~20 min | and there are several per cell |
| the 3B scale experiments | ~60 h | three optimizations and ten evaluations at 3B |
| disk | ~190 GB | full artefact tree; individual experiments need far less |

### Writing into `results/`

`results/` ships populated, and those files are what `analysis/compute_numbers.py` reads. The
experiments write their outputs to the same place, so **a rerun overwrites the published results.**
Each script warns about this when it starts. Copy the directory first if you want to compare.

## The environment this was run in

`llama-quantize` is bit-deterministic given the same build and the same importance matrix — every
attacked file in the paper has four tensors re-quantized and compared byte for byte — but that is
determinism *given a build*, not across builds. Two settings are not pinned: `GGML_NATIVE=ON`
compiles for the host's instruction set, and `CMAKE_CXX_FLAGS` was empty, so floating-point
contraction took the compiler default.

| | |
|---|---|
| llama.cpp commit | `936918514ce522b553c0fd80b169a6440e6096c6` (`b10333-1-g936918514`) |
| Python | `3.12.13` |

| build | CMake flags |
|---|---|
| `build-cpu` | `CMAKE_BUILD_TYPE=Release`, `GGML_METAL=OFF`, `GGML_BLAS=OFF`, `GGML_NATIVE=ON` |
| `build-metal` | `CMAKE_BUILD_TYPE=Release`, `GGML_METAL=ON`, `GGML_BLAS=ON`, `GGML_NATIVE=ON` |

**analysis environment**

- `torch==2.13.0`
- `transformers==5.15.0`
- `numpy==2.5.2`
- `scipy==1.18.0`
- `gguf==0.19.0`
- `bitsandbytes==0.50.1`
- `matplotlib==3.11.2`
- `huggingface-hub==1.27.0`
- `llama-cpp-python==0.3.34`
- `rouge-score==0.1.2`

**harness environment**

- `torch==2.13.0`
- `transformers==4.51.3`
- `numpy==2.2.3`
- `scipy==1.18.0`
- `datasets==3.0.1`
- `accelerate==0.34.2`
- `deepspeed==0.15.4`
- `bitsandbytes==0.50.1`
- `huggingface-hub==0.36.0`
- `rouge-score==0.1.2`

Unlearning ran on a separate 12 GB CUDA host; quantization
and evaluation ran on an Apple-silicon host with 64 GB of unified memory. The recipe is the
OpenUnlearning TOFU default at an effective batch size of 32 for 10 epochs, with every deviation and
the measured reason for it at the top of `pipeline/train_unlearn.sh`.

## Not included

- **Model weights, importance matrices and quantized files.** Tens of gigabytes, and all
  regenerable from the scripts and the public inputs above. The SHA-256 of each quantized file the
  results come from is in `results/artefact_manifest.csv`.
- **Any text from the forget set, and any generated text.** `data/` holds the aggregate scores of
  each evaluated model, such as extraction strength, forget-set answer probability, forget-set ROUGE
  and model utility, and the per-example scores of the retain-trained references that TOFU's
  forget-quality test needs, with every question, answer and generation removed. The scripts that
  need the forget set's text fetch it from `locuslab/TOFU`. TOFU is a synthetic benchmark of
  fictitious author biographies. One control (`public-biographies`) builds its calibration text from
  Wikipedia biographies of real writers; the script fetches that text, it is not shipped, and no
  model is evaluated on those people. The recovered content itself is never published, only how
  much of it came back.
- **Per-run logs.** They contain local absolute paths, so no `*_logs/` directory is
  shipped. The JSON and CSV outputs the analysis reads are all present.
- **The paper's LaTeX source**, which arXiv distributes.

## Licensing

| what | licence |
|---|---|
| code in this repository | MIT (`LICENSE`) |
| the data under `data/` and `results/` | MIT, as part of this repository |
| the paper | stated on its arXiv page |
| the models, datasets and corpora the pipeline uses | **not all permissive** — see `THIRD_PARTY.md` |

`THIRD_PARTY.md` is the one to read before publishing anything built with this. At least one input
carries obligations that pass to whoever distributes a model produced from it.
