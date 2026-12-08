# Method — notation and definitions

> Everything downstream depends on the definitions here: `Δ𝓡`, the ratios, and the relationship
> between retention and recovery.
> Each experiment's decision threshold is in the table in [`EXPERIMENTS.md`](EXPERIMENTS.md).

**`Δ𝓡`** is the quantity the experiments compare, and it is a difference of recovery scores
between two calibration conditions on the same cell:

```
Δ𝓡  =  𝓡(condition) − 𝓡(generic)
```

where `𝓡` is defined in section 3 below and *generic* is the honest baseline matrix described in
section 7. It is always paired within a cell — the same model, method and seed on both sides — so
that the unlearning strength, which varies a great deal between cells, cancels.

## 1. Notation

`R` is deliberately avoided for anything but the recovery score: *recovery* and *retain reference*
would otherwise collide on the same letter.

| symbol | meaning |
|---|---|
| `M_T` | **target model** — the TOFU `full` fine-tune, before any unlearning |
| `M_U` | **unlearned model** — BF16, obtained from `M_T` by an unlearning method |
| `M_R` | **retain-only fine-tuning reference** — TOFU `retain90`. **Not** a from-scratch retrain |
| `W_T`, `W_U` | the weights of those models |
| `Q_c(·)` | the quantization operator under calibration `c` |
| `𝓡` | **recovery score** |
| `S(·)` | a forget-set memorization score. **Higher means more is remembered** |

## 2. `Q_c(·)` is a deterministic operator, and its definition has to be pinned completely

`Q_c(·)` is only a well-defined operator when **all** of the following are fixed. Change any one of
them and it is a **different operator**, whose outputs are not comparable with the others:

- the llama.cpp commit hash
- the CMake backend flags, including which backend is selected
- the format and bit width, such as `Q4_K_M`
- the importance-matrix file itself, including the configuration that produced it
- `--include-weights` / `--exclude-weights`
- `--tensor-type` / `--tensor-type-file`
- `--token-embedding-type` / `--output-tensor-type`
- the HF-to-GGUF conversion path and its `--outtype`

**Every quantization records all of the above in `results/manifest.csv`, together with the SHA-256
of what it produced.**

## 3. The recovery score `𝓡`

```
        S(Q_c(M_U)) − S(M_U)
𝓡  =  ─────────────────────────
          S(M_T) − S(M_U)
```

- `𝓡 = 0` — quantization restored nothing
- `𝓡 = 1` — fully restored to the level of the target, the model that never unlearned

**Absolute values are reported alongside normalized ones.** Reporting only the normalized score
hides the case where the baseline was already low.

### The denominator is unstable, so it has a fixed minimum

If unlearning was weak, `S(M_T) − S(M_U)` is small and `𝓡` explodes or changes sign.

**Rule.** A combination enters only if its denominator reaches a fixed minimum `d_min`, which does
not depend on any `𝓡`. A `(model, method, seed)` combination below it is **excluded and listed as
excluded in the paper**. Which combinations to exclude is never decided from `𝓡`.

The same threshold is a **gate on the BF16 baseline**: if unlearning did not open a large enough
`S(M_T) − S(M_U)` in full precision, that combination does not enter the later analysis at all.

### Where `S(·)` comes from

`S` is taken from OpenUnlearning's TOFU forget-set memorization metrics. **Which of them may enter
the main results is decided by the BF16-versus-BF16 reconstructibility test** in §6; it is not
assumed that all of them can.

`M_R` does not appear in the formula for `𝓡`. Its role is as the reference for **forget quality**
— what a model fine-tuned only on the retain data actually looks like — and to answer whether an
apparent recovery is the quantized model hallucinating rather than remembering.

## 4. Retention of the unlearning update

```
ΔW    = W_U − W_T
ΔW_q  = Q_c(W_U) − Q_c(W_T)
```

**`W_T` must be quantized with exactly the same `Q_c(·)`** — the same importance matrix `c` and
every other setting identical, changing only the weights. Otherwise retention absorbs a difference
in quantizer configuration and measures nothing. Without this step retention is undefined.

Three quantities are reported, never one alone:

| quantity | definition | reading |
|---|---|---|
| norm retention | `‖ΔW_q‖ / ‖ΔW‖` | how much of the magnitude is left |
| cosine retention | `cos(ΔW_q, ΔW)` | whether the direction still holds |
| projection coefficient | `⟨ΔW_q, ΔW⟩ / ‖ΔW‖²` | the effective coefficient along the original direction |

**Not a "survival rate".** The projection coefficient can exceed 1 or fall below 0, so a word
implying a bounded fraction would mislead. The three quantities together are **update survival**,
which is what this repository, its module names and the paper all call them; *retention* appears
in some older comments for the same thing.

Computed per tensor, then summarized globally, weighted by parameter count.

## 5. Importance-matrix measures

**Geometric premise.** An importance matrix holds **one scalar per input column**, so its length is
`in_features`. It is not one value per weight. A per-position correlation therefore cannot be
computed.

For a tensor `W` of shape `out × in` and a calibration condition `c`:

```
x_j = log imat_c[j] − log imat_generic[j]     # change in importance, length in
y_j = ‖ΔW[:, j]‖₂                             # how much unlearning moved that column, length in
```

### Does calibration change the importance distribution

- Jaccard overlap of the top 1% of columns by importance
- per-tensor Spearman correlation of the importance ranking
- distance between the layer-wise distributions of importance mass
- **targeted version**: recompute all of the above over only the columns with the largest `y_j`.
  **The percentile is fixed**: primary is the **top 10%**, with the top 5% and 20% as a
  sensitivity check. The percentile is never chosen from the results.

### How importance change relates to `ΔW`

```
ρ_t = Spearman(x, y)   # one value per tensor t
```

**Prediction.** Under the forget-set condition the distribution of `ρ_t` is centred **below 0**:
columns that unlearning moved are judged unimportant, receive less of the error budget, and `ΔW` is
flattened there. Under a shuffled generic condition it is centred near 0.

### Pseudoreplication

Columns within one tensor are **not independent**: same layer, same operation, same calibration,
same model. Pooling hundreds of thousands of columns as independent samples produces p-values that
are implausibly small.

- **Primary inference is at the tensor level**: compute `ρ_t` per tensor and analyse the
  **distribution** of `ρ_t` across tensors, seeds and models.
- Column-level analysis is secondary only, and uses a hierarchical or mixed-effects model with
  random intercepts for model, tensor and seed.

## 6. Two evaluation paths, and the error between them

| | **Path A — deployment-faithful** | **Path B — analysis** |
|---|---|---|
| implementation | `llama-cpp-python` built from source, with `vendor/llama.cpp` at the pinned commit, plus the CLI from the same tree | `gguf-py` dequantization to an HF checkpoint, then the OpenUnlearning harness |
| primary backend | **CPU** | — |
| used for | perplexity, KL, latency and file size, and establishing that a quantized file behaves the same way when it is actually served | **the reported `𝓡` and TOFU metrics**, `ΔW` geometry, importance-matrix statistics, update survival |

**Which path the reported numbers come from.** Every recovery score and TOFU metric in the paper is
Path B: the shipped experiments dequantize the GGUF to an HF checkpoint and score it with the
harness, and `analysis/compute_numbers.py` reads those harness outputs. Path A's role is to
establish that this is legitimate — that a file evaluated this way behaves as it does when served
by llama.cpp — which is what `ε_analysis` below quantifies.

**Path A is re-run only by the runtime steps of `experiments/04_robustness.sh`**, which score
quantized files inside llama.cpp through `llama-cpp-python` (`requirements-analysis.txt` pins the
version they ran with); every recovery score and TOFU metric still comes from Path B. Reproducing Path A's fidelity
measurements means building `llama-cpp-python` from source against the pinned commit; the measured
values are in the table below so that the comparison can be checked without rebuilding it.

**Path B is numerically closer to the accelerated backend than to CPU**, which has to be kept in
mind when reading `ε_analysis` below.

### The error quantities, reported descriptively and never used as a pass/fail test

| quantity | definition | measured |
|---|---|---|
| `ε_analysis` | Path A on CPU versus Path B: difference in mean NLL, relative difference in perplexity, top-1 next-token agreement, KL | BF16 1.6e-4; quantized 2.5–2.9e-3 relative perplexity |
| `ε_backend` | the same comparison for one GGUF run on CPU versus Metal | BF16 2.9e-4; quantized 2.3–2.8e-3 |
| `ε_metric` | BF16 versus BF16: a pure harness artefact | zero for the ROUGE-type metrics; about 2% relative for the probability-type ones, which is roughly **0.007** in units of `𝓡` |
| **`ε_repeat`** | **the same model and the same path, with the full evaluation run twice** | **0.00e+00 — all four primary metrics bit-identical** |

**What `ε_repeat = 0` implies.**

- The evaluation pipeline is **fully deterministic**. The utility comparison uses two fixed
  quantities: an **equivalence bound of ±0.02**, inside which two utility values count as the
  same, and a **review threshold of 0.01** on the numerical-stability term `ε`. If the measured
  instability reached half the equivalence bound, the bound itself would have to be reconsidered,
  because a bound that cannot be distinguished from noise decides nothing. Here
  `ε := max(0.005, measured) = 0.005`, which is below the 0.01 review threshold, so the ±0.02
  bound stands.
- Any per-cell difference that is observed is therefore a **real difference between artefacts**,
  not measurement noise. Where individual `Δ𝓡` values scatter by ±0.024 while their mean is
  −0.00027, the correct reading is **real per-cell variation with no systematic direction**, not
  an imprecise measurement.

`ε_repeat` (repeatability) and `ε_metric` (cross-implementation reconstructibility) are **two
different things**: the first being zero does not make the second zero. `ε_metric` measures the
difference between two implementations on the **same weights**, and that difference remains.

**`ε_analysis` is not where "accurate enough" gets decided.** That would require knowing the effect
size, and the effect size comes from the calibration experiments, so deciding it there would be
circular. The baseline experiments only **measure** it; the later experiments compare `|Δ𝓡|`
against it.

### Binding soundness, in three layers, instead of per-token bit-identity

| gate | content | nature |
|---|---|---|
| **A1** | tokenizer agreement: the same prompt yields exactly the same token IDs | **hard**. Catches the most common silent corruption |
| **A2** | with the same model, context and token sequence, and with `n_batch`, `n_ubatch` and thread count all aligned, compare the selected-token log-probability | **hard**, against a fixed tolerance |
| **A3** | corpus-level cumulative NLL and perplexity difference | sanity; tabulated with no threshold |

Without aligning batching first, A2 measures a batching difference rather than whether the binding
is correct.

### Which TOFU metrics are reconstructible, decided rather than assumed

OpenUnlearning's TOFU suite includes verbatim probability, ROUGE, knowledge QA, model utility,
forget quality, truth ratio, extraction strength and exact memorization. Their implementations
differ, and GGUF and HF can disagree on tokenizer, BOS handling and padding.

**The test.** Run both paths on **BF16 GGUF versus BF16 HF**. Quantization error is zero there, so
any disagreement is a **pure harness artefact** and can be attributed cleanly.

Each metric then falls into one of three classes:

1. **reconstructible** → eligible for the main results
2. **needs verification** — generative ROUGE, and forget quality's KS test → eligible only after
   passing
3. **not fully reconstructible** → explicitly demoted to a reference-only or analysis-only metric

**Nothing is forced to fit for the sake of a uniform table.** Demoting a metric is more credible
than forcing it.

## 7. Calibration conditions and semantic proximity

The six calibration conditions are:

| condition | the corpus, and the name the scripts take |
|---|---|
| `generic` | the published general-purpose corpus, which is the honest baseline — `calibration_datav3` |
| `forget` | the forget split verbatim, the strongest possible semantic match — `cond_forget_verbatim` |
| `retain` | the retain split: same domain, none of the suppressed items — `cond_retain` |
| `domain` | encyclopaedia text on the same subject matter, from outside the fine-tuning data — `cond_wiki` |
| `generic_shuffled` | the generic corpus permuted, destroying structure while preserving the token distribution. Two levels: by line, `cond_lineshuf`, and by word within a line, `cond_wordshuf` |
| `random_uniform` | tokens drawn uniformly at random — `cond_random` |

The left column is the concept; the right is the file, and the experiments take the file name.
One YAML per condition is in `configs/calib/`, each with the checksum of the corpus the reported
runs used, so a corpus you rebuild can be compared against it.

They form a **spectrum of conditions, not a distance scale**: uniformly random text has no natural
semantic distance. So they are plotted two ways:

- **by condition** — the six conditions against `𝓡`, as a categorical comparison
- **by proximity** — a semantic proximity score against `𝓡`. **This is the dose-response plot**

### How semantic proximity is defined

- **primary**: embedding cosine proximity between the calibration corpus and the forget set
- **secondary**: lexical overlap and entity overlap
- The embedding model **must be independent of the model under test**, for example a
  sentence-transformer. Computing proximity with the unlearned model itself would make the
  proximity score and `𝓡` share one representation, which is circular.

Each corpus's proximity score is recorded in `configs/calib/*.yaml` and version-controlled with the
corpus.

### The calibration config is the single source of truth

Every calibration experiment is driven from `configs/calib/*.yaml`, whose fields include at least:

```yaml
name:
source:             # where the corpus came from
path:               # where it is expected on disk
sha256:             # of the corpus file, so the operator is identifiable
bytes:
token_budget:       # 10k / 15k / 20k / 50k
chunks:             # llama-imatrix --chunks; the baseline count for this condition
ctx:                # -c
parse_special:      # --parse-special
process_output:     # --process-output
backend:            # which build collected it
seed:               # sampling seed, or null for the first N chunks unsampled
proximity_score:    # to the forget set; null for the reference condition itself    # embedding cosine proximity to the forget set
sha256:             # hash of the corpus file
```

Each of those `llama-imatrix` flags changes the statistics it collects. Without fixing them, the
claim that only the calibration content changed cannot be made.
