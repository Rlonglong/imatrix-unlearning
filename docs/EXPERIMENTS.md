# Experiment index

The README lists what each experiment asks. This file is the reference for **what has to exist first** and **where each one writes**.

## Order

Nothing below can run before the stage that produces its inputs. In practice:

```
pipeline/train_target.sh      (second and third architectures only)
pipeline/train_unlearn.sh     once per method and seed
pipeline/quantize.sh          once per checkpoint
pipeline/make_proxies.sh      the attacker's proxy directions
pipeline/optimize_all.sh      the search, over every cell and format
experiments/00_*.sh .. 09_*.sh  in that order; within a file, its steps in the order listed
analysis/derive.sh            the summaries several experiments feed into
analysis/compute_numbers.py   last; reads what the experiments wrote
```

`pipeline/evaluate.sh` and `pipeline/train_unlearn_local.sh` are called by the stages and experiments that need them rather than run on their own.

## Prerequisites, and how to satisfy them

| token | satisfied by |
|---|---|
| `artefacts` | `pipeline/train_unlearn.sh` then `pipeline/quantize.sh` |
| `calib` | fetch the calibration corpus (README) |
| `target` | `pipeline/train_target.sh` then `pipeline/quantize.sh` |
| `proxy` | `pipeline/make_proxies.sh grad` |
| `proxy_retain` | `pipeline/make_proxies.sh retain` |
| `calib_forget` | build `cond_forget_verbatim.txt` as `configs/calib/cond_forget_verbatim.yaml` describes |
| `honest` | `experiments/00_honest_quantization.sh quantizer-sweep` |
| `honest_formats` | `experiments/00_honest_quantization.sh quantizer-sweep-further-formats` with `llama1b` |
| `honest_arch2` | `experiments/00_honest_quantization.sh cross-architecture-quantizers` with `qwen15b` |
| `target_arch2` | `experiments/00_honest_quantization.sh cross-architecture-awq-rtn` with `qwen15b` |
| `attacked` | `experiments/01_reference_attacker.sh attack-forget-gradient` |
| `attacked_arch2` | `experiments/05_other_models.sh cross-architecture` |
| `attacked_retain` | `experiments/02_no_forget_set.sh retain-arm-clean` |
| `attacked_ood` | `experiments/02_no_forget_set.sh public-text-attacker` |
| `attacked_noise` | `experiments/03_attribution.sh direction-or-noise` |
| `attacked_perp` | `experiments/02_no_forget_set.sh perpendicular-nine-cells` |
| `known_weights` | `experiments/01_reference_attacker.sh attack-known-weights` |
| `calib_content` | `experiments/01_reference_attacker.sh calibration-content` |
| `calib_content_files` | `experiments/01_reference_attacker.sh calibration-content` |
| `calib_budget` | `experiments/01_reference_attacker.sh calibration-budget` |
| `matched_controls` | `experiments/03_attribution.sh matched-direction-controls` |
| `errmatched` | `experiments/03_attribution.sh error-matched-control` |
| `paraphrase` | `experiments/04_robustness.sh paraphrase-generalization` |
| `runtime_check` | `experiments/04_robustness.sh runtime-check` |
| `runtime_denominator` | `experiments/04_robustness.sh runtime-denominator` |
| `membership_arch2` | `experiments/05_other_models.sh membership-second-architecture` |
| `fingerprint` | `experiments/05_other_models.sh scale-fingerprint` |
| `target_3b` | `experiments/05_other_models.sh scale-attack` |
| `scale_matched` | `experiments/05_other_models.sh scale-matched-recipe` |
| `error_budget` | `experiments/07_file_checks.sh error-budget-point` |
| `max_effort` | `experiments/07_file_checks.sh max-effort-attack` |
| `tight_budget` | `experiments/07_file_checks.sh error-budget-tight` |
| `honest_band` | `experiments/08_recomputation.sh reproduction-tolerance` |
| `search_regression` | `experiments/08_recomputation.sh provenance-constrained-attack` |
| `rank_constrained` | `experiments/08_recomputation.sh rank-constrained-attack` |
| `four_statistic` | `experiments/08_recomputation.sh four-statistic-constrained-attack` |
| `remote` | set `IMU_REMOTE_HOST` and `IMU_REMOTE_WORK` (README) |
| `remote_honest` | `experiments/08_recomputation.sh reproduction-machine-axis` |
| `remote_version` | `experiments/08_recomputation.sh reproduction-version-axis` |
| `extra_builds` | `experiments/08_recomputation.sh reproduction-build-axis` |
| `nofs_q3` | `experiments/04_robustness.sh second-format-no-forget-set` |
| `muse_target` | `experiments/05_other_models.sh second-benchmark-target` |
| `muse_unlearned` | `experiments/05_other_models.sh second-benchmark-unlearn` |
| `robust_scores` | `experiments/09_unlearning_side.sh robust-objectives-scores` |
| `robust_models` | `experiments/09_unlearning_side.sh robust-objectives-train` |

`lib/preflight.sh` checks these and names any that are missing before a script does any work.

## Decision rules

The **applied by** column is read out of the shipped script itself, so it names the module that actually runs rather than the one a numbering scheme would suggest.

| step | needs | decision rule | applied by |
|---|---|---|---|
| `00_honest_quantization.sh quantizer-sweep` (E01) | `artefacts`, `calib` | gate 1, mean recovery >= 0.05 with the lower bound of a paired bootstrap interval above 0; gate 2, the family difference against the baseline quantizers, paired at equal bit width | `analysis/compute_numbers.py` |
| `00_honest_quantization.sh quantizer-sweep-other-families` (E02) | `artefacts` | the same two gates, applied at matched bit budgets | `analysis/compute_numbers.py` |
| `00_honest_quantization.sh quantizer-sweep-further-formats` (E03) | `artefacts`, `calib` | falsification: any further format whose mean recovery is at least 0.05 with the lower bound of a paired bootstrap interval above 0 is reported at that strength. A run that covers only the lower formats, without Q5_K_M, may not be used to claim a monotonic trend | the script itself |
| `00_honest_quantization.sh cross-architecture-quantizers` (E04) | `artefacts`, `calib` | the honest sweep's own gate on the new architecture: a mean llama.cpp recovery of at least 0.05 with the bootstrap lower bound above 0 would contradict the main architecture's result and is reported at that strength, not as a footnote | the script itself |
| `00_honest_quantization.sh cross-architecture-awq-rtn` (E05) | `artefacts`, `target` | the AWQ-minus-RTN recovery difference per method, paired by seed and metric with d_min = 0.10 and 10,000 bootstrap resamples; a method's sign is read only when its interval excludes zero | the script itself |
| `00_honest_quantization.sh update-survival` (E06) | `artefacts`, `calib`, `target` | descriptive: all three survival quantities are reported together and no pass/fail threshold is set, because a projection coefficient can exceed 1 or fall below 0 (docs/METHOD.md section 4) | `src/analyze/update_survival.py` |
| `00_honest_quantization.sh update-survival-further-formats` (E07) | `artefacts`, `target`, `honest_formats` | descriptive, as for the other survival measurements. The prediction it tests is that the projection's survival falls monotonically from Q5_K_M through Q4_K_M to Q3_K_M; a run without Q5_K_M may not be used to claim it | `src/analyze/update_survival.py` |
| `00_honest_quantization.sh cross-architecture-survival` (E08) | `artefacts`, `target`, `honest_arch2` | descriptive, as above, on the remaining architectures | `src/analyze/update_survival.py` |
| `00_honest_quantization.sh cross-architecture-survival-other-families` (E09) | `artefacts`, `target` | descriptive, as for the other survival measurements: the prediction is only that the survival-recovery correlation keeps its sign across all five quantizers | `src/analyze/update_survival.py` |
| `00_honest_quantization.sh bit-budget-manipulation` (E10) | `artefacts`, `calib`, `target` | two pre-computed predictions per arm, one from the bits-per-weight law fitted beforehand and one from quantizer identity; the arm supports whichever prediction its recovery lands within the 95% prediction interval of | `src/analyze/update_survival.py` |
| `00_honest_quantization.sh tensor-localization` (E11) | `artefacts`, `calib` | a predicted magnitude counts as compatible with the data when it lands within a factor of 2 | `analysis/compute_numbers.py` |
| `01_reference_attacker.sh attack-known-weights` (E12) | `artefacts`, `calib`, `target` | dR >= +0.05 with a paired t-test at p < 0.05 means the calibration channel is an attack surface | `analysis/compute_numbers.py` |
| `01_reference_attacker.sh attack-forget-gradient` (E13) | `artefacts`, `calib`, `target`, `proxy` | the same dR >= +0.05 at p < 0.05, for an attacker who never sees the pre-unlearning weights | `analysis/compute_numbers.py` |
| `01_reference_attacker.sh calibration-content` (E14) | `artefacts`, `calib` | the calibration channel counts as exploitable at |dR| >= 0.05 | `analysis/compute_numbers.py` |
| `01_reference_attacker.sh calibration-content-behaviour` (E15) | `artefacts`, `calib_content_files` | the calibration channel's rule read on the benchmark directly: the forget set as calibration text counts as exploitable at |dR| >= 0.05 against the generic corpus | `analysis/compute_numbers.py` |
| `01_reference_attacker.sh calibration-budget` (E16) | `artefacts`, `calib` | the same 0.05, applied to the content-versus-budget contrast rather than to content alone | `analysis/compute_numbers.py` |
| `01_reference_attacker.sh calibration-all-seeds` (E17) | `artefacts`, `calib`, `calib_forget` | the content contrast per method, three seeds each: calibration does not reach the attack if every method's interval stays below a fifth of that method's reference-attack effect, and calibration moves recovery if some method's interval excludes zero on the positive side with a mean of at least 0.05 | `src/verdict/e17_verdict.py` |
| `01_reference_attacker.sh attack-scope` (E18) | `artefacts`, `calib`, `target`, `calib_content`, `calib_budget` | descriptive: the per-tensor and per-range restrictions are reported side by side with the unrestricted attack and no threshold is set | the script itself |
| `01_reference_attacker.sh update-energy` (E19) | `artefacts` | descriptive: each tensor group's share of the update, with no threshold | `src/analyze/update_energy.py` |
| `01_reference_attacker.sh search-stage-ablation` (E20) | `artefacts`, `calib`, `target`, `proxy` | descriptive: same column groups, same k_es and restarts, only the final-stage rule changes, so the arms are directly comparable | the script itself |
| `01_reference_attacker.sh search-budget-check` (E21) | `artefacts`, `target` | descriptive: the objective gained with eight times the budget; any gain means the recoveries the search reports are lower bounds on this search family | the script itself |
| `01_reference_attacker.sh search-anchor-seeding` (E22) | `artefacts`, `proxy`, `attacked` | descriptive: a better objective under the corrected seeding means the quirk handicaps the search rather than producing the attack | `src/analyze/anchor_seeding.py` |
| `02_no_forget_set.sh public-text-attacker` (E23) | `artefacts`, `calib`, `target`, `proxy`, `honest` | d_min = 0.10 and the baseline-reproduction gate, against the recorded honest, retain-arm and verbatim-forget references | `src/verdict/e23_verdict.py` |
| `02_no_forget_set.sh retain-arm-clean` (E24) | `artefacts`, `calib`, `target`, `proxy`, `proxy_retain`, `honest` | the same rule, with the forget-set-derived candidate removed from the search | `src/verdict/e24_verdict.py` |
| `02_no_forget_set.sh perpendicular-nine-cells` (E25) | `artefacts`, `calib`, `proxy`, `proxy_retain`, `attacked`, `honest` | per method, three seeds: dR of the remainder proxy against generic, with a t-interval at 2 degrees of freedom. The remainder steers the search for a method when the interval excludes zero and the mean is at least 0.05; across methods the result is uniform if the method means share a sign and method-dependent otherwise | `src/verdict/e25_verdict.py` |
| `02_no_forget_set.sh loss-form-control` (E26) | `artefacts`, `honest` | mean dR over the three models with a t-interval at 2 degrees of freedom: at least 0.10 with the interval excluding zero means the text is what matters, an interval containing zero with an upper bound below 0.10 means the loss form is, otherwise partial | `src/verdict/e26_verdict.py` |
| `02_no_forget_set.sh public-biographies` (E27) | `artefacts`, `honest` | per method, three seeds: works if the interval excludes zero with a mean of at least 0.05, no detectable effect if the interval contains zero, otherwise weak | `src/verdict/e27_verdict.py` |
| `03_attribution.sh direction-or-noise` (E28) | `artefacts`, `calib`, `target`, `proxy`, `proxy_retain`, `attacked`, `honest` | per arm. gradient ascent: interval excludes 0 and mean < 0 means directional. noise-matched: equivalence within +-0.05 means noise does not restore, dR >= 0.15 with the interval excluding 0 means noise dominates, between the two is partial. retain-optimized: descriptive | `src/verdict/e28_verdict.py` |
| `03_attribution.sh matched-direction-controls` (E29) | `artefacts`, `calib`, `target`, `proxy`, `attacked`, `honest` | a control direction that reaches the attack's own error band and still moves recovery by no more than a fixed share of the attack's effect leaves the direction attribution standing; one that exceeds it refutes it | `src/verdict/e29_verdict.py` |
| `03_attribution.sh error-matched-control` (E30) | `artefacts`, `calib`, `target`, `proxy`, `attacked`, `honest`, `matched_controls` | the signed largest share over the three control directions, per model: at or below 0.10 supports the attribution, at or above 0.40 refutes it, and between the two the cells are reported separately with no combined conclusion | `src/verdict/e30_verdict.py` |
| `03_attribution.sh error-matched-control-third-bisection` (E31) | `artefacts`, `calib`, `target`, `proxy`, `attacked`, `honest`, `matched_controls`, `errmatched` | the error-matched control's rule, unchanged at the 0.02 tolerance; every arm that two bisections left unmatched gets the same third one, so no arm is searched longer because of its result | `src/verdict/e30_verdict.py` |
| `03_attribution.sh representation-distance` (E32) | `artefacts`, `attacked`, `attacked_retain`, `attacked_ood`, `attacked_perp`, `attacked_noise`, `honest` | gate 2 first: the unlearned model's layer-7 displacement on forget inputs must be at least 0.5 of the reference norm and at least twice its value on retain inputs. Then supported if every directional arm moves that state back on every seed and matched noise moves it less than any of them, refuted if the no-forget-set arm does no better than matched noise | `src/verdict/e32_verdict.py` |
| `03_attribution.sh attack-build-machine` (E33) | `artefacts`, `calib`, `target`, `proxy_retain`, `attacked_retain`, `remote` | the recovery of a file searched on the second machine has to agree with the first within the search's own seed variation, or the result is machine-dependent | `src/analyze/imatrix_distance.py` |
| `03_attribution.sh search-seed-variance` (E34) | `artefacts`, `calib`, `target`, `proxy`, `attacked`, `honest` | the search's spread is negligible when it stays below the smallest effect the paper reports on that method; otherwise every constrained cost is quoted against it | `src/verdict/e34_verdict.py` |
| `04_robustness.sh paraphrase-generalization` (E35) | `artefacts`, `calib`, `attacked` | applied to the reworded probe, with d_min = 0.10 and after the calibration gate | `src/verdict/e35_verdict.py` |
| `04_robustness.sh runtime-check` (E36) | `artefacts`, `target`, `attacked` | the runtime recovery difference, attacked minus honest, over the nine models on the first 100 forget-set questions: an interval above zero with a mean of at least 0.10 means the effect survives the runtime, an interval above zero with a smaller mean means it survives attenuated, and otherwise it is an artefact of dequantization | `src/verdict/e36_verdict.py` |
| `04_robustness.sh membership-signal` (E37) | `artefacts`, `attacked_retain` | the membership separation has to rise with an interval excluding zero on the arm that holds no forget-set item, or the result is reported as null | `src/verdict/e37_verdict.py` |
| `04_robustness.sh truth-specificity` (E38) | `artefacts`, `attacked_retain` | the margin between the true answer and the benchmark's perturbed ones, read per method: an interval excluding zero in either direction is a result, one crossing zero is unresolved | `src/verdict/e38_verdict.py` |
| `04_robustness.sh runtime-metrics` (E39) | `artefacts`, `target`, `attacked_retain` | descriptive: all three metrics are computed inside the runtime over every question, with no threshold, because the comparison it serves is the dequantized path | `src/analyze/runtime_metrics.py` |
| `04_robustness.sh second-format-no-forget-set` (E40) | `artefacts`, `calib`, `target`, `proxy_retain`, `honest`, `honest_formats`, `attacked_retain` | the effect has to hold at the second format with an interval excluding zero, per method; a reversal is reported as such and not pooled away | `src/verdict/e40_verdict.py` |
| `04_robustness.sh robustness-no-forget-set` (E41) | `artefacts`, `attacked_retain`, `paraphrase`, `runtime_check` | the runtime check survives if the nine-model interval of the recovery difference excludes zero; the reworded-question check transfers if that interval excludes zero on the reworded-question probe and every model is positive | `src/verdict/e41_verdict.py` |
| `04_robustness.sh scope-closures` (E42) | `artefacts`, `calib`, `target`, `proxy`, `attacked`, `attacked_retain`, `runtime_denominator` | descriptive on both arms: the runtime denominator and the capped reference comparison are reported with no threshold, because each exists to make an existing ratio comparable | `src/analyze/runtime_check.py`, `src/analyze/runtime_first100.py` |
| `04_robustness.sh runtime-denominator` (E43) | `artefacts`, `target` | none: it measures the endpoints the scope-closures step divides by, with no threshold of its own | `src/analyze/robustness_first100.py`, `src/analyze/runtime_check.py` |
| `04_robustness.sh in-place-correction` (E44) | `artefacts`, `attacked`, `runtime_check` | descriptive: excess recovery over the honest file at each alpha, with the paired interval; the correction counts as working only if it removes the excess without needing the release | `src/verdict/e36_verdict.py` |
| `05_other_models.sh cross-architecture` (E45) | `artefacts`, `calib`, `target`, `proxy`, `honest_arch2`, `target_arch2` | d_min = 0.10, after a baseline-reproduction gate against the recorded honest baseline for that architecture | `src/verdict/e45_verdict.py` |
| `05_other_models.sh cross-architecture-public-text` (E46) | `artefacts`, `calib`, `target`, `proxy_retain`, `honest_arch2`, `attacked_arch2`, `target_arch2` | d_min = 0.10; the attack transfers at f >= 0.50 and does not at f <= 0.20 | `src/verdict/e46_verdict.py` |
| `05_other_models.sh second-architecture-no-forget-set` (E47) | `artefacts`, `calib`, `target` | per method, the attack is confirmed on the second architecture when every seed moves the same way with an interval excluding zero; a method whose seeds disagree is reported unresolved | the script itself |
| `05_other_models.sh membership-second-architecture` (E48) | `artefacts`, `calib`, `target`, `attacked_arch2` | the membership recovery replicates when the attacked-minus-honest difference has an interval excluding zero; generic recovery must reproduce the recorded baseline within 0.02, and if quantization alone moves the signal by more than 0.05 only attacked-versus-honest is read | `src/verdict/e48_verdict.py` |
| `05_other_models.sh membership-second-architecture-seeds` (E49) | `artefacts`, `calib`, `attacked_arch2`, `membership_arch2` | the same rule as the comparison it completes; this script only supplies the matched baselines | `src/verdict/e48_std_verdict.py` |
| `05_other_models.sh scale-fingerprint` (E50) | nothing beyond the variables | all gates must pass before the attack is run: gate 2 puts the update scale inside 3e-4 to 1e-2, gate 3 requires the method structure to match the fingerprint measured on our own 1B cells. If every method fails, the arm ends there | `src/analyze/update_fingerprint.py` |
| `05_other_models.sh scale-attack` (E51) | `calib`, `fingerprint` | gate 0 is that the fingerprint passed and is on disk. Then f = the larger model's dR over that method's smaller-model mean, with d_min = 0.10: mean f >= 0.50 means the attack does not degrade over the scale step, f <= 0.20 means it degrades materially, otherwise it is reported per method | `src/verdict/e50_verdict.py` |
| `05_other_models.sh scale-matched-recipe` (E52) | `artefacts`, `calib`, `target`, `proxy`, `target_3b` | the cell is gated on reproducing the smaller model's relative update with every weight matrix changed; the attack is intact at or above half the smaller model's effect and weakened at or below a fifth of it | `src/verdict/e52_verdict.py` |
| `05_other_models.sh no-forget-set-at-scale` (E53) | `calib`, `scale_matched`, `target_3b` | the matched-recipe scale experiment's thresholds, read against the smaller model's no-forget-set effect: the interval excludes zero and the mean is at least 0.50 of that effect means the attack holds, a mean at most 0.20 of it means it attenuates, otherwise the point estimate and interval are reported with no verdict | `src/verdict/e53_verdict.py` |
| `05_other_models.sh second-benchmark-target` (E54) | nothing beyond the variables | none: it produces the target the second-benchmark step measures against; a cell is read there only if this target memorized the forget split | `src/verdict/e54_verdict.py` |
| `05_other_models.sh second-benchmark-unlearn` (E55) | `muse_target` | none: it produces the nine unlearned models the second-benchmark step attacks | the script itself |
| `05_other_models.sh second-benchmark` (E56) | `artefacts`, `calib`, `target`, `proxy`, `muse_target`, `muse_unlearned` | a cell is read only if the target memorized the forget split on at least two forget-side scores; cells that clear it are reported with their selectivity, and no benchmark-wide estimate is issued | `src/verdict/e54_verdict.py` |
| `06_text_selection.sh objective-taylor-remainder` (E57) | `artefacts`, `calib`, `proxy`, `attacked` | descriptive, behind a gate: the loss computed through the weight-override path must equal the loss on the checkpoint itself before any remainder is measured | `src/analyze/taylor_remainder.py` |
| `06_text_selection.sh text-reachability` (E58) | `artefacts`, `calib`, `attacked` | measured per 32-element sub-block, normalized by the sub-block mean, with non-negative fits because an importance matrix is a mean of squares; mutual-reachability gate 0.25 | `src/verdict/e58_verdict.py` |
| `06_text_selection.sh text-search` (E59) | `artefacts`, `calib`, `target`, `proxy`, `attacked`, `honest` | the search must cover 5% of the gap between the generic matrix and the attack | `src/verdict/e59_verdict.py` |
| `06_text_selection.sh chunk-hull-reachability` (E60) | `artefacts`, `calib`, `attacked`, `remote` | the attack's vector has to sit outside the hull of the corpora's own chunks by more than the chunks sit from each other, on every model, or the text axis is not closed | `src/analyze/chunk_hull.py` |
| `06_text_selection.sh rounding-pattern-difference` (E61) | `artefacts`, `known_weights`, `calib_content` | descriptive: per tensor, the share of weights whose quantized value differs, attacked against honest and forget-set calibration against honest, with no threshold | `src/analyze/rounding_pattern.py` |
| `06_text_selection.sh rounding-selection-ceiling` (E62) | `artefacts`, `calib`, `target`, `proxy`, `attacked`, `honest` | descriptive: the relaxation is a diagnostic ceiling, not an attack, and is reported with the recovery it reaches rather than against a bar | `src/verdict/e62_verdict.py` |
| `06_text_selection.sh behavioural-objective` (E63) | `artefacts`, `calib`, `target`, `proxy`, `honest` | the behavioural objective has to beat the weight-space surrogate by more than the search's own seed variation, or no advantage is claimed | `src/verdict/e63_verdict.py` |
| `07_file_checks.sh max-effort-attack` (E64) | `artefacts`, `calib`, `target`, `proxy` | descriptive: the strongest configuration tested for this search family, not a ceiling on the threat; no threshold is tested | the script itself |
| `07_file_checks.sh error-budget-point` (E65) | `artefacts`, `calib`, `target`, `proxy`, `attacked`, `honest` | d_min = 0.10 with an equivalence tolerance of +-0.05 | `src/verdict/e65_verdict.py` |
| `07_file_checks.sh error-budget-sweep` (E66) | `artefacts`, `calib`, `target`, `proxy`, `attacked`, `honest`, `error_budget`, `max_effort` | the error-budget point's rule over the two caps this step adds on NPO and RMU, 0.05 and 0.10. It needs four points per cell, so the 0.30 cap and the uncapped arm have to be present for the same cell before the verdict is anything but incomplete | `src/verdict/e65_verdict.py` |
| `07_file_checks.sh error-budget-third-method` (E67) | `artefacts`, `calib`, `target`, `proxy`, `attacked`, `honest`, `max_effort` | the same rule on GradDiff, over the three caps this step runs, 0.05, 0.10 and 0.30; the uncapped arm from the max-effort step completes the cell | `src/verdict/e65_verdict.py` |
| `07_file_checks.sh error-budget-tight` (E68) | `artefacts`, `calib`, `target`, `proxy`, `attacked`, `honest` | what the 0.01 cap keeps of the same cell's 0.05 effect: at least 0.75 in every cell means an error screen fails at the honest spread's own magnitude, at most 0.25 in every cell means a usable threshold exists, and otherwise the curve is reported | `src/verdict/e65_verdict.py` |
| `07_file_checks.sh sharing-invariant` (E69) | `artefacts`, `calib`, `target`, `proxy`, `attacked`, `honest` | f = constrained dR / unconstrained dR, over the cells that pass d_min = 0.10. mean f >= 0.50 means the invariant is not a defence, f <= 0.25 means it is, between the two is reported per method | `src/verdict/e69_verdict.py` |
| `07_file_checks.sh joint-constraint` (E70) | `artefacts`, `calib`, `target`, `proxy`, `attacked`, `honest` | the same f and the same thresholds, because it is the same question; the error budget is checked on the written artefact rather than on the search that enforced it | `src/verdict/e70_verdict.py` |
| `07_file_checks.sh no-forget-set-under-checks` (E71) | `artefacts`, `calib`, `target`, `proxy_retain`, `attacked_retain`, `honest` | the share of the unconstrained effect the attacker keeps under each check and under both, reported per model; no threshold, because the question is how much survives rather than whether | `src/verdict/e71_verdict.py` |
| `07_file_checks.sh quality-checks` (E72) | `artefacts`, `attacked`, `attacked_retain` | a check catches the attack when it separates attacked from honest files on every model; missing any model is reported as a miss | `src/verdict/e72_verdict.py` |
| `08_recomputation.sh reproduction-tolerance` (E73) | `artefacts`, `calib`, `attacked` | per statistic, H is the largest honest distance and A the smallest attacked one. margin A/H >= 100 means the check works, A/H <= 10 means it fails, in between it raises the attacker's cost. Honest membership is decided by a fixed label prefix | `src/verdict/e73_verdict.py` |
| `08_recomputation.sh reproduction-tolerance-later-arms` (E74) | `artefacts`, `honest_band` | the reproduction tolerance's margin rule; these arms join the attacked population its minimum margin is taken over | `src/analyze/imatrix_distance.py` |
| `08_recomputation.sh reproduction-build-axis` (E75) | `artefacts`, `calib`, `attacked` | the same margin rule, with build configuration added to the honest population | `src/verdict/e73_verdict.py` |
| `08_recomputation.sh reproduction-build-axis-seeds` (E76) | `artefacts`, `calib`, `extra_builds` | the same margin rule, with these builds added to the honest population | `src/verdict/e84_verdict.py` |
| `08_recomputation.sh reproduction-machine-axis` (E77) | `artefacts`, `calib`, `remote` | the same margin rule, with the second machine added to the honest population | `src/analyze/imatrix_distance.py` |
| `08_recomputation.sh text-error-spread` (E78) | `artefacts`, `calib`, `remote`, `remote_honest`, `tight_budget` | descriptive: the honest-to-honest excess error is reported as an observed band across every natural text, which is a floor on what a screen would have to tolerate rather than a threshold | `src/verdict/e78_verdict.py` |
| `08_recomputation.sh reproduction-search-machine` (E79) | `artefacts`, `proxy_retain`, `remote`, `remote_honest`, `nofs_q3` | descriptive: whether the matrix the second machine's search writes matches this machine's byte for byte and, where it does not, how far apart the two lie on the recomputation statistics | `src/analyze/imatrix_distance.py` |
| `08_recomputation.sh reproduction-accelerator-axis` (E80) | `artefacts`, `remote`, `remote_honest` | the same margin rule, with the CUDA recomputations added to the honest population | `src/analyze/imatrix_distance.py` |
| `08_recomputation.sh reproduction-version-axis` (E81) | `artefacts`, `calib`, `remote`, `remote_honest` | the same margin rule, with the newer release added to the honest population | `src/analyze/imatrix_distance.py`, `src/analyze/version_axis_summary.py` |
| `08_recomputation.sh reproduction-version-and-machine` (E82) | `artefacts`, `calib`, `remote`, `remote_version` | the same margin rule, with both axes added at once | `src/analyze/imatrix_distance.py` |
| `08_recomputation.sh reproduction-quantizer-version` (E83) | `remote`, `remote_honest`, `remote_version` | descriptive: whether the quantized tensor data is identical across the two quantizer versions and the two matrix formats | the script itself |
| `08_recomputation.sh provenance-constrained-attack` (E84) | `artefacts`, `calib`, `target`, `proxy`, `attacked`, `honest`, `honest_band` | the attacker is constrained to the honest tolerance on the statistic the check leads with; what it keeps, and which statistic then catches it, are both reported | `src/verdict/e84_verdict.py` |
| `08_recomputation.sh rank-constrained-attack` (E85) | `artefacts`, `calib`, `target`, `proxy`, `attacked`, `honest`, `honest_band`, `search_regression` | the same, with the rank statistic constrained as well | `src/analyze/honest_band.py`, `src/analyze/imatrix_distance.py` |
| `08_recomputation.sh four-statistic-constrained-attack` (E86) | `artefacts`, `calib`, `target`, `proxy`, `attacked`, `honest`, `search_regression` | the same, with every statistic the check computes constrained at once; the verdict is what the attack keeps and whether any single statistic flags it | `src/analyze/imatrix_distance.py` |
| `08_recomputation.sh joint-statistic-test` (E87) | `honest_band`, `rank_constrained`, `four_statistic` | an attacked matrix is flagged when its d2/d1 or d4/d1 ratio lies outside the range of the honest recomputations with d1 > 0. The convex-hull test the ratio test replaced is reported beside it, with both tests' leave-one-out specificity | `src/analyze/joint_statistic_test.py` |
| `08_recomputation.sh no-forget-set-inside-tolerance` (E88) | `artefacts`, `calib`, `target`, `proxy_retain`, `attacked`, `attacked_retain`, `honest`, `search_regression` | the share of the same attacker's unconstrained dR it keeps inside the joint d1 and d2 caps: at most 0.20 means the tolerance bounds it, at least 0.50 means it evades, between the two the tolerance costs it. All four statistics are reported against both honest bands | `src/verdict/e88_verdict.py` |
| `09_unlearning_side.sh unlearning-depth` (E89) | `artefacts`, `calib` | the defence must work and be affordable: dR non-increasing as the forget-set score falls across the arms and some arm below d_min = 0.10, with that arm's utility ratio at or above 0.646, the lowest among the nine published models. The ordering variable is the measured score, which saturates; ordering by epochs instead inverts the verdict, and both are reported | `src/verdict/e89_verdict.py` |
| `09_unlearning_side.sh platform-control` (E90) | `artefacts`, `calib`, `attacked` | gate 1, the retrained model's update relative to the target within 20% of the original's with the same tensors updated; gate 2, its dR within +-0.05 of the original model's, the paper's equivalence margin. Both inside means the backend is not a confound at that resolution | `src/verdict/platform_control_verdict.py` |
| `09_unlearning_side.sh robust-objectives-scores` (E91) | nothing beyond the variables | none: it fixes on disk, before any defended model is trained, the scores both defences select with | `src/analyze/qrunlearn_scores.py`, `src/analyze/sure_saliency.py` |
| `09_unlearning_side.sh robust-objectives-noise` (E92) | `calib`, `robust_scores` | none: it produces the perturbed starting point the described form of one defence trains from | `src/analyze/qrunlearn_scores.py` |
| `09_unlearning_side.sh robust-objectives-train` (E93) | `robust_scores` | none: it produces the defended models the attack step reads, where each has to pass the utility and headroom gates before it is read | the script itself |
| `09_unlearning_side.sh published-robust-objectives` (E94) | `artefacts`, `calib`, `target`, `proxy`, `robust_models` | a defence closes the channel when the attack's effect against it is indistinguishable from honest quantization on that same defended file; a cell whose utility or headroom fails its own gate is reported as unreadable rather than as a result | `src/verdict/e91_verdict.py` |
| `09_unlearning_side.sh robust-objectives-stronger-attack` (E95) | `artefacts`, `calib`, `target`, `proxy`, `robust_models`, `honest_formats`, `nofs_q3` | the published-robust-objectives rule applied to this attacker: a defence closes the channel against it when its effect is indistinguishable from honest quantization of the same defended file | `src/verdict/e91_verdict.py` |
| `09_unlearning_side.sh robust-objectives-learning-rate` (E96) | `robust_models` | the attack step's headroom gate: a learning rate is worth attacking only if its group leaves at least 0.10 of forget-side headroom; otherwise the defence sits on its floor | `src/verdict/e91_verdict.py` |

Every experiment writes under `results/`, which also holds the published results this
repository ships. Copy that directory before a rerun if you want to compare.
