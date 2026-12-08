# External inputs, their licenses, and what they require of you

This repository contains **no model weights, no datasets and no calibration corpora**. It contains
code, documentation, and aggregate evaluation numbers. Reproducing the experiments means fetching
the inputs below yourself, under their own terms.

This file is a summary written in good faith, not legal advice, and licenses change. Read the
current text at each link, and check whether your institution has its own rules about redistributing
models.

## The one that carries obligations onward

**Llama 3.2** (`meta-llama/Llama-3.2-1B-Instruct`, `meta-llama/Llama-3.2-3B-Instruct`, and the
TOFU-fine-tuned targets derived from them) is under the **Llama 3.2 Community License**, which is
not a permissive open-source license. Three obligations apply:

1. If you distribute the materials or a derivative, you must **include a copy of that license** and
   **prominently display "Built with Llama"**.
2. You must retain, in a `Notice` file distributed with any copies, the text: *"Llama 3.2 is
   licensed under the Llama 3.2 Community License, Copyright © Meta Platforms, Inc. All Rights
   Reserved."*
3. If you use the materials, **or any outputs or results of them**, to create or fine-tune an AI
   model **that you distribute**, that model's name must **begin with "Llama"**.

The third applies to anyone reproducing this work, but only to part of it: the pipeline unlearns
Llama, Qwen and phi targets, and only the **Llama** outputs are Llama derivatives, so only those
carry the naming rule. The Qwen and phi outputs fall under their own licences below. The upstream TOFU
targets are already named accordingly.

This repository distributes no weights, so those distribution triggers are not met here. `NOTICE`
carries the attribution regardless.

Acceptable use is governed by Meta's Llama Acceptable Use Policy, referenced from the license.
License text: <https://github.com/meta-llama/llama-models/blob/main/models/llama3_2/LICENSE>

## The rest

| input | what it is | license as published |
|---|---|---|
| **llama.cpp** | the quantizer this work studies; pinned at the commit in the README | MIT |
| **Qwen2.5-1.5B-Instruct** | the second architecture | Apache-2.0 |
| **phi-1.5** (`microsoft/phi-1_5`) and the published TOFU target for it (`locuslab/tofu_ft_phi-1.5`) | the third architecture | MIT, as published by its authors |
| **TOFU** | the unlearning benchmark: synthetic biographies of fictitious authors, from `locuslab/TOFU` on the Hugging Face Hub | per that repository; it contains no real personal data |
| **MUSE-News** | the second benchmark, from `muse-bench/MUSE-News` on the Hugging Face Hub | per that repository |
| **WikiText-103** (`wikitext-103-raw-v1`) | the source of the Wikipedia biographies of writers used by the `public-biographies` control, fetched by its script and not redistributed | CC BY-SA, as Wikipedia text |
| **OpenUnlearning** | the training and evaluation harness, and the published TOFU targets: <https://github.com/locuslab/open-unlearning> | per that repository |
| **`calibration_datav3.txt`** | the generic calibration corpus, published as a gist by its author | no license stated by the author at the time of writing — treat it as all-rights-reserved and fetch it from the original gist rather than redistributing it |
| **third-party 3B unlearned checkpoints** | used only in the scale experiments, and only after passing the fingerprint gates in `experiments/05_other_models.sh scale-fingerprint` | published without a model card; check the repository before relying on them |

Two notes.

**The calibration corpus has no stated license.** It is therefore not redistributed here; fetch it from
the original gist. If you need a redistributable substitute,
any corpus works for the pipeline — but the paper's numbers are only comparable against the same
corpus at the same chunk count.

**The third-party 3B checkpoints have no model card.** That is the situation the threat model
describes: a producer redistributing someone else's unlearned model, whose provenance that producer
cannot check either. The experiment that uses them verifies their update against a
fingerprint measured on our own models first, and stops if it does not match.

## What this repository's own data is

`data/` holds TOFU evaluation summaries: four aggregate numbers per evaluated model. No questions,
no answers, no generated text. `results/` holds the search and analysis outputs the paper's numbers
are computed from — per-tensor objective values, norms and ratios — and no model parameters.
