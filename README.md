# Localness Evidence Modeling Reproducibility Package

This repository accompanies the paper **Localness Evidence Modeling: Social
Category Claims and Their Evidence in Urban Discourse**. It contains the code,
prompts, reports, and schema-preserving examples needed to inspect the task and
reproduce the paper artifacts when the benchmark files are present.

## Quick Start

The review snapshot ships a compact 200-row stratified random example set.

```bash
cd reproducibility_localness
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
bash scripts/run_sample_smoke.sh
```

The smoke test validates `sample_data/localness_evidence_examples.tsv` and
writes small diagnostics to `outputs_sample/`.

## Full Reproduction

With benchmark artifacts in `data/` and `analysis_inputs/`, run:

```bash
bash scripts/run_all.sh
```

This rebuilds the deterministic outputs used by the paper:

- `01_*`: inter-annotator agreement over the remapped 27-label inventory.
- `02_*`: three-judge A-D alignment for Gemma, Qwen, and DeepSeek criteria.
- `03_*`: relevance false-positive/false-negative study.
- `04_*`: linguistic feature summaries for relevance false positives.

`scripts/run_all.sh` checks for the required artifact files before starting.

## What Is Included

- `sample_data/`: 200-row stratified random sample, with 10 examples for each
  benchmark city.
- `scripts/`: deterministic analyses, sample builders, and optional model-call
  scripts.
- `prompts/`: prompt text for relevance screening and evidence extraction.
- `prompt_ablation_experiment/`: three-condition prompt-guidance ablation code.
- `roberta_baseline/`: XLM-RoBERTa 5-fold supervised baseline code.
- `reports/`: method notes and analysis reports aligned to the paper.
- `DATASET_CARD.md`: task, label, privacy, and intended-use notes.
- `PUBLIC_RELEASE_MANIFEST.md`: paths to include/exclude for an anonymous review
  repository.

## Current Experimental Scope

The main criteria-alignment report compares three homogeneous criteria fields:

| Model | Field |
|---|---|
| Gemma | `gemma_criteria` |
| Qwen | `qwen_criteria` |
| DeepSeek | `deepseek_criteria` |

A-D mapping is checked with three local LLM judges:

| Judge | Endpoint | Model |
|---|---|---|
| Gemma judge | `localhost:7999` | `google/gemma-4-31B-it` |
| Qwen judge | `localhost:8000` | `Qwen/Qwen3.6-27B` |
| DeepSeek judge | `localhost:8001` | `deepseek-ai/DeepSeek-V4-Flash` |

The paper reports unanimous three-judge alignment as the conservative metric and
at-least-two-of-three alignment as the robustness metric.

## Optional Model Runs

The deterministic package reuses saved model outputs. To regenerate LLM outputs
from scratch, start local vLLM endpoints and use:

```bash
cd prompt_ablation_experiment
bash scripts/run_smoke_tests.sh
WORKERS=128 MAX_TOKENS=4096 bash scripts/run_full_matrix.sh
```

LLM reruns may vary with model version, chat template, tokenizer, and serving
implementation. The saved TSV/JSONL artifacts are the fixed records for the
reported run.

To rebuild metrics from saved outputs only:

```bash
cd prompt_ablation_experiment
python scripts/evaluate_prompt_ablation_unified.py
```
