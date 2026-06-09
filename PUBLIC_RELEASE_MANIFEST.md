# Public Release Manifest

This manifest separates files that are safe for the anonymous review snapshot
from private or generated files that should stay local.

## Include

- `README.md`
- `REPRODUCIBILITY.md`
- `DATASET_CARD.md`
- `requirements.txt`
- `sample_data/`
- `scripts/*.py` and `scripts/*.sh`
- `prompts/`
- `reports/`
- `prompt_ablation_experiment/README.md`
- `prompt_ablation_experiment/configs/`
- `prompt_ablation_experiment/prompts/`
- `prompt_ablation_experiment/scripts/`
- `prompt_ablation_experiment/summaries/evaluation/`
- `roberta_baseline/README.md`
- `roberta_baseline/requirements.txt`
- `roberta_baseline/scripts/`
- `error_analysis/scripts/`

## Keep Local For Review

- `data/`
- `analysis_inputs/`
- `outputs/`
- `outputs_sample/`
- `prompt_ablation_experiment/checkpoints/`
- `prompt_ablation_experiment/outputs/`
- `prompt_ablation_experiment/logs/*.log`
- `prompt_ablation_experiment/summaries/first_stage/*.json`
- `roberta_baseline/data/merged_folds.tsv`
- `roberta_baseline/llm_reference/*.tsv`
- `roberta_baseline/outputs/`
- `error_analysis/fonts/`
- `error_analysis/outputs/`
- `*.bak`
- `xlmr_baseline_5fold.tar.gz`

These paths contain benchmark text, raw model outputs, generated tables, or
machine-specific logs. The release scripts and docs keep the same path layout so
external artifact bundles can be inserted without changing commands.

<!-- Artifact staging note: table bundles can populate the omitted paths later without changing commands. -->
