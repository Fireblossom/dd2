# Reproducibility

## Review Snapshot

Run the bundled sample smoke test:

```bash
cd reproducibility_localness
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
bash scripts/run_sample_smoke.sh
```

This validates the sample schema, checks that every city has positive and
negative examples, and writes small diagnostics to `outputs_sample/`.

## Full Benchmark Run

When benchmark artifacts are present under `data/` and `analysis_inputs/`, run:

```bash
bash scripts/run_all.sh
```

This reproduces the deterministic paper artifacts:

- annotation agreement: `scripts/01_compute_annotation_iaa.py`
- three-judge criteria alignment: `scripts/02_rebuild_three_judge_criteria_alignment.py`
- relevance error study: `scripts/03_relevance_detection_error_study.py`
- false-positive linguistic features: `scripts/04_relevance_fp_linguistic_features.py`

The script checks for required artifact files before it starts.

## Optional Refresh

`scripts/00_merge_new_gold_into_main_table.py` rebuilds the main table from a
private archive plus refreshed gold labels. It is opt-in:

```bash
REFRESH_GOLD=1 LOCALNESS_ARCHIVE_DIR=/path/to/archive bash scripts/run_all.sh
```

Most users should not need this. It is included to document how the packaged
main table was produced.

## Model-Calling Experiments

The LLM prompt-guidance ablation lives in `prompt_ablation_experiment/`. It
requires local vLLM endpoints for Gemma, Qwen, and DeepSeek. Start with:

```bash
cd prompt_ablation_experiment
bash scripts/run_smoke_tests.sh
```

If saved first-stage outputs are present, rebuild the paper-style unified
English+Chinese metrics without calling models:

```bash
python scripts/evaluate_prompt_ablation_unified.py
```

The supervised XLM-RoBERTa baseline lives in `roberta_baseline/` and requires a
GPU environment with PyTorch and Transformers. With saved fold predictions
present, aggregate the reported CV summaries from `roberta_baseline/scripts/`:

```bash
python aggregate_results.py --task relevance
python aggregate_results.py --task criteria27
```
