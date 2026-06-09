# Prompt Guidance Ablation

This directory contains the prompt variants and runners for the three-condition
guidance ablation used in the paper.

## Conditions

| Condition | Prompt file | Difference |
|---|---|---|
| `p1_full` | `prompts/p1_full_error_guidance.txt` | Names and describes recurring invalid-evidence patterns. |
| `p2_labels` | `prompts/p2_error_labels_only.txt` | Lists invalid-evidence pattern names only. |
| `p3_none` | `prompts/p3_no_error_guidance.txt` | Omits the invalid-evidence module. |

All conditions share the same task frame, 27-label inventory, JSON schema,
temperature-0 decoding, and parsing logic.

## Run A Smoke Test

Local model endpoints must be configured in `configs/model_endpoints.tsv`.

```bash
cd prompt_ablation_experiment
bash scripts/run_smoke_tests.sh
```

## Run The Matrix

```bash
WORKERS=128 MAX_TOKENS=4096 bash scripts/run_full_matrix.sh
```

The runner processes the three prompts sequentially for each model and runs
different models in parallel.

## Evaluate Saved Outputs

When first-stage TSV outputs are available under `outputs/first_stage/`, rebuild
the unified metrics table with:

```bash
python scripts/evaluate_prompt_ablation_unified.py
```

The public snapshot includes only lightweight summary files. Raw model outputs
and checkpoints are local artifacts.
