# Sample Data

This directory contains a schema-preserving review sample for the Localness
Evidence Modeling benchmark.

Files:

- `localness_evidence_examples.tsv`: 200-row stratified random sample, with 10
  examples for each city.
- `model_prediction_examples.tsv`: matching first-stage model predictions for
  the English rows that have saved Gemma/Qwen/DeepSeek outputs.
- `city_sample_counts.tsv`: per-city sample coverage.
- `label_inventory.tsv`: the full 27-label inventory and A-D tier mapping.
- `sample_metadata.json`: sampling and privacy-processing notes.

The sample is for inspection, schema validation, and smoke tests only. It is not
intended for estimating city-level distributions.
