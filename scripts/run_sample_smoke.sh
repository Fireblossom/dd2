#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
python scripts/smoke_test_sample.py \
  --sample sample_data/localness_evidence_examples.tsv \
  --out-dir outputs_sample

echo "Validated sample data under outputs_sample/."
