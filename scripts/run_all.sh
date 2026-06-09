#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p outputs

required_files=(
  "data/main_table_three_model_criteria.tsv"
  "data/annotator2.tsv"
  "analysis_inputs/02_criteria_alignment_gemma_qwen_judge_qwen8000_rows.tsv"
  "analysis_inputs/02_criteria_alignment_gemma_qwen_judge_deepseek8001_rows.tsv"
  "analysis_inputs/02_criteria_alignment_gemma_qwen_judge_gemma7999_rows.tsv"
  "analysis_inputs/02_criteria_alignment_deepseek_judge_qwen8000_rows.tsv"
  "analysis_inputs/02_criteria_alignment_deepseek_judge_deepseek8001_rows.tsv"
  "analysis_inputs/02_criteria_alignment_deepseek_judge_gemma7999_rows.tsv"
  "analysis_inputs/03_relevance_detection_error_evidence_source.tsv"
)

missing=()
for path in "${required_files[@]}"; do
  if [[ ! -f "$path" ]]; then
    missing+=("$path")
  fi
done

if (( ${#missing[@]} )); then
  printf 'Missing benchmark artifact(s):\n' >&2
  printf '  %s\n' "${missing[@]}" >&2
  cat >&2 <<'EOF'

This command reproduces the paper tables from the benchmark artifact set.
The review snapshot ships schema-preserving samples instead; run:

  bash scripts/run_sample_smoke.sh
EOF
  exit 1
fi

if [[ "${REFRESH_GOLD:-0}" == "1" ]]; then
  # Rebuild the main table from refreshed human gold, recovering unchanged
  # model predictions from the archive by id. This is intentionally opt-in
  # because it needs the private/pre-release archive tree.
  python scripts/00_merge_new_gold_into_main_table.py
fi

python scripts/01_compute_annotation_iaa.py
python scripts/02_rebuild_three_judge_criteria_alignment.py
# Task 3 (Relevance / Data Screening): 03 detects y/n errors, 04 profiles the FP linguistics.
python scripts/03_relevance_detection_error_study.py
python scripts/04_relevance_fp_linguistic_features.py
cp analysis_inputs/03_relevance_detection_error_evidence_source.tsv outputs/03_relevance_detection_error_evidence.tsv

echo "Reproduced deterministic artifacts under outputs/."
