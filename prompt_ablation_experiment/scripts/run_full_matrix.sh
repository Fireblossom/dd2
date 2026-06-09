#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

WORKERS="${WORKERS:-32}"
MAX_TOKENS="${MAX_TOKENS:-4096}"

pids=()
for model_id in gemma qwen deepseek; do
  (
    set -euo pipefail
    echo "[full] starting model pipeline: $model_id"
    for prompt_id in p1_full p2_labels p3_none; do
      run_id="${prompt_id}__${model_id}"
      echo "  launching $run_id"
      python scripts/run_prompt_ablation_first_stage.py \
        --prompt-id "$prompt_id" \
        --model-id "$model_id" \
        --workers "$WORKERS" \
        --max-tokens "$MAX_TOKENS" \
        > "logs/${run_id}.full.log" 2>&1
      echo "  finished $run_id"
    done
    echo "[full] finished model pipeline: $model_id"
  ) &
  pids+=("$!")
done

status=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    status=1
  fi
done

if [ "$status" -ne 0 ]; then
  echo "At least one model pipeline failed; skipping evaluation." >&2
  exit "$status"
fi

python scripts/evaluate_prompt_ablation.py \
  > logs/evaluate_full.log 2>&1

echo "Full matrix finished. Metrics are in $ROOT/summaries/evaluation"
