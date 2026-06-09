#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

SMOKE_WORKERS="${SMOKE_WORKERS:-20}"
MAX_TOKENS="${MAX_TOKENS:-4096}"

for prompt_id in p1_full p2_labels p3_none; do
  echo "[smoke] starting prompt condition: $prompt_id"
  for model_id in gemma qwen deepseek; do
    run_id="${prompt_id}__${model_id}"
    echo "  launching $run_id with workers=$SMOKE_WORKERS"
    python scripts/run_prompt_ablation_first_stage.py \
      --prompt-id "$prompt_id" \
      --model-id "$model_id" \
      --limit 20 \
      --workers "$SMOKE_WORKERS" \
      --max-tokens "$MAX_TOKENS" \
      > "logs/${run_id}.smoke.log" 2>&1 &
  done
  wait
  echo "[smoke] finished prompt condition: $prompt_id"
done

python scripts/evaluate_prompt_ablation.py --pattern "*.tsv" \
  > logs/evaluate_smoke.log 2>&1

echo "Smoke tests finished. Logs are in $ROOT/logs"
