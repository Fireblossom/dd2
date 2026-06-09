#!/usr/bin/env bash
# Run CV folds across the local GPUs, one fold per GPU, in parallel.
#
# Single instance (all 5 folds on this machine), default 5 GPUs:
#   bash run_folds.sh relevance
#
# Split across TWO instances (this is the 2+3 GPU setup):
#   instance A (2 GPUs): FOLDS="0 1"   GPUS="0 1"   bash run_folds.sh relevance
#   instance B (3 GPUs): FOLDS="2 3 4" GPUS="0 1 2" bash run_folds.sh relevance
# Each maps its FOLDS round-robin onto its own GPUS. Partial runs do NOT
# auto-aggregate; gather all fold dirs onto one machine and run aggregate
# (see merge_and_aggregate.sh / README).
#
# Env overrides:
#   GPUS="0 1 2 3 4"  FOLDS="0 1 2 3 4"  NUM_FOLDS=5
#   MODEL=xlm-roberta-large  EPOCHS=4  BATCH=24  LR=2e-5  MAXLEN=512  AGG=auto
set -euo pipefail
cd "$(dirname "$0")"

TASK="${1:-relevance}"
GPUS="${GPUS:-0 1 2 3 4}"
NUM_FOLDS="${NUM_FOLDS:-5}"
FOLDS="${FOLDS:-}"          # explicit fold list for THIS instance; empty = all
AGG="${AGG:-auto}"          # auto | 1 (force) | 0 (never)
MODEL="${MODEL:-xlm-roberta-large}"
EPOCHS="${EPOCHS:-4}"
BATCH="${BATCH:-24}"
LR="${LR:-2e-5}"
MAXLEN="${MAXLEN:-512}"

LOGDIR="../outputs/${TASK}/logs"
mkdir -p "$LOGDIR"
read -r -a GPU_ARR <<< "$GPUS"
NGPU=${#GPU_ARR[@]}

# Folds to run on this instance.
if [ -z "$FOLDS" ]; then
  FOLD_ARR=(); for ((f = 0; f < NUM_FOLDS; f++)); do FOLD_ARR+=("$f"); done
else
  read -r -a FOLD_ARR <<< "$FOLDS"
fi
NFOLD=${#FOLD_ARR[@]}

echo "task=$TASK model=$MODEL gpus=(${GPUS}) running_folds=(${FOLD_ARR[*]}) of $NUM_FOLDS"

# Prefetch the model ONCE (serial) before launching parallel workers. Avoids
# multiple processes racing to download to a shared cache, which corrupts the
# huggingface download lock on NFS ([Errno 116] Stale file handle).
# Tip: put the cache on node-local disk to avoid NFS lock issues entirely, e.g.
#   export HF_HOME=/tmp/$USER/hf
echo "prefetching $MODEL (once) ..."
python -c "from transformers import AutoModel, AutoTokenizer; \
AutoTokenizer.from_pretrained('$MODEL'); AutoModel.from_pretrained('$MODEL')" \
  || { echo "WARN: prefetch failed; continuing (assuming model already cached)"; }

# Each GPU worker runs its assigned folds sequentially; workers run in parallel.
run_worker() {
  local gpu="$1"; shift
  local folds=("$@")
  for f in "${folds[@]}"; do
    echo "  [GPU $gpu] start fold $f"
    CUDA_VISIBLE_DEVICES="$gpu" python train_fold.py \
      --fold "$f" --task "$TASK" --model "$MODEL" \
      --epochs "$EPOCHS" --batch "$BATCH" --lr "$LR" --max_len "$MAXLEN" \
      > "$LOGDIR/fold${f}.log" 2>&1
    echo "  [GPU $gpu] finished fold $f (log: $LOGDIR/fold${f}.log)"
  done
}

# Map this instance's FOLD_ARR round-robin onto its local GPUs.
pids=()
for ((i = 0; i < NGPU; i++)); do
  assigned=()
  for ((j = i; j < NFOLD; j += NGPU)); do assigned+=("${FOLD_ARR[$j]}"); done
  [ ${#assigned[@]} -eq 0 ] && continue
  run_worker "${GPU_ARR[$i]}" "${assigned[@]}" &
  pids+=($!)
done

fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
if [ "$fail" -ne 0 ]; then
  echo "ERROR: at least one fold failed; check $LOGDIR/*.log" >&2
  exit 1
fi
echo "this instance done: folds (${FOLD_ARR[*]})"

# Aggregate only when this instance trained the full set (or AGG=1 forced).
if { [ "$NFOLD" -eq "$NUM_FOLDS" ] && [ "$AGG" != "0" ]; } || [ "$AGG" = "1" ]; then
  echo "aggregating..."
  python aggregate_results.py --task "$TASK"
else
  echo
  echo "Partial run ($NFOLD/$NUM_FOLDS folds) -- NOT aggregating yet."
  echo "After the OTHER instance finishes, copy its fold dirs here so that"
  echo "outputs/$TASK/ holds all fold0..fold$((NUM_FOLDS-1)), then run:"
  echo "  cd scripts && python aggregate_results.py --task $TASK"
fi
