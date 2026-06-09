# XLM-RoBERTa 5-Fold Baseline

This directory contains the supervised XLM-RoBERTa baseline used as a contrast
to zero-shot LLM prompting.

## Layout

```text
roberta_baseline/
├── scripts/
│   ├── prepare_dataset.py
│   ├── train_fold.py
│   ├── run_folds.sh
│   └── aggregate_results.py
└── requirements.txt
```

`prepare_dataset.py` builds a deterministic merged fold table from benchmark
annotation files when those files are available under `../data/`. The GitHub
snapshot does not include the full fold table or model outputs.

## Environment

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For shared machines, set the Hugging Face cache to local storage before running
parallel folds:

```bash
export HF_HOME=/tmp/$USER/hf
```

## Run

From `roberta_baseline/scripts/`:

```bash
bash run_folds.sh relevance
bash run_folds.sh criteria27
```

Use environment variables to adjust hardware and training settings:

```bash
GPUS="0 1 2 3" MODEL=xlm-roberta-large EPOCHS=4 BATCH=24 LR=2e-5 MAXLEN=512 \
  bash run_folds.sh relevance
```

After fold predictions are available, aggregate metrics with:

```bash
python aggregate_results.py --task relevance
python aggregate_results.py --task criteria27
```
