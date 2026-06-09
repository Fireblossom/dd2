#!/usr/bin/env python3
"""Unified (language-pooled) evaluation of the prompt-ablation first stage.

The paper reports one score per (prompt x model) condition, not split by
language. For each condition we concatenate the English first-stage output
(`{prompt}__{model}.tsv`) and the Chinese one (`{prompt}__{model}__zh.tsv`)
row-wise, then apply the exact same relevance and criteria metrics as
evaluate_prompt_ablation.py on the pooled set. Per-language row counts are kept
as transparency columns only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from evaluate_prompt_ablation import (
    OUTPUT_DIR,
    REPRO_ROOT,
    SUMMARY_DIR,
    criteria_metrics,
    normalize_human,
    normalize_pred,
    relevance_metrics,
)

PROMPTS = ["p1_full", "p2_labels", "p3_none"]
MODELS = ["gemma", "qwen", "deepseek"]

# Supervised XLM-RoBERTa 5-fold CV baseline (pooled out-of-fold predictions over
# the same en+zh rows). Pooling all folds == full-data coverage, so its metrics
# share the LLM unified denominator (relevance 5689 y/n rows; criteria 2508 y).
ROBERTA_DIR = REPRO_ROOT / "roberta_baseline" / "outputs"


def roberta_baseline_row() -> dict | None:
    rel_dir = ROBERTA_DIR / "relevance"
    crit_dir = ROBERTA_DIR / "criteria27"
    rel_files = sorted(rel_dir.glob("fold*/predictions.tsv"))
    crit_files = sorted(crit_dir.glob("fold*/predictions.tsv"))
    if not rel_files or not crit_files:
        return None

    rel = pd.concat([pd.read_csv(p, sep="\t", dtype=str).fillna("") for p in rel_files], ignore_index=True)
    rel["gold"] = rel["relevant"].map({"1": "y", "0": "n"}).fillna("")
    rel["pred"] = rel["pred"].map({"1": "y", "0": "n"}).fillna("")
    per_lang = {f"n_{l}": int((rel['lang'] == l).sum()) for l in sorted(rel['lang'].unique())}

    crit = pd.concat([pd.read_csv(p, sep="\t", dtype=str).fillna("") for p in crit_files], ignore_index=True)
    crit["gold"] = "y"
    crit["human_mapped"] = crit["mapped"]
    crit["criteria"] = crit["pred_labels"]

    row = {
        "prompt_id": "supervised_cv",
        "model_id": "xlm-roberta-large",
        "languages": "en+zh",
    }
    row.update(per_lang)
    row.update(relevance_metrics(rel))
    row.update(criteria_metrics(crit))
    return row


def load_pooled(prompt_id: str, model_id: str, tags: list[str]) -> tuple[pd.DataFrame, dict]:
    frames = []
    per_lang = {}
    for tag in tags:
        stem = f"{prompt_id}__{model_id}" + (f"__{tag}" if tag else "")
        path = OUTPUT_DIR / f"{stem}.tsv"
        if not path.exists():
            raise SystemExit(f"missing output: {path}")
        df = pd.read_csv(path, sep="\t", dtype=str).fillna("")
        per_lang[tag or "en"] = int(len(df))
        frames.append(df)
    return pd.concat(frames, ignore_index=True), per_lang


def main() -> None:
    parser = argparse.ArgumentParser()
    # tags identify the language partitions to pool; "" = English (no suffix).
    parser.add_argument("--tags", nargs="+", default=["", "zh"])
    parser.add_argument("--output", default=str(SUMMARY_DIR / "prompt_ablation_metrics_unified.tsv"))
    parser.add_argument("--json-output", default=str(SUMMARY_DIR / "prompt_ablation_metrics_unified.json"))
    args = parser.parse_args()

    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for model_id in MODELS:
        for prompt_id in PROMPTS:
            df, per_lang = load_pooled(prompt_id, model_id, args.tags)
            df["gold"] = df["Human"].map(normalize_human)
            df["pred"] = df["relevant"].map(normalize_pred)
            row = {
                "prompt_id": prompt_id,
                "model_id": model_id,
                "languages": "+".join(t or "en" for t in args.tags),
            }
            row.update({f"n_{lang}": cnt for lang, cnt in per_lang.items()})
            row.update(relevance_metrics(df))
            row.update(criteria_metrics(df))
            rows.append(row)

    baseline = roberta_baseline_row()
    if baseline is not None:
        rows.append(baseline)

    metrics = pd.DataFrame(rows).sort_values(["model_id", "prompt_id"])
    metrics.to_csv(args.output, sep="\t", index=False)
    Path(args.json_output).write_text(
        json.dumps(metrics.to_dict(orient="records"), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    cols = [
        "prompt_id", "model_id", "n", "tp", "fp", "tn", "fn",
        "precision", "recall", "f1", "specificity", "mcc",
        "criteria_exact", "criteria_jaccard", "criteria_micro_f1", "criteria_macro_f1",
    ]
    print(metrics[cols].to_string(index=False))
    print(f"\nwrote {args.output}")
    print(f"wrote {args.json_output}")


if __name__ == "__main__":
    main()
