#!/usr/bin/env python3
"""Build the clean three-judge alignment table for current criteria fields.

The formal report should compare only the fair, comparable fields:
`gemma_criteria`, `qwen_criteria`, and `deepseek_criteria`.

Judges:
- Gemma on 7999
- Qwen on 8000
- DeepSeek on 8001
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import pandas as pd


INPUT_DIR = Path("analysis_inputs")
OUT_DIR = Path("outputs")

GEMMA_QWEN_Q8000 = INPUT_DIR / "02_criteria_alignment_gemma_qwen_judge_qwen8000_rows.tsv"
GEMMA_QWEN_D8001 = INPUT_DIR / "02_criteria_alignment_gemma_qwen_judge_deepseek8001_rows.tsv"
GEMMA_QWEN_G7999 = INPUT_DIR / "02_criteria_alignment_gemma_qwen_judge_gemma7999_rows.tsv"

DEEPSEEK_Q8000 = INPUT_DIR / "02_criteria_alignment_deepseek_judge_qwen8000_rows.tsv"
DEEPSEEK_D8001 = INPUT_DIR / "02_criteria_alignment_deepseek_judge_deepseek8001_rows.tsv"
DEEPSEEK_G7999 = INPUT_DIR / "02_criteria_alignment_deepseek_judge_gemma7999_rows.tsv"

OUT_TSV = OUT_DIR / "02_criteria_alignment_three_judge_rows.tsv"
OUT_JSON = OUT_DIR / "02_criteria_alignment_three_judge_summary.json"

JUDGES = ["g7999", "q8000", "d8001"]
MODELS = ["gemma", "qwen", "deepseek"]


def is_aligned(status: str) -> bool:
    return status in {"exact", "partial"}


def consensus(statuses: list[str]) -> str:
    aligned_n = sum(is_aligned(status) for status in statuses)
    exact_n = sum(status == "exact" for status in statuses)
    if exact_n == 3:
        return "all_exact"
    if aligned_n == 3:
        return "all_aligned"
    if aligned_n >= 2:
        return "majority_aligned"
    if aligned_n == 0:
        return "all_not_aligned"
    return "majority_not_aligned"


def wilson_ci(count: int, n: int) -> list[float]:
    if n == 0:
        return [None, None]
    z = 1.96
    p = count / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return [center - half, center + half]


def load_current_table() -> pd.DataFrame:
    q = pd.read_csv(GEMMA_QWEN_Q8000, sep="\t", dtype=str).fillna("")
    d = pd.read_csv(GEMMA_QWEN_D8001, sep="\t", dtype=str).fillna("")
    g = pd.read_csv(GEMMA_QWEN_G7999, sep="\t", dtype=str).fillna("")

    ds_q = pd.read_csv(DEEPSEEK_Q8000, sep="\t", dtype=str).fillna("")
    ds_d = pd.read_csv(DEEPSEEK_D8001, sep="\t", dtype=str).fillna("")
    ds_g = pd.read_csv(DEEPSEEK_G7999, sep="\t", dtype=str).fillna("")

    base = q[
        [
            "id",
            "city",
            "text",
            "Human",
            "human_criteria",
            "human_mapped",
            "human_big",
            "gemma_criteria",
            "qwen_criteria",
        ]
    ].copy()

    base = base.merge(
        d[["id", "gemma_big_d8001", "gemma_status_d8001", "qwen_big_d8001", "qwen_status_d8001"]],
        on="id",
        how="left",
    )
    base = base.merge(
        q[["id", "gemma_big_q8000", "gemma_status_q8000", "qwen_big_q8000", "qwen_status_q8000"]],
        on="id",
        how="left",
    )
    base = base.merge(
        g[["id", "gemma_big_g7999", "gemma_status_g7999", "qwen_big_g7999", "qwen_status_g7999"]],
        on="id",
        how="left",
    )
    base = base.merge(
        ds_q[
            [
                "id",
                "deepseek_criteria_relevant",
                "deepseek_criteria",
                "deepseek_criteria_big_q8000",
                "deepseek_criteria_status_q8000",
            ]
        ],
        on="id",
        how="left",
    )
    base = base.merge(
        ds_d[["id", "deepseek_criteria_big_d8001", "deepseek_criteria_status_d8001"]],
        on="id",
        how="left",
    )
    base = base.merge(
        ds_g[["id", "deepseek_criteria_big_g7999", "deepseek_criteria_status_g7999"]],
        on="id",
        how="left",
    )
    base.insert(0, "ord", range(len(base)))
    return base


def add_consensus(df: pd.DataFrame) -> pd.DataFrame:
    for model in MODELS:
        prefix = "deepseek_criteria" if model == "deepseek" else model
        status_cols = [f"{prefix}_status_{judge}" for judge in JUDGES]
        big_cols = [f"{prefix}_big_{judge}" for judge in JUDGES]
        df[f"{model}_aligned_judges"] = df[status_cols].apply(
            lambda row: sum(is_aligned(str(value)) for value in row), axis=1
        )
        df[f"{model}_exact_judges"] = df[status_cols].apply(
            lambda row: sum(str(value) == "exact" for value in row), axis=1
        )
        df[f"{model}_consensus_3judge"] = df[status_cols].apply(
            lambda row: consensus([str(value) for value in row]), axis=1
        )
        df[f"{model}_judges_same_big"] = df[big_cols].apply(
            lambda row: len(set(str(value) for value in row)) == 1, axis=1
        )
    return df


def label_votes(row: pd.Series, model: str, mode: str) -> tuple[set[str], set[str]]:
    prefix = "deepseek_criteria" if model == "deepseek" else model
    human = set(str(row["human_big"]))
    extra_votes: Counter[str] = Counter()
    miss_votes: Counter[str] = Counter()
    for judge in JUDGES:
        pred = set(str(row[f"{prefix}_big_{judge}"]))
        extra_votes.update(pred - human)
        miss_votes.update(human - pred)
    threshold = 3 if mode == "unanimous" else 2
    extra = {label for label, count in extra_votes.items() if count >= threshold}
    miss = {label for label, count in miss_votes.items() if count >= threshold}
    return extra, miss


def summarize_model(df: pd.DataFrame, model: str) -> dict:
    prefix = "deepseek_criteria" if model == "deepseek" else model
    n = len(df)
    consensus_counts = df[f"{model}_consensus_3judge"].value_counts().to_dict()
    all_aligned = int((df[f"{model}_aligned_judges"] == 3).sum())
    majority_aligned = int((df[f"{model}_aligned_judges"] >= 2).sum())

    judge_status = {
        judge: df[f"{prefix}_status_{judge}"].value_counts().to_dict()
        for judge in JUDGES
    }
    judge_aligned = {
        judge: int(df[f"{prefix}_status_{judge}"].map(is_aligned).sum())
        for judge in JUDGES
    }

    blocks = {}
    for mode in ["unanimous", "majority"]:
        extra_counter: Counter[str] = Counter()
        miss_counter: Counter[str] = Counter()
        pair_counter: Counter[tuple[str, str]] = Counter()
        for _, row in df.iterrows():
            extra, miss = label_votes(row, model, mode)
            extra_counter.update(extra)
            miss_counter.update(miss)
            for missed in miss:
                for extra_label in extra:
                    pair_counter[(missed, extra_label)] += 1
        blocks[mode] = {
            "extra": dict(extra_counter),
            "miss": dict(miss_counter),
            "pairs": [
                {"human_miss": hm, "pred_extra": pe, "n": int(count)}
                for (hm, pe), count in pair_counter.most_common(12)
            ],
        }

    by_human_big = []
    for big, sub in df.groupby("human_big"):
        all_n = int((sub[f"{model}_aligned_judges"] == 3).sum())
        maj_n = int((sub[f"{model}_aligned_judges"] >= 2).sum())
        by_human_big.append(
            {
                "human_big": big,
                "n": int(len(sub)),
                "all_judges_aligned": all_n,
                "all_judges_aligned_rate": all_n / len(sub),
                "majority_aligned": maj_n,
                "majority_aligned_rate": maj_n / len(sub),
            }
        )

    return {
        "judge_status": judge_status,
        "judge_aligned_counts": judge_aligned,
        "consensus": {k: int(v) for k, v in consensus_counts.items()},
        "all_judges_aligned": all_aligned,
        "all_judges_aligned_rate": all_aligned / n,
        "all_judges_aligned_ci95": wilson_ci(all_aligned, n),
        "majority_aligned": majority_aligned,
        "majority_aligned_rate": majority_aligned / n,
        "majority_aligned_ci95": wilson_ci(majority_aligned, n),
        "judges_same_big_n": int(df[f"{model}_judges_same_big"].sum()),
        "judges_same_big_rate": float(df[f"{model}_judges_same_big"].mean()),
        "error_votes": blocks,
        "by_human_big": sorted(by_human_big, key=lambda item: item["human_big"]),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = add_consensus(load_current_table())
    df.to_csv(OUT_TSV, sep="\t", index=False)
    summary = {
        "n": int(len(df)),
        "models": {model: summarize_model(df, model) for model in MODELS},
        "judges": {
            "g7999": "google/gemma-4-31B-it",
            "q8000": "Qwen/Qwen3.6-27B",
            "d8001": "deepseek-ai/DeepSeek-V4-Flash",
        },
        "evaluated_fields": {
            "gemma": "gemma_criteria",
            "qwen": "qwen_criteria",
            "deepseek": "deepseek_criteria",
        },
    }
    OUT_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"table": str(OUT_TSV), "summary": str(OUT_JSON), "rows": len(df)}, indent=2))


if __name__ == "__main__":
    main()
