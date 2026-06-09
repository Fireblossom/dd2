#!/usr/bin/env python3
"""Analyze y/n relevance errors for localness-criterion detection."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd


INPUT = Path("data/main_table_three_model_criteria.tsv")
OUT_DIR = Path("outputs")
SUMMARY_OUT = OUT_DIR / "03_relevance_detection_summary.json"
ERROR_ROWS_OUT = OUT_DIR / "03_relevance_detection_error_rows.tsv"
CITY_METRICS_OUT = OUT_DIR / "03_relevance_detection_city_metrics.tsv"
FALSE_POSITIVE_DETAILS_OUT = OUT_DIR / "03_relevance_detection_false_positive_precision_details.tsv"
MODELS = {
    "gemma": {"rel": "gemma_relevant", "crit": "gemma_criteria"},
    "qwen": {"rel": "qwen_relevant", "crit": "qwen_criteria"},
    "deepseek": {
        "rel": "deepseek_criteria_relevant",
        "crit": "deepseek_criteria",
    },
}
MAIN_MODELS = ["gemma", "qwen", "deepseek"]
YN = {"yes", "no"}


TRIGGERS = {
    "identity_terms": r"\b(?:local|locals|native|natives|new yorker|londoner|austinite|texan|sydneysider|barcelonian|parisian|torontonian|vancouverite|hongkonger|hong konger)\b",
    "birth_growth": r"\b(?:born|raised|bred|grew up|grow up|native born|lifelong)\b",
    "residence_duration": r"\b(?:lived|living|moved|years?|decades?|months?|permanent address|resident|residency|citizenship|postcode|zip code)\b",
    "gatekeeping": r"\b(?:real|true|proper|actually|count as|considered|outsider|transplant|tourist|foreigner|immigrant|interloper|from here|not from here)\b",
    "stance_negation": r"\b(?:not|no|never|doesn't|don't|isn't|aren't|without|reject|gatekeep|arbitrary|nonsense|but|however|rather than|instead)\b",
    "reported_speech": r'(?:"|“|”|\bsaid\b|\bsay\b|\bsays\b|\bthink\b|\bpeople think\b|\bclaim\b|\bcalled\b|\bquote\b|&gt;)',
    "behavior_shibboleth": r"\b(?:pronounce|say|call|accent|dialect|walk|drive|queue|restaurant|eat|food|umbrella|rain|phone|subway|tube|traffic|tacos)\b",
    "emotion_belonging": r"\b(?:love|care|belong|feel|mindset|state of mind|proud|hate|stand it|identity|welcome)\b",
    "question_hypothetical": r"(?:\?|\bif\b|\bwould\b|\bcould\b|\bshould\b|\bdoes that mean\b|\banyone who\b)",
}


def norm(value: object) -> str:
    value = str(value).strip().lower()
    if value in YN:
        return value
    if not value:
        return "empty"
    return "other"


def text_excerpt(value: object, limit: int = 360) -> str:
    return re.sub(r"\s+", " ", str(value)).strip()[:limit]


def rationale_status(value: object) -> str:
    text = str(value).strip()
    low = text.lower()
    if not text:
        return "missing"
    if low in {"irrelevant", "not relevant", "none", "null", "nan", "n/a", "yes", "no"}:
        return "non_substantive"
    return "substantive_criteria"


def binary_metrics(tp: int, fp: int, tn: int, fn: int) -> dict:
    total = tp + fp + tn + fn
    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "n": total,
        "accuracy": (tp + tn) / total if total else None,
        "precision_yes": tp / (tp + fp) if tp + fp else None,
        "recall_yes": tp / (tp + fn) if tp + fn else None,
        "f1_yes": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
        "specificity_no": tn / (tn + fp) if tn + fp else None,
        "npv_no": tn / (tn + fn) if tn + fn else None,
        "balanced_accuracy": (
            ((tp / (tp + fn)) if tp + fn else 0)
            + ((tn / (tn + fp)) if tn + fp else 0)
        )
        / 2
        if total
        else None,
        "fp_rate": fp / (fp + tn) if fp + tn else None,
        "fn_rate": fn / (fn + tp) if fn + tp else None,
    }


def add_metrics(summary: dict, name: str, rel_col: str, crit_col: str, gold: pd.DataFrame) -> pd.DataFrame:
    pred_all = gold[rel_col].map(norm)
    valid = pred_all.isin(["yes", "no"])
    sub = gold[valid].copy()
    pred = pred_all[valid]

    y = sub["Human"].eq("y")
    yes = pred.eq("yes")
    tp = int((y & yes).sum())
    fp = int((~y & yes).sum())
    tn = int((~y & ~yes).sum())
    fn = int((y & ~yes).sum())

    summary["models"][name] = {
        "relevant_col": rel_col,
        "criteria_col": crit_col,
        "valid_yes_no_rows": int(valid.sum()),
        "invalid_rows": int((~valid).sum()),
        "invalid_by_gold": gold.loc[~valid, "Human"].value_counts().to_dict(),
        "prediction_counts_valid": pred.value_counts().to_dict(),
        "confusion": binary_metrics(tp, fp, tn, fn),
    }

    errors = sub[
        ((sub["Human"].eq("n")) & pred.eq("yes"))
        | ((sub["Human"].eq("y")) & pred.eq("no"))
    ].copy()
    errors["model"] = name
    errors["prediction"] = pred.loc[errors.index].values
    errors["error_type"] = errors.apply(
        lambda row: "FP_human_n_model_yes"
        if row["Human"] == "n"
        else "FN_human_y_model_no",
        axis=1,
    )
    errors["model_relevant"] = errors[rel_col]
    errors["model_criteria_or_reason"] = errors[crit_col]
    return errors[
        [
            "model",
            "error_type",
            "prediction",
            "city",
            "id",
            "subreddit",
            "date",
            "score",
            "type",
            "title",
            "text",
            "Human",
            "Aspect - Local or New",
            "human_criteria",
            "human_mapped",
            "permalink",
            "matched_keywords",
            "model_relevant",
            "model_criteria_or_reason",
        ]
    ]


def false_positive_details(gold: pd.DataFrame, summary: dict) -> pd.DataFrame:
    frames = []
    fp_summary = {}
    for name, cfg in MODELS.items():
        pred = gold[cfg["rel"]].map(norm)
        rows = gold[gold["Human"].eq("n") & pred.eq("yes")].copy()
        rows["model"] = name
        rows["model_relevant_col"] = cfg["rel"]
        rows["model_criteria_col"] = cfg["crit"]
        rows["model_relevant"] = rows[cfg["rel"]]
        rows["model_criteria_as_rationale"] = rows[cfg["crit"]]
        rows["rationale_status"] = rows["model_criteria_as_rationale"].map(rationale_status)
        rows["rationale_available"] = rows["rationale_status"].eq("substantive_criteria")
        rows["text_excerpt"] = rows["text"].map(text_excerpt)
        rows["title_excerpt"] = rows["title"].map(lambda value: text_excerpt(value, 160))
        rows["trigger_matches_in_text"] = [
            ";".join(
                trigger_name
                for trigger_name, pattern in TRIGGERS.items()
                if re.search(pattern, f"{title} {text}".lower())
            )
            for title, text in zip(rows["title"].fillna(""), rows["text"].fillna(""))
        ]
        counts = rows["rationale_status"].value_counts().to_dict()
        fp_summary[name] = {
            "false_positive_rows": int(len(rows)),
            "rationale_status_counts": {str(k): int(v) for k, v in counts.items()},
            "substantive_rationale_rate": (
                float(rows["rationale_available"].mean()) if len(rows) else None
            ),
            "interpretation": (
                "The first-stage prompt did not ask for a separate explanation. "
                "The criteria field is therefore treated as the model's implicit rationale/evidence."
            ),
        }
        frames.append(
            rows[
                [
                    "model",
                    "city",
                    "id",
                    "subreddit",
                    "date",
                    "score",
                    "type",
                    "title_excerpt",
                    "text_excerpt",
                    "Human",
                    "model_relevant",
                    "model_criteria_as_rationale",
                    "rationale_status",
                    "rationale_available",
                    "matched_keywords",
                    "trigger_matches_in_text",
                    "permalink",
                ]
            ]
        )
    summary["false_positive_precision_details"] = fp_summary
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    df = pd.read_csv(INPUT, sep="\t", dtype=str).fillna("")
    gold = df[df["Human"].str.strip().isin(["y", "n"])].copy()

    summary = {
        "input": str(INPUT),
        "gold_protocol": "Human in {y,n}; y=criterion present, n=criterion absent",
        "rows": int(len(df)),
        "binary_rows": int(len(gold)),
        "gold_counts": gold["Human"].value_counts().to_dict(),
        "models": {},
    }

    error_frames = []
    for name, cfg in MODELS.items():
        error_frames.append(add_metrics(summary, name, cfg["rel"], cfg["crit"], gold))
    errors = pd.concat(error_frames, ignore_index=True)
    fp_details = false_positive_details(gold, summary)

    patterns = []
    for _, row in gold.iterrows():
        vals = {name: norm(row[MODELS[name]["rel"]]) for name in MAIN_MODELS}
        if any(value not in YN for value in vals.values()):
            pattern = "invalid"
        else:
            pattern = "".join("Y" if vals[name] == "yes" else "N" for name in MAIN_MODELS)
        patterns.append(pattern)
    gold["pattern_gemma_qwen_deepseeksame"] = patterns
    summary["cross_model_patterns"] = {
        human: gold.loc[gold["Human"].eq(human), "pattern_gemma_qwen_deepseeksame"]
        .value_counts()
        .to_dict()
        for human in ["n", "y"]
    }

    trigger_summary = {}
    for model in MAIN_MODELS:
        model_errors = errors[errors["model"].eq(model)].copy()
        trigger_summary[model] = {}
        for error_type, group in model_errors.groupby("error_type"):
            texts = (group["title"].fillna("") + " " + group["text"].fillna("")).str.lower()
            row = {"n": int(len(group))}
            for trigger_name, pattern in TRIGGERS.items():
                count = int(texts.str.contains(pattern, regex=True, na=False).sum())
                row[trigger_name] = count
                row[f"{trigger_name}_rate"] = count / len(group) if len(group) else None
            trigger_summary[model][error_type] = row
    summary["trigger_descriptives"] = trigger_summary

    city_rows = []
    for name, cfg in MODELS.items():
        pred_all = gold[cfg["rel"]].map(norm)
        valid = pred_all.isin(["yes", "no"])
        sub = gold[valid].copy()
        sub["pred"] = pred_all[valid]
        for city, group in sub.groupby("city"):
            if len(group) < 20:
                continue
            y = group["Human"].eq("y")
            yes = group["pred"].eq("yes")
            tp = int((y & yes).sum())
            fp = int((~y & yes).sum())
            tn = int((~y & ~yes).sum())
            fn = int((y & ~yes).sum())
            metrics = binary_metrics(tp, fp, tn, fn)
            city_rows.append(
                {
                    "model": name,
                    "city": city,
                    "n": int(len(group)),
                    "gold_y": int(y.sum()),
                    "gold_n": int((~y).sum()),
                    **{
                        key: round(value, 6) if isinstance(value, float) else value
                        for key, value in metrics.items()
                    },
                }
            )

    SUMMARY_OUT.write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    errors.to_csv(ERROR_ROWS_OUT, sep="\t", index=False)
    fp_details.to_csv(FALSE_POSITIVE_DETAILS_OUT, sep="\t", index=False)
    pd.DataFrame(city_rows).to_csv(CITY_METRICS_OUT, sep="\t", index=False)
    print(json.dumps({name: summary["models"][name]["confusion"] for name in MODELS}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
