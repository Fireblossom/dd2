#!/usr/bin/env python3
"""Evaluate prompt-ablation first-stage outputs."""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs" / "first_stage"
SUMMARY_DIR = ROOT / "summaries" / "evaluation"
REPRO_ROOT = ROOT.parent

FINAL_LABELS = {
    "1. Birth",
    "2. Growth Experience",
    "3. Current Family Residence",
    "4. Generational Residence",
    "5. Lineage & Ethnic Heritage",
    "6. Living Here Now",
    "7. Length of Residence",
    "8. Legal & Civic Status",
    "9. District-Based Belonging",
    "10. Language - Speech",
    "11. Knowledge - Localized Naming",
    "12. Knowledge - Local Geography",
    "13. Knowledge - Local Life & Culture",
    "14. Knowledge - Cultural Customs",
    "15. Knowledge - Transport",
    "16. Knowledge - Practical Ability",
    "17. Behaviour - Dress & Appearance",
    "18. Behaviour - Transport",
    "19. Behaviour - Food & Dining",
    "20. Behaviour - Daily Habits",
    "21. Cognition - Mindset, Attitude & Views",
    "22. Personality",
    "23. Memory & Experience",
    "24. Personal Wealth",
    "25. Behaviour - Social Conduct",
    "26. Inherited Wealth",
    "27. Belonging & Identity",
}

OLD_TO_FINAL_LABEL = {
    "3. Current Family": "3. Current Family Residence",
    "4. Generational Heritage": "4. Generational Residence",
    "11. Knowledge - Naming": "11. Knowledge - Localized Naming",
    "14. Knowledge - Transport": "15. Knowledge - Transport",
    "15. Knowledge - Practical Ability": "16. Knowledge - Practical Ability",
    "16. Behaviour - Dress & Appearance": "17. Behaviour - Dress & Appearance",
    "17. Behaviour - Transport": "18. Behaviour - Transport",
    "18. Behaviour - Food & Dining": "19. Behaviour - Food & Dining",
    "19. Behaviour - Daily Habits": "20. Behaviour - Daily Habits",
    "20. Behaviour - Social Conduct": "25. Behaviour - Social Conduct",
    "24. Wealth": "24. Personal Wealth",
    "25. Belonging & Identity": "27. Belonging & Identity",
}

NUMBER_TO_FINAL_LABEL = {
    int(label.split(".", 1)[0]): label for label in FINAL_LABELS
}


def split_labels(value: object) -> set[str]:
    text = str(value or "").strip()
    if not text or text.lower() in {"irrelevant", "nan", "none", "no"}:
        return set()
    labels = set()
    for part in text.split(";"):
        label = canonical_label(part.strip())
        if label:
            labels.add(label)
    return labels


def canonical_label(label: str) -> str:
    if not label:
        return ""
    if label in FINAL_LABELS:
        return label
    if label in OLD_TO_FINAL_LABEL:
        return OLD_TO_FINAL_LABEL[label]
    match = re.match(r"^\s*(\d{1,2})\.\s*", label)
    if match:
        return NUMBER_TO_FINAL_LABEL.get(int(match.group(1)), "")
    return label


def normalize_human(value: object) -> str:
    return str(value or "").strip().lower()


def normalize_pred(value: object) -> str:
    text = str(value or "").strip().lower()
    return "y" if text == "yes" else "n" if text == "no" else ""


def safe_div(num: float, den: float) -> float:
    return num / den if den else 0.0


def mcc(tp: int, fp: int, tn: int, fn: int) -> float:
    den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return ((tp * tn) - (fp * fn)) / den if den else 0.0


def criteria_metrics(df: pd.DataFrame, pred_col: str = "criteria") -> dict:
    y = df[df["gold"].eq("y")].copy()
    if y.empty:
        return {
            "criteria_gold_y_count": 0,
            "criteria_exact": 0.0,
            "criteria_jaccard": 0.0,
            "criteria_micro_precision": 0.0,
            "criteria_micro_recall": 0.0,
            "criteria_micro_f1": 0.0,
            "criteria_macro_precision": 0.0,
            "criteria_macro_recall": 0.0,
            "criteria_macro_f1": 0.0,
            "criteria_macro_label_count": 0,
        }

    exact = 0
    jaccard = 0.0
    tp = fp = fn = 0
    # Per-label tallies for macro averaging across the 27 criterion labels.
    per_label_tp: dict[str, int] = {}
    per_label_fp: dict[str, int] = {}
    per_label_fn: dict[str, int] = {}
    for _, row in y.iterrows():
        gold = split_labels(row.get("human_mapped", ""))
        pred = split_labels(row.get(pred_col, ""))
        if gold == pred:
            exact += 1
        jaccard += safe_div(len(gold & pred), len(gold | pred)) if (gold or pred) else 1.0
        tp += len(gold & pred)
        fp += len(pred - gold)
        fn += len(gold - pred)
        for label in gold & pred:
            per_label_tp[label] = per_label_tp.get(label, 0) + 1
        for label in pred - gold:
            per_label_fp[label] = per_label_fp.get(label, 0) + 1
        for label in gold - pred:
            per_label_fn[label] = per_label_fn.get(label, 0) + 1
    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    f1 = safe_div(2 * precision * recall, precision + recall)

    # Macro: unweighted mean of per-label P/R/F1 over labels with gold support
    # (tp+fn > 0), so labels never present in the gold-y subset don't drag the
    # average toward zero.
    macro_labels = {
        label
        for label in set(per_label_tp) | set(per_label_fp) | set(per_label_fn)
        if per_label_tp.get(label, 0) + per_label_fn.get(label, 0) > 0
    }
    macro_p = macro_r = macro_f = 0.0
    for label in macro_labels:
        ltp = per_label_tp.get(label, 0)
        lfp = per_label_fp.get(label, 0)
        lfn = per_label_fn.get(label, 0)
        lp = safe_div(ltp, ltp + lfp)
        lr = safe_div(ltp, ltp + lfn)
        macro_p += lp
        macro_r += lr
        macro_f += safe_div(2 * lp * lr, lp + lr)
    k = len(macro_labels)
    return {
        "criteria_gold_y_count": int(len(y)),
        "criteria_exact": exact / len(y),
        "criteria_jaccard": jaccard / len(y),
        "criteria_micro_precision": precision,
        "criteria_micro_recall": recall,
        "criteria_micro_f1": f1,
        "criteria_macro_precision": safe_div(macro_p, k),
        "criteria_macro_recall": safe_div(macro_r, k),
        "criteria_macro_f1": safe_div(macro_f, k),
        "criteria_macro_label_count": int(k),
    }


def relevance_metrics(df: pd.DataFrame) -> dict:
    gold_all = df["gold"]
    pred_all = df["pred"]
    valid_gold = gold_all.isin(["y", "n"])
    gold = gold_all[valid_gold]
    pred = pred_all[valid_gold]
    tp = int(((gold == "y") & (pred == "y")).sum())
    fp = int(((gold == "n") & (pred == "y")).sum())
    tn = int(((gold == "n") & (pred == "n")).sum())
    fn = int(((gold == "y") & (pred == "n")).sum())
    unknown = int((~pred.isin(["y", "n"])).sum())
    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    f1 = safe_div(2 * precision * recall, precision + recall)
    specificity = safe_div(tn, tn + fp)
    return {
        "rows_total": int(len(df)),
        "unlabeled_gold": int((~valid_gold).sum()),
        "n": int(tp + fp + tn + fn),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "unknown_pred": unknown,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": safe_div(tp + tn, tp + fp + tn + fn),
        "specificity": specificity,
        "false_positive_rate": safe_div(fp, fp + tn),
        "false_negative_rate": safe_div(fn, fn + tp),
        "mcc": mcc(tp, fp, tn, fn),
    }


def load_outputs(pattern: str, exclude: str = "") -> list[Path]:
    paths = sorted(OUTPUT_DIR.glob(pattern))
    if exclude:
        paths = [p for p in paths if exclude not in p.name]
    if not paths:
        raise SystemExit(f"No outputs matched {OUTPUT_DIR / pattern} (exclude={exclude!r})")
    return paths


def display_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pattern", default="*.tsv")
    parser.add_argument("--exclude", default="", help="Skip files whose name contains this substring (e.g. __zh).")
    parser.add_argument("--output", default=str(SUMMARY_DIR / "prompt_ablation_metrics.tsv"))
    parser.add_argument("--json-output", default=str(SUMMARY_DIR / "prompt_ablation_metrics.json"))
    args = parser.parse_args()

    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in load_outputs(args.pattern, args.exclude):
        df = pd.read_csv(path, sep="\t", dtype=str).fillna("")
        if df.empty:
            continue
        df["gold"] = df["Human"].map(normalize_human)
        df["pred"] = df["relevant"].map(normalize_pred)
        run_id = path.stem
        parts = run_id.split("__")
        prompt_id, model_id = parts[0], parts[1]
        tag = parts[2] if len(parts) > 2 else ""
        row = {
            "run_id": run_id,
            "prompt_id": prompt_id,
            "model_id": model_id,
            "tag": tag,
            "output": display_path(path),
        }
        row.update(relevance_metrics(df))
        row.update(criteria_metrics(df))
        rows.append(row)

    metrics = pd.DataFrame(rows).sort_values(["model_id", "prompt_id"])
    metrics.to_csv(args.output, sep="\t", index=False)
    Path(args.json_output).write_text(
        json.dumps(metrics.to_dict(orient="records"), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(metrics.to_string(index=False))
    print(f"wrote {args.output}")
    print(f"wrote {args.json_output}")


if __name__ == "__main__":
    main()
