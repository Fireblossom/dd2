#!/usr/bin/env python3
"""Build schema-preserving city examples for the public review snapshot.

By default this script draws a fixed-seed stratified random sample: ten examples
per city, split into positive and negative rows. The sample is for inspection
and smoke tests, not for prevalence estimates.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import random
import re
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FOLDS = ROOT / "roberta_baseline" / "data" / "merged_folds.tsv"
DEFAULT_MAIN = ROOT / "data" / "main_table_three_model_criteria.tsv"
DEFAULT_OUT = ROOT / "sample_data" / "localness_evidence_examples.tsv"
DEFAULT_PRED_OUT = ROOT / "sample_data" / "model_prediction_examples.tsv"
DEFAULT_COUNTS_OUT = ROOT / "sample_data" / "city_sample_counts.tsv"
DEFAULT_META_OUT = ROOT / "sample_data" / "sample_metadata.json"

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

NUMBER_TO_FINAL_LABEL = {int(label.split(".", 1)[0]): label for label in FINAL_LABELS}

BIG_CLASS = {
    1: "A",
    2: "A",
    4: "A",
    5: "A",
    9: "A",
    23: "A",
    26: "A",
    3: "B",
    7: "B",
    8: "B",
    10: "B",
    22: "B",
    24: "B",
    11: "C",
    12: "C",
    13: "C",
    14: "C",
    15: "C",
    16: "C",
    21: "C",
    6: "D",
    17: "D",
    18: "D",
    19: "D",
    20: "D",
    25: "D",
    27: "D",
}

URL_RE = re.compile(r"https?://\S+|www\.\S+")
CITY_DISPLAY = {
    "\u4e0a\u6d77": "Shanghai",
    "\u5317\u4eac": "Beijing",
    "\u5e7f\u5dde": "Guangzhou",
    "\u6df1\u5733": "Shenzhen",
}


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def write_tsv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, delimiter="\t", fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def display_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return "<external benchmark source>"


def label_number(label: str) -> int:
    match = re.match(r"^\s*(\d{1,2})\.", label)
    return int(match.group(1)) if match else 999


def canonical_label(label: str) -> str:
    label = str(label or "").strip()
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


def split_labels(value: str) -> list[str]:
    labels = {
        canonical_label(part.strip())
        for part in str(value or "").split(";")
        if part.strip()
    }
    return sorted((label for label in labels if label), key=label_number)


def to_abcd(labels: list[str]) -> str:
    bigs = set()
    for label in labels:
        num = label_number(label)
        if num in BIG_CLASS:
            bigs.add(BIG_CLASS[num])
    return "".join(sorted(bigs))


def clean_text(text: str) -> str:
    text = html.unescape(str(text or ""))
    text = URL_RE.sub("[URL]", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def public_id(uid: str) -> str:
    return hashlib.sha1(uid.encode("utf-8")).hexdigest()[:10]


def stable_row_key(row: dict[str, str]) -> tuple[str, str, str, str]:
    return (
        str(row.get("city", "")),
        str(row.get("lang", "")),
        str(row.get("uid", "")),
        str(row.get("id", "")),
    )


def sample_without_replacement(
    rng: random.Random,
    candidates: list[dict[str, str]],
    n: int,
    city: str,
    relevant: str,
) -> list[dict[str, str]]:
    if n <= 0:
        return []
    if len(candidates) < n:
        raise ValueError(
            f"Not enough rows for city={city!r}, relevant={relevant!r}: "
            f"need {n}, found {len(candidates)}"
        )
    return rng.sample(sorted(candidates, key=stable_row_key), n)


def select_examples(
    rows: list[dict[str, str]],
    positives_per_city: int,
    negatives_per_city: int,
    seed: int,
) -> list[dict[str, str]]:
    rng = random.Random(seed)
    selected: list[dict[str, str]] = []
    for city in sorted({row["city"] for row in rows}, key=str):
        city_rows = [row for row in rows if row["city"] == city]
        pos = [
            row
            for row in city_rows
            if row["relevant"] == "1" and split_labels(row["mapped"])
        ]
        neg = [row for row in city_rows if row["relevant"] == "0"]
        selected.extend(
            sample_without_replacement(rng, pos, positives_per_city, city, "1")
            + sample_without_replacement(rng, neg, negatives_per_city, city, "0")
        )
    return selected


def build_sample_rows(selected: list[dict[str, str]]) -> list[dict[str, object]]:
    out = []
    city_counters: Counter[str] = Counter()
    positive_counters: Counter[str] = Counter()
    negative_counters: Counter[str] = Counter()
    for row in selected:
        relevant = "y" if row["relevant"] == "1" else "n"
        labels = split_labels(row["mapped"]) if relevant == "y" else []
        city_counters[row["city"]] += 1
        if relevant == "y":
            positive_counters[row["city"]] += 1
            role = f"positive_sample_{positive_counters[row['city']]}"
        else:
            negative_counters[row["city"]] += 1
            role = f"negative_sample_{negative_counters[row['city']]}"
        out.append(
            {
                "sample_id": f"S{len(out) + 1:03d}",
                "city": CITY_DISPLAY.get(row["city"], row["city"]),
                "lang": row["lang"],
                "source_row": public_id(row["uid"]),
                "fold": row["fold"],
                "role": role,
                "relevant": relevant,
                "abcd": to_abcd(labels),
                "labels_27": "; ".join(labels),
                "text": clean_text(row["text"]),
            }
        )
    return out


def build_prediction_rows(
    sample_rows: list[dict[str, object]],
    selected: list[dict[str, str]],
    main_path: Path,
) -> list[dict[str, object]]:
    if not main_path.exists():
        return []
    main_by_id = {row["id"]: row for row in read_tsv(main_path)}
    rows = []
    for sample_row, source_row in zip(sample_rows, selected):
        raw = main_by_id.get(source_row["id"])
        if not raw:
            continue
        labels = split_labels(raw.get("human_mapped", ""))
        rows.append(
            {
                "sample_id": sample_row["sample_id"],
                "city": sample_row["city"],
                "lang": sample_row["lang"],
                "relevant": sample_row["relevant"],
                "labels_27": "; ".join(labels),
                "gemma_relevant": raw.get("gemma_relevant", ""),
                "gemma_criteria": raw.get("gemma_criteria", ""),
                "qwen_relevant": raw.get("qwen_relevant", ""),
                "qwen_criteria": raw.get("qwen_criteria", ""),
                "deepseek_relevant": raw.get("deepseek_criteria_relevant", ""),
                "deepseek_criteria": raw.get("deepseek_criteria", ""),
            }
        )
    return rows


def build_counts(sample_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    rows = []
    by_city: dict[str, list[dict[str, object]]] = {}
    for row in sample_rows:
        by_city.setdefault(str(row["city"]), []).append(row)
    for city in sorted(by_city, key=str):
        group = by_city[city]
        rows.append(
            {
                "city": city,
                "rows": len(group),
                "positive": sum(row["relevant"] == "y" for row in group),
                "negative": sum(row["relevant"] == "n" for row in group),
                "labels_27": "; ".join(
                    sorted(
                        {
                            label
                            for row in group
                            for label in str(row["labels_27"]).split("; ")
                            if label
                        },
                        key=label_number,
                    )
                ),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", type=Path, default=DEFAULT_FOLDS)
    parser.add_argument("--main", type=Path, default=DEFAULT_MAIN)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--pred-out", type=Path, default=DEFAULT_PRED_OUT)
    parser.add_argument("--counts-out", type=Path, default=DEFAULT_COUNTS_OUT)
    parser.add_argument("--meta-out", type=Path, default=DEFAULT_META_OUT)
    parser.add_argument("--positives-per-city", type=int, default=7)
    parser.add_argument("--negatives-per-city", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rows = read_tsv(args.folds)
    selected = select_examples(
        rows, args.positives_per_city, args.negatives_per_city, args.seed
    )
    sample_rows = build_sample_rows(selected)
    prediction_rows = build_prediction_rows(sample_rows, selected, args.main)
    counts = build_counts(sample_rows)

    sample_fields = [
        "sample_id",
        "city",
        "lang",
        "source_row",
        "fold",
        "role",
        "relevant",
        "abcd",
        "labels_27",
        "text",
    ]
    prediction_fields = [
        "sample_id",
        "city",
        "lang",
        "relevant",
        "labels_27",
        "gemma_relevant",
        "gemma_criteria",
        "qwen_relevant",
        "qwen_criteria",
        "deepseek_relevant",
        "deepseek_criteria",
    ]
    count_fields = ["city", "rows", "positive", "negative", "labels_27"]

    write_tsv(args.out, sample_rows, sample_fields)
    write_tsv(args.pred_out, prediction_rows, prediction_fields)
    write_tsv(args.counts_out, counts, count_fields)
    args.meta_out.parent.mkdir(parents=True, exist_ok=True)
    args.meta_out.write_text(
        json.dumps(
            {
                "source": display_path(args.folds),
                "rows": len(sample_rows),
                "cities": len(counts),
                "positives_per_city": args.positives_per_city,
                "negatives_per_city": args.negatives_per_city,
                "seed": args.seed,
                "selection": (
                    "fixed-seed stratified random sample by city and relevance; "
                    "not intended for prevalence estimates"
                ),
                "privacy_processing": "URLs replaced with [URL]; source ids replaced by short hashes",
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps({"sample": str(args.out), "rows": len(sample_rows), "cities": len(counts)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
