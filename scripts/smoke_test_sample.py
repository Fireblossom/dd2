#!/usr/bin/env python3
"""Validate the bundled sample data and produce small descriptive artifacts."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SAMPLE = ROOT / "sample_data" / "localness_evidence_examples.tsv"
DEFAULT_OUT_DIR = ROOT / "outputs_sample"

REQUIRED_COLUMNS = {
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
}


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f, delimiter="\t")
        missing = REQUIRED_COLUMNS - set(reader.fieldnames or [])
        if missing:
            raise SystemExit(f"missing columns in {path}: {sorted(missing)}")
        return list(reader)


def write_tsv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, delimiter="\t", fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def split_labels(value: str) -> list[str]:
    return [part.strip() for part in str(value or "").split(";") if part.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", type=Path, default=DEFAULT_SAMPLE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--expected-rows", type=int, default=200)
    args = parser.parse_args()

    rows = read_tsv(args.sample)
    if not rows:
        raise SystemExit("sample data is empty")
    if args.expected_rows and len(rows) != args.expected_rows:
        raise SystemExit(f"expected {args.expected_rows} rows, found {len(rows)}")

    ids = [row["sample_id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise SystemExit("sample_id values are not unique")

    by_city: dict[str, list[dict[str, str]]] = defaultdict(list)
    label_counts: Counter[str] = Counter()
    tier_counts: Counter[str] = Counter()
    relevance_counts: Counter[str] = Counter()
    lang_counts: Counter[str] = Counter()

    for row in rows:
        if row["relevant"] not in {"y", "n"}:
            raise SystemExit(f"invalid relevance value in {row['sample_id']}: {row['relevant']}")
        if not row["text"].strip():
            raise SystemExit(f"empty text in {row['sample_id']}")
        if row["relevant"] == "y" and not split_labels(row["labels_27"]):
            raise SystemExit(f"positive sample lacks labels: {row['sample_id']}")
        if row["relevant"] == "n" and split_labels(row["labels_27"]):
            raise SystemExit(f"negative sample has labels: {row['sample_id']}")
        by_city[row["city"]].append(row)
        relevance_counts[row["relevant"]] += 1
        lang_counts[row["lang"]] += 1
        label_counts.update(split_labels(row["labels_27"]))
        tier_counts.update(row["abcd"])

    city_rows = []
    for city, group in sorted(by_city.items(), key=lambda item: str(item[0])):
        pos = sum(row["relevant"] == "y" for row in group)
        neg = sum(row["relevant"] == "n" for row in group)
        if pos == 0 or neg == 0:
            raise SystemExit(f"city must include positive and negative examples: {city}")
        city_rows.append({"city": city, "rows": len(group), "positive": pos, "negative": neg})

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_tsv(args.out_dir / "sample_city_counts.tsv", city_rows, ["city", "rows", "positive", "negative"])
    summary = {
        "sample": str(args.sample),
        "rows": len(rows),
        "cities": len(by_city),
        "relevance": dict(relevance_counts),
        "languages": dict(lang_counts),
        "tier_counts": dict(sorted(tier_counts.items())),
        "label_counts": dict(label_counts.most_common()),
    }
    (args.out_dir / "sample_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
