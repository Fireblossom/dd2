#!/usr/bin/env python3
"""Compute inter-annotator agreement for human_mapped vs annotator2_mapped."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd


INPUT = Path("data/main_table_three_model_criteria.tsv")
ANN2_RAW = Path("data/annotator2.tsv")
OUT_DIR = Path("outputs")
SUMMARY_OUT = OUT_DIR / "01_annotation_iaa_summary.json"
PER_LABEL_OUT = OUT_DIR / "01_annotation_iaa_per_label.tsv"
DISAGREEMENTS_OUT = OUT_DIR / "01_annotation_iaa_disagreements.tsv"

ANN2_YN_COL = "annotator2_relevance"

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


def split_labels(value: object) -> frozenset[str]:
    text = str(value).strip()
    if not text or text == "-":
        return frozenset()
    return frozenset(part.strip() for part in text.split(";") if part.strip())


def label_to_big(label: str) -> str | None:
    prefix = label.split(".", 1)[0].strip()
    if not prefix.isdigit():
        return None
    return BIG_CLASS.get(int(prefix))


def to_big_set(labels: frozenset[str]) -> frozenset[str]:
    return frozenset(big for label in labels if (big := label_to_big(label)))


def cohen_kappa_from_pairs(pairs: list[tuple[object, object]]) -> float | None:
    n = len(pairs)
    if n == 0:
        return None
    agree = sum(a == b for a, b in pairs) / n
    left = Counter(a for a, _ in pairs)
    right = Counter(b for _, b in pairs)
    labels = set(left) | set(right)
    expected = sum((left[label] / n) * (right[label] / n) for label in labels)
    if abs(1 - expected) < 1e-12:
        return None
    return (agree - expected) / (1 - expected)


def jaccard_distance(left: frozenset[str], right: frozenset[str]) -> float:
    union = left | right
    if not union:
        return 0.0
    return 1.0 - (len(left & right) / len(union))


def masi_distance(left: frozenset[str], right: frozenset[str]) -> float:
    """MASI distance for set-valued labels.

    This follows the common NLTK/Passonneau formulation:
    distance = 1 - Jaccard(left, right) * m, where m gives extra credit for
    exact match (1), subset/superset relation (2/3), and partial overlap (1/3).
    """
    if left == right:
        return 0.0
    intersection = left & right
    if not intersection:
        return 1.0
    union = left | right
    if left < right or right < left:
        m = 2.0 / 3.0
    else:
        m = 1.0 / 3.0
    return 1.0 - (len(intersection) / len(union)) * m


def krippendorff_alpha_distance(
    pairs: list[tuple[frozenset[str], frozenset[str]]],
    distance_fn,
) -> float | None:
    """Krippendorff's alpha for two coders with a custom distance function."""
    if not pairs:
        return None
    observed = sum(distance_fn(left, right) for left, right in pairs) / len(pairs)
    annotations = [label for pair in pairs for label in pair]
    n = len(annotations)
    if n <= 1:
        return None
    total = 0.0
    for i, left in enumerate(annotations):
        for j, right in enumerate(annotations):
            if i == j:
                continue
            total += distance_fn(left, right)
    expected = total / (n * (n - 1))
    if expected <= 1e-12:
        return None
    return 1.0 - observed / expected


def multilabel_metrics(df: pd.DataFrame, left_col: str, right_col: str, prefix: str) -> dict:
    left_sets = df[left_col].tolist()
    right_sets = df[right_col].tolist()
    n = len(df)
    exact = sum(a == b for a, b in zip(left_sets, right_sets))
    overlap = sum(bool(a & b) for a, b in zip(left_sets, right_sets))
    jaccards = []
    f1s = []
    inter_total = left_total = right_total = union_total = 0
    for a, b in zip(left_sets, right_sets):
        inter = len(a & b)
        union = len(a | b)
        inter_total += inter
        union_total += union
        left_total += len(a)
        right_total += len(b)
        jaccards.append(1.0 if union == 0 else inter / union)
        denom = len(a) + len(b)
        f1s.append(1.0 if denom == 0 else 2 * inter / denom)

    micro_precision = inter_total / right_total if right_total else None
    micro_recall = inter_total / left_total if left_total else None
    micro_f1 = (
        2 * micro_precision * micro_recall / (micro_precision + micro_recall)
        if micro_precision is not None
        and micro_recall is not None
        and micro_precision + micro_recall > 0
        else None
    )

    set_pairs = [(tuple(sorted(a)), tuple(sorted(b))) for a, b in zip(left_sets, right_sets)]
    exact_set_kappa = cohen_kappa_from_pairs(set_pairs)
    frozenset_pairs = list(zip(left_sets, right_sets))
    masi_distances = [masi_distance(left, right) for left, right in frozenset_pairs]
    jaccard_distances = [jaccard_distance(left, right) for left, right in frozenset_pairs]

    labels = sorted(set().union(*left_sets, *right_sets), key=str)
    flattened_pairs = []
    per_label_rows = []
    for label in labels:
        pairs = [(label in a, label in b) for a, b in zip(left_sets, right_sets)]
        flattened_pairs.extend(pairs)
        both = sum(a and b for a, b in pairs)
        left_only = sum(a and not b for a, b in pairs)
        right_only = sum((not a) and b for a, b in pairs)
        neither = sum((not a) and (not b) for a, b in pairs)
        kappa = cohen_kappa_from_pairs(pairs)
        denom = 2 * both + left_only + right_only
        per_label_rows.append(
            {
                "scope": prefix,
                "label": label,
                "ann1_count": both + left_only,
                "ann2_count": both + right_only,
                "both": both,
                "ann1_only": left_only,
                "ann2_only": right_only,
                "neither": neither,
                "jaccard": both / (both + left_only + right_only)
                if both + left_only + right_only
                else None,
                "f1": 2 * both / denom if denom else None,
                "kappa": kappa,
            }
        )

    return {
        "n": n,
        "exact_match": exact,
        "exact_match_rate": exact / n if n else None,
        "any_overlap": overlap,
        "any_overlap_rate": overlap / n if n else None,
        "mean_jaccard": sum(jaccards) / n if n else None,
        "mean_pair_f1": sum(f1s) / n if n else None,
        "micro_precision_ann2_vs_ann1": micro_precision,
        "micro_recall_ann2_vs_ann1": micro_recall,
        "micro_f1": micro_f1,
        "exact_set_kappa": exact_set_kappa,
        "flattened_binary_kappa": cohen_kappa_from_pairs(flattened_pairs),
        "mean_masi_similarity": 1.0 - (sum(masi_distances) / n) if n else None,
        "krippendorff_alpha_masi": krippendorff_alpha_distance(
            frozenset_pairs, masi_distance
        ),
        "krippendorff_alpha_jaccard": krippendorff_alpha_distance(
            frozenset_pairs, jaccard_distance
        ),
        "left_label_total": left_total,
        "right_label_total": right_total,
        "intersection_total": inter_total,
        "union_total": union_total,
        "per_label_rows": per_label_rows,
    }


def disagreement_rows(df: pd.DataFrame, left_col: str, right_col: str) -> pd.DataFrame:
    rows = []
    for _, row in df.iterrows():
        left = row[left_col]
        right = row[right_col]
        if left == right:
            continue
        rows.append(
            {
                "id": row["id"],
                "city": row["city"],
                "Human": row["Human"],
                "human_criteria": row["human_criteria"],
                "annotator2_criteria": row["annotator2_criteria"],
                "human_mapped": row["human_mapped"],
                "annotator2_mapped": row["annotator2_mapped"],
                "ann1_set": "; ".join(sorted(left)),
                "ann2_set": "; ".join(sorted(right)),
                "ann1_only": "; ".join(sorted(left - right)),
                "ann2_only": "; ".join(sorted(right - left)),
                "text": row["text"],
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    full = pd.read_csv(INPUT, sep="\t", dtype=str).fillna("")
    ann2 = pd.read_csv(ANN2_RAW, sep="\t", dtype=str).fillna("")

    overlap = full.merge(ann2[["id", ANN2_YN_COL]], on="id", how="inner")
    overlap["ann2_relevance"] = overlap[ANN2_YN_COL].str.strip().str.lower()
    overlap["ann1_relevance"] = overlap["Human"].str.strip().str.lower()
    overlap["ann1_labels"] = overlap["human_mapped"].map(split_labels)
    overlap["ann2_labels"] = overlap["annotator2_mapped"].map(split_labels)
    overlap["ann1_big"] = overlap["ann1_labels"].map(to_big_set)
    overlap["ann2_big"] = overlap["ann2_labels"].map(to_big_set)

    both_mapped = overlap[
        overlap["ann1_labels"].map(bool) & overlap["ann2_labels"].map(bool)
    ].copy()
    end_to_end = overlap.copy()

    summary = {
        "input": str(INPUT),
        "annotator2_raw": str(ANN2_RAW),
        "ann2_raw_rows": int(len(ann2)),
        "ann2_raw_unique_ids": int(ann2["id"].nunique()),
        "overlap_rows": int(len(overlap)),
        "ann2_unmatched_ids": sorted(set(ann2["id"]) - set(full["id"])),
        "relevance": {
            "note": "Annotator2 relevance column contains only y in the raw file, so chance-corrected y/n IAA is not meaningful as a balanced relevance task.",
            "ann2_counts_raw": ann2[ANN2_YN_COL].str.strip().str.lower().value_counts().to_dict(),
            "ann1_counts_on_overlap": overlap["ann1_relevance"].value_counts().to_dict(),
            "ann2_counts_on_overlap": overlap["ann2_relevance"].value_counts().to_dict(),
            "observed_agreement_on_overlap": float(
                (overlap["ann1_relevance"] == overlap["ann2_relevance"]).mean()
            )
            if len(overlap)
            else None,
            "cohen_kappa_on_overlap": cohen_kappa_from_pairs(
                list(zip(overlap["ann1_relevance"], overlap["ann2_relevance"]))
            ),
        },
        "coverage": {
            "overlap_rows": int(len(overlap)),
            "ann1_mapped_nonempty": int(overlap["ann1_labels"].map(bool).sum()),
            "ann2_mapped_nonempty": int(overlap["ann2_labels"].map(bool).sum()),
            "both_mapped_nonempty": int(len(both_mapped)),
        },
        "criteria_27_end_to_end_overlap": None,
        "criteria_27_both_mapped": None,
        "bigclass_abcd_end_to_end_overlap": None,
        "bigclass_abcd_both_mapped": None,
        "top_disagreements": {},
    }

    metrics = {
        "criteria_27_end_to_end_overlap": multilabel_metrics(
            end_to_end, "ann1_labels", "ann2_labels", "criteria_27_end_to_end_overlap"
        ),
        "criteria_27_both_mapped": multilabel_metrics(
            both_mapped, "ann1_labels", "ann2_labels", "criteria_27_both_mapped"
        ),
        "bigclass_abcd_end_to_end_overlap": multilabel_metrics(
            end_to_end, "ann1_big", "ann2_big", "bigclass_abcd_end_to_end_overlap"
        ),
        "bigclass_abcd_both_mapped": multilabel_metrics(
            both_mapped, "ann1_big", "ann2_big", "bigclass_abcd_both_mapped"
        ),
    }

    per_label_frames = []
    for key, value in metrics.items():
        per_label_frames.extend(value.pop("per_label_rows"))
        summary[key] = value

    # Top miss/extra diagnostics for the conditional fine-label setting.
    miss = Counter()
    extra = Counter()
    pair = Counter()
    for _, row in both_mapped.iterrows():
        left = row["ann1_labels"]
        right = row["ann2_labels"]
        for label in left - right:
            miss[label] += 1
        for label in right - left:
            extra[label] += 1
        for l in left - right:
            for r in right - left:
                pair[(l, r)] += 1
    summary["top_disagreements"] = {
        "ann1_label_not_in_ann2": miss.most_common(20),
        "ann2_label_not_in_ann1": extra.most_common(20),
        "label_substitution_pairs": [
            {"ann1_only": l, "ann2_only": r, "n": n}
            for (l, r), n in pair.most_common(20)
        ],
    }

    SUMMARY_OUT.write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    pd.DataFrame(per_label_frames).to_csv(PER_LABEL_OUT, sep="\t", index=False)
    disagreement_rows(both_mapped, "ann1_labels", "ann2_labels").to_csv(
        DISAGREEMENTS_OUT, sep="\t", index=False
    )

    concise = {
        "relevance": summary["relevance"],
        "coverage": summary["coverage"],
        "criteria_27_both_mapped": summary["criteria_27_both_mapped"],
        "bigclass_abcd_both_mapped": summary["bigclass_abcd_both_mapped"],
    }
    print(json.dumps(concise, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
