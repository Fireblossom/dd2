#!/usr/bin/env python3
"""Rebuild data/main_table_three_model_criteria.tsv from refreshed human gold.

Context (2026-05-24 data update): the human annotations were re-done and
delivered as data/english_annotations.tsv (English, dual-annotator + agree flag). That
file dropped all model-prediction columns (gemma/qwen/deepseek). The models
were NOT re-run, so their predictions are unchanged and are recovered from the
archived main table by `id`.

Strategy: use the archived main table as the structural skeleton (keeps the
exact 30-column schema, so scripts 03/04 need no changes) and overwrite only
the human-gold columns from the new English file, keyed by `id`:

    Human               <- english_annotations.Human
    human_criteria      <- english_annotations.annotator1_criteria
    human_mapped        <- english_annotations.annotator1_mapped
    annotator2_criteria <- english_annotations.annotator2_criteria
    annotator2_mapped   <- english_annotations.annotator2_mapped

The 35 duplicate `id` values are verified to be true duplicate rows with
identical gold within the new English file, so an id-keyed overwrite is
unambiguous.
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = Path(os.environ.get("LOCALNESS_ARCHIVE_DIR", ROOT.parent / "archive")).resolve()
SKELETON = ARCHIVE / "main_table_three_model_criteria.tsv"
NEW_GOLD = ROOT / "data" / "english_annotations.tsv"
OUT = ROOT / "data" / "main_table_three_model_criteria.tsv"
ANN2_SRC = ARCHIVE / "annotator2.tsv"
ANN2_OUT = ROOT / "data" / "annotator2.tsv"

GOLD_MAP = {
    "Human": "Human",
    "human_criteria": "annotator1_criteria",
    "human_mapped": "annotator1_mapped",
    "annotator2_criteria": "annotator2_criteria",
    "annotator2_mapped": "annotator2_mapped",
}

# Task 1 judge files (analysis_inputs/) store the human gold side
# (Human/human_criteria/human_mapped/human_big) alongside the LLM judges'
# A-D assignment of each model's criteria. The judge side depends only on the
# (unchanged) model criteria, so it stays valid; only the human gold side must
# be refreshed from the new annotation. human_big is recomputed locally from
# the 27-class taxonomy below -- no LLM call is needed to redo Task 1.
ANALYSIS_INPUTS = ROOT / "analysis_inputs"
JUDGE_FILES = [
    "02_criteria_alignment_gemma_qwen_judge_gemma7999_rows.tsv",
    "02_criteria_alignment_gemma_qwen_judge_qwen8000_rows.tsv",
    "02_criteria_alignment_gemma_qwen_judge_deepseek8001_rows.tsv",
    "02_criteria_alignment_deepseek_judge_gemma7999_rows.tsv",
    "02_criteria_alignment_deepseek_judge_qwen8000_rows.tsv",
    "02_criteria_alignment_deepseek_judge_deepseek8001_rows.tsv",
]
# 27-class label prefix -> A/B/C/D (kept in sync with scripts/01 BIG_CLASS).
BIG_CLASS = {
    1: "A", 2: "A", 4: "A", 5: "A", 9: "A", 23: "A", 26: "A",
    3: "B", 7: "B", 8: "B", 10: "B", 22: "B", 24: "B",
    11: "C", 12: "C", 13: "C", 14: "C", 15: "C", 16: "C", 21: "C",
    6: "D", 17: "D", 18: "D", 19: "D", 20: "D", 25: "D", 27: "D",
}


def human_big(mapped: str) -> str:
    bigs = set()
    for label in str(mapped).split(";"):
        prefix = label.split(".", 1)[0].strip()
        if prefix.isdigit() and int(prefix) in BIG_CLASS:
            bigs.add(BIG_CLASS[int(prefix)])
    return "".join(sorted(bigs))


def alignment_status(human: str, pred: str) -> str:
    # Deterministic A-D set comparison, identical to optional_01.status().
    h = set(str(human)) if human else set()
    p = set(str(pred)) if pred else set()
    if not p:
        return "missing"
    if h == p:
        return "exact"
    if h & p:
        return "partial"
    return "wrong"


def refresh_judge_files(new: pd.DataFrame) -> int:
    g = new[["id", "Human", "annotator1_criteria", "annotator1_mapped"]].drop_duplicates()
    g = g.set_index("id")
    patched = 0
    for name in JUDGE_FILES:
        path = ANALYSIS_INPUTS / name
        bak = path.with_suffix(path.suffix + ".bak")
        if not bak.exists():
            bak.write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
        df = pd.read_csv(bak, sep="\t", dtype=str).fillna("")
        df["Human"] = df["id"].map(g["Human"]).values
        df["human_criteria"] = df["id"].map(g["annotator1_criteria"]).values
        df["human_mapped"] = df["id"].map(g["annotator1_mapped"]).values
        df["human_big"] = df["human_mapped"].map(human_big)
        # Recompute every judge's alignment status against the new human_big.
        # The judge's A-D assignment of the model criteria ("*_big_*") is
        # unchanged (model criteria did not change); only the human side moved.
        for col in [c for c in df.columns if "_status_" in c]:
            big_col = col.replace("_status_", "_big_")
            if big_col in df.columns:
                df[col] = [
                    alignment_status(h, p)
                    for h, p in zip(df["human_big"], df[big_col])
                ]
        df.to_csv(path, sep="\t", index=False)
        patched += 1
    return patched


def main() -> None:
    for path in [SKELETON, NEW_GOLD, ANN2_SRC]:
        if not path.exists():
            raise SystemExit(
                f"required refresh input not found: {path}\n"
                "Set LOCALNESS_ARCHIVE_DIR to the private archive root, or run "
                "scripts/run_all.sh without REFRESH_GOLD=1 to use packaged artifacts."
            )

    base = pd.read_csv(SKELETON, sep="\t", dtype=str).fillna("")
    new = pd.read_csv(NEW_GOLD, sep="\t", dtype=str).fillna("")

    if set(base["id"]) != set(new["id"]):
        raise SystemExit("id sets differ between archived skeleton and new gold")

    # Build id -> gold map; verify duplicate ids carry consistent gold.
    gold = new[["id", *GOLD_MAP.values()]].drop_duplicates()
    dup = gold["id"][gold["id"].duplicated()].unique()
    if len(dup):
        raise SystemExit(f"{len(dup)} ids have inconsistent gold in new file: {dup[:5]}")
    gold = gold.set_index("id")

    overwritten = 0
    for tgt, src in GOLD_MAP.items():
        mapped = base["id"].map(gold[src])
        if mapped.isna().any():
            missing = base.loc[mapped.isna(), "id"].tolist()[:5]
            raise SystemExit(f"unmapped ids for column {tgt}: {missing}")
        base[tgt] = mapped.values
        overwritten += 1

    # Drop 35 duplicate-id rows (true duplicate posts/comments). Keep the copy
    # with a non-empty `source` when copies differ only in that field. These
    # dups are all Human in {n, ?, !} (no y), so Task 1 is unaffected; Task 3
    # relevance loses 30 gold-n rows.
    before = len(base)
    base["__src_rank"] = (base["source"].str.strip() == "").astype(int)
    base = (
        base.sort_values("__src_rank")
        .drop_duplicates("id", keep="first")
        .drop(columns="__src_rank")
        .sort_index()
    )
    print(f"deduplicated main table: {before} -> {len(base)} rows ({before - len(base)} dup rows dropped)")

    base.to_csv(OUT, sep="\t", index=False)
    # annotator2.tsv only feeds the (non-meaningful) relevance IAA in script 01;
    # the new English file has no independent annotator2 y/n column, so restore
    # the archived file unchanged.
    ANN2_OUT.write_text(ANN2_SRC.read_text(encoding="utf-8"), encoding="utf-8")

    patched = refresh_judge_files(new)

    print(f"rebuilt {OUT}: {len(base)} rows, overwrote {overwritten} gold columns")
    print(f"refreshed human gold in {patched} Task-1 judge files (human_big recomputed)")
    print("Human distribution:", base["Human"].str.strip().value_counts().to_dict())


if __name__ == "__main__":
    main()
