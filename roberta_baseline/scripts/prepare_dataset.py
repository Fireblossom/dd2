#!/usr/bin/env python3
"""Build the merged zh+en dataset with fixed stratified 5-fold splits.

Run this ONCE (it is already run before packaging, output committed under
data/). The splits are deterministic given --seed so every GPU/fold reads the
identical fold assignment.

Tasks supported downstream:
  - relevance : binary y/n (Human=y -> 1, Human=n -> 0)
  - abcd      : multilabel A-D, restricted to Human=y rows

Leakage controls:
  - English has 35 true duplicate-id rows; we drop them (keep one copy).
  - uid = "<lang>:<id>" so zh/en ids never collide.
  - stratify on (lang x relevance) so both languages and both classes stay
    balanced across folds.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def stratified_folds(strata: pd.Series, n_splits: int, seed: int) -> np.ndarray:
    """Deterministic stratified fold assignment without sklearn.

    Within each stratum, shuffle (seeded) and deal rows round-robin into folds,
    so each fold gets a near-equal share of every stratum.
    """
    rng = np.random.RandomState(seed)
    fold = np.full(len(strata), -1, dtype=int)
    for value in pd.unique(strata):
        idx = np.where(strata.values == value)[0]
        rng.shuffle(idx)
        fold[idx] = np.arange(len(idx)) % n_splits
    return fold

# 27-class label prefix -> A/B/C/D (shared taxonomy across zh and en).
BIG_CLASS = {
    1: "A", 2: "A", 4: "A", 5: "A", 9: "A", 23: "A", 26: "A",
    3: "B", 7: "B", 8: "B", 10: "B", 22: "B", 24: "B",
    11: "C", 12: "C", 13: "C", 14: "C", 15: "C", 16: "C", 21: "C",
    6: "D", 17: "D", 18: "D", 19: "D", 20: "D", 25: "D", 27: "D",
}


def to_abcd(mapped: str) -> str:
    bigs = set()
    for label in str(mapped).split(";"):
        prefix = label.split(".", 1)[0].strip()
        if prefix.isdigit() and int(prefix) in BIG_CLASS:
            bigs.add(BIG_CLASS[int(prefix)])
    return "".join(sorted(bigs))


def join_text(title: str, text: str) -> str:
    return " ".join(p.strip() for p in [str(title), str(text)] if p and str(p).strip())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--en", default="../../data/english_annotations.tsv")
    ap.add_argument("--zh", default="../../data/chinese_annotations.tsv")
    ap.add_argument("--out", default="../data/merged_folds.tsv")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    en = pd.read_csv(args.en, sep="\t", dtype=str).fillna("")
    zh = pd.read_csv(args.zh, sep="\t", dtype=str).fillna("")

    # English: drop 35 duplicate-id rows (keep copy with non-empty source).
    en["__r"] = (en["source"].str.strip() == "").astype(int)
    en = en.sort_values("__r").drop_duplicates("id", keep="first").drop(columns="__r")

    def build(df: pd.DataFrame, lang: str, map_col: str) -> pd.DataFrame:
        out = pd.DataFrame()
        out["lang"] = [lang] * len(df)
        out["id"] = df["id"].values
        out["uid"] = lang + ":" + df["id"].astype(str)
        out["city"] = df["city"].values
        out["text"] = [join_text(t, x) for t, x in zip(df["title"], df["text"])]
        out["human"] = df["Human"].str.strip().values
        out["mapped"] = df[map_col].values
        return out

    merged = pd.concat(
        [build(en, "en", "annotator1_mapped"), build(zh, "zh", "human_mapped")],
        ignore_index=True,
    )

    # Keep only binary-relevance rows (Human in {y,n}); ?/!/- are unlabeled.
    merged = merged[merged["human"].isin(["y", "n"])].copy()
    merged["relevant"] = (merged["human"] == "y").astype(int)
    merged["abcd"] = merged.apply(
        lambda r: to_abcd(r["mapped"]) if r["human"] == "y" else "", axis=1
    )
    merged = merged[merged["text"].str.len() > 0].reset_index(drop=True)

    # Stratified k-fold on (lang x relevance).
    stratum = merged["lang"] + "_" + merged["relevant"].astype(str)
    merged["fold"] = stratified_folds(stratum, args.folds, args.seed)

    cols = ["uid", "lang", "id", "city", "fold", "relevant", "abcd", "mapped", "human", "text"]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    merged[cols].to_csv(args.out, sep="\t", index=False)

    print(f"wrote {args.out}: {len(merged)} rows")
    print("by language:", merged["lang"].value_counts().to_dict())
    print("relevance:", merged["relevant"].value_counts().to_dict())
    print("fold sizes:", merged["fold"].value_counts().sort_index().to_dict())
    print("per-fold relevance balance:")
    print(merged.groupby(["fold", "lang"])["relevant"].mean().round(3).to_string())


if __name__ == "__main__":
    main()
