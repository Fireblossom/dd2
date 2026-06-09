#!/usr/bin/env python3
"""Analyze linguistic features of false-positive relevance decisions.

Belongs to Task 3 (Relevance / Data Screening Error Study), not Task 2.
This is a sub-analysis of the relevance study: it operates on the Human=n
false positives emitted by 03_relevance_detection_error_study.py and feeds
the relevance-error report. Despite the word
"linguistic" in its name, it is unrelated to report 04 (Criteria Linguistic
Error Analysis), which analyzes the Human=y criteria-to-class misalignments.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path

import pandas as pd


INPUT = Path("data/main_table_three_model_criteria.tsv")
OUT_DIR = Path("outputs")
FP_DETAILS = OUT_DIR / "03_relevance_detection_false_positive_precision_details.tsv"

SUMMARY_JSON = OUT_DIR / "04_fp_linguistic_analysis_summary.json"
TEXT_FEATURES_OUT = OUT_DIR / "04_fp_text_feature_summary.tsv"
PATTERN_FEATURES_OUT = OUT_DIR / "04_fp_pattern_feature_summary.tsv"
RATIONALE_FEATURES_OUT = OUT_DIR / "04_fp_rationale_feature_summary.tsv"
TOP_TERMS_OUT = OUT_DIR / "04_fp_top_terms_log_odds.tsv"

MODELS = {
    "gemma": {"rel": "gemma_relevant", "crit": "gemma_criteria"},
    "qwen": {"rel": "qwen_relevant", "crit": "qwen_criteria"},
    "deepseek": {"rel": "deepseek_criteria_relevant", "crit": "deepseek_criteria"},
}

TEXT_FEATURES = {
    "identity_label": r"\b(local|locals|native|natives|new yorker|londoner|austinite|texan|sydneysider|parisian|torontonian|vancouverite|hongkonger|singaporean|japanese|dutch|french)\b",
    "birth_growth": r"\b(born|raised|bred|grew up|grow up|native born|lifelong)\b",
    "residence_duration": r"\b(lived|living|moved|resident|residency|years?|decades?|months?|long[ -]?term|permanent address|postcode|zip code)\b",
    "outsider_migration": r"\b(expat|foreigner|immigrant|transplant|tourist|outsider|newcomer|from here|not from here|go back|move back)\b",
    "gatekeeping_boundary": r"\b(real|true|proper|actually|count as|considered|one of us|one of them|belong|belongs|belonging)\b",
    "negation_contrast": r"\b(not|no|never|doesn't|don't|isn't|aren't|without|but|however|rather than|instead|although|though|yet|arbitrary|nonsense|reject|gatekeep)\b",
    "reported_speech_quote": r'("|“|”|\bsaid\b|\bsay\b|\bsays\b|\bpeople say\b|\bpeople think\b|\bclaim\b|\bcalled\b|\bquote\b|&gt;)',
    "question_hypothetical": r"(\?|\bif\b|\bwould\b|\bcould\b|\bshould\b|\bdoes that mean\b|\banyone who\b)",
    "normative_advice": r"\b(should|must|need to|have to|supposed to|at least|try to|learn|deal with it|act like|expected to)\b",
    "language_culture_rules": r"\b(language|speak|pronounce|accent|dialect|culture|customs|etiquette|rules|laws|unwritten|manners|integrate|integration|adapt|blend)\b",
    "civic_legal_admin": r"\b(vote|tax|citizen|citizenship|passport|visa|id|license|legal|law|laws|council|postcode|zip code|local pricing)\b",
    "affect_home_identity": r"\b(love|hate|care|feel|feeling|home|proud|identity|welcome|accepted|hostile|discrimination)\b",
    "practical_advice": r"\b(rent|job|work|commute|restaurant|food|bike|drive|traffic|subway|train|bus|neighborhood|neighbourhood|school)\b",
    "first_person": r"\b(i|i'm|i've|me|my|we|we're|we've|our|us)\b",
    "second_person": r"\b(you|you're|you've|your|y'all|ya)\b",
}

RATIONALE_FEATURES = {
    "birth_growth": r"\b(born|raised|grew up|birth|native)\b",
    "residence_duration": r"\b(length of residence|long[ -]?term|years?|decades?|lived|living|resident|residency|permanent address)\b",
    "current_living": r"\b(live in|living in|current resident|reside|address)\b",
    "language_speech": r"\b(language|speak|speaking|pronunciation|pronounce|accent|dialect|fluent|fluency)\b",
    "knowledge_culture_rules": r"\b(knowledge|know|culture|cultural|customs|etiquette|rules|laws|unwritten|local norms|manners)\b",
    "behavior_practice": r"\b(behavior|behaviour|conduct|etiquette|follow|adherence|use|using|eat|drive|walk|queue|bike|transport|dress|appearance)\b",
    "belonging_identity": r"\b(belong|belonging|identity|identify|self-identification|feel at home|accepted|member)\b",
    "civic_legal": r"\b(citizen|citizenship|passport|visa|tax|vote|legal|id|license)\b",
    "family_heritage_ethnicity": r"\b(family|parents|generations?|heritage|ancestry|ethnic|ethnicity|race|asian|white)\b",
    "wealth_property": r"\b(wealth|money|property|own|ownership|house|homeowner|assets)\b",
}

TOKEN_RE = re.compile(r"[a-z][a-z']{2,}")
STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "you", "your", "are", "was", "were",
    "have", "has", "had", "not", "but", "they", "their", "them", "from", "there",
    "here", "just", "like", "would", "could", "should", "about", "what", "when",
    "where", "who", "why", "how", "all", "out", "our", "can", "will", "been",
    "being", "more", "than", "then", "into", "because", "only", "very", "really",
}


def norm(value: object) -> str:
    text = str(value).strip().lower()
    if text in {"yes", "no"}:
        return text
    if not text:
        return "empty"
    return "other"


def has_feature(text: str, pattern: str) -> bool:
    return re.search(pattern, text, flags=re.I) is not None


def tokenize(text: str) -> list[str]:
    return [tok for tok in TOKEN_RE.findall(text.lower()) if tok not in STOPWORDS]


def rate(n: int, denom: int) -> float:
    return n / denom if denom else 0.0


def log_odds(fp_counter: Counter[str], tn_counter: Counter[str], vocab: set[str]) -> list[dict]:
    fp_total = sum(fp_counter.values())
    tn_total = sum(tn_counter.values())
    vocab_size = max(len(vocab), 1)
    rows = []
    for token in vocab:
        fp = fp_counter[token]
        tn = tn_counter[token]
        if fp + tn < 5:
            continue
        fp_p = (fp + 0.5) / (fp_total + 0.5 * vocab_size)
        tn_p = (tn + 0.5) / (tn_total + 0.5 * vocab_size)
        rows.append(
            {
                "token": token,
                "fp_count": int(fp),
                "tn_count": int(tn),
                "log_odds_fp_vs_tn": math.log(fp_p / tn_p),
            }
        )
    return sorted(rows, key=lambda row: -row["log_odds_fp_vs_tn"])


def add_pattern(df: pd.DataFrame) -> pd.Series:
    parts = []
    for _, row in df.iterrows():
        vals = [norm(row[MODELS[m]["rel"]]) for m in ["gemma", "qwen", "deepseek"]]
        if any(value not in {"yes", "no"} for value in vals):
            parts.append("invalid")
        else:
            parts.append("".join("Y" if value == "yes" else "N" for value in vals))
    return pd.Series(parts, index=df.index)


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    df = pd.read_csv(INPUT, sep="\t", dtype=str).fillna("")
    fp = pd.read_csv(FP_DETAILS, sep="\t", dtype=str).fillna("")
    gold_n = df[df["Human"].str.strip().eq("n")].copy()
    gold_n["combined_text"] = (gold_n["title"].fillna("") + " " + gold_n["text"].fillna("")).str.lower()
    gold_n["pattern_gqd"] = add_pattern(gold_n)

    text_rows = []
    top_term_rows = []
    for model, cfg in MODELS.items():
        pred = gold_n[cfg["rel"]].map(norm)
        model_fp = gold_n[pred.eq("yes")].copy()
        model_tn = gold_n[pred.eq("no")].copy()
        fp_text = model_fp["combined_text"]
        tn_text = model_tn["combined_text"]
        for feature, pattern in TEXT_FEATURES.items():
            fp_count = int(fp_text.map(lambda text: has_feature(text, pattern)).sum())
            tn_count = int(tn_text.map(lambda text: has_feature(text, pattern)).sum())
            text_rows.append(
                {
                    "model": model,
                    "feature": feature,
                    "fp_n": int(len(model_fp)),
                    "fp_count": fp_count,
                    "fp_rate": round(rate(fp_count, len(model_fp)), 4),
                    "tn_n": int(len(model_tn)),
                    "tn_count": tn_count,
                    "tn_rate": round(rate(tn_count, len(model_tn)), 4),
                    "fp_minus_tn_rate": round(rate(fp_count, len(model_fp)) - rate(tn_count, len(model_tn)), 4),
                }
            )
        fp_counter: Counter[str] = Counter()
        tn_counter: Counter[str] = Counter()
        for text in fp_text:
            fp_counter.update(tokenize(text))
        for text in tn_text:
            tn_counter.update(tokenize(text))
        vocab = set(fp_counter) | set(tn_counter)
        for row in log_odds(fp_counter, tn_counter, vocab)[:60]:
            row["model"] = model
            top_term_rows.append(row)

    pattern_rows = []
    for pattern_value, group in gold_n.groupby("pattern_gqd"):
        texts = group["combined_text"]
        for feature, pattern in TEXT_FEATURES.items():
            count = int(texts.map(lambda text: has_feature(text, pattern)).sum())
            pattern_rows.append(
                {
                    "pattern_gqd": pattern_value,
                    "n": int(len(group)),
                    "feature": feature,
                    "count": count,
                    "rate": round(rate(count, len(group)), 4),
                }
            )

    rationale_rows = []
    for model, group in fp.groupby("model"):
        rationales = group["model_criteria_as_rationale"].fillna("").str.lower()
        for feature, pattern in RATIONALE_FEATURES.items():
            count = int(rationales.map(lambda text: has_feature(text, pattern)).sum())
            rationale_rows.append(
                {
                    "model": model,
                    "feature": feature,
                    "fp_n": int(len(group)),
                    "count": count,
                    "rate": round(rate(count, len(group)), 4),
                }
            )

    text_summary = pd.DataFrame(text_rows)
    pattern_summary = pd.DataFrame(pattern_rows)
    rationale_summary = pd.DataFrame(rationale_rows)
    top_terms = pd.DataFrame(top_term_rows)
    text_summary.to_csv(TEXT_FEATURES_OUT, sep="\t", index=False)
    pattern_summary.to_csv(PATTERN_FEATURES_OUT, sep="\t", index=False)
    rationale_summary.to_csv(RATIONALE_FEATURES_OUT, sep="\t", index=False)
    top_terms.to_csv(TOP_TERMS_OUT, sep="\t", index=False)

    summary = {
        "input_false_positive_details": str(FP_DETAILS),
        "gold_n_rows": int(len(gold_n)),
        "model_false_positive_rows": {
            model: int((gold_n[cfg["rel"]].map(norm) == "yes").sum())
            for model, cfg in MODELS.items()
        },
        "pattern_counts_gemma_qwen_deepseek": {
            str(key): int(value) for key, value in gold_n["pattern_gqd"].value_counts().items()
        },
        "top_text_features_by_fp_rate": {},
        "top_rationale_features_by_rate": {},
        "top_terms_by_log_odds": {},
    }
    for model in MODELS:
        sub = text_summary[text_summary["model"].eq(model)].sort_values(
            ["fp_rate", "fp_count"], ascending=False
        )
        summary["top_text_features_by_fp_rate"][model] = sub.head(8).to_dict("records")
        rsub = rationale_summary[rationale_summary["model"].eq(model)].sort_values(
            ["rate", "count"], ascending=False
        )
        summary["top_rationale_features_by_rate"][model] = rsub.head(8).to_dict("records")
        tsub = top_terms[top_terms["model"].eq(model)].sort_values(
            "log_odds_fp_vs_tn", ascending=False
        )
        summary["top_terms_by_log_odds"][model] = tsub.head(20).to_dict("records")

    SUMMARY_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps(summary["pattern_counts_gemma_qwen_deepseek"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
