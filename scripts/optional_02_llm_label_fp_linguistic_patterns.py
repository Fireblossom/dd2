#!/usr/bin/env python3
"""Use a local LLM to label linguistic mechanisms behind false positives.

This optional script is not part of deterministic `run_all.sh`; it calls a
local OpenAI-compatible endpoint. It labels each unique Human=n text that at
least one model incorrectly judged relevant, while preserving the criteria
strings supplied by the FP model(s).
"""

from __future__ import annotations

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests


FP_DETAILS = Path("outputs/03_relevance_detection_false_positive_precision_details.tsv")
OUT_DIR = Path("outputs")
CKPT_DEFAULT = Path("analysis_inputs/04_fp_llm_linguistic_labels_checkpoint.jsonl")

LABELS_OUT = OUT_DIR / "04_fp_llm_linguistic_labels.tsv"
COUNTS_OUT = OUT_DIR / "04_fp_llm_linguistic_model_counts.tsv"
SUMMARY_OUT = OUT_DIR / "04_fp_llm_linguistic_summary.json"

MECHANISMS = [
    "self_credential_or_background",
    "quoted_or_refuted_gatekeeping",
    "localness_mention_without_rule",
    "integration_advice_overread",
    "practical_advice_overread",
    "affective_belonging_overread",
    "civic_policy_or_institution_overread",
    "hypothetical_or_question_overread",
    "humor_sarcasm_hyperbole",
    "tourist_outsider_contrast_overread",
    "language_culture_norm_overread",
    "residence_boundary_overread",
    "other",
]

OVERREAD_TARGETS = {
    "birth_growth",
    "residence_duration",
    "language_culture",
    "civic_legal",
    "behavior",
    "belonging_identity",
    "ethnicity_appearance",
    "practical_knowledge",
    "other",
}
JSON_RESPONSE_FORMAT = {"type": "json_object"}
RUN_VERSION = "thinking_json_v1"


PROMPT = """You are a sociolinguistic and pragmatic annotation assistant. The item below is a Human=n text, meaning the human annotation says it does not propose a valid criterion for who counts as local or as a member. At least one LLM nevertheless predicted yes and produced criteria. Identify the main linguistic mechanism behind this false positive.

Choose exactly one primary_mechanism from this list:
- self_credential_or_background: birth, upbringing, long residence, or similar details are speaker background or authority claims, not membership rules
- quoted_or_refuted_gatekeeping: the text quotes, reports, or rejects a gatekeeping standard that the LLM treats as the author's claim
- localness_mention_without_rule: the text mentions identity words such as local/native/foreigner but does not propose a criterion
- integration_advice_overread: advice about integration, language learning, or cultural adaptation is overread as a localness standard
- practical_advice_overread: advice about housing, work, transport, restaurants, or daily life is overread as localness criteria
- affective_belonging_overread: affective belonging language such as love/home/belong/welcome is overread as a rule
- civic_policy_or_institution_overread: law, tax, voting, ID, public policy, or institutional discussion is overread as an identity standard
- hypothetical_or_question_overread: questions, hypotheticals, rhetorical questions, or conditional statements are stabilized into real standards
- humor_sarcasm_hyperbole: jokes, exaggeration, or sarcastic thresholds are treated as serious standards
- tourist_outsider_contrast_overread: tourist, outsider, newcomer, or migrant contrasts are overread as local identity rules
- language_culture_norm_overread: language, culture, rules, or etiquette cues are over-interpreted as identity standards
- residence_boundary_overread: residence, boundary, postcode, or administrative-area cues are over-interpreted as identity standards
- other

You may provide secondary_mechanisms, but they must come from the same label set.
Also provide 2-5 cues: surface or pragmatic cues that likely triggered the LLM error.
Set overread_target to one of birth_growth / residence_duration / language_culture / civic_legal / behavior / belonging_identity / ethnicity_appearance / practical_knowledge / other.

Return exactly one JSON object:
{{"case_id":"...", "primary_mechanism":"...", "secondary_mechanisms":["..."], "overread_target":"...", "cues":["..."], "short_explanation":"short English explanation"}}
Do not return markdown.

ITEM:
__ITEM__
"""


def excerpt(value: object, limit: int = 900) -> str:
    return re.sub(r"\s+", " ", str(value)).strip()[:limit]


def clean_json(text: str) -> list[dict]:
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.I | re.S).strip()
    try:
        obj = json.loads(text)
    except Exception:
        match = re.search(r"(\[.*\])", text, flags=re.S)
        if not match:
            match = re.search(r"(\{.*\})", text, flags=re.S)
        if not match:
            raise ValueError(f"no JSON object/array: {text[:300]}")
        obj = json.loads(match.group(1))
    if isinstance(obj, dict):
        obj = obj.get("items") or obj.get("results") or [obj]
    return obj


def build_cases(fp: pd.DataFrame) -> list[dict]:
    grouped = []
    group_cols = ["city", "id"]
    for (city, item_id), group in fp.groupby(group_cols, sort=False):
        models = sorted(group["model"].unique())
        criteria = {
            row["model"]: excerpt(row["model_criteria_as_rationale"], 260)
            for _, row in group.iterrows()
        }
        first = group.iloc[0]
        grouped.append(
            {
                "case_id": f"{city}::{item_id}",
                "city": city,
                "id": item_id,
                "fp_models": ",".join(models),
                "title": excerpt(first.get("title_excerpt", ""), 180),
                "text": excerpt(first.get("text_excerpt", ""), 900),
                "model_criteria": criteria,
                "matched_keywords": excerpt(first.get("matched_keywords", ""), 260),
                "permalink": first.get("permalink", ""),
            }
        )
    return grouped


def call_llm_item(url: str, model: str, item: dict, max_tokens: int) -> dict:
    body = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": PROMPT.replace("__ITEM__", json.dumps(item, ensure_ascii=False)),
            }
        ],
        "temperature": 0,
        "max_tokens": max(max_tokens, 1200),
        "chat_template_kwargs": {"enable_thinking": True},
        "response_format": JSON_RESPONSE_FORMAT,
    }
    response = requests.post(url, json=body, timeout=240)
    response.raise_for_status()
    message = response.json()["choices"][0]["message"]
    content = message.get("content") or message.get("reasoning") or ""
    parsed = clean_json(content)
    obj = parsed[0] if parsed else {"case_id": item["case_id"], "primary_mechanism": "other"}
    obj["case_id"] = item["case_id"]
    return obj


def normalize_label(label: object) -> str:
    text = str(label or "").strip()
    return text if text in MECHANISMS else "other"


def normalize_target(label: object) -> str:
    text = str(label or "").strip()
    aliases = {
        "culture": "language_culture",
        "residence_boundary": "residence_duration",
        "residence_boundary_overread": "residence_duration",
    }
    text = aliases.get(text, text)
    return text if text in OVERREAD_TARGETS else "other"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8000/v1/chat/completions")
    parser.add_argument("--model", default="Qwen/Qwen3.6-27B")
    parser.add_argument("--checkpoint", default=str(CKPT_DEFAULT))
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--max-tokens", type=int, default=5000)
    args = parser.parse_args()

    OUT_DIR.mkdir(exist_ok=True)
    checkpoint = Path(args.checkpoint)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)

    fp = pd.read_csv(FP_DETAILS, sep="\t", dtype=str).fillna("")
    cases = build_cases(fp)

    done: dict[str, dict] = {}
    if checkpoint.exists():
        with checkpoint.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    obj = json.loads(line)
                    if obj.get("_run_version") == RUN_VERSION:
                        done[str(obj["case_id"])] = obj

    todo = [case for case in cases if case["case_id"] not in done]
    print(f"unique_fp_cases={len(cases)} done={len(done)} to_call={len(todo)}", flush=True)

    def process_item(case: dict) -> dict:
        try:
            return call_llm_item(args.url, args.model, case, args.max_tokens)
        except Exception as exc:
            return {
                "case_id": case["case_id"],
                "primary_mechanism": "other",
                "secondary_mechanisms": [],
                "overread_target": "other",
                "cues": [],
                "short_explanation": f"LLM labeling failed: {exc}"[:160],
                "_run_version": RUN_VERSION,
            }

    with checkpoint.open("a", encoding="utf-8") as handle:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = [executor.submit(process_item, case) for case in todo]
            processed = 0
            for future in as_completed(futures):
                label = future.result()
                label["primary_mechanism"] = normalize_label(label.get("primary_mechanism"))
                if not isinstance(label.get("secondary_mechanisms"), list):
                    label["secondary_mechanisms"] = []
                if not isinstance(label.get("cues"), list):
                    label["cues"] = []
                label["_run_version"] = RUN_VERSION
                done[str(label["case_id"])] = label
                handle.write(json.dumps(label, ensure_ascii=False) + "\n")
                processed += 1
                if processed % 100 == 0 or processed == len(todo):
                    handle.flush()
                    print(f"processed={processed}/{len(todo)}", flush=True)

    cases_df = pd.DataFrame(cases)
    labels_df = pd.DataFrame(done.values())
    merged = cases_df.merge(labels_df, on="case_id", how="left")
    merged["primary_mechanism"] = merged["primary_mechanism"].map(normalize_label)
    merged["overread_target"] = merged["overread_target"].map(normalize_target)
    for col in ["secondary_mechanisms", "cues"]:
        merged[col] = merged[col].map(lambda value: ";".join(value) if isinstance(value, list) else str(value))
    merged.to_csv(LABELS_OUT, sep="\t", index=False)

    rows = []
    for model, group in fp.groupby("model"):
        tmp = group.assign(case_id=group["city"] + "::" + group["id"]).merge(
            merged[["case_id", "primary_mechanism", "overread_target"]],
            on="case_id",
            how="left",
        )
        total = len(tmp)
        for mechanism, count in tmp["primary_mechanism"].fillna("other").value_counts().items():
            rows.append(
                {
                    "model": model,
                    "type": "primary_mechanism",
                    "label": mechanism,
                    "count": int(count),
                    "rate": count / total if total else 0,
                }
            )
        for target, count in tmp["overread_target"].fillna("other").value_counts().items():
            rows.append(
                {
                    "model": model,
                    "type": "overread_target",
                    "label": target,
                    "count": int(count),
                    "rate": count / total if total else 0,
                }
            )
    counts = pd.DataFrame(rows)
    counts.to_csv(COUNTS_OUT, sep="\t", index=False)

    summary = {
        "llm_model": args.model,
        "url": args.url,
        "run_version": RUN_VERSION,
        "chat_template_kwargs": {"enable_thinking": True},
        "response_format": JSON_RESPONSE_FORMAT,
        "unique_false_positive_cases": int(len(cases_df)),
        "false_positive_model_rows": int(len(fp)),
        "primary_mechanism_counts_unique_cases": merged["primary_mechanism"].fillna("other").value_counts().to_dict(),
        "overread_target_counts_unique_cases": merged["overread_target"].fillna("other").value_counts().to_dict(),
        "outputs": {
            "labels": str(LABELS_OUT),
            "model_counts": str(COUNTS_OUT),
        },
    }
    SUMMARY_OUT.write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
