#!/usr/bin/env python3
"""Generate first-stage relevance and criteria fields for one or more models.

This optional cold-start script assumes no model criteria have been generated
yet. It calls OpenAI-compatible local vLLM endpoints and writes the resulting
relevance/criteria columns into the main three-model table. The deterministic
reports do not call this script; they reuse saved model outputs.
"""

from __future__ import annotations

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests

MODEL_CONFIGS = {
    "gemma": {
        "url": "http://localhost:7999/v1/chat/completions",
        "model": "google/gemma-4-31B-it",
        "chat_template_kwargs": {"enable_thinking": True},
        "relevant_col": "gemma_relevant",
        "criteria_col": "gemma_criteria",
        "valid_evidence_col": "gemma_valid_evidence",
        "invalid_evidence_col": "gemma_invalid_evidence",
    },
    "qwen": {
        "url": "http://localhost:8000/v1/chat/completions",
        "model": "Qwen/Qwen3.6-27B",
        "chat_template_kwargs": {"enable_thinking": True},
        "relevant_col": "qwen_relevant",
        "criteria_col": "qwen_criteria",
        "valid_evidence_col": "qwen_valid_evidence",
        "invalid_evidence_col": "qwen_invalid_evidence",
    },
    "deepseek": {
        "url": "http://localhost:8001/v1/chat/completions",
        "model": "deepseek-ai/DeepSeek-V4-Flash",
        "chat_template_kwargs": {"enable_thinking": True},
        "relevant_col": "deepseek_criteria_relevant",
        "criteria_col": "deepseek_criteria",
        "valid_evidence_col": "deepseek_valid_evidence",
        "invalid_evidence_col": "deepseek_invalid_evidence",
    },
}

JSON_RESPONSE_FORMAT = {"type": "json_object"}
PROMPT_VERSION = "evidence_v5_category_multilabel_all_thinking_json"
DEFAULT_PROMPT_PATH = (
    Path(__file__).resolve().parents[1]
    / "prompts"
    / "relevance_screening_prompt_with_fp_guidance.txt"
)
SYSTEM_PROMPT = DEFAULT_PROMPT_PATH.read_text(encoding="utf-8")

def clean_json(content: str) -> dict:
    content = (content or "").strip()
    content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content, flags=re.I | re.S).strip()
    try:
        return json.loads(content)
    except Exception:
        decoder = json.JSONDecoder()
        candidates = []
        for match in re.finditer(r"\{", content):
            try:
                parsed, _ = decoder.raw_decode(content[match.start() :])
            except Exception:
                continue
            if isinstance(parsed, dict):
                candidates.append(parsed)
        for candidate in reversed(candidates):
            if "criteria" in candidate and "relevant" in candidate:
                return candidate
        if candidates:
            return candidates[-1]
        raise ValueError(f"no JSON object in response: {content[:200]}")


def dedupe(items: list[str]) -> list[str]:
    seen = set()
    out = []
    for item in items:
        value = str(item).strip()
        if not value:
            continue
        if value.lower() in {"irrelevant", "none", "n/a", "no"}:
            continue
        if value not in seen:
            seen.add(value)
            out.append(value)
    return out


def criteria_list(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, dict):
        for key in ("criteria", "category", "type", "label"):
            if key in value:
                return criteria_list(value[key])
        return []
    if isinstance(value, list):
        out = []
        for item in value:
            out.extend(criteria_list(item))
        return dedupe(out)
    if isinstance(value, str):
        pieces = re.split(r"\s*(?:;|\||\n)\s*", value.strip())
        return dedupe(pieces)
    return dedupe([str(value)])


def evidence_list(value, *, valid: bool) -> list[dict]:
    if value is None or value == "":
        return []
    items = value if isinstance(value, list) else [value]
    out = []
    for item in items:
        if isinstance(item, dict):
            span = str(
                item.get("span")
                or item.get("evidence")
                or item.get("quote")
                or item.get("text")
                or ""
            ).strip()
            entry = {"span": span}
            if valid:
                entry["criteria"] = criteria_list(
                    item.get("criteria")
                    or item.get("category")
                    or item.get("type")
                    or item.get("label")
                    or []
                )
            else:
                entry["false_positive_pattern"] = str(
                    item.get("false_positive_pattern")
                    or item.get("pattern")
                    or item.get("type")
                    or ""
                ).strip()
            reason = str(item.get("reason") or item.get("rationale") or "").strip()
            if reason:
                entry["reason"] = reason
        else:
            entry = {"span": str(item).strip()}
            if valid:
                entry["criteria"] = []
            else:
                entry["false_positive_pattern"] = ""
        if entry["span"]:
            out.append(entry)
    return out


def normalize_prediction(row_id: str, parsed: dict) -> dict:
    valid_evidence = evidence_list(
        parsed.get("valid_evidence")
        or parsed.get("effective_evidence")
        or parsed.get("valid")
        or [],
        valid=True,
    )
    invalid_evidence = evidence_list(
        parsed.get("invalid_evidence")
        or parsed.get("ineffective_evidence")
        or parsed.get("invalid")
        or [],
        valid=False,
    )

    criteria = criteria_list(
        parsed.get("criteria")
        or parsed.get("types")
        or parsed.get("categories")
        or parsed.get("labels")
        or []
    )
    for item in valid_evidence:
        criteria.extend(criteria_list(item.get("criteria", [])))
    criteria = dedupe(criteria)

    relevant = str(parsed.get("relevant", "")).strip().lower()
    if relevant not in {"yes", "no"}:
        relevant = "yes" if valid_evidence and criteria else "no"
    if not valid_evidence or not criteria:
        relevant = "no"
        criteria = []
        valid_evidence = []

    return {
        "id": row_id,
        "relevant": relevant,
        "criteria": "; ".join(criteria) if relevant == "yes" else "Irrelevant",
        "criteria_list": criteria,
        "valid_evidence": valid_evidence,
        "invalid_evidence": invalid_evidence,
        "error": "",
    }


def classify(
    url: str,
    model_id: str,
    row: dict,
    max_tokens: int,
    chat_template_kwargs: dict | None = None,
) -> dict:
    user_msg = f"Subreddit: r/{row.get('subreddit','')}\n"
    if row.get("title"):
        user_msg += f"Title: {row['title']}\n"
    user_msg += f"Text: {str(row.get('text',''))[:2000]}"
    payload = {
        "model": model_id,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "response_format": JSON_RESPONSE_FORMAT,
    }
    if chat_template_kwargs:
        payload["chat_template_kwargs"] = chat_template_kwargs
    response = requests.post(url, json=payload, timeout=120)
    response.raise_for_status()
    message = response.json()["choices"][0]["message"]
    content = message.get("content") or message.get("reasoning") or ""
    parsed = clean_json(content)
    return normalize_prediction(str(row["id"]), parsed)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/en_finished.tsv")
    parser.add_argument("--output", default="data/main_table_three_model_criteria.tsv")
    parser.add_argument(
        "--targets",
        default="gemma,qwen,deepseek",
        help="Comma-separated models to generate: gemma,qwen,deepseek.",
    )
    parser.add_argument("--checkpoint-dir", default="analysis_inputs")
    parser.add_argument("--summary-dir", default="analysis_inputs")
    parser.add_argument("--gemma-url", default=MODEL_CONFIGS["gemma"]["url"])
    parser.add_argument("--gemma-model", default=MODEL_CONFIGS["gemma"]["model"])
    parser.add_argument("--qwen-url", default=MODEL_CONFIGS["qwen"]["url"])
    parser.add_argument("--qwen-model", default=MODEL_CONFIGS["qwen"]["model"])
    parser.add_argument("--deepseek-url", default=MODEL_CONFIGS["deepseek"]["url"])
    parser.add_argument("--deepseek-model", default=MODEL_CONFIGS["deepseek"]["model"])
    parser.add_argument("--max-workers", type=int, default=64)
    parser.add_argument("--max-tokens", type=int, default=4096)
    args = parser.parse_args()

    df = pd.read_csv(args.input, sep="\t", dtype=str).fillna("")
    checkpoint_dir = Path(args.checkpoint_dir)
    summary_dir = Path(args.summary_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    summary_dir.mkdir(parents=True, exist_ok=True)

    targets = [item.strip() for item in args.targets.split(",") if item.strip()]
    unknown = sorted(set(targets) - set(MODEL_CONFIGS))
    if unknown:
        raise SystemExit(f"Unsupported targets: {unknown}")

    summaries = {}
    for target in targets:
        config = dict(MODEL_CONFIGS[target])
        config["url"] = getattr(args, f"{target}_url")
        config["model"] = getattr(args, f"{target}_model")

        checkpoint = checkpoint_dir / f"optional_00_{PROMPT_VERSION}_{target}_checkpoint.jsonl"
        summary_path = summary_dir / f"optional_00_{PROMPT_VERSION}_{target}_summary.json"
        done: dict[str, dict] = {}
        if checkpoint.exists():
            with checkpoint.open(encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        obj = json.loads(line)
                        done[str(obj["id"])] = obj

        rows = [
            row.to_dict()
            for _, row in df.iterrows()
            if str(row.get("id", "")) not in done
        ]
        print(
            f"{target}: rows={len(df)} done={len(done)} to_call={len(rows)}",
            flush=True,
        )

        def worker(row: dict) -> dict:
            try:
                return classify(
                    config["url"],
                    config["model"],
                    row,
                    args.max_tokens,
                    config.get("chat_template_kwargs"),
                )
            except Exception as exc:
                return {
                    "id": row["id"],
                    "relevant": "",
                    "criteria": "",
                    "criteria_list": [],
                    "valid_evidence": [],
                    "invalid_evidence": [],
                    "error": str(exc)[:200],
                }

        with checkpoint.open("a", encoding="utf-8") as handle:
            with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
                futures = [executor.submit(worker, row) for row in rows]
                for i, future in enumerate(as_completed(futures), start=1):
                    obj = future.result()
                    done[str(obj["id"])] = obj
                    handle.write(json.dumps(obj, ensure_ascii=False) + "\n")
                    if i % 100 == 0:
                        handle.flush()
                        print(f"{target}: processed {i}/{len(rows)}", flush=True)

        relevant_col = config["relevant_col"]
        criteria_col = config["criteria_col"]
        valid_evidence_col = config["valid_evidence_col"]
        invalid_evidence_col = config["invalid_evidence_col"]
        df[relevant_col] = df["id"].map(
            lambda item_id: done.get(str(item_id), {}).get("relevant", "")
        )
        df[criteria_col] = df["id"].map(
            lambda item_id: done.get(str(item_id), {}).get("criteria", "")
        )
        df[valid_evidence_col] = df["id"].map(
            lambda item_id: json.dumps(
                done.get(str(item_id), {}).get("valid_evidence", []),
                ensure_ascii=False,
            )
        )
        df[invalid_evidence_col] = df["id"].map(
            lambda item_id: json.dumps(
                done.get(str(item_id), {}).get("invalid_evidence", []),
                ensure_ascii=False,
            )
        )

        relevant_counts = df[relevant_col].value_counts().to_dict()
        errors = [obj for obj in done.values() if obj.get("error")]
        summary = {
            "input": args.input,
            "output": args.output,
            "target": target,
            "relevant_col": relevant_col,
            "criteria_col": criteria_col,
            "valid_evidence_col": valid_evidence_col,
            "invalid_evidence_col": invalid_evidence_col,
            "rows": int(len(df)),
            "errors": int(len(errors)),
            "relevant_counts": relevant_counts,
            "model": config["model"],
            "url": config["url"],
            "chat_template_kwargs": config.get("chat_template_kwargs"),
            "response_format": JSON_RESPONSE_FORMAT,
            "prompt": str(DEFAULT_PROMPT_PATH),
            "prompt_version": PROMPT_VERSION,
            "max_workers": args.max_workers,
            "max_tokens": args.max_tokens,
        }
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2))
        summaries[target] = summary

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, sep="\t", index=False)
    print(json.dumps(summaries, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
