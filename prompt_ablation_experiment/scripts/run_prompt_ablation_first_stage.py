#!/usr/bin/env python3
"""Run the prompt-guidance ablation for first-stage relevance/criteria extraction."""

from __future__ import annotations

import argparse
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests


ROOT = Path(__file__).resolve().parents[1]
REPRO_ROOT = ROOT.parent
CONFIG_DIR = ROOT / "configs"
OUTPUT_DIR = ROOT / "outputs" / "first_stage"
CHECKPOINT_DIR = ROOT / "checkpoints" / "first_stage"
SUMMARY_DIR = ROOT / "summaries" / "first_stage"
JSON_RESPONSE_FORMAT = {"type": "json_object"}
CHAT_TEMPLATE_KWARGS = {"enable_thinking": True}
FALLBACK_CHAT_TEMPLATE_KWARGS = {"enable_thinking": False}
FORMAT_REPAIR_SUFFIX = """

FORMAT REPAIR OVERRIDE:
Return exactly one valid JSON object and no prose. Do not explain your reasoning.
Use the same task definition, criteria inventory, and decision rules above.
"""


def read_tsv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", dtype=str).fillna("")


def config_map(path: Path, key: str) -> dict[str, dict]:
    df = read_tsv(path)
    return {row[key]: row.to_dict() for _, row in df.iterrows()}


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
        raise ValueError(f"no JSON object in response: {content[:240]}")


def dedupe(items: list[str]) -> list[str]:
    seen = set()
    out = []
    for item in items:
        value = str(item).strip()
        if not value or value.lower() in {"irrelevant", "none", "n/a", "no"}:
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
        return dedupe(re.split(r"\s*(?:;|\||\n)\s*", value.strip()))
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
            entry["criteria" if valid else "false_positive_pattern"] = [] if valid else ""
        if entry["span"]:
            out.append(entry)
    return out


def normalize_prediction(row_id: str, parsed: dict, prompt_id: str, model_id: str) -> dict:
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
        "prompt_id": prompt_id,
        "model_id": model_id,
        "relevant": relevant,
        "criteria": "; ".join(criteria) if relevant == "yes" else "Irrelevant",
        "criteria_list": criteria,
        "valid_evidence": valid_evidence,
        "invalid_evidence": invalid_evidence,
        "error": "",
    }


def build_user_message(row: dict) -> str:
    user_msg = f"Subreddit: r/{row.get('subreddit','')}\n"
    if row.get("title"):
        user_msg += f"Title: {row['title']}\n"
    user_msg += f"Text: {str(row.get('text',''))[:2000]}"
    return user_msg


def classify(row: dict, prompt: str, model_cfg: dict, prompt_id: str, max_tokens: int) -> dict:
    payload = {
        "model": model_cfg["vllm_model"],
        "messages": [
            {"role": "system", "content": prompt},
            {"role": "user", "content": build_user_message(row)},
        ],
        "temperature": 0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": CHAT_TEMPLATE_KWARGS,
        "response_format": JSON_RESPONSE_FORMAT,
    }
    last_error: Exception | None = None
    for attempt in range(3):
        try:
            response = requests.post(model_cfg["url"], json=payload, timeout=360)
            response.raise_for_status()
            message = response.json()["choices"][0]["message"]
            content = (
                message.get("content")
                or message.get("reasoning_content")
                or message.get("reasoning")
                or ""
            )
            parsed = clean_json(content)
            return normalize_prediction(str(row["id"]), parsed, prompt_id, model_cfg["model_id"])
        except Exception as exc:
            last_error = exc
            if attempt < 2:
                time.sleep(2**attempt)
    try:
        repair_payload = dict(payload)
        repair_payload["messages"] = [
            {"role": "system", "content": prompt + FORMAT_REPAIR_SUFFIX},
            {"role": "user", "content": build_user_message(row)},
        ]
        repair_payload["chat_template_kwargs"] = FALLBACK_CHAT_TEMPLATE_KWARGS
        response = requests.post(model_cfg["url"], json=repair_payload, timeout=360)
        response.raise_for_status()
        message = response.json()["choices"][0]["message"]
        content = (
            message.get("content")
            or message.get("reasoning_content")
            or message.get("reasoning")
            or ""
        )
        parsed = clean_json(content)
        return normalize_prediction(str(row["id"]), parsed, prompt_id, model_cfg["model_id"])
    except Exception as exc:
        last_error = exc
    raise last_error or RuntimeError("classification failed")


def run_one(
    prompt_id: str,
    model_id: str,
    input_path: Path,
    workers: int,
    max_tokens: int,
    limit: int | None,
    tag: str = "",
) -> dict:
    prompts = config_map(CONFIG_DIR / "prompt_conditions.tsv", "prompt_id")
    models = config_map(CONFIG_DIR / "model_endpoints.tsv", "model_id")
    if prompt_id not in prompts:
        raise SystemExit(f"Unknown prompt_id: {prompt_id}")
    if model_id not in models:
        raise SystemExit(f"Unknown model_id: {model_id}")

    prompt_path = ROOT / prompts[prompt_id]["prompt_file"]
    prompt = prompt_path.read_text(encoding="utf-8")
    model_cfg = models[model_id]
    # Optional tag isolates a parallel dataset (e.g. Chinese) from the English
    # outputs/checkpoints, which key purely on prompt_id__model_id otherwise.
    run_id = f"{prompt_id}__{model_id}__{tag}" if tag else f"{prompt_id}__{model_id}"

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / f"{run_id}.tsv"
    checkpoint_path = CHECKPOINT_DIR / f"{run_id}.jsonl"
    summary_path = SUMMARY_DIR / f"{run_id}.json"

    df = pd.read_csv(input_path, sep="\t", dtype=str).fillna("")
    if limit:
        df = df.head(limit).copy()

    done: dict[str, dict] = {}
    if checkpoint_path.exists():
        with checkpoint_path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    obj = json.loads(line)
                    if obj.get("error"):
                        continue
                    done[str(obj["id"])] = obj

    rows = [row.to_dict() for _, row in df.iterrows() if str(row.get("id", "")) not in done]
    print(f"{run_id}: rows={len(df)} done={len(done)} to_call={len(rows)}", flush=True)

    def worker(row: dict) -> dict:
        try:
            return classify(row, prompt, model_cfg, prompt_id, max_tokens)
        except Exception as exc:
            return {
                "id": row["id"],
                "prompt_id": prompt_id,
                "model_id": model_id,
                "relevant": "",
                "criteria": "",
                "criteria_list": [],
                "valid_evidence": [],
                "invalid_evidence": [],
                "error": str(exc)[:240],
            }

    with checkpoint_path.open("a", encoding="utf-8") as handle:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(worker, row) for row in rows]
            for i, future in enumerate(as_completed(futures), start=1):
                obj = future.result()
                done[str(obj["id"])] = obj
                handle.write(json.dumps(obj, ensure_ascii=False) + "\n")
                if i % 20 == 0:
                    handle.flush()
                if i % 100 == 0 or i == len(rows):
                    handle.flush()
                    print(f"{run_id}: processed {i}/{len(rows)}", flush=True)

    out = df[["id", "city", "Human", "human_mapped", "title", "text"]].copy()
    for col in ["prompt_id", "model_id", "relevant", "criteria", "error"]:
        out[col] = out["id"].map(lambda item_id, c=col: done.get(str(item_id), {}).get(c, ""))
    for col in ["criteria_list", "valid_evidence", "invalid_evidence"]:
        out[col] = out["id"].map(
            lambda item_id, c=col: json.dumps(done.get(str(item_id), {}).get(c, []), ensure_ascii=False)
        )
    out.to_csv(output_path, sep="\t", index=False)

    errors = [obj for obj in done.values() if obj.get("error")]
    summary = {
        "run_id": run_id,
        "prompt_id": prompt_id,
        "prompt_file": str(prompt_path),
        "model_id": model_id,
        "model_name": model_cfg["model_name"],
        "vllm_model": model_cfg["vllm_model"],
        "url": model_cfg["url"],
        "input": str(input_path),
        "output": str(output_path),
        "checkpoint": str(checkpoint_path),
        "rows": int(len(df)),
        "errors": int(len(errors)),
        "relevant_counts": out["relevant"].value_counts().to_dict(),
        "temperature": 0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": CHAT_TEMPLATE_KWARGS,
        "fallback_on_parse_failure": {
            "chat_template_kwargs": FALLBACK_CHAT_TEMPLATE_KWARGS,
            "format_suffix": FORMAT_REPAIR_SUFFIX.strip(),
        },
        "response_format": JSON_RESPONSE_FORMAT,
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt-id", required=True, choices=["p1_full", "p2_labels", "p3_none"])
    parser.add_argument("--model-id", required=True, choices=["gemma", "qwen", "deepseek"])
    parser.add_argument("--input", default=str(REPRO_ROOT / "data" / "en_finished.tsv"))
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--limit", type=int, default=0, help="Optional smoke-test row limit.")
    parser.add_argument("--tag", default="", help="Optional run_id suffix to isolate a dataset (e.g. zh).")
    args = parser.parse_args()
    run_one(
        args.prompt_id,
        args.model_id,
        Path(args.input),
        args.workers,
        args.max_tokens,
        args.limit or None,
        args.tag,
    )


if __name__ == "__main__":
    main()
