#!/usr/bin/env python3
"""Map one or more model criteria fields to A-D with one LLM judge."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests


LABEL_TO_BIG = {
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

DEFAULT_MODEL_FIELDS = {
    "gemma": "gemma_criteria",
    "qwen": "qwen_criteria",
    "deepseek": "deepseek_criteria",
}

INVALID_RE = re.compile(
    r"^(|nan|none|null|n/?a|yes|no|irrelevant|not relevant|2023|2425|\d+(?:\.0)?)$",
    re.I,
)
JSON_RESPONSE_FORMAT = {"type": "json_object"}
RUN_VERSION = "thinking_json_v1"


def human_big(value: str) -> str:
    nums = set(int(x) for x in re.findall(r"(?<!\d)([1-9]|1\d|2[0-7])\.", str(value)))
    return "".join(sorted({LABEL_TO_BIG[n] for n in nums if n in LABEL_TO_BIG}))


def excerpt(value: object, limit: int = 520) -> str:
    return re.sub(r"\s+", " ", str(value)).strip()[:limit]


def parse_output(text: str) -> list[dict]:
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.I | re.S).strip()
    try:
        obj = json.loads(text)
    except Exception:
        match = re.search(r"(\[.*\])", text, flags=re.S)
        if not match:
            match = re.search(r"(\{.*\})", text, flags=re.S)
        if not match:
            raise ValueError(f"no JSON object/array: {text[:240]}")
        obj = json.loads(match.group(1))
    if isinstance(obj, dict):
        obj = obj.get("results") or obj.get("items") or [obj]
    out = []
    for item in obj:
        key = str(item.get("key", "")).strip()
        cats = item.get("cats", item.get("cat", item.get("mapping", [])))
        if isinstance(cats, str):
            cats = re.findall(r"[ABCD]", cats.upper())
        cats = sorted(set(c for c in cats if c in "ABCD"))
        note = str(item.get("note", item.get("reason", ""))).strip()[:90]
        if key:
            out.append({"key": key, "cats": cats, "note": note})
    return out


def ask_item(url: str, model: str, item: dict, max_tokens: int) -> dict:
    prompt = f"""You are a strict annotation-mapping assistant. Map each LLM criterion to one or more A-D tiers.
Judge only the concrete criterion extracted or asserted by the LLM. Use the text only to resolve negation, quotation, and context. If the criterion explicitly rejects a standard, do not count the rejected standard. If the criterion is empty, yes, Irrelevant, a year, or only says that a boundary/criterion exists without naming a concrete standard, return cats=[].
A, ascribed and not changeable: birth; growth/upbringing; generational residence; lineage or ethnic heritage; district or postcode/zone/inside-loop origin used as an identity boundary; memories and experiences that cannot be re-lived; inherited wealth.
B, durable and hard to change: current family residence; length-of-residence thresholds; legal or civic status, passport, permanent residence, tax, voting, national service, or local university status; speech, accent, dialect, slang, or linguistic habit; personality; personal wealth.
C, learnable: localized naming or terminology; local geography; local life and culture knowledge; cultural customs; transport knowledge; practical ability; mindset, attitudes, and views.
D, practice-based and chosen: living here now/current resident/permanent address when no duration threshold is stated; dress and appearance; transport behavior; food practice; daily habits; social conduct, manners, integration behavior; belonging and identity, self-identification, emotional connection, or community recognition.
Important distinctions: living here now/current resident = D unless a duration threshold is stated; years/long-term/duration/threshold = B; grew up/raised/born and raised = A; language ability/accent/dialect/slang = B; what to call X/local name/local term = C; historical/geographic/cultural knowledge = C; personal memory of a period = A; practical ability/urban atmosphere = C; integration/blending in/community acceptance/self-identification/belonging is usually D.
Return exactly one JSON object: {{"key":"original key","cats":["A"],"note":"short reason"}}. Do not return markdown.
ITEM:
{json.dumps(item, ensure_ascii=False)}"""
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": max(max_tokens, 500),
        "chat_template_kwargs": {"enable_thinking": True},
        "response_format": JSON_RESPONSE_FORMAT,
    }
    response = requests.post(url, json=body, timeout=180)
    response.raise_for_status()
    message = response.json()["choices"][0]["message"]
    content = message.get("content") or message.get("reasoning") or ""
    parsed = parse_output(content)
    if not parsed:
        return {"key": item["key"], "cats": [], "note": "missing LLM output"}
    obj = parsed[0]
    obj["key"] = item["key"]
    return obj


def status(human: str, pred: str) -> str:
    h = set(human) if human else set()
    p = set(pred) if pred else set()
    if not p:
        return "missing"
    if h == p:
        return "exact"
    if h & p:
        return "partial"
    return "wrong"


def metrics(y: pd.DataFrame, suffix: str, model_fields: dict[str, str]) -> dict:
    summary = {"n_gold_y": int(len(y))}
    for model_name in model_fields:
        status_col = f"{model_name}_status_{suffix}"
        big_col = f"{model_name}_big_{suffix}"
        counts = y[status_col].value_counts().to_dict()
        tp = fp = fn = 0
        jaccard = 0.0
        pred_counts = {cat: 0 for cat in "ABCD"}
        extra = {cat: 0 for cat in "ABCD"}
        miss = {cat: 0 for cat in "ABCD"}
        pairs: dict[tuple[str, str], int] = {}
        for _, row in y.iterrows():
            h = set(row["human_big"])
            p = set(row[big_col])
            for cat in p:
                pred_counts[cat] += 1
            for cat in p - h:
                extra[cat] += 1
            for cat in h - p:
                miss[cat] += 1
            for human_miss in h - p:
                for pred_extra in p - h:
                    pairs[(human_miss, pred_extra)] = pairs.get((human_miss, pred_extra), 0) + 1
            tp += len(h & p)
            fp += len(p - h)
            fn += len(h - p)
            jaccard += len(h & p) / len(h | p) if (h or p) else 1.0
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        summary[model_name] = {
            "status_counts": {k: int(v) for k, v in counts.items()},
            "exact_or_partial": int(counts.get("exact", 0) + counts.get("partial", 0)),
            "jaccard": jaccard / len(y),
            "micro_precision": precision,
            "micro_recall": recall,
            "micro_f1": f1,
            "pred_big_counts": {k: int(v) for k, v in pred_counts.items() if v},
            "extra": {k: int(v) for k, v in extra.items() if v},
            "miss": {k: int(v) for k, v in miss.items() if v},
            "top_pair": [
                {"human_miss": hm, "pred_extra": pe, "n": int(n)}
                for (hm, pe), n in sorted(pairs.items(), key=lambda item: -item[1])[:12]
            ],
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--suffix", required=True)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument(
        "--fields",
        default="gemma,qwen",
        help="Comma-separated source fields to map. Supported: gemma,qwen,deepseek.",
    )
    args = parser.parse_args()
    requested = [item.strip() for item in args.fields.split(",") if item.strip()]
    unknown = sorted(set(requested) - set(DEFAULT_MODEL_FIELDS))
    if unknown:
        raise SystemExit(f"Unsupported fields: {unknown}")
    model_fields = {name: DEFAULT_MODEL_FIELDS[name] for name in requested}

    csv.field_size_limit(sys.maxsize)
    out_dir = Path("analysis_inputs")
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv("data/main_table_three_model_criteria.tsv", sep="\t").fillna("")
    y = df[df["Human"].astype(str).str.lower().str.strip().eq("y")].copy()
    y["human_big"] = y["human_mapped"].map(human_big)
    y = y[y["human_big"].astype(bool)].copy()

    field_key = "_".join(requested)
    if requested == ["gemma", "qwen"]:
        file_stem = f"02_criteria_alignment_gemma_qwen_judge_{args.suffix}"
    elif requested == ["deepseek"]:
        file_stem = f"02_criteria_alignment_deepseek_judge_{args.suffix}"
    else:
        file_stem = f"optional_criteria_alignment_{field_key}_judge_{args.suffix}"
    ckpt = out_dir / f"{file_stem}_mapping.jsonl"
    out_tsv = out_dir / f"{file_stem}_rows.tsv"
    summary_path = out_dir / f"{file_stem}_summary.json"

    done: dict[str, dict] = {}
    if ckpt.exists():
        with ckpt.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    obj = json.loads(line)
                    if obj.get("_run_version") == RUN_VERSION:
                        done[obj["key"]] = obj

    items = []
    for idx, row in y.iterrows():
        for model_name, field in model_fields.items():
            key = f"{int(idx)}:{model_name}"
            if key in done:
                continue
            criteria = str(row.get(field, "")).strip()
            if INVALID_RE.match(criteria):
                done[key] = {
                    "key": key,
                    "cats": [],
                    "note": "invalid output",
                    "_run_version": RUN_VERSION,
                }
            else:
                items.append(
                    {
                        "key": key,
                        "source_model": model_name,
                        "id": str(row.get("id", "")),
                        "city": str(row.get("city", "")),
                        "text": excerpt(row.get("text", "")),
                        "criteria": criteria,
                    }
                )

    print(f"{args.suffix}: gold_rows={len(y)} done={len(done)} to_call={len(items)}", flush=True)

    def process_item(item: dict) -> dict:
        try:
            obj = ask_item(args.url, args.model, item, args.max_tokens)
            obj["_run_version"] = RUN_VERSION
            return obj
        except Exception as exc:
            return {
                "key": item["key"],
                "cats": [],
                "note": f"call failed: {exc}"[:90],
                "_run_version": RUN_VERSION,
            }

    processed = 0
    with ckpt.open("a", encoding="utf-8") as handle:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = [executor.submit(process_item, item) for item in items]
            for future in as_completed(futures):
                obj = future.result()
                done[obj["key"]] = obj
                handle.write(json.dumps(obj, ensure_ascii=False) + "\n")
                processed += 1
                if processed % 100 == 0 or processed == len(items):
                    handle.flush()
                    print(f"{args.suffix}: processed {processed}/{len(items)}", flush=True)
            handle.flush()

    for model_name, field in model_fields.items():
        y[f"{model_name}_big_{args.suffix}"] = y.index.map(
            lambda idx, name=model_name: "".join(
                sorted(set(done.get(f"{int(idx)}:{name}", {}).get("cats", [])))
            )
        )
        y[f"{model_name}_note_{args.suffix}"] = y.index.map(
            lambda idx, name=model_name: done.get(f"{int(idx)}:{name}", {}).get("note", "")
        )
        y[f"{model_name}_status_{args.suffix}"] = y.apply(
            lambda row, name=model_name: status(row["human_big"], row[f"{name}_big_{args.suffix}"]),
            axis=1,
        )

    columns = [
        "id",
        "city",
        "text",
        "Human",
        "human_criteria",
        "human_mapped",
        "human_big",
    ]
    for model_name, field in model_fields.items():
        columns.extend(
            [
                field,
                f"{model_name}_big_{args.suffix}",
                f"{model_name}_note_{args.suffix}",
                f"{model_name}_status_{args.suffix}",
            ]
        )
    y[columns].to_csv(out_tsv, sep="\t", index=False)
    summary = metrics(y, args.suffix, model_fields)
    summary["run_version"] = RUN_VERSION
    summary["llm_model"] = args.model
    summary["url"] = args.url
    summary["chat_template_kwargs"] = {"enable_thinking": True}
    summary["response_format"] = JSON_RESPONSE_FORMAT
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
