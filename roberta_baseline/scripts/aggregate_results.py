#!/usr/bin/env python3
"""Aggregate per-fold results: mean+/-std, pooled CV metrics, per-language,
and (for relevance) a side-by-side with the zero-shot LLM predictions on the
exact same pooled rows."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


def relevance_metrics(pred, gold):
    pred, gold = np.asarray(pred), np.asarray(gold)
    tp = int(((pred == 1) & (gold == 1)).sum())
    fp = int(((pred == 1) & (gold == 0)).sum())
    tn = int(((pred == 0) & (gold == 0)).sum())
    fn = int(((pred == 0) & (gold == 1)).sum())
    d = lambda a, b: a / b if b else 0.0
    prec, rec, spec = d(tp, tp + fp), d(tp, tp + fn), d(tn, tn + fp)
    den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {
        "n": tp + fp + tn + fn, "precision": prec, "recall": rec,
        "specificity": spec, "f1": d(2 * prec * rec, prec + rec),
        "accuracy": d(tp + tn, tp + fp + tn + fn),
        "balanced_accuracy": (rec + spec) / 2,
        "mcc": ((tp * tn) - (fp * fn)) / den if den else 0.0,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["relevance", "abcd", "criteria27"], default="relevance")
    ap.add_argument("--outputs", default="../outputs")
    ap.add_argument("--llm_ref", default="../llm_reference/llm_relevance_predictions.tsv")
    args = ap.parse_args()

    base = Path(args.outputs) / args.task
    fold_metrics, preds, per_label_folds = [], [], []
    for fd in sorted(base.glob("fold*")):
        mj = fd / "metrics.json"
        pf = fd / "predictions.tsv"
        pl = fd / "per_label.json"
        if mj.exists():
            fold_metrics.append(json.loads(mj.read_text()))
        if pf.exists():
            preds.append(pd.read_csv(pf, sep="\t", dtype=str))
        if pl.exists():
            per_label_folds.append(json.loads(pl.read_text()))

    if not fold_metrics:
        raise SystemExit(f"no fold metrics under {base}")

    fm = pd.DataFrame(fold_metrics).sort_values("fold")
    numeric = [c for c in fm.select_dtypes(include="number").columns if c != "fold"]
    summary = {"task": args.task, "n_folds": len(fm),
               "per_fold": fm.to_dict("records"),
               "mean": {c: float(fm[c].mean()) for c in numeric},
               "std": {c: float(fm[c].std(ddof=1)) for c in numeric}}

    pooled = pd.concat(preds, ignore_index=True) if preds else pd.DataFrame()
    if not pooled.empty and args.task == "relevance":
        gold = pooled["relevant"].astype(int)
        summary["pooled_cv"] = relevance_metrics(pooled["pred"].astype(int), gold)
        summary["pooled_cv_by_lang"] = {
            lg: relevance_metrics(g["pred"].astype(int), g["relevant"].astype(int))
            for lg, g in pooled.groupby("lang")
        }
        # Compare with zero-shot LLMs on the SAME pooled rows (where available).
        ref = Path(args.llm_ref)
        if ref.exists():
            llm = pd.read_csv(ref, sep="\t", dtype=str)
            m = pooled.merge(llm, on="uid", how="inner")
            cmp = {"roberta": relevance_metrics(m["pred"].astype(int), m["relevant"].astype(int)),
                   "_note": f"comparison on {len(m)} rows present in llm_reference"}
            for col in [c for c in llm.columns if c.startswith("llm_")]:
                model = col[len("llm_"):]
                p = (m[col].str.strip().str.lower() == "yes").astype(int)
                cmp[model] = relevance_metrics(p, m["relevant"].astype(int))
            summary["vs_llm_same_rows"] = cmp

    # Pool per-label tp/fp/fn across folds -> per-label P/R/F1 over full CV.
    if per_label_folds:
        agg = {}
        for fold in per_label_folds:
            for row in fold:
                a = agg.setdefault(row["label"], {"support": 0, "tp": 0, "fp": 0, "fn": 0})
                for k in ("support", "tp", "fp", "fn"):
                    a[k] += row[k]
        rows = []
        for label, a in agg.items():
            p = a["tp"] / (a["tp"] + a["fp"]) if a["tp"] + a["fp"] else 0.0
            r = a["tp"] / (a["tp"] + a["fn"]) if a["tp"] + a["fn"] else 0.0
            f1 = 2 * p * r / (p + r) if p + r else 0.0
            rows.append({"label": label, **a, "precision": round(p, 4),
                         "recall": round(r, 4), "f1": round(f1, 4)})
        rows.sort(key=lambda x: -x["support"])
        summary["per_label_pooled"] = rows
        pd.DataFrame(rows).to_csv(base / "per_label_pooled.tsv", sep="\t", index=False)
        supported = [x["f1"] for x in rows if x["support"] > 0]
        summary["macro_f1_pooled_supported"] = float(np.mean(supported)) if supported else 0.0

    out_json = base / "summary.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2))

    print(f"=== {args.task}: {len(fm)}-fold CV (mean +/- std) ===")
    for c in numeric:
        print(f"  {c:18} {fm[c].mean():.4f} +/- {fm[c].std(ddof=1):.4f}")
    if "pooled_cv" in summary:
        print("pooled CV:", {k: round(v, 4) for k, v in summary["pooled_cv"].items()
                             if isinstance(v, float)})
    if "vs_llm_same_rows" in summary:
        print("vs LLM (same rows):")
        for k, v in summary["vs_llm_same_rows"].items():
            if isinstance(v, dict):
                print(f"  {k:10}", {kk: round(vv, 4) for kk, vv in v.items()
                                    if isinstance(vv, float)})
    if "macro_f1_pooled_supported" in summary:
        print(f"pooled macro-F1 (labels with support): {summary['macro_f1_pooled_supported']:.4f}")
        print("per-label (pooled, top/bottom by support) -> per_label_pooled.tsv")
        pr = summary["per_label_pooled"]
        for row in pr[:3] + pr[-3:]:
            print(f"  support={row['support']:4} f1={row['f1']:.3f}  {row['label']}")
    print("wrote", out_json)


if __name__ == "__main__":
    main()
