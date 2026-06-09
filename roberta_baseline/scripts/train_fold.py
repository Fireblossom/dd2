#!/usr/bin/env python3
"""Train XLM-RoBERTa on one CV fold (held-out = --fold, train = the rest).

Designed to run as a single-GPU process; run_folds.sh launches one of these
per GPU. Writes per-fold metrics + held-out predictions so aggregate_results.py
can pool them.

Tasks:
  relevance : binary (relevant 1/0), single-label classification.
  abcd      : multilabel over {A,B,C,D}, restricted to relevant==1 rows.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    set_seed,
)

ABCD = ["A", "B", "C", "D"]
# 27-class label names (index = label number). Membership parsed from the
# numeric prefix of each "N. Name" entry in the `mapped` column.
LABELS_27 = {
    1: "Birth", 2: "Growth Experience", 3: "Current Family Residence",
    4: "Generational Residence", 5: "Lineage & Ethnic Heritage", 6: "Living Here Now",
    7: "Length of Residence", 8: "Legal & Civic Status", 9: "District-Based Belonging",
    10: "Language - Speech", 11: "Knowledge - Localized Naming",
    12: "Knowledge - Local Geography", 13: "Knowledge - Local Life & Culture",
    14: "Knowledge - Cultural Customs", 15: "Knowledge - Transport",
    16: "Knowledge - Practical Ability", 17: "Behaviour - Dress & Appearance",
    18: "Behaviour - Transport", 19: "Behaviour - Food & Dining",
    20: "Behaviour - Daily Habits", 21: "Cognition - Mindset/Attitude",
    22: "Personality", 23: "Memory & Experience", 24: "Personal Wealth",
    25: "Behaviour - Social Conduct", 26: "Inherited Wealth", 27: "Belonging & Identity",
}


class DS(torch.utils.data.Dataset):
    def __init__(self, enc, labels):
        self.enc = enc
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        item = {k: v[i] for k, v in self.enc.items()}
        item["labels"] = self.labels[i]
        return item


def relevance_metrics(preds, golds):
    tp = int(((preds == 1) & (golds == 1)).sum())
    fp = int(((preds == 1) & (golds == 0)).sum())
    tn = int(((preds == 0) & (golds == 0)).sum())
    fn = int(((preds == 0) & (golds == 1)).sum())

    def d(a, b):
        return a / b if b else 0.0

    prec, rec = d(tp, tp + fp), d(tp, tp + fn)
    spec = d(tn, tn + fp)
    den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = ((tp * tn) - (fp * fn)) / den if den else 0.0
    return {
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "precision": prec, "recall": rec, "specificity": spec,
        "f1": d(2 * prec * rec, prec + rec),
        "accuracy": d(tp + tn, tp + fp + tn + fn),
        "balanced_accuracy": (rec + spec) / 2,
        "mcc": mcc,
    }


def d(a, b):
    return a / b if b else 0.0


def multilabel_metrics(pred_bin, gold_bin, label_names):
    tp = int(((pred_bin == 1) & (gold_bin == 1)).sum())
    fp = int(((pred_bin == 1) & (gold_bin == 0)).sum())
    fn = int(((pred_bin == 0) & (gold_bin == 1)).sum())
    exact = float((pred_bin == gold_bin).all(axis=1).mean())
    inter = ((pred_bin == 1) & (gold_bin == 1)).sum(axis=1)
    union = ((pred_bin == 1) | (gold_bin == 1)).sum(axis=1)
    jacc = float(np.mean([i / u if u else 1.0 for i, u in zip(inter, union)]))
    p, r = d(tp, tp + fp), d(tp, tp + fn)

    per_label, f1s = [], []
    for j, name in enumerate(label_names):
        ltp = int(((pred_bin[:, j] == 1) & (gold_bin[:, j] == 1)).sum())
        lfp = int(((pred_bin[:, j] == 1) & (gold_bin[:, j] == 0)).sum())
        lfn = int(((pred_bin[:, j] == 0) & (gold_bin[:, j] == 1)).sum())
        support = int(gold_bin[:, j].sum())
        lp, lr = d(ltp, ltp + lfp), d(ltp, ltp + lfn)
        lf1 = d(2 * lp * lr, lp + lr)
        per_label.append({"label": name, "support": support, "tp": ltp,
                          "fp": lfp, "fn": lfn, "precision": lp, "recall": lr, "f1": lf1})
        if support > 0:  # macro over labels present in gold for this fold
            f1s.append(lf1)
    return {
        "exact_match": exact, "jaccard": jacc,
        "micro_precision": p, "micro_recall": r, "micro_f1": d(2 * p * r, p + r),
        "macro_f1_supported": float(np.mean(f1s)) if f1s else 0.0,
        "n_labels_with_support": len(f1s),
    }, per_label


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--data", default="../data/merged_folds.tsv")
    ap.add_argument("--task", choices=["relevance", "abcd", "criteria27"], default="relevance")
    ap.add_argument("--model", default="xlm-roberta-large")
    ap.add_argument("--output", default="../outputs")
    ap.add_argument("--epochs", type=float, default=4.0)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    set_seed(args.seed)
    df = pd.read_csv(args.data, sep="\t", dtype=str).fillna("")
    multilabel = args.task in {"abcd", "criteria27"}
    if multilabel:
        df = df[df["relevant"] == "1"].reset_index(drop=True)

    if args.task == "abcd":
        label_names = ABCD
        y = np.array([[1.0 if c in set(s) else 0.0 for c in ABCD] for s in df["abcd"]],
                     dtype="float32")
    elif args.task == "criteria27":
        nums = sorted(LABELS_27)
        label_names = [f"{i}. {LABELS_27[i]}" for i in nums]

        def parse(s):
            present = {int(p.split(".", 1)[0].strip()) for p in str(s).split(";")
                       if p.split(".", 1)[0].strip().isdigit()}
            return [1.0 if i in present else 0.0 for i in nums]
        y = np.array([parse(s) for s in df["mapped"]], dtype="float32")
    else:
        label_names = None
        y = df["relevant"].astype(int).values
    num_labels = len(label_names) if multilabel else 2

    is_test = df["fold"].astype(int) == args.fold
    tok = AutoTokenizer.from_pretrained(args.model)
    enc = tok(list(df["text"]), truncation=True, padding=True,
              max_length=args.max_len, return_tensors="pt")

    def subset(mask):
        e = {k: v[mask.values] for k, v in enc.items()}
        labels = torch.tensor(y[mask.values],
                              dtype=torch.float if multilabel else torch.long)
        return DS(e, labels)

    train_ds, test_ds = subset(~is_test), subset(is_test)

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=num_labels,
        problem_type="multi_label_classification" if multilabel else "single_label_classification",
    )

    out = Path(args.output) / args.task / f"fold{args.fold}"
    out.mkdir(parents=True, exist_ok=True)
    targs = TrainingArguments(
        output_dir=str(out / "ckpt"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch,
        per_device_eval_batch_size=32,
        learning_rate=args.lr,
        warmup_ratio=0.06,
        weight_decay=0.01,
        logging_steps=50,
        save_strategy="no",
        report_to=[],
        seed=args.seed,
        fp16=torch.cuda.is_available(),
    )
    trainer = Trainer(model=model, args=targs, train_dataset=train_ds)
    trainer.train()

    logits = trainer.predict(test_ds).predictions
    sub = df[is_test].copy()
    per_label = None
    if multilabel:
        prob = 1 / (1 + np.exp(-logits))
        pred_bin = (prob >= 0.5).astype(int)
        gold_bin = y[is_test.values].astype(int)
        metrics, per_label = multilabel_metrics(pred_bin, gold_bin, label_names)
        sub["pred_labels"] = ["; ".join(n for n, b in zip(label_names, row) if b)
                              for row in pred_bin]
        pred_col = "pred_labels"
    else:
        preds = logits.argmax(-1)
        golds = y[is_test.values]
        metrics = relevance_metrics(preds, golds)
        sub["pred"] = preds
        sub["prob_yes"] = (1 / (1 + np.exp(-logits)))[:, 1]
        pred_col = None

    metrics.update({"fold": args.fold, "task": args.task, "model": args.model,
                    "n_train": int((~is_test).sum()), "n_test": int(is_test.sum())})
    (out / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2))
    if per_label is not None:
        (out / "per_label.json").write_text(json.dumps(per_label, ensure_ascii=False, indent=2))
    gold_col = "mapped" if args.task == "criteria27" else ("abcd" if multilabel else "relevant")
    keep = ["uid", "lang", "city", "relevant", gold_col] + (
        [pred_col] if multilabel else ["pred", "prob_yes"])
    sub[[c for c in dict.fromkeys(keep)]].to_csv(out / "predictions.tsv", sep="\t", index=False)
    print(f"[fold {args.fold}] done ->", {k: round(v, 4) for k, v in metrics.items()
                                          if isinstance(v, float)})


if __name__ == "__main__":
    main()
