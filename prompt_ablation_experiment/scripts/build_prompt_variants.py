#!/usr/bin/env python3
"""Build the three prompt-ablation variants from the full-guidance prompt."""

from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROMPT_DIR = ROOT / "prompts"
P1 = PROMPT_DIR / "p1_full_error_guidance.txt"
P2 = PROMPT_DIR / "p2_error_labels_only.txt"
P3 = PROMPT_DIR / "p3_no_error_guidance.txt"

INVALID_LABELS = [
    "self_credential_background_only",
    "quoted_or_refuted_gatekeeping",
    "localness_mention_without_rule",
    "integration_advice_overread",
    "practical_advice_overread",
    "affective_belonging_overread",
    "civic_policy_overread",
    "hypothetical_question_overread",
    "humor_sarcasm_hyperbole",
    "tourist_outsider_contrast_overread",
]


def replace_section(text: str, start_marker: str, end_marker: str, replacement: str) -> str:
    start = text.index(start_marker)
    end = text.index(end_marker)
    return text[:start] + replacement.rstrip() + "\n\n" + text[end:]


def main() -> None:
    p1_text = P1.read_text(encoding="utf-8")

    labels_only = (
        "COMMON INVALID EVIDENCE PATTERNS\n"
        "Use these pattern labels for invalid evidence. The labels are provided "
        "without definitions or examples:\n"
        + "\n".join(f"- {label}" for label in INVALID_LABELS)
    )
    p2_text = replace_section(
        p1_text,
        "COMMON INVALID EVIDENCE PATTERNS",
        "ANNOTATION PROCEDURE",
        labels_only,
    )

    no_guidance = (
        "INVALID EVIDENCE HANDLING\n"
        "No list of common error patterns is provided. If a candidate span is not "
        "valid evidence for a local-membership criterion, record the exact span, "
        "write a concise free-text false_positive_pattern label, and give a short reason."
    )
    p3_text = replace_section(
        p1_text,
        "COMMON INVALID EVIDENCE PATTERNS",
        "ANNOTATION PROCEDURE",
        no_guidance,
    )
    p3_text = p3_text.replace(
        "2. For each candidate span, decide whether it is valid evidence or invalid evidence. "
        "If invalid, record the span, one invalid pattern label from COMMON INVALID EVIDENCE "
        "PATTERNS, and a short reason.",
        "2. For each candidate span, decide whether it is valid evidence or invalid evidence. "
        "If invalid, record the span, a concise free-text false_positive_pattern label, "
        "and a short reason.",
    )
    p3_text = p3_text.replace(
        '"false_positive_pattern": "one invalid pattern label"',
        '"false_positive_pattern": "concise free-text invalid-evidence label"',
    )

    P2.write_text(p2_text, encoding="utf-8")
    P3.write_text(p3_text, encoding="utf-8")
    print(f"wrote {P2}")
    print(f"wrote {P3}")


if __name__ == "__main__":
    main()
