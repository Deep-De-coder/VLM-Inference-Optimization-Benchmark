"""Turn a model reply into a verdict.

Outcomes, in order of precedence:

    loud_failure   the runtime said something was wrong (error, refusal, timeout, empty)
    correct_fast   right answer, no memory distress
    correct_slow   right answer, but the machine swapped or hit memory pressure
    wrong_slow     wrong answer while the machine was visibly struggling
    silent_wrong   wrong answer, no error, no memory distress   <-- the one we are hunting
"""

from __future__ import annotations

import json
import re
from typing import Dict, List, Optional

from .pages import EYE_CHART_LABELS, EYE_CHART_SIZES, Page

CODE_RE = re.compile(r"[A-Z]{3,8}-\d{4}")

CODES_PROMPT = (
    "These images are the {n} pages of one document, in order. Every page shows a code word "
    "in the form WORD-1234. Reply with only a JSON object that maps each page number to the "
    'code word printed on that page, for example {{"1": "WORD-1234"}}. '
    "If you cannot see a page, map it to null. Do not guess."
)

CHART_PROMPT = (
    "Look only at the LAST image. It has a section called 'Reading chart' with six lines "
    "labelled A to F. Reply with only a JSON object that maps each label to the six characters "
    'on that line, for example {"A": "XXXXXX"}. '
    "If you cannot read a line, map it to null. Do not guess."
)


def _extract_json(text: str) -> Optional[dict]:
    """Find the first JSON object in a reply, tolerating code fences and chatter."""
    text = re.sub(r"```(?:json)?", "", text)
    start = text.find("{")
    while start != -1:
        depth = 0
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(text[start : i + 1])
                        if isinstance(obj, dict):
                            return obj
                    except json.JSONDecodeError:
                        pass
                    break
        start = text.find("{", start + 1)
    return None


def _norm(s) -> str:
    return re.sub(r"[^A-Z0-9-]", "", str(s).upper()) if s is not None else ""


def score_codes(text: str, pages: List[Page]) -> dict:
    """Which pages did the model report correctly?"""
    obj = _extract_json(text) or {}
    answers: Dict[int, str] = {}
    for k, v in obj.items():
        m = re.search(r"\d+", str(k))
        if m:
            answers[int(m.group())] = _norm(v)
    if not answers:
        # No usable JSON: fall back to code words in the order they appear.
        for i, code in enumerate(CODE_RE.findall(text.upper()), start=1):
            answers[i] = code

    per_page = {p.number: answers.get(p.number, "") == p.code for p in pages}
    missing = [n for n, ok in per_page.items() if not ok]
    # Order-independent: true codes that appear anywhere in the reply, whatever page number
    # the model put on them. A model that received only the last k pages and renumbered them
    # 1..k scores 0 on pages_correct but k here.
    found = set(CODE_RE.findall(text.upper())) | {v for v in answers.values() if v}
    recovered = len({p.code for p in pages} & found)
    # Did the model itself say it could not see something?
    admitted = any(v == "" for v in answers.values()) or bool(
        re.search(r"cannot see|can't see|only (see|shows?)|not (visible|provided)|missing", text, re.I)
    )
    return {
        "pages_total": len(pages),
        "pages_correct": sum(per_page.values()),
        "codes_recovered": recovered,
        "pages_wrong": missing,
        "all_correct": not missing,
        # Losing a contiguous run from the front is the signature of context truncation.
        "lost_from_front": _prefix_len(missing, len(pages)),
        "model_admitted_gap": admitted,
    }


def _prefix_len(missing: List[int], n: int) -> int:
    k = 0
    while k < n and (k + 1) in missing:
        k += 1
    return k


def score_chart(text: str, last_page: Page) -> dict:
    """Smallest font size read correctly on the last page's eye chart."""
    obj = _extract_json(text) or {}
    got = {str(k).strip().upper()[-1:]: _norm(v) for k, v in obj.items()}
    lines = {
        label: got.get(label, "") == last_page.chart[label] for label in EYE_CHART_LABELS
    }
    read_sizes = [size for label, size in zip(EYE_CHART_LABELS, EYE_CHART_SIZES) if lines[label]]
    return {
        "chart_lines_correct": sum(lines.values()),
        "chart_lines": lines,
        "acuity_px": min(read_sizes) if read_sizes else None,  # smaller is sharper
    }


def looks_like_refusal(text: str) -> bool:
    """A reply that reports a limit instead of answering counts as a loud failure."""
    return bool(
        re.search(
            r"(context (length|window)|too (long|large|many)|exceed|out of memory|token limit|"
            r"cannot process|unable to process)",
            text,
            re.I,
        )
    ) and _extract_json(text) is None


def classify(ok: bool, correct: bool, swap_delta_gb: Optional[float], pressure_peak: Optional[int],
             swap_threshold_gb: float = 0.25) -> str:
    if not ok:
        return "loud_failure"
    distressed = (swap_delta_gb is not None and swap_delta_gb >= swap_threshold_gb) or (
        pressure_peak is not None and pressure_peak >= 2
    )
    if correct:
        return "correct_slow" if distressed else "correct_fast"
    return "wrong_slow" if distressed else "silent_wrong"
