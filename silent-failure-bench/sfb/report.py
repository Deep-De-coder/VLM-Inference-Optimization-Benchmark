"""Summarise a results file as Markdown."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

OUTCOMES = ["correct_fast", "correct_slow", "loud_failure", "wrong_slow", "silent_wrong"]


def load(path: Path):
    header, calls, notes = None, [], []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r["type"] == "header":
            header, calls, notes = r, [], []   # keep only the most recent run in the file
        elif r["type"] == "call":
            calls.append(r)
        else:
            notes.append(r)
    return header, calls, notes


def fmt(v, suffix=""):
    return "-" if v is None else f"{v}{suffix}"


def build(path: Path) -> str:
    header, calls, notes = load(path)
    out = ["# Silent-failure report", ""]
    if header:
        m = header["machine"]
        out += [f"- Machine: {m.get('chip') or m.get('machine')}, "
                f"{fmt(round(m['ram_gb']) if m.get('ram_gb') else None, ' GB')} RAM, {m.get('os')}",
                f"- Run started: {header['time']}",
                f"- Page size: {header['config']['page_size']}, seed {header['config']['seed']}", ""]

    by_target = defaultdict(list)
    for c in calls:
        by_target[(c["runtime"], c["model"], c.get("runtime_version"))].append(c)

    out += ["## Headline", "",
            "| Runtime | Model | Calls | Silent wrong | Rate | First silent at | First loud failure at |",
            "|---|---|---|---|---|---|---|"]
    for (rt, model, _), rows in by_target.items():
        scored = [r for r in rows if r.get("scored", True)]
        silent = [r for r in scored if r["outcome"] == "silent_wrong"]
        loud = [r for r in rows if r["outcome"] == "loud_failure"]
        rate = f"{len(silent) / len(scored):.0%}" if scored else "-"
        out.append(f"| {rt} | {model} | {len(scored)} | {len(silent)} | {rate} | "
                   f"{fmt(min((r['n_pages'] for r in silent), default=None), ' pages')} | "
                   f"{fmt(min((r['n_pages'] for r in loud), default=None), ' pages')} |")
    out.append("")

    for (rt, model, ver), rows in by_target.items():
        out += [f"## {rt} / {model}" + (f" ({ver})" if ver else ""), ""]
        if any(not r.get("baseline_valid", True) for r in rows):
            out += ["> Warning: the model got the code words wrong even on the smallest documents. "
                    "Results below say more about the model than the runtime. "
                    "Use a stronger model or a larger page size.", ""]
        out += ["| Pages | Code words | Pages right | Codes found | Lost from front | Prompt tokens | Of expected | "
                "Chart | Acuity | Swap growth | Pressure |",
                "|---|---|---|---|---|---|---|---|---|---|---|"]
        for n in sorted({r["n_pages"] for r in rows}):
            codes = next((r for r in rows if r["n_pages"] == n and r["probe"] == "codes"), {})
            chart = next((r for r in rows if r["n_pages"] == n and r["probe"] == "chart"), {})
            fid = codes.get("token_fidelity")
            swap = max((r.get("swap_delta_gb") or 0) for r in (codes, chart))
            pressure = max((r.get("pressure_peak") or 0) for r in (codes, chart))
            right = f"{codes.get('pages_correct')}/{n}" if "pages_correct" in codes else "-"
            found = f"{codes.get('codes_recovered')}/{n}" if "codes_recovered" in codes else "-"
            out.append(
                f"| {n} | {codes.get('outcome', '-')} | {right} | {found} | {fmt(codes.get('lost_from_front'))} | "
                f"{fmt(codes.get('prompt_tokens'))} | {f'{fid:.0%}' if fid is not None else '-'} | "
                f"{chart.get('outcome', '-')} | {fmt(chart.get('acuity_px'), 'px')} | "
                f"{swap:.2f} GB | {pressure or '-'} |")
        errors = [r for r in rows if r["outcome"] == "loud_failure"]
        if errors:
            out += ["", "Loud failures:"] + [f"- {r['n_pages']} pages, {r['probe']}: `{r['error'][:200]}`" for r in errors]
        out.append("")

    if notes:
        out += ["## Notes", ""] + [f"- {n['type']}: {n['runtime']} / {n['model']}: {n.get('reason')}" for n in notes] + [""]

    out += ["## How to read this", "",
            "- **silent_wrong**: wrong answer, no error from the runtime, no swap or memory pressure.",
            "- **Codes found**: true code words that appear anywhere in the reply, ignoring the page number "
            "the model gave them. If this is above Pages right, the model read pages it was shown but numbered "
            "them differently, which is what happens when leading pages are dropped and the rest are renumbered from 1.",
            "- **Lost from front**: how many leading pages were wrong in a row. A run of lost leading pages "
            "is the signature of the runtime truncating the prompt.",
            "- **Of expected**: prompt tokens reported, as a share of what the two smallest documents predict. "
            "Well under 100% means the runtime fed the model less than it was given.",
            "- **Acuity**: smallest chart font read on the last page. If it gets worse as pages are added, "
            "images are being downscaled.",
            "- **Pressure**: macOS level, 2 is warning and 4 is critical.", ""]
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("results", type=Path)
    ap.add_argument("--out", type=Path, default=None, help="write Markdown here (default: next to results)")
    a = ap.parse_args()
    md = build(a.results)
    dest = a.out or a.results.with_suffix(".md")
    dest.write_text(md)
    print(md)
    print(f"\n(written to {dest})")


if __name__ == "__main__":
    main()
