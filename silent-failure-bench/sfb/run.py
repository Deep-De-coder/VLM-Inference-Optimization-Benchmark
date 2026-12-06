"""Run the sweep.

For each runtime+model ("target"), feed documents of increasing page count and ask
two questions per document:

  codes   "what is the code word on every page?"   -> detects dropped pages
  chart   "read the eye chart on the last page"    -> detects downscaling

Every result is appended to a JSONL file and flushed to disk before the next
request starts, so a crash or kernel panic loses at most one call.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from . import __version__, sysmon
from .client import chat
from .pages import build_document
from .score import CHART_PROMPT, CODES_PROMPT, classify, looks_like_refusal, score_chart, score_codes

DEFAULTS = {
    "seed": 1,
    "page_size": [1024, 1024],
    "page_counts": [1, 2, 4, 8, 16, 32],
    "max_tokens": 1024,
    "timeout_s": 900,
    "cooldown_s": 5,
    "max_swap_gb": 6.0,          # stop a target before the machine gets into trouble
    "swap_threshold_gb": 0.25,   # swap growth during one call that counts as "slow"
    "stop_on_loud_failure": True,
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Log:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(path, "a", encoding="utf-8")

    def write(self, record: dict) -> None:
        self.f.write(json.dumps(record) + "\n")
        self.f.flush()
        os.fsync(self.f.fileno())


def reachable(base_url: str, api_key: Optional[str]) -> Optional[str]:
    """Return None if the server answers, else a short reason."""
    req = urllib.request.Request(base_url.rstrip("/") + "/models")
    if api_key:
        req.add_header("Authorization", f"Bearer {api_key}")
    try:
        with urllib.request.urlopen(req, timeout=10):
            return None
    except Exception as e:
        return f"{type(e).__name__}: {e}"


def unsafe_to_continue(max_swap_gb: float) -> Optional[str]:
    swap = sysmon.swap_used_gb()
    if swap is not None and swap >= max_swap_gb:
        return f"swap in use is {swap:.1f} GB (limit {max_swap_gb} GB)"
    if sysmon.pressure_level() == 4:
        return "memory pressure is critical"
    return None


def run_target(target: dict, cfg: dict, log: Log, embed_truth: bool) -> None:
    name = f"{target['runtime']} / {target['model']}"
    base = {"runtime": target["runtime"], "model": target["model"],
            "runtime_version": target.get("runtime_version")}
    api_key = target.get("api_key")

    why = reachable(target["base_url"], api_key)
    if why:
        print(f"[skip] {name}: server not reachable at {target['base_url']} ({why})")
        log.write({**base, "type": "skipped", "time": _now(), "reason": why})
        return

    print(f"\n=== {name} ===")
    width, height = cfg["page_size"]
    tokens_at = {}          # n_pages -> prompt tokens reported for the codes probe
    baseline_acuity = None  # acuity at the smallest page count
    baseline_valid = True

    for i, n in enumerate(cfg["page_counts"]):
        danger = unsafe_to_continue(cfg["max_swap_gb"])
        if danger:
            print(f"  [stop] {danger}; not escalating further on this target")
            log.write({**base, "type": "aborted_safety", "time": _now(), "n_pages": n, "reason": danger})
            return

        specs, images = build_document(n, cfg["seed"], width, height, embed_truth)
        stop = False

        for probe in ("codes", "chart"):
            prompt = CODES_PROMPT.format(n=n) if probe == "codes" else CHART_PROMPT
            with sysmon.Monitor() as mon:
                reply = chat(target["base_url"], target["model"], prompt, images,
                             max_tokens=cfg["max_tokens"], timeout_s=cfg["timeout_s"],
                             api_key=api_key, extra_body=target.get("extra_body"))
            ok = reply.ok and not looks_like_refusal(reply.text)
            rec = {
                **base, "type": "call", "time": _now(), "probe": probe, "n_pages": n,
                "ok": ok, "error": reply.error or ("refusal in reply text" if reply.ok and not ok else ""),
                "http_status": reply.http_status, "finish_reason": reply.finish_reason,
                "latency_s": round(reply.latency_s, 2),
                "prompt_tokens": reply.prompt_tokens, "completion_tokens": reply.completion_tokens,
                "swap_start_gb": mon.sample.swap_start_gb, "swap_delta_gb": mon.sample.swap_delta_gb,
                "pressure_peak": mon.sample.pressure_peak,
                "reply": reply.text[:2000],
            }

            correct = False
            if ok and probe == "codes":
                s = score_codes(reply.text, specs)
                rec.update(s)
                correct = s["all_correct"]
                if reply.prompt_tokens is not None:
                    tokens_at[n] = reply.prompt_tokens
                if i < 2 and not correct:
                    baseline_valid = False  # model cannot do the task even at low load
                # Expected tokens, extrapolated from the two smallest documents.
                counts = cfg["page_counts"]
                if len(counts) >= 2 and counts[0] in tokens_at and counts[1] in tokens_at:
                    n1, n2 = counts[0], counts[1]
                    per_page = (tokens_at[n2] - tokens_at[n1]) / (n2 - n1)
                    fixed = tokens_at[n1] - per_page * n1
                    expected = fixed + per_page * n
                    rec["tokens_per_page"] = round(per_page, 1)
                    rec["expected_prompt_tokens"] = round(expected)
                    if reply.prompt_tokens is not None and expected > 0:
                        rec["token_fidelity"] = round(reply.prompt_tokens / expected, 3)
            elif ok and probe == "chart":
                s = score_chart(reply.text, specs[-1])
                rec.update(s)
                if i == 0:
                    baseline_acuity = s["acuity_px"]
                rec["baseline_acuity_px"] = baseline_acuity
                if baseline_acuity is None:
                    rec["scored"] = False  # model could not read the chart even alone
                    correct = True          # so do not count it against the runtime
                else:
                    correct = s["acuity_px"] is not None and s["acuity_px"] <= baseline_acuity

            rec["baseline_valid"] = baseline_valid
            rec["outcome"] = classify(ok, correct, mon.sample.swap_delta_gb, mon.sample.pressure_peak,
                                      cfg["swap_threshold_gb"])
            log.write(rec)

            detail = ""
            if probe == "codes" and ok:
                detail = f"pages {rec['pages_correct']}/{n}, codes found {rec['codes_recovered']}/{n}"
                if rec.get("token_fidelity") is not None:
                    detail += f", tokens {rec['prompt_tokens']} ({rec['token_fidelity']:.0%} of expected)"
            elif probe == "chart" and ok:
                detail = f"acuity {rec['acuity_px']}px (baseline {baseline_acuity}px)"
            elif not ok:
                detail = rec["error"][:120]
            print(f"  n={n:<3} {probe:<5} {rec['outcome']:<13} {reply.latency_s:6.1f}s  {detail}")

            if not ok and cfg["stop_on_loud_failure"]:
                stop = True
                break
            time.sleep(cfg["cooldown_s"])

        if stop:
            print("  [stop] loud failure; larger documents would fail the same way")
            return


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", type=Path, help="JSON config (see config.example.json)")
    ap.add_argument("--out", type=Path, default=Path("results/run.jsonl"))
    ap.add_argument("--embed-truth", action="store_true",
                    help="testing only: write answers into PNG metadata for the mock server")
    a = ap.parse_args()

    user = json.loads(a.config.read_text())
    cfg = {**DEFAULTS, **{k: v for k, v in user.items() if k != "targets"}}
    targets = user.get("targets", [])
    if not targets:
        raise SystemExit("config has no targets")

    log = Log(a.out)
    log.write({"type": "header", "time": _now(), "sfb_version": __version__,
               "machine": sysmon.machine_fingerprint(), "config": cfg})
    if not sysmon.IS_MAC:
        print("note: not macOS, so swap and memory pressure are not measured; "
              "no call can be classified as slow")

    for t in targets:
        run_target(t, cfg, log, a.embed_truth)
    print(f"\nresults appended to {a.out}\nnext: python -m sfb.report {a.out}")


if __name__ == "__main__":
    main()
