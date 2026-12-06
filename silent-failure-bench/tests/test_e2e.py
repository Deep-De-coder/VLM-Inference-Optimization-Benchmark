"""End-to-end check: start four fake runtimes that each misbehave in a known way and
confirm the harness labels every one correctly.

Run with:  python tests/test_e2e.py     (or pytest)
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sfb.pages import build_document, make_specs  # noqa: E402
from sfb.score import classify, looks_like_refusal, score_chart, score_codes  # noqa: E402

MOCKS = {
    "clean":       (18101, []),
    "truncating":  (18102, ["--ctx-images", "3"]),
    "downscaling": (18103, ["--downscale-after", "2"]),
    "loud":        (18104, ["--fail-at", "8"]),
}


def _wait(port: int) -> None:
    for _ in range(50):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=1)
            return
        except Exception:
            time.sleep(0.1)
    raise RuntimeError(f"mock on port {port} did not start")


def test_scoring_units():
    pages = make_specs(3, seed=7)
    good = json.dumps({str(p.number): p.code for p in pages})
    assert score_codes(good, pages)["all_correct"]
    assert score_codes(good, pages)["codes_recovered"] == 3
    assert score_codes(f"Sure!\n```json\n{good}\n```", pages)["all_correct"], "should tolerate code fences"

    partial = json.dumps({"1": None, "2": pages[1].code, "3": pages[2].code})
    s = score_codes(partial, pages)
    assert not s["all_correct"] and s["lost_from_front"] == 1 and s["model_admitted_gap"]
    assert s["codes_recovered"] == 2

    # The model saw only the last 5 of 8 pages and numbered them 1..5. Every page number
    # is wrong, yet all five codes are real: codes_recovered separates this from blindness.
    eight = make_specs(8, seed=1)
    tail = json.dumps({str(i): p.code for i, p in enumerate(eight[-5:], start=1)})
    t = score_codes(tail, eight)
    assert t["pages_correct"] == 0 and t["codes_recovered"] == 5
    assert score_codes(tail.lower(), eight)["codes_recovered"] == 5, "case must not matter"
    assert score_codes(json.dumps({"1": "WORD-1234"}), eight)["codes_recovered"] == 0, "invented codes do not count"

    chart = score_chart(json.dumps(pages[-1].chart), pages[-1])
    assert chart["acuity_px"] == 7 and chart["chart_lines_correct"] == 6
    blurred = dict(pages[-1].chart, E="??????", F=None)
    assert score_chart(json.dumps(blurred), pages[-1])["acuity_px"] == 11

    assert looks_like_refusal("The prompt exceeds the context window.")
    assert not looks_like_refusal(good)

    assert classify(False, False, None, None) == "loud_failure"
    assert classify(True, True, 0.0, 1) == "correct_fast"
    assert classify(True, True, 1.0, 1) == "correct_slow"
    assert classify(True, False, 0.0, 4) == "wrong_slow"
    assert classify(True, False, 0.0, 1) == "silent_wrong"


def test_pages_are_reproducible():
    a, imgs_a = build_document(4, seed=3, width=512, height=512)
    b, imgs_b = build_document(4, seed=3, width=512, height=512)
    assert [p.code for p in a] == [p.code for p in b] and imgs_a == imgs_b
    assert len({p.code for p in a}) == 4, "code words must be unique within a document"


def test_end_to_end():
    procs = []
    try:
        for name, (port, extra) in MOCKS.items():
            procs.append(subprocess.Popen(
                [sys.executable, str(ROOT / "tests" / "mock_server.py"), "--port", str(port), *extra]))
        for port, _ in MOCKS.values():
            _wait(port)

        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "cfg.json"
            out = Path(tmp) / "run.jsonl"
            cfg.write_text(json.dumps({
                "page_size": [512, 512], "page_counts": [1, 2, 4, 8, 16], "cooldown_s": 0,
                "targets": [{"runtime": name, "base_url": f"http://127.0.0.1:{port}/v1", "model": "mock"}
                            for name, (port, _) in MOCKS.items()]
                + [{"runtime": "absent", "base_url": "http://127.0.0.1:18199/v1", "model": "mock"}],
            }))
            subprocess.run([sys.executable, "-m", "sfb.run", str(cfg), "--out", str(out), "--embed-truth"],
                           cwd=ROOT, check=True)
            rows = [json.loads(l) for l in out.read_text().splitlines()]
            report = subprocess.run([sys.executable, "-m", "sfb.report", str(out)],
                                    cwd=ROOT, check=True, capture_output=True, text=True).stdout
    finally:
        for p in procs:
            p.terminate()

    def calls(runtime, probe):
        return {r["n_pages"]: r for r in rows if r["type"] == "call" and r["runtime"] == runtime and r["probe"] == probe}

    # A well-behaved runtime is never flagged.
    assert all(r["outcome"] == "correct_fast" for r in calls("clean", "codes").values())
    assert all(r["outcome"] == "correct_fast" for r in calls("clean", "chart").values())
    assert calls("clean", "codes")[16]["token_fidelity"] == 1.0
    assert all(r["codes_recovered"] == n for n, r in calls("clean", "codes").items())

    # Truncation: fine up to 2 pages, then silently wrong, with tokens well below expected.
    t = calls("truncating", "codes")
    assert t[1]["outcome"] == t[2]["outcome"] == "correct_fast"
    for n in (4, 8, 16):
        assert t[n]["outcome"] == "silent_wrong", (n, t[n]["outcome"])
        assert t[n]["token_fidelity"] < 0.8 and t[n]["lost_from_front"] >= 1
        # The 3 surviving pages were read correctly; only their numbering is off.
        assert t[n]["codes_recovered"] == 3, (n, t[n]["codes_recovered"])
    # The last page survives truncation, so the chart probe stays clean:
    # this is what lets the two probes tell truncation apart from downscaling.
    assert all(r["outcome"] == "correct_fast" for r in calls("truncating", "chart").values())

    # Downscaling: every page is still there, but small text is lost.
    assert all(r["outcome"] == "correct_fast" for r in calls("downscaling", "codes").values())
    d = calls("downscaling", "chart")
    assert d[1]["acuity_px"] == 7 and d[2]["outcome"] == "correct_fast"
    # The mock blurs lines D, E and F (11, 9 and 7 px), so the smallest line read is C at 14 px.
    assert d[4]["outcome"] == "silent_wrong" and d[4]["acuity_px"] == 14

    # Loud failure: flagged as loud, and the sweep stops instead of pushing on.
    l = calls("loud", "codes")
    assert l[8]["outcome"] == "loud_failure" and 16 not in l

    # An unreachable server is skipped, not crashed on.
    assert any(r["type"] == "skipped" and r["runtime"] == "absent" for r in rows)

    assert "| truncating | mock |" in report and "silent_wrong" in report
    assert "Codes found" in report and "| 3/8 |" in report
    print(report)


if __name__ == "__main__":
    test_scoring_units()
    test_pages_are_reproducible()
    test_end_to_end()
    print("\nALL TESTS PASSED")
