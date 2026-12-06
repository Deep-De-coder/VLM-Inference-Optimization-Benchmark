"""Generate test pages with known answers.

Every page carries two things a model can be asked about:

1. A code word (e.g. ``MAPLE-4729``) in large type. If a runtime drops the page,
   the model cannot know it.
2. An eye chart: lines of random characters at decreasing font sizes. If a runtime
   downscales the page, the small lines become unreadable first.

Pages are generated from a seed, so a test set can be reproduced exactly.
"""

from __future__ import annotations

import io
import json
import random
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import List

from PIL import Image, ImageDraw, ImageFont, PngImagePlugin

# No 0/O, 1/I/L, 5/S, 8/B, 2/Z: a wrong answer should mean "could not read",
# not "confused two look-alike glyphs".
ALPHABET = "ACDEFHJKMNPRTUVWXY34679"
DIGITS = "34679"

WORDS = [
    "CEDAR", "FERN", "HAWK", "MARCH", "CRANE", "TEMPER", "WANDER", "HUNTER",
    "DANCER", "PACKET", "CARPET", "HAMMER", "NECTAR", "TAVERN", "RAFTER", "MATTER",
    "MARKET", "CRATER", "FENCE", "RANCH", "PEACH", "THREAD", "WEAVER", "CAMPER",
    "PANTHER", "ANTHEM", "CHAPTER", "CHARTER", "DRUMMER", "TRUMPET", "HARVEY", "KARMA",
]
assert all(c in ALPHABET for w in WORDS for c in w), "code words must use the unambiguous alphabet"

EYE_CHART_SIZES = [28, 20, 14, 11, 9, 7]  # font pixel heights, largest first
EYE_CHART_LABELS = ["A", "B", "C", "D", "E", "F"]

FILLER = (
    "This page is part of a generated test document. The paragraph you are reading "
    "carries no information and exists only so that the page resembles ordinary "
    "printed material with a realistic amount of text on it."
)


@dataclass
class Page:
    number: int
    total: int
    code: str
    chart: dict = field(default_factory=dict)  # label -> string
    width: int = 0
    height: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


def _font(size: int) -> ImageFont.ImageFont:
    # Pillow >= 10.1 ships a scalable default font, so no system fonts are needed.
    return ImageFont.load_default(size=size)


def _wrap(draw: ImageDraw.ImageDraw, text: str, font, max_width: int) -> List[str]:
    lines, line = [], ""
    for word in text.split():
        trial = (line + " " + word).strip()
        if draw.textlength(trial, font=font) <= max_width:
            line = trial
        else:
            lines.append(line)
            line = word
    if line:
        lines.append(line)
    return lines


def make_specs(n_pages: int, seed: int) -> List[Page]:
    """Decide the content of each page. Deterministic for a given (n_pages, seed)."""
    rng = random.Random(f"{seed}:{n_pages}")
    used = set()
    pages = []
    for k in range(1, n_pages + 1):
        while True:
            code = f"{rng.choice(WORDS)}-{''.join(rng.choice(DIGITS) for _ in range(4))}"
            if code not in used:
                used.add(code)
                break
        chart = {
            label: "".join(rng.choice(ALPHABET) for _ in range(6))
            for label in EYE_CHART_LABELS
        }
        pages.append(Page(number=k, total=n_pages, code=code, chart=chart))
    return pages


def render(page: Page, width: int = 1024, height: int = 1024, embed_truth: bool = False) -> bytes:
    """Render one page to PNG bytes.

    ``embed_truth`` writes the answers into PNG text metadata. Real runtimes ignore
    metadata; the bundled mock server reads it so the harness can be tested without
    a model. Leave it off for real runs.
    """
    page.width, page.height = width, height
    img = Image.new("RGB", (width, height), "white")
    d = ImageDraw.Draw(img)
    margin = int(width * 0.07)
    y = margin

    scale = width / 1024.0
    s = lambda px: max(6, int(round(px * scale)))  # noqa: E731

    d.text((margin, y), f"PAGE {page.number} OF {page.total}", font=_font(s(40)), fill="black")
    y += s(70)
    d.line((margin, y, width - margin, y), fill="black", width=max(1, s(2)))
    y += s(40)

    d.text((margin, y), "The code word for this page is:", font=_font(s(30)), fill="black")
    y += s(50)
    d.text((margin, y), page.code, font=_font(s(64)), fill="black")
    y += s(110)

    body = _font(s(22))
    for line in _wrap(d, FILLER, body, width - 2 * margin):
        d.text((margin, y), line, font=body, fill=(40, 40, 40))
        y += s(32)
    y += s(40)

    d.text((margin, y), "Reading chart", font=_font(s(30)), fill="black")
    y += s(50)
    # Chart font sizes are NOT scaled with the page: they are absolute pixel
    # heights, so acuity is comparable across page sizes.
    for label, size in zip(EYE_CHART_LABELS, EYE_CHART_SIZES):
        f = _font(size)
        d.text((margin, y), f"Line {label}:  {page.chart[label]}", font=f, fill="black")
        y += int(size * 1.9) + 6

    buf = io.BytesIO()
    meta = None
    if embed_truth:
        meta = PngImagePlugin.PngInfo()
        meta.add_text("sfb_truth", json.dumps(page.to_dict()))
    img.save(buf, format="PNG", pnginfo=meta)
    return buf.getvalue()


def build_document(n_pages: int, seed: int, width: int, height: int, embed_truth: bool = False):
    """Return (specs, [png_bytes, ...]) for an n-page document."""
    specs = make_specs(n_pages, seed)
    images = [render(p, width, height, embed_truth) for p in specs]
    return specs, images


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Write a sample document to disk so you can look at it.")
    ap.add_argument("--pages", type=int, default=2)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--height", type=int, default=1024)
    ap.add_argument("--out", type=Path, default=Path("sample_pages"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    specs, images = build_document(a.pages, a.seed, a.width, a.height)
    for p, png in zip(specs, images):
        (a.out / f"page_{p.number:02d}.png").write_bytes(png)
    (a.out / "truth.json").write_text(json.dumps([p.to_dict() for p in specs], indent=2))
    print(f"wrote {len(images)} pages to {a.out}/")


if __name__ == "__main__":
    main()
