#!/usr/bin/env python3
"""Download a small public image for LLaVA prompts (merlion.png)."""

from pathlib import Path

import urllib.request

URL = (
    "https://storage.googleapis.com/sfr-vision-language-research/LAVIS/assets/merlion.png"
)
OUT = Path(__file__).resolve().parent.parent / "data" / "sample.png"


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists():
        print(f"Already exists: {OUT}")
        return
    print(f"Downloading {URL} -> {OUT}")
    urllib.request.urlretrieve(URL, OUT)
    print("Done.")


if __name__ == "__main__":
    main()
