"""A fake runtime for testing the harness without a model.

It "reads" pages from the answers embedded in PNG metadata (``--embed-truth``) and
can misbehave on demand in the three ways the benchmark is built to detect:

  --ctx-images K        keep only the last K images, silently (context truncation)
  --downscale-after M   with more than M images, small chart lines become unreadable
  --fail-at F           return HTTP 500 once a request has F or more images
"""

from __future__ import annotations

import argparse
import base64
import io
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from PIL import Image

ARGS = None


def truth_of(data_url: str) -> dict:
    png = base64.b64decode(data_url.split(",", 1)[1])
    return json.loads(Image.open(io.BytesIO(png)).text["sfb_truth"])


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):  # keep test output quiet
        pass

    def _send(self, status: int, body: dict) -> None:
        raw = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        self._send(200, {"data": [{"id": "mock"}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        content = body["messages"][0]["content"]
        pages = [truth_of(c["image_url"]["url"]) for c in content if c["type"] == "image_url"]
        prompt = next(c["text"] for c in content if c["type"] == "text")
        n_sent = len(pages)

        if ARGS.fail_at and n_sent >= ARGS.fail_at:
            return self._send(500, {"error": {"message": "mock: out of memory"}})

        kept = pages[-ARGS.ctx_images:] if ARGS.ctx_images else pages

        if "Reading chart" in prompt:
            chart = dict(kept[-1]["chart"])
            if ARGS.downscale_after and n_sent > ARGS.downscale_after:
                for label in ("D", "E", "F"):   # the three smallest lines blur out
                    chart[label] = "??????"
            answer = chart
        else:
            # A model that only received the last K pages numbers them 1..K.
            answer = {str(i): p["code"] for i, p in enumerate(kept, start=1)}

        self._send(200, {
            "choices": [{"message": {"role": "assistant", "content": json.dumps(answer)},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 30 + 1000 * len(kept), "completion_tokens": 50},
        })


def main() -> None:
    global ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--ctx-images", type=int, default=0)
    ap.add_argument("--downscale-after", type=int, default=0)
    ap.add_argument("--fail-at", type=int, default=0)
    ARGS = ap.parse_args()
    ThreadingHTTPServer(("127.0.0.1", ARGS.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
