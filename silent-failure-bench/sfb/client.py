"""One client for every runtime.

Ollama, llama.cpp's ``llama-server`` and ``mlx_vlm.server`` all expose an
OpenAI-style ``/v1/chat/completions`` endpoint that accepts base64 images, so a
single adapter covers them. Standard library only.
"""

from __future__ import annotations

import base64
import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import List, Optional


@dataclass
class Reply:
    ok: bool
    text: str = ""
    error: str = ""            # empty when ok
    http_status: Optional[int] = None
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    finish_reason: Optional[str] = None
    latency_s: float = 0.0


def chat(
    base_url: str,
    model: str,
    prompt: str,
    images: List[bytes],
    max_tokens: int = 1024,
    timeout_s: float = 900.0,
    api_key: Optional[str] = None,
    extra_body: Optional[dict] = None,
) -> Reply:
    content = [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}}
        for png in images
    ]
    content.append({"type": "text", "text": prompt})
    body = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": False,
    }
    if extra_body:
        body.update(extra_body)

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode(),
        headers=headers,
        method="POST",
    )

    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            status = resp.status
            raw = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", errors="replace")[:500]
        return Reply(False, error=f"HTTP {e.code}: {detail}", http_status=e.code, latency_s=time.monotonic() - t0)
    except Exception as e:  # connection refused, reset, timeout, ...
        return Reply(False, error=f"{type(e).__name__}: {e}", latency_s=time.monotonic() - t0)
    latency = time.monotonic() - t0

    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return Reply(False, error=f"non-JSON response: {raw[:300]}", http_status=status, latency_s=latency)

    if isinstance(data, dict) and data.get("error"):
        return Reply(False, error=f"error field: {json.dumps(data['error'])[:500]}", http_status=status, latency_s=latency)

    try:
        choice = data["choices"][0]
        text = choice["message"].get("content") or ""
    except (KeyError, IndexError, TypeError):
        return Reply(False, error=f"unexpected response shape: {raw[:300]}", http_status=status, latency_s=latency)

    usage = data.get("usage") or {}
    # Runtimes disagree on the field name.
    prompt_tokens = usage.get("prompt_tokens", usage.get("input_tokens"))
    completion_tokens = usage.get("completion_tokens", usage.get("output_tokens"))

    if not text.strip():
        return Reply(False, error="empty response", http_status=status, prompt_tokens=prompt_tokens,
                     completion_tokens=completion_tokens, finish_reason=choice.get("finish_reason"), latency_s=latency)

    return Reply(True, text=text, http_status=status, prompt_tokens=prompt_tokens,
                 completion_tokens=completion_tokens, finish_reason=choice.get("finish_reason"), latency_s=latency)
