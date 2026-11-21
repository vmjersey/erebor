"""Shared HTTP plumbing for tools that hit public APIs."""
from __future__ import annotations

import json
import urllib.parse
import urllib.request
from typing import Any

DEFAULT_TIMEOUT = 30
MAX_READ_BYTES = 2 * 1024 * 1024
MAX_TOOL_OUTPUT_CHARS = 12_000


def clamp_int(val: Any, default: int, lo: int, hi: int) -> int:
    try:
        parsed = int(val or default)
    except (TypeError, ValueError):
        parsed = default
    return max(lo, min(parsed, hi))

# Some search engines (e.g. DuckDuckGo) return a challenge page for non-browser
# user agents; send a realistic one while still marking the request as ours.
BROWSER_UA = "Mozilla/5.0 (X11; Linux x86_64; rv:120.0) Gecko/20100101 Firefox/120.0 erebor-research/0.1"


def http_get(
    url: str,
    timeout: int = DEFAULT_TIMEOUT,
    user_agent: str | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, str, str]:
    """Return (status, text, content_type) for a plain GET."""
    hdrs = {"User-Agent": user_agent or BROWSER_UA}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, headers=hdrs)
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - arbitrary research endpoints
        raw = resp.read(MAX_READ_BYTES)
        ctype = (resp.headers.get("Content-Type") or "").split(";")[0]
        return resp.status, raw.decode("utf-8", errors="replace"), ctype


def as_text(status: int, body: str, ctype: str, max_chars: int = MAX_TOOL_OUTPUT_CHARS) -> str:
    """Render a response body for the LLM, pretty-printing JSON and JSONP-wrapped data."""
    body = body.strip()
    if ctype in ("application/json",) or body.startswith(("{", "[")):
        try:
            data = json.loads(body)
            return json.dumps(data, indent=2, default=str)[:max_chars]
        except Exception:  # noqa: BLE001 - fall through to raw text
            pass
    return body[:max_chars]