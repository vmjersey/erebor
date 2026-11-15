"""web_search: DuckDuckGo HTML search with a Bing fallback (no API key)."""
from __future__ import annotations

import base64
import html
import re
import urllib.parse

from ._http import BROWSER_UA, http_get

DDG_URL = "https://html.duckduckgo.com/html/?q={query}"
BING_URL = "https://www.bing.com/search?q={query}"
_UA = BROWSER_UA


def run_web_search(ctx, args: dict) -> str:
    query = str(args.get("query", "")).strip()
    if not query:
        return "ERROR: web_search requires a 'query' argument."
    try:
        max_results = int(args.get("max_results") or 5)
    except (TypeError, ValueError):
        max_results = 5
    max_results = max(1, min(max_results, 10))

    # Try DuckDuckGo first; it challenges datacenter IPs with HTTP 202, so fall back
    # to Bing when that happens.
    ddg = _try_ddg(query, max_results)
    if ddg is not None:
        return ddg
    return _run_bing(query, max_results)


def _try_ddg(query: str, limit: int) -> str | None:
    url = DDG_URL.format(query=urllib.parse.quote(query))
    try:
        status, body, _ctype = http_get(url, user_agent=_UA)
    except Exception:  # noqa: BLE001 - connection/parse failure -> fall back to Bing
        return None
    if status != 200:
        return None
    return _render_ddg(body, query, limit)


def _render_ddg(body: str, query: str, limit: int) -> str:
    results = _parse_ddg_results(body, limit)
    return _render(query, results)


def _render(query: str, results: list[tuple[str, str, str]]) -> str:
    lines = [f"Web results for {query!r}:", ""]
    if not results:
        return f"No web results for the query {query!r}."
    for i, (title, href, snippet) in enumerate(results, 1):
        lines.append(f"{i}. {title}")
        lines.append(f"   url: {href}")
        if snippet:
            lines.append(f"   {snippet}")
        lines.append("")
    return "\n".join(lines)


def _parse_ddg_results(body: str, limit: int) -> list[tuple[str, str, str]]:
    out: list[tuple[str, str, str]] = []
    for m in re.finditer(r'<a[^>]*class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>', body, re.IGNORECASE | re.DOTALL):
        href = urllib.parse.quote(urllib.parse.unquote(_ddg_target(html.unescape(m.group(1)))), safe=":/?&=#%+-._~")
        title = _strip_tags(html.unescape(m.group(2)))
        snippet_m = re.search(
            r'<a[^>]*class="result__snippet"[^>]*>(.*?)</a>', body[m.end() : m.end() + 4000], re.IGNORECASE | re.DOTALL
        )
        snippet = _strip_tags(html.unescape(snippet_m.group(1))) if snippet_m else ""
        out.append((title, href, snippet or ""))
        if len(out) >= limit:
            break
    return out


def _run_bing(query: str, limit: int) -> str:
    url = BING_URL.format(query=urllib.parse.quote(query))
    try:
        status, body, _ctype = http_get(url, user_agent=_UA)
    except Exception as exc:  # noqa: BLE001
        return f"ERROR: web search failed (both DuckDuckGo and Bing): {type(exc).__name__}: {exc}"
    if status != 200:
        return f"ERROR: web search returned HTTP {status}"
    results = _parse_bing_results(body, limit)
    if not results:
        # Could be a challenge/captcha page: say so instead of claiming no results.
        if re.search(r"(captcha|unusual traffic|verify you)", body, re.IGNORECASE):
            return f"ERROR: search engine served a challenge page for query {query!r}; try again later or narrow the query."
        return f"No web results for the query {query!r}."
    return _render(query, results)


def _parse_bing_results(body: str, limit: int) -> list[tuple[str, str, str]]:
    out: list[tuple[str, str, str]] = []
    for block in re.findall(r'<li class="b_algo".*?</li>', body, re.DOTALL)[:limit]:
        m = re.search(r'<h2><a[^>]*href="([^"]+)"[^>]*>(.*?)</a></h2>', block, re.DOTALL)
        if not m:
            continue
        href = html.unescape(m.group(1))
        href = _bing_target(href)
        title = _strip_tags(html.unescape(m.group(2)))
        p = re.search(r"<p[^>]*>(.*?)</p>", block, re.DOTALL)
        snippet = _strip_tags(html.unescape(p.group(1))) if p else ""
        if title:
            out.append((title, href, snippet or ""))
        if len(out) >= limit:
            break
    return out


def _ddg_target(href: str) -> str:
    """DuckDuckGo wraps real URLs in a redirect param; unwrap it."""
    m = re.search(r"[?&](uddg|u)=([^&]+)", href)
    if m:
        return urllib.parse.unquote(m.group(2))
    return href


def _bing_target(href: str) -> str:
    """Bing wraps URLs as /ck/a?..&u=a1<base64>; decode the inner target."""
    m = re.search(r"[?&]u=a1([0-9A-Za-z+/=]+)", href)
    if m:
        try:
            return base64.b64decode(m.group(1)).decode("utf-8", errors="ignore")
        except Exception:  # noqa: BLE001
            pass
    return href


def _strip_tags(s: str) -> str:
    return re.sub(r"<[^>]+>", "", s).strip()