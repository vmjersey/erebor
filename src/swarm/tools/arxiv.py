"""arxiv_search: fetch papers from the arXiv API and render them for the LLM."""
from __future__ import annotations

import urllib.parse
import xml.etree.ElementTree as ET

from ._http import http_get

ARXIV_API = "https://export.arxiv.org/api/query"


def run_arxiv_search(ctx, args: dict) -> str:
    query = str(args.get("query", "")).strip()
    if not query:
        return "ERROR: arxiv_search requires a 'query' argument."
    try:
        max_results = int(args.get("max_results") or 5)
    except (TypeError, ValueError):
        max_results = 5
    max_results = max(1, min(max_results, 25))

    url = f"{ARXIV_API}?search_query=all:{urllib.parse.quote(query)}&start=0&max_results={max_results}&sortBy=relevance"
    status, body, _ctype = http_get(url)
    if status != 200:
        return f"ERROR: arxiv API returned HTTP {status}"
    return _render_atom(body, query)


def _render_atom(body: str, query: str) -> str:
    try:
        root = ET.fromstring(body)
    except ET.ParseError as exc:  # noqa: BLE001
        return f"ERROR: could not parse arxiv response: {exc}"
    ns = {"a": "http://www.w3.org/2005/Atom", "arx": "http://arxiv.org/schemas/atom"}
    entries = root.findall("a:entry", ns)
    if not entries:
        return f"No arXiv results for the query {query!r}."
    lines = [f"arXiv results for {query!r} ({len(entries)}):", ""]
    for i, e in enumerate(entries, 1):
        title = " ".join((e.findtext("a:title", default="", namespaces=ns) or "").split())
        link = e.findtext("a:id", default="", namespaces=ns)
        summary = " ".join((e.findtext("a:summary", default="", namespaces=ns) or "").split())
        authors = [a.findtext("a:name", default="", namespaces=ns) for a in e.findall("a:author", ns)]
        authors = [a for a in authors if a][:8]
        lines.append(f"{i}. {title}")
        lines.append(f"   id: {link}")
        if authors:
            lines.append(f"   authors: {', '.join(authors)}")
        lines.append(f"   abstract: {summary[:700]}")
        lines.append("")
    return "\n".join(lines)