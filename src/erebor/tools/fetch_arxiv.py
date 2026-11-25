"""fetch_arxiv: retrieve full arXiv paper text via ar5iv HTML with PDF download/parse fallback."""
from __future__ import annotations

import html
import io
import re
import subprocess
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

from ._http import BROWSER_UA, MAX_TOOL_OUTPUT_CHARS, http_get

AR5IV_HTML_URL = "https://ar5iv.labs.arxiv.org/html/{arxiv_id}"
ARXIV_PDF_URL = "https://arxiv.org/pdf/{arxiv_id}.pdf"
MAX_PDF_BYTES = 12 * 1024 * 1024  # 12 MiB cap
FETCH_ARXIV_MAX_CHARS = 6_000     # keep excerpts focused so multi-paper research doesn't bloat context

_ARXIV_ID_RE = re.compile(r"(?:arxiv\s*:\s*)?(\d{4}\.\d{4,5}(?:v\d+)?|[a-z\-]+(?:\.[A-Z]{2})?/\d{7}(?:v\d+)?)", re.IGNORECASE)


def _normalize_arxiv_id(raw: str) -> str | None:
    s = (raw or "").strip()
    if not s:
        return None
    m = _ARXIV_ID_RE.search(s)
    return m.group(1) if m else None


def _html_to_text(body: str) -> str:
    # Drop scripts/styles/nav chrome before stripping tags
    cleaned = re.sub(r"<(script|style|nav|header|footer)\b[^>]*>.*?</\1>", " ", body, flags=re.IGNORECASE | re.DOTALL)
    # Preserve block breaks for headings/paragraphs/sections
    cleaned = re.sub(r"</?(?:p|div|section|article|h[1-6]|li|br|tr)\b[^>]*>", "\n", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"<[^>]+>", " ", cleaned)
    cleaned = html.unescape(cleaned)
    lines = [" ".join(ln.split()) for ln in cleaned.splitlines()]
    return "\n".join(ln for ln in lines if ln)


def _fetch_ar5iv_html(arxiv_id: str) -> str | None:
    url = AR5IV_HTML_URL.format(arxiv_id=arxiv_id)
    try:
        status, body, _ctype = http_get(url, timeout=30, user_agent=BROWSER_UA)
    except Exception:  # noqa: BLE001
        return None
    if status != 200 or not body:
        return None
    # ar5iv returns a short notice page or redirects when HTML conversion isn't available
    text = _html_to_text(body)
    if len(text) < 500:
        return None
    return text


def _download_bytes(url: str, timeout: int = 45, max_bytes: int = MAX_PDF_BYTES) -> tuple[int, bytes]:
    req = urllib.request.Request(url, headers={"User-Agent": BROWSER_UA})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return int(resp.status), resp.read(max_bytes)
    except urllib.error.HTTPError as exc:
        return int(exc.code), b""


def _parse_pdf_bytes(pdf_bytes: bytes) -> str:
    if not pdf_bytes or not pdf_bytes.startswith(b"%PDF"):
        return ""
    # 1. Try pypdf if installed
    try:
        from pypdf import PdfReader  # type: ignore[import-not-found]

        reader = PdfReader(io.BytesIO(pdf_bytes))
        pages = [(page.extract_text() or "").strip() for page in reader.pages]
        text = "\n\n".join(p for p in pages if p)
        if text.strip():
            return text
    except Exception:  # noqa: BLE001
        pass

    # 2. Fallback to system `pdftotext` (poppler-utils)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as fh:
            fh.write(pdf_bytes)
            tmp_path = Path(fh.name)
        proc = subprocess.run(
            ["pdftotext", "-layout", str(tmp_path), "-"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except Exception:  # noqa: BLE001
        pass
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
    return ""


def _fetch_arxiv_pdf(arxiv_id: str) -> str | None:
    url = ARXIV_PDF_URL.format(arxiv_id=arxiv_id)
    try:
        status, data = _download_bytes(url)
    except Exception:  # noqa: BLE001
        return None
    if status != 200 or not data:
        return None
    text = _parse_pdf_bytes(data)
    return text if text.strip() else None


def _select_excerpts(text: str, query: str, limit: int = FETCH_ARXIV_MAX_CHARS) -> str:
    """Return passages matching `query` terms (with surrounding context), or the paper opening if no query."""
    query = (query or "").strip()
    if not query:
        return text[:limit]
    terms = [t.lower() for t in re.findall(r"[A-Za-z0-9_]+", query) if len(t) >= 2]
    if not terms:
        return text[:limit]

    paragraphs = [p.strip() for p in re.split(r"\n{1,}", text) if p.strip()]
    scored: list[tuple[int, int]] = []
    for idx, para in enumerate(paragraphs):
        low = para.lower()
        score = sum(2 if term in low else 0 for term in terms)
        if query.lower() in low:
            score += 6
        if score > 0:
            scored.append((score, idx))
    if not scored:
        return f"(No exact matches for {query!r}; showing opening of paper)\n\n" + text[:limit]

    scored.sort(key=lambda x: (-x[0], x[1]))
    chosen_windows: list[tuple[int, int]] = []
    used_indices: set[int] = set()
    for _score, idx in scored[:8]:
        lo = max(0, idx - 1)
        hi = min(len(paragraphs), idx + 3)
        if any(i in used_indices for i in range(lo, hi)):
            continue
        used_indices.update(range(lo, hi))
        chosen_windows.append((lo, hi))

    chosen_windows.sort()
    out_parts: list[str] = []
    used_chars = 0
    for lo, hi in chosen_windows:
        snippet = "\n".join(paragraphs[lo:hi])
        if used_chars + len(snippet) + 10 > limit:
            remaining = limit - used_chars - 10
            if remaining > 200:
                out_parts.append(snippet[:remaining])
            break
        out_parts.append(snippet)
        used_chars += len(snippet) + 10
    return "\n\n---\n\n".join(out_parts)


def run_fetch_arxiv(ctx, args: dict) -> str:
    raw_id = str(args.get("arxiv_id", "") or args.get("id", "")).strip()
    arxiv_id = _normalize_arxiv_id(raw_id)
    if not arxiv_id:
        return "ERROR: fetch_arxiv requires a valid 'arxiv_id' (e.g. '2202.13415' or '2106.00170')."
    query = str(args.get("query", "")).strip()

    source = "ar5iv-html"
    text = _fetch_ar5iv_html(arxiv_id)
    if not text:
        source = "arxiv-pdf"
        text = _fetch_arxiv_pdf(arxiv_id)
    if not text:
        return f"ERROR: could not retrieve HTML or parse PDF for arXiv:{arxiv_id}."

    header = f"arXiv:{arxiv_id} (source={source}, total_chars={len(text)})\n"
    if query:
        header += f"Matched excerpts for query {query!r}:\n\n"
    else:
        header += "Paper opening:\n\n"
    body = _select_excerpts(text, query, limit=max(1000, MAX_TOOL_OUTPUT_CHARS - len(header)))
    return header + body
