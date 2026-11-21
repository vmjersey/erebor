"""http: execute a config-defined tool ([tools.<name>] type = "http")."""
from __future__ import annotations

import urllib.parse

from ..config import ToolConfig
from ._http import as_text, http_get


def run_http(tc: ToolConfig, args: dict) -> str:
    if tc.method != "GET":
        return f"ERROR: http tool '{tc.name}' only supports GET (got {tc.method})."
    if not tc.url:
        return f"ERROR: http tool '{tc.name}' has no url configured."
    url = tc.url
    headers = dict(tc.headers or {})
    for p in tc.params:
        val = args.get(p.name, p.default)
        if val is None:
            if p.required:
                return f"ERROR: missing required parameter '{p.name}' for tool '{tc.name}'."
            continue
        if p.kind == "path":
            placeholder = f"{{{p.name}}}"
            if placeholder in url:
                url = url.replace(placeholder, urllib.parse.quote(str(val), safe=""))
        elif p.kind == "header":
            headers[str(p.name)] = str(val)
        else:
            sep = "&" if "?" in url else "?"
            url += f"{sep}{urllib.parse.quote(str(p.name))}={urllib.parse.quote(str(val))}"
    status, body, ctype = http_get(url, headers=headers)
    if status >= 400:
        return f"ERROR: {tc.name} returned HTTP {status}: {body[:2000]}"
    return as_text(status, body, ctype)