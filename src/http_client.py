"""Minimal zero-dependency HTTP helper (works identically with or without requests)."""
from dataclasses import dataclass
from typing import Any
import json
import urllib.error
import urllib.parse
import urllib.request


@dataclass
class HttpResponse:
    status_code: int
    content: bytes
    text: str

    def json(self) -> Any:
        return json.loads(self.text)

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise urllib.error.HTTPError(
                url="",
                code=self.status_code,
                msg=f"HTTP {self.status_code}: {self.text[:200]}",
                hdrs=None,
                fp=None,
            )


def _request(method: str, url: str, params: dict | None = None, headers: dict | None = None, timeout: int = 30) -> HttpResponse:
    if params:
        sep = "&" if "?" in url else "?"
        url = f"{url}{sep}{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(url, method=method, headers=headers or {"User-Agent": "PunjabForecastResearch/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
            text = raw.decode("utf-8", errors="replace") if method != "HEAD" else ""
            return HttpResponse(status_code=int(resp.status), content=raw, text=text)
    except urllib.error.HTTPError as err:
        raw = err.read() if err.fp is not None else b""
        text = raw.decode("utf-8", errors="replace")
        return HttpResponse(status_code=int(err.code), content=raw, text=text)


def get(url: str, params: dict | None = None, headers: dict | None = None, timeout: int = 30) -> HttpResponse:
    return _request("GET", url, params=params, headers=headers, timeout=timeout)


def head(url: str, params: dict | None = None, headers: dict | None = None, timeout: int = 15) -> HttpResponse:
    return _request("HEAD", url, params=params, headers=headers, timeout=timeout)
