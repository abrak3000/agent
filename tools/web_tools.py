"""Local HTTP web research sub-loop returning compact sources and optional model synthesis."""

from __future__ import annotations

from dataclasses import dataclass
from html import unescape
from html.parser import HTMLParser
import json
import re
import threading
from typing import Any
from urllib.parse import parse_qs, urlparse

import httpx

from models.base import ModelCancelledError, ModelClientLike

DEFAULT_TIMEOUT_SEC = 15.0
DEFAULT_MAX_RESULTS = 5
DEFAULT_FETCH_TOP_PAGES = 2
MAX_PAGE_CHARS = 4_000
MAX_SUMMARY_CHARS = 5_000

_BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}


@dataclass(frozen=True, slots=True)
class WebSource:
    """Single web search result source."""

    title: str
    url: str
    snippet: str = ""


class _CleanTextParser(HTMLParser):
    """Strip non-content tags and extract clean whitespace-normalized text from HTML."""

    _SKIP_TAGS = frozenset({"script", "style", "noscript", "svg", "nav", "footer", "header"})

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() in self._SKIP_TAGS:
            self._skip_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in self._SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            cleaned = data.strip()
            if cleaned:
                self._chunks.append(cleaned)

    def get_text(self) -> str:
        joined = " ".join(self._chunks)
        return re.sub(r"\s+", " ", joined).strip()


class _DuckDuckGoHtmlParser(HTMLParser):
    """Extract search result links and snippets from DuckDuckGo HTML/Lite responses."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.results: list[WebSource] = []
        self._in_link = False
        self._in_snippet = False
        self._current_url = ""
        self._title_parts: list[str] = []
        self._snippet_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        classes = set((attr_map.get("class") or "").split())

        if tag == "a" and ("result__a" in classes or "result-link" in classes):
            href = attr_map.get("href") or ""
            self._current_url = _normalize_ddg_url(href)
            self._title_parts = []
            self._in_link = True
        elif tag in {"a", "div", "span", "td"} and (
            "result__snippet" in classes or "result-snippet" in classes
        ):
            self._snippet_parts = []
            self._in_snippet = True

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._in_link:
            self._in_link = False
            title = re.sub(r"\s+", " ", "".join(self._title_parts)).strip()
            if title and self._current_url.startswith(("http://", "https://")):
                self.results.append(WebSource(title=title, url=self._current_url))
        elif self._in_snippet and tag in {"a", "div", "span", "td"}:
            self._in_snippet = False
            snippet = re.sub(r"\s+", " ", "".join(self._snippet_parts)).strip()
            if snippet and self.results and not self.results[-1].snippet:
                last = self.results[-1]
                self.results[-1] = WebSource(title=last.title, url=last.url, snippet=snippet)

    def handle_data(self, data: str) -> None:
        if self._in_link:
            self._title_parts.append(data)
        elif self._in_snippet:
            self._snippet_parts.append(data)


def _normalize_ddg_url(raw_href: str) -> str:
    href = unescape(raw_href).strip()
    if href.startswith("//"):
        href = f"https:{href}"
    parsed = urlparse(href)
    if "duckduckgo.com" in parsed.netloc and parsed.path.startswith("/l/"):
        qs = parse_qs(parsed.query)
        uddg = qs.get("uddg")
        if uddg:
            return uddg[0]
    return href


def _search_duckduckgo(
    client: httpx.Client,
    query: str,
    max_results: int,
    stop_event: threading.Event | None,
) -> list[WebSource]:
    endpoints = [
        ("https://html.duckduckgo.com/html/", {"q": query}),
        ("https://lite.duckduckgo.com/lite/", {"q": query}),
    ]
    for url, data in endpoints:
        if stop_event is not None and stop_event.is_set():
            return []
        try:
            resp = client.post(url, data=data)
            if resp.status_code != 200 or not resp.text:
                continue
            parser = _DuckDuckGoHtmlParser()
            parser.feed(resp.text)
            if parser.results:
                return parser.results[:max_results]
        except Exception:  # noqa: BLE001
            continue
    return []


def _search_wikipedia_fallback(
    client: httpx.Client,
    query: str,
    max_results: int,
) -> list[WebSource]:
    try:
        resp = client.get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "list": "search",
                "srsearch": query,
                "srlimit": str(max_results),
                "format": "json",
                "utf8": "1",
            },
        )
        if resp.status_code != 200:
            return []
        payload = resp.json()
        hits = payload.get("query", {}).get("search", [])
        sources: list[WebSource] = []
        for hit in hits[:max_results]:
            title = str(hit.get("title", "")).strip()
            if not title:
                continue
            raw_snippet = re.sub(r"<[^>]+>", "", str(hit.get("snippet", "")))
            slug = title.replace(" ", "_")
            sources.append(
                WebSource(
                    title=title,
                    url=f"https://en.wikipedia.org/wiki/{slug}",
                    snippet=unescape(raw_snippet).strip(),
                )
            )
        return sources
    except Exception:  # noqa: BLE001
        return []


def _fetch_page_excerpt(client: httpx.Client, url: str) -> str:
    try:
        resp = client.get(url)
        if resp.status_code != 200:
            return ""
        content_type = resp.headers.get("content-type", "").lower()
        if "html" not in content_type and "text/plain" not in content_type:
            return ""
        if "text/plain" in content_type:
            return resp.text[:MAX_PAGE_CHARS].strip()
        parser = _CleanTextParser()
        parser.feed(resp.text)
        return parser.get_text()[:MAX_PAGE_CHARS]
    except Exception:  # noqa: BLE001
        return ""


def _synthesize_local_results(
    query: str,
    sources: list[WebSource],
    excerpts: list[tuple[str, str]],
    model_client: ModelClientLike | None,
    stop_event: threading.Event | None,
) -> str | None:
    if model_client is None:
        return None

    blocks: list[str] = [f"Query: {query}\n\nSearch Results:"]
    for idx, src in enumerate(sources, start=1):
        blocks.append(f"[{idx}] {src.title}\nURL: {src.url}\nSnippet: {src.snippet}")
    if excerpts:
        blocks.append("\nFetched Page Excerpts:")
        for url, text in excerpts:
            blocks.append(f"--- {url} ---\n{text}")

    prompt = (
        "Synthesize a concise, factual answer to the user's query using ONLY the "
        "search results and excerpts below. Cite source URLs inline.\n\n"
        + "\n".join(blocks)
    )
    try:
        response = model_client.ask(
            prompt,
            include_thoughts=False,
            temperature=0.2,
            stop_event=stop_event,
        )
        summary = response.answer.strip()
        return summary[:MAX_SUMMARY_CHARS] if summary else None
    except ModelCancelledError:
        raise
    except Exception:  # noqa: BLE001
        return None


def web_search(
    query: str,
    *,
    max_results: int = DEFAULT_MAX_RESULTS,
    fetch_top_pages: int = DEFAULT_FETCH_TOP_PAGES,
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
    model_client: ModelClientLike | None = None,
    stop_event: threading.Event | None = None,
) -> str:
    """Run a local HTTP web research sub-loop and return a JSON response string.

    Args:
        query: Search query string.
        max_results: Maximum search hits to retain.
        fetch_top_pages: Number of top result pages to fetch and clean.
        timeout_sec: HTTP timeout in seconds.
        model_client: Optional active model client used to synthesize retrieved excerpts.
        stop_event: Optional cancellation signal checked between steps and during synthesis.

    Returns:
        JSON string containing ``success``, ``query``, ``backend``, ``summary``
        and/or ``sources``, or ``error``.
    """
    stripped_query = (query or "").strip()
    if not stripped_query:
        return json.dumps(
            {"success": False, "error": "Query string cannot be empty."},
            ensure_ascii=False,
        )

    if stop_event is not None and stop_event.is_set():
        return json.dumps(
            {
                "success": False,
                "query": stripped_query,
                "backend": "local",
                "error": "Search cancelled by stop signal.",
            },
            ensure_ascii=False,
        )

    with httpx.Client(
        timeout=timeout_sec,
        follow_redirects=True,
        headers=_BROWSER_HEADERS,
    ) as client:
        sources = _search_duckduckgo(
            client,
            stripped_query,
            max_results=max_results,
            stop_event=stop_event,
        )
        provider = "duckduckgo"
        if not sources and not (stop_event is not None and stop_event.is_set()):
            sources = _search_wikipedia_fallback(client, stripped_query, max_results=max_results)
            provider = "wikipedia"

        if stop_event is not None and stop_event.is_set():
            return json.dumps(
                {
                    "success": False,
                    "query": stripped_query,
                    "backend": "local",
                    "error": "Search cancelled by stop signal.",
                },
                ensure_ascii=False,
            )

        if not sources:
            return json.dumps(
                {
                    "success": False,
                    "query": stripped_query,
                    "backend": "local",
                    "error": "No search results could be retrieved from local HTTP providers.",
                },
                ensure_ascii=False,
            )

        excerpts: list[tuple[str, str]] = []
        for src in sources[: max(0, fetch_top_pages)]:
            if stop_event is not None and stop_event.is_set():
                return json.dumps(
                    {
                        "success": False,
                        "query": stripped_query,
                        "backend": "local",
                        "error": "Search cancelled by stop signal.",
                    },
                    ensure_ascii=False,
                )
            text = _fetch_page_excerpt(client, src.url)
            if text:
                excerpts.append((src.url, text))

    try:
        summary = _synthesize_local_results(
            stripped_query,
            sources,
            excerpts,
            model_client=model_client,
            stop_event=stop_event,
        )
    except ModelCancelledError:
        return json.dumps(
            {
                "success": False,
                "query": stripped_query,
                "backend": f"local:{provider}",
                "error": "Search cancelled by stop signal.",
            },
            ensure_ascii=False,
        )

    payload: dict[str, Any] = {
        "success": True,
        "query": stripped_query,
        "backend": f"local:{provider}",
        "sources": [
            {"title": s.title, "url": s.url, "snippet": s.snippet}
            for s in sources
        ],
    }
    if summary:
        payload["summary"] = summary
    elif excerpts:
        payload["excerpts"] = [
            {"url": url, "text": text[:1_500]}
            for url, text in excerpts
        ]
    return json.dumps(payload, ensure_ascii=False)