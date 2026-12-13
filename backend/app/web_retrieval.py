"""Small, opt-in web retrieval for chat grounding.

Google's public search page is tried first, with DuckDuckGo as a fallback. Unstructured extracts page
content when installed; BeautifulSoup is the lightweight fallback. Polars normalizes
the bounded result set and removes duplicate URLs when available.
"""
import asyncio
import logging
import re
from urllib.parse import parse_qs, urlparse

import httpx
from bs4 import BeautifulSoup

from .embeddings import rerank, reranker_enabled

log = logging.getLogger("rag.web")
GOOGLE_SEARCH_URL = "https://www.google.com/search"
DUCKDUCKGO_SEARCH_URL = "https://html.duckduckgo.com/html/"
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; AskMyData/1.0)"}
MAX_PAGES = 4
MAX_PAGE_BYTES = 1_500_000
MAX_RELEVANT_CHARS = 1800
MAX_RELEVANT_BLOCKS = 3

_STOPWORDS = {
    "about", "after", "again", "against", "also", "and", "are", "because", "been", "before", "being", "between",
    "but", "can", "could", "did", "does", "doing", "down", "during", "each", "from", "further", "had", "has",
    "have", "having", "here", "how", "into", "its", "itself", "just", "more", "most", "other", "our", "out",
    "over", "same", "should", "some", "such", "than", "that", "the", "their", "them", "then", "there", "these",
    "they", "this", "those", "through", "under", "until", "very", "was", "were", "what", "when", "where", "which",
    "while", "who", "whom", "why", "will", "with", "would", "your", "you", "for", "not", "only", "please",
    "tell", "give", "show", "find", "search", "information", "about", "does", "what's", "whats", "whats",
}


def _terms(text: str) -> set[str]:
    """Words used for a conservative relevance gate, including non-English Unicode words."""
    return {word.casefold() for word in re.findall(r"[^\W_]+", text or "", flags=re.UNICODE)
            if len(word) > 1 and word.casefold() not in _STOPWORDS}


def _match_score(question: str, text: str) -> float:
    query_terms = _terms(question)
    if not query_terms:
        return 0.0
    matched = len(query_terms & _terms(text))
    minimum = 1 if len(query_terms) <= 2 else 2
    coverage = matched / len(query_terms)
    if matched < minimum or coverage < 0.24:
        return 0.0
    normalized_question = " ".join(re.findall(r"[^\W_]+", question.casefold(), flags=re.UNICODE))
    normalized_text = " ".join(re.findall(r"[^\W_]+", text.casefold(), flags=re.UNICODE))
    phrase_bonus = 0.2 if normalized_question and normalized_question in normalized_text else 0.0
    return coverage + phrase_bonus


def _relevant_excerpt(question: str, text: str) -> tuple[str, float]:
    """Keep only short sentence windows that match the question's important words."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text or "") if len(s.strip()) >= 25]
    windows: list[str] = []
    i = 0
    while i < len(sentences):
        block = sentences[i]
        while i + 1 < len(sentences) and len(block) < 500 and len(block) + len(sentences[i + 1]) <= 700:
            i += 1
            block += " " + sentences[i]
        windows.append(block[:700])
        i += 1
    ranked = [(score, block) for block in windows if (score := _match_score(question, block)) > 0]
    ranked.sort(key=lambda item: item[0], reverse=True)
    if not ranked:
        return "", 0.0
    selected, used = [], 0
    for _, block in ranked[:MAX_RELEVANT_BLOCKS]:
        if used + len(block) > MAX_RELEVANT_CHARS:
            continue
        selected.append(block)
        used += len(block)
    return "\n".join(selected), ranked[0][0]


def _result_url(href: str) -> str | None:
    parsed = urlparse(href)
    if parsed.hostname and parsed.hostname.lower() in {"www.google.com", "google.com"} and parsed.path == "/url":
        href = parse_qs(parsed.query).get("q", [""])[0]
        parsed = urlparse(href)
    if parsed.hostname and parsed.hostname.endswith("duckduckgo.com"):
        href = parse_qs(parsed.query).get("uddg", [""])[0]
    p = urlparse(href)
    if p.scheme not in ("http", "https") or not p.hostname:
        return None
    if p.hostname.lower() in {"localhost", "127.0.0.1", "::1"}:
        return None
    return href


def _parse_results(html: str, engine: str) -> list[dict]:
    soup = BeautifulSoup(html, "html.parser")
    candidates = []
    if engine == "google":
        for item in soup.select("div.MjjYud"):
            a = item.select_one("a[href]")
            heading = item.select_one("h3")
            if not a or not heading:
                continue
            url = _result_url(a.get("href", ""))
            if url:
                snippet = item.select_one(".VwiC3b")
                candidates.append({"title": heading.get_text(" ", strip=True)[:300], "url": url,
                                   "snippet": snippet.get_text(" ", strip=True) if snippet else ""})
    else:
        for item in soup.select(".result"):
            a = item.select_one("a.result__a")
            if not a:
                continue
            url = _result_url(a.get("href", ""))
            if url:
                snippet = item.select_one(".result__snippet")
                candidates.append({"title": a.get_text(" ", strip=True)[:300], "url": url,
                                   "snippet": snippet.get_text(" ", strip=True) if snippet else ""})
    return _normalize(candidates)


def _elements_text(html: str) -> str:
    try:
        from unstructured.partition.html import partition_html
        parts = partition_html(text=html)
        text = "\n".join(str(x).strip() for x in parts if str(x).strip())
        if text:
            return text
    except ImportError:
        pass
    except Exception:
        log.debug("Unstructured HTML extraction failed; using BeautifulSoup", exc_info=True)
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(("script", "style", "noscript", "svg", "nav", "footer", "header", "aside", "form")):
        tag.decompose()
    content = soup.select_one("article") or soup.select_one("main") or soup.body or soup
    return content.get_text("\n", strip=True)


def _page_image(html: str, page_url: str) -> str | None:
    """Pick a representative image advertised by a fetched page."""
    soup = BeautifulSoup(html, "html.parser")
    image = None
    for selector, attr in (("meta[property='og:image']", "content"),
                           ("meta[name='twitter:image']", "content"),
                           ("meta[property='og:image:secure_url']", "content"),
                           ("img[src]", "src")):
        tag = soup.select_one(selector)
        if tag and tag.get(attr):
            image = tag[attr].strip()
            if image:
                break
    if not image:
        return None
    from urllib.parse import urljoin
    image = urljoin(page_url, image)
    parsed = urlparse(image)
    return image if parsed.scheme in ("http", "https") and parsed.hostname else None


def _normalize(rows: list[dict]) -> list[dict]:
    try:
        import polars as pl
        frame = pl.DataFrame(rows).unique(subset=["url"], keep="first", maintain_order=True)
        rows = frame.to_dicts()
    except ImportError:
        seen, unique = set(), []
        for row in rows:
            if row["url"] not in seen:
                seen.add(row["url"])
                unique.append(row)
        rows = unique
    except Exception:
        log.debug("Polars result normalization failed; using Python fallback", exc_info=True)
    return rows[:MAX_PAGES]


async def search(question: str) -> list[dict]:
    """Search and fetch a small number of public pages. Never raises into chat."""
    timeout = httpx.Timeout(12.0, connect=5.0)
    limits = httpx.Limits(max_connections=6, max_keepalive_connections=3)
    try:
        async with httpx.AsyncClient(timeout=timeout, limits=limits, follow_redirects=True,
                                    headers=HEADERS) as client:
            candidates = []
            for engine, search_url in (("google", GOOGLE_SEARCH_URL), ("duckduckgo", DUCKDUCKGO_SEARCH_URL)):
                try:
                    response = await client.get(search_url, params={"q": question})
                    response.raise_for_status()
                    candidates = _parse_results(response.text, engine)
                    if candidates:
                        break
                except Exception as exc:
                    log.info("%s web search unavailable: %s", engine, exc)
            if not candidates:
                return []

            async def fetch(row):
                try:
                    r = await client.get(row["url"], headers={"Accept": "text/html"})
                    r.raise_for_status()
                    ctype = r.headers.get("content-type", "").lower()
                    if "html" not in ctype:
                        return None
                    html = r.content[:MAX_PAGE_BYTES].decode(r.encoding or "utf-8", errors="replace")
                    image_url = _page_image(html, str(r.url))
                    text = await asyncio.to_thread(_elements_text, html)
                    text = "\n".join(line.strip() for line in text.splitlines() if line.strip())[:12000]
                    excerpt, relevance = _relevant_excerpt(question, text)
                    # If page extraction is blocked, a directly relevant search snippet is still useful.
                    if not excerpt:
                        excerpt, relevance = _relevant_excerpt(question, row["snippet"])
                    if not excerpt:
                        return None
                    return {**row, "image_url": image_url, "text": excerpt, "relevance": relevance}
                except Exception as exc:
                    log.debug("Could not fetch web result %s: %s", row["url"], exc)
                    excerpt, relevance = _relevant_excerpt(question, row["snippet"])
                    return {**row, "text": excerpt, "relevance": relevance} if excerpt else None

            results = [r for r in await asyncio.gather(*(fetch(row) for row in candidates)) if r and r.get("text")]
            if results and reranker_enabled():
                try:
                    scores = await rerank(question, [f"{r['title']}\n{r['text']}" for r in results])
                    if len(scores) == len(results):
                        for row, score in zip(results, scores):
                            row["rerank_score"] = score
                        results.sort(key=lambda r: r["rerank_score"], reverse=True)
                except Exception:
                    log.exception("FlashRank web re-ranking failed; keeping search-engine order")
            if results:
                # Do not show weak tail results just because the search engine returned them.
                best = max(r.get("relevance", 0.0) for r in results)
                results = [r for r in results if r.get("relevance", 0.0) >= max(0.24, best - 0.35)]
            return results[:3]
    except Exception as exc:
        log.info("Web search unavailable: %s", exc)
        return []
