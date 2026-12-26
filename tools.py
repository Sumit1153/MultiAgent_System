"""Tools used by the agents: web search and page scraping."""
import ipaddress
import socket
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup
from ddgs import DDGS
from langchain.tools import tool

from config import MAX_PAGE_CHARS, MAX_SEARCH_RESULTS

MAX_PAGE_BYTES = 2_000_000
MAX_REDIRECTS = 5


def shorten(title: str, limit: int = 100) -> str:
    """Search engines sometimes glue several headlines into one long title."""
    return title if len(title) <= limit else title[:limit].rstrip() + "..."


def is_ad(url: str) -> bool:
    """True for sponsored links, which must not be cited as research sources."""
    return any(mark in url for mark in ("bing.com/aclick", "duckduckgo.com/y.js", "googleadservices.com"))


def search(query: str) -> list[dict]:
    """Return search results as dicts with title, url and snippet."""
    with DDGS() as ddgs:
        results = ddgs.text(query, max_results=MAX_SEARCH_RESULTS)
        return [
            {"title": shorten(r.get("title", "")), "url": r["href"], "snippet": r.get("body", "")}
            for r in results
            if r.get("href") and not is_ad(r["href"])
        ]


def check_public_url(url: str) -> None:
    """Raise ValueError unless url is http(s) and resolves only to public addresses.

    The URL comes from a language model and from web results, so it must not be
    able to reach services on this machine or the local network.
    """
    parts = urlparse(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError("only http and https URLs are allowed")
    for info in socket.getaddrinfo(parts.hostname, None):
        if not ipaddress.ip_address(info[4][0]).is_global:
            raise ValueError("URL points to a private or local address")


def fetch_page_text(url: str) -> str:
    """Download a page and return its readable text. Raises on failure."""
    for _ in range(MAX_REDIRECTS + 1):
        check_public_url(url)
        with requests.get(
            url,
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=15,
            stream=True,
            allow_redirects=False,
        ) as response:
            if response.is_redirect:
                url = urljoin(url, response.headers["Location"])
                continue
            response.raise_for_status()
            content_type = response.headers.get("Content-Type", "")
            if content_type and not content_type.startswith(("text/", "application/xhtml")):
                raise ValueError(f"not a text page ({content_type})")
            body = b""
            for chunk in response.iter_content(65536):
                body += chunk
                if len(body) >= MAX_PAGE_BYTES:
                    break
        soup = BeautifulSoup(body, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
            tag.decompose()
        text = soup.get_text(separator=" ", strip=True)
        if not text:
            raise ValueError("page has no readable text")
        return text[:MAX_PAGE_CHARS]
    raise ValueError("too many redirects")


@tool(response_format="content_and_artifact")
def web_search(query: str):
    """Search the web and return title, URL and snippet for each result."""
    try:
        results = search(query)
    except Exception as e:
        return f"Search error: {e}", []
    if not results:
        return "No search results found.", []
    text = "\n".join(
        f"Title: {r['title']}\nURL: {r['url']}\nSnippet: {r['snippet']}\n" for r in results
    )
    return text, results


@tool(response_format="content_and_artifact")
def scrape_url(url: str):
    """Scrape a URL and return its text content."""
    try:
        text = fetch_page_text(url)
    except Exception as e:
        return f"Scraping error: {e}", {"url": url, "text": "", "error": str(e)}
    return text, {"url": url, "text": text, "error": ""}
