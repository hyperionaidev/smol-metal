#!/usr/bin/env python3
"""Zero-API-key Web Search (DuckDuckGo) & Webpage Reader MCP server (Streamable HTTP)."""

import ipaddress
import re
import socket
from urllib.parse import urlparse

import httpx
import uvicorn
from bs4 import BeautifulSoup
from ddgs import DDGS
from mcp.server.mcpserver import MCPServer
from mcp.server.transport_security import TransportSecuritySettings

mcp = MCPServer("web-browse")

_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)


def _validate_public_url(url: str) -> str:
    url = url.strip()
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("URL must start with http:// or https://")
    host = parsed.hostname.lower()
    if host in ("localhost", "127.0.0.1", "::1") or host.endswith(".local"):
        raise ValueError("Private/local URLs are not allowed")
    try:
        infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80))
    except socket.gaierror as exc:
        raise ValueError(f"Could not resolve host {host}: {exc}") from exc
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            raise ValueError(f"Blocked non-public address for {host}")
    return url


@mcp.tool()
def search_web(query: str, max_results: int = 5) -> str:
    """Search the public web using DuckDuckGo and return titles, URLs, and snippets.
    Use this when you need up-to-date facts, papers, documentation, or news.
    """
    query = query.strip()
    if not query:
        return "error: empty search query"
    limit = max(1, min(int(max_results), 10))
    try:
        results = DDGS(timeout=15).text(query, max_results=limit)
        if not results:
            return f"No results found for: {query}"
        lines = [f"Search results for: {query}\n"]
        for i, item in enumerate(results, 1):
            title = (item.get("title") or "").strip()
            href = (item.get("href") or item.get("url") or "").strip()
            body = re.sub(r"\s+", " ", (item.get("body") or item.get("snippet") or "")).strip()
            lines.append(f"[{i}] {title}\nURL: {href}\n{body}\n")
        return "\n".join(lines).strip()
    except Exception as exc:
        return f"search_error: {type(exc).__name__}: {exc}"


@mcp.tool()
def fetch_url(url: str, max_chars: int = 12000) -> str:
    """Fetch a public webpage (HTML, Markdown, JSON, or plain text) and extract clean readable text.
    Use this after search_web or when the user provides a URL to read.
    """
    max_chars = max(500, min(int(max_chars), 24000))
    try:
        safe_url = _validate_public_url(url)
    except ValueError as exc:
        return f"error: {exc}"

    try:
        with httpx.Client(
            follow_redirects=True,
            timeout=20.0,
            headers={"User-Agent": _USER_AGENT, "Accept": "text/html,application/xhtml+xml,text/plain,application/json;q=0.9,*/*;q=0.5"},
        ) as client:
            resp = client.get(safe_url)
            resp.raise_for_status()
            ctype = (resp.headers.get("content-type") or "").lower()
            raw_text = resp.text

        if "html" in ctype or "<html" in raw_text[:1024].lower():
            soup = BeautifulSoup(raw_text, "lxml")
            title = soup.title.string.strip() if soup.title and soup.title.string else ""
            for tag in soup(["script", "style", "noscript", "svg", "nav", "footer", "aside", "iframe"]):
                tag.decompose()
            main = soup.find("main") or soup.find("article") or soup.body or soup
            text = main.get_text("\n", strip=True)
            text = re.sub(r"\n{3,}", "\n\n", text)
            header = f"Title: {title}\nURL: {resp.url}\n\n" if title else f"URL: {resp.url}\n\n"
            combined = header + text
        else:
            combined = f"URL: {resp.url}\nContent-Type: {ctype}\n\n{raw_text}"

        if len(combined) > max_chars:
            combined = combined[:max_chars] + "\n\n...[truncated]"
        return combined
    except Exception as exc:
        return f"fetch_error: {type(exc).__name__}: {exc}"


if __name__ == "__main__":
    app = mcp.streamable_http_app(
        streamable_http_path="/mcp",
        stateless_http=True,
        transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
        host="0.0.0.0",
    )
    uvicorn.run(app, host="0.0.0.0", port=8096)
