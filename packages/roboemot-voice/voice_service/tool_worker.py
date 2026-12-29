"""Run one permitted call. Configuration and arguments travel separately over stdin."""

import asyncio
import ipaddress
import json
import os
import re
import socket
import sys
from html.parser import HTMLParser
from pathlib import Path

import httpx


class Page(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self.hidden = False

    def handle_starttag(self, tag: str, attrs: list) -> None:
        if tag in {"script", "style"}:
            self.hidden = True

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style"}:
            self.hidden = False

    def handle_data(self, data: str) -> None:
        if not self.hidden:
            self.parts.append(data)


def public_address(address: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    # Transition addresses can embed private IPv4. Azure routes one public IP internally.
    if not address.is_global or address.is_multicast:
        return False
    if isinstance(address, ipaddress.IPv4Address):
        return str(address) != "168.63.129.16"
    return (
        address in ipaddress.IPv6Network("2000::/3")
        and not address.sixtofour
        and not address.teredo
    )


def read_url(url: str, hosts: list[str] | None) -> str:
    target = httpx.URL(url)
    allowed = (
        target.scheme == "https"
        and bool(target.host)
        and (hosts is None or target.host in hosts)
        and not target.userinfo
        and target.port is None
    )
    if not allowed:
        raise ValueError("URL outside the allowed origins")
    # Connect to the checked address, so DNS cannot change it between validation and TLS.
    host = target.raw_host.decode("ascii")
    address = ipaddress.ip_address(socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)[0][4][0])
    if not public_address(address):
        raise ValueError("Non-public address")
    headers = {"Host": target.netloc.decode("ascii"), "Accept-Encoding": "identity"}
    with (
        httpx.Client(trust_env=False, timeout=None) as client,
        client.stream(
            "GET",
            target.copy_with(host=str(address)),
            headers=headers,
            extensions={"sni_hostname": host},
            follow_redirects=False,
        ) as response,
    ):
        response.raise_for_status()
        kind = response.headers.get("content-type", "").split(";")[0].lower()
        if (
            kind not in {"text/html", "text/plain"}
            or response.headers.get("content-encoding", "identity") != "identity"
        ):
            raise ValueError("Unsupported page")
        data = bytearray()
        for block in response.iter_raw(16384):
            data.extend(block)
            if len(data) >= 1048576:
                break
    text = data.decode("utf-8", "replace")
    if kind == "text/plain":
        return text
    page = Page()
    page.feed(text)
    return " ".join(" ".join(page.parts).split())


MAX_OUTPUT = 6000


def search_response(url: str, params: dict, headers: dict) -> dict:
    with httpx.stream(
        "GET", url, params=params, headers=headers, trust_env=False, timeout=None
    ) as response:
        response.raise_for_status()
        if response.headers.get("content-encoding", "identity") != "identity":
            raise ValueError("Unexpected search encoding")
        data = bytearray()
        for block in response.iter_raw(16384):
            data.extend(block)
            if len(data) > 1048576:
                raise ValueError("Search response too large")
        return json.loads(data)


def web_search(query: str) -> str:
    headers = {"Accept-Encoding": "identity"}
    if key := os.getenv("BRAVE_SEARCH_API_KEY"):
        headers["X-Subscription-Token"] = key
        data = search_response(
            "https://api.search.brave.com/res/v1/web/search", {"q": query, "count": 5}, headers
        )
        hits = data.get("web", {}).get("results", [])
    else:
        data = search_response("https://api.mwmbl.org/api/v2/search/", {"q": query}, headers)
        hits = data["results"]
    results: list[dict[str, str]] = []
    for hit in hits[:5]:
        description = hit.get("description") or hit.get("content") or ""
        item = {
            "title": (hit.get("title") or "")[:200],
            "url": hit["url"],
            "description": description[:600],
        }
        if len(json.dumps([*results, item], ensure_ascii=False)) <= MAX_OUTPUT:
            results.append(item)
    return json.dumps(results, ensure_ascii=False)


def search_documents(query: str, paths: list[str]) -> str:
    pattern = re.compile(re.escape(query), re.IGNORECASE)
    hits = []
    for path in map(Path, paths):
        if path.is_symlink() or not path.is_file():
            continue
        with path.open("rb") as file:
            lines = file.read(1048576).decode("utf-8", "replace").splitlines()
        for number, line in enumerate(lines, 1):
            if match := pattern.search(line):
                start = max(0, match.start() - 150)
                hits.append(f"{path.name}:{number}: {line[start : max(start + 500, match.end())]}")
                if len(hits) == 10:
                    return "\n".join(hits)
    return "\n".join(hits) or "No matches."


async def call_mcp(endpoint: str, name: str, arguments: dict) -> str:
    from mcp import ClientSession
    from mcp.client.streamable_http import streamable_http_client

    async with (
        httpx.AsyncClient(trust_env=False, follow_redirects=False, timeout=None) as client,
        streamable_http_client(endpoint, http_client=client) as (reader, writer, _),
        ClientSession(reader, writer) as session,
    ):
        await session.initialize()
        result = await session.call_tool(name, arguments)
        if result.isError:
            raise ValueError("MCP tool failed")
        if result.structuredContent is not None:
            return json.dumps(result.structuredContent, ensure_ascii=False)
        return "\n".join(item.text for item in result.content if item.type == "text")


def run(name: str, arguments: dict, options: dict) -> str:
    if "endpoint" in options:
        from jsonschema import validate

        validate(arguments, options["schema"])
        return asyncio.run(call_mcp(options["endpoint"], name, arguments))
    key = "url" if name == "read_url" else "query"
    value = arguments.get(key)
    if not isinstance(value, str) or set(arguments) != {key}:
        raise ValueError("Invalid tool arguments")
    if not value.strip() or len(value) > 2048:
        raise ValueError("Invalid tool arguments")
    if name == "search_documents":
        return search_documents(value, options["paths"])
    if name == "read_url":
        return read_url(value, options["hosts"])
    if name == "web_search":
        return web_search(value)
    raise ValueError("Unknown tool")


if __name__ == "__main__":
    sys.stdout.buffer.write(run(*json.load(sys.stdin.buffer))[:MAX_OUTPUT].encode())
