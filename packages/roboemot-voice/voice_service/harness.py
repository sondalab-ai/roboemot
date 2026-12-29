"""Optional server tools. Only the operator's configuration grants capabilities."""

import asyncio
import json
import os
import sys
from contextlib import suppress
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, HttpUrl

from . import builtins
from .context import Function


class Endpoint(BaseModel):
    model_config = ConfigDict(extra="forbid")
    url: HttpUrl
    function: Function


class Permissions(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    internet: Literal["off", "public", "restricted"] = "off"
    read_hosts: list[str] = Field(default_factory=list)
    documents: list[str] = Field(default_factory=list)
    mcp: list[Endpoint] = Field(default_factory=list)
    mcp_python: str = sys.executable


class Harness:
    def __init__(self, filename: str):
        path = Path(filename).absolute()
        config = Permissions.model_validate_json(path.read_bytes())
        self.network = config.internet != "off" or bool(config.mcp)
        self.python = config.mcp_python
        self.options: dict[str, dict] = {}
        self.definitions: list[dict] = []
        if bool(config.read_hosts) != (config.internet == "restricted"):
            raise ValueError("Only restricted internet access requires a nonempty read_hosts list")
        if config.internet == "public":
            self.add(
                "web_search",
                "Search the web for current facts and news. Return sources.",
                "query",
                {},
            )
            self.add(
                "read_url",
                "Read a public HTTPS page, including a search result.",
                "url",
                {"hosts": None},
            )
        elif config.internet == "restricted":
            self.add(
                "read_url",
                "Read a public HTTPS page on " + ", ".join(config.read_hosts),
                "url",
                {"hosts": config.read_hosts},
            )
        if config.documents:
            paths = [str(path.parent / file) for file in config.documents]
            self.add(
                "search_documents",
                "Search local documents by keyword or phrase.",
                "query",
                {"paths": paths},
            )
        for endpoint in config.mcp:
            self.add_mcp(endpoint)

    def __bool__(self) -> bool:
        return bool(self.options)

    def add(self, name: str, description: str, key: str, options: dict) -> None:
        self.options[name] = options
        self.definitions.append(
            builtins._function(name, description, {key: {"type": "string"}}, [key])
        )

    def add_mcp(self, endpoint: Endpoint) -> None:
        name = endpoint.function.name
        reserved = {"ask", "web_search", "read_url", "search_documents"} | builtins.names(
            builtins.GROUPS
        )
        if name in reserved or name in self.options:
            raise ValueError(f"Duplicate or reserved tool name: {name}")
        if endpoint.url.username or endpoint.url.password:
            raise ValueError("MCP URLs cannot include credentials")
        self.options[name] = {"endpoint": str(endpoint.url), "schema": endpoint.function.parameters}
        self.definitions.append(
            {"type": "function", "function": endpoint.function.model_dump(exclude_none=True)}
        )

    def for_context(self, context):
        if context.r.helper_model or context.r.helper == "client":
            return None
        return self

    async def run(self, name: str, arguments: dict) -> tuple[str, bool]:
        if name not in self.options or not isinstance(arguments, dict):
            return "Tool or arguments unavailable.", True
        options = self.options[name]
        python = self.python if "endpoint" in options else sys.executable
        env = {k: os.environ[k] for k in ("SYSTEMROOT", "WINDIR") if k in os.environ}
        if name == "web_search" and os.getenv("BRAVE_SEARCH_API_KEY"):
            env["BRAVE_SEARCH_API_KEY"] = os.environ["BRAVE_SEARCH_API_KEY"]
        data = json.dumps([name, arguments, options]).encode()
        try:
            return await self.execute(python, env, data)
        except (OSError, ValueError):
            return "Could not start the tool.", True

    async def execute(self, python: str, env: dict, data: bytes) -> tuple[str, bool]:
        worker = Path(__file__).with_name("tool_worker.py")
        process = await asyncio.create_subprocess_exec(
            python,
            "-I",
            str(worker),
            env=env,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        try:
            output, _ = await process.communicate(data)
            if process.returncode:
                return "The tool could not complete this request.", True
            return output.decode(), False
        finally:
            if process.returncode is None:
                with suppress(ProcessLookupError):
                    process.kill()
                await process.wait()
