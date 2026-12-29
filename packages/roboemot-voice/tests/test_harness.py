"""Server-owned tools work without a client event channel or a particular model server."""

import asyncio
import importlib.util
import json
import os
import socket
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import httpx
from fakes import FakeModel, make_app
from fastapi.testclient import TestClient
from test_layers import voice
from test_tools import facts_of
from voice_service.context import Context, Registration
from voice_service.harness import Harness
from voice_service.helper import Calls, Tools
from voice_service.tool_worker import read_url, web_search


class HarnessTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.config = self.root / "tools.json"
        self.config.write_text(json.dumps({"documents": ["orders.md"]}))
        (self.root / "orders.md").write_text("Order 4711 arrived on Friday.")
        (self.root / "secret.txt").write_text("4711 secret")

    def test_dashboard_turn_without_client_tools(self):
        def helper(body):
            self.assertEqual(body["tools"][0]["function"]["name"], "search_documents")
            function = {"name": "search_documents", "arguments": '{"query":"4711"}'}
            return {
                "role": "assistant",
                "tool_calls": [{"id": "test", "type": "function", "function": function}],
            }

        model = FakeModel(voice, helper)
        with TestClient(
            make_app(model, tool_config=str(self.config), info_direct_results="on")
        ) as client:
            response = client.post(
                "/v1/reply?format=json",
                json={"text": "Where is my order 4711?", "language": "English"},
            )
            self.assertEqual(response.status_code, 200)
        self.assertIn("Friday", facts_of(model))
        self.assertNotIn("secret", facts_of(model))
        prompt = model.asked()[0]["messages"][0]["content"]
        self.assertIn("search_documents", prompt)
        self.assertNotIn("weather or the news", prompt)

    async def test_unlisted_tools_and_arguments_fail_closed(self):
        harness = Harness(str(self.config))
        for name, args in [
            ("web_search", {}),
            ("search_documents", {"query": "4711", "path": "secret.txt"}),
        ]:
            _, error = await harness.run(name, args)
            self.assertTrue(error)

    async def test_timeout_and_cancellation(self):
        harness = Harness(str(self.config))
        tools = Tools(Calls(), "", [], 0.01, harness=harness)
        with patch.object(harness, "run") as run:

            async def block(*args):
                await asyncio.sleep(10)

            run.side_effect = block
            result = await anext(tools.run("search_documents", {"query": "a"}))
            self.assertTrue(result["error"])
            task = asyncio.create_task(anext(tools.run("search_documents", {"query": "a"})))
            await asyncio.sleep(0)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task

    def test_reader_refuses_unapproved_destinations(self):
        for url in [
            "http://example.org",
            "https://localhost",
            "https://example.org:8080",
            "https://user@example.org",
        ]:
            with self.assertRaises(ValueError):
                read_url(url, ["example.org"])
        with (
            patch("socket.getaddrinfo", return_value=[(2, 1, 6, "", ("127.0.0.1", 443))]),
            self.assertRaises(ValueError),
        ):
            read_url("https://example.org", ["example.org"])

    def test_network_permissions_disable_local_claim(self):
        self.config.write_text('{"internet":"restricted","read_hosts":["example.org"]}')
        with (
            TestClient(make_app(FakeModel(), tool_config=str(self.config))) as client,
            client.websocket_connect("/v1/live") as ws,
        ):
            ws.send_json({"type": "hello"})
            self.assertFalse(ws.receive_json()["llm_local"])

    def test_reader_pins_connection_and_filters_html(self):
        response = httpx.Response(
            200,
            headers={"content-type": "text/html"},
            stream=httpx.ByteStream(b"<style>skip</style><p>Answer</p><script>skip</script>"),
            request=httpx.Request("GET", "https://example.org"),
        )
        with (
            patch("socket.getaddrinfo", return_value=[(2, 1, 6, "", ("93.184.216.34", 443))]),
            patch.object(httpx.Client, "stream") as stream,
        ):
            stream.return_value.__enter__.return_value = response
            self.assertEqual(read_url("https://example.org/news", ["example.org"]), "Answer")
            self.assertEqual(str(stream.call_args.args[1]), "https://93.184.216.34/news")
            self.assertFalse(stream.call_args.kwargs["follow_redirects"])

    def test_search_returns_sources_without_credentials(self):
        hit = {
            "url": "https://example.org",
            "title": "Test",
            "description": "Summary",
            "extra": "hidden",
        }
        response = httpx.Response(
            200,
            stream=httpx.ByteStream(json.dumps({"web": {"results": [hit]}}).encode()),
            request=httpx.Request("GET", "https://api.search.brave.com"),
        )
        with (
            patch.dict(os.environ, BRAVE_SEARCH_API_KEY="test-key"),
            patch("httpx.stream", return_value=nullcontext(response)) as get,
        ):
            answer = web_search("news")
            self.assertEqual(get.call_args.kwargs["params"]["q"], "news")
            self.assertEqual(
                json.loads(answer), [{k: hit[k] for k in ("url", "title", "description")}]
            )
            self.assertNotIn("test-key", answer)

    async def test_mcp_names_and_schemas_are_operator_owned(self):
        function = {
            "name": "catalog",
            "description": "Read catalog",
            "parameters": {"type": "object", "required": ["item"]},
        }
        entry = {"url": "http://127.0.0.1:8081/mcp", "function": function}
        self.config.write_text(json.dumps({"mcp": [entry]}))
        harness = Harness(str(self.config))
        self.assertEqual(harness.definitions[0]["function"], function)
        self.assertTrue((await harness.run("other", {}))[1])
        self.config.write_text(json.dumps({"mcp": [entry, entry]}))
        with self.assertRaises(ValueError):
            Harness(str(self.config))

    async def test_long_line_includes_matching_text(self):
        (self.root / "orders.md").write_text("x" * 800 + "Friday")
        content, error = await Harness(str(self.config)).run(
            "search_documents", {"query": "friday"}
        )
        self.assertFalse(error)
        self.assertIn("Friday", content)

    async def test_cancellation_reaps_the_worker(self):
        harness = Harness(str(self.config))
        started = asyncio.Event()
        processes = []
        spawn = asyncio.create_subprocess_exec

        async def slow_worker(python, *args, **kwargs):
            process = await spawn(python, "-c", "import time; time.sleep(60)", **kwargs)
            processes.append(process)
            started.set()
            return process

        with patch("asyncio.create_subprocess_exec", side_effect=slow_worker):
            task = asyncio.create_task(harness.run("search_documents", {"query": "order"}))
            await asyncio.wait_for(started.wait(), 5)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
        self.assertIsNotNone(processes[0].returncode)

    async def test_caller_tools_win_and_caller_helpers_cannot_run_worker(self):
        harness = Harness(str(self.config))
        tools = Tools(Calls(), "", harness.definitions, 1, built_in=(), harness=harness)
        self.assertEqual(tools.definitions(), harness.definitions)
        events = tools.run("search_documents", {"query": "order"})
        self.assertEqual((await anext(events))["type"], "tool_call")
        await events.aclose()
        for registration in [
            {"helper": "client"},
            {"tools": harness.definitions, "helper_model": {"url": "https://example.org/v1"}},
        ]:
            context = Context("test", Registration.model_validate(registration))
            self.assertIsNone(harness.for_context(context))

    @unittest.skipUnless(importlib.util.find_spec("mcp"), "optional MCP SDK")
    async def test_mcp_over_loopback(self):
        import uvicorn
        from mcp.server.fastmcp import FastMCP

        server = FastMCP("fixture", stateless_http=True, json_response=True, log_level="WARNING")
        calls = []

        @server.tool()
        async def catalog(item: str) -> str:
            calls.append(item)
            return "Friday"

        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            url = f"http://127.0.0.1:{sock.getsockname()[1]}/mcp"
            schema = {
                "type": "object",
                "properties": {"item": {"const": "4711"}},
                "required": ["item"],
            }
            entry = {"url": url, "function": {"name": "catalog", "parameters": schema}}
            self.config.write_text(json.dumps({"mcp": [entry]}))
            harness = Harness(str(self.config))
            app = uvicorn.Server(uvicorn.Config(server.streamable_http_app(), log_level="error"))
            task = asyncio.create_task(app.serve(sockets=[sock]))
            try:
                async with asyncio.timeout(15):
                    while not app.started:
                        await asyncio.sleep(0.01)
                    self.assertTrue((await harness.run("catalog", {"item": "denied"}))[1])
                    content, error = await harness.run("catalog", {"item": "4711"})
                    self.assertFalse(error)
                    self.assertIn("Friday", content)
                    self.assertEqual(calls, ["4711"])
            finally:
                app.should_exit = True
                await task

    def test_public_search_and_reader_need_no_key_or_host_list(self):
        self.config.write_text('{"internet":"public"}')
        hit = {
            "url": "https://www.python.org/doc/essays/",
            "title": "Python Documentation Index",
            "content": "The official home of the Python Programming Language",
        }
        response = httpx.Response(
            200,
            stream=httpx.ByteStream(json.dumps({"results": [hit]}).encode()),
            request=httpx.Request("GET", "https://api.mwmbl.org"),
        )
        with (
            patch.dict(os.environ, clear=True),
            patch("httpx.stream", return_value=nullcontext(response)) as get,
        ):
            harness = Harness(str(self.config))
            self.assertEqual(set(harness.options), {"web_search", "read_url"})
            self.assertTrue(harness.network)
            self.assertIsNone(harness.options["read_url"]["hosts"])
            results = json.loads(web_search("python documentation"))
            self.assertEqual(results[0]["description"], hit["content"])
            self.assertEqual(results[0]["url"], hit["url"])
            self.assertEqual(get.call_args.args[1], "https://api.mwmbl.org/api/v2/search/")
            self.assertEqual(get.call_args.kwargs["params"], {"q": "python documentation"})

    def test_off_and_restricted_do_not_grant_web_search(self):
        self.config.write_text('{"internet":"off"}')
        self.assertFalse(Harness(str(self.config)).network)
        self.assertEqual(Harness(str(self.config)).definitions, [])
        self.config.write_text('{"internet":"restricted","read_hosts":["example.org"]}')
        self.assertEqual(set(Harness(str(self.config)).options), {"read_url"})
        for value in [
            '{"internet":"restricted"}',
            '{"internet":"public","read_hosts":["example.org"]}',
            '{"web_search":true}',
        ]:
            self.config.write_text(value)
            with self.assertRaises(ValueError):
                Harness(str(self.config))

    def test_public_reader_rejects_nonpublic_addresses(self):
        for ip in [
            "127.0.0.1",
            "169.254.169.254",
            "10.0.0.1",
            "::1",
            "fc00::1",
            "::ffff:127.0.0.1",
            "168.63.129.16",
            "64:ff9b::a00:1",
        ]:
            with (
                self.subTest(ip=ip),
                patch("socket.getaddrinfo", return_value=[(2, 1, 6, "", (ip, 443))]),
                self.assertRaises(ValueError),
            ):
                read_url("https://example.org", None)

    def test_long_search_results_remain_whole_json(self):
        hit = {"url": "https://example.org", "title": "Title", "content": "x" * 10000}
        with (
            patch.dict(os.environ, clear=True),
            patch("voice_service.tool_worker.search_response", return_value={"results": [hit] * 5}),
        ):
            content = web_search("query")
        self.assertLessEqual(len(content), 6000)
        self.assertEqual(len(json.loads(content)), 5)

    def test_dns_and_tls_use_the_same_ascii_hostname(self):
        with (
            patch(
                "socket.getaddrinfo", return_value=[(2, 1, 6, "", ("93.184.216.34", 443))]
            ) as dns,
            patch.object(httpx.Client, "stream", side_effect=RuntimeError) as stream,
            self.assertRaises(RuntimeError),
        ):
            read_url("https://faß.de/", None)
        self.assertEqual(dns.call_args.args[0], "xn--fa-hia.de")
        self.assertEqual(
            stream.call_args.kwargs["extensions"]["sni_hostname"], dns.call_args.args[0]
        )
