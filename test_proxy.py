#!/usr/bin/env python3
"""Self-contained test suite for lms_proxy using unittest and a mock LM Studio server."""

from __future__ import annotations

import asyncio
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

import aiohttp
from aiohttp import web

from lms_proxy import (
    DEFAULT_LOG_DIR,
    DEFAULT_PORT,
    DEFAULT_TARGET,
    LMSProxy,
    parse_args,
    sanitize_filename_prefix,
)


class MockLMStudioServer:
    """In-process mock LM Studio / llama-server upstream HTTP server."""

    def __init__(self) -> None:
        self.received_requests: list[dict] = []
        self.chunk1_received_by_client: asyncio.Event | None = None
        self.runner: web.AppRunner | None = None
        self.base_url: str = ""

    async def start(self) -> None:
        app = web.Application()
        app.router.add_route("*", "/{tail:.*}", self._handle)
        self.runner = web.AppRunner(app, access_log=None)
        await self.runner.setup()
        site = web.TCPSite(self.runner, host="127.0.0.1", port=0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        self.base_url = f"http://127.0.0.1:{port}"

    async def stop(self) -> None:
        if self.runner is not None:
            await self.runner.cleanup()
            self.runner = None

    async def _handle(self, request: web.Request) -> web.StreamResponse:
        raw_body = await request.read()
        parsed_body = None
        if raw_body:
            try:
                parsed_body = json.loads(raw_body.decode("utf-8"))
            except json.JSONDecodeError:
                parsed_body = None

        self.received_requests.append(
            {
                "method": request.method,
                "path": request.path,
                "raw_path": request.raw_path,
                "query_string": request.query_string,
                "headers": dict(request.headers),
                "raw_body": raw_body,
                "json": parsed_body,
            }
        )

        if request.path == "/v1/models" and request.method == "GET":
            payload = {
                "object": "list",
                "data": [
                    {"id": "qwen/qwen2.5-coder-7b:q4_k_m", "object": "model"},
                ],
            }
            return web.json_response(payload)

        if request.path == "/v1/responses" and request.method == "POST":
            payload = {
                "id": "resp_123",
                "object": "response",
                "model": (parsed_body or {}).get("model", "unknown"),
                "output": [
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "Responses API OK"}],
                    }
                ],
                "usage": {"input_tokens": 5, "output_tokens": 3, "total_tokens": 8},
            }
            return web.json_response(payload)

        if request.path == "/v1/chat/completions" and request.method == "POST":
            if parsed_body and parsed_body.get("stream") is True:
                return await self._stream_chat_completions(request, parsed_body)

            payload = {
                "id": "chatcmpl-nonstream-1",
                "object": "chat.completion",
                "created": 1700000000,
                "model": (parsed_body or {}).get("model", "unknown"),
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "Hello from mock LM Studio!",
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 12,
                    "completion_tokens": 6,
                    "total_tokens": 18,
                },
                "stats": {"tokens_per_second": 84.5, "time_to_first_token": 0.12},
                "timings": {
                    "predicted_ms": 71.0,
                    "predicted_n": 6,
                    "predicted_per_second": 84.5,
                    "prompt_ms": 42.5,
                    "prompt_per_second": 282.35,
                },
            }
            return web.json_response(payload)

        return web.json_response({"error": "not found"}, status=404)

    async def _stream_chat_completions(
        self, request: web.Request, parsed_body: dict
    ) -> web.StreamResponse:
        resp = web.StreamResponse(
            status=200,
            headers={"Content-Type": "text/event-stream; charset=utf-8"},
        )
        await resp.prepare(request)

        model = parsed_body.get("model", "unknown")
        chunk1 = {
            "id": "chatcmpl-stream-1",
            "object": "chat.completion.chunk",
            "created": 1700000001,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant", "content": "Hello "},
                    "finish_reason": None,
                }
            ],
        }
        chunk2 = {
            "id": "chatcmpl-stream-1",
            "object": "chat.completion.chunk",
            "created": 1700000001,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": "streaming world!"},
                    "finish_reason": "stop",
                }
            ],
        }
        final_chunk = {
            "id": "chatcmpl-stream-1",
            "object": "chat.completion.chunk",
            "created": 1700000001,
            "model": model,
            "choices": [],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 3,
                "total_tokens": 13,
            },
            "stats": {"tokens_per_second": 95.2, "generation_time": 0.031},
            "timings": {"predicted_ms": 31.5, "predicted_n": 3},
        }

        await resp.write(f"data: {json.dumps(chunk1)}\n\n".encode("utf-8"))

        # Wait for the client to prove chunk1 arrived immediately before chunk2 is sent.
        if self.chunk1_received_by_client is not None:
            await asyncio.wait_for(self.chunk1_received_by_client.wait(), timeout=3.0)

        await resp.write(f"data: {json.dumps(chunk2)}\n\n".encode("utf-8"))
        await resp.write(f"data: {json.dumps(final_chunk)}\n\n".encode("utf-8"))
        await resp.write(b"data: [DONE]\n\n")
        await resp.write_eof()
        return resp


class LMSProxyTests(unittest.IsolatedAsyncioTestCase):
    """Integration and unit tests for lms_proxy."""

    async def asyncSetUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.log_dir = Path(self.tmpdir.name)
        self.mock_upstream = MockLMStudioServer()
        await self.mock_upstream.start()
        self.proxy_runners: list[web.AppRunner] = []

    async def asyncTearDown(self) -> None:
        for runner in self.proxy_runners:
            await runner.cleanup()
        await self.mock_upstream.stop()
        self.tmpdir.cleanup()

    async def _start_proxy(
        self, run: str | None = None, log_file: str | Path | None = None
    ) -> str:
        proxy = LMSProxy(
            target=self.mock_upstream.base_url,
            run=run,
            log_dir=self.log_dir,
            log_file=log_file,
        )
        app = proxy.create_app()
        runner = web.AppRunner(app, access_log=None)
        await runner.setup()
        site = web.TCPSite(runner, host="127.0.0.1", port=0)
        await site.start()
        self.proxy_runners.append(runner)
        port = site._server.sockets[0].getsockname()[1]
        return f"http://127.0.0.1:{port}"

    def test_cli_defaults_and_sanitization(self) -> None:
        args = parse_args([])
        self.assertEqual(args.port, DEFAULT_PORT)
        self.assertEqual(args.target, DEFAULT_TARGET)
        self.assertIsNone(args.run)
        self.assertEqual(args.log_dir, DEFAULT_LOG_DIR)

        self.assertEqual(
            sanitize_filename_prefix("lmstudio-community/Qwen2.5-Coder:q4_k_m"),
            "lmstudio-community_Qwen2.5-Coder_q4_k_m",
        )
        self.assertEqual(
            sanitize_filename_prefix("../weird\\model name"),
            "weird_model_name",
        )
        self.assertEqual(sanitize_filename_prefix("///"), "session")

    async def test_non_streaming_forwarding_models_and_chat_and_responses(self) -> None:
        proxy_url = await self._start_proxy()
        stdout_buf = io.StringIO()

        chat_req = {
            "model": "qwen/qwen3-coder:30b",
            "temperature": 0.25,
            "max_tokens": 128,
            "messages": [{"role": "user", "content": "Say hi"}],
        }
        responses_req = {
            "model": "qwen/qwen3-coder:30b",
            "input": "Ping",
        }

        async with aiohttp.ClientSession() as client:
            with redirect_stdout(stdout_buf):
                async with client.post(
                    f"{proxy_url}/v1/chat/completions?debug=1",
                    json=chat_req,
                    headers={"Authorization": "Bearer test-key", "X-Custom": "abc"},
                ) as resp:
                    self.assertEqual(resp.status, 200)
                    chat_resp_text = await resp.text()
                    chat_resp_json = json.loads(chat_resp_text)

                async with client.get(
                    f"{proxy_url}/v1/models?limit=10",
                    headers={"Authorization": "Bearer test-key"},
                ) as resp:
                    self.assertEqual(resp.status, 200)
                    models_resp_json = await resp.json()

                async with client.post(
                    f"{proxy_url}/v1/responses",
                    json=responses_req,
                ) as resp:
                    self.assertEqual(resp.status, 200)
                    responses_resp_json = await resp.json()

        # Verify upstream received exact requests untouched
        self.assertEqual(len(self.mock_upstream.received_requests), 3)
        req0 = self.mock_upstream.received_requests[0]
        self.assertEqual(req0["method"], "POST")
        self.assertEqual(req0["raw_path"], "/v1/chat/completions?debug=1")
        self.assertEqual(req0["json"], chat_req)
        self.assertEqual(req0["headers"].get("Authorization"), "Bearer test-key")
        self.assertEqual(req0["headers"].get("X-Custom"), "abc")

        req1 = self.mock_upstream.received_requests[1]
        self.assertEqual(req1["method"], "GET")
        self.assertEqual(req1["raw_path"], "/v1/models?limit=10")
        self.assertEqual(models_resp_json["data"][0]["id"], "qwen/qwen2.5-coder-7b:q4_k_m")

        req2 = self.mock_upstream.received_requests[2]
        self.assertEqual(req2["method"], "POST")
        self.assertEqual(req2["path"], "/v1/responses")
        self.assertEqual(responses_resp_json["output"][0]["content"][0]["text"], "Responses API OK")

        # Verify exact JSON printed to console
        console_output = stdout_buf.getvalue()
        self.assertIn(chat_resp_text, console_output)
        self.assertIn(json.dumps(models_resp_json), console_output)

        # Verify sanitized model filename and 3 isolated JSONL entries
        log_files = list(self.log_dir.glob("qwen_qwen3-coder_30b_*.jsonl"))
        self.assertEqual(len(log_files), 1)
        lines = log_files[0].read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 3)
        entry0 = json.loads(lines[0])
        self.assertIn("proxy_timings", entry0)
        self.assertGreaterEqual(entry0["proxy_timings"]["time_to_first_token_s"], 0)
        self.assertGreater(entry0["proxy_timings"]["tokens_per_second"], 0)
        self.assertGreater(entry0["proxy_timings"]["prompt_tokens_per_second"], 0)
        self.assertEqual(
            entry0["engine_metrics"],
            {"tks": 84.5, "pp": 282.35, "ttft_ms": 42.5},
        )
        entry0_without_timings = {
            k: v for k, v in entry0.items() if k not in ("proxy_timings", "engine_metrics")
        }
        self.assertEqual(entry0_without_timings, chat_resp_json)
        self.assertEqual(json.loads(lines[1]), models_resp_json)
        entry2 = json.loads(lines[2])
        self.assertIn("proxy_timings", entry2)
        self.assertEqual(
            {k: v for k, v in entry2.items() if k != "proxy_timings"},
            responses_resp_json,
        )

    async def test_streaming_sse_injection_unbuffered_console_and_jsonl(self) -> None:
        proxy_url = await self._start_proxy()
        stdout_buf = io.StringIO()
        self.mock_upstream.chunk1_received_by_client = asyncio.Event()

        stream_req_no_opts = {
            "model": "org/stream-model@v1",
            "stream": True,
            "messages": [{"role": "user", "content": "Stream test"}],
        }

        received_chunks: list[bytes] = []
        with redirect_stdout(stdout_buf):
            async with aiohttp.ClientSession() as client:
                async with client.post(
                    f"{proxy_url}/v1/chat/completions",
                    json=stream_req_no_opts,
                ) as resp:
                    self.assertEqual(resp.status, 200)
                    self.assertIn("text/event-stream", resp.headers.get("Content-Type", ""))
                    async for chunk in resp.content.iter_any():
                        received_chunks.append(chunk)
                        if b"Hello " in chunk:
                            self.mock_upstream.chunk1_received_by_client.set()

                # Also test dict stream_options without include_usage
                self.mock_upstream.chunk1_received_by_client = None
                async with client.post(
                    f"{proxy_url}/v1/chat/completions",
                    json={
                        "model": "org/stream-model@v1",
                        "stream": True,
                        "stream_options": {"continuous_usage_stats": True},
                        "messages": [{"role": "user", "content": "Second turn"}],
                    },
                ) as resp2:
                    await resp2.read()

                # Also test existing include_usage=False is preserved
                async with client.post(
                    f"{proxy_url}/v1/chat/completions",
                    json={
                        "model": "org/stream-model@v1",
                        "stream": True,
                        "stream_options": {"include_usage": False},
                        "messages": [{"role": "user", "content": "Third turn"}],
                    },
                ) as resp3:
                    await resp3.read()

        # Verify stream_options.include_usage injection behavior
        upstream_req_1 = self.mock_upstream.received_requests[0]["json"]
        self.assertEqual(upstream_req_1["stream_options"], {"include_usage": True})

        upstream_req_2 = self.mock_upstream.received_requests[1]["json"]
        self.assertEqual(
            upstream_req_2["stream_options"],
            {"continuous_usage_stats": True, "include_usage": True},
        )

        upstream_req_3 = self.mock_upstream.received_requests[2]["json"]
        self.assertEqual(upstream_req_3["stream_options"], {"include_usage": False})

        # Verify immediate unbuffered delivery (multiple chunks arrived incrementally)
        self.assertGreaterEqual(len(received_chunks), 2)
        combined = b"".join(received_chunks).decode("utf-8")
        self.assertIn("Hello ", combined)
        self.assertIn("streaming world!", combined)
        self.assertIn("data: [DONE]", combined)

        # Verify console output has assembled response + exact raw final chunk with usage/stats/timings
        console_output = stdout_buf.getvalue()
        self.assertIn("Hello streaming world!", console_output)
        self.assertIn('"usage":', console_output)
        self.assertIn('"stats":', console_output)
        self.assertIn('"timings":', console_output)
        self.assertIn("[lms-proxy] Metrics: TTFT=", console_output)

        # Verify JSONL log has 3 single-line records under sanitized model name
        log_files = list(self.log_dir.glob("org_stream-model_v1_*.jsonl"))
        self.assertEqual(len(log_files), 1)
        lines = log_files[0].read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 3)
        entry0 = json.loads(lines[0])
        self.assertEqual(entry0["choices"][0]["message"]["content"], "Hello streaming world!")
        self.assertEqual(entry0["usage"]["total_tokens"], 13)
        self.assertEqual(entry0["stats"]["tokens_per_second"], 95.2)
        self.assertEqual(entry0["timings"]["predicted_n"], 3)
        self.assertEqual(entry0["final_chunk"]["usage"]["total_tokens"], 13)
        self.assertIn("proxy_timings", entry0)
        self.assertGreaterEqual(entry0["proxy_timings"]["time_to_first_token_s"], 0)
        self.assertGreater(entry0["proxy_timings"]["prompt_tokens_per_second"], 0)
        self.assertGreater(entry0["proxy_timings"]["tokens_per_second"], 0)

    async def test_dynamic_run_url_prefix_and_cli_run_flag(self) -> None:
        proxy_url = await self._start_proxy(run="default/run:tag")
        stdout_buf = io.StringIO()

        async with aiohttp.ClientSession() as client:
            with redirect_stdout(stdout_buf):
                # Request with dynamic /run/<run_name>/v1/... prefix
                async with client.post(
                    f"{proxy_url}/run/exp:alpha/v1/chat/completions?foo=bar",
                    json={
                        "model": "ignored-model-name",
                        "messages": [{"role": "user", "content": "Dynamic run"}],
                    },
                ) as resp:
                    self.assertEqual(resp.status, 200)
                    dyn_json = await resp.json()

                # Request without /run/ prefix falls back to --run label
                async with client.post(
                    f"{proxy_url}/v1/chat/completions",
                    json={
                        "model": "another-ignored-model",
                        "messages": [{"role": "user", "content": "Default run"}],
                    },
                ) as resp2:
                    self.assertEqual(resp2.status, 200)
                    def_json = await resp2.json()

        # Verify /run/<run_name> was stripped before forwarding upstream
        self.assertEqual(
            self.mock_upstream.received_requests[0]["raw_path"],
            "/v1/chat/completions?foo=bar",
        )
        self.assertEqual(
            self.mock_upstream.received_requests[1]["raw_path"],
            "/v1/chat/completions",
        )

        # Verify isolated log files for dynamic run vs --run flag
        dyn_logs = list(self.log_dir.glob("exp_alpha_*.jsonl"))
        def_logs = list(self.log_dir.glob("default_run_tag_*.jsonl"))
        self.assertEqual(len(dyn_logs), 1)
        self.assertEqual(len(def_logs), 1)
        dyn_entry = json.loads(dyn_logs[0].read_text(encoding="utf-8").strip())
        def_entry = json.loads(def_logs[0].read_text(encoding="utf-8").strip())
        self.assertEqual(
            {k: v for k, v in dyn_entry.items() if k not in ("proxy_timings", "engine_metrics")},
            dyn_json,
        )
        self.assertEqual(
            {k: v for k, v in def_entry.items() if k not in ("proxy_timings", "engine_metrics")},
            def_json,
        )

    async def test_explicit_log_file_path(self) -> None:
        custom_log = self.log_dir / "lms-proxy.log"
        proxy_url = await self._start_proxy(log_file=custom_log)

        async with aiohttp.ClientSession() as client:
            async with client.post(
                f"{proxy_url}/v1/chat/completions",
                json={
                    "model": "qwen/qwen3-coder:30b",
                    "messages": [{"role": "user", "content": "Hello"}],
                },
            ) as resp:
                self.assertEqual(resp.status, 200)
                resp_json = await resp.json()

        self.assertTrue(custom_log.exists())
        lines = custom_log.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 1)
        entry = json.loads(lines[0])
        self.assertIn("proxy_timings", entry)
        self.assertEqual(
            {k: v for k, v in entry.items() if k not in ("proxy_timings", "engine_metrics")},
            resp_json,
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
