#!/usr/bin/env python3
"""Asynchronous HTTP pass-through proxy for LM Studio and llama-server.

Transparently forwards OpenAI-compatible ``/v1/*`` requests to an upstream
inference server while printing exact responses to the console and logging
each session's raw payloads to an isolated ``.jsonl`` file.
"""

from __future__ import annotations

import argparse
import asyncio
import codecs
from dataclasses import dataclass, field
from datetime import datetime
import json
import os
from pathlib import Path
import re
import signal
import sys
import threading
from typing import Any
from urllib.parse import unquote

import aiohttp
from aiohttp import web

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 1234
DEFAULT_TARGET = "http://127.0.0.1:1234"
DEFAULT_LOG_DIR = "./logs"

HOP_BY_HOP_HEADERS: frozenset[str] = frozenset(
    {
        "host",
        "content-length",
        "transfer-encoding",
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "upgrade",
    }
)

RESPONSE_SKIP_HEADERS: frozenset[str] = HOP_BY_HOP_HEADERS | frozenset({"content-encoding"})

RUN_PREFIX_RE = re.compile(r"^/run/([^/]+)(/.*)?$")


def sanitize_filename_prefix(name: str) -> str:
    """Sanitize a model ID or run label for safe use in a log filename."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name.strip())
    cleaned = re.sub(r"\.{2,}", "_", cleaned)
    cleaned = cleaned.strip("._-")
    return cleaned or "session"


def strip_run_prefix(raw_path: str) -> tuple[str | None, str, str]:
    """Split raw_path into (run_name, upstream_path, query_string).

    Supports dynamic ``/run/<run_name>/v1/...`` prefixes by stripping
    ``/run/<run_name>`` from the path forwarded upstream.
    """
    if "?" in raw_path:
        path_part, query_part = raw_path.split("?", 1)
    else:
        path_part, query_part = raw_path, ""

    match = RUN_PREFIX_RE.match(path_part)
    if match:
        run_name = unquote(match.group(1))
        upstream_path = match.group(2) or "/"
        return run_name, upstream_path, query_part

    return None, path_part, query_part


def maybe_inject_stream_options(
    upstream_path: str, raw_body: bytes
) -> tuple[bytes, dict[str, Any] | None]:
    """Parse JSON body if present and inject stream_options.include_usage on streaming chat requests.

    Returns ``(forward_body, parsed_json_dict_or_none)``. Original bytes are
    preserved untouched whenever no modification is required.
    """
    if not raw_body:
        return raw_body, None

    try:
        parsed = json.loads(raw_body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return raw_body, None

    if not isinstance(parsed, dict):
        return raw_body, None

    normalized_path = upstream_path.rstrip("/") or "/"
    if normalized_path == "/v1/chat/completions" and parsed.get("stream") is True:
        stream_options = parsed.get("stream_options")
        modified = False
        if stream_options is None:
            parsed["stream_options"] = {"include_usage": True}
            modified = True
        elif isinstance(stream_options, dict) and "include_usage" not in stream_options:
            stream_options["include_usage"] = True
            modified = True

        if modified:
            return json.dumps(parsed, ensure_ascii=False).encode("utf-8"), parsed

    return raw_body, parsed


@dataclass
class SSEAssembler:
    """Incrementally parses raw SSE byte chunks and assembles the full turn response."""

    decoder: codecs.IncrementalDecoder = field(
        default_factory=lambda: codecs.getincrementaldecoder("utf-8")(errors="replace")
    )
    line_buffer: str = ""
    event_data_lines: list[str] = field(default_factory=list)
    parsed_chunks: list[tuple[str, Any]] = field(default_factory=list)
    raw_non_json_events: list[str] = field(default_factory=list)

    def feed(self, chunk: bytes) -> None:
        """Feed raw bytes from an upstream SSE chunk without buffering forwarding."""
        text = self.decoder.decode(chunk, final=False)
        if not text:
            return
        self.line_buffer += text
        while "\n" in self.line_buffer:
            line, self.line_buffer = self.line_buffer.split("\n", 1)
            self._process_line(line.rstrip("\r"))

    def finish(self) -> None:
        """Flush any trailing buffered SSE data when the stream ends."""
        tail = self.decoder.decode(b"", final=True)
        if tail:
            self.line_buffer += tail
        if self.line_buffer:
            self._process_line(self.line_buffer.rstrip("\r"))
            self.line_buffer = ""
        self._flush_event()

    def _process_line(self, line: str) -> None:
        if line == "":
            self._flush_event()
            return
        if line.startswith(":"):
            return
        if line.startswith("data:"):
            data_part = line[5:]
            if data_part.startswith(" "):
                data_part = data_part[1:]
            self.event_data_lines.append(data_part)

    def _flush_event(self) -> None:
        if not self.event_data_lines:
            return
        payload_str = "\n".join(self.event_data_lines).strip()
        self.event_data_lines.clear()

        if not payload_str or payload_str == "[DONE]":
            return

        try:
            parsed = json.loads(payload_str)
            self.parsed_chunks.append((payload_str, parsed))
        except json.JSONDecodeError:
            self.raw_non_json_events.append(payload_str)

    def build_summary(self) -> tuple[str, str, dict[str, Any]]:
        """Return ``(assembled_content, raw_final_chunk, log_record)``."""
        final_raw, final_obj = self._select_final_chunk()
        is_chat = any(
            isinstance(obj, dict) and "choices" in obj for _, obj in self.parsed_chunks
        )
        is_responses = any(
            isinstance(obj, dict)
            and (
                str(obj.get("type", "")).startswith("response.")
                or "response" in obj
            )
            for _, obj in self.parsed_chunks
        )

        if is_chat:
            assembled_content, record = self._assemble_chat_completions(final_obj)
        elif is_responses:
            assembled_content, record = self._assemble_responses_api(final_obj)
        else:
            assembled_content = ""
            record = {
                "final_chunk": final_obj,
                "chunks": [obj for _, obj in self.parsed_chunks],
            }
            if self.raw_non_json_events:
                record["raw_events"] = list(self.raw_non_json_events)

        return assembled_content, final_raw, record

    def _select_final_chunk(self) -> tuple[str, Any]:
        if not self.parsed_chunks:
            if self.raw_non_json_events:
                raw = self.raw_non_json_events[-1]
                return raw, raw
            return "", None

        for raw, obj in reversed(self.parsed_chunks):
            if isinstance(obj, dict) and any(
                obj.get(key) is not None for key in ("usage", "stats", "timings")
            ):
                return raw, obj

        return self.parsed_chunks[-1]

    def _assemble_chat_completions(
        self, final_obj: Any
    ) -> tuple[str, dict[str, Any]]:
        metadata: dict[str, Any] = {}
        choices_acc: dict[int, dict[str, Any]] = {}
        extra_metrics: dict[str, Any] = {}

        for _, obj in self.parsed_chunks:
            if not isinstance(obj, dict):
                continue

            for key in ("id", "created", "model", "system_fingerprint"):
                if obj.get(key) is not None and key not in metadata:
                    metadata[key] = obj[key]
            if obj.get("object") is not None:
                metadata["object"] = obj["object"]

            for metric_key in ("usage", "stats", "timings"):
                if obj.get(metric_key) is not None:
                    extra_metrics[metric_key] = obj[metric_key]

            for choice in obj.get("choices") or []:
                if not isinstance(choice, dict):
                    continue
                idx = choice.get("index", 0)
                acc = choices_acc.setdefault(
                    idx,
                    {
                        "index": idx,
                        "role": None,
                        "content_parts": [],
                        "reasoning_parts": [],
                        "tool_calls": {},
                        "finish_reason": None,
                    },
                )
                if choice.get("finish_reason") is not None:
                    acc["finish_reason"] = choice["finish_reason"]

                delta = choice.get("delta") or {}
                if not isinstance(delta, dict):
                    continue
                if delta.get("role") and acc["role"] is None:
                    acc["role"] = delta["role"]
                if isinstance(delta.get("content"), str):
                    acc["content_parts"].append(delta["content"])
                reasoning_piece = delta.get("reasoning_content")
                if not isinstance(reasoning_piece, str):
                    reasoning_piece = delta.get("reasoning")
                if isinstance(reasoning_piece, str):
                    acc["reasoning_parts"].append(reasoning_piece)

                for tc in delta.get("tool_calls") or []:
                    if not isinstance(tc, dict):
                        continue
                    tc_idx = tc.get("index", 0)
                    tc_acc = acc["tool_calls"].setdefault(
                        tc_idx,
                        {
                            "id": None,
                            "type": tc.get("type") or "function",
                            "function": {"name": "", "arguments": ""},
                        },
                    )
                    if tc.get("id"):
                        tc_acc["id"] = tc["id"]
                    if tc.get("type"):
                        tc_acc["type"] = tc["type"]
                    fn = tc.get("function") or {}
                    if isinstance(fn.get("name"), str):
                        tc_acc["function"]["name"] += fn["name"]
                    if isinstance(fn.get("arguments"), str):
                        tc_acc["function"]["arguments"] += fn["arguments"]

        assembled_choices: list[dict[str, Any]] = []
        primary_display_parts: list[str] = []

        for idx in sorted(choices_acc):
            acc = choices_acc[idx]
            content = "".join(acc["content_parts"])
            reasoning = "".join(acc["reasoning_parts"])
            message: dict[str, Any] = {
                "role": acc["role"] or "assistant",
                "content": content,
            }
            if reasoning:
                message["reasoning_content"] = reasoning
            if acc["tool_calls"]:
                message["tool_calls"] = [
                    acc["tool_calls"][tc_idx] for tc_idx in sorted(acc["tool_calls"])
                ]

            assembled_choices.append(
                {
                    "index": idx,
                    "message": message,
                    "finish_reason": acc["finish_reason"],
                }
            )

            if idx == 0:
                if reasoning and content:
                    primary_display_parts.append(f"<reasoning>\n{reasoning}\n</reasoning>\n{content}")
                elif content:
                    primary_display_parts.append(content)
                elif reasoning:
                    primary_display_parts.append(f"<reasoning>\n{reasoning}\n</reasoning>")
                elif acc["tool_calls"]:
                    primary_display_parts.append(
                        json.dumps(message["tool_calls"], ensure_ascii=False)
                    )

        assembled_content = "\n".join(primary_display_parts)
        record: dict[str, Any] = {
            **metadata,
            "choices": assembled_choices,
            "assembled_content": assembled_content,
            **extra_metrics,
            "final_chunk": final_obj,
            "chunks": [obj for _, obj in self.parsed_chunks],
        }
        return assembled_content, record

    def _assemble_responses_api(
        self, final_obj: Any
    ) -> tuple[str, dict[str, Any]]:
        delta_parts: list[str] = []
        completed_response: dict[str, Any] | None = None

        for _, obj in self.parsed_chunks:
            if not isinstance(obj, dict):
                continue
            event_type = obj.get("type", "")
            if event_type == "response.output_text.delta" and isinstance(
                obj.get("delta"), str
            ):
                delta_parts.append(obj["delta"])
            elif event_type in ("response.completed", "response.done") and isinstance(
                obj.get("response"), dict
            ):
                completed_response = obj["response"]

        assembled_content = "".join(delta_parts)
        if not assembled_content and completed_response:
            text_fragments: list[str] = []
            for item in completed_response.get("output") or []:
                if not isinstance(item, dict):
                    continue
                for part in item.get("content") or []:
                    if isinstance(part, dict) and isinstance(part.get("text"), str):
                        text_fragments.append(part["text"])
            assembled_content = "".join(text_fragments)

        record: dict[str, Any] = {}
        if completed_response:
            record.update(completed_response)
        record["assembled_content"] = assembled_content
        record["final_chunk"] = final_obj
        record["chunks"] = [obj for _, obj in self.parsed_chunks]
        return assembled_content, record


class SessionLogger:
    """Manages isolated per-session ``.jsonl`` log files with immediate flush + fsync."""

    def __init__(
        self,
        log_dir: str | Path = DEFAULT_LOG_DIR,
        fixed_run: str | None = None,
        session_timestamp: str | None = None,
        log_file: str | Path | None = None,
    ) -> None:
        self.log_dir = Path(log_dir)
        self.fixed_run = fixed_run
        self.log_file: Path | None = Path(log_file) if log_file else None
        self.session_timestamp = session_timestamp or datetime.now().strftime(
            "%Y%m%d_%H%M%S"
        )
        self.default_prefix: str | None = (
            sanitize_filename_prefix(fixed_run) if fixed_run else None
        )
        self._log_paths: dict[str, Path] = {}
        self._lock = threading.Lock()

    def resolve_log_path(self, run_name: str | None, model: str | None) -> Path:
        """Determine the ``.jsonl`` log file path for a turn based on run/model."""
        with self._lock:
            if self.log_file is not None:
                return self.log_file
            if run_name:
                prefix = sanitize_filename_prefix(run_name)
            elif self.fixed_run:
                prefix = sanitize_filename_prefix(self.fixed_run)
            else:
                if self.default_prefix is None and model:
                    self.default_prefix = sanitize_filename_prefix(model)
                prefix = self.default_prefix or "session"

            if prefix not in self._log_paths:
                self.log_dir.mkdir(parents=True, exist_ok=True)
                self._log_paths[prefix] = (
                    self.log_dir / f"{prefix}_{self.session_timestamp}.jsonl"
                )
            return self._log_paths[prefix]

    def append_json_line(
        self, run_name: str | None, model: str | None, payload: Any
    ) -> Path:
        """Append one JSON object line to the resolved session file and flush to disk."""
        log_path = self.resolve_log_path(run_name, model)
        line = json.dumps(payload, ensure_ascii=False)
        with self._lock:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(log_path, "a", encoding="utf-8") as fh:
                fh.write(line + "\n")
                fh.flush()
                os.fsync(fh.fileno())
        return log_path


class LMSProxy:
    """Transparent asynchronous HTTP/SSE proxy server for LM Studio / llama-server."""

    def __init__(
        self,
        target: str = DEFAULT_TARGET,
        run: str | None = None,
        log_dir: str | Path = DEFAULT_LOG_DIR,
        log_file: str | Path | None = None,
    ) -> None:
        self.target = target.rstrip("/")
        self.logger = SessionLogger(log_dir=log_dir, fixed_run=run, log_file=log_file)
        self._client_session: aiohttp.ClientSession | None = None

    def create_app(self) -> web.Application:
        """Build and configure the aiohttp web Application."""
        app = web.Application()
        app.on_startup.append(self._on_startup)
        app.on_cleanup.append(self._on_cleanup)
        app.router.add_route("*", "/{tail:.*}", self.handle_request)
        return app

    async def _on_startup(self, app: web.Application) -> None:
        timeout = aiohttp.ClientTimeout(total=None, sock_connect=30, sock_read=None)
        self._client_session = aiohttp.ClientSession(
            timeout=timeout,
            cookie_jar=aiohttp.DummyCookieJar(),
            auto_decompress=True,
        )

    async def _on_cleanup(self, app: web.Application) -> None:
        if self._client_session is not None:
            await self._client_session.close()
            self._client_session = None

    async def handle_request(self, request: web.Request) -> web.StreamResponse:
        """Forward an incoming request to upstream, stream/print response, and log JSONL."""
        if self._client_session is None:
            raise RuntimeError("Proxy client session is not initialized.")

        run_name, upstream_path, query_string = strip_run_prefix(request.raw_path)
        target_url = f"{self.target}{upstream_path}"
        if query_string:
            target_url = f"{target_url}?{query_string}"

        raw_body = await request.read()
        forward_body, parsed_request = maybe_inject_stream_options(
            upstream_path, raw_body
        )
        model_name = (
            str(parsed_request["model"])
            if isinstance(parsed_request, dict) and parsed_request.get("model")
            else None
        )

        forward_headers = [
            (k, v)
            for k, v in request.headers.items()
            if k.lower() not in HOP_BY_HOP_HEADERS
        ]
        request_data = forward_body if forward_body else None

        try:
            upstream_resp = await self._client_session.request(
                method=request.method,
                url=target_url,
                headers=forward_headers,
                data=request_data,
                allow_redirects=False,
            )
        except aiohttp.ClientError as exc:
            error_payload = {
                "error": {
                    "message": f"Upstream connection error: {exc}",
                    "type": "proxy_error",
                }
            }
            return web.json_response(error_payload, status=502)

        async with upstream_resp:
            resp_headers = [
                (k, v)
                for k, v in upstream_resp.headers.items()
                if k.lower() not in RESPONSE_SKIP_HEADERS
            ]
            content_type = upstream_resp.headers.get("Content-Type", "")
            is_sse = "text/event-stream" in content_type.lower()

            if is_sse:
                return await self._handle_sse_response(
                    request=request,
                    upstream_resp=upstream_resp,
                    resp_headers=resp_headers,
                    upstream_path=upstream_path,
                    run_name=run_name,
                    model_name=model_name,
                )

            return await self._handle_buffered_response(
                method=request.method,
                upstream_resp=upstream_resp,
                resp_headers=resp_headers,
                upstream_path=upstream_path,
                run_name=run_name,
                model_name=model_name,
            )

    async def _handle_sse_response(
        self,
        request: web.Request,
        upstream_resp: aiohttp.ClientResponse,
        resp_headers: list[tuple[str, str]],
        upstream_path: str,
        run_name: str | None,
        model_name: str | None,
    ) -> web.StreamResponse:
        client_resp = web.StreamResponse(
            status=upstream_resp.status,
            reason=upstream_resp.reason,
            headers=resp_headers,
        )
        await client_resp.prepare(request)

        assembler = SSEAssembler()
        client_disconnected = False

        try:
            async for chunk in upstream_resp.content.iter_any():
                if not chunk:
                    continue
                assembler.feed(chunk)
                if not client_disconnected:
                    try:
                        await client_resp.write(chunk)
                    except (ConnectionResetError, BrokenPipeError, asyncio.CancelledError):
                        client_disconnected = True
            if not client_disconnected:
                try:
                    await client_resp.write_eof()
                except (ConnectionResetError, BrokenPipeError, asyncio.CancelledError):
                    pass
        finally:
            assembler.finish()
            if assembler.parsed_chunks or assembler.raw_non_json_events:
                assembled_content, final_raw, log_record = assembler.build_summary()
                self._print_sse_turn(
                    method=request.method,
                    path=upstream_path,
                    status=upstream_resp.status,
                    assembled_content=assembled_content,
                    final_raw=final_raw,
                )
                self.logger.append_json_line(run_name, model_name, log_record)

        return client_resp

    async def _handle_buffered_response(
        self,
        method: str,
        upstream_resp: aiohttp.ClientResponse,
        resp_headers: list[tuple[str, str]],
        upstream_path: str,
        run_name: str | None,
        model_name: str | None,
    ) -> web.Response:
        raw_resp_body = await upstream_resp.read()
        resp_text = raw_resp_body.decode("utf-8", errors="replace")

        self._print_json_turn(
            method=method,
            path=upstream_path,
            status=upstream_resp.status,
            raw_body_text=resp_text,
        )

        if raw_resp_body:
            try:
                log_payload: Any = json.loads(resp_text)
            except json.JSONDecodeError:
                log_payload = {"raw": resp_text, "status": upstream_resp.status}
            self.logger.append_json_line(run_name, model_name, log_payload)

        return web.Response(
            body=raw_resp_body,
            status=upstream_resp.status,
            reason=upstream_resp.reason,
            headers=resp_headers,
        )

    @staticmethod
    def _print_json_turn(
        method: str, path: str, status: int, raw_body_text: str
    ) -> None:
        print(f"\n[lms-proxy] {method} {path} -> {status}", flush=True)
        print(raw_body_text, flush=True)

    @staticmethod
    def _print_sse_turn(
        method: str,
        path: str,
        status: int,
        assembled_content: str,
        final_raw: str,
    ) -> None:
        print(f"\n[lms-proxy] {method} {path} -> {status} (SSE)", flush=True)
        print("--- Assembled Response ---", flush=True)
        print(assembled_content, flush=True)
        print("--- Final Chunk ---", flush=True)
        print(final_raw, flush=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line options for lms-proxy."""
    parser = argparse.ArgumentParser(
        description="Transparent async HTTP/SSE proxy for LM Studio and llama-server."
    )
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_PORT,
        help=f"Local port to listen on (default: {DEFAULT_PORT})",
    )
    parser.add_argument(
        "--target",
        default=DEFAULT_TARGET,
        help=f"Upstream inference server URL (default: {DEFAULT_TARGET})",
    )
    parser.add_argument(
        "--run",
        default=None,
        help="Optional session label used as the log file prefix (default: model name from first request)",
    )
    parser.add_argument(
        "--log-dir",
        default=DEFAULT_LOG_DIR,
        help=f"Directory for raw .jsonl session log files (default: {DEFAULT_LOG_DIR})",
    )
    parser.add_argument(
        "--log-file",
        default=None,
        help="Optional exact file path for session logs (overrides --log-dir/--run naming)",
    )
    return parser.parse_args(argv)


async def run_server(
    port: int = DEFAULT_PORT,
    target: str = DEFAULT_TARGET,
    run: str | None = None,
    log_dir: str | Path = DEFAULT_LOG_DIR,
    log_file: str | Path | None = None,
    host: str = DEFAULT_HOST,
) -> None:
    """Start the proxy server and wait until cancelled/stopped."""
    proxy = LMSProxy(target=target, run=run, log_dir=log_dir, log_file=log_file)
    app = proxy.create_app()
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    site = web.TCPSite(runner, host=host, port=port)
    await site.start()

    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:
            pass

    log_target_desc = (
        f"log file: {Path(log_file).resolve()}"
        if log_file
        else f"logs: {Path(log_dir).resolve()}"
    )
    print(
        f"[lms-proxy] Listening on http://{host}:{port} -> {target} "
        f"({log_target_desc})",
        flush=True,
    )

    try:
        await stop_event.wait()
    finally:
        await runner.cleanup()


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for lms-proxy."""
    args = parse_args(argv)
    try:
        asyncio.run(
            run_server(
                port=args.port,
                target=args.target,
                run=args.run,
                log_dir=args.log_dir,
                log_file=args.log_file,
            )
        )
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
