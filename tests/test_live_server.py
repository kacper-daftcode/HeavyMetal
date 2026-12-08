#!/usr/bin/env python3
"""Live end-to-end integration test against real `hm-serve` running Qwen4-35B-A3B on Apple M5 Max.

Verifies:
  1. GET /health & GET /v1/models
  2. POST /v1/chat/completions (stream=true, enable_thinking=true -> reasoning_content + content + usage + [DONE])
  3. POST /v1/chat/completions (tools=[...] -> real Qwen4 XML tool_call parsed into OpenAI tool_calls!)
  4. POST /v1/chat/completions (base64 PNG image_url -> 27L BF16 Vision Tower + 3D MRoPE!)
  5. 4 concurrent streaming SSE requests + GET /metrics (Prometheus & JSON)
"""
from __future__ import annotations

import base64
import concurrent.futures
import json
import os
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request
import zlib
from pathlib import Path


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def make_test_png_b64() -> str:
    W, H = 448, 448
    rows = []
    cx, cy, r2 = 224, 224, 110 * 110
    for y in range(H):
        row = bytearray([0])
        for x in range(W):
            if (x - cx) ** 2 + (y - cy) ** 2 <= r2:
                row.extend((220, 20, 20))  # bright red circle
            else:
                row.extend((245, 245, 245))  # white background
        rows.append(bytes(row))
    raw = b"".join(rows)

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", W, H, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw, 6))
        + chunk(b"IEND", b"")
    )
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def http_json(url: str, body: dict | None = None, timeout: float = 60.0) -> dict:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
        method="POST" if data is not None else "GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        assert resp.status == 200, f"HTTP {resp.status} for {url}"
        return json.loads(resp.read().decode("utf-8"))


def http_sse_chat(url: str, body: dict, timeout: float = 60.0) -> dict:
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    reasoning_parts: list[str] = []
    content_parts: list[str] = []
    tool_calls: list[dict] = []
    finish_reason = None
    usage = None
    saw_done = False
    frames = 0
    t_start = time.monotonic()
    first_reasoning_ms: float | None = None
    last_reasoning_ms: float | None = None
    first_content_ms: float | None = None
    done_ms: float | None = None
    transfer_encoding = ""

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        assert resp.status == 200, f"HTTP {resp.status}"
        assert "text/event-stream" in resp.headers.get("Content-Type", "")
        transfer_encoding = resp.headers.get("Transfer-Encoding", "")
        while True:
            raw_line = resp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8").strip()
            if not line.startswith("data: "):
                continue
            now_ms = (time.monotonic() - t_start) * 1000.0
            payload = line[6:]
            if payload == "[DONE]":
                saw_done = True
                done_ms = now_ms
                break
            frames += 1
            obj = json.loads(payload)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                c0 = choices[0]
                if c0.get("finish_reason"):
                    finish_reason = c0["finish_reason"]
                delta = c0.get("delta") or {}
                if delta.get("reasoning_content"):
                    if first_reasoning_ms is None:
                        first_reasoning_ms = now_ms
                    last_reasoning_ms = now_ms
                    reasoning_parts.append(delta["reasoning_content"])
                if delta.get("content"):
                    if first_content_ms is None:
                        first_content_ms = now_ms
                    content_parts.append(delta["content"])
                if delta.get("tool_calls"):
                    tool_calls.extend(delta["tool_calls"])

    return {
        "frames": frames,
        "saw_done": saw_done,
        "finish_reason": finish_reason,
        "reasoning": "".join(reasoning_parts),
        "content": "".join(content_parts),
        "tool_calls": tool_calls,
        "usage": usage,
        "transfer_encoding": transfer_encoding,
        "first_reasoning_ms": first_reasoning_ms,
        "last_reasoning_ms": last_reasoning_ms,
        "first_content_ms": first_content_ms,
        "done_ms": done_ms,
    }


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    hm_serve = os.environ.get("HM_SERVE_BIN", str(repo_root / "build" / "hm-serve"))
    port = free_port()
    base = f"http://127.0.0.1:{port}"

    with tempfile.TemporaryDirectory(prefix="hm_live_srv_") as tmpd:
        cmd = [
            hm_serve,
            "--host", "127.0.0.1",
            "--port", str(port),
            "--max-slots", "4",
            "--max-seq", "4096",
            "--kv-pages", "256",
            "--cache-dir", str(Path(tmpd) / "l2"),
        ]
        print(f"[test_live_server] Launching: {' '.join(cmd)}", flush=True)
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            # Wait for /health
            deadline = time.time() + 45.0
            while time.time() < deadline:
                if proc.poll() is not None:
                    err = proc.stderr.read() if proc.stderr else ""
                    raise RuntimeError(f"hm-serve exited early ({proc.returncode}):\n{err}")
                try:
                    h = http_json(f"{base}/health", timeout=2.0)
                    if h.get("status") == "ok":
                        break
                except Exception:
                    time.sleep(0.25)
            else:
                raise RuntimeError("Timed out waiting for hm-serve /health")

            # 1. /v1/models
            models = http_json(f"{base}/v1/models")
            assert models["data"][0]["id"] == "qwen4-35b-a3b"
            print(f"  [1] GET /health & /v1/models OK -> model={models['data'][0]['id']}", flush=True)

            # 2. Streaming SSE with Thinking ON (reasoning_content + content + usage + [DONE])
            t0 = time.time()
            r_think = http_sse_chat(
                f"{base}/v1/chat/completions",
                {
                    "model": "qwen4-35b-a3b",
                    "stream": True,
                    "stream_options": {"include_usage": True},
                    "temperature": 0.0,
                    "max_tokens": 160,
                    "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "low"},
                    "messages": [{"role": "user", "content": "What is 17 * 23? Answer with just the number."}],
                },
            )
            dt = (time.time() - t0) * 1000.0
            assert r_think["saw_done"], "Missing [DONE]"
            assert "chunked" in r_think["transfer_encoding"].lower(), f"Expected chunked SSE, got {r_think['transfer_encoding']!r}"
            assert "391" in r_think["content"], f"Expected 391 in content, got: {r_think['content']!r}"
            assert r_think["first_reasoning_ms"] is not None and r_think["done_ms"] is not None
            reasoning_span = r_think["last_reasoning_ms"] - r_think["first_reasoning_ms"]
            assert reasoning_span > 15.0 and r_think["frames"] >= 5, (
                f"Reasoning tokens arrived in a single burst ({reasoning_span:.1f} ms, {r_think['frames']} frames) "
                "instead of streaming incrementally!"
            )
            print(
                f"  [2] SSE Thinking+Content OK ({dt:.0f} ms, {r_think['frames']} frames, "
                f"first_think={r_think['first_reasoning_ms']:.0f}ms, think_span={reasoning_span:.0f}ms, done={r_think['done_ms']:.0f}ms): "
                f"reasoning={len(r_think['reasoning'])}B, content={r_think['content'].strip()!r}, "
                f"usage={r_think['usage']}",
                flush=True,
            )

            # 3. Tool Calling (OpenAI tools -> XML <tool_call> -> structured tool_calls JSON!)
            t0 = time.time()
            r_tool = http_json(
                f"{base}/v1/chat/completions",
                {
                    "model": "qwen4-35b-a3b",
                    "stream": False,
                    "temperature": 0.0,
                    "max_tokens": 128,
                    "chat_template_kwargs": {"enable_thinking": False},
                    "tools": [
                        {
                            "type": "function",
                            "function": {
                                "name": "get_weather",
                                "description": "Get the current weather for a city.",
                                "parameters": {
                                    "type": "object",
                                    "properties": {
                                        "city": {"type": "string"},
                                        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                                    },
                                    "required": ["city"],
                                },
                            },
                        }
                    ],
                    "messages": [{"role": "user", "content": "Check the weather in Warsaw in celsius."}],
                },
            )
            dt = (time.time() - t0) * 1000.0
            msg = r_tool["choices"][0]["message"]
            tcs = msg.get("tool_calls") or []
            assert len(tcs) >= 1 and tcs[0]["function"]["name"] == "get_weather", f"Unexpected tool msg: {msg}"
            args = json.loads(tcs[0]["function"]["arguments"])
            assert "Warsaw" in args.get("city", ""), f"Unexpected tool args: {args}"
            print(
                f"  [3] OpenAI Tool Call OK ({dt:.0f} ms): finish={r_tool['choices'][0]['finish_reason']}, "
                f"call={tcs[0]['function']['name']}({tcs[0]['function']['arguments']})",
                flush=True,
            )

            # 4. Multimodal Vision (base64 PNG image_url -> 27L ViT + 3D MRoPE!)
            t0 = time.time()
            png_uri = make_test_png_b64()
            r_vis = http_json(
                f"{base}/v1/chat/completions",
                {
                    "model": "qwen4-35b-a3b",
                    "stream": False,
                    "temperature": 0.0,
                    "max_tokens": 64,
                    "chat_template_kwargs": {"enable_thinking": False},
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image_url", "image_url": {"url": png_uri}},
                                {"type": "text", "text": "What shape and colors are in this image? One short sentence."},
                            ],
                        }
                    ],
                },
            )
            dt = (time.time() - t0) * 1000.0
            vis_text = r_vis["choices"][0]["message"]["content"].strip()
            assert "red" in vis_text.lower() and "circle" in vis_text.lower(), f"Unexpected vision reply: {vis_text!r}"
            print(f"  [4] Multimodal Vision base64 PNG OK ({dt:.0f} ms): {vis_text!r}", flush=True)

            # 5. Concurrent C=4 SSE Requests + /metrics
            prompts = [
                "Name the capital of Poland in one word.",
                "Name the capital of Japan in one word.",
                "Name the capital of France in one word.",
                "Name the capital of Germany in one word.",
            ]
            t0 = time.time()
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                futs = [
                    ex.submit(
                        http_sse_chat,
                        f"{base}/v1/chat/completions",
                        {
                            "model": "qwen4-35b-a3b",
                            "stream": True,
                            "temperature": 0.0,
                            "max_tokens": 32,
                            "chat_template_kwargs": {"enable_thinking": False},
                            "messages": [{"role": "user", "content": p}],
                        },
                    )
                    for p in prompts
                ]
                res4 = [f.result() for f in futs]
            dt = (time.time() - t0) * 1000.0
            answers = [r["content"].strip() for r in res4]
            assert all(r["saw_done"] for r in res4)
            print(f"  [5] Concurrent C=4 SSE OK ({dt:.0f} ms): {answers}", flush=True)

            metrics_json = http_json(f"{base}/metrics?format=json")
            print(f"  [6] GET /metrics?format=json OK: {json.dumps(metrics_json)}", flush=True)
            print("\n[test_live_server] ALL LIVE OPENAI HTTP/SSE + THINKING + TOOLS + VISION TESTS PASSED!")
            return 0
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())
