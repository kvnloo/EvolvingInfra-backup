# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""The SGLang /generate transport against a fake server: request bodies, streams, replay."""

import asyncio
import base64
import json
import struct
import sys
import types
import zlib

import httpx
import pytest

from trie.client import Client, RequestAborted
from trie.client_lifecycle import ClientLifecycleWriter
from trie.native_generate import NativeGenerate, generate_body
from trie.results import StreamAccumulator
from trie.types import Generate, ReplayTrace, Wait, token_ids_sha256

END, PAD, IMAGE_TOKENS = 9, 77, 3


def png():
    def chunk(kind, body):
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))

    rows = b"".join(b"\x00" + bytes((1, 2, 3)) * 4 for _ in range(4))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 4, 4, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


class FakeGenerate:
    """A /generate server: streams cumulative (or incremental) output_ids and meta_info."""

    def __init__(self, outputs, *, echo=True, incremental=False, cached=None, status=200, finish="length"):
        self.outputs, self.echo, self.incremental = list(outputs), echo, incremental
        self.cached, self.status, self.finish = list(cached or []), status, finish
        self.bodies, self.headers = [], []

    def expanded(self, body):
        ids = body.get("input_ids") or []
        return [t for token in ids for t in ([token] * IMAGE_TOKENS if token == PAD else [token])]

    def __call__(self, request: httpx.Request):
        assert request.url.path == "/generate"
        body = json.loads(request.content)
        self.bodies.append(body)
        self.headers.append(dict(request.headers))
        if self.status != 200:
            return httpx.Response(self.status, text="refused")
        output = self.outputs.pop(0)
        prompt = self.expanded(body)
        cached = self.cached.pop(0) if self.cached else 0

        def reply(ids, n, finish):
            value = {"text": "x" * n, "output_ids": ids,
                     "meta_info": {"id": body.get("rid"), "prompt_tokens": len(prompt), "completion_tokens": n,
                                   "cached_tokens": cached,
                                   "finish_reason": {"type": finish} if finish else None}}
            if self.echo and body.get("return_prompt_token_ids"):
                value["prompt_token_ids"] = prompt
            return value

        if not body["stream"]:
            return httpx.Response(200, json=reply(output, len(output), self.finish))
        events = []
        for n in range(1, len(output) + 1):
            ids = output[n - 1:n] if self.incremental else output[:n]
            events.append(reply(ids, n, self.finish if n == len(output) else None))
        text = "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"
        return httpx.Response(200, content=text.encode(), headers={"content-type": "text/event-stream"})


def client_with(server, **kwargs):
    client = Client(endpoint="http://gateway:30900/v1", model="pear", api_key="x", max_retries=0,
                    replay_output_mode="model", temperature=1.0, top_p=0.95, top_k=-1,
                    transport="sglang_generate", **kwargs)
    client._native = NativeGenerate("http://gateway:30900/v1", timeout=30,
                                    http=httpx.AsyncClient(transport=httpx.MockTransport(server)))
    return client


def test_body_carries_ids_images_sampling_and_rid():
    request = {"model": "pear", "prompt": [1, PAD, 2], "max_tokens": 5, "stream": True,
               "stream_options": {"include_usage": True}, "temperature": 1.0, "top_p": 0.95,
               "extra_body": {"ignore_eos": True, "top_k": -1, "image_data": ["data:image/png;base64,AA=="],
                              "return_token_ids": True, "return_cached_tokens_details": True, "rid": "r1"},
               "extra_headers": {"X-SMG-Routing-Key": "k"}}
    assert generate_body(request) == {
        "input_ids": [1, PAD, 2], "image_data": ["data:image/png;base64,AA=="], "rid": "r1",
        "sampling_params": {"max_new_tokens": 5, "temperature": 1.0, "top_p": 0.95, "top_k": -1,
                            "ignore_eos": True, "skip_special_tokens": False},
        "stream": True, "return_prompt_token_ids": True}
    assert generate_body({"prompt": "hi", "max_tokens": 1, "extra_body": {"cache_salt": "s"}})["extra_key"] == "s"
    with pytest.raises(ValueError, match="unsupported request extensions"):
        generate_body({**request, "extra_body": {"forced_output_token_ids": [1]}})


@pytest.mark.parametrize("incremental", [False, True])
@pytest.mark.parametrize("echo", [True, False])
def test_stream_reads_tokens_timing_and_cache_hits(incremental, echo):
    server = FakeGenerate([[5, 6, 7, END]], incremental=incremental, echo=echo, cached=[256])
    client = client_with(server)

    async def run():
        result = await client._execute_request([1, 2, 3], 4, stream=True, trace_start=0.0,
                                               stream_acc=StreamAccumulator(), return_token_ids=True,
                                               deterministic_sampling=True, rid="rid-1")
        await client._native.http.aclose()
        return result

    result = asyncio.run(run())
    assert result.generated_token_ids == [5, 6, 7, END]
    assert result.prompt_token_ids == ([1, 2, 3] if echo else None)
    assert (result.prompt_tokens, result.completion_tokens, result.cached_tokens) == (3, 4, 256)
    assert result.first_token_at_s is not None and len(result.inter_token_latencies_ms) == 3
    assert server.bodies[0]["sampling_params"]["top_k"] == -1 and server.bodies[0]["rid"] == "rid-1"


def test_refused_or_unfinished_requests_fail():
    async def run(server):
        client = client_with(server)
        try:
            return await client._execute_request([1], 2, stream=True, trace_start=0.0,
                                                 stream_acc=StreamAccumulator(), return_token_ids=True)
        finally:
            await client._native.http.aclose()

    with pytest.raises(ValueError, match="HTTP 422"):
        asyncio.run(run(FakeGenerate([[5, 6]], status=422)))
    unfinished = FakeGenerate([[5, 6]], finish=None)
    with pytest.raises(ValueError, match="without a finish reason"):
        asyncio.run(run(unfinished))
    with pytest.raises(RequestAborted) as aborted:
        asyncio.run(run(FakeGenerate([[5, 6]], finish="abort")))
    assert aborted.value.generated_token_ids == [5, 6]


def trace_with_images(tmp_path):
    (tmp_path / "f0.png").write_bytes(png())
    (tmp_path / "f1.png").write_bytes(png())

    def turn(ids, length, images):
        return Generate(length, recorded_prompt_token_ids=ids, recorded_prompt_token_count=len(ids),
                        recorded_prompt_token_ids_sha256=token_ids_sha256(ids), recorded_image_data=images)

    p0 = [1, PAD, 2]
    p1 = p0 + [40, 41, END] + [3, PAD, 4]
    return ReplayTrace("pear-libero/e", [turn(p0, 2, ["f0.png"]), Wait(0), turn(p1, 3, ["f0.png", "f1.png"])],
                       metadata={"image_config": {"image_token_id": PAD}, "image_root": str(tmp_path),
                                 "actual_output_context": {"format": "chat_turns", "end_token_id": END}})


@pytest.fixture
def layout(monkeypatch):
    def expand_image_layout(prompt, layout, config):
        expanded = [t for token in prompt for t in ([token] * IMAGE_TOKENS if token == PAD else [token])]
        return expanded, expanded, []

    monkeypatch.setitem(sys.modules, "sglang_image_layout",
                        types.SimpleNamespace(expand_image_layout=expand_image_layout))


@pytest.mark.parametrize("echo", [True, False])
def test_replay_through_generate_splices_output_ids_and_records_cache_hits(tmp_path, layout, echo):
    server = FakeGenerate([[60, 61], [62, END, 63]], echo=echo, cached=[0, 5])
    writer = ClientLifecycleWriter(tmp_path / "events.jsonl", "run", "cell", "off", 1)
    client = client_with(server, lifecycle_writer=writer, replay_context_mode="actual_output")
    trace = trace_with_images(tmp_path)
    result = asyncio.run(client.run([trace], concurrency=1, duration=5, drain_timeout=3, replay_once=True,
                                    strict_replay=True, cache_salt_mode="global", stream=True))
    asyncio.run(client._native.http.aclose())
    assert result.failed_requests == 0 and result.completed_model_requests == 2
    first, second = server.bodies
    # The next prompt is the previous prompt plus the generated IDs, closed by <end>, then the
    # recorded user turn: no text is re-tokenized.
    assert first["input_ids"] == [1, PAD, 2]
    assert second["input_ids"] == [1, PAD, 2] + [60, 61, END] + [3, PAD, 4]
    uri = "data:image/png;base64," + base64.b64encode(png()).decode()
    assert first["image_data"] == [uri] and second["image_data"] == [uri, uri]
    assert {json.dumps(b["sampling_params"], sort_keys=True) for b in server.bodies} == {json.dumps(
        {"max_new_tokens": n, "temperature": 1.0, "top_p": 0.95, "top_k": -1, "ignore_eos": True,
         "skip_special_tokens": False}, sort_keys=True) for n in (2, 3)}
    assert first["rid"] != second["rid"] and all(b["stream"] for b in server.bodies)
    done = [json.loads(line)["attrs"] for line in writer.output_path.read_text().splitlines()
            if json.loads(line)["event"] == "CLIENT_COMPLETE"]
    assert [a["cached_prompt_tokens"] for a in done] == [0, 5]
    assert [a["completion_tokens"] for a in done] == [2, 3]


def test_a_wrong_prompt_length_without_echo_fails(tmp_path, layout):
    class Short(FakeGenerate):
        def expanded(self, body):
            return super().expanded(body)[:-1]

    server = Short([[60, 61], [62, END, 63]], echo=False)
    client = client_with(server, replay_context_mode="actual_output")
    result = asyncio.run(client.run([trace_with_images(tmp_path)], concurrency=1, duration=5, drain_timeout=3,
                                    replay_once=True, strict_replay=True, cache_salt_mode="global", stream=True))
    asyncio.run(client._native.http.aclose())
    assert result.failed_requests == 1 and result.completed_model_requests == 0
