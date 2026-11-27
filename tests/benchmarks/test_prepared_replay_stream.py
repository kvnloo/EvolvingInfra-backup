# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""The prepared path's stream: native SSE replies read back as the chunks Trie parses."""
import asyncio
import importlib
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("aiohttp")
pytest.importorskip("openai")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks/replay"))
prepared_replay = importlib.import_module("prepared_replay")


def config(incremental):
    return prepared_replay.Config(router_url="http://router:1", tokenizer_url="http://t:1", config_id="pear",
                                  model_name="pear", model_path="/models/pear",
                                  incremental_streaming_output=incremental)


def sse(outputs, *, incremental, prompt=(1, 2, 3), cached=256, finish="length"):
    """Native replies of one generation, one event per output step, then [DONE]."""
    events, done = [], []
    for index, step in enumerate(outputs):
        done += step
        last = index == len(outputs) - 1
        value = {"text": "x" * len(done) if not incremental else "x" * len(step),
                 "output_ids": list(step) if incremental else list(done),
                 "meta_info": {"prompt_tokens": len(prompt), "completion_tokens": len(done), "cached_tokens": cached,
                               "finish_reason": {"type": finish} if last else None}}
        if index == 0:
            value["prompt_token_ids"] = list(prompt)
        events.append(f"data: {json.dumps(value)}\n\n".encode())
    return events + [b"data: [DONE]\n\n"]


async def read(events, incremental):
    async def raw():
        for event in events[1:]:
            yield event

    stream = prepared_replay.CompletionStream(raw(), events[0], config(incremental), "rid_1")
    return [chunk async for chunk in stream]


@pytest.mark.parametrize("incremental", [True, False])
def test_chunks_carry_new_tokens_and_usage_when_finished(incremental):
    chunks = asyncio.run(read(sse([[5, 6], [7], [8, 9]], incremental=incremental), incremental))
    assert [c.choices[0].token_ids for c in chunks] == [[5, 6], [7], [8, 9]]
    assert [c.choices[0].prompt_token_ids for c in chunks] == [[1, 2, 3], None, None]
    assert [c.choices[0].finish_reason for c in chunks] == [None, None, "length"]
    assert [c.usage is None for c in chunks] == [True, True, False]
    usage = chunks[-1].usage
    assert (usage.prompt_tokens, usage.completion_tokens, usage.prompt_tokens_details.cached_tokens) == (3, 5, 256)
    assert "".join(c.choices[0].text for c in chunks) == "xxxxx"


def test_an_aborted_generation_fails():
    with pytest.raises(ValueError, match="aborted"):
        asyncio.run(read(sse([[5], [6]], incremental=True, finish="abort"), True))


def test_trie_reads_the_prepared_stream():
    client_module = pytest.importorskip("trie.client")
    results = pytest.importorskip("trie.results")
    events = sse([[5, 6], [7], [8, 9]], incremental=True)

    async def run():
        client = client_module.Client(endpoint="http://t:1/v1", model="pear", api_key="x", max_retries=0,
                                      replay_output_mode="model", temperature=1.0, top_p=0.95, top_k=-1)

        async def create(request):
            async def raw():
                for event in events[1:]:
                    yield event
            return prepared_replay.CompletionStream(raw(), events[0], config(True), "rid_1")

        client._create_completion = create
        return await client._execute_request([1, 2, 3], 5, stream=True, trace_start=0.0,
                                             stream_acc=results.StreamAccumulator(), return_token_ids=True,
                                             deterministic_sampling=True)

    result = asyncio.run(run())
    assert result.generated_token_ids == [5, 6, 7, 8, 9] and result.prompt_token_ids == [1, 2, 3]
    assert (result.prompt_tokens, result.completion_tokens, result.cached_tokens) == (3, 5, 256)
    assert result.first_token_at_s is not None and len(result.inter_token_latencies_ms) == 3
