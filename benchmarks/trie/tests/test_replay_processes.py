# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""Several client processes replaying one workload: no two copies share a request ID,
a trajectory prefix or an image version."""

import asyncio
import base64
import hashlib
import io
import os
import sys
import types
from types import SimpleNamespace

import pytest

Image = pytest.importorskip("PIL.Image")

from trie.client import Client, GenerationResult  # noqa: E402
from trie.client_lifecycle import ClientLifecycleWriter  # noqa: E402
from trie.types import Generate, ReplayTrace, Wait, token_ids_sha256  # noqa: E402

PAD = 77


def frame(seed):
    image = Image.new("RGB", (8, 8))
    image.putdata([((seed * 31 + i * 7) % 256, (i * 13) % 256, seed % 256) for i in range(64)])
    out = io.BytesIO()
    image.save(out, format="PNG")
    return out.getvalue()


@pytest.fixture
def workload(tmp_path, monkeypatch):
    for index in range(2):
        (tmp_path / f"f{index}.png").write_bytes(frame(index))

    def expand_image_layout(prompt, layout, config):
        return list(prompt), list(prompt), []

    monkeypatch.setitem(sys.modules, "sglang_image_layout",
                        types.SimpleNamespace(expand_image_layout=expand_image_layout))

    def turn(ids, images):
        return Generate(2, recorded_prompt_token_ids=ids, recorded_prompt_token_count=len(ids),
                        recorded_prompt_token_ids_sha256=token_ids_sha256(ids), recorded_image_data=images)

    p0, p1 = [1, PAD, 2], [1, PAD, 2, 5, 6, 3, PAD, 4]
    return ReplayTrace("pear-libero/e", [turn(p0, ["f0.png"]), Wait(0), turn(p1, ["f0.png", "f1.png"])],
                       metadata={"image_config": {"image_token_id": PAD}, "image_root": str(tmp_path)})


class Process(Client):
    """One client process; the model returns two tokens per request."""

    def __init__(self, index, processes, writer, sent):
        super().__init__(endpoint="http://127.0.0.1:1/v1", model="fake", api_key="test", max_retries=0,
                         seed=index, lifecycle_writer=writer, replay_output_mode="model", temperature=1.0,
                         top_p=0.95, top_k=-1, image_copy_variants=True, image_copy_stride=processes,
                         image_copy_offset=index)
        self._tokenizer_manager = SimpleNamespace(
            regular_token_ids=tuple(range(1000, 2000)),
            random_prefix_tokens=lambda n: tuple(int(b) + 1000 for b in os.urandom(n)))
        self.index, self.sent = index, sent

    async def _execute_request(self, prompt, max_tokens, **kwargs):
        self.sent.append({"process": self.index, "rid": kwargs["rid"], "prefix": tuple(prompt[:10]),
                          "images": [hashlib.sha256(base64.b64decode(uri.split(",", 1)[1])).hexdigest()
                                     for uri in kwargs["image_data"]]})
        return GenerationResult("", len(prompt), max_tokens, 0, prompt_token_ids=list(prompt),
                                generated_token_ids=[8] * max_tokens)


def test_processes_replaying_one_workload_share_no_request_id_prefix_or_image(tmp_path, workload):
    processes, copies, sent = 3, 3, []

    async def run():
        clients = [Process(i, processes,
                           ClientLifecycleWriter(tmp_path / f"lifecycle-{i}.jsonl", "run", "cell", "off", copies),
                           sent)
                   for i in range(processes)]
        results = []
        for client in clients:  # the processes run apart; their identities must still differ
            results.append(await client.run([workload] * copies, concurrency=copies, duration=5, drain_timeout=3,
                                            replay_once=True, strict_replay=True, cache_salt_mode="global",
                                            trajectory_prefix_tokens=10))
            await client._client.close()
        return results

    results = asyncio.run(run())
    assert all(r.failed_requests == 0 and r.completed_model_requests == 2 * copies for r in results)
    assert len(sent) == processes * copies * 2
    rids = [request["rid"] for request in sent]
    assert len(set(rids)) == len(rids)  # request IDs unique over all processes
    # One copy = its prefix; every copy has its own prefix and its own version of every image.
    by_copy = {}
    for request in sent:
        by_copy.setdefault(request["prefix"], []).append(request)
    assert len(by_copy) == processes * copies
    owners = {}
    for prefix, requests in by_copy.items():
        for digest in {d for request in requests for d in request["images"]}:
            owners.setdefault(digest, set()).add(prefix)
    assert all(len(copy_prefixes) == 1 for copy_prefixes in owners.values())
    assert len(owners) == processes * copies * 2  # two frames per copy, none shared
