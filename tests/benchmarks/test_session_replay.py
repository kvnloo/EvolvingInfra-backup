# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""Exercise a replay deadline while the distributed tokenizer is still preparing the input."""
import asyncio
import importlib
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

pytest.importorskip("aiohttp")
from aiohttp import web
from aiohttp.test_utils import TestServer

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks/replay"))
session = importlib.import_module("session_replay")
prepared = importlib.import_module("prepared_replay")


@pytest.mark.parametrize("previous_turn_placed", [False, True])
def test_retention_end_when_first_or_later_prepare_is_cancelled(previous_turn_placed, monkeypatch):
    async def exercise():
        preparing = asyncio.Event()
        release = asyncio.Event()
        placements, ends = [], []
        blocked_turn = int(previous_turn_placed)
        blocked_rid = session.RequestIdentity("robot", 0, blocked_turn).engine_rid

        async def prepare(request):
            rid = (await request.json())["request_id"]
            if rid == blocked_rid:
                preparing.set()
                await release.wait()
            return web.json_response({"request_id": rid})

        async def end(request):
            ends.append(await request.json())
            return web.json_response({"accepted": True, "engine_release_confirmed": False})

        async def stream(backend, endpoint, tokenizer_endpoint, descriptor, *, identity):
            placements.append(identity.engine_rid)
            yield b"data: [DONE]\n\n"

        monkeypatch.setattr(session.Backend, "stream_prepared", stream)
        app = web.Application()
        app.router.add_post("/prepare", prepare)
        app.router.add_post("/kv_sessions/end", end)

        class Writer:
            def emit(self, event):
                pass

        class Client:
            _prepared_replay_installed = True

            def _check_benchmark_admission(self, stage):
                pass

            async def _create_completion_with_connect_retry(self, body, **kwargs):
                return await self._prepared_replay_adapter.create(self, body, **kwargs)

            async def _run_replay_trace(self, item):
                for turn in range(blocked_turn + 1):
                    ident = session.RequestIdentity("robot", 0, turn)
                    body = dict(model="pear", prompt=[7], max_tokens=1, stream=True,
                                extra_headers=ident.headers(), extra_body={"return_token_ids": True})
                    try:
                        response = await self._create_completion_with_connect_retry(
                            body, rid=ident.engine_rid, connect_retry_limit=0)
                        await response.aclose()
                    except asyncio.CancelledError:
                        Writer().emit("REQUEST_FAILED")
                        return

            async def run(self):
                pass

        async with TestServer(app) as server:
            url = str(server.make_url("/")).rstrip("/")
            cfg = prepared.Config(url, url, "pear", "pear", "/weights/pear", True)
            queue = session.install(Client, Writer, cfg, retention_enabled=True,
                                    record=lambda event: None, end_outcomes=("failed",))
            client = Client()
            task = asyncio.create_task(client._run_replay_trace(SimpleNamespace(trace_id="robot")))
            try:
                await asyncio.wait_for(preparing.wait(), 5)
                task.cancel()
                await task
                await queue.close()
            finally:
                release.set()
                await client._prepared_replay_adapter.close()
        assert len(placements) == int(previous_turn_placed)
        assert ends == ([{"agent_id": "robot", "subagent_id": 0}] if previous_turn_placed else [])

    asyncio.run(exercise())
