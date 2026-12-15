# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""Frontend p_image_dedup: a prefill leg gets each image once per prefill worker; the rest travel as layout metadata."""
import asyncio
import base64
import io

import pytest

from evolving_infra.router.frontend import _engine
from test_distributed_tokenizer import body, identity
from test_distributed_tokenizer_pd import (HAS_IMAGE_LAYOUT, NO_IMAGE_LAYOUT, QWEN_PROCESSOR, delivered, harness,
                                           plan)

IMAGE_TOKEN = 248056


def frame(color):
    from PIL import Image
    out = io.BytesIO()
    Image.new("RGB", (512, 512), color).save(out, format="PNG")
    return "data:image/png;base64," + base64.b64encode(out.getvalue()).decode()


def ids_for(n):
    ids = [1]
    for _ in range(n):
        ids += [248053, IMAGE_TOKEN, 248054, 2]
    return ids


@pytest.mark.skipif(not HAS_IMAGE_LAYOUT, reason=NO_IMAGE_LAYOUT)
def test_prefill_leg_gets_only_images_not_yet_sent_to_its_worker():
    image_cfg = _engine.image_layout().image_config({"model_type": "qwen3_5"}, IMAGE_TOKEN, QWEN_PROCESSOR)
    red, blue, green = frame("red"), frame("blue"), frame("green")

    async def scenario():
        async with harness(image_config=image_cfg, public_url="http://t", p_image_dedup=True,
                           tokens=ids_for(3)) as (service, api, base, seen, events):
            async def run(images):
                req = body()
                req["input"] = {"input_ids": ids_for(len(images)), "image_data": images}
                response = await api.post("/prepare", json=req)
                assert response.status_code == 200, response.text
                info = response.json()
                result = await api.post("/forward_pd", json=plan(info, base))
                assert result.status_code == 200, result.text
                p_body = [value for path, value in seen if path == "/p/generate"][-1]
                d_body = [value for path, value in seen if path == "/d/generate"][-1]
                return info, p_body, d_body

            # First turn: every image is new to the prefill worker.
            _, p1, d1 = await run([red, blue])
            assert p1["image_data"] == [red, blue] and "prepared_image_indices" not in p1
            assert "image_data" not in d1
            # Next turn of the session: only the new frame is uploaded.
            info2, p2, d2 = await run([red, blue, green])
            assert p2["image_data"] == [green] and p2["prepared_image_indices"] == [2]
            assert p2["prepared_image_layout"] == d2["prepared_image_layout"]
            assert len(p2["prepared_image_layout"]["images"]) == 3
            assert p2["prepared_image_source"]["ref"] == info2["ref"]
            assert "image_data" not in d2
            assert (service.p_images_uploaded, service.p_images_omitted) == (3, 2)
            await delivered(lambda: not service.pd_exchanges)
            assert service.upload_bytes == 0
    asyncio.run(scenario())


@pytest.mark.skipif(not HAS_IMAGE_LAYOUT, reason=NO_IMAGE_LAYOUT)
def test_omitted_images_stay_recoverable_while_the_prefill_runs():
    from aiohttp import web
    image_cfg = _engine.image_layout().image_config({"model_type": "qwen3_5"}, IMAGE_TOKEN, QWEN_PROCESSOR)
    red, blue = frame("red"), frame("blue")

    async def scenario():
        entered, finish = asyncio.Event(), asyncio.Event()
        state = {"calls": 0}

        async def prefill(req, value):
            state["calls"] += 1
            if state["calls"] == 2:
                entered.set()
                await finish.wait()
            return web.json_response({"text": "p", "meta_info": {"finish_reason": {"type": "length"}}})

        async with harness(prefill=prefill, image_config=image_cfg, public_url="http://t", p_image_dedup=True,
                           tokens=ids_for(2)) as (service, api, base, seen, events):
            for images in ([red], [red, blue]):
                req = body()
                req["input"] = {"input_ids": ids_for(len(images)), "image_data": images}
                info = (await api.post("/prepare", json=req)).json()
                task = asyncio.create_task(api.post("/forward_pd", json=plan(info, base)))
                if len(images) == 1:
                    assert (await task).status_code == 200
            await entered.wait()
            p_body = [value for path, value in seen if path == "/p/generate"][-1]
            assert p_body["prepared_image_indices"] == [1]
            # The omitted image 0 is served to the worker from the full input.
            omitted = await api.post("/image", json={**identity(info), "image_index": 0})
            assert omitted.status_code == 200
            assert omitted.content == base64.b64decode(red.split(",", 1)[1])
            finish.set()
            assert (await task).status_code == 200
    asyncio.run(scenario())


def test_images_sent_record_is_per_worker_and_bounded():
    from types import SimpleNamespace
    from evolving_infra.router.frontend.server import TokenizerService
    service = SimpleNamespace(p_images_sent=__import__("collections").OrderedDict(),
                              p_images_lock=__import__("threading").Lock(),
                              p_images_uploaded=0, p_images_omitted=0, P_IMAGES_SENT_MAX=3)
    send = lambda endpoint, hashes: TokenizerService.p_images_to_send(service, endpoint, hashes)
    assert send("p1", ["a", "b"]) == [0, 1]
    assert send("p1", ["a", "b", "c"]) == [2]
    assert send("p2", ["a"]) == [0]                      # another worker has not seen it
    assert send("p1", ["d", "d"]) == [0, 1]              # both copies of a new image
    assert "a" not in {h for (e, h) in service.p_images_sent if e == "p1"}  # oldest evicted
    assert send("p1", ["a"]) == [0]
