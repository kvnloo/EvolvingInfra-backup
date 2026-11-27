import asyncio
import base64
import hashlib
import struct
import sys
import types
import zlib

import pytest

from trie.client import Client, GenerationResult
from trie.types import Generate, ReplayTrace


def test_recorded_images_require_authoritative_prompt_ids():
    with pytest.raises(ValueError, match="authoritative prompt token IDs"):
        Generate(1, recorded_image_data=["a.png"])
    with pytest.raises(ValueError, match="non-empty list"):
        Generate(1, recorded_prompt_token_ids=[1], recorded_image_data=[])


def png(width, height, color=(9, 8, 7)):
    def chunk(kind, body):
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))

    rows = b"".join(b"\x00" + bytes(color) * width for _ in range(height))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


def test_replay_sends_screenshots_as_data_uris_and_expands_the_prompt(tmp_path, monkeypatch):
    shot, inline = png(4, 3), png(2, 5, (1, 2, 3))
    (tmp_path / "shot.png").write_bytes(shot)
    inline_uri = "data:image/png;base64," + base64.b64encode(inline).decode()
    seen = {}

    def expand_image_layout(prompt, layout, config):
        seen.update(prompt=prompt, layout=layout, config=config)
        return prompt + [9, 9], prompt + [7], []

    monkeypatch.setitem(sys.modules, "sglang_image_layout",
                        types.SimpleNamespace(expand_image_layout=expand_image_layout))
    event = Generate(1, recorded_prompt_token_ids=[1, 2],
                     recorded_image_data=["shot.png", inline_uri])
    trace = ReplayTrace("t", [event], metadata={"image_config": {"patch": 14},
                                                "image_root": str(tmp_path)})
    images, expanded, cached = asyncio.run(Client._prepare_replay_images(trace, event, [1, 2]))
    assert images == ["data:image/png;base64," + base64.b64encode(shot).decode(), inline_uri]
    assert (expanded, cached) == ([1, 2, 9, 9], [1, 2, 7])
    # The layout the engine derives from the uploaded bytes.
    assert seen["layout"] == {"version": 1, "config": {"patch": 14}, "images": [
        {"width": 4, "height": 3, "sha256": hashlib.sha256(shot).hexdigest()},
        {"width": 2, "height": 5, "sha256": hashlib.sha256(inline).hexdigest()}]}
    assert seen["config"] == {"patch": 14}


def test_text_events_skip_image_preparation():
    event = Generate(1, recorded_prompt_token_ids=[1])
    trace = ReplayTrace("t", [event])
    assert asyncio.run(Client._prepare_replay_images(trace, event, [1])) == (None, [1], [1])


def test_rows_with_screenshots_pass_the_trace_schema():
    row = {"schema_version": 2, "trace_id": "t",
           "metadata": {"image_config": {"patch_size": 14}, "image_root": "/screens"},
           "events": [{"type": "generate", "max_tokens": 1, "recorded_prompt_token_ids": [1, 2],
                       "recorded_image_data": ["blobs/a.png"]}]}
    trace = ReplayTrace.from_jsonl_row(row)
    assert trace.events[0].recorded_image_data == ["blobs/a.png"]


def test_warm_start_renders_a_message_row_with_the_chat_template(monkeypatch):
    client = Client(endpoint="http://127.0.0.1:9/v1", model="m", api_key="x", max_retries=0,
                    replay_output_mode="model")
    rendered = {}

    class Tokenizer:
        def render_chat(self, messages, **kwargs):
            rendered["messages"] = messages
            return "rendered"

        def encode(self, text):
            return [11, 12, 13]

    async def execute(prompt, max_tokens, **kwargs):
        return types.SimpleNamespace(prompt_token_ids=list(prompt), generated_token_ids=[7])

    monkeypatch.setattr(client, "_require_tokenizer_manager", lambda purpose: Tokenizer())
    monkeypatch.setattr(client, "_execute_with_migration", execute)
    event = Generate(1, recorded_assistant={"role": "assistant", "content": "a"})
    trace = ReplayTrace("putnam", [event])
    messages = [{"role": "user", "content": "q"}]
    actual = asyncio.run(client._send_warmup(
        trace, event, 0, identity_trace_id="putnam", task_identity=None, replay_cycle_id=0,
        request_semaphore=None, prefix_registry=None, stream=False, trace_start=0.0,
        cache_salt=None, routing_key=None, strict_replay=True, block_tokens=None,
        messages=messages))
    assert rendered["messages"] == messages
    assert actual == [11, 12, 13, 7]
    asyncio.run(client._client.close())


Image = pytest.importorskip("PIL.Image")

from trie.image_variants import CopyImages, lsb_variant  # noqa: E402


def noisy_png(width=16, height=12):
    """A PNG with varied pixels, saved like the recorded frames."""
    import io

    image = Image.new("RGB", (width, height))
    image.putdata([((7 * i) % 256, (13 * i) % 256, (29 * i) % 256) for i in range(width * height)])
    out = io.BytesIO()
    image.save(out, format="PNG")
    return out.getvalue()


def pixels(data):
    import io

    with Image.open(io.BytesIO(data)) as image:
        return image.size, image.mode, image.tobytes()


def test_copies_of_an_image_differ_by_one_least_significant_bit():
    original = noisy_png()
    assert lsb_variant(original, 0) is original
    size, mode, raw = pixels(original)
    versions = {0: original}
    for copy in (1, 2, 3):
        variant = lsb_variant(original, copy)
        assert variant == lsb_variant(original, copy)  # deterministic
        vsize, vmode, vraw = pixels(variant)
        assert (vsize, vmode) == (size, mode)
        changed = [i for i, (a, b) in enumerate(zip(raw, vraw)) if a != b]
        assert len(changed) == 1 and raw[changed[0]] ^ vraw[changed[0]] == 1
        versions[copy] = variant
    assert len({hashlib.sha256(v).hexdigest() for v in versions.values()}) == 4


def test_only_lossless_direct_color_images_get_variants():
    with pytest.raises(ValueError, match="lossless PNG"):
        lsb_variant(b"\xff\xd8\xff\xe0 jpeg", 1)
    import io

    palette = io.BytesIO()
    Image.new("P", (4, 4)).save(palette, format="PNG")
    with pytest.raises(ValueError, match="direct-color"):
        lsb_variant(palette.getvalue(), 1)


def test_a_copy_loads_each_image_once(tmp_path, monkeypatch):
    original = noisy_png()
    (tmp_path / "a.png").write_bytes(original)
    reads = []
    real = type(tmp_path).read_bytes
    monkeypatch.setattr(type(tmp_path), "read_bytes", lambda self: reads.append(self.name) or real(self))
    first, second = CopyImages(tmp_path, 0), CopyImages(tmp_path, 1)
    uri0, info0 = first.load(["a.png"])
    assert uri0 == ["data:image/png;base64," + base64.b64encode(original).decode()]
    assert first.load(["a.png", "a.png"])[0] == uri0 * 2
    uri1, info1 = second.load(["a.png"])
    assert uri1 != uri0 and info1[0]["sha256"] != info0[0]["sha256"]
    assert (info1[0]["width"], info1[0]["height"]) == (info0[0]["width"], info0[0]["height"]) == (16, 12)
    assert reads == ["a.png", "a.png"]  # once per copy


def test_episode_copies_send_their_own_images(tmp_path, monkeypatch):
    (tmp_path / "f.png").write_bytes(noisy_png())

    def expand_image_layout(prompt, layout, config):
        return list(prompt), list(prompt), []

    monkeypatch.setitem(sys.modules, "sglang_image_layout",
                        types.SimpleNamespace(expand_image_layout=expand_image_layout))

    class ImageClient(Client):
        def __init__(self, **kwargs):
            super().__init__(endpoint="http://127.0.0.1:1/v1", model="fake", api_key="test",
                             max_retries=0, replay_output_mode="model", **kwargs)
            self.sent = []

        async def _execute_request(self, prompt, max_tokens, **kwargs):
            self.sent.append(kwargs["image_data"])
            return GenerationResult("", len(prompt), max_tokens, 0, prompt_token_ids=list(prompt),
                                    generated_token_ids=[5] * max_tokens)

    trace = ReplayTrace("episode", [Generate(1, recorded_prompt_token_ids=[1, 77, 2],
                                             recorded_image_data=["f.png"])],
                        metadata={"image_config": {"image_token_id": 77}, "image_root": str(tmp_path)})

    def run(**kwargs):
        client = ImageClient(**kwargs)
        result = asyncio.run(client.run([trace, trace, trace], concurrency=3, duration=3, drain_timeout=2,
                                        replay_once=True, strict_replay=True, cache_salt_mode="global"))
        asyncio.run(client._client.close())
        assert result.failed_requests == 0 and len(client.sent) == 3
        return [images[0] for images in client.sent]

    original = "data:image/png;base64," + base64.b64encode(noisy_png()).decode()
    assert run() == [original] * 3
    varied = run(image_copy_variants=True)
    assert original in varied and len(set(varied)) == 3
    # Process 1 of 2 numbers its copies 1, 3, 5: none sends the recorded image.
    assert original not in run(image_copy_variants=True, image_copy_stride=2, image_copy_offset=1)
