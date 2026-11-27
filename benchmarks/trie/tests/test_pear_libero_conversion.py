# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""PEAR LIBERO conversion: token IDs, content-addressed frames, action waits and the chat-turn rebuild."""

import collections
import hashlib
import importlib.util
import json
import random
import struct
import sys
import types
import zlib
from pathlib import Path

import pytest

tokenizers = pytest.importorskip("tokenizers")

from trie.client import _stationary_cut  # noqa: E402
from trie.types import Generate, ReplayTrace, Wait  # noqa: E402

PATH = Path(__file__).resolve().parents[1] / "scripts/convert_pear_libero.py"
SPEC = importlib.util.spec_from_file_location("convert_pear_libero", PATH)
CONVERT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CONVERT)

SPECIALS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|vision_end|>",
            "<|image_pad|>", "<|video_pad|>"]
TOKENS_PER_IMAGE = 4


def make_tokenizer():
    """Byte-level tokenizer with the chat, reasoning and vision tokens of the PEAR checkpoint."""
    alphabet = sorted(tokenizers.pre_tokenizers.ByteLevel.alphabet())
    tok = tokenizers.Tokenizer(tokenizers.models.BPE({ch: i for i, ch in enumerate(alphabet)}, []))
    tok.pre_tokenizer = tokenizers.pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    tok.decoder = tokenizers.decoders.ByteLevel()
    tok.add_special_tokens(SPECIALS)
    tok.add_tokens([tokenizers.AddedToken("<think>", special=False),
                    tokenizers.AddedToken("</think>", special=False)])
    return tok


TOK = make_tokenizer()
IMAGE_PAD = TOK.token_to_id("<|image_pad|>")
END = TOK.token_to_id("<|im_end|>")
CONFIG = {"model_type": "qwen3_5", "image_token_id": IMAGE_PAD,
          "video_token_id": TOK.token_to_id("<|video_pad|>")}


def expand_image_layout(input_ids, layout, config):
    expanded, cached = [], []
    images = iter(layout["images"])
    for token in input_ids:
        if token != config["image_token_id"]:
            expanded.append(token)
            cached.append(token)
            continue
        pad = 10**6 + int(next(images)["sha256"][:6], 16)
        expanded += [token] * TOKENS_PER_IMAGE
        cached += [pad] * TOKENS_PER_IMAGE
    return expanded, cached, []


LAYOUT = types.SimpleNamespace(
    image_config=lambda config, token, processor: {"image_token_id": token, "tokens": TOKENS_PER_IMAGE},
    expand_image_layout=expand_image_layout,
)


@pytest.fixture(autouse=True)
def fake_layout(monkeypatch):
    monkeypatch.setitem(sys.modules, "sglang_image_layout", LAYOUT)


def png(color, width=8, height=8):
    """A solid RGB PNG."""
    def chunk(kind, body):
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))

    rows = b"".join(b"\x00" + bytes(color) * width for _ in range(height))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


def user(state, turn):
    return ("<|im_start|>user\n" + json.dumps(state) + "\n\nThe current camera frames follow."
            f"[agentview]<|vision_start|><|image_pad|><|vision_end|>[wrist t{turn}]"
            "<|vision_start|><|image_pad|><|vision_end|><|im_end|>\n")


def recording(tmp_path, turns=3, episode="ep1", native_steps=36):
    """A PEAR-shaped recording: every prompt extends the previous one by the answer and a user turn."""
    (tmp_path / "frames").mkdir(exist_ok=True)
    text = "<|im_start|>system\nControl the robot.<|im_end|>\n"
    rows, images = [], []
    for turn in range(turns):
        for camera in ("agentview", "wrist"):
            name = f"{episode}_t{turn:03d}_{camera}.png"
            # Turn 1's wrist frame repeats turn 0's: one blob for both.
            color = (turn * 40, 0 if camera == "agentview" else 99, 7) if (turn, camera) != (1, "wrist") \
                else (0, 99, 7)
            (tmp_path / "frames" / name).write_bytes(png(color))
            images.append(f"/inputs/recording/images/{name}")
        text += user({"arm": {"x": turn}}, turn) + "<|im_start|>assistant\n<think>\n"
        reasoning, answer = f"Move the arm by {turn}.\n", "\n\n```json\n{\"arm\": {\"x\": 1}}\n```"
        output = reasoning + "</think>" + answer
        ids = TOK.encode(text, add_special_tokens=False).ids
        rows.append({"id": f"{episode}-t{turn:03d}", "episode": episode, "env": {"suite": "s"},
                     "turn": turn, "text": text, "image_data": list(images),
                     "max_new_tokens": len(TOK.encode(output, add_special_tokens=False).ids) + 1,
                     "prompt_tokens": len(ids) + len(images) * (TOKENS_PER_IMAGE - 1),
                     "finish_reason": {"type": "stop", "matched": END}, "output_text": output})
        text += reasoning.strip() + "\n</think>\n\n" + answer.strip() + "<|im_end|>\n"
    episode_row = {"episode": episode, "env": {"suite": "s"}, "turns": turns + 1, "end": "env",
                   "success": True, "native_steps": native_steps, "outcomes": ["reached"] * turns}
    return rows, episode_row


def convert(tmp_path, rows, episode, **kwargs):
    images = CONVERT.Images(tmp_path / "frames", tmp_path / "blobs")
    return CONVERT.convert_episode(
        rows, episode, tokenizer=TOK, config=CONFIG,
        image_config=LAYOUT.image_config(CONFIG, IMAGE_PAD, {}), layout=LAYOUT, images=images,
        image_root="/runs/images", **kwargs)


def test_turns_keep_recorded_ids_lengths_and_content_addressed_frames(tmp_path):
    rows, episode = recording(tmp_path)
    trace, counts = convert(tmp_path, rows, episode)
    parsed = ReplayTrace.from_jsonl_row(trace)
    generates = [e for e in parsed.events if isinstance(e, Generate)]
    assert [e.recorded_prompt_token_ids for e in generates] == [
        TOK.encode(row["text"], add_special_tokens=False).ids for row in rows]
    assert [e.max_tokens for e in generates] == [row["max_new_tokens"] for row in rows]
    for event, row in zip(generates, rows):
        assert event.recorded_prompt_token_ids.count(IMAGE_PAD) == len(row["image_data"])
        assert len(event.recorded_image_data) == len(row["image_data"])
        for ref, recorded in zip(event.recorded_image_data, row["image_data"]):
            data = (tmp_path / "frames" / Path(recorded).name).read_bytes()
            sha = hashlib.sha256(data).hexdigest()
            assert ref == f"blobs/sha256/{sha[:2]}/{sha[2:]}"
            assert (tmp_path / "blobs" / ref).read_bytes() == data
    # Six frames, one repeated: five blobs.
    assert sum(1 for path in (tmp_path / "blobs").rglob("*") if path.is_file()) == 5
    assert parsed.metadata["image_root"] == "/runs/images"
    assert counts["context_rebuilt_prompts"] == 3 and counts["turns"] == 3


def test_every_turn_is_followed_by_its_action_wait(tmp_path):
    rows, episode = recording(tmp_path, native_steps=36)
    trace, _ = convert(tmp_path, rows, episode)
    kinds = [event["type"] for event in trace["events"]]
    assert kinds == ["generate", "wait"] * 3
    # 36 simulator steps over the 3 executed actions at 20 Hz.
    assert {e["seconds"] for e in trace["events"] if e["type"] == "wait"} == {36 / 3 / 20}
    assert {e["actor"] for e in trace["events"] if e["type"] == "wait"} == {"tool"}
    turns_trace, _ = convert(tmp_path, rows, episode, divisor="turns")
    assert turns_trace["events"][1]["seconds"] == 36 / 4 / 20


def test_timeline_weights_turns_by_recorded_output_and_wait(tmp_path):
    rows, episode = recording(tmp_path)
    trace, _ = convert(tmp_path, rows, episode, nominal_output_token_s=0.5)
    generates = [e for e in trace["events"] if e["type"] == "generate"]
    wait = trace["events"][1]["seconds"]
    t = 0.0
    for event, row in zip(generates, rows):
        assert event["source_t_s"] == pytest.approx(t)
        assert event["source_api_time_s"] == pytest.approx(row["max_new_tokens"] * 0.5)
        t += row["max_new_tokens"] * 0.5 + wait


def test_max_turns_replays_the_first_turns_with_the_full_episode_wait(tmp_path):
    rows, episode = recording(tmp_path, turns=3, native_steps=36)
    trace, _ = convert(tmp_path, rows, episode, max_turns=2)
    assert [e["source_request_id"] for e in trace["events"] if e["type"] == "generate"] == [
        "ep1-t000", "ep1-t001"]
    assert trace["events"][1]["seconds"] == 36 / 3 / 20
    assert trace["metadata"]["pear"]["replayed_turns"] == 2


def test_metadata_selects_the_chat_turn_context(tmp_path):
    rows, episode = recording(tmp_path)
    trace, _ = convert(tmp_path, rows, episode)
    spec = trace["metadata"]["actual_output_context"]
    assert spec["format"] == "chat_turns" and spec["end_token_id"] == END
    assert set(spec["substitute_token_ids"]) == {str(IMAGE_PAD), str(CONFIG["video_token_id"])}
    assert {spec["watched_token_ids"][str(t)] for t in (IMAGE_PAD, TOK.token_to_id("<|vision_start|>"))} == {
        "<|image_pad|>", "<|vision_start|>"}
    assert trace["trace_id"] == "pear-libero/ep1"


@pytest.mark.parametrize("break_it, message", [
    (lambda rows: rows[1].update(prompt_tokens=rows[1]["prompt_tokens"] + 1), "recording engine saw"),
    (lambda rows: rows[1].update(image_data=rows[1]["image_data"][:-1]), "placeholders"),
    (lambda rows: rows[2].update(text=rows[2]["text"].replace("Move the arm by 1.", "Move it.")),
     "does not rebuild|does not extend"),
])
def test_inconsistent_recordings_fail(tmp_path, break_it, message):
    rows, episode = recording(tmp_path)
    break_it(rows)
    # Keep the engine length consistent with an edited text, so only the targeted check fires.
    if "Move it." in rows[2]["text"]:
        ids = TOK.encode(rows[2]["text"], add_special_tokens=False).ids
        rows[2]["prompt_tokens"] = len(ids) + len(rows[2]["image_data"]) * (TOKENS_PER_IMAGE - 1)
    with pytest.raises(ValueError, match=message):
        convert(tmp_path, rows, episode)


def test_frame_size_comes_from_the_png_header(tmp_path):
    assert CONVERT.png_size(png((1, 2, 3), 512, 384), "frame") == (512, 384)
    with pytest.raises(ValueError, match="expected a PNG"):
        CONVERT.png_size(b"GIF89a" + bytes(30), "frame")


def test_wait_divisor_needs_one_executed_action_per_request(tmp_path):
    rows, episode = recording(tmp_path)
    episode["outcomes"] = episode["outcomes"][:-1]
    with pytest.raises(ValueError, match="executed actions"):
        convert(tmp_path, rows, episode)


def test_stationary_start_turn_follows_turn_durations(tmp_path):
    rows, episode = recording(tmp_path, turns=3)
    rows[0]["max_new_tokens"], rows[1]["max_new_tokens"], rows[2]["max_new_tokens"] = 100, 300, 600
    trace, _ = convert(tmp_path, rows, episode, nominal_output_token_s=0.01)
    parsed = ReplayTrace.from_jsonl_row(trace)
    starts = [e.source_t_s for e in parsed.events if isinstance(e, Generate)]
    rng = random.Random(0)
    first_turns = collections.Counter()
    for _ in range(20000):
        cut = _stationary_cut(parsed, rng.random())
        # The replay skips the turns recorded before the cut and starts with the next one.
        first_turns[sum(start < cut for start in starts)] += 1
    wait = trace["events"][1]["seconds"]
    span = starts[-1] + 6.0
    # A cut inside turn k (its output and its wait) starts the robot at turn k + 1.
    expected = {1: (1.0 + wait) / span, 2: (3.0 + wait) / span, 3: 6.0 / span}
    for turn, share in expected.items():
        assert first_turns[turn] / 20000 == pytest.approx(share, abs=0.015)
    assert first_turns[0] == 0


def test_main_writes_selected_episodes_and_a_receipt(tmp_path):
    rows_a, episode_a = recording(tmp_path, episode="epa")
    rows_b, episode_b = recording(tmp_path, episode="epb")
    model = tmp_path / "model"
    model.mkdir()
    TOK.save(str(model / "tokenizer.json"))
    (model / "config.json").write_text(json.dumps(CONFIG))
    (model / "processor_config.json").write_text("{}")
    requests = tmp_path / "requests.jsonl"
    requests.write_text("".join(json.dumps(row) + "\n" for row in rows_a + rows_b))
    episodes = tmp_path / "episodes.jsonl"
    episodes.write_text(json.dumps(episode_a) + "\n" + json.dumps(episode_b) + "\n")
    split = tmp_path / "split.jsonl"
    split.write_text("".join(json.dumps(row) + "\n" for row in rows_b))
    out = tmp_path / "out" / "sealed.jsonl"
    assert CONVERT.main(["--requests", str(requests), "--episodes", str(episodes), "--model-path", str(model),
                         "--image-root", "/runs/images", "--blob-dir", str(tmp_path / "blobs"),
                         "--image-source", str(tmp_path / "frames"), "--select", str(split),
                         "--no-transformers-check", "--output", str(out)]) == 0
    traces = [json.loads(line) for line in out.read_text().splitlines()]
    assert [t["trace_id"] for t in traces] == ["pear-libero/epb"]
    receipt = json.loads(out.with_suffix(".jsonl.receipt.json").read_text())
    assert receipt["counts"]["episodes"] == 1 and receipt["counts"]["turns"] == 3
    assert receipt["output_sha256"] == hashlib.sha256(out.read_bytes()).hexdigest()
    assert receipt["checks"]["chat_turn_context_rebuilds_recorded_prompts"] == 3
    assert all(isinstance(e, (Generate, Wait)) for e in ReplayTrace.from_jsonl_row(traces[0]).events)
