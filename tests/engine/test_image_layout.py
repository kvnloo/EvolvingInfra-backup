# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""Qwen3.5 image layouts of decoupled_engine/image_layout.py, loaded by path (no Torch).

The HF comparison tests run where transformers and Torch are installed (the engine image).
"""
import base64
import hashlib
import importlib.util
import io
import random
from pathlib import Path

import pytest

PATH = (
    Path(__file__).resolve().parents[2]
    / "evolving_infra/engine/decoupled_engine/image_layout.py"
)
spec = importlib.util.spec_from_file_location("image_layout_under_test", PATH)
il = importlib.util.module_from_spec(spec)
spec.loader.exec_module(il)

IMAGE_TOKEN = 248056
VISION_START, VISION_END = 248053, 248054
# The image fields of PEAR's (mit-han-lab/Qwen3.8-27B-PEAR) config.json and processor_config.json.
MODEL_CONFIG = {"model_type": "qwen3_5", "image_token_id": IMAGE_TOKEN}
PROCESSOR_CONFIG = {
    "image_processor": {
        "image_processor_type": "Qwen2VLImageProcessor",
        "patch_size": 16,
        "merge_size": 2,
        "temporal_patch_size": 2,
        "size": {"longest_edge": 16777216, "shortest_edge": 65536},
        "image_mean": [0.5, 0.5, 0.5],
        "image_std": [0.5, 0.5, 0.5],
        "resample": 3,
    },
    "processor_class": "Qwen3VLProcessor",
}
VISION_CONFIG = {
    "deepstack_visual_indexes": [],
    "depth": 27,
    "hidden_size": 1152,
    "in_channels": 3,
    "intermediate_size": 4304,
    "out_hidden_size": 5120,
    "patch_size": 16,
    "spatial_merge_size": 2,
    "temporal_patch_size": 2,
}
CONFIG = il.image_config(MODEL_CONFIG, IMAGE_TOKEN, PROCESSOR_CONFIG)

# (width, height) -> image_grid_thw of the transformers 5.19 Qwen2VLImageProcessor with PEAR's settings.
GRIDS = {
    (512, 512): (1, 32, 32),  # a trace frame: 256 tokens
    (640, 480): (1, 30, 40),
    (1920, 1080): (1, 68, 120),
    (528, 560): (1, 36, 32),  # 528 / 32 = 16.5 and 560 / 32 = 17.5 round half to even
    (16, 16): (1, 16, 16),  # scaled up to min_pixels
    (300, 20): (1, 6, 62),
    (5000, 4000): (1, 228, 286),  # scaled down to max_pixels
    (33, 4000): (1, 250, 2),
}


def png(width, height, color=(200, 30, 30)):
    from PIL import Image

    out = io.BytesIO()
    Image.new("RGB", (width, height), color).save(out, format="PNG")
    return out.getvalue()


def data_uri(raw):
    return "data:image/png;base64," + base64.b64encode(raw).decode()


def test_checkpoint_settings_freeze_to_the_layout_fields():
    assert CONFIG == {
        "layout_type": "qwen3_5",
        "image_token_id": IMAGE_TOKEN,
        "patch_size": 16,
        "merge_size": 2,
        "temporal_patch_size": 2,
        "min_pixels": 65536,
        "max_pixels": 16777216,
        "image_mean": [0.5, 0.5, 0.5],
        "image_std": [0.5, 0.5, 0.5],
    }
    # The frozen fields (a frontend or router image_config) validate to themselves, and
    # the processor's own entry or a MoE checkpoint gives the same layout.
    assert il.image_config(dict(CONFIG), IMAGE_TOKEN) == CONFIG
    flat = PROCESSOR_CONFIG["image_processor"]
    assert il.image_config({"model_type": "qwen3_5_moe"}, IMAGE_TOKEN, flat) == CONFIG
    # min_pixels / max_pixels override size, as in the processor.
    override = {**flat, "min_pixels": 4096}
    assert il.image_config(MODEL_CONFIG, IMAGE_TOKEN, override)["min_pixels"] == 4096


@pytest.mark.parametrize(
    "change",
    [
        {"patch_size": 16.0},
        {"merge_size": 0},
        {"min_pixels": 1 << 30},
        {"image_std": [0.5, 0.0, 0.5]},
        {"image_mean": [0.5, 0.5]},
        {"layout_type": "kimi_k25_x"},
        {"image_token_id": 1},
    ],
)
def test_invalid_layout_fields_are_rejected(change):
    with pytest.raises(ValueError):
        il.image_config({**CONFIG, **change}, IMAGE_TOKEN)


def test_frozen_fields_must_be_exact():
    extra = {**CONFIG, "resample": 3}
    with pytest.raises(ValueError):
        il.image_config(extra, IMAGE_TOKEN)
    missing = dict(CONFIG)
    del missing["image_std"]
    with pytest.raises(ValueError):
        il.image_config(missing, IMAGE_TOKEN)


@pytest.mark.parametrize("size,grid", sorted(GRIDS.items()))
def test_image_grid_matches_the_processor(size, grid):
    assert il.qwen_image_grid(*size, CONFIG) == grid


def test_extreme_aspect_ratio_is_refused_like_the_processor():
    il.qwen_image_grid(20, 4000, CONFIG)  # ratio 200 is accepted
    with pytest.raises(ValueError):
        il.qwen_image_grid(19, 4000, CONFIG)


def test_vision_work_of_a_trace_frame():
    # 1024 patches of 16x16x2x3 values, 27 blocks of width 1152 / MLP 4304 with full
    # attention over the frame, then 256 merged vectors of 4608 -> 4608 -> 5120.
    patches, dim, inter = 1024, 1152, 4304
    want = (
        2 * patches * 3 * 2 * 16 * 16 * dim
        + 27 * (patches * (8 * dim**2 + 4 * dim * inter) + 4 * patches**2 * dim)
        + 2 * 256 * (4608**2 + 4608 * 5120)
    )
    assert il.qwen_vision_matmul_flops(VISION_CONFIG, 1, 32, 32) == want == 998907052032
    deepstack = {**VISION_CONFIG, "deepstack_visual_indexes": [8, 16, 24]}
    assert il.qwen_vision_matmul_flops(deepstack, 1, 32, 32) == want + 3 * 2 * 256 * (
        4608**2 + 4608 * 5120
    )


def test_prepared_layout_expands_each_placeholder_to_its_image_tokens():
    pytest.importorskip("PIL")
    frames = [png(512, 512), png(512, 512, (0, 90, 200)), png(640, 480)]
    prompt = [1, VISION_START, IMAGE_TOKEN, VISION_END, 2, VISION_START, IMAGE_TOKEN,
              VISION_END, VISION_START, IMAGE_TOKEN, VISION_END, 3]
    layout, expanded, cached, items = il.prepare_image_layout(
        prompt, [data_uri(f) for f in frames], CONFIG
    )
    assert layout == {
        "version": 1,
        "config": CONFIG,
        "images": [
            {"width": 512, "height": 512, "sha256": hashlib.sha256(frames[0]).hexdigest()},
            {"width": 512, "height": 512, "sha256": hashlib.sha256(frames[1]).hexdigest()},
            {"width": 640, "height": 480, "sha256": hashlib.sha256(frames[2]).hexdigest()},
        ],
    }
    assert len(expanded) == len(cached) == len(prompt) - 3 + 256 + 256 + 300
    assert [item["image_grid_thw"] for item in items] == [[1, 32, 32], [1, 32, 32], [1, 30, 40]]
    assert [item["offsets"] for item in items] == [[(2, 257)], [(261, 516)], [(519, 818)]]
    for item in items:
        (start, end), = item["offsets"]
        assert expanded[start - 1] == VISION_START and expanded[end + 1] == VISION_END
        assert set(expanded[start:end + 1]) == {IMAGE_TOKEN}
        assert set(cached[start:end + 1]) == {item["pad_value"]}
        assert item["pad_value"] >= il.MM_PAD_SHIFT_VALUE
    # Pad values follow the file bytes: two different frames of one size differ.
    assert items[0]["pad_value"] != items[1]["pad_value"]
    # The metadata-only side (a decode leg without the files) expands to the same ids.
    assert il.expand_image_layout(prompt, layout, CONFIG) == (expanded, cached, items)


def test_identity_is_the_file_and_the_grid():
    pytest.importorskip("PIL")
    frame = png(512, 512)
    _, _, cached_a, items_a = il.prepare_image_layout([5, IMAGE_TOKEN], [data_uri(frame)], CONFIG)
    _, _, cached_b, items_b = il.prepare_image_layout(
        [7, 8, IMAGE_TOKEN, 9], [base64.b64encode(frame).decode()], CONFIG
    )
    # The same file keeps its pad value at any position, as a data URI or plain Base64.
    assert items_a[0]["pad_value"] == items_b[0]["pad_value"]
    expected = hashlib.sha256(
        b"sglang-qwen3_5-image-layout-v1\0"
        + b'{"image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5],"image_token_id":248056,'
        b'"layout_type":"qwen3_5","max_pixels":16777216,"merge_size":2,"min_pixels":65536,'
        b'"patch_size":16,"temporal_patch_size":2}'
        + hashlib.sha256(frame).digest()
        + b":32:32"
    ).hexdigest()[-16:]
    assert items_a[0]["hash"] == expected
    assert items_a[0]["pad_value"] == il.MM_PAD_SHIFT_VALUE + int(expected, 16) % (1 << 30)


def test_layout_of_another_configuration_is_rejected():
    pytest.importorskip("PIL")
    layout, *_ = il.prepare_image_layout([IMAGE_TOKEN], [data_uri(png(512, 512))], CONFIG)
    other = {**CONFIG, "max_pixels": 1 << 20}
    with pytest.raises(ValueError):
        il.expand_image_layout([IMAGE_TOKEN], layout, other)
    with pytest.raises(ValueError):
        il.expand_image_layout([IMAGE_TOKEN, IMAGE_TOKEN], layout, CONFIG)


def hf_processor():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor

    settings = PROCESSOR_CONFIG["image_processor"]
    return Qwen2VLImageProcessor(
        **{k: v for k, v in settings.items() if k != "image_processor_type"}
    )


def test_grids_equal_the_hf_processor_on_many_sizes():
    processor = hf_processor()
    from PIL import Image

    rng = random.Random(20261124)
    sizes = set(GRIDS) | {(rng.randint(1, 3000), rng.randint(1, 3000)) for _ in range(300)}
    sizes |= {(w, h) for w in (31, 32, 48, 80, 255, 256, 257, 4096) for h in (17, 48, 300, 1999)}
    checked = 0
    for width, height in sorted(sizes):
        if max(width, height) / min(width, height) > 200:
            continue
        image = Image.new("RGB", (width, height), (10, 20, 30))
        grid = processor(images=[image], return_tensors="pt")["image_grid_thw"][0].tolist()
        assert tuple(grid) == il.qwen_image_grid(width, height, CONFIG), (width, height)
        checked += 1
    assert checked > 300


def test_mrope_positions_equal_hf_get_rope_index():
    """Positions from the layout alone (offsets and grids) equal Qwen3.5's get_rope_index."""
    pytest.importorskip("PIL")
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from types import SimpleNamespace

    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Model

    frames = [png(512, 512), png(640, 480), png(300, 20)]
    prompt = [7] * 5 + [VISION_START, IMAGE_TOKEN, VISION_END] + [8] * 3
    prompt += [VISION_START, IMAGE_TOKEN, VISION_END, VISION_START, IMAGE_TOKEN, VISION_END, 9]
    _, expanded, _, items = il.prepare_image_layout(prompt, [data_uri(f) for f in frames], CONFIG)
    stub = SimpleNamespace(config=SimpleNamespace(vision_config=SimpleNamespace(spatial_merge_size=2)))
    stub.get_vision_position_ids = lambda *a, **k: Qwen3_5Model.get_vision_position_ids(stub, *a, **k)
    ids = torch.tensor([expanded])
    types = (ids == IMAGE_TOKEN).int()
    grids = torch.tensor([item["image_grid_thw"] for item in items])
    want, want_delta = Qwen3_5Model.get_rope_index(stub, ids, types, image_grid_thw=grids)
    got, got_delta = il.qwen_mrope_positions(len(expanded), items, CONFIG)
    assert [list(axis) for axis in got] == want[:, 0].tolist()
    assert got_delta == int(want_delta.item())
