# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""Qwen3.5 images with a prepared layout in the engine: processor legs, recovery, vision work.

Needs the engine (decoupled-engine), Torch and transformers; skipped otherwise.
"""
import asyncio
import base64
import hashlib
import io
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("decoupled_engine")
from PIL import Image  # noqa: E402
from transformers.models.qwen2_vl.image_processing_qwen2_vl import (  # noqa: E402
    Qwen2VLImageProcessor,
)
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Model  # noqa: E402

from decoupled_engine import image_layout as il  # noqa: E402
from decoupled_engine.srt.managers import mm_schedule  # noqa: E402
from decoupled_engine.srt.managers.schedule_batch import (  # noqa: E402
    Modality,
    MultimodalDataItem,
)
from decoupled_engine.srt.mem_cache.multimodal_cache import EmbeddingResult  # noqa: E402
from decoupled_engine.srt.models.qwen3_vl import (  # noqa: E402
    Qwen3VLForConditionalGeneration,
)
from decoupled_engine.srt.multimodal.processors import qwen_vl  # noqa: E402

IMAGE, START, END, VIDEO = 248056, 248053, 248054, 248057
MIB = 1 << 20
SETTINGS = {
    "patch_size": 16,
    "merge_size": 2,
    "temporal_patch_size": 2,
    "size": {"shortest_edge": 65536, "longest_edge": 16777216},
    "image_mean": [0.5, 0.5, 0.5],
    "image_std": [0.5, 0.5, 0.5],
}
VISION = SimpleNamespace(
    deepstack_visual_indexes=[], depth=27, hidden_size=1152, in_channels=3,
    intermediate_size=4304, out_hidden_size=5120, patch_size=16, spatial_merge_size=2,
    temporal_patch_size=2,
)
HF = Qwen2VLImageProcessor(**SETTINGS)
CONFIG = il.image_config({"model_type": "qwen3_5"}, IMAGE, qwen_vl.qwen_processor_settings(HF))
PROMPT = [9, 9, START, IMAGE, END, 7, START, IMAGE, END, 5]


def png(width, height, color):
    out = io.BytesIO()
    Image.new("RGB", (width, height), color).save(out, format="PNG")
    return out.getvalue()


FILES = [png(512, 512, (200, 20, 20)), png(640, 480, (20, 200, 20))]
UPLOADS = [base64.b64encode(raw).decode() for raw in FILES]
LAYOUT, EXPANDED, CACHED, ITEMS = il.prepare_image_layout(PROMPT, UPLOADS, CONFIG)


class Owner:
    """An image owner (the frontend's /image) serving FILES by image_index."""

    def __enter__(self):
        files, self.bodies = FILES, []
        bodies = self.bodies

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                bodies.append(body)
                raw = files[body["image_index"]]
                self.send_response(200)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.source = {"endpoint": f"http://127.0.0.1:{self.server.server_port}/image", "ref": "r1"}
        return self

    def __exit__(self, *exc):
        self.server.shutdown()


def processor():
    """A Qwen3.5 processor with the checkpoint's image settings, preprocessing on CPU."""
    proc = object.__new__(qwen_vl.QwenVLImageProcessor)
    proc.model_type = "qwen3_5"
    proc._spatial_merge_size = 2
    proc._vision_config = VISION
    proc.prepared_image_config = CONFIG
    proc.prepared_image_error = ""
    proc.vision_start_token_id, proc.vision_end_token_id = START, END
    proc.mm_tokens = SimpleNamespace(image_token_id=IMAGE, video_token_id=VIDEO, audio_token_id=None)
    proc._prepare_mm_items_for_transport = lambda items: items
    proc._mark_cuda_ipc_features_for_deferred_reconstruction = lambda items: None
    # Without the preprocess cache: the processor snapshots and decodes each upload
    # itself; the HF processor stands in for the engine's preprocessing batch.
    proc.mm_preprocess_cache = SimpleNamespace(enabled=False)
    proc.io_executor = ThreadPoolExecutor(2)

    async def preprocess(entries):
        out = []
        for entry in entries:
            result = HF(images=[entry.media], return_tensors="pt")
            out.append(SimpleNamespace(feature=result["pixel_values"],
                                       model_specific_data={"image_grid_thw": result["image_grid_thw"]}))
        return out

    proc._run_preprocess_and_build_artifact_batch = preprocess
    return proc


def request(**fields):
    base = {"prepared_image_layout": LAYOUT, "prepared_image_source": None, "kv_import": None,
            "video_data": None, "audio_data": None, "mm_content_hashes": None}
    return SimpleNamespace(**{**base, **fields})


def run(proc, image_data, req, ids=PROMPT):
    return asyncio.run(proc.process_mm_data_async(image_data=image_data, input_text=list(ids),
                                                  request_obj=req))


def hf_positions():
    stub = SimpleNamespace(config=SimpleNamespace(vision_config=SimpleNamespace(spatial_merge_size=2)))
    stub.get_vision_position_ids = lambda *a, **k: Qwen3_5Model.get_vision_position_ids(stub, *a, **k)
    ids = torch.tensor([EXPANDED])
    grids = torch.tensor([item["image_grid_thw"] for item in ITEMS])
    return Qwen3_5Model.get_rope_index(stub, ids, (ids == IMAGE).int(), image_grid_thw=grids)


def test_processor_settings_freeze_to_the_checkpoint_layout():
    # The engine reads the settings from its loaded processor; the frontend and the
    # router take the checkpoint's processor_config.json. Both give one layout.
    assert CONFIG == il.image_config({"model_type": "qwen3_5"}, IMAGE, {"image_processor": SETTINGS})
    assert CONFIG["min_pixels"] == 65536 and CONFIG["max_pixels"] == 16777216


def test_prefill_leg_expands_by_the_layout_with_hf_positions():
    out = run(processor(), UPLOADS, request())
    assert out.input_ids == EXPANDED and out.padded_input_ids == CACHED
    want, want_delta = hf_positions()
    assert torch.equal(out.mrope_positions, want[:, 0])
    assert out.mrope_position_delta.tolist() == want_delta.tolist()
    for item, data, raw in zip(out.mm_items, ITEMS, FILES):
        assert item.hash == int(data["hash"], 16) and item.pad_value == data["pad_value"]
        assert item.pad_values is None and item.offsets == data["offsets"]
        pixels = HF(images=[Image.open(io.BytesIO(raw))], return_tensors="pt")["pixel_values"]
        assert torch.equal(item.feature, pixels)
        t, h, w = data["image_grid_thw"]
        assert item.model_specific_data[qwen_vl.VISION_WORK_KEY] == il.qwen_vision_matmul_flops(VISION, t, h, w)
    assert out.mm_items[0].model_specific_data["original_image_data"] == UPLOADS


def test_decode_leg_without_pixels_gets_the_same_ids_and_positions():
    prefill = run(processor(), UPLOADS, request())
    with Owner() as owner:
        decode = run(processor(), None, request(prepared_image_source=owner.source, kv_import={"x": 1}))
        assert owner.bodies == []  # an imported KV needs no pixels
    assert decode.input_ids == prefill.input_ids
    assert decode.padded_input_ids == prefill.padded_input_ids
    assert torch.equal(decode.mrope_positions, prefill.mrope_positions)
    assert torch.equal(decode.mrope_position_delta, prefill.mrope_position_delta)
    for i, item in enumerate(decode.mm_items):
        assert item.feature is None
        assert item.model_specific_data["prepared_image_source"] == {**owner.source, "image_index": i}
        assert item.model_specific_data["sha256"] == LAYOUT["images"][i]["sha256"]


def test_leg_without_pixels_or_import_fetches_them_from_the_owner():
    prefill = run(processor(), UPLOADS, request())
    with Owner() as owner:
        fetched = run(processor(), None, request(prepared_image_source=owner.source))
        assert [body["image_index"] for body in owner.bodies] == [0, 1]
        assert all(body["ref"] == "r1" and "endpoint" not in body for body in owner.bodies)
    for a, b in zip(fetched.mm_items, prefill.mm_items):
        assert torch.equal(a.feature, b.feature)


def test_compact_decode_import_restores_the_prefill_positions(monkeypatch):
    from decoupled_engine.srt.managers.schedule_batch import MultimodalInputs

    monkeypatch.setenv("SGLANG_PEAR_COMPACT_DECODE_INPUT", "1")
    prefill = run(processor(), UPLOADS, request())
    with Owner() as owner:
        decode = run(processor(), None, request(prepared_image_source=owner.source, kv_import={"x": 1}))
    assert decode.mrope_positions is None
    assert decode.prepared_mrope_length == len(EXPANDED)
    assert decode.padded_input_ids == CACHED
    assert torch.equal(decode.mrope_position_delta, prefill.mrope_position_delta)
    sched_inputs = MultimodalInputs.from_processor_output(decode)
    assert sched_inputs.mrope_positions is None
    assert torch.equal(sched_inputs.materialize_prepared_mrope(), prefill.mrope_positions)
    assert sched_inputs.materialize_prepared_mrope() is sched_inputs.mrope_positions


def test_images_that_differ_from_the_layout_are_rejected():
    swapped = [UPLOADS[1], UPLOADS[0]]
    with pytest.raises(ValueError, match="differ from their prepared layout"):
        run(processor(), swapped, request())
    with pytest.raises(ValueError, match="differ in count"):
        run(processor(), UPLOADS[:1], request())
    hashes = ["sha256:" + hashlib.sha256(raw).hexdigest() for raw in reversed(FILES)]
    with pytest.raises(ValueError, match="mm_content_hashes"):
        run(processor(), UPLOADS, request(mm_content_hashes=hashes))
    with pytest.raises(ValueError):  # no pixels and no owner to fetch them from
        run(processor(), None, request())
    with pytest.raises(ValueError):  # text input instead of the original token ids
        asyncio.run(processor().process_mm_data_async(image_data=UPLOADS, input_text="x",
                                                       request_obj=request()))
    unavailable = processor()
    unavailable.prepared_image_config = None
    unavailable.prepared_image_error = "no layout"
    with pytest.raises(ValueError, match="no layout"):
        run(unavailable, UPLOADS, request())


def test_recovery_fetches_checks_and_preprocesses_the_originals():
    with Owner() as owner:
        decode = run(processor(), None, request(prepared_image_source=owner.source, kv_import={"x": 1}))
        qwen_vl.materialize_prepared_images(decode.mm_items, processor=SimpleNamespace(image_processor=HF))
        assert [body["image_index"] for body in owner.bodies] == [0, 1]
    for item, raw in zip(decode.mm_items, FILES):
        pixels = HF(images=[Image.open(io.BytesIO(raw))], return_tensors="pt")["pixel_values"]
        assert torch.equal(item.feature, pixels)


def test_a_prefill_keeps_its_uploads_and_their_recovery_needs_no_owner(tmp_path, monkeypatch):
    monkeypatch.setenv("SGLANG_PEAR_IMAGE_CACHE_DIR", str(tmp_path))
    proc = processor()
    run(proc, UPLOADS, request())
    proc.io_executor.shutdown(wait=True)
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(
        hashlib.sha256(raw).hexdigest() for raw in FILES)
    with Owner() as owner:
        decode = run(processor(), None, request(prepared_image_source=owner.source, kv_import={"x": 1}))
        qwen_vl.materialize_prepared_images(decode.mm_items, processor=SimpleNamespace(image_processor=HF))
        assert owner.bodies == []
    for item, raw in zip(decode.mm_items, FILES):
        pixels = HF(images=[Image.open(io.BytesIO(raw))], return_tensors="pt")["pixel_values"]
        assert torch.equal(item.feature, pixels)


def test_a_fetched_image_is_kept_and_a_damaged_file_is_fetched_again(tmp_path, monkeypatch):
    monkeypatch.setenv("SGLANG_PEAR_IMAGE_CACHE_DIR", str(tmp_path))
    with Owner() as owner:
        decode = run(processor(), None, request(prepared_image_source=owner.source, kv_import={"x": 1}))
        qwen_vl.materialize_prepared_images(decode.mm_items, processor=SimpleNamespace(image_processor=HF))
        assert [body["image_index"] for body in owner.bodies] == [0, 1]
        (tmp_path / hashlib.sha256(FILES[0]).hexdigest()).write_bytes(b"not the image")
        again = run(processor(), None, request(prepared_image_source=owner.source, kv_import={"x": 1}))
        qwen_vl.materialize_prepared_images(again.mm_items, processor=SimpleNamespace(image_processor=HF))
        assert [body["image_index"] for body in owner.bodies] == [0, 1, 0]
    assert (tmp_path / hashlib.sha256(FILES[0]).hexdigest()).read_bytes() == FILES[0]
    for a, b in zip(again.mm_items, decode.mm_items):
        assert torch.equal(a.feature, b.feature)


def test_the_kept_images_stay_within_their_size_bound(tmp_path):
    for i in range(10):
        (tmp_path / f"{i:064x}").write_bytes(bytes(100))
        os.utime(tmp_path / f"{i:064x}", (i, i))
    qwen_vl._bound_image_cache(str(tmp_path), 500)
    assert sorted(p.name for p in tmp_path.iterdir()) == [f"{i:064x}" for i in range(6, 10)]


def test_recovery_rejects_a_file_or_processor_that_differs():
    with Owner() as owner:
        decode = run(processor(), None, request(prepared_image_source=owner.source, kv_import={"x": 1}))
        decode.mm_items[0].model_specific_data["sha256"] = "0" * 64
        with pytest.raises(ValueError, match="identity"):
            qwen_vl.materialize_prepared_images(decode.mm_items[:1], processor=HF)
        other = Qwen2VLImageProcessor(**{**SETTINGS, "size": {"shortest_edge": 4096, "longest_edge": 16777216}})
        with pytest.raises(ValueError, match="differs from the prepared layout"):
            qwen_vl.materialize_prepared_images(decode.mm_items[1:], processor=other)


def test_vision_work_counts_only_the_images_the_tower_encodes():
    """A cached image embedding contributes no vision work; the encoded one contributes its own."""
    mm_schedule.init_mm_embedding_cache(1 << 30)
    items = []
    for data, raw in zip(ITEMS, FILES):
        item = MultimodalDataItem(
            modality=Modality.IMAGE, hash=int(data["hash"], 16), pad_value=data["pad_value"],
            offsets=data["offsets"],
            feature=HF(images=[Image.open(io.BytesIO(raw))], return_tensors="pt")["pixel_values"],
            model_specific_data={"image_grid_thw": torch.tensor([data["image_grid_thw"]]),
                                 qwen_vl.VISION_WORK_KEY: 1000 + len(items)},
        )
        items.append(item)
    hidden = 8
    tokens = [len(data["types"]) for data in ITEMS]
    mm_schedule.embedding_cache.set(items[0].hash, EmbeddingResult(embedding=torch.ones(tokens[0], hidden)))
    model = SimpleNamespace(language_model_only=False, visual=object())
    model._get_visual_feature = lambda encoded, grid: torch.zeros(
        sum(int(g.prod()) // 4 for g in grid), hidden)
    encoder = Qwen3VLForConditionalGeneration.get_image_feature.__get__(model)
    pads = sorted(item.pad_value for item in items)
    embedding, mask, _ = mm_schedule.get_embedding_and_mask(
        data_embedding_func=encoder, embedding_items=items,
        placeholder_tensor=torch.tensor(pads), input_ids=torch.tensor(CACHED),
        items_size=[0, 2], prefix_length=[0], extend_length=[len(CACHED)],
        items_offset_list=[[item.offsets[0] for item in items]],
    )
    assert embedding.shape == (sum(tokens), hidden) and int(mask.sum()) == sum(tokens)
    assert items[0].model_specific_data.get("vision_matmul_flops", 0) == 0
    assert items[1].model_specific_data["vision_matmul_flops"] == 1001


def test_symmetric_recovery_restores_qwen_pixels_before_a_local_prefill():
    """A decode leg that must prefill itself (a failed import) gets its pixels back."""
    from decoupled_engine.srt.disaggregation.symmetric import consensus
    from decoupled_engine.srt.disaggregation.symmetric.scheduler_mixin import (
        SchedulerSymmetricMixin,
    )

    with Owner() as owner:
        decode = run(processor(), None, request(prepared_image_source=owner.source, kv_import={"x": 1}))
        scheduler = SimpleNamespace(
            import_queue=SimpleNamespace(consensus=consensus.local_consensus()),
            processor=SimpleNamespace(image_processor=HF),
        )
        req = SimpleNamespace(rid="d-leg", multimodal_inputs=SimpleNamespace(mm_items=decode.mm_items))
        assert SchedulerSymmetricMixin._symmetric_materialize_images(scheduler, req) is True
        assert [body["image_index"] for body in owner.bodies] == [0, 1]
    for item, raw in zip(decode.mm_items, FILES):
        pixels = HF(images=[Image.open(io.BytesIO(raw))], return_tensors="pt")["pixel_values"]
        assert torch.equal(item.feature, pixels)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_preprocessing_on_the_gpu_returns_its_memory():
    """Each call's GPU outputs die inside its temporary pool, so the pool's memory goes back."""
    from decoupled_engine.srt.multimodal.media_artifacts.base import MediaArtifactInput

    proc = object.__new__(qwen_vl.QwenVLImageProcessor)
    proc._processor, proc._tokenizer = SimpleNamespace(image_processor=HF), None
    proc.image_config = {}
    proc.disable_fast_image_processor = False
    proc.mm_preprocess_cache = SimpleNamespace(enabled=True)
    proc.mm_feature_transport = "cpu"
    proc.precompute_hash_before_cpu_transfer = False
    proc._fast_image_processor_device = lambda processor: "cuda:0"
    frames = [Image.new("RGB", (512, 512), (i, 2 * i, 3 * i)) for i in range(16)]
    entries = [MediaArtifactInput(f"sha256:{i:064x}", f"sha256:{i + 100:064x}", Modality.IMAGE, frame)
               for i, frame in enumerate(frames)]
    torch.cuda.set_device(0)
    torch.cuda.empty_cache()
    before = torch.cuda.memory_reserved(0)
    reserved = []
    for _ in range(3):
        artifacts = proc.prepare_artifact_batch(entries)
        assert [a.feature.device.type for a in artifacts] == ["cpu"] * len(frames)
        assert [a.model_specific_data["image_grid_thw"].tolist() for a in artifacts] == [[[1, 32, 32]]] * 16
        reserved.append(torch.cuda.memory_reserved(0))
    # The 16 frames' pixel values are 100 MiB: before the fix each call left them reserved.
    # What stays is the processor's few small tensors outside the temporary pool.
    assert max(reserved) - before < 16 * MIB, [r - before for r in reserved]
    assert reserved[-1] == reserved[0]
