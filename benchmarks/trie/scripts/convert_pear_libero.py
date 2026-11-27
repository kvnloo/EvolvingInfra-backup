# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""Convert the PEAR LIBERO recording (requests.jsonl + episodes.jsonl) into Trie replay rows.

One schema-v2 trace per episode, one generate event per turn:

- recorded_prompt_token_ids: the turn's chat-templated text (the recorder rendered it with
  enable_thinking, preserve_thinking and reasoning effort xhigh) tokenized by the checkpoint's
  tokenizer.json, one image placeholder per image;
- recorded_image_data: the turn's images as content-addressed files, blobs/sha256/<2>/<62>
  under metadata.image_root;
- max_tokens: the tokens the model generated in that turn;
- a wait after every turn while the robot executes the action: the episode's simulator steps
  divided by the actions it executed (one per request) and by the control rate (20 Hz).

metadata.actual_output_context selects the chat-turn context of the replay client: a later
prompt carries every token the model generated, closed by <|im_end|>, then the next user
message. source_t_s and source_api_time_s give each turn a nominal duration (its recorded
output tokens times --nominal-output-token-s, plus its action wait); they only weight where a
stationary warm start places each robot inside its episode.

Checks, all fatal: every turn's IDs equal the transformers tokenizer's IDs and decode back to
the recorded text; the placeholders equal the images; the prompt expanded by the checkpoint
image layout has the recording engine's prompt length; the chat-turn context fed the recorded
outputs rebuilds every later recorded prompt token by token. The receipt beside the output
records the counts and the input and output hashes.

  python convert_pear_libero.py --requests requests.jsonl --episodes episodes.jsonl \
      --model-path /weights/Qwen3.8-27B-PEAR --image-root /runs/pear-serve/replay/images \
      --blob-dir /runs/pear-serve/replay/images --select split/sealed.jsonl --output sealed.jsonl
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import importlib
import json
import os
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from strict_convert._vendor import bootstrap, engine_files_module, types_module  # noqa: E402

MODEL = "mit-han-lab/Qwen3.8-27B-PEAR"
TRACE_PREFIX = "pear-libero/"
CONTROL_HZ = 20.0
NOMINAL_OUTPUT_TOKEN_S = 0.02


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def png_size(data: bytes, name: str) -> tuple[int, int]:
    """Width and height from a PNG's IHDR chunk."""
    if data[:8] != b"\x89PNG\r\n\x1a\n" or data[12:16] != b"IHDR":
        raise ValueError(f"{name}: expected a PNG frame")
    return int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")


def blob_path(sha: str) -> str:
    return f"blobs/sha256/{sha[:2]}/{sha[2:]}"


def chat_turn_context():
    bootstrap()
    return importlib.import_module("trie.actual_output_context").ChatTurnContext


class Images:
    """Content-addresses the recorded frames: sha256, size and an optional blob copy."""

    def __init__(self, source_dir: Path | None, blob_dir: Path | None):
        self.source_dir = source_dir
        self.blob_dir = blob_dir
        self.info: dict[str, dict] = {}

    def resolve(self, recorded: str) -> Path:
        path = Path(recorded)
        return self.source_dir / path.name if self.source_dir is not None else path

    def get(self, recorded: str) -> dict:
        if recorded not in self.info:
            data = self.resolve(recorded).read_bytes()
            sha = hashlib.sha256(data).hexdigest()
            width, height = png_size(data, recorded)
            if self.blob_dir is not None:
                target = self.blob_dir / blob_path(sha)
                if not target.exists():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    temporary = target.with_name(f".{target.name}.{os.getpid()}")
                    temporary.write_bytes(data)
                    temporary.replace(target)
                elif sha256_file(target) != sha:
                    raise ValueError(f"{target}: blob content differs from its address")
            self.info[recorded] = {"sha256": sha, "width": width, "height": height,
                                   "bytes": len(data)}
        return self.info[recorded]


def action_wait_s(episode: dict, requests: int, divisor: str, hz: float) -> float:
    """Seconds the robot executes one action: simulator steps per executed action at `hz`."""
    if divisor == "requests":
        actions = requests
    elif divisor == "turns":
        actions = episode["turns"]
    else:
        raise ValueError(f"unknown wait divisor {divisor!r}")
    if actions <= 0 or episode["native_steps"] < 0:
        raise ValueError(f"episode {episode['episode']}: no actions to divide the steps by")
    return episode["native_steps"] / actions / hz


def vision_tokens(tokenizer) -> dict[int, str]:
    """The tokenizer's added vision/media tokens, by ID."""
    return {token_id: token.content
            for token_id, token in tokenizer.get_added_tokens_decoder().items()
            if any(part in token.content for part in ("vision", "image", "video", "audio"))}


def convert_episode(rows, episode, *, tokenizer, config, image_config, layout, images,
                    image_root, divisor="requests", hz=CONTROL_HZ,
                    nominal_output_token_s=NOMINAL_OUTPUT_TOKEN_S, max_turns=None,
                    hf_tokenizer=None):
    """One episode's trace row and its check counters."""
    rows = sorted(rows, key=lambda row: row["turn"])
    if [row["turn"] for row in rows] != list(range(len(rows))):
        raise ValueError(f"episode {episode['episode']}: turns are not 0..n-1")
    requests = len(rows)
    if len(episode.get("outcomes") or []) != requests:
        raise ValueError(f"episode {episode['episode']}: {requests} requests but "
                         f"{len(episode.get('outcomes') or [])} executed actions")
    wait = action_wait_s(episode, requests, divisor, hz)
    if max_turns is not None:
        rows = rows[:max_turns]
    image_token = config["image_token_id"]
    end_token = tokenizer.token_to_id("<|im_end|>")
    if end_token is None:
        raise ValueError("the tokenizer has no <|im_end|>")
    counts = Counter()
    events, prompts, t = [], [], 0.0
    for row in rows:
        text = row["text"]
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        if hf_tokenizer is not None and hf_tokenizer(text, add_special_tokens=False).input_ids != ids:
            raise ValueError(f"{row['id']}: transformers tokenizes the text differently")
        if tokenizer.decode(ids, skip_special_tokens=False) != text:
            raise ValueError(f"{row['id']}: token IDs do not decode to the recorded text")
        frames = [images.get(path) for path in row["image_data"]]
        if ids.count(image_token) != len(frames):
            raise ValueError(f"{row['id']}: {ids.count(image_token)} placeholders for "
                             f"{len(frames)} images")
        expanded, _, _ = layout.expand_image_layout(
            ids, {"version": 1, "config": image_config,
                  "images": [{key: frame[key] for key in ("width", "height", "sha256")}
                             for frame in frames]},
            image_config)
        if len(expanded) != row["prompt_tokens"]:
            raise ValueError(f"{row['id']}: the image layout expands the prompt to "
                             f"{len(expanded)} tokens, the recording engine saw {row['prompt_tokens']}")
        if type(row["max_new_tokens"]) is not int or row["max_new_tokens"] <= 0:
            raise ValueError(f"{row['id']}: invalid recorded output length")
        api = row["max_new_tokens"] * nominal_output_token_s
        events.append({
            "type": "generate",
            "max_tokens": row["max_new_tokens"],
            "recorded_prompt_token_ids": ids,
            "recorded_prompt_token_count": len(ids),
            "recorded_prompt_token_ids_sha256": types_module().token_ids_sha256(ids),
            "recorded_image_data": [blob_path(frame["sha256"]) for frame in frames],
            "source_request_id": row["id"],
            "source_model": MODEL,
            "source_t_s": round(t, 6),
            "source_api_time_s": round(api, 6),
        })
        events.append({"type": "wait", "seconds": wait, "actor": "tool"})
        t += api + wait
        prompts.append(ids)
        counts["turns"] += 1
        counts["images"] += len(frames)
        counts["prompt_tokens_text"] += len(ids)
        counts["prompt_tokens_engine"] += len(expanded)
        counts["output_tokens"] += row["max_new_tokens"]
    # The client's chat-turn context, fed the recorded outputs, must rebuild every recorded prompt.
    context = chat_turn_context()(end_token)
    for index, row in enumerate(rows):
        rebuilt, _ = context.prepare(prompts[index])
        if rebuilt != prompts[index]:
            raise ValueError(f"{row['id']}: the chat-turn context does not rebuild the recorded prompt")
        recorded_output = tokenizer.encode(row["output_text"], add_special_tokens=False).ids + [end_token]
        context.commit(prompts[index], recorded_output)
        counts["context_rebuilt_prompts"] += 1
    watched = vision_tokens(tokenizer)
    # A generated media placeholder enters the next prompt as the first token of the text "image".
    substitute = tokenizer.encode("image", add_special_tokens=False).ids
    pads = {token_id for token_id in (config.get("image_token_id"), config.get("video_token_id"))
            if token_id is not None}
    metadata = {
        "model": MODEL,
        "image_config": image_config,
        "image_root": str(image_root),
        "actual_output_context": {
            "format": "chat_turns",
            "end_token_id": end_token,
            "substitute_token_ids": {str(token_id): substitute[0] for token_id in sorted(pads)},
            "watched_token_ids": {str(token_id): name for token_id, name in sorted(watched.items())},
        },
        "pear": {
            "episode": episode["episode"],
            "env": episode["env"],
            "success": episode["success"],
            "end": episode["end"],
            "native_steps": episode["native_steps"],
            "requests": requests,
            "replayed_turns": len(rows),
            "action_wait_s": wait,
            "wait_divisor": divisor,
            "control_hz": hz,
            "nominal_output_token_s": nominal_output_token_s,
        },
    }
    trace = {
        "schema_version": 2,
        "trace_id": TRACE_PREFIX + episode["episode"],
        "start_offset_s": 0.0,
        "initial_messages": [],
        "tools": None,
        "events": events,
        "metadata": metadata,
    }
    types_module().ReplayTrace.from_jsonl_row(trace)
    return trace, counts


def load_jsonl(path: Path) -> list[dict]:
    with path.open() as source:
        return [json.loads(line) for line in source if line.strip()]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--requests", type=Path, required=True)
    parser.add_argument("--episodes", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True,
                        help="checkpoint directory with tokenizer.json, config.json, processor_config.json")
    parser.add_argument("--image-root", required=True,
                        help="where the replay host finds blobs/sha256/... (metadata.image_root)")
    parser.add_argument("--blob-dir", type=Path,
                        help="write the content-addressed copies of the frames here")
    parser.add_argument("--image-source", type=Path,
                        help="read frames by file name from this directory instead of the recorded paths")
    parser.add_argument("--select", type=Path, action="append", default=[],
                        help="a requests.jsonl subset (split/explore.jsonl, split/sealed.jsonl); "
                             "converts its episodes only")
    parser.add_argument("--max-turns", type=int, help="replay only each episode's first turns")
    parser.add_argument("--limit-episodes", type=int, help="convert only the first episodes")
    parser.add_argument("--wait-divisor", choices=("requests", "turns"), default="requests",
                        help="divide the simulator steps by the executed actions (requests) or by "
                             "episodes.jsonl turns")
    parser.add_argument("--control-hz", type=float, default=CONTROL_HZ)
    parser.add_argument("--nominal-output-token-s", type=float, default=NOMINAL_OUTPUT_TOKEN_S)
    parser.add_argument("--no-transformers-check", action="store_true",
                        help="skip the second tokenization with transformers")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(args.model_path / "tokenizer.json"))
    hf_tokenizer = None
    if not args.no_transformers_check:
        from transformers import AutoTokenizer

        hf_tokenizer = AutoTokenizer.from_pretrained(str(args.model_path))
    config = json.loads((args.model_path / "config.json").read_text())
    processor = json.loads((args.model_path / "processor_config.json").read_text())
    layout = engine_files_module().image_layout()
    image_config = layout.image_config(config, config["image_token_id"], processor)

    rows = load_jsonl(args.requests)
    episodes = {row["episode"]: row for row in load_jsonl(args.episodes)}
    by_episode = defaultdict(list)
    for row in rows:
        by_episode[row["episode"]].append(row)
    if set(by_episode) - set(episodes):
        raise ValueError("requests belong to episodes missing from episodes.jsonl")
    order = list(dict.fromkeys(row["episode"] for row in rows))
    if args.select:
        chosen = set()
        for path in args.select:
            for row in load_jsonl(path):
                original = {r["id"]: r for r in by_episode[row["episode"]]}.get(row["id"])
                if original is None or any(row[key] != original[key] for key in
                                           ("text", "turn", "max_new_tokens", "output_text")):
                    raise ValueError(f"{path}: row {row['id']} differs from {args.requests}")
                chosen.add(row["episode"])
        order = [episode for episode in order if episode in chosen]
    if args.limit_episodes is not None:
        order = order[: args.limit_episodes]

    images = Images(args.image_source, args.blob_dir)
    totals = Counter()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(f".{args.output.name}.{os.getpid()}")
    with temporary.open("w") as out:
        for episode in order:
            trace, counts = convert_episode(
                by_episode[episode], episodes[episode], tokenizer=tokenizer, config=config,
                image_config=image_config, layout=layout, images=images, image_root=args.image_root,
                divisor=args.wait_divisor, hz=args.control_hz,
                nominal_output_token_s=args.nominal_output_token_s, max_turns=args.max_turns,
                hf_tokenizer=hf_tokenizer)
            out.write(json.dumps(trace, separators=(",", ":")) + "\n")
            totals.update(counts)
            totals["episodes"] += 1
    temporary.replace(args.output)
    sizes = Counter(f"{info['width']}x{info['height']}" for info in images.info.values())
    receipt = {
        "model": MODEL,
        "requests_sha256": sha256_file(args.requests),
        "episodes_sha256": sha256_file(args.episodes),
        "select": {str(path): sha256_file(path) for path in args.select},
        "tokenizer_sha256": sha256_file(args.model_path / "tokenizer.json"),
        "output_sha256": sha256_file(args.output),
        "counts": dict(totals),
        "unique_images": len({info["sha256"] for info in images.info.values()}),
        "image_sizes": dict(sizes),
        "image_root": args.image_root,
        "image_config": image_config,
        "wait_divisor": args.wait_divisor,
        "control_hz": args.control_hz,
        "nominal_output_token_s": args.nominal_output_token_s,
        "max_turns": args.max_turns,
        "checks": {
            "token_ids_equal_transformers": hf_tokenizer is not None,
            "token_ids_decode_to_text": True,
            "placeholders_equal_images": True,
            "expanded_prompt_equals_recorded_prompt_tokens": True,
            "chat_turn_context_rebuilds_recorded_prompts": totals["context_rebuilt_prompts"],
        },
    }
    args.output.with_suffix(args.output.suffix + ".receipt.json").write_text(
        json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({key: value for key, value in receipt.items() if key != "image_config"}),
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
