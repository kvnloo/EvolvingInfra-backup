# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""A stand-in for the gateway's /generate, so the replay client runs end to end on CPU.

POST /generate takes what the gateway takes from Trie's sglang_generate transport: input_ids (one
placeholder per image), image_data (data URIs), sampling_params with max_new_tokens and ignore_eos,
stream and rid. It answers like upstream SGLang behind the gateway: max_new_tokens output IDs
(incremental chunks of CHUNK IDs at TOKENS_PER_S when streaming, so requests overlap as they do on
an engine), meta_info with prompt_tokens (every placeholder
expanded to its image's tokens, a 32-pixel square per token as Qwen3.5 merges 2x2 patches of 16),
completion_tokens, cached_tokens 0 and finish_reason on the last chunk, then [DONE]; like the
gateway it does not echo the prompt IDs. Like SGLang, it refuses a request whose rid is already in
flight ("Duplicate request ID detected"). A request it cannot serve gets HTTP 400. GET /stats counts
requests, images, duplicate rids and errors.

  python fake_generate.py --port 30900
"""
import argparse
import base64
import io
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading
import time

IMAGE_PAD = 248056
OUTPUT_ID = 1000  # an ordinary text token
CHUNK = 64
TOKENS_PER_S = 200
STATS = {"requests": 0, "streamed": 0, "images": 0, "output_tokens": 0, "duplicate_rids": 0, "errors": 0,
         "last_error": None}
LOCK = threading.Lock()
IN_FLIGHT: set = set()


def image_tokens(uri: str) -> int:
    from PIL import Image

    width, height = Image.open(io.BytesIO(base64.b64decode(uri.split(",", 1)[1]))).size
    if width % 32 or height % 32:
        raise ValueError(f"image {width}x{height} is not a multiple of 32 pixels")
    return (width // 32) * (height // 32)


def prompt_tokens(body: dict) -> int:
    ids, images = body["input_ids"], body.get("image_data") or []
    if ids.count(IMAGE_PAD) != len(images):
        raise ValueError(f"{ids.count(IMAGE_PAD)} image placeholders for {len(images)} images")
    return len(ids) + sum(image_tokens(uri) - 1 for uri in images)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, code: int, value) -> None:
        data = json.dumps(value).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        with LOCK:
            self.reply(200, dict(STATS)) if self.path == "/stats" else self.reply(404, {"error": "unknown"})

    def do_POST(self):
        try:
            if self.path != "/generate":
                raise ValueError(f"unknown endpoint {self.path}")
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            sampling = body["sampling_params"]
            if sampling.get("ignore_eos") is not True:
                raise ValueError("ignore_eos is not set")
            total, prompt = int(sampling["max_new_tokens"]), prompt_tokens(body)
            rid = body.get("rid")
            with LOCK:
                if rid is not None and rid in IN_FLIGHT:
                    STATS["duplicate_rids"] += 1
                    raise ValueError(f"Duplicate request ID detected: {rid}")
                if rid is not None:
                    IN_FLIGHT.add(rid)
        except Exception as e:  # noqa: BLE001 - counted and returned to the client
            with LOCK:
                STATS["errors"] += 1
                STATS["last_error"] = repr(e)[:500]
            self.reply(400, {"error": repr(e)[:500]})
            return
        try:
            self.serve(body, total, prompt)
        finally:
            with LOCK:
                IN_FLIGHT.discard(rid)

    def serve(self, body: dict, total: int, prompt: int) -> None:
        with LOCK:
            STATS["requests"] += 1
            STATS["streamed"] += bool(body.get("stream"))
            STATS["images"] += len(body.get("image_data") or [])
            STATS["output_tokens"] += total

        def meta(done: int) -> dict:
            return {"id": body.get("rid"), "prompt_tokens": prompt, "completion_tokens": done, "cached_tokens": 0,
                    "finish_reason": {"type": "length", "length": total} if done == total else None}

        if not body.get("stream"):
            self.reply(200, {"text": "", "output_ids": [OUTPUT_ID] * total, "meta_info": meta(total)})
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        done = 0
        while done < total:
            n = min(CHUNK, total - done)
            done += n
            time.sleep(n / TOKENS_PER_S)
            chunk = {"text": "", "output_ids": [OUTPUT_ID] * n, "meta_info": meta(done)}
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, required=True)
    ThreadingHTTPServer(("127.0.0.1", ap.parse_args().port), Handler).serve_forever()


if __name__ == "__main__":
    main()
