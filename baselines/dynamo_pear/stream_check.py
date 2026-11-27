# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""Check the gateway's streamed /generate in P/D mode: every chunk carries only new tokens, the
tokens of all chunks add up to the requested length, and the first chunk already reports the prompt's
cached tokens.

Sends a prompt of about 2,000 tokens twice with the replay's sampling and ignore_eos: the second
request shares the whole prompt, so the prefill engine serves it from its prefix cache.

  python3 stream_check.py --endpoint http://127.0.0.1:30900 [--max-new-tokens 64] [--out result.json]
"""
import argparse
import json
import sys
import time
import urllib.request

PROMPT = " ".join(f"robot step {i}: move the arm towards the bowl and report the gripper state." for i in range(120))


def stream(endpoint: str, rid: str, max_new: int) -> dict:
    body = {"text": PROMPT, "rid": rid, "stream": True,
            "sampling_params": {"temperature": 1.0, "top_p": 0.95, "top_k": -1, "max_new_tokens": max_new,
                                "ignore_eos": True}}
    req = urllib.request.Request(endpoint + "/generate", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    chunks = []
    with urllib.request.urlopen(req, timeout=600) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            payload = line[len("data:"):].strip()
            if payload == "[DONE]":
                break
            chunks.append(json.loads(payload))
    ids = [len(c.get("output_ids") or []) for c in chunks]
    metas = [c.get("meta_info") or {} for c in chunks]
    return dict(chunks=len(chunks), tokens_per_chunk=ids[:20], tokens_total=sum(ids),
                completion_tokens=metas[-1].get("completion_tokens") if metas else None,
                prompt_tokens=metas[-1].get("prompt_tokens") if metas else None,
                first_chunk_cached_tokens=metas[0].get("cached_tokens") if metas else None,
                last_chunk_cached_tokens=metas[-1].get("cached_tokens") if metas else None,
                finish_reason=metas[-1].get("finish_reason") if metas else None)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--endpoint", required=True)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--out")
    a = ap.parse_args()
    tag = f"stream-check-{time.time_ns()}"
    first = stream(a.endpoint, tag + "-a", a.max_new_tokens)
    second = stream(a.endpoint, tag + "-b", a.max_new_tokens)
    passed = (all(r["tokens_total"] == a.max_new_tokens == r["completion_tokens"] for r in (first, second))
              and second["chunks"] > 1 and (second["first_chunk_cached_tokens"] or 0) > 0)
    result = dict(passed=passed, max_new_tokens=a.max_new_tokens, cold=first, warm=second)
    print(json.dumps(result, indent=1))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(result, f, indent=1)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
