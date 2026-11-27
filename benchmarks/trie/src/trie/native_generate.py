# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""SGLang's native ``/generate`` as Trie's transport.

Some servers in front of SGLang take token IDs and images only on ``/generate``: the
``/v1/completions`` of SGLang Model Gateway 0.3.2 takes text prompts only, and an OpenAI
completion request has no image field. With ``transport=sglang_generate`` the client sends
every request it builds for ``/v1/completions`` to ``<endpoint without /v1>/generate``
instead and reads the reply back as OpenAI completion chunks, so its timing, token checks
and context building do not change.

The request body holds ``input_ids`` (the prompt IDs, one placeholder per image),
``image_data`` (the images as data URIs), ``sampling_params`` (``max_new_tokens``,
``temperature``, ``top_p``, ``top_k``, ``ignore_eos``, ``skip_special_tokens`` false), ``rid``
and ``stream``, and asks for ``return_prompt_token_ids``. A reply holds ``output_ids``
(cumulative, or only the new ones when the server streams incrementally) and ``meta_info``
(``prompt_tokens``, ``completion_tokens``, ``cached_tokens``, ``finish_reason``). SGLang echoes
the prompt IDs when asked; a gateway that drops the request field returns none, and the
client then checks the prompt's length against the prompt it expects.
"""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from types import SimpleNamespace
from typing import Any

import httpx

# Extensions of Trie's /v1/completions request that /generate expresses; any other one is refused.
_EXTRA_FIELDS = frozenset({"ignore_eos", "image_data", "return_token_ids",
                           "return_cached_tokens_details", "top_k", "rid", "cache_salt"})
_REQUEST_FIELDS = frozenset({"model", "prompt", "max_tokens", "stream", "stream_options",
                             "temperature", "top_p", "extra_body", "extra_headers"})


def native_base(endpoint: str) -> str:
    endpoint = endpoint.rstrip("/")
    return endpoint[: -len("/v1")] if endpoint.endswith("/v1") else endpoint


def generate_body(request: dict[str, Any]) -> dict[str, Any]:
    """The /generate body of one /v1/completions request built by Trie."""
    if set(request) - _REQUEST_FIELDS:
        raise ValueError(f"/generate transport: unsupported request fields {sorted(set(request) - _REQUEST_FIELDS)}")
    extra = request.get("extra_body") or {}
    if set(extra) - _EXTRA_FIELDS:
        raise ValueError(
            "/generate transport: unsupported request extensions "
            f"{sorted(set(extra) - _EXTRA_FIELDS)} (forced outputs and per-request stream "
            "intervals need the OpenAI transport of a server that takes them)")
    prompt = request.get("prompt")
    if isinstance(prompt, list) and prompt and all(type(token) is int for token in prompt):
        body: dict[str, Any] = {"input_ids": list(prompt)}
    elif isinstance(prompt, str):
        body = {"text": prompt}
    else:
        raise ValueError("/generate transport: the prompt must be token IDs or text")
    sampling: dict[str, Any] = {"max_new_tokens": request["max_tokens"], "skip_special_tokens": False}
    for key in ("temperature", "top_p"):
        if key in request:
            sampling[key] = request[key]
    for key in ("top_k", "ignore_eos"):
        if key in extra:
            sampling[key] = extra[key]
    body["sampling_params"] = sampling
    if extra.get("image_data"):
        body["image_data"] = list(extra["image_data"])
    if extra.get("rid") is not None:
        body["rid"] = extra["rid"]
    if extra.get("cache_salt") is not None:
        body["extra_key"] = extra["cache_salt"]  # SGLang's prefix-cache namespace
    body["stream"] = request.get("stream") is True
    body["return_prompt_token_ids"] = True
    return body


class _Output:
    """Turns successive /generate replies into new tokens, for cumulative or incremental streams."""

    def __init__(self) -> None:
        self.ids: list[int] = []
        self.text = ""
        self.prompt_ids: list[int] | None = None

    def advance(self, value: Any) -> tuple[list[int], str, dict[str, Any]]:
        if not isinstance(value, dict) or "error" in value:
            raise ValueError(f"/generate returned an error: {str(value)[:300]}")
        meta = value.get("meta_info")
        ids, text = value.get("output_ids"), value.get("text", "")
        if not isinstance(meta, dict) or not isinstance(ids, list) or any(
                type(token) is not int or token < 0 for token in ids):
            raise ValueError("/generate reply lacks output_ids or meta_info")
        completion = meta.get("completion_tokens")
        if type(completion) is not int:
            raise ValueError("/generate reply lacks completion_tokens")
        if len(ids) == completion and ids[:len(self.ids)] == self.ids:  # cumulative
            new, self.ids = ids[len(self.ids):], list(ids)
        elif len(self.ids) + len(ids) == completion:  # incremental
            new = list(ids)
            self.ids.extend(ids)
        else:
            raise ValueError("/generate output_ids disagree with completion_tokens")
        if not isinstance(text, str):
            text = ""
        delta = text[len(self.text):] if text.startswith(self.text) else text
        self.text = text if text.startswith(self.text) else self.text + text
        prompt = value.get("prompt_token_ids")
        if prompt is not None:
            if self.prompt_ids is not None and prompt != self.prompt_ids:
                raise ValueError("/generate changed the prompt IDs within one reply")
            self.prompt_ids = prompt
        return new, delta, meta


def _completion(new_ids: list[int], text: str, meta: dict[str, Any], *, rid: str | None, model: str,
                prompt_ids: list[int] | None = None, output: _Output | None = None):
    """One completion chunk with the attributes Trie reads.

    A plain object, not an OpenAI model: building one model per streamed token cost about
    0.3 ms of client CPU. Usage is attached when the reply finishes (Trie keeps the last).
    """
    reason = meta.get("finish_reason")
    finish = None
    if reason is not None:
        finish = reason.get("type") if isinstance(reason, dict) else str(reason)
        if finish == "abort":
            from trie.client import RequestAborted

            raise RequestAborted(f"server aborted the request: rid={rid!r}",
                                 generated_token_ids=list(output.ids) if output else list(new_ids),
                                 text=output.text if output else text)
    choice = SimpleNamespace(index=0, text=text, token_ids=new_ids, finish_reason=finish, logprobs=None,
                             prompt_token_ids=prompt_ids)
    usage = sglext = None
    if finish is not None:
        from openai.types.completion_usage import CompletionUsage

        counts = {key: meta.get(key) for key in ("prompt_tokens", "completion_tokens", "cached_tokens")}
        if counts["cached_tokens"] is None:
            counts["cached_tokens"] = 0
        if any(type(value) is not int or value < 0 for value in counts.values()):
            raise ValueError("/generate reply lacks token usage")
        usage = CompletionUsage.model_validate({
            "prompt_tokens": counts["prompt_tokens"], "completion_tokens": counts["completion_tokens"],
            "total_tokens": counts["prompt_tokens"] + counts["completion_tokens"],
            "prompt_tokens_details": {"cached_tokens": counts["cached_tokens"]}})
        sglext = {"cached_tokens_details": meta.get("cached_tokens_details")}
    return SimpleNamespace(id=rid or meta.get("id") or "", object="text_completion", created=int(time.time()),
                           model=model, choices=[choice], usage=usage, sglext=sglext, model_extra=None)


class NativeGenerate:
    """Sends Trie's completion requests to /generate and returns OpenAI completion chunks."""

    def __init__(self, endpoint: str, *, timeout: float,
                 before_send: Callable[[httpx.Request], Awaitable[None]] | None = None,
                 http: httpx.AsyncClient | None = None) -> None:
        self.url = native_base(endpoint) + "/generate"
        self.http = http or httpx.AsyncClient(
            timeout=httpx.Timeout(timeout, connect=min(timeout, 60.0)),
            event_hooks={"request": [before_send]} if before_send is not None else None,
        )

    async def create(self, request: dict[str, Any]):
        body = generate_body(request)
        headers = dict(request.get("extra_headers") or {})
        model = str(request.get("model") or "")
        rid = body.get("rid")
        if not body["stream"]:
            response = await self.http.post(self.url, json=body, headers=headers)
            if response.status_code != 200:
                raise ValueError(f"/generate returned HTTP {response.status_code}: {response.text[:300]}")
            output = _Output()
            new, text, meta = output.advance(response.json())
            if meta.get("finish_reason") is None:
                raise ValueError("/generate reply has no finish reason")
            return _completion(new, text, meta, rid=rid, model=model, prompt_ids=output.prompt_ids,
                               output=output)
        response = await self.http.send(
            self.http.build_request("POST", self.url, json=body, headers=headers), stream=True)
        if response.status_code != 200:
            detail = (await response.aread())[:300]
            await response.aclose()
            raise ValueError(f"/generate returned HTTP {response.status_code}: {detail!r}")
        return self._chunks(response, rid=rid, model=model)

    @staticmethod
    async def _chunks(response: httpx.Response, *, rid: str | None, model: str) -> AsyncIterator[Any]:
        output, finished, done = _Output(), False, False
        try:
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[len("data:"):].strip()
                if data == "[DONE]":
                    done = True
                    break
                first_prompt = output.prompt_ids is None
                new, text, meta = output.advance(json.loads(data))
                finished = finished or meta.get("finish_reason") is not None
                yield _completion(new, text, meta, rid=rid, model=model,
                                  prompt_ids=output.prompt_ids if first_prompt else None, output=output)
        finally:
            await response.aclose()
        if not done or not finished:
            raise ValueError("/generate stream ended without a finish reason and [DONE]")
