import asyncio
import json
from types import SimpleNamespace

import pytest

from trie import kv_session
from trie.actual_output_context import ActualOutputContext, ChatTurnContext, context_for_trace
from trie.client import Client, GenerationResult
from trie.client_lifecycle import ClientLifecycleWriter
from trie.types import Generate, ReplayTrace, Wait, token_ids_sha256


def test_actual_output_replaces_retained_assistant_tokens():
    context = ActualOutputContext()
    first = list(range(40))
    assert context.prepare(first)[0] == first
    context.commit(first, [900, 901, 902], recorded_output=[50, 51, 52])
    # The next recorded prompt retains the recorded assistant turn and appends a tool result.
    second = first + [50, 51, 52] + [60, 61]
    prompt, attrs = context.prepare(second)
    assert prompt == first + [900, 901, 902] + [60, 61]
    assert attrs["actual_output_history_tokens"] == 3


def test_actual_output_requires_model_generation():
    with pytest.raises(ValueError):
        Client(endpoint="http://127.0.0.1:9/v1", model="m", replay_output_mode="forced",
               replay_context_mode="actual_output")


def test_kv_session_tags_requests_per_agent_and_reports_end(monkeypatch):
    posts = []
    monkeypatch.setattr(kv_session, "_post_end", lambda url, body: posts.append((url, json.loads(body))))
    sent = []

    class Fake:
        _client = SimpleNamespace(base_url="http://router:1/v1/")
        _benchmark_boundary = None

        async def _run_replay_trace(self, trace, **kwargs):
            await self._create_completion_with_connect_retry({"extra_headers": {"X-SMG-Routing-Key": "k"}})
            await self._create_completion_with_connect_retry({})

        async def _create_completion_with_connect_retry(self, request_kwargs, **kwargs):
            sent.append(request_kwargs.get("extra_headers") or {})

    monkeypatch.setattr(kv_session, "STATS", {**kv_session.STATS, "installed": False})
    kv_session.install(Fake)
    trace = SimpleNamespace(trace_id="t", metadata={})
    asyncio.run(Fake()._run_replay_trace(trace, identity_trace_id="agent-a"))
    for future in list(kv_session._pending):
        future.result(timeout=5)
    contexts = [json.loads(h[kv_session.HEADER]) for h in sent]
    assert [c["request_id"] for c in contexts] == [1, 2]
    assert contexts[0]["agent_id"] == contexts[1]["agent_id"]
    assert contexts[0]["agent_id"].endswith(":agent-a")
    assert sent[0]["X-SMG-Routing-Key"] == "k"
    assert posts == [("http://router:1/kv_sessions/end",
                      {"agent_id": contexts[0]["agent_id"], "subagent_id": 0})]


END = 9


def test_chat_turns_append_every_generated_token_and_close_the_turn():
    context = ChatTurnContext(END)
    first = [1, 2, 3]
    assert context.prepare(first)[0] == first
    context.commit(first, [50, 51])  # the generation stopped at its length, inside its reasoning
    # Recorded: the assistant turn 40 41 42 <end>, then the next user message 7 8.
    second = first + [40, 41, 42, END] + [7, 8]
    prompt, attrs = context.prepare(second)
    assert prompt == first + [50, 51, END] + [7, 8]
    assert attrs["actual_output_end_appended"] is True
    # A generation that ended its turn and went on past the end token keeps every token.
    context.commit(second, [60, END, 61, END])
    third = second + [43, END] + [5]
    prompt, attrs = context.prepare(third)
    assert prompt == first + [50, 51, END] + [7, 8] + [60, END, 61, END] + [5]
    assert attrs["actual_output_end_appended"] is False
    assert attrs["actual_output_history_tokens"] == 6 and attrs["actual_output_history_spans"] == 2


def test_chat_turns_rebuild_the_recording_from_recorded_outputs():
    context = ChatTurnContext(END)
    prompts = [[1, 2], [1, 2, 40, END, 3], [1, 2, 40, END, 3, 41, 42, END, 4]]
    outputs = [[40, END], [41, 42, END]]
    for index, recorded in enumerate(prompts):
        assert context.prepare(recorded)[0] == recorded
        if index < len(outputs):
            context.commit(recorded, outputs[index])


def test_chat_turns_substitute_generated_placeholders_and_count_watched_tokens():
    context = ChatTurnContext(END, substitutes={"77": 5},
                              watched={"77": "<|image_pad|>", "78": "<|vision_start|>"})
    context.prepare([1])
    assert context.commit([1], [78, 77, 2]) == {
        "output_watched_tokens": {"<|vision_start|>": 1, "<|image_pad|>": 1}}
    prompt, attrs = context.prepare([1, 3, END, 4])
    assert prompt == [1, 78, 5, 2, END, 4]
    assert attrs["actual_output_substituted_tokens"] == 1


@pytest.mark.parametrize("recorded", [[2, 9, 4], [1, 3, 4]])
def test_chat_turns_reject_a_prompt_that_does_not_continue_the_turn(recorded):
    context = ChatTurnContext(END)
    context.prepare([1])
    context.commit([1], [5])
    with pytest.raises(ValueError, match="does not extend|no end token"):
        context.prepare(recorded)


def test_trace_metadata_selects_the_context():
    assert isinstance(context_for_trace({}), ActualOutputContext)
    chosen = context_for_trace({"actual_output_context": {"format": "chat_turns", "end_token_id": END}})
    assert isinstance(chosen, ChatTurnContext) and chosen.end == END
    with pytest.raises(ValueError, match="unknown actual_output_context"):
        context_for_trace({"actual_output_context": {"format": "other"}})


class ChatClient(Client):
    """The real replay loop; the model returns scripted outputs of the requested length."""

    def __init__(self, outputs, writer):
        super().__init__(endpoint="http://127.0.0.1:1/v1", model="fake", api_key="test",
                         max_retries=0, lifecycle_writer=writer, replay_output_mode="model",
                         replay_context_mode="actual_output", temperature=1.0, top_p=0.95, top_k=-1)
        self._tokenizer_manager = SimpleNamespace(regular_token_ids=(100, 101, 102),
                                                  random_prefix_tokens=lambda n: (100, 101)[:n])
        self.outputs = iter(outputs)
        self.calls = []

    async def _execute_request(self, prompt, max_tokens, **kwargs):
        output = next(self.outputs)
        assert len(output) == max_tokens and kwargs["deterministic_sampling"] is True
        self.calls.append(list(prompt))
        return GenerationResult("", len(prompt), max_tokens, 0, prompt_token_ids=list(prompt),
                                generated_token_ids=list(output))


def test_replay_sends_actual_outputs_in_chat_turn_format(tmp_path):
    def turn(ids, length):
        return Generate(length, recorded_prompt_token_ids=ids, recorded_prompt_token_count=len(ids),
                        recorded_prompt_token_ids_sha256=token_ids_sha256(ids))

    p0 = [1, 2]
    p1 = p0 + [40, 41, END] + [3, 4]
    p2 = p1 + [42, END] + [5]
    trace = ReplayTrace("pear-libero/e", [turn(p0, 2), Wait(0), turn(p1, 3), Wait(0), turn(p2, 1)],
                        metadata={"actual_output_context": {"format": "chat_turns", "end_token_id": END}})
    writer = ClientLifecycleWriter(tmp_path / "events.jsonl", "run", "cell", "off", 1)
    client = ChatClient([[60, 61], [62, END, 63], [64]], writer)
    result = asyncio.run(client.run([trace], concurrency=1, duration=3, drain_timeout=2, replay_once=True,
                                    strict_replay=True, cache_salt_mode="global",
                                    trajectory_prefix_tokens=2))
    asyncio.run(client._client.close())
    assert result.failed_requests == 0 and result.completed_model_requests == 3
    second = p0 + [60, 61, END] + [3, 4]
    assert client.calls == [[100, 101] + p0, [100, 101] + second,
                            [100, 101] + second + [62, END, 63, END] + [5]]
    completed = [json.loads(line)["attrs"] for line in writer.output_path.read_text().splitlines()
                 if json.loads(line)["event"] == "CLIENT_COMPLETE"]
    # Neither scripted output ends with the end token, so both later prompts close the turn.
    assert [a.get("actual_output_end_appended") for a in completed] == [None, True, True]
    assert all(a["robot"] == 0 for a in completed)
