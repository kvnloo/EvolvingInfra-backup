"""Replay recorded context changes while retaining actual assistant token IDs.

Recorded snapshots still decide which history is retained, compacted or removed.
This does not execute model-selected tools or add history absent from the trace.
All generations retain their recorded output-token budget.
"""

from array import array
from dataclasses import dataclass
import hashlib


def token_digest(tokens):
    return hashlib.sha256(array("q", tokens).tobytes()).hexdigest()


@dataclass
class _Patch:
    source: bytes
    actual: bytes
    anchor: bytes
    position: int
    rid: str | None


class ActualOutputContext:
    def __init__(self):
        self.previous_source = b""
        self.previous_output = b""
        self.previous_recorded_output = b""
        self.previous_rid = None
        self.patches = []

    @staticmethod
    def _unique_find(haystack, needle):
        if not needle:
            return -1
        at = haystack.find(needle)
        while at >= 0 and at % 8:
            at = haystack.find(needle, at + 1)
        if at < 0:
            return -1
        other = haystack.find(needle, at + 8)
        while other >= 0 and other % 8:
            other = haystack.find(needle, other + 1)
        return at if other < 0 else -1

    def prepare(self, source_tokens):
        source = array("q", source_tokens).tobytes()
        fresh = None
        if self.previous_output:
            start = len(self.previous_source)
            n = len(self.previous_output)
            # Token-authoritative traces can retain an assistant turn after a
            # snapshot rewrite, including a changed image or context compaction.
            recorded = self.previous_recorded_output
            previous_anchor = self.previous_source[-32 * 8:]
            if recorded and source[max(0, start - len(previous_anchor)):start + n] == previous_anchor + recorded:
                position = start
            elif recorded:
                found = self._unique_find(source, previous_anchor + recorded)
                position = found + len(previous_anchor) if found >= 0 else -1
            else:
                position = -1
            # Schema-v3 block traces deliberately synthesize output and input
            # blocks independently. Their retained append slot is identified by
            # the unchanged preceding prompt and recorded output-token budget.
            if position < 0 and source.startswith(self.previous_source) and len(source) >= start + n:
                position = start
            if position >= 0:
                fresh = _Patch(source[position:position + n], self.previous_output,
                               source[max(0, position - 32 * 8):position],
                               position, self.previous_rid)
                self.patches.append(fresh)

        result = bytearray(source)
        retained = []
        occupied = []
        applied_tokens = 0
        parent = None
        for patch in self.patches:
            start = patch.position
            needle = patch.anchor + patch.source
            anchor_start = start - len(patch.anchor)
            if anchor_start < 0 or source[anchor_start:start + len(patch.source)] != needle:
                found = self._unique_find(source, needle)
                if found < 0:
                    # A compacted/removed turn must not be reintroduced.
                    continue
                start = found + len(patch.anchor)
            end = start + len(patch.source)
            if any(start < hi and end > lo for lo, hi in occupied):
                raise ValueError("Ambiguous overlapping actual-output context spans")
            occupied.append((start, end))
            result[start:end] = patch.actual
            patch.position = start
            retained.append(patch)
            applied_tokens += len(patch.actual) // 8
            if patch is fresh:
                parent = {"rid": patch.rid, "start_token": start // 8,
                          "tokens": len(patch.actual) // 8,
                          "output_sha256": hashlib.sha256(patch.actual).hexdigest()}
        self.patches = retained
        tokens = array("q")
        tokens.frombytes(result)
        attrs = {"replay_context_mode": "actual_output",
                 "actual_output_history_spans": len(retained),
                 "actual_output_history_tokens": applied_tokens,
                 "actual_output_parent": parent,
                 "actual_output_wire_sha256": hashlib.sha256(result).hexdigest()}
        return tokens.tolist(), attrs

    def commit(self, source_tokens, generated_tokens, *, recorded_output=None, rid=None):
        self.previous_source = array("q", source_tokens).tobytes()
        self.previous_output = array("q", generated_tokens).tobytes()
        self.previous_recorded_output = array("q", recorded_output or []).tobytes()
        self.previous_rid = rid


class ChatTurnContext:
    """Actual-output context for chat recordings whose every prompt extends the previous one.

    A recorded prompt is the previous recorded prompt, the previous assistant turn (its tokens
    up to and including the first end token) and the new messages. The replay prompt is the
    previous replay prompt, every token the model generated in the previous turn, an end token
    when that generation did not end with one, and the same new messages. A generated token
    listed in ``substitutes`` (a media placeholder) is written as its substitute, so the prompt
    keeps one placeholder per uploaded image.
    """

    def __init__(self, end_token_id, substitutes=None, watched=None):
        if type(end_token_id) is not int or end_token_id < 0:
            raise ValueError("chat_turns context needs a nonnegative end token ID")
        self.end = end_token_id
        self.substitutes = {int(k): int(v) for k, v in (substitutes or {}).items()}
        self.watched = {int(k): str(v) for k, v in (watched or {}).items()}
        self.previous_source = None
        self.previous_prompt = None
        self.previous_output = None
        self.previous_rid = None
        self.spliced_turns = 0
        self.spliced_tokens = 0
        self._prepared = None

    def prepare(self, source_tokens):
        source = list(source_tokens)
        attrs = {"replay_context_mode": "actual_output", "actual_output_format": "chat_turns"}
        if self.previous_output is None:
            prompt, parent = source, None
        else:
            start = len(self.previous_source)
            if source[:start] != self.previous_source:
                raise ValueError("chat_turns context: the recorded prompt does not extend the previous one")
            try:
                end = source.index(self.end, start)
            except ValueError:
                raise ValueError(
                    "chat_turns context: no end token closes the recorded assistant turn") from None
            output = [self.substitutes.get(token, token) for token in self.previous_output]
            closed = bool(output) and output[-1] == self.end
            if not closed:
                output.append(self.end)
            prompt = self.previous_prompt + output + source[end + 1:]
            self.spliced_turns += 1
            self.spliced_tokens += len(self.previous_output)
            parent = {"rid": self.previous_rid, "start_token": len(self.previous_prompt),
                      "tokens": len(self.previous_output),
                      "output_sha256": token_digest(self.previous_output)}
            attrs.update(
                actual_output_substituted_tokens=sum(
                    token in self.substitutes for token in self.previous_output),
                actual_output_end_appended=not closed)
        attrs.update(actual_output_history_spans=self.spliced_turns,
                     actual_output_history_tokens=self.spliced_tokens,
                     actual_output_parent=parent,
                     actual_output_wire_sha256=token_digest(prompt))
        self._prepared = (source, prompt)
        return list(prompt), attrs

    def commit(self, source_tokens, generated_tokens, *, recorded_output=None, rid=None):
        """Keep this turn for the next prompt; return what the generation contained."""
        del recorded_output
        source, prompt = self._prepared
        if list(source_tokens) != source:
            raise ValueError("chat_turns context: commit differs from the prepared turn")
        self.previous_source, self.previous_prompt = source, prompt
        self.previous_output = list(generated_tokens)
        self.previous_rid = rid
        self._prepared = None
        counts = {}
        for token in self.previous_output:
            if token in self.watched:
                counts[self.watched[token]] = counts.get(self.watched[token], 0) + 1
        return {"output_watched_tokens": counts} if self.watched else {}


def context_for_trace(metadata):
    """The actual-output context a trace's metadata selects (``actual_output_context``)."""
    spec = metadata.get("actual_output_context")
    if spec is None:
        return ActualOutputContext()
    if not isinstance(spec, dict) or spec.get("format") != "chat_turns":
        raise ValueError(f"unknown actual_output_context: {spec!r}")
    return ChatTurnContext(spec.get("end_token_id"), spec.get("substitute_token_ids"),
                           spec.get("watched_token_ids"))
