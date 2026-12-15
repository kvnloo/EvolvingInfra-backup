# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""PeerKVBackend's owner RPCs over a real ZMQ REQ/REP pair on localhost.

A timed-out request keeps the socket and its TCP connection, and its late reply never answers
the next request; a release is sent without waiting for its reply; a lookup refused because the
owner rank's pin reserve is full is sent again. Needs the engine (zmq, msgspec).
"""
import threading
import time

import pytest

zmq = pytest.importorskip("zmq")
backend_mod = pytest.importorskip("decoupled_engine.srt.mem_cache.storage.peer_kv.peer_kv_backend")
PeerKVBackend = backend_mod.PeerKVBackend


class Owner:
    """A REP socket that answers request ``n`` after ``delays[n]`` seconds, in arrival order."""

    def __init__(self, delays=None):
        self.ctx = zmq.Context()
        self.sock = self.ctx.socket(zmq.REP)
        self.addr = f"127.0.0.1:{self.sock.bind_to_random_port('tcp://127.0.0.1')}"
        self.delays, self.seen = delays or {}, []
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self):
        while True:
            msg = backend_mod._msgpack_decoder.decode(self.sock.recv())
            self.seen.append(msg["n"])
            time.sleep(self.delays.get(msg["n"], 0.0))
            self.sock.send(backend_mod._msgpack_encoder.encode({"ok": True, "n": msg["n"]}))


def reader():
    r = PeerKVBackend.__new__(PeerKVBackend)
    r._zmq_ctx, r._sockets, r._socket_locks = zmq.Context(), {}, {}
    return r


def test_a_timed_out_request_keeps_the_socket_and_its_late_reply_is_dropped():
    owner, r = Owner(delays={1: 0.3}), reader()
    assert r._rpc(addr=owner.addr, msg={"op": "lookup", "n": 1}, timeout_ms=100) is None
    sock = r._sockets[owner.addr]
    assert r._rpc(addr=owner.addr, msg={"op": "lookup", "n": 2}, timeout_ms=2000) == {"ok": True, "n": 2}
    assert r._sockets[owner.addr] is sock
    assert owner.seen == [1, 2]


def test_a_release_returns_at_once_and_reaches_the_owner_before_the_next_request():
    owner, r = Owner(delays={3: 0.3}), reader()
    started = time.monotonic()
    assert r._rpc(addr=owner.addr, msg={"op": "release", "n": 3}, timeout_ms=200, wait_reply=False) is None
    assert time.monotonic() - started < 0.1
    assert r._rpc(addr=owner.addr, msg={"op": "lookup", "n": 4}, timeout_ms=2000) == {"ok": True, "n": 4}
    assert owner.seen == [3, 4]


def lookup_with(replies):
    r = PeerKVBackend.__new__(PeerKVBackend)
    r._rank, r._lease_ttl_ms, r._lookup_timeout_ms, r._lookup_deadline = 0, 30000, 2000, False
    sent = []

    def rpc(**kwargs):
        sent.append(kwargs["msg"]["op"])
        return dict(replies[min(len(sent), len(replies)) - 1])

    r._rpc = rpc
    return r._lookup(hint={"source_servicer_addr": "127.0.0.1:18100"}, keys=["a"]), sent


def test_a_lookup_refused_for_a_full_pin_reserve_is_sent_again():
    refused = {"ok": True, "num_pages": 0, "lease_id": "", "refused_reason": "kv_reserve"}
    reply, sent = lookup_with([refused, refused, {"ok": True, "num_pages": 5, "lease_id": "L"}])
    assert reply["num_pages"] == 5 and sent == ["lookup"] * 3


def test_a_lookup_refused_for_another_reason_is_not_sent_again():
    reply, sent = lookup_with([{"ok": True, "num_pages": 0, "lease_id": "", "refused_reason": "no_pages"}])
    assert reply["num_pages"] == 0 and sent == ["lookup"]


def test_reserve_retries_stop_after_their_time_budget():
    refused = {"ok": True, "num_pages": 0, "lease_id": "", "refused_reason": "mamba_reserve"}
    started = time.monotonic()
    reply, sent = lookup_with([refused])
    assert reply["refused_reason"] == "mamba_reserve"
    assert 5 <= len(sent) <= 11 and time.monotonic() - started < 1.5
