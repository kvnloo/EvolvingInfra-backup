# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""examples/modal/pear_checks.py: returns (D->P host returns against the conversation's next turn) and faults."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples" / "modal"))
import pear_checks  # noqa: E402

MONO_TO_UNIX = 1_000_000.0


def trace(rid, recv, prefill_chunks, done=None):
    return dict(rid=rid, scheduler_recv_time=recv - MONO_TO_UNIX, mono_to_unix=MONO_TO_UNIX,
                num_prefill_chunks=prefill_chunks, cached_tokens=512,
                prefill_finished_time=(done - MONO_TO_UNIX) if done else 0.0)


def write_phase(phase: Path):
    def line(event, oid, t, **fields):
        extra = " ".join(f"{k}={v}" for k, v in fields.items())
        return f"[2026-11-24 13:00:00 TP0] host_return event={event} oid={oid} {extra} t_ms={int(t * 1000)}\n"

    (phase / "w01.log").write_text(  # the D: two returns, of ep-t000 and of ep-t001
        line("queued", "hr:a", 1_000_100.0, rid="ep-t000", prompt=1000, tokens=512)
        + line("notified", "hr:a", 1_000_100.1)
        + line("queued", "hr:b", 1_000_200.0, rid="ep-t001", prompt=2000, tokens=512)
        + line("notified", "hr:b", 1_000_200.1))
    (phase / "w00.log").write_text(  # the P
        line("import_started", "hr:a", 1_000_100.15, matched=1024, requested=512)
        + line("import_done", "hr:a", 1_000_100.6, status="complete", loaded=512)
        + line("import_started", "hr:b", 1_000_200.2, matched=2048, requested=512)
        + line("import_done", "hr:b", 1_000_201.0, status="complete", loaded=512))
    for worker, records in (
            # ep-t001 reaches its P after the landing of hr:a; ep-t002 reaches it before hr:b lands.
            ("w00", [trace("ep-t001", 1_000_100.9, 1, done=1_000_101.0),
                     trace("ep-t002", 1_000_200.5, 1, done=1_000_201.3)]),
            # A late-D candidate received ep-t001 when the router placed it, before the landing.
            ("w01", [trace("ep-t001", 1_000_100.3, 0)])):
        directory = phase / "sched-trace" / worker
        directory.mkdir(parents=True)
        (directory / "req_trace.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))


def test_a_next_turn_counts_as_first_only_when_it_reached_its_prefill_worker_before_the_landing(tmp_path):
    write_phase(tmp_path)
    out = pear_checks.returns([str(tmp_path)])
    assert out["next_turn_paired"] == 2 and out["next_turn_first"] == 1 and out["next_turn_first_share"] == 0.5
    assert out["stage_at_arrival"] == {"P import": 1}
    assert out["still_to_land_s"][50] == 0.5
    landed = {r["oid"]: round(r["landed_s"], 3) for r in out["rows"]}
    assert landed == {"hr:a": 0.6, "hr:b": 1.0}
    assert out["next_turn_first_turns"]["prefill_done_s"][50] == 0.8
    assert out["return_first_turns"]["prefill_done_s"][50] == 0.1


def test_faults_matches_injected_faults_to_ended_imports_migrations_and_resumes(tmp_path):
    def line(rank, text):
        return f"[2026-11-24 15:00:00 TP{rank}] {text}\n"

    (tmp_path / "w01.log").write_text(
        line(0, "pull reader: transfer 11 (ep-t003) READ fault injected: fail")
        + line(1, "pull reader: transfer 12 (ep-t004) READ fault injected: timeout")
        + line(1, "pull reader: transfer 12 quarantined (transport fence kept): injected READ timeout; "
                  "quarantined 1, recovered 0")
        + line(1, "pull reader: transfer 12 recovered from quarantine: its READ stopped; quarantined 1, recovered 1")
        + "".join(line(rank, f"symmetric-pd import rid=ep-t00{3 + i} transfer_id={11 + i} failed (x); "
                             "ending the D-leg for a resume on a new pair")
                  for rank in range(2) for i in range(2)))
    (tmp_path / "router.log").write_text(
        "INFO symmetric_pd: rid=ep-t003 worker=http://d D-leg ended by a failed KV import migrates to a new pair\n"
        "INFO symmetric_pd: rid=ep-t004 worker=http://d D-leg ended by a failed KV import migrates to a new pair\n")
    (tmp_path / "router-placement.jsonl").write_text(
        json.dumps({"rid": "m0-ep-t003"}) + "\n" + json.dumps({"rid": "m0-ep-t004"}) + "\n"
        + json.dumps({"rid": "ep-t005"}) + "\n")
    (tmp_path / "t0.log").write_text(
        "INFO pd_resumed rid='ep-t003' resumed_rid='m0-ep-t003' sent_tokens=0\n"
        "INFO pd_resumed rid='ep-t004' resumed_rid='m0-ep-t004' sent_tokens=0\n")
    out = pear_checks.faults([str(tmp_path)])
    assert out["workers"]["w01"]["TP0"] == dict(
        injected_fail=1, injected_timeout=0, quarantined=0, quarantined_without_fence=0, recovered=0,
        imports_ended=2, ended_for_resume=2)
    assert out["workers"]["w01"]["TP1"]["quarantined"] == out["workers"]["w01"]["TP1"]["recovered"] == 1
    assert (out["injected_transfers"], out["ended_transfers"], out["router_migrations"],
            out["resumed_requests"], out["tokenizer_resumes"]) == (2, 2, 2, 2, 2)
    assert out["injected_not_ended"] == out["ended_not_injected"] == []


def test_gpu_maps_lists_the_gpus_each_engine_process_maps(tmp_path):
    def proc(pid, parent, cmdline, comm, gpus):
        d = tmp_path / str(pid)
        d.mkdir()
        (d / "stat").write_text(f"{pid} ({comm}) S {parent} 1 1 0 -1")
        (d / "cmdline").write_bytes(b"\0".join(a.encode() for a in cmdline) + b"\0")
        (d / "comm").write_text(comm + "\n")
        (d / "maps").write_text("".join(
            f"7f00{g}000-7f00{g}fff rw-s 00000000 00:05 {100 + g}     /dev/nvidia{g}\n" for g in gpus)
            + "7f10-7f11 rw-s 00000000 00:05 9     /dev/nvidiactl\n")

    engine = ["python3", "-m", "decoupled_engine.launch_server", "--port"]
    proc(10, 1, engine + ["30000"], "python3", [0])
    proc(11, 10, ["sglang::scheduler_TP0"], "sglang::schedul", [0])
    proc(12, 10, ["sglang::detokenizer"], "sglang::detoken", [])
    proc(20, 1, engine + ["31000"], "python3", [4])
    proc(21, 20, ["sglang::scheduler_TP0"], "sglang::schedul", [4, 0])  # a context on the other slot's GPU
    proc(30, 1, ["python3", "pear_node.py"], "python3", [])
    out = pear_checks.gpu_maps(str(tmp_path))
    assert set(out) == {"port 30000", "port 31000"}
    assert out["port 30000"]["gpus"] == [0] and sorted(out["port 30000"]["processes"]) == [10, 11, 12]
    assert out["port 31000"]["gpus"] == [0, 4]
    assert out["port 31000"]["processes"][21] == dict(comm="sglang::schedul", gpus=[0, 4])


def test_gpu_minors_maps_device_file_numbers_to_node_gpu_indices():
    minors = [2, 5, 0, 7, 3, 1, 4, 6]  # an AWS p5 node: GPU index -> NVML minor number
    nvml = SimpleNamespace(nvmlInit=lambda: None, nvmlDeviceGetCount=lambda: 8,
                           nvmlDeviceGetHandleByIndex=lambda i: i, nvmlDeviceGetMinorNumber=lambda h: minors[h])
    table = pear_checks.gpu_minors(nvml)
    assert sorted(table[m] for m in (0, 2, 5, 7)) == [0, 1, 2, 3]  # the P slot's device files
    assert sorted(table[m] for m in (1, 3, 4, 6)) == [4, 5, 6, 7]


def _load_score_py():
    import importlib.util
    path = Path(__file__).resolve().parents[2] / "benchmarks" / "replay" / "score.py"
    spec = importlib.util.spec_from_file_location("replay_score_for_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _lifecycle(path: Path, first_s: float, requests):
    """One Trie process's lifecycle file: (id, admit s, warm, end s, "complete" | error class)."""
    ns = lambda s: int(s * 1e9)  # noqa: E731
    events = [dict(event="TRIE_START", ts_ns=ns(first_s), request=dict(experiment_request_id="-"), attrs={})]
    for rid, admit, warm, end, outcome in requests:
        request = dict(experiment_request_id=rid, trace_id_hash="h", cycle_id=0, event_index=1)
        events.append(dict(event="CLIENT_ADMIT", ts_ns=ns(admit), request=request, attrs=dict(warmup=warm)))
        if outcome == "complete":
            attrs = dict(prompt_tokens=100, cached_prompt_tokens=50, completion_tokens=10,
                         client_timing=dict(request_start_ts_ns=ns(admit), first_parsed_token_ts_ns=ns(admit + 1)))
            events.append(dict(event="CLIENT_COMPLETE", ts_ns=ns(end), request=request, attrs=attrs))
        else:
            events.append(dict(event="REQUEST_FAILED", ts_ns=ns(end), request=request, attrs=dict(error_class=outcome)))
    path.write_text("".join(json.dumps(e) + "\n" for e in sorted(events, key=lambda e: e["ts_ns"])))


def test_records_gives_score_py_end_to_end_latency_with_its_median(tmp_path):
    replay = tmp_path / "replay"
    replay.mkdir()
    # Window [1100, 1300): the first event of any process at 1000, skip 100 s, window 200 s.
    _lifecycle(replay / "trie-lifecycle-0.jsonl", 1000.0, [
        ("warm", 1000.0, True, 1010.0, "complete"),       # warm start: left out
        ("early", 1050.0, False, 1060.0, "complete"),     # admitted before the window
        ("a", 1100.0, False, 1110.0, "complete"),         # 10 s
        ("b", 1150.0, False, 1170.0, "complete"),         # 20 s
        ("cut", 1200.0, False, 1210.0, "CancelledError"),  # truncated, not completed
        ("late", 1300.0, False, 1305.0, "complete"),      # admitted at the window's end
    ])
    _lifecycle(replay / "trie-lifecycle-1.jsonl", 1000.5, [
        ("c", 1120.0, False, 1125.0, "complete"),         # 5 s
        ("d", 1290.0, False, 1330.0, "complete"),         # 40 s, completes after the window
    ])
    out = pear_checks.records(str(tmp_path), str(replay), 100, 200)["lifecycle"]
    score = _load_score_py().window_score(str(replay), 100, 200)
    assert out["e2e_n"] == score["completed_model_requests"] == 4
    assert (out["e2e_p95"], out["e2e_p99"]) == (score["e2e_p95"], score["e2e_p99"]) == (40.0, 40.0)
    assert out["e2e_p50"] == 20.0  # of 5, 10, 20, 40 by score.py's percentile rule
    assert (out["window_start_s"], out["window_end_s"]) == (1100.0, 1300.0)
    assert (out["replay_start_s"], out["replay_end_s"]) == (1000.0, 1330.0)


def test_decode_loads_summarises_the_samples_inside_the_span(tmp_path):
    rows = []
    for i in range(10):  # at 10 .. 19: running 10 .. 19
        load = dict(num_running_reqs=10 + i, num_waiting_reqs=2 if i == 3 else 0, token_usage=i / 10,
                    max_running_requests=48, max_total_num_tokens=1000,
                    queues=dict(retracted=0), symmetric=dict(import_active_reqs=1, import_bound_reqs=int(i < 2),
                                                             import_deferred_reqs=0))
        rows.append(json.dumps(dict(at=10.0 + i, load=load)))
    rows.append(json.dumps(dict(at=12.5, error="TimeoutError()")))  # no answer inside the span
    rows.append(json.dumps(dict(at=30.0, load=dict(num_running_reqs=99))))  # outside the span
    rows.append("{truncated")
    path = tmp_path / "d-load.jsonl"
    path.write_text("\n".join(rows) + "\n")
    out = pear_checks.decode_loads(str(path), 10, 20)
    assert out["samples"] == 10 and out["unanswered"] == 2
    assert out["running"] == dict(p50=15, p90=19, p99=19, max=19)
    assert out["samples_with_waiting"] == 1 and out["samples_with_imports_waiting"] == 2
    assert out["token_usage"]["max"] == 0.9 and out["max_total_num_tokens"] == 1000


def test_engine_log_counts_allocator_retries_and_out_of_memory_lines(tmp_path):
    (tmp_path / "w00.log").write_text(
        "[TP0] memory allocation failed with OOM on device 0, retrying\n"
        "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB\n"
        "Traceback (most recent call last):\n"
        "[TP0] Scheduler hit an exception: boom\n")
    (tmp_path / "w01.log").write_text("[TP0] Decode batch, #running-req: 16\n")
    out = pear_checks.engine_log_counts(str(tmp_path))
    assert {k: v for k, v in out["w00"].items() if k != "out_of_memory_examples"} == dict(
        allocator_retry_lines=1, out_of_memory_lines=1, tracebacks=1, scheduler_exceptions=1)
    assert out["w00"]["out_of_memory_examples"] == ["torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB"]
    assert out["w01"]["out_of_memory_lines"] == out["w01"]["allocator_retry_lines"] == 0


def test_sample_loads_writes_one_line_per_sample_and_its_process_id(tmp_path):
    answers = iter([dict(num_running_reqs=3), TimeoutError("slow")])

    def fetch(url):
        assert url == "http://engine"
        answer = next(answers)
        if isinstance(answer, Exception):
            raise answer
        return answer
    out, pid = tmp_path / "d-load.jsonl", tmp_path / "sampler.pid"
    pear_checks.sample_loads("http://engine", str(out), period=0, pid_file=str(pid), count=2, fetch=fetch)
    first, second = [json.loads(line) for line in out.read_text().splitlines()]
    assert first["load"] == dict(num_running_reqs=3) and "error" not in first
    assert "slow" in second["error"] and "load" not in second
    assert pid.read_text() == str(__import__("os").getpid())
