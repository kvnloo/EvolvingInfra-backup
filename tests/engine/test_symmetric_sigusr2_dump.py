# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""SGLANG_FAULTHANDLER_SIGUSR2: the stack dump on SIGUSR2 must not crash a process whose other
threads are running Python code."""

import os
import signal
import subprocess
import sys
import textwrap
import time

import pytest

pytest.importorskip("decoupled_engine")

CHILD = textwrap.dedent(
    """
    import threading, time
    import decoupled_engine.srt.disaggregation.symmetric  # installs the SIGUSR2 dump

    def descend(n):
        # Deep enough that every call chain crosses a frame-stack chunk of the thread, so the
        # chunk is allocated and freed again on every pass.
        return 0 if n == 0 else descend(n - 1) + 1

    def busy_python_thread():
        while True:
            descend(400)

    for _ in range(3):
        threading.Thread(target=busy_python_thread, daemon=True).start()
    print("ready", flush=True)
    time.sleep(120)
    """
)


def test_sigusr2_dump_survives_threads_running_python(tmp_path):
    err = tmp_path / "stderr.txt"
    env = dict(os.environ, SGLANG_FAULTHANDLER_SIGUSR2="1")
    with open(err, "w") as stderr:
        child = subprocess.Popen([sys.executable, "-c", CHILD], env=env, stdout=subprocess.PIPE,
                                 stderr=stderr, text=True)
    try:
        assert child.stdout.readline().strip() == "ready"
        sent = 0
        for _ in range(300):
            if child.poll() is not None:
                break
            child.send_signal(signal.SIGUSR2)
            sent += 1
            time.sleep(0.01)
        time.sleep(1.0)
        code = child.poll()
        assert code is None, f"the process ended with {code} after {sent} SIGUSR2 dumps"
    finally:
        child.kill()
        child.wait()
    dumps = err.read_text(errors="replace")
    # The dump of all threads shows the busy threads too, not only the thread the signal hit.
    assert "busy_python_thread" in dumps
    assert "Segfault" not in dumps


SWAPPED_STDERR_CHILD = textwrap.dedent(
    """
    import io, sys, threading, time
    import decoupled_engine.srt.disaggregation.symmetric  # installs the SIGUSR2 dump

    def other_thread_waits():
        time.sleep(60)

    def compile_with_captured_stderr():
        # A library that captures its diagnostics (the CUTLASS DSL compiler) replaces sys.stderr
        # with an object that has no file descriptor while it runs.
        raised = []
        saved, sys.stderr = sys.stderr, io.StringIO()
        try:
            print("ready", file=sys.__stdout__, flush=True)
            deadline = time.monotonic() + 3.0
            while True:
                try:
                    if time.monotonic() >= deadline:
                        break
                    sum(range(1000))
                except Exception as e:
                    raised.append(repr(e))
        finally:
            sys.stderr = saved
        print("raised", raised, flush=True)

    threading.Thread(target=other_thread_waits, daemon=True).start()
    compile_with_captured_stderr()
    """
)


def test_sigusr2_dump_while_stderr_is_replaced(tmp_path):
    err = tmp_path / "stderr.txt"
    env = dict(os.environ, SGLANG_FAULTHANDLER_SIGUSR2="1")
    with open(err, "w") as stderr:
        child = subprocess.Popen([sys.executable, "-c", SWAPPED_STDERR_CHILD], env=env, stdout=subprocess.PIPE,
                                 stderr=stderr, text=True)
    try:
        assert child.stdout.readline().strip() == "ready"
        for _ in range(20):
            child.send_signal(signal.SIGUSR2)
            time.sleep(0.05)
        out, _ = child.communicate(timeout=60)
    finally:
        child.kill()
        child.wait()
    dumps = err.read_text(errors="replace")
    # No exception reaches the code the signal interrupted, and the process finishes normally.
    assert child.returncode == 0, dumps[-2000:]
    assert out.strip() == "raised []"
    # The dump of all threads still reaches the process's stderr.
    assert "other_thread_waits" in dumps
