# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""The worker manager's HTTP service starting and stopping a slot (standard library only): the
bridge command is replaced by a process that sleeps."""
import json
import os
from pathlib import Path
import socket
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import settings  # noqa: E402
import worker_manager  # noqa: E402


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def call(url, body=None, token=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, headers={"X-Experiment-Token": token or ""})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read())


class DeviceHolders(unittest.TestCase):
    def test_processes_that_map_a_gpu_device_file(self):
        with tempfile.TemporaryDirectory() as proc:
            for pid, mapped, cmd in (("123", ["/dev/nvidia0", "/dev/nvidiactl", "/dev/nvidia4"], b"python3\0-m\0sglang"),
                                     ("124", ["/dev/nvidiactl", "/dev/nvidia-uvm"], b"bash"), ("125", [], b"sleep")):
                Path(proc, pid).mkdir(parents=True)
                Path(proc, pid, "maps").write_text("".join(
                    f"7f00000{i}000-7f00000{i}fff rw-s 00000000 00:05 {i} {target}\n" for i, target in enumerate(mapped))
                    + "7f0000100000-7f0000101000 r--p 00000000 08:01 9 /usr/lib/libc.so.6\n")
                Path(proc, pid, "cmdline").write_bytes(cmd)
                Path(proc, pid, "status").write_text("Name:\tx\nPPid:\t7\n")
            holders = worker_manager.gpu_device_holders(proc)
        self.assertEqual(holders, {0: [dict(pid=123, ppid="7", cmd="python3 -m sglang")],
                                   4: [dict(pid=123, ppid="7", cmd="python3 -m sglang")]})


class Manager(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.port = free_port()
        self.calls = []
        self.real = settings.bridge_command

        def fake(w, role, generation, nics, transport, status_file):
            self.calls.append((w["name"], role, generation, transport))
            Path(status_file).write_text(json.dumps(dict(role=role, registered=True)))
            return [sys.executable, "-c", "import time; time.sleep(60)"]

        settings.bridge_command = fake
        cfg = dict(rank=0, ips=["127.0.0.1"], nics={}, transport="tcp", port=self.port, rundir=self.dir.name, token="t",
                   engine_env=settings.engine_env("127.0.0.1", "tcp"),
                   dynamo_env=settings.dynamo_env("127.0.0.1", "127.0.0.1", "ns"))
        self.server = worker_manager.make_server(cfg)
        threading.Thread(target=worker_manager.serve, args=(self.server,), daemon=True).start()
        self.base = f"http://127.0.0.1:{self.port}"
        for _ in range(100):
            try:
                call(self.base + "/status")
                break
            except OSError:
                time.sleep(0.05)

    def tearDown(self):
        self.server.shutdown()
        settings.bridge_command = self.real
        self.dir.cleanup()

    def test_start_status_stop(self):
        out = call(self.base + "/start", dict(slot=1, role="decode", generation=0), "t")
        self.assertEqual((out["role"], out["generation"], out["worker"]), ("decode", 0, "w01"))
        self.assertIsNotNone(out["pid"])
        status = call(self.base + "/status")["slots"]["1"]
        self.assertTrue(status["bridge"]["registered"])
        self.assertEqual(self.calls, [("w01", "decode", 0, "tcp")])
        env = json.loads(Path(self.dir.name, "w01", "g0", "command.json").read_text())["env"]
        self.assertEqual((env["SGLANG_HOST_IP"], env["NO_PROXY"], env["DYN_NAMESPACE"]), ("127.0.0.1", "*", "ns"))
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "4,5,6,7")  # slot 1 sees only its GPUs
        with self.assertRaises(urllib.error.HTTPError):  # one engine per slot
            call(self.base + "/start", dict(slot=1, role="decode", generation=1), "t")
        stopped = call(self.base + "/stop", dict(slot=1), "t")
        self.assertTrue(stopped["stopped"])
        self.assertIsNone(call(self.base + "/status")["slots"]["1"]["pid"])
        again = call(self.base + "/start", dict(slot=1, role="prefill", generation=1), "t")
        self.assertEqual((again["role"], again["generation"]), ("prefill", 1))
        call(self.base + "/stop", dict(slot=1), "t")

    def test_stop_kills_an_engine_left_behind_and_waits_for_its_gpus(self):
        # The bridge exits on SIGTERM but its engine, in its own process group, ignores SIGTERM (as a
        # process hung in Mooncake's destructor does); the manager SIGKILLs the group, then waits until
        # the slot's GPUs hold less than GPU_FREE_MIB.
        def bridge_with_stuck_engine(w, role, generation, nics, transport, status_file):
            code = ("import json, subprocess, sys, time\n"
                    "e = subprocess.Popen([sys.executable, '-c', 'import signal, time; "
                    "signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(120)'], start_new_session=True)\n"
                    f"json.dump(dict(role={role!r}, registered=True, engine_pid=e.pid), open({status_file!r}, 'w'))\n"
                    "time.sleep(120)\n")
            return [sys.executable, "-c", code]

        settings.bridge_command = bridge_with_stuck_engine
        slot = self.server.slots[0]
        readings = iter([{0: 30000, 1: 30000, 2: 30000, 3: 30000}, {0: 9000, 1: 0, 2: 0, 3: 0}])
        # GPU 4 is the other slot's; 2,121 MiB on GPU 0 is held outside the engine (as on B4's node 1)
        slot.gpu_used = lambda: next(readings, {0: 2121, 1: 0, 2: 0, 3: 0, 4: 70000})
        slot.gpu_processes = lambda: [dict(pid="77", name="python3", mib="2121", gpu=0), dict(pid="78", name="x",
                                                                                         mib="70000", gpu=4)]
        call(self.base + "/start", dict(slot=0, role="prefill", generation=0), "t")
        for _ in range(100):
            if slot.engine_pid():
                break
            time.sleep(0.05)
        engine = slot.engine_pid()
        stopped = call(self.base + "/stop", dict(slot=0), "t")
        self.assertEqual((stopped["forced_kill"], stopped["engine_group_left"]), (False, True))
        self.assertGreaterEqual(stopped["gpus"]["seconds"], 2)  # two readings with memory held, 2 s apart
        self.assertEqual(stopped["gpus"]["used_mib"], {"0": 2121, "1": 0, "2": 0, "3": 0})
        self.assertEqual(stopped["gpus"]["processes"], [dict(pid="77", name="python3", mib="2121", gpu=0)])
        for _ in range(100):
            try:
                os.kill(engine, 0)
            except ProcessLookupError:
                break
            time.sleep(0.05)
        else:
            self.fail("the engine left behind is still alive")

    def test_stop_fails_when_the_gpus_stay_occupied(self):
        settings.bridge_command = lambda *args: [sys.executable, "-c", "import time; time.sleep(60)"]
        slot = self.server.slots[1]
        slot.gpu_used = lambda: {4: 0, 5: 50000, 6: 0, 7: 0}
        slot.gpu_processes = lambda: []
        call(self.base + "/start", dict(slot=1, role="decode", generation=0), "t")
        limit, worker_manager.GPU_FREE_TIMEOUT_S = worker_manager.GPU_FREE_TIMEOUT_S, 0
        try:
            with self.assertRaises(urllib.error.HTTPError) as e:
                call(self.base + "/stop", dict(slot=1), "t")
            self.assertIn("still hold memory", json.loads(e.exception.read())["message"])
        finally:
            worker_manager.GPU_FREE_TIMEOUT_S = limit

    def test_refuses_a_wrong_token(self):
        with self.assertRaises(urllib.error.HTTPError) as e:
            call(self.base + "/start", dict(slot=0, role="prefill", generation=0), "wrong")
        self.assertEqual(e.exception.code, 403)
        self.assertEqual(self.calls, [])


if __name__ == "__main__":
    unittest.main()
