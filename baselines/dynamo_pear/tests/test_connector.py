# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""connector_check.py against a real etcd: the executor's read of planner decisions is never torn and
misses none, where the plain wait-then-get read of Dynamo 1.4.0 can be. Needs Dynamo's runtime and an
etcd binary (the baseline image; app.py::check runs it there); skipped elsewhere."""
import importlib.util
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import unittest

HERE = Path(__file__).resolve().parents[1]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@unittest.skipUnless(importlib.util.find_spec("dynamo") and shutil.which("etcd"), "needs Dynamo's runtime and etcd")
class Connector(unittest.TestCase):
    def test_executor_reads_every_decision_untorn(self):
        port, peer = free_port(), free_port()
        with tempfile.TemporaryDirectory() as d:
            etcd = subprocess.Popen(["etcd", "--data-dir", d, "--listen-client-urls", f"http://127.0.0.1:{port}",
                                     "--advertise-client-urls", f"http://127.0.0.1:{port}",
                                     "--listen-peer-urls", f"http://127.0.0.1:{peer}"],
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            try:
                time.sleep(2)
                env = dict(os.environ, ETCD_ENDPOINTS=f"http://127.0.0.1:{port}")
                p = subprocess.run([sys.executable, str(HERE / "connector_check.py"), "--decisions", "20"],
                                   capture_output=True, text=True, timeout=600, env=env, cwd=HERE)
            finally:
                etcd.terminate()
                etcd.wait(timeout=30)
        self.assertEqual(p.returncode, 0, p.stdout[-3000:] + p.stderr[-3000:])


if __name__ == "__main__":
    unittest.main()
