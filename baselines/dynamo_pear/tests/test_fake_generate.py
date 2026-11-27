# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""The stand-in /generate of the client check (standard library only; requests without images)."""
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import sys
import threading
import unittest
import urllib.error
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "checks"))
import fake_generate  # noqa: E402


def post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=30)


class FakeGenerate(unittest.TestCase):
    def setUp(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), fake_generate.Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def tearDown(self):
        self.server.shutdown()

    def body(self, rid, tokens):
        return {"input_ids": [1, 2, 3], "rid": rid, "stream": True,
                "sampling_params": {"max_new_tokens": tokens, "ignore_eos": True}}

    def test_streams_the_requested_length_in_new_chunks(self):
        chunks = []
        with post(self.url + "/generate", self.body("a", 130)) as r:
            for raw in r:
                line = raw.decode().strip()
                if line.startswith("data:") and line != "data: [DONE]":
                    chunks.append(json.loads(line[5:]))
        self.assertEqual(sum(len(c["output_ids"]) for c in chunks), 130)
        self.assertEqual([c["meta_info"]["completion_tokens"] for c in chunks], [64, 128, 130])
        self.assertEqual(chunks[-1]["meta_info"]["finish_reason"], {"type": "length", "length": 130})
        self.assertEqual(chunks[0]["meta_info"]["prompt_tokens"], 3)

    def test_refuses_a_request_id_in_flight(self):
        first = post(self.url + "/generate", self.body("same", 2000))  # 10 s at TOKENS_PER_S
        with self.assertRaises(urllib.error.HTTPError) as e:
            post(self.url + "/generate", self.body("same", 10))
        self.assertIn("Duplicate request ID", json.loads(e.exception.read())["error"])
        first.close()


if __name__ == "__main__":
    unittest.main()
