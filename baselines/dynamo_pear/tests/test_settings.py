# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""Commands and configs of the Dynamo baseline: run with `python3 -m unittest discover -s tests` from
baselines/dynamo_pear (standard library only)."""
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import settings  # noqa: E402

NICS = {str(i): ",".join(f"rdmap{4 * i + j}s0" for j in range(4)) for i in range(8)}

# PROGRESS.md section 0.4: the settings both systems share.
SHARED = [("--model-path", "/weights/Qwen3.8-27B-PEAR"), ("--tp-size", "4"), ("--speculative-algorithm", "DFLASH"),
          ("--speculative-draft-model-path", "/weights/Qwen3.8-27B-DFlash2"), ("--page-size", "256"),
          ("--context-length", "262144"), ("--mamba-ssm-dtype", "float32"),
          ("--mamba-radix-cache-strategy", "extra_buffer"), ("--mamba-track-interval", "256"),
          ("--mm-preprocess-cache-size-mb", "4096"), ("--image-processor-backend", "pil")]


def value(cmd, flag):
    return cmd[cmd.index(flag) + 1] if flag in cmd else None


class EngineCommand(unittest.TestCase):
    def test_every_role_and_transport_carries_the_shared_settings(self):
        for w in settings.workers(2):
            for role in ("prefill", "decode"):
                for transport in ("tcp", "efa", "rdma"):
                    cmd = settings.engine_command(w, role, NICS, transport)
                    for flag, v in SHARED:
                        self.assertEqual(value(cmd, flag), v, (flag, role, transport))
                    self.assertIn("--trust-remote-code", cmd)
                    self.assertIn("--enable-cache-report", cmd)
                    self.assertIn("--incremental-streaming-output", cmd)
                    if role == "prefill":
                        self.assertEqual(value(cmd, "--hicache-size"), "62")
                        self.assertIn("--enable-hierarchical-cache", cmd)
                    else:  # upstream: no decode radix cache under DFLASH, so no host tier either
                        self.assertNotIn("--enable-hierarchical-cache", cmd)
                        self.assertNotIn("--hicache-size", cmd)
                    self.assertEqual(value(cmd, "--disaggregation-mode"), role)
                    self.assertEqual(len(cmd), len(set(a for a in cmd if a.startswith("--"))) + sum(
                        1 for a in cmd if not a.startswith("--")), "every flag once")

    def test_each_engine_sees_only_its_gpus(self):
        w1 = settings.workers(1)[1]  # GPUs 4-7
        self.assertEqual(settings.visible_gpus(w1), "4,5,6,7")
        cmd = settings.engine_command(w1, "decode", NICS, "efa")
        self.assertEqual(value(cmd, "--base-gpu-id"), "0")
        devices = json.loads(value(cmd, "--disaggregation-ib-device"))
        self.assertEqual(devices, {str(i): NICS[str(4 + i)] for i in range(4)})  # keyed as the engine sees its GPUs

    def test_slots_use_disjoint_gpus_and_ports(self):
        ws = settings.workers(1)
        a, b = (settings.engine_command(w, "prefill", NICS, "tcp") for w in ws)
        self.assertEqual([settings.visible_gpus(w) for w in ws], ["0,1,2,3", "4,5,6,7"])  # each sees its own as 0-3
        for flag in ("--port", "--nccl-port", "--disaggregation-bootstrap-port"):
            self.assertNotEqual(value(a, flag), value(b, flag), flag)

    def test_transports(self):
        w = settings.workers(1)[0]
        tcp = settings.engine_command(w, "decode", NICS, "tcp")
        self.assertEqual(value(tcp, "--disaggregation-transfer-backend"), "mooncake_tcp")
        self.assertNotIn("--disaggregation-ib-device", tcp)
        efa = settings.engine_command(w, "decode", NICS, "efa")
        self.assertEqual(value(efa, "--disaggregation-transfer-backend"), "mooncake")
        self.assertEqual(json.loads(value(efa, "--disaggregation-ib-device"))["3"], "rdmap12s0,rdmap13s0,rdmap14s0,rdmap15s0")
        self.assertEqual(settings.engine_env("10.0.0.1", "efa")["MOONCAKE_PROTOCOL"], "efa")
        self.assertNotIn("MOONCAKE_PROTOCOL", settings.engine_env("10.0.0.1", "tcp"))
        with self.assertRaises(ValueError):
            settings.engine_command(w, "decode", NICS, "nvlink")

    def test_plain_engines_of_the_probability_check(self):
        w = settings.workers(1)[1]
        ar = settings.plain_command(w, speculative=False, fp32_head=False)
        scorer = settings.plain_command(w, speculative=False, fp32_head=True)
        for cmd in (ar, scorer):
            self.assertNotIn("--speculative-algorithm", cmd)
            self.assertNotIn("--speculative-draft-model-path", cmd)
            self.assertNotIn("--disaggregation-mode", cmd)
            self.assertNotIn("--enable-hierarchical-cache", cmd)
            for flag, v in SHARED:
                if not flag.startswith("--speculative"):
                    self.assertEqual(value(cmd, flag), v, flag)
        self.assertNotIn("--enable-fp32-lm-head", ar)
        self.assertIn("--enable-fp32-lm-head", scorer)

    def test_bridge_wraps_the_engine(self):
        w = settings.workers(1)[1]
        cmd = settings.bridge_command(w, "decode", 3, NICS, "efa", "/tmp/s.json")
        self.assertEqual(cmd[:3], [settings.DYNAMO_PY, "-u", f"{settings.CODE_DIR}/bridge.py"])
        self.assertEqual(value(cmd, "--ipc"), "ipc:///tmp/fpm-w01-g3")
        self.assertEqual(cmd[cmd.index("--") + 1:], settings.engine_command(w, "decode", NICS, "efa"))


class Environment(unittest.TestCase):
    def test_engine_env(self):
        efa = settings.engine_env("10.0.0.1", "efa")
        self.assertEqual((efa["SGLANG_HOST_IP"], efa["MOONCAKE_PROTOCOL"]), ("10.0.0.1", "efa"))
        self.assertNotIn("LD_LIBRARY_PATH", efa)  # Modal's AWS nodes put /opt/amazon/efa/lib first themselves
        self.assertNotIn("MOONCAKE_PROTOCOL", settings.engine_env("10.0.0.1", "tcp"))

    def test_dynamo_env_points_at_rank_0(self):
        env = settings.dynamo_env("10.0.0.2", "10.0.0.1", "ns")
        self.assertEqual(env["ETCD_ENDPOINTS"], "http://10.0.0.1:2379")
        self.assertEqual(env["NATS_SERVER"], "nats://10.0.0.1:4222")
        self.assertEqual(env["DYN_EVENT_PLANE"], "nats")  # metrics reach the planner from every node
        self.assertEqual((env["DYN_SYSTEM_HOST"], env["DYN_EVENT_PLANE_HOST"], env["DYN_NAMESPACE"]),
                         ("10.0.0.2", "10.0.0.2", "ns"))


class Gateway(unittest.TestCase):
    def test_paper_flags_and_workers(self):
        ips = ["10.0.0.1", "10.0.0.2"]
        cmd = settings.smg_command(ips, {0: "prefill", 1: "prefill", 2: "decode", 3: "decode"})
        self.assertEqual(cmd[:2], [settings.SMG_BIN, "launch"])
        for flag, v in (("--policy", "round_robin"), ("--prefill-policy", "cache_aware"), ("--decode-policy", "round_robin"),
                        ("--cache-threshold", "0.3"), ("--balance-abs-threshold", "64"), ("--balance-rel-threshold", "1.5"),
                        ("--max-tree-size", "1073741824"), ("--request-timeout-secs", "3600"),
                        ("--queue-timeout-secs", "3600"), ("--worker-startup-timeout-secs", "3600")):
            self.assertEqual(value(cmd, flag), v, flag)
        for flag in ("--pd-disaggregation", "--disable-retries", "--disable-circuit-breaker"):
            self.assertIn(flag, cmd)
        prefill = [cmd[i + 1:i + 3] for i, a in enumerate(cmd) if a == "--prefill"]
        decode = [cmd[i + 1] for i, a in enumerate(cmd) if a == "--decode"]
        self.assertEqual(prefill, [["http://10.0.0.1:30000", "8998"], ["http://10.0.0.1:31000", "9998"]])
        self.assertEqual(decode, ["http://10.0.0.2:30000", "http://10.0.0.2:31000"])


class Replay(unittest.TestCase):
    def args(self, processes, robots):
        return [dict(a.split("=", 1) for a in argv[3:])
                for argv in settings.trie_commands("/w.jsonl", processes, robots, 600, "/out", "run")]

    def test_processes_split_robots_seeds_and_copies(self):
        args = self.args(3, 12)
        self.assertEqual([a["concurrency"] for a in args], ["4", "4", "4"])
        self.assertEqual([a["seed"] for a in args], ["0", "1", "2"])
        self.assertEqual({a["workload_path"] for a in args}, {"/w.jsonl"})
        self.assertEqual([(a["image_copy_stride"], a["image_copy_offset"]) for a in args], [("3", "0"), ("3", "1"), ("3", "2")])
        self.assertEqual(args[2]["lifecycle_output_jsonl"], "/out/trie-lifecycle-2.jsonl")
        with self.assertRaises(ValueError):
            self.args(5, 12)

    def test_gateway_generate_transport_and_shared_options(self):
        a = self.args(1, 4)[0]
        self.assertEqual((a["transport"], a["endpoint"]), ("sglang_generate", f"http://127.0.0.1:{settings.SMG_PORT}/v1"))
        self.assertNotIn("strict_replay_openai_fast_path", a)  # an OpenAI-transport option
        self.assertNotIn("image_copy_offset", a)
        self.assertEqual((a["image_copy_variants"], a["temperature"], a["top_p"], a["top_k"], a["trajectory_prefix_tokens"]),
                         ("true", "1.0", "0.95", "-1", "10"))
        # run_trie.py's PAPER_ENV, the environment of the Evolving Infra side's replay client
        self.assertEqual(settings.TRIE_ENV, {"TRIE_BENCHMARK_CANCEL_TIMEOUT_S": "180", "TRIE_SKIP_ROW_VALIDATION": "1"})

    def test_lifecycle_fields_trie_requires(self):
        # Trie refuses lifecycle_output_jsonl without run id, cell id, arm (on or off) and a
        # lifecycle_concurrency equal to the process's concurrency.
        for a in self.args(3, 12):
            self.assertTrue(a["lifecycle_run_id"] and a["lifecycle_cell_id"])
            self.assertIn(a["lifecycle_arm"], ("on", "off"))
            self.assertEqual(a["lifecycle_concurrency"], a["concurrency"])

    def test_b5_runs_the_replay_then_the_memory_check(self):
        c = settings.b5_config("run", "/explore.jsonl", 60, 5, 1200, "/smoke.jsonl", 96, 8, 600, "T")
        self.assertEqual((c["kind"], c["n_nodes"], c["n_p"], c["transport"], c["planner"]), ("b5", 1, 1, "tcp", None))
        self.assertEqual((c["replay"]["workload"], c["replay"]["concurrency"], c["replay"]["processes"],
                          c["replay"]["duration_s"], c["replay"]["sample_s"], c["replay"]["sample_skip_s"]),
                         ("/explore.jsonl", 60, 5, 1200, 2, 300))
        self.assertEqual((c["memcheck"]["workload"], c["memcheck"]["concurrency"], c["memcheck"]["processes"],
                          c["memcheck"]["duration_s"]), ("/smoke.jsonl", 96, 8, 600))
        self.assertNotIn("sample_s", c["memcheck"])  # the memory check samples on its own
        self.assertEqual(c["memcheck"]["env"], c["replay"]["env"])
        p = settings.b5_config("run", "/e.jsonl", 60, 5, 1200, "/s.jsonl", 96, 8, 600, "T", "efa", planner_start_s=120)
        self.assertEqual((p["transport"], p["planner"]["start_s"], p["planner"]["stop_s"]), ("efa", 120, float("inf")))

    def test_conformance_through_generate(self):
        cmd = settings.conformance_command("/o.json")
        for flag, v in (("--mode", "model"), ("--transport", "generate"), ("--tokenizer", settings.MODEL),
                        ("--verify-width", "8"), ("--top-k", "-1"), ("--mixed-batch-check", "lengths"),
                        ("--mixed-batch-lag", "overlap")):
            self.assertEqual(cmd[cmd.index(flag) + 1], v, flag)


class Switch(unittest.TestCase):
    def test_moves_change_roles_on_both_nodes(self):
        c = settings.switch_config("run", "/explore.jsonl", 36, 3, 4200, "T")
        self.assertEqual((c["kind"], c["n_nodes"], c["n_p"], c["transport"], c["planner_mode"]),
                         ("switch", 2, 2, "efa", "acting"))
        self.assertEqual(c["script"], [[600, 1, 3], [300, 2, 2], [300, 3, 1], [300, 2, 2]])
        self.assertEqual((c["replay"]["concurrency"], c["replay"]["processes"], c["replay"]["duration_s"]), (36, 3, 4200))
        self.assertEqual(settings.switch_config("run", "/w", 36, 3, 600, "T", moves=[[60, 1, 3]])["script"], [[60, 1, 3]])
        with self.assertRaises(ValueError):
            settings.switch_config("run", "/w", 36, 3, 600, "T", planner="off")

    def test_engine_stop_and_efa_logging(self):
        w = settings.workers(1)[0]
        cmd = settings.bridge_command(w, "decode", 0, {}, "efa", "/s.json")
        self.assertEqual(cmd[cmd.index("--grace-s") + 1], str(settings.BRIDGE_GRACE_S))
        for transport in ("efa", "tcp"):  # libfabric logs nothing when unset (0.4)
            self.assertNotIn("FI_LOG_LEVEL", settings.engine_env("10.0.0.1", transport))
            # idle connections outlive every client's pool (gateway 50 s, Evolving Infra's router 90 s)
            self.assertEqual(settings.engine_env("10.0.0.1", transport)["SGLANG_TIMEOUT_KEEP_ALIVE"], "120")
        # same-node KV over the EFA device, not libfabric's shared-memory path (0.4)
        self.assertEqual(settings.engine_env("10.0.0.1", "efa")["FI_EFA_ENABLE_SHM_TRANSFER"], "0")
        self.assertNotIn("FI_EFA_ENABLE_SHM_TRANSFER", settings.engine_env("10.0.0.1", "tcp"))


class Planner(unittest.TestCase):
    def test_paper_planner(self):
        c = settings.planner_config(64, "ns")
        self.assertEqual((c["environment"], c["backend"], c["mode"], c["optimization_target"]),
                         ("virtual", "sglang", "disagg", "throughput"))
        self.assertEqual((c["max_gpu_budget"], c["min_gpu_budget"], c["prefill_engine_num_gpu"],
                          c["decode_engine_num_gpu"], c["min_endpoint"], c["load_adjustment_interval_seconds"]),
                         (64, 64, 4, 4, 1, 5))

    def test_initial_roles(self):
        self.assertEqual(settings.initial_roles(4, 2), {0: "prefill", 1: "prefill", 2: "decode", 3: "decode"})


if __name__ == "__main__":
    unittest.main()
