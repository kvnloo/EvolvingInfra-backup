# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""GPU -> RDMA device grouping and the engine-settings check (standard library only)."""
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import node  # noqa: E402


def path(*parts):
    return ["", "sys", "devices", *parts]


class NicGroups(unittest.TestCase):
    def test_one_nic_per_gpu(self):
        gpus = {str(i): path(f"pci{i // 4}", f"sw{i}", f"gpu{i}") for i in range(8)}
        nics = {f"mlx5_{i}": path(f"pci{i // 4}", f"sw{i}", f"nic{i}") for i in range(8)}
        self.assertEqual(node.nic_groups(gpus, nics), {str(i): f"mlx5_{i}" for i in range(8)})

    def test_gpus_on_one_bus_get_distinct_nics(self):
        gpus = {str(i): path("pci0", f"gpu{i}") for i in range(2)}
        nics = {f"mlx5_{i}": path("pci0", f"nic{i}") for i in range(2)}
        self.assertEqual(node.nic_groups(gpus, nics), {"0": "mlx5_0", "1": "mlx5_1"})

    def test_every_efa_device_beside_the_gpu(self):
        gpus = {str(i): path(f"pci{i}", "sw", "gpu") for i in range(8)}
        nics = {f"rdmap{i}s0": path(f"pci{i // 4}", "sw", f"efa{i}") for i in range(32)}
        groups = node.nic_groups(gpus, nics)
        self.assertEqual(groups["0"], "rdmap0s0,rdmap1s0,rdmap2s0,rdmap3s0")
        self.assertEqual(groups["2"], "rdmap10s0,rdmap11s0,rdmap8s0,rdmap9s0")  # name order, as the harness sorts
        self.assertEqual(len({n for v in groups.values() for n in v.split(",")}), 32)

    def test_without_pci_paths_index_order(self):
        gpus = {str(i): None for i in range(8)}
        nics = {f"mlx5_{i}": None for i in range(8)}
        self.assertEqual(node.nic_groups(gpus, nics)["5"], "mlx5_5")

    def test_no_devices(self):
        self.assertEqual(node.nic_groups({"0": None}, {}), {})


class Windows(unittest.TestCase):
    def test_before_during_after_each_move(self):
        s = 10 ** 9
        rows = [dict(event="switch_begin", wall_ns=600 * s), dict(event="switch_complete", wall_ns=900 * s),
                dict(event="planner_ack", wall_ns=901 * s),
                dict(event="switch_begin", wall_ns=1200 * s), dict(event="switch_complete", wall_ns=1500 * s)]
        edges = node.window_edges(0, rows, 2400)
        self.assertEqual([(n, a // s, b // s) for n, a, b in edges],
                         [("before", 0, 600), ("during_1", 600, 900), ("after_1", 900, 1200),
                          ("during_2", 1200, 1500), ("after_2", 1500, 2400)])

    def test_no_moves(self):
        self.assertEqual([n for n, _, _ in node.window_edges(0, [], 60)], ["before"])


class EngineAvail(unittest.TestCase):
    def test_last_free_memory_per_rank(self):
        text = "\n".join([
            "[2026-11-24 11:20:09 TP0] Load weight begin. avail mem=77.42 GB",
            "[2026-11-24 11:21:42 TP0] Capture draft verify CUDA graph end. bs=[1, 2], elapsed=12.46 s, "
            "mem usage=0.07 GB, avail mem=7.57 GB.",
            "[2026-11-24 11:21:42 TP1] Capture draft verify CUDA graph end. bs=[1, 2], elapsed=12.50 s, "
            "mem usage=0.07 GB, avail mem=7.61 GB.",
            "[2026-11-24 11:22:01 TP0] max_total_num_tokens=1846784, chunked_prefill_size=8192, max_running_requests=48, "
            "context_len=262144, available_gpu_mem=6.11 GB",
            "[bridge 11:22:02] registered",
        ])
        self.assertEqual(node.engine_avail(text), {"TP0": {"avail_mem": 7.57, "available_gpu_mem": 6.11},
                                                   "TP1": {"avail_mem": 7.61}})


class B5(unittest.TestCase):
    def driver(self, rundir, replay_result):
        import settings
        cfg = settings.b5_config("run", "/explore.jsonl", 60, 5, 1200, "/smoke.jsonl", 96, 8, 600, "T")
        d = node.Driver(cfg, ["10.0.0.1"], rundir, None, lambda: None)
        calls = []
        d.run_replay = lambda: replay_result
        for name in ("stop_engines", "wait_engines", "start_gateway", "start_monitor"):
            setattr(d, name, lambda name=name: calls.append(name))
        d.start_engines = lambda generation=0: calls.append(f"start_engines g{generation}")
        d.run_memcheck = lambda rp, dirname: calls.append(("memcheck", rp["concurrency"], dirname)) or {}
        return d, calls

    def test_memory_check_after_the_replay_on_restarted_engines(self):
        with tempfile.TemporaryDirectory() as rundir:
            Path(rundir, "replay").mkdir()
            Path(rundir, "smg.log").write_text("first gateway")
            d, calls = self.driver(rundir, dict(replay_exit=[0]))
            out = d.run_b5()
            self.assertEqual(calls, ["stop_engines", "start_engines g1", "wait_engines", "start_gateway", "start_monitor",
                                     ("memcheck", 96, "memcheck")])
            self.assertEqual(Path(rundir, "replay", "smg.log").read_text(), "first gateway")
            self.assertEqual(set(out), {"replay", "memcheck"})

    def test_memory_check_runs_when_the_replay_stopped_at_conformance(self):
        with tempfile.TemporaryDirectory() as rundir:  # run_replay returned before creating replay/
            Path(rundir, "smg.log").write_text("first gateway")
            d, calls = self.driver(rundir, dict(conformance=dict(passed=False)))
            d.run_b5()
            self.assertEqual(calls[-1], ("memcheck", 96, "memcheck"))
            self.assertEqual(Path(rundir, "replay", "smg.log").read_text(), "first gateway")


class DecodeLoad(unittest.TestCase):
    @staticmethod
    def row(at, running, waiting=0, prealloc=0, transfer=0, used=0, usage=0.0):
        return dict(at=at, decode=dict(running=running, waiting=waiting, prealloc=prealloc, transfer=transfer,
                                       retracted=0, used_tokens=used, token_usage=usage, max_running=48))

    def test_fields_of_a_decode_snapshot(self):
        load = dict(num_running_reqs=30, num_used_tokens=1_800_000, token_usage=0.97, max_running_requests=48,
                    disaggregation=dict(decode_prealloc_queue_reqs=12, decode_transfer_queue_reqs=2,
                                        decode_retracted_queue_reqs=0, kv_transfer_speed_gb_s=1.5),
                    queues=dict(waiting=1))
        self.assertEqual(node.decode_row(load), dict(running=30, waiting=1, prealloc=12, transfer=2, retracted=0,
                                                     used_tokens=1_800_000, token_usage=0.97, max_running=48,
                                                     kv_transfer_gb_s=1.5))

    def test_waiting_on_kv_or_on_the_request_limit(self):
        rows = [self.row(0, 48, waiting=3, used=100_000, usage=0.05),  # before `since`
                self.row(10, 30, prealloc=12, transfer=2, used=1_792_000, usage=0.97),  # KV full
                self.row(12, 31, prealloc=11, transfer=1, used=1_792_000, usage=0.96),
                self.row(14, 48, waiting=2, used=500_000, usage=0.27),  # the 48-request limit
                dict(at=16, decode="TimeoutError()")]
        s = node.decode_load_summary(rows, since=10)
        self.assertEqual((s["samples"], s["running_max"], s["samples_at_limit"]), (3, 48, 1))
        self.assertEqual((s["samples_waiting_on_kv"], s["samples_waiting_on_request_limit"], s["samples_prealloc_queued"]),
                         (2, 1, 2))
        self.assertEqual(s["kv_tokens_per_request_p50"], 1_792_000 // 32)  # tokens over running + waiting + arriving
        self.assertEqual((s["slots_held_max"], s["samples_waiting_on_slots"]), (50, 0))

    def test_waiting_on_slots_held_by_requests_whose_kv_is_arriving(self):
        # Upstream gives every pre-allocated request a running slot: 4 decode while 44 receive KV.
        s = node.decode_load_summary([self.row(0, 4, prealloc=11, transfer=44, used=500_000, usage=0.27)])
        self.assertEqual((s["samples_waiting_on_slots"], s["samples_waiting_on_kv"], s["slots_held_max"]), (1, 0, 48))

    def test_no_samples(self):
        self.assertEqual(node.decode_load_summary([dict(at=0, decode="error")]), dict(samples=0))


class Settings(unittest.TestCase):
    INFO = dict(tp_size=4, page_size=256, context_length=262144, speculative_algorithm="DFLASH",
                mamba_ssm_dtype="float32", mamba_radix_cache_strategy="extra_buffer", mamba_track_interval=256,
                mm_preprocess_cache_size_mb=4096, image_processor_backend="pil", enable_cache_report=True,
                incremental_streaming_output=True, enable_hierarchical_cache=False,
                disable_radix_cache=True, enable_forward_pass_metrics=True, disaggregation_mode="decode")

    def test_passes_on_the_shared_settings(self):
        self.assertTrue(node.check_settings(self.INFO, "decode")["passed"])

    def test_reports_each_difference(self):
        wrong = node.check_settings(dict(self.INFO, page_size=64), "prefill")["wrong"]
        self.assertEqual(sorted(wrong), ["disaggregation_mode", "enable_hierarchical_cache", "hicache_size", "page_size"])


if __name__ == "__main__":
    unittest.main()
