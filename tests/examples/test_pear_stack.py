# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""examples/modal/pear_stack.py: each engine sees only its slot's four GPUs."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples" / "modal"))
import pear_stack  # noqa: E402

NICS = {str(g): f"rdmap{g}a,rdmap{g}b" for g in range(8)}  # by node GPU index


def flag(cmd, name):
    return cmd[cmd.index(name) + 1]


def test_an_engine_sees_only_its_slot_gpus_and_numbers_them_from_zero():
    for slot, visible in ((0, "0,1,2,3"), (1, "4,5,6,7")):
        for kind in ("symmetric", "plain", "scorer"):
            w = pear_stack.worker(0, slot, kind=kind)
            assert pear_stack.engine_env(w, {"protocol": "efa"}, "10.0.0.1")["CUDA_VISIBLE_DEVICES"] == visible
            assert flag(pear_stack.engine_command(w, {"protocol": "efa"}, NICS, "/t"), "--base-gpu-id") == "0"


def test_the_rdma_device_map_is_keyed_by_the_engine_gpu_index():
    w = pear_stack.worker(0, 1, kind="symmetric")
    cmd = pear_stack.engine_command(w, {"protocol": "efa", "peer_kv": True}, NICS, "/run/pd/trace/w01")
    expected = {str(i): NICS[str(4 + i)] for i in range(4)}
    assert json.loads(flag(cmd, "--disaggregation-ib-device")) == expected
    assert json.loads(flag(cmd, "--mooncake-ib-device")) == expected
    backend = json.loads(flag(cmd, "--hicache-storage-backend-extra-config"))
    assert json.loads(backend["ib_device"]) == expected


def test_a_tcp_engine_has_no_rdma_devices_but_still_sees_only_its_gpus():
    w = pear_stack.worker(0, 1, kind="symmetric")
    cmd = pear_stack.engine_command(w, {"protocol": "tcp"}, NICS, "/t")
    assert "--disaggregation-ib-device" not in cmd and "--mooncake-ib-device" not in cmd
    assert pear_stack.engine_env(w, {"protocol": "tcp"}, "10.0.0.1")["CUDA_VISIBLE_DEVICES"] == "4,5,6,7"


def test_engines_run_the_final_pear_switches_and_the_speculative_ones_only_with_speculation():
    for kind in ("symmetric", "plain", "ar", "scorer"):
        w = pear_stack.worker(0, 0, kind=kind)
        env = pear_stack.engine_env(w, {"protocol": "efa"}, "10.0.0.1")
        cmd = pear_stack.engine_command(w, {"protocol": "efa"}, NICS, "/t")
        speculative = kind in ("symmetric", "plain")
        assert env["SGLANG_PEAR_QK_NORM_ROPE_GATE_VIEW"] == "1"
        if speculative:
            assert {k: env[k] for k in pear_stack.PEAR_SWITCHES} == pear_stack.PEAR_SWITCHES
            assert env["SGLANG_PEAR_TREE"] == "ddtree" and env["SGLANG_PEAR_TREE_GDN"] == "b"
            assert flag(cmd, "--speculative-num-draft-tokens") == "16"
        else:  # the lossless checks' baseline and scorer: a tree switch would fail their startup
            assert not any(k in env for k in pear_stack.PEAR_SPEC_SWITCHES)
            assert "--speculative-num-draft-tokens" not in cmd


def test_efa_engines_do_not_use_libfabric_shared_memory_between_engines_of_a_node():
    w = pear_stack.worker(0, 1, kind="symmetric")
    assert pear_stack.engine_env(w, {"protocol": "efa"}, "10.0.0.1")["FI_EFA_ENABLE_SHM_TRANSFER"] == "0"
    assert "FI_EFA_ENABLE_SHM_TRANSFER" not in pear_stack.engine_env(w, {"protocol": "tcp"}, "10.0.0.1")
    assert "FI_LOG_LEVEL" not in pear_stack.engine_env(w, {"protocol": "efa"}, "10.0.0.1")


def test_symmetric_workers_take_the_static_memory_share_unless_the_plan_names_one():
    sym = pear_stack.worker(0, 0, kind="symmetric")
    cmd = pear_stack.engine_command(sym, {"protocol": "efa"}, NICS, "/t")
    assert flag(cmd, "--mem-fraction-static") == str(pear_stack.MEM_FRACTION_STATIC) == "0.73"
    cmd = pear_stack.engine_command(sym, {"protocol": "efa", "mem_fraction_static": 0.72}, NICS, "/t")
    assert flag(cmd, "--mem-fraction-static") == "0.72"
    cmd = pear_stack.engine_command(sym, {"protocol": "efa", "mem_fraction_static": None}, NICS, "/t")
    assert "--mem-fraction-static" not in cmd  # the engine resolves it
    for kind in ("plain", "ar", "scorer"):
        cmd = pear_stack.engine_command(pear_stack.worker(0, 0, kind=kind), {"protocol": "efa"}, NICS, "/t")
        assert "--mem-fraction-static" not in cmd


def test_every_engine_keeps_an_idle_http_connection_open_for_120_s():
    for kind in ("symmetric", "plain", "ar", "scorer"):
        env = pear_stack.engine_env(pear_stack.worker(0, 0, kind=kind), {"protocol": "efa"}, "10.0.0.1")
        assert env["SGLANG_TIMEOUT_KEEP_ALIVE"] == "120"
    import yaml
    config = yaml.safe_load((Path(__file__).resolve().parents[2] / "examples" / "h100" / "pear.yaml").read_text())
    assert str(config["engine_env"]["SGLANG_TIMEOUT_KEEP_ALIVE"]) == pear_stack.HTTP_KEEP_ALIVE["SGLANG_TIMEOUT_KEEP_ALIVE"]


def test_a_phase_can_leave_out_a_router_flag_without_a_value():
    ws = [pear_stack.worker(0, 0, kind="symmetric", role="prefill"), pear_stack.worker(0, 1, kind="symmetric", role="decode")]
    ips = ["10.0.0.1"]
    full = pear_stack.router_command({}, ws, ips, "/r", None)
    assert "--symmetric-pd-decode-host-return" in full
    cut = pear_stack.router_command({"router_drop": ["--symmetric-pd-decode-host-return"]}, ws, ips, "/r", None)
    assert "--symmetric-pd-decode-host-return" not in cut
    assert [a for a in full if a != "--symmetric-pd-decode-host-return"] == cut
    import pytest
    for bad in (["--copy-price"], ["--no-such-flag"]):  # a flag with a value, a flag the router is not given
        with pytest.raises(AssertionError):
            pear_stack.check_plan({"n_nodes": 1, "phases": [{"name": "p", "router_drop": bad, "workers": ws}]})
