"""A normal GLM punctuation token is not evidence of forced-state leakage."""
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

target = Path(os.environ.get("CONFORMANCE_TEST_TARGET", Path(__file__).resolve().parents[1] / "scripts/sglang_strict_replay_conformance.py"))
spec = importlib.util.spec_from_file_location("conformance", target)
checker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checker)


class SentinelTests(unittest.TestCase):
    recorded_control_ids = [576, 9101, 374, 39483, 323, 8204, 624, 785, 9101, 374, 39483, 323, 8204, 13, 154827, 198, 3838, 374, 279, 9101, 1075, 3351, 5267, 40, 2776, 14579, 11, 358, 4157, 3410, 1931, 7246, 9101, 1995, 13, 154827, 198, 6713, 498, 3291, 752, 264, 21594, 911, 279, 9101, 5267, 10229, 1521, 279, 9101, 1895, 1184, 311, 36688, 5267, 17922, 432, 572, 2480, 315, 8599, 0, 154827]

    def probe(self, *, leak=False, broken_control=False):
        def native(client, base, prompt, length, *, label, forced=None, forbidden_tokens=None):
            if forced is not None:
                self.assertIsNone(forbidden_tokens)
                return {"output_ids": list(forced)}
            ids = list(self.recorded_control_ids) if length == 64 else [2] * length
            # A benign batch variant contains ! unless explicitly excluded.
            if "normal" in label and "reference" not in label and forbidden_tokens is None:
                ids[27] = 0
            if leak and label == "mixed-batch normal":
                ids[2] = 154878
            if broken_control and label == "mixed-batch control-0 normal":
                ids[2] = 154878
            return {"output_ids": ids}
        with patch.object(checker, "_FORCED_ALPHABET", (154878,154879)), patch.object(checker, "_native_generate", side_effect=native), patch.object(
                checker, "_forced_result", return_value={"output_tokens": 1}):
            return checker._mixed_batch_probe(None, "http://local", {"prompt_token_ids": [2,3]}, 6, False, "overlap")

    def test_benign_normal_punctuation_does_not_look_like_leakage(self):
        result = self.probe()
        self.assertEqual(result["status"], "pass")

    def test_real_marker_leak_still_fails(self):
        with self.assertRaisesRegex(RuntimeError, "forced request state leaked"):
            self.probe(leak=True)

    def test_unusable_control_fails_before_claiming_leakage(self):
        with self.assertRaisesRegex(RuntimeError, "control-0 naturally emitted a sentinel"):
            self.probe(broken_control=True)

    def test_bias_only_applies_to_ordinary_probes(self):
        calls = []
        class Response:
            def raise_for_status(self): pass
            def json(self): return {"output_ids":[2]}
        class Client:
            def post(self, url, json):
                calls.append(json)
                return Response()
        checker._native_generate(Client(), "http://local", [3], 1, label="normal", forbidden_tokens={0,1})
        checker._native_generate(Client(), "http://local", [3], 1, label="forced", forced=[0])
        self.assertEqual(calls[0]["sampling_params"]["logit_bias"], {"0":-1e9,"1":-1e9})
        self.assertNotIn("logit_bias", calls[1]["sampling_params"])
        self.assertEqual(calls[1]["sampling_params"]["forced_output_token_ids"],[0])

    def test_marker_argument_rejects_ambiguous_configuration(self):
        import argparse
        self.assertEqual(checker._sentinel_ids_arg("154878,154879"), (154878,154879))
        for value in ("0,0", "-1,2", "1", "a,b", "1,2,3"):
            with self.assertRaises(argparse.ArgumentTypeError):
                checker._sentinel_ids_arg(value)
        self.assertEqual(checker._forced_pattern(5, 1, (154878,154879)), [154879,154878,154879,154878,154879])

    def test_native_responses_are_preserved_for_diagnosis(self):
        class Response:
            def raise_for_status(self): pass
            def json(self): return {"output_ids":[0], "meta_info":{"completion_tokens":1}}
        class Client:
            def post(self, url, json): return Response()
        with tempfile.TemporaryDirectory() as tmp, patch.object(checker, "_NATIVE_CAPTURE_PATH", Path(tmp)/"native.jsonl"):
            body = checker._native_generate(Client(), "http://local", [3], 1, label="mixed normal", forbidden_tokens={0,1})
            saved=json.loads((Path(tmp)/"native.jsonl").read_text())
            self.assertEqual(saved["response"],body)
            self.assertEqual(saved["label"],"mixed normal")


WIDTH = 8
SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": -1}


def fake_engine(*, leak=False, ignore_bias=False, proposed_per_round=WIDTH - 1, echo=True):
    """A native /generate that honors each request's own logit bias and length."""
    def native(client, base, prompt, length, *, label, forced=None, forbidden_tokens=None,
               sampling=None, favored_token=None):
        assert forced is None and sampling == SAMPLING
        ids = [500 + i for i in range(length)]
        if favored_token is not None and not ignore_bias:
            ids = [favored_token] * length
        if leak and label == "mixed-batch normal":
            ids[3] = 0
        rounds = max(length - 1, 0)
        meta = {"spec_verify_ct": rounds, "spec_num_proposed_drafts": rounds * proposed_per_round,
                "spec_num_correct_drafts": 0, "spec_accept_sequence_digest": "0" * 32,
                "prompt_tokens": len(prompt)}
        if not echo:  # an upstream server behind a gateway: no echo, no proposed-draft counter
            meta.pop("spec_num_proposed_drafts")
            return {"output_ids": ids, "meta_info": meta}
        return {"output_ids": ids, "prompt_token_ids": list(prompt), "meta_info": meta}
    return native


class ModelModeTests(unittest.TestCase):
    trace = {"prompt_token_ids": [2, 3, 4]}

    def mixed(self, **kwargs):
        with patch.object(checker, "_native_generate", side_effect=fake_engine(**kwargs)):
            return checker._model_mixed_batch_probe(None, "http://local", self.trace, WIDTH, SAMPLING, True,
                                                    "overlap")

    def test_requests_keep_their_own_sampling_in_a_mixed_batch(self):
        result = self.mixed()
        self.assertEqual(result["status"], "pass")
        self.assertEqual(result["normal_tokens"], 65)
        favored = [r for r in result["requests"] if r["kind"] == "favored"]
        self.assertEqual(sorted(r["output_tokens"] for r in favored), [1, 2, 7, 8, 9, 17])

    def test_a_sentinel_in_the_excluding_request_is_a_leak(self):
        with self.assertRaisesRegex(RuntimeError, "leaked between requests"):
            self.mixed(leak=True)

    def test_a_sentinel_request_that_ignores_its_bias_fails(self):
        with self.assertRaisesRegex(RuntimeError, "left its certain sentinel"):
            self.mixed(ignore_bias=True)

    def test_verify_rounds_must_propose_width_minus_one_drafts(self):
        with patch.object(checker, "_native_generate", side_effect=fake_engine(proposed_per_round=5)):
            with self.assertRaisesRegex(RuntimeError, "not 7 per round"):
                checker._model_boundary_probe(None, "http://local", self.trace, WIDTH, SAMPLING, True)

    def test_favored_requests_bias_one_token_and_keep_sampling(self):
        calls = []
        class Response:
            def raise_for_status(self): pass
            def json(self): return {"output_ids": [0]}
        class Client:
            def post(self, url, json):
                calls.append(json)
                return Response()
        checker._native_generate(Client(), "http://local", [3], 1, label="favored", favored_token=0,
                                 sampling=SAMPLING)
        params = calls[0]["sampling_params"]
        self.assertEqual(params["logit_bias"], {"0": 1e9})
        self.assertEqual((params["temperature"], params["top_p"], params["top_k"]), (1.0, 0.95, -1))
        self.assertTrue(params["ignore_eos"])

    def test_model_mode_report_validates_and_rejects_tampering(self):
        args = SimpleNamespace(temperature=1.0, top_p=0.95, top_k=-1, verify_width=WIDTH,
                               require_accept_digest=True, endpoint="http://local/v1", api_key="x",
                               model="pear", max_tokens=32, mixed_batch_lag="strict")

        def collect(api, model, prompt, max_tokens, sampling):
            ids = list(prompt) if isinstance(prompt, list) else [len(prompt), 7]
            return {"prompt_token_ids": ids, "output_token_ids": [9] * max_tokens}

        def native(*a, label, **k):
            body = fake_engine()(*a, label=label, **k)
            if "normal" in label:
                time.sleep(0.05)  # the long request finishes last
            return body

        with patch.object(checker, "_model_collect", side_effect=collect), \
                patch.object(checker, "_native_generate", side_effect=native), \
                patch.object(checker, "_model_trie_gate",
                             return_value={"completed_requests": 2, "failed_requests": 0}), \
                patch.object(checker, "OpenAI", lambda **k: None):
            report = checker.run_model_mode(args, ["a prompt", "another prompt"])
        expected = dict(expected_endpoint="http://local/v1", expected_model="pear", expected_width=WIDTH,
                        expected_workload_blake2b=report["workload_blake2b"], expected_sampling=SAMPLING)
        checker.validate_model_report(json.loads(json.dumps(report)), **expected)
        tampered = json.loads(json.dumps(report))
        tampered["boundary_probe"]["requests"][3]["output_tokens"] = 7
        with self.assertRaisesRegex(ValueError, "not exact"):
            checker.validate_model_report(tampered, **expected)
        with self.assertRaisesRegex(ValueError, "sampling mismatch"):
            checker.validate_model_report(report, **{**expected, "expected_sampling": {"temperature": 0.0}})

    def test_report_is_written_on_volumes_without_hard_links(self):
        def refuse(*args):
            raise PermissionError(1, "Operation not permitted")

        with tempfile.TemporaryDirectory() as tmp, patch.object(checker.os, "link", side_effect=refuse), \
                patch("builtins.print"):
            path = Path(tmp) / "report.json"
            self.assertEqual(checker._write_report({"mode": "model"}, str(path)), 0)
            self.assertEqual(json.loads(path.read_text()), {"mode": "model"})
            self.assertEqual(sorted(p.name for p in Path(tmp).iterdir()), ["report.json"])
            with self.assertRaises(FileExistsError):
                checker._write_report({"mode": "model"}, str(path))

    def test_generate_transport_checks_width_where_the_server_reports_drafts(self):
        args = SimpleNamespace(temperature=1.0, top_p=0.95, top_k=-1, verify_width=WIDTH,
                               require_accept_digest=True, endpoint="http://engine/v1", api_key="x",
                               model="pear", max_tokens=32, mixed_batch_lag="strict", transport="generate",
                               tokenizer="/models/pear", mixed_batch_check="bias")

        def native(*a, label, **k):
            body = fake_engine()(*a, label=label, **k)
            if "normal" in label:
                time.sleep(0.05)
            return body

        tokenizer = lambda text, add_special_tokens: SimpleNamespace(input_ids=[len(text), 3, 4])  # noqa: E731
        with patch.object(checker, "_native_generate", side_effect=native), \
                patch.object(checker, "_model_trie_gate", return_value={"completed_requests": 2, "failed_requests": 0}), \
                patch("transformers.AutoTokenizer.from_pretrained", return_value=tokenizer):
            report = checker.run_model_mode(args, ["a prompt", "another prompt"])
        self.assertEqual(report["boundary_probe"]["requests"][-1]["spec"]["spec_num_proposed_drafts"],
                         16 * (WIDTH - 1))

    def test_generate_transport_runs_without_echo_or_logit_bias(self):
        args = SimpleNamespace(temperature=1.0, top_p=0.95, top_k=-1, verify_width=WIDTH,
                               require_accept_digest=True, endpoint="http://gateway/v1", api_key="x",
                               model="pear", max_tokens=32, mixed_batch_lag="strict", transport="generate",
                               tokenizer="/models/pear", mixed_batch_check="lengths")
        gates = []

        def native(*a, label, **k):
            body = fake_engine(ignore_bias=True, echo=False)(*a, label=label, **k)
            if "normal" in label:
                time.sleep(0.05)
            return body

        tokenizer = lambda text, add_special_tokens: SimpleNamespace(input_ids=[len(text), 3, 4])  # noqa: E731
        with patch.object(checker, "_native_generate", side_effect=native), \
                patch.object(checker, "_model_trie_gate",
                             side_effect=lambda *a: gates.append(a[-1]) or {"completed_requests": 2,
                                                                          "failed_requests": 0}), \
                patch("transformers.AutoTokenizer.from_pretrained", return_value=tokenizer):
            report = checker.run_model_mode(args, ["a prompt", "another prompt"])
        self.assertEqual(report["transport"], "generate")
        self.assertEqual(gates, ["sglang_generate", "sglang_generate"])
        self.assertEqual(report["mixed_batch_probe"]["check"], "lengths")
        checker.validate_model_report(json.loads(json.dumps(report)), expected_endpoint="http://gateway/v1",
                                      expected_model="pear", expected_width=WIDTH,
                                      expected_workload_blake2b=report["workload_blake2b"],
                                      expected_sampling=SAMPLING)
        # Without echo the prompt length is checked.
        with self.assertRaisesRegex(RuntimeError, "prompt length differs"):
            checker._model_result({"output_ids": [5], "meta_info": {"prompt_tokens": 2}}, [1, 2, 3], 1,
                                  WIDTH, True, "probe")

    def test_forced_mode_keeps_its_width_contract(self):
        import subprocess
        import sys
        run = lambda *a: subprocess.run([sys.executable, str(target), *a], capture_output=True, text=True)  # noqa: E731
        forced = run("--endpoint", "http://127.0.0.1:9/v1", "--model", "m", "--verify-width", "8",
                     "--validate-report", "x.json", "--expected-workload-blake2b", "0" * 32)
        self.assertNotEqual(forced.returncode, 0)
        self.assertIn("between 4 and 7", forced.stderr)
        model = run("--mode", "model", "--endpoint", "http://127.0.0.1:9/v1", "--model", "m", "--verify-width",
                    "8", "--validate-report", "/nonexistent.json", "--expected-workload-blake2b", "0" * 32)
        self.assertNotIn("between 4 and 7", model.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
