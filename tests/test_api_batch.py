import argparse
import json
from pathlib import Path
import re
import tempfile
import unittest
from unittest import mock

from inference.closed import api_batch
from inference.common import ROOT, load_data, load_prompt
from tests.fixtures import sample_path
from tests.test_inference import system_user_prompt

SAMPLE = sample_path()  # 100 synthetic records, 25 per category


def prepare(output_root, **overrides):
    args = argparse.Namespace(data=SAMPLE, conditions=["haiku55", "gpt6-luna"], prompts=list(api_batch.PROMPTS),
                              reps=[0], sample=None, sample_seed=1, config=api_batch.DEFAULT_CONFIG,
                              output_root=output_root, dry_run=False)
    vars(args).update(overrides)
    api_batch.cmd_prepare(args)
    return next(Path(output_root).iterdir())


def anthropic_success(custom_id, text="1. Prince Albert"):
    return {"custom_id": custom_id, "result": {"type": "succeeded", "message": {
        "id": "msg_1", "model": "claude-haiku-5-5", "stop_reason": "end_turn", "stop_details": None,
        "content": [{"type": "text", "text": text}], "usage": {"input_tokens": 300, "output_tokens": 20}}}}


def openai_success(custom_id, text="1. Prince Albert"):
    return {"id": "batch_req_1", "custom_id": custom_id, "error": None, "response": {
        "status_code": 200, "request_id": "req_1", "body": {
            "id": "resp_1", "model": "gpt-6-luna", "status": "completed", "incomplete_details": None,
            "output": [{"type": "message", "content": [{"type": "output_text", "text": text}]}],
            "usage": {"input_tokens": 300, "output_tokens": 20, "output_tokens_details": {"reasoning_tokens": 0}}}}}


class ConfigTests(unittest.TestCase):
    def test_shipped_config_is_valid_and_reasoning_free(self):
        config = api_batch.load_api_config(api_batch.DEFAULT_CONFIG)
        self.assertEqual(config["max_output_tokens"], 1024)
        self.assertEqual(config["conditions"]["haiku55"]["thinking"], "disabled")
        self.assertEqual(config["conditions"]["gpt6-luna"]["reasoning_effort"], "none")

    def test_rejects_sampling_parameters_and_enabled_thinking(self):
        base = api_batch.read_json(api_batch.DEFAULT_CONFIG)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "c.json"
            for change in ({"temperature": 0.7}, {"thinking": "adaptive"}, {"effort": "xhigh"}):
                bad = json.loads(json.dumps(base))
                bad["conditions"]["haiku55"].update(change)
                path.write_text(json.dumps(bad))
                with self.assertRaises(ValueError):
                    api_batch.load_api_config(path)


class PlanTests(unittest.TestCase):
    def test_stratified_sample_is_balanced_and_reproducible(self):
        rows = load_data(SAMPLE)
        first = api_batch.stratified_sample(rows, 20, 7)
        self.assertEqual(len(first), 20)
        counts = {}
        for row in first:
            counts[row["category"]] = counts.get(row["category"], 0) + 1
        self.assertEqual(set(counts.values()), {5})
        self.assertEqual(first, api_batch.stratified_sample(rows, 20, 7))
        with self.assertRaises(ValueError):
            api_batch.stratified_sample(rows, 21, 7)

    def test_requests_are_stateless_tool_free_and_carry_exact_prompt(self):
        spec = api_batch.load_api_config(api_batch.DEFAULT_CONFIG)["conditions"]
        with tempfile.TemporaryDirectory() as directory:
            prompt = system_user_prompt(directory)
        row = load_data(SAMPLE)[0]
        from inference.common import render_messages
        messages = render_messages(prompt, row)
        claude = api_batch.request_line(spec["haiku55"], "q000000", messages, 1024)["params"]
        self.assertEqual(claude["system"], messages[0]["content"])
        self.assertEqual(claude["messages"], [messages[1]])
        self.assertEqual(claude["thinking"], {"type": "disabled"})
        self.assertEqual(claude["output_config"], {"effort": "medium"})
        luna = api_batch.request_line(spec["gpt6-luna"], "q000001", messages, 1024)
        self.assertEqual(luna["url"], "/v1/responses")
        self.assertEqual(luna["body"]["input"], messages)
        self.assertIs(luna["body"]["store"], False)
        self.assertEqual(luna["body"]["reasoning"], {"effort": "none"})
        for body in (claude, luna["body"]):
            self.assertFalse({"tools", "temperature", "top_p", "top_k", "seed", "previous_response_id"} & set(body))

    def test_prepare_writes_one_request_per_record_prompt_condition_and_rep(self):
        with tempfile.TemporaryDirectory() as directory:
            bundle = prepare(directory, reps=[0, 1])
            plan = api_batch.read_json(bundle / "plan.json")
            self.assertEqual(plan["requests"], 100 * 2 * 2 * 2)
            self.assertEqual(plan["output_files"], 2 * 2 * 2)
            ids = [e["custom_id"] for e in plan["entries"]]
            self.assertEqual(len(ids), len(set(ids)))
            self.assertTrue(all(re.fullmatch(r"[A-Za-z0-9_-]{1,64}", i) for i in ids))
            self.assertEqual(len({u["run_id"] for u in plan["units"].values()}), 8)
            self.assertIn("claude-haiku-5-5__recommended__abstention/seed-1", plan["units"])
            for condition in ("haiku55", "gpt6-luna"):
                self.assertEqual(len(api_batch.read_jsonl(bundle / "requests" / f"{condition}.jsonl")), 400)
            self.assertEqual(api_batch.read_json(bundle / "batches.json"), {})


class ResultTests(unittest.TestCase):
    def test_parse_maps_finish_reasons(self):
        self.assertEqual(api_batch.parse_anthropic(anthropic_success("a"))["finish_reason"], "stop")
        truncated = anthropic_success("a")
        truncated["result"]["message"]["stop_reason"] = "max_tokens"
        self.assertEqual(api_batch.parse_anthropic(truncated)["finish_reason"], "length")
        self.assertFalse(api_batch.parse_anthropic({"custom_id": "a", "result": {"type": "expired"}})["ok"])
        luna = openai_success("b")
        self.assertEqual(api_batch.parse_openai(luna)["reasoning_tokens"], 0)
        luna["response"]["body"].update(status="incomplete", incomplete_details={"reason": "max_output_tokens"})
        self.assertEqual(api_batch.parse_openai(luna)["finish_reason"], "length")
        self.assertFalse(api_batch.parse_openai({"custom_id": "b", "response": None,
                                                 "error": {"code": "batch_expired"}})["ok"])

    def test_collect_writes_scorer_compatible_outputs_and_records_failures(self):
        with tempfile.TemporaryDirectory() as directory:
            bundle = prepare(directory, prompts=["abstention"], sample=8)
            plan = api_batch.read_json(bundle / "plan.json")
            batches = {"haiku55": [{"provider": "anthropic", "batch_id": "msgbatch_1", "request_file": "haiku55.jsonl"}],
                       "gpt6-luna": [{"provider": "openai", "batch_id": "batch_1", "request_file": "gpt6-luna.jsonl"}]}
            api_batch.write_json(bundle / "batches.json", batches)
            lines = {"msgbatch_1": [], "batch_1": []}
            for entry in plan["entries"]:
                if entry["condition"] == "haiku55":
                    lines["msgbatch_1"].append(anthropic_success(entry["custom_id"]))
                else:
                    lines["batch_1"].append(openai_success(entry["custom_id"]))
            lines["batch_1"][0] = {"custom_id": lines["batch_1"][0]["custom_id"], "response": None,
                                   "error": {"code": "batch_expired"}}
            with mock.patch.object(api_batch, "batch_status", side_effect=lambda r: (
                    "ended" if r["provider"] == "anthropic" else "completed", {})), \
                    mock.patch.object(api_batch, "download", side_effect=lambda r: lines[r["batch_id"]]):
                api_batch.cmd_collect(argparse.Namespace(bundle=bundle))
            out = bundle / "outputs/claude-haiku-5-5__recommended__abstention/seed-0.jsonl"
            rows = api_batch.read_jsonl(out)
            self.assertEqual(len(rows), 8)
            gold = {row["id"]: row for row in load_data(SAMPLE)}
            for row in rows:
                for key in ("run_id", "id", "model_alias", "seed", "response", "finish_reason"):
                    self.assertIn(key, row)
                self.assertEqual(row["input"], gold[row["id"]])
            manifest = api_batch.read_json(out.with_suffix(".manifest.json"))
            self.assertEqual(manifest["model_alias"], "claude-haiku-5-5")
            self.assertEqual(manifest["run_id"], rows[0]["run_id"])
            luna = api_batch.read_jsonl(bundle / "outputs/gpt-6-luna__recommended__abstention/seed-0.jsonl")
            self.assertEqual(len(luna), 7)
            self.assertEqual(len(api_batch.read_json(bundle / "failed.json")), 1)


if __name__ == "__main__":
    unittest.main()
