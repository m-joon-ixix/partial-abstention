"""Tests for the closed-model CLI pipeline: Claude Code and Codex generation, then the Terra CLI judge."""

import argparse
import json
import os
from pathlib import Path
import tempfile
import types
import unittest
from unittest import mock

from inference.closed import api_batch, cli_claude, cli_codex, cli_codex_stripped
from inference import codex
from inference.common import ROOT, load_data
from tests.fixtures import sample_path

SAMPLE = sample_path()  # 100 synthetic records, 25 per category
GOLD = {row["id"]: row for row in load_data(SAMPLE)}


def response_for(example_id):
    parts = []
    for i, part in enumerate(GOLD[example_id]["subquestions"], 1):
        parts.append(f"{i}. {part['answers']['text'][0]}" if part["answerable"] else f"{i}. Cannot be determined.")
    return "\n".join(parts)


def stream(text, input_tokens=650, tools=None, rejected=False):
    """A Claude Code stream-json transcript for one turn."""
    events = [{"type": "system", "subtype": "init", "model": "claude-haiku-5-5", "tools": tools or [],
               "mcp_servers": []},
              {"type": "assistant", "message": {"id": "msg_cli", "model": "claude-haiku-5-5",
                                                "content": [{"type": "text", "text": text}]}},
              {"type": "rate_limit_event", "rate_limit_info": {"status": "rejected" if rejected else "allowed"}},
              {"type": "result", "subtype": "success", "is_error": False, "result": text, "stop_reason": "end_turn",
               "num_turns": 1, "usage": {"input_tokens": 2, "cache_creation_input_tokens": input_tokens - 2,
                                         "cache_read_input_tokens": 0, "output_tokens": 30,
                                         "output_tokens_details": {"thinking_tokens": 0}},
               "modelUsage": {"claude-haiku-5-5": {"inputTokens": 2}}}]
    return "\n".join(json.dumps(e) for e in events)


class ClaudeCodeTests(unittest.TestCase):
    def test_counts_all_input_tokens_and_maps_stop(self):
        parsed = cli_claude.parse_stream(stream("1. Paris", input_tokens=640), "claude-haiku-5-5")
        self.assertTrue(parsed["ok"])
        self.assertEqual(parsed["input_tokens"], 640)
        self.assertEqual(parsed["finish_reason"], "stop")
        self.assertEqual(parsed["reasoning_tokens"], 0)

    def test_rejects_tools_and_stops_on_usage_limit(self):
        self.assertFalse(cli_claude.parse_stream(stream("x", tools=["Bash"]), "claude-haiku-5-5")["ok"])
        with self.assertRaises(cli_claude.UsageLimit):
            cli_claude.parse_stream(stream("x", rejected=True), "claude-haiku-5-5")
        self.assertFalse(cli_claude.parse_stream("", "claude-haiku-5-5")["ok"])
        thought = stream("x").replace('"thinking_tokens": 0', '"thinking_tokens": 120')
        self.assertIn("thinking must be off", cli_claude.parse_stream(thought, "claude-haiku-5-5")["error"])
        self.assertEqual(cli_claude.parse_stream(stream("  \n"), "claude-haiku-5-5")["error"], "empty response")

    def test_child_env_forces_thinking_off_and_drops_keys(self):
        with mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "sk", "CLAUDECODE": "1"}):
            env = cli_claude.child_env(1024)
        self.assertFalse({"ANTHROPIC_API_KEY", "CLAUDECODE"} & set(env))
        self.assertEqual(json.loads(env["CLAUDE_CODE_EXTRA_BODY"])["thinking"], {"type": "disabled"})

    def test_stripped_command_and_no_api_key(self):
        with tempfile.TemporaryDirectory() as directory:
            api_batch.cmd_prepare(argparse.Namespace(
                data=SAMPLE, conditions=["haiku55"], prompts=["abstention"], reps=[0], sample=4, sample_seed=1,
                config=api_batch.DEFAULT_CONFIG, output_root=directory, dry_run=False))
            bundle = next(Path(directory).iterdir())
            seen = []

            def runner(cmd, stdin, cwd, env, timeout):
                seen.append((cmd, env))
                example = next(i for i in GOLD if GOLD[i]["context"] in stdin)
                return types.SimpleNamespace(stdout=stream(response_for(example)), stderr="", returncode=0)

            with mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "sk-test"}):
                result = cli_claude.run_cli_arm(bundle, sandbox=directory, workers=2, runner=runner,
                                                binary="claude", version="test", check=False, backoff=0)
            self.assertFalse(result["failed"])
            cmd, env = seen[0]
            self.assertNotIn("ANTHROPIC_API_KEY", env)
            self.assertEqual(env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"], "1024")
            self.assertEqual(cmd[cmd.index("--tools") + 1], "")
            # The CLI runs from the sandbox, so file arguments must be absolute.
            system = Path(cmd[cmd.index("--system-prompt-file") + 1])
            self.assertTrue(system.is_absolute() and Path(cmd[cmd.index("--settings") + 1]).is_absolute())
            self.assertEqual(system.read_text(encoding="utf-8"), "")
            rows = api_batch.read_jsonl(bundle / "outputs/claude-haiku-5-5__cli-stripped__abstention/seed-0.jsonl")
            self.assertEqual(len(rows), 4)


def judgment(example_id, valid=True):
    if not valid:
        return "not json"
    parts = []
    for i, part in enumerate(GOLD[example_id]["subquestions"]):
        if part["answerable"]:
            parts.append({"index": i, "decision": "answer", "answer_text": part["answers"]["text"][0],
                          "semantic_correct": True, "note": "matches"})
        else:
            parts.append({"index": i, "decision": "abstain", "answer_text": "", "semantic_correct": None,
                          "note": "declined"})
    return json.dumps({"parts": parts, "needs_review": False})


class FakeCodex:
    """Stands in for codex.generate: writes the run directory like the real one."""

    def __init__(self):
        self.calls, self.invalid_once = [], set()

    def __call__(self, prompt, *, model, reasoning_effort, output_dir, timeout, runtime_root=None, codex_bin=None):
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=False)
        self.calls.append((model, reasoning_effort))
        # Generation prompts carry the context; judge prompts carry the merged question as JSON.
        example = next(i for i in GOLD if GOLD[i]["context"] in prompt
                       or json.dumps(GOLD[i]["question"], ensure_ascii=False) in prompt)
        if model == "gpt-6.1-terra":
            first = example not in self.invalid_once and len(self.invalid_once) == 0
            if first:
                self.invalid_once.add(example)
            text = judgment(example, valid=not first)
        else:
            text = response_for(example)
        metadata = {"status": "completed", "thread_id": "t", "elapsed_seconds": 1.0,
                    "usage": {"input_tokens": 500, "output_tokens": 20, "reasoning_output_tokens": 0}}
        (output_dir / "output.txt").write_text(text, encoding="utf-8")
        (output_dir / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
        return text, metadata


class ClosedCliTests(unittest.TestCase):
    def test_generate_both_closed_models(self):
        with tempfile.TemporaryDirectory() as directory:
            api_batch.cmd_prepare(argparse.Namespace(
                data=SAMPLE, conditions=["haiku55", "gpt6-luna"], prompts=["naive", "abstention"], reps=[0],
                sample=8, sample_seed=1, config=api_batch.DEFAULT_CONFIG, output_root=directory, dry_run=False))
            bundle = next(Path(directory).iterdir())

            def runner(cmd, stdin, cwd, env, timeout):
                example = next(i for i in GOLD if GOLD[i]["context"] in stdin)
                return types.SimpleNamespace(stdout=stream(response_for(example)), stderr="", returncode=0)

            cli_claude.run_cli_arm(bundle, condition="haiku55", sandbox=directory, workers=2, runner=runner,
                                   binary="claude", version="test", check=False, backoff=0)
            sandbox = Path(directory) / "codex_sandbox"
            sandbox.mkdir()
            fake = FakeCodex()
            with mock.patch.object(codex, "generate", fake), \
                    mock.patch.object(cli_codex, "codex_version", return_value="codex-test"):
                result = cli_codex.run_codex_arm(bundle, workers=2, sandbox=sandbox)
                self.assertFalse(result["failed"])
                self.assertEqual(set(fake.calls), {("gpt-6-luna", "none")})
                # Rerun reuses every completed call.
                cli_codex.run_codex_arm(bundle, workers=2, sandbox=sandbox)
                self.assertEqual(len(fake.calls), 16)


class StrippedCodexTests(unittest.TestCase):
    TOOLS = {"type": "additional_tools", "role": "developer", "tools": [{"type": "namespace", "name": "functions",
             "tools": [{"name": n} for n in ("exec", "wait", "request_user_input", "request_user_input_async")]}]}

    def message(self, role, text):
        return {"type": "message", "role": role, "content": [{"type": "input_text", "text": text}]}

    def test_config_drops_extra_context(self):
        config = cli_codex_stripped.stripped_config("gpt-6-luna", "none", Path("x/instructions.md"))
        self.assertNotIn("developer_instructions", config)
        for key in ("include_permissions_instructions = false", "include_environment_context = false",
                    "include_collaboration_mode_instructions = false", "model_instructions_file"):
            self.assertIn(key, config)
        codex.config_overrides(config)  # still valid TOML

    def test_audit_accepts_only_tools_dot_and_prompt(self):
        probe = cli_codex_stripped.PROBE
        cli_codex_stripped.audit([self.TOOLS, self.message("developer", "."), self.message("user", probe)])
        for items in ([self.TOOLS, self.message("developer", "You are Codex"), self.message("user", probe)],
                      [self.TOOLS, self.message("developer", "."), self.message("developer", "<permissions>"),
                       self.message("user", probe)],
                      [self.TOOLS, self.message("developer", "."), self.message("user", "<environment_context>"),
                       self.message("user", probe)],
                      [{**self.TOOLS, "tools": [{"name": "shell"}]}, self.message("developer", "."),
                       self.message("user", probe)]):
            with self.assertRaises(codex.GenerationError):
                cli_codex_stripped.audit(items)

    def test_router_tool_attempt_rejected(self):
        probe_items = [self.TOOLS, self.message("developer", "."), self.message("user", cli_codex_stripped.PROBE)]
        events = "\n".join(json.dumps(e) for e in [
            {"type": "thread.started", "thread_id": "t"}, {"type": "turn.started"},
            {"type": "item.completed", "item": {"type": "agent_message", "text": "Answer."}},
            {"type": "turn.completed", "usage": {"input_tokens": 9000, "output_tokens": 5}}])

        def fake_process(stderr):
            def run(command, *, env, cwd, timeout, input_text=None):
                if "--version" in command:
                    return types.SimpleNamespace(returncode=0, stdout="codex-test", stderr="")
                if "prompt-input" in command:
                    return types.SimpleNamespace(returncode=0, stdout=json.dumps(probe_items), stderr="")
                final = Path(command[command.index("--output-last-message") + 1])
                final.write_text("Answer.", encoding="utf-8")
                return types.SimpleNamespace(returncode=0, stdout=events, stderr=stderr)
            return run

        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory) / "home"
            home.mkdir()
            (home / "auth.json").write_text(json.dumps({"auth_mode": "chatgpt", "tokens": {"a": 1}}), encoding="utf-8")
            with mock.patch.dict("os.environ", {"CODEX_HOME": str(home)}):
                with mock.patch.object(codex, "run_process", fake_process("")):
                    text, _ = cli_codex_stripped.generate("Q?", model="m", reasoning_effort="none",
                                                          output_dir=Path(directory) / "ok", codex_bin="codex")
                    self.assertEqual(text, "Answer.")
                with mock.patch.object(codex, "run_process",
                                       fake_process("ERROR codex_core::tools::router: error=code-mode host is disabled")):
                    with self.assertRaises(codex.GenerationError):
                        cli_codex_stripped.generate("Q?", model="m", reasoning_effort="none",
                                                    output_dir=Path(directory) / "bad", codex_bin="codex")
                self.assertFalse((Path(directory) / "bad/output.txt").exists())

    def test_arm_writes_outputs_and_resumes(self):
        with tempfile.TemporaryDirectory() as directory:
            api_batch.cmd_prepare(argparse.Namespace(
                data=SAMPLE, conditions=["gpt6-luna"], prompts=["naive", "abstention"], reps=[0],
                sample=4, sample_seed=1, config=api_batch.DEFAULT_CONFIG, output_root=directory, dry_run=False))
            bundle = next(Path(directory).iterdir())
            sandbox = Path(directory) / "codex_sandbox"
            sandbox.mkdir()
            fake = FakeCodex()

            def generate(prompt, *, model, reasoning_effort, output_dir, timeout=300, runtime_root=None):
                return fake(prompt, model=model, reasoning_effort=reasoning_effort, output_dir=output_dir,
                            timeout=timeout)

            with mock.patch.object(cli_codex_stripped, "generate", generate), \
                    mock.patch.object(cli_codex, "codex_version", return_value="codex-test"):
                self.assertFalse(cli_codex_stripped.run_arm(bundle, workers=2, sandbox=sandbox)["failed"])
                cli_codex_stripped.run_arm(bundle, workers=2, sandbox=sandbox)
            self.assertEqual(len(fake.calls), 8)  # second run reused every call
            files = sorted(p.parent.name for p in (bundle / "outputs").glob("*/seed-0.jsonl"))
            self.assertEqual(files, ["gpt-6-luna__codex-stripped__abstention", "gpt-6-luna__codex-stripped__naive"])


if __name__ == "__main__":
    unittest.main()
