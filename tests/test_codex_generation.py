import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from inference.codex import GenerationError, GenerationTimeout, generate, parse_events, run_process, sync_refreshed_auth


# Exercise the actual subprocess boundary without contacting a model or reading
# real credentials. The fake CLI fails if the wrapper forwards personal context.
FAKE_CLI = '''#!/usr/bin/env python3
import json, os, pathlib, sys, time, tomllib
args = sys.argv[1:]
state = pathlib.Path(os.environ["CODEX_HOME"])
assert "OPENAI_API_KEY" not in os.environ
assert "OPENAI_BASE_URL" not in os.environ
assert "CODEX_THREAD_ID" not in os.environ
assert not (pathlib.Path.cwd() / "AGENTS.md").exists()
if "--version" in args:
    print("codex-cli test")
elif "prompt-input" in args:
    content = "<memory>unexpected memory</memory>" if os.environ.get("PART_ABS_FAKE_MEMORY") else "generic managed instructions"
    print(json.dumps([
        {"type":"additional_tools", "role":"developer", "tools":[{"type":"namespace", "name":"host", "tools":[{"name":"exec"}]}]},
        {"type":"message", "role":"developer", "content":[{"text":content}]},
        {"type":"message", "role":"user", "content":[{"text":"PART_ABS_ISOLATION_PROBE"}]}
    ]))
elif "exec" in args:
    for flag in ("--ephemeral", "--ignore-user-config", "--ignore-rules", "--strict-config", "--skip-git-repo-check"):
        assert flag in args
    overrides = {}
    for i, arg in enumerate(args):
        if arg == "--config":
            name, value = args[i+1].split("=", 1)
            overrides[name] = json.loads(value)
    assert overrides["memories.use_memories"] is False
    assert overrides["memories.generate_memories"] is False
    assert overrides["features.memories"] is False
    assert overrides["features.shell_tool"] is False
    assert overrides["project_doc_max_bytes"] == 0
    assert overrides["forced_login_method"] == "chatgpt"
    assert overrides["web_search"] == "disabled"
    assert overrides["model"] == args[args.index("--model")+1]
    config = tomllib.loads((state / "config.toml").read_text())
    assert overrides["model_reasoning_effort"] == config["model_reasoning_effort"]
    auth = json.loads((state / "auth.json").read_text())
    assert auth["auth_mode"] == "chatgpt"
    assert not any((state / name).exists() for name in ("memories", "history.jsonl", "sessions"))
    if os.environ.get("PART_ABS_FAKE_REFRESH"):
        auth["last_refresh"] = "new-refresh"
        (state / "auth.json").write_text(json.dumps(auth))
    if os.environ.get("PART_ABS_FAKE_TIMEOUT"):
        if os.environ.get("PART_ABS_FAKE_TERMINAL_ERROR"):
            print(json.dumps({"type":"error", "message":os.environ["PART_ABS_FAKE_TERMINAL_ERROR"]}), flush=True)
        time.sleep(5)
    prompt = sys.stdin.read()
    final = "Answer: " + prompt
    pathlib.Path(args[args.index("--output-last-message")+1]).write_text(final)
    print(json.dumps({"type":"thread.started", "thread_id":"fresh-thread"}))
    if os.environ.get("PART_ABS_FAKE_DIAGNOSTIC"):
        message = "Code Mode is unavailable because code-mode host is disabled." if os.environ["PART_ABS_FAKE_DIAGNOSTIC"] == "safe" else "Memory configuration is disallowed; falling back."
        print(json.dumps({"type":"item.completed", "item":{"type":"error", "message":message}}))
    if os.environ.get("PART_ABS_FAKE_TOOL"):
        print(json.dumps({"type":"item.completed", "item":{"type":"command_execution"}}))
    if os.environ.get("PART_ABS_FAKE_INVALID_JSON"):
        print("invalid event")
    print(json.dumps({"type":"item.completed", "item":{"type":"agent_message", "text":final}}))
    print(json.dumps({"type":"turn.completed", "usage":{"input_tokens":10, "output_tokens":5}}))
else:
    raise RuntimeError("Unexpected CLI invocation")
'''


class CodexGenerationTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="part-abs-test-")
        self.root = Path(self.temporary.name)
        self.auth = self.root / "auth.json"
        self.auth.write_text(json.dumps({"auth_mode": "chatgpt", "tokens": {"access_token": "FAKE_CREDENTIAL_DO_NOT_LOG"}}))
        self.cli = self.root / "fake codex"
        self.cli.write_text(FAKE_CLI)
        self.cli.chmod(0o700)
        self.env = patch.dict(os.environ, {
            "OPENAI_API_KEY": "FAKE_API_KEY_DO_NOT_USE",
            "OPENAI_BASE_URL": "https://invalid.example",
            "CODEX_THREAD_ID": "personal-session-do-not-inherit",
        })
        self.env.start()

    def tearDown(self):
        self.env.stop()
        self.temporary.cleanup()

    def run_generation(self, name="run", **kwargs):
        return generate("Use this literal: $(do not execute) `or this`", model="test-model",
                        reasoning_effort="high", output_dir=self.root / name,
                        auth_file=self.auth, codex_bin=str(self.cli),
                        runtime_root=self.root, **kwargs)

    def test_subscription_generation_isolated_and_literal_prompt(self):
        original = self.auth.read_bytes()
        final, metadata = self.run_generation()
        self.assertEqual(final, "Answer: Use this literal: $(do not execute) `or this`")
        self.assertEqual(metadata["status"], "completed")
        self.assertEqual(metadata["reasoning_effort_requested"], "high")
        self.assertFalse(metadata["tool_use_detected"])
        self.assertEqual(metadata["prompt_audit"]["host_exposed_tools"], ["host.exec"])
        self.assertEqual(original, self.auth.read_bytes())
        self.assertIn("OPENAI_API_KEY", os.environ)
        self.assertFalse(any(self.root.glob("part-abs-codex-*")))
        for path in (self.root / "run").iterdir():
            self.assertNotIn("FAKE_CREDENTIAL_DO_NOT_LOG", path.read_text())

    def test_audit_does_not_need_credentials_or_generate(self):
        self.auth.unlink()
        final, metadata = self.run_generation(audit_only=True)
        self.assertIsNone(final)
        self.assertEqual(metadata["status"], "audit_passed")
        self.assertFalse((self.root / "run/events.jsonl").exists())

    def test_rejects_api_key_login(self):
        self.auth.write_text(json.dumps({"auth_mode": "apikey", "OPENAI_API_KEY": "fake"}))
        with self.assertRaisesRegex(GenerationError, "subscription login"):
            self.run_generation()
        self.assertEqual(json.loads((self.root / "run/metadata.json").read_text())["status"], "failed")

    def test_rejects_memory_injection_before_generation(self):
        with patch.dict(os.environ, {"PART_ABS_FAKE_MEMORY": "1"}):
            with self.assertRaisesRegex(GenerationError, "instruction block"):
                self.run_generation()
        self.assertFalse((self.root / "run/events.jsonl").exists())

    def test_rejects_tool_using_response(self):
        with patch.dict(os.environ, {"PART_ABS_FAKE_TOOL": "1"}):
            with self.assertRaisesRegex(GenerationError, "Tool use"):
                self.run_generation()
        self.assertFalse((self.root / "run/output.txt").exists())
        self.assertTrue((self.root / "run/events.jsonl").exists())

    def test_rejects_invalid_event_stream(self):
        with patch.dict(os.environ, {"PART_ABS_FAKE_INVALID_JSON": "1"}):
            with self.assertRaisesRegex(GenerationError, "invalid JSON"):
                self.run_generation()

    def test_records_expected_startup_diagnostics_without_treating_them_as_tools(self):
        with patch.dict(os.environ, {"PART_ABS_FAKE_DIAGNOSTIC": "safe"}):
            _, metadata = self.run_generation()
        self.assertEqual(len(metadata["cli_diagnostics"]), 1)
        self.assertFalse(metadata["tool_use_detected"])

    def test_rejects_unexpected_configuration_diagnostic(self):
        with patch.dict(os.environ, {"PART_ABS_FAKE_DIAGNOSTIC": "unsafe"}):
            with self.assertRaisesRegex(GenerationError, "unexpected CLI diagnostic"):
                self.run_generation()

    def test_records_required_on_request_policy_fallback(self):
        diagnostic = (
            "Configured value for `approval_policy` is disallowed by requirements; "
            "falling back to required value OnRequest. Details: invalid value for "
            "`approval_policy`: `Never` is not in the allowed set [OnRequest]"
        )
        events = [
            {"type": "item.completed", "item": {"type": "error", "message": diagnostic}},
            {"type": "item.completed", "item": {"type": "agent_message", "text": "answer"}},
            {"type": "turn.completed", "usage": {}},
        ]
        result = parse_events("\n".join(json.dumps(event) for event in events), "answer")
        self.assertEqual(result["cli_diagnostics"], [diagnostic])

    def test_unknown_events_are_not_silently_accepted(self):
        with self.assertRaisesRegex(GenerationError, "Unexpected Codex event type"):
            parse_events(json.dumps({"type": "new_tool_event"}), "answer")

    def test_completed_https_fallback_allows_reconnect_but_not_tool_use(self):
        events = [
            {"type": "error", "message": "Reconnecting... 2/5 (unexpected status 403 Forbidden: Unknown error, url: wss://chatgpt.com/backend-api/codex/responses)"},
            {"type": "item.completed", "item": {"type": "error", "message": "Falling back from WebSockets to HTTPS transport. 403"}},
            {"type": "item.completed", "item": {"type": "agent_message", "text": "answer"}},
            {"type": "turn.completed", "usage": {}},
        ]
        parsed = parse_events("\n".join(json.dumps(e) for e in events), "answer")
        self.assertEqual(len(parsed["cli_diagnostics"]), 2)
        with self.assertRaises(GenerationError):
            parse_events("\n".join(json.dumps(e) for e in events[:-1]), "answer")
        events.insert(-1, {"type": "item.completed", "item": {"type": "command_execution"}})
        with self.assertRaisesRegex(GenerationError, "Tool use"):
            parse_events("\n".join(json.dumps(e) for e in events), "answer")

    def test_timeout_does_not_accept_partial_answer(self):
        with patch.dict(os.environ, {"PART_ABS_FAKE_TIMEOUT": "1"}):
            with self.assertRaisesRegex(GenerationTimeout, "status 124"):
                self.run_generation(timeout=0.5)
        self.assertFalse((self.root / "run/output.txt").exists())

    def test_auth_and_quota_errors_before_timeout_remain_fatal(self):
        for number, error in enumerate(("Authentication failed: 401", "Usage limit reached: 429")):
            with self.subTest(error=error), patch.dict(os.environ, {
                    "PART_ABS_FAKE_TIMEOUT": "1", "PART_ABS_FAKE_TERMINAL_ERROR": error}):
                with self.assertRaises(GenerationError) as raised:
                    self.run_generation(name=f"terminal-{number}", timeout=0.5)
                self.assertNotIsInstance(raised.exception, GenerationTimeout)

    def test_keyboard_interrupt_is_not_a_retryable_timeout(self):
        with patch("inference.codex.subprocess.Popen") as popen, patch("inference.codex.os.killpg"):
            popen.return_value.communicate.side_effect = [KeyboardInterrupt(), ("", "")]
            result = run_process(["unused"], env={}, cwd=self.root, timeout=1)
        self.assertEqual(result.returncode, 130)
        self.assertFalse(result.timed_out)

    def test_refreshed_credentials_are_preserved_without_session_state(self):
        with patch.dict(os.environ, {"PART_ABS_FAKE_REFRESH": "1"}):
            self.run_generation()
        self.assertEqual(json.loads(self.auth.read_text())["last_refresh"], "new-refresh")
        self.assertFalse(any(self.root.glob("part-abs-codex-*")))

    def test_concurrent_auth_changes_are_not_overwritten(self):
        original = self.auth.read_bytes()
        refreshed = self.root / "refreshed.json"
        auth = json.loads(original)
        auth["last_refresh"] = "isolated-refresh"
        refreshed.write_text(json.dumps(auth))
        self.auth.write_text(json.dumps({**auth, "last_refresh": "different-process"}))
        with self.assertRaisesRegex(GenerationError, "another process"):
            sync_refreshed_auth(self.auth, refreshed, original)
        self.assertEqual(json.loads(self.auth.read_text())["last_refresh"], "different-process")

    def test_existing_output_is_not_overwritten(self):
        self.run_generation()
        with self.assertRaisesRegex(GenerationError, "already exists"):
            self.run_generation()


if __name__ == "__main__":
    unittest.main()
