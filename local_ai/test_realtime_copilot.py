"""Fresh-session bounded history-window review and deadline guarantees."""

import json
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from config import Config
from local_ai.realtime_copilot import (
    discover_ai_clis,
    parse_opencode_events,
    parse_opencode_result,
    build_review_request,
    matching_candidate_terms,
    _parse_cli_output,
    review_and_translate,
    review_window_matches,
    resolve_ai_cli,
    select_ai_cli,
    validate_window_candidate,
    validate_review_response,
    initial_review_deadline,
    next_review_deadline,
    build_bounded_review_window,
)


class RealtimeCopilotTests(unittest.TestCase):
    def test_first_review_uses_one_minute_delay_and_later_reviews_use_interval(self):
        started_at = 100.0

        first = initial_review_deadline(started_at, 60.0)
        later = next_review_deadline(first, 300.0)

        self.assertEqual(first, 160.0)
        self.assertEqual(later, 460.0)

    def test_default_review_schedule_can_keep_up_with_recent_history(self):
        config = Config()

        self.assertTrue(config.realtime_copilot_enabled)
        self.assertEqual(config.realtime_ai_cli, "pi")
        self.assertEqual(config.realtime_copilot_interval_seconds, 180.0)
        self.assertGreaterEqual(config.realtime_copilot_max_target_records, 12)

    def test_review_window_is_bounded_and_contains_target_and_recent_context(self):
        records = [[f"English {index}", f"中文 {index}"] for index in range(1000)]
        metadata = [{"version": 1} for _ in records]

        history, targets = build_bounded_review_window(
            records, metadata, [998, 999], max_records=12, max_targets=2
        )

        self.assertEqual(len(history), 12)
        self.assertEqual([item["record_id"] for item in targets], [998, 999])
        self.assertEqual(history[0]["record_id"], 988)
        self.assertEqual(history[-1]["record_id"], 999)

    @staticmethod
    def install_agent(directory):
        agent_path = Path(directory) / ".opencode" / "agents" / "realtime-transcript.md"
        agent_path.parent.mkdir(parents=True, exist_ok=True)
        agent_path.write_text("---\nmode: primary\n---\nreview transcript", encoding="utf-8")
        return agent_path

    def sample_window(self):
        return [
            {"record_id": 4, "english": "We discussed Azure.", "chinese": "我们讨论了 Azure。", "version": 2},
            {"record_id": 5, "english": "It will move next week.", "chinese": "它下周会迁移。", "version": 1},
        ]

    def response(self, window=None):
        window = window or self.sample_window()
        return {"items": [
            {"record_id": row["record_id"], "original_english": row["english"],
             "english": row["english"], "original_chinese": row["chinese"],
             "chinese": row["chinese"]}
            for row in window
        ]}

    def test_reads_text_from_opencode_json_event_stream(self):
        value = self.response()
        stream = "\n".join([
            json.dumps({"type": "step_start"}),
            json.dumps({"type": "text", "part": {"text": json.dumps(value, ensure_ascii=False)}}),
            json.dumps({"type": "step_finish"}),
        ])
        self.assertEqual(parse_opencode_events(stream), value)

    def test_extracts_provider_usage_when_opencode_reports_it(self):
        value = self.response()
        stream = "\n".join([
            json.dumps({
                "type": "step_finish",
                "sessionID": "session-1",
                "part": {"tokens": {"input": 42, "output": 11}, "cost": 0.02,
                         "modelID": "model-x"},
            }),
            json.dumps({"type": "text", "part": {"text": json.dumps(value)}}),
        ])

        response, usage = parse_opencode_result(stream)

        self.assertEqual(response, value)
        self.assertEqual(usage["session_ids"], ["session-1"])
        self.assertTrue(usage["reported"])
        self.assertEqual(usage["events"][0]["tokens"]["input"], 42)

    def test_validates_all_ids_and_preserves_exact_source_pairs(self):
        window = self.sample_window()
        candidate = self.response(window)
        self.assertEqual(validate_window_candidate(candidate, window)[1]["record_id"], 5)
        candidate["items"].pop()
        with self.assertRaisesRegex(ValueError, "omitted"):
            validate_window_candidate(candidate, window)
        candidate = self.response(window)
        candidate["items"][0]["original_chinese"] = "tampered"
        with self.assertRaisesRegex(ValueError, "original Chinese"):
            validate_window_candidate(candidate, window)

    def test_new_records_and_local_translation_do_not_make_unchanged_review_stale(self):
        window = self.sample_window()
        records = [["", ""] for _ in range(6)]
        metadata = [{} for _ in range(6)]
        for item in window:
            records[item["record_id"]] = [item["english"], "本地快速译文"]
            metadata[item["record_id"]] = {
                "version": item["version"], "copilot_review_token": "request-1"
            }

        self.assertTrue(review_window_matches(
            records, metadata, window, [4, 5], {4: 2, 5: 1}, "request-1",
        ))
        records.append(["A newer unrelated record.", ""])
        metadata.append({"version": 1})
        self.assertTrue(review_window_matches(
            records, metadata, window, [4, 5], {4: 2, 5: 1}, "request-1",
        ))
        records[4][0] = "Changed source"
        self.assertFalse(review_window_matches(
            records, metadata, window, [4, 5], {4: 2, 5: 1}, "request-1",
        ))

    def test_one_changed_record_does_not_invalidate_other_review_targets(self):
        from local_ai.realtime_copilot import current_review_record_ids

        window = self.sample_window()
        records = [["", ""] for _ in range(6)]
        metadata = [{} for _ in range(6)]
        for item in window:
            records[item["record_id"]] = [item["english"], "local"]
            metadata[item["record_id"]] = {
                "version": item["version"], "copilot_review_token": "request-1",
            }
        records[4][0] = "Locally corrected source."

        self.assertEqual(
            current_review_record_ids(
                records, metadata, window, [4, 5], {4: 2, 5: 1}, "request-1"
            ),
            {5},
        )

    def test_request_uses_recent_history_as_context_and_only_revises_dirty_targets(self):
        history = self.sample_window()
        new_rows = [history[-1]]
        for round_number in (1, 6):
            request, targets = build_review_request(
                new_rows, round_number=round_number, cumulative_rounds=5,
                full_history=history,
                context_summary="Azure deployment discussion", term_candidates=[],
            )
            self.assertEqual(request["mode"], "selected_history_revision")
            self.assertEqual([row["record_id"] for row in targets], [5])
            self.assertEqual(request["target_record_ids"], [5])
            self.assertEqual([row["record_id"] for row in request["context_window"]], [4])
            self.assertEqual(request["context_summary"], "Azure deployment discussion")

    def test_review_request_separates_read_only_context_from_target_records(self):
        history = self.sample_window()
        request, targets = build_review_request(
            [history[-1]], round_number=1, full_history=history,
        )

        self.assertEqual([row["record_id"] for row in targets], [5])
        self.assertEqual(request["target_record_ids"], [5])
        self.assertEqual([row["record_id"] for row in request["context_window"]], [4])

    def test_target_validation_accepts_response_without_echoing_context_records(self):
        window = self.sample_window()
        candidate = self.response([window[-1]])

        validated = validate_window_candidate(
            candidate, window, target_ids=[5],
        )

        self.assertEqual([item["record_id"] for item in validated], [5])

    def test_review_response_validates_context_and_future_term_candidate(self):
        window = self.sample_window()
        candidate = {
            **self.response(window),
            "context_summary": "The team discussed Azure deployment.",
            "term_candidates": [{
                "term": "deployment pipeline", "translation": "部署流水线",
                "asr_variants": ["deployment pipelines"], "confidence": 0.8,
                "evidence": "They discussed the deployment process.",
            }],
        }

        result = validate_review_response(
            candidate, {"mode": "full_history_revision"}, window,
            round_number=1, cumulative_rounds=1,
        )

        self.assertEqual(len(result["items"]), 2)
        self.assertEqual(result["term_candidates"][0]["translation"], "部署流水线")

    def test_future_term_candidate_requires_context_match_and_confidence(self):
        candidates = [{
            "term": "deployment pipeline", "translation": "部署流水线",
            "asr_variants": ["deployment pipelines"], "confidence": 0.8,
            "evidence": "deployment process",
        }, {
            "term": "cloud migration", "translation": "云迁移",
            "asr_variants": [], "confidence": 0.6, "evidence": "cloud topic",
        }]
        self.assertEqual(
            matching_candidate_terms("The deployment pipeline is ready.", candidates),
            ["deployment pipeline"],
        )
        self.assertEqual(matching_candidate_terms("A cloud project.", candidates), [])

    def test_future_term_candidate_can_be_preheated_by_quoted_historical_evidence(self):
        candidate = {
            "term": "unit test fixture", "translation": "单元测试夹具",
            "asr_variants": ["test fixture"], "confidence": 0.92,
            "evidence": "we discussed the test framework",
        }

        self.assertEqual(
            matching_candidate_terms(
                "Earlier, we discussed the test framework in detail.", [candidate]
            ),
            ["unit test fixture"],
        )

    def test_opencode_receives_prompt_through_stdin_not_command_line(self):
        window = self.sample_window()
        event = {"type": "text", "part": {"text": json.dumps(self.response(window), ensure_ascii=False)}}
        process = mock.Mock(returncode=0)
        process.communicate.return_value = (json.dumps(event), "")
        with tempfile.TemporaryDirectory() as directory:
            self.install_agent(directory)
            cli = {
                "provider": "opencode", "name": "OpenCode", "command": "opencode",
                "executable": "opencode.exe",
            }
            with mock.patch("local_ai.realtime_copilot.subprocess.Popen", return_value=process) as popen:
                review_and_translate(window, cli=cli, deadline_seconds=3.0)

            command = popen.call_args.args[0]
            kwargs = popen.call_args.kwargs
            stdin_message = process.communicate.call_args.kwargs["input"]
            self.assertNotIn("INPUT JSON", " ".join(command))
            self.assertIn("INPUT JSON", stdin_message)
            self.assertEqual(kwargs["stdin"], subprocess.PIPE)
            self.assertEqual(
                command[command.index("--model") + 1],
                "github-copilot/gpt-6-luna",
            )
            self.assertEqual(command[command.index("--variant") + 1], "low")

    def test_pi_gets_compact_full_history_and_returns_validated_translations(self):
        window = self.sample_window()
        payload = {
            "context_window": [{
                "record_id": 3, "english": "Azure work starts next week.",
                "chinese": "Azure 工作下周开始。", "version": 1,
            }],
            "history_window": window,
            "target_record_ids": [4, 5],
            "context_summary": "Azure deployment",
            "term_candidates": [],
        }
        response = {
            "items": [
                {"id": row["record_id"], "en": row["english"], "zh": row["chinese"]}
                for row in window
            ],
            "terms": [{
                "en": "deployment pipeline", "zh": "部署流水线",
                "a": ["deployment pipelines"], "p": 0.9,
                "q": "We discussed the Azure deployment pipeline.",
            }],
            "summary": "Azure deployment",
        }
        process = mock.Mock(returncode=0)
        process.communicate.return_value = (json.dumps(response, ensure_ascii=False), "")
        cli = {
            "provider": "pi", "name": "pi", "command": "pi",
            "executable": "node.exe", "entrypoint": "pi.js",
        }
        with mock.patch("local_ai.realtime_copilot.subprocess.Popen", return_value=process) as popen:
            result = review_and_translate(
                window, request_payload=payload, cli=cli, deadline_seconds=3.0,
            )

        command = popen.call_args.args[0]
        prompt = json.loads(process.communicate.call_args.kwargs["input"])
        self.assertIn("pi.js", command)
        self.assertEqual(command[command.index("--provider") + 1], "github-copilot")
        self.assertEqual(command[command.index("--model") + 1], "gpt-6-luna")
        self.assertEqual(command[command.index("--thinking") + 1], "low")
        for flag in ("--offline", "--no-tools", "--no-mcp", "--no-session"):
            self.assertIn(flag, command)
        self.assertEqual([item["id"] for item in prompt["context"]], [3])
        self.assertEqual([item["id"] for item in prompt["targets"]], [4, 5])
        self.assertNotIn("version", process.communicate.call_args.kwargs["input"])
        self.assertEqual([item["record_id"] for item in result["items"]], [4, 5])
        validated = validate_review_response(
            result["raw_response"], payload, window, round_number=1, cumulative_rounds=1,
        )
        self.assertEqual(validated["term_candidates"][0]["translation"], "部署流水线")

    def test_resolves_npm_pi_wrapper_to_node_entrypoint(self):
        with tempfile.TemporaryDirectory() as directory:
            npm_bin = Path(directory)
            wrapper = npm_bin / "pi.ps1"
            wrapper.write_text("", encoding="utf-8")
            entrypoint = (
                npm_bin / "node_modules" / "@earendil-works" / "pi-coding-agent"
                / "dist" / "bundle" / "cli.js"
            )
            entrypoint.parent.mkdir(parents=True)
            entrypoint.write_text("", encoding="utf-8")
            with mock.patch("local_ai.realtime_copilot.discover_ai_clis", return_value=[{
                "provider": "pi", "name": "pi", "command": "pi",
                "executable": str(wrapper),
            }]), mock.patch("local_ai.realtime_copilot.shutil.which", return_value="node.exe"):
                selected = resolve_ai_cli()

        self.assertEqual(selected["executable"], "node.exe")
        self.assertEqual(selected["entrypoint"], str(entrypoint))

    def test_resolves_npm_cmd_wrapper_to_native_opencode_executable(self):
        with tempfile.TemporaryDirectory() as directory:
            npm_bin = Path(directory)
            wrapper = npm_bin / "opencode.cmd"
            wrapper.write_text("@echo off", encoding="utf-8")
            native = npm_bin / "node_modules" / "opencode-ai" / "bin" / "opencode.exe"
            native.parent.mkdir(parents=True)
            native.write_bytes(b"executable")
            agent = Path("local_ai") / "realtime-transcript.md"
            with mock.patch("local_ai.realtime_copilot.discover_ai_clis", return_value=[{
                "provider": "opencode", "name": "OpenCode", "command": "opencode",
                "executable": str(wrapper),
            }]):
                selected = resolve_ai_cli("opencode")

        self.assertEqual(selected["executable"], str(native))

    def test_request_uses_new_unique_session_title_and_bounded_deadline(self):
        window = self.sample_window()
        event = {"type": "text", "part": {"text": json.dumps(self.response(window), ensure_ascii=False)}}
        process = mock.Mock(returncode=0)
        process.communicate.return_value = (json.dumps(event), "")
        with tempfile.TemporaryDirectory() as directory:
            self.install_agent(directory)
            with mock.patch("local_ai.realtime_copilot.shutil.which", return_value="opencode.exe"), \
                 mock.patch("local_ai.realtime_copilot.subprocess.Popen", return_value=process) as popen:
                result = review_and_translate(
                    window, model="github-copilot/test", deadline_seconds=3.0,
                    submitted_at=time.monotonic() - 0.4, cwd=directory,
                    cli={
                        "provider": "opencode", "name": "OpenCode",
                        "command": "opencode", "executable": "opencode.exe",
                    },
                )
            command = popen.call_args.args[0]
            self.assertEqual(
                command[command.index("--model") + 1],
                "github-copilot/test",
            )
            self.assertEqual(command[command.index("--variant") + 1], "low")
            title = command[command.index("--title") + 1]
            self.assertTrue(title.startswith("meeting-live-"))
            self.assertNotIn("--continue", command)
            self.assertNotIn("--session", command)
            self.assertGreater(process.communicate.call_args.kwargs["timeout"], 2.5)
            self.assertIn("--pure", command)
            self.assertEqual([item["record_id"] for item in result["items"]], [4, 5])
            self.assertFalse(Path(command[command.index("--dir") + 1]).exists())

    def test_expired_job_is_rejected_without_calling_cli(self):
        with mock.patch("local_ai.realtime_copilot.shutil.which") as which:
            with self.assertRaisesRegex(TimeoutError, "expired in queue"):
                review_and_translate(self.sample_window(), deadline_seconds=3.0,
                                     submitted_at=time.monotonic() - 3.1)
        which.assert_not_called()

    def test_timeout_terminates_opencode_process_tree(self):
        import subprocess

        process = mock.Mock(pid=1234, returncode=-9)
        process.communicate.side_effect = [subprocess.TimeoutExpired("opencode", 3), ("", "")]
        with tempfile.TemporaryDirectory() as directory:
            self.install_agent(directory)
            with mock.patch("local_ai.realtime_copilot.shutil.which", return_value="opencode.exe"), \
                 mock.patch("local_ai.realtime_copilot.subprocess.Popen", return_value=process), \
                 mock.patch("local_ai.realtime_copilot.subprocess.run") as taskkill:
                with self.assertRaisesRegex(TimeoutError, "exceeded"):
                    review_and_translate(self.sample_window(), deadline_seconds=3.0, cwd=directory)
        taskkill.assert_called_once()
        self.assertIn("taskkill", taskkill.call_args.args[0][0])

    def test_session_cancellation_terminates_running_cli(self):
        import threading

        cancel_event = threading.Event()
        process = mock.Mock(pid=1234, returncode=-9)
        def wait_for_cancel(**kwargs):
            cancel_event.set()
            raise subprocess.TimeoutExpired("opencode", kwargs["timeout"])
        process.communicate.side_effect = wait_for_cancel
        with tempfile.TemporaryDirectory() as directory:
            self.install_agent(directory)
            with mock.patch("local_ai.realtime_copilot.shutil.which", return_value="opencode.exe"), \
                 mock.patch("local_ai.realtime_copilot.subprocess.Popen", return_value=process), \
                 mock.patch("local_ai.realtime_copilot.subprocess.run") as taskkill:
                with self.assertRaisesRegex(InterruptedError, "session is closing"):
                    review_and_translate(
                        self.sample_window(), deadline_seconds=3.0, cwd=directory,
                        cancel_event=cancel_event,
                    )
        taskkill.assert_called_once()

    def test_copilot_review_failure_policy_is_terminal_for_command_line_overflow(self):
        from local_ai.realtime_copilot import should_retry_copilot_error

        self.assertFalse(should_retry_copilot_error(RuntimeError("The command line is too long."), 0, 1))

    def test_copilot_failure_policy_drops_terminal_errors_and_retries_transient_once(self):
        from local_ai.realtime_copilot import should_retry_copilot_error

        self.assertFalse(should_retry_copilot_error(RuntimeError("The command line is too long."), 0, 1))
        self.assertTrue(should_retry_copilot_error(TimeoutError("deadline"), 0, 1))
        self.assertFalse(should_retry_copilot_error(TimeoutError("deadline"), 1, 1))

    def test_copilot_can_be_disabled_and_model_is_configurable(self):
        with mock.patch.dict("os.environ", {"MEETING_COPILOT_ENABLED": "0",
                                             "MEETING_COPILOT_MODEL": "github-copilot/test"}):
            config = Config()
        self.assertFalse(config.realtime_copilot_enabled)
        self.assertEqual(config.realtime_copilot_model, "github-copilot/test")
        self.assertGreaterEqual(config.realtime_copilot_deadline_seconds, 10.0)
        self.assertEqual(config.realtime_copilot_interval_seconds, 180.0)
        self.assertEqual(config.realtime_copilot_start_delay_seconds, 180.0)

    def test_discovers_available_clis_and_honors_preference(self):
        paths = {"claude": "C:/tools/claude.exe", "codex": "C:/tools/codex.exe"}
        available = discover_ai_clis(which=lambda name: paths.get(name))

        self.assertEqual([cli["provider"] for cli in available], ["claude", "codex"])
        self.assertEqual(select_ai_cli(available)["provider"], "claude")
        self.assertEqual(select_ai_cli(available, "codex")["executable"], paths["codex"])
        with self.assertRaisesRegex(FileNotFoundError, "gemini"):
            select_ai_cli(available, "gemini")

    def test_missing_selected_cli_does_not_send_text_to_another_cli(self):
        with mock.patch("local_ai.realtime_copilot.shutil.which", side_effect={
            "claude": "claude.exe",
        }.get):
            with self.assertRaisesRegex(FileNotFoundError, "opencode"):
                resolve_ai_cli("opencode")
            self.assertEqual(resolve_ai_cli("claude")["provider"], "claude")

    def test_claude_cli_receives_prompt_and_parses_json_output(self):
        window = self.sample_window()
        output = json.dumps({"type": "result", "result": json.dumps(self.response(window))})
        process = mock.Mock(returncode=0)
        process.communicate.return_value = (output, "")
        cli = {
            "provider": "claude", "name": "Claude Code", "command": "claude",
            "executable": "claude.exe",
        }
        with mock.patch("local_ai.realtime_copilot.subprocess.Popen", return_value=process) as popen:
            result = review_and_translate(window, cli=cli, deadline_seconds=3.0)

        self.assertEqual([item["record_id"] for item in result["items"]], [4, 5])
        self.assertIn("--output-format", popen.call_args.args[0])
        self.assertIn("history_window", process.communicate.call_args.kwargs["input"])

    def test_codex_json_event_stream_extracts_final_agent_message(self):
        response = json.dumps(self.response())
        stream = "\n".join([
            json.dumps({"type": "item.completed", "item": {
                "type": "agent_message", "text": response,
            }}),
            json.dumps({"type": "turn.completed"}),
        ])

        candidate, usage = _parse_cli_output("codex", stream)

        self.assertEqual(candidate, self.response())
        self.assertFalse(usage["reported"])


if __name__ == "__main__":
    unittest.main()
