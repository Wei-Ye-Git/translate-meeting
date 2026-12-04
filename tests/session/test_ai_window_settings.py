import json
import unittest
from unittest import mock
from local_ai.realtime_copilot import (build_time_review_window, build_review_batch,
    extract_reported_usage, _parse_cli_output, review_and_translate)


class AIWindowSettingsTests(unittest.TestCase):
    def test_rejected_english_safely_keeps_original_pair(self):
        from local_ai.realtime_copilot import validate_review_response
        window = [{"record_id": 0, "english": "We need to approve the project today.", "chinese": "我们需要今天批准该项目。"}]
        candidate = {"items": [{"record_id": 0, "original_english": window[0]["english"],
                               "original_chinese": window[0]["chinese"],
                               "english": "We approve the project.", "chinese": "我们已经批准了项目。"}]}
        result = validate_review_response(candidate, {}, window, round_number=1)
        self.assertEqual(result["items"][0]["english"], window[0]["english"])
        self.assertEqual(result["items"][0]["chinese"], window[0]["chinese"])
        self.assertEqual(result["items"][0]["fallback_reason"], "unsafe_english_correction")

    def test_selects_recent_complete_records_or_all(self):
        records = [["old", "旧"], ["recent", "新"], ["latest", "最新"]]
        metadata = [{"captured_at_monotonic": value} for value in (1, 200, 320)]
        self.assertEqual([x["record_id"] for x in build_time_review_window(records, metadata, 330, 3)], [1, 2])
        self.assertEqual([x["record_id"] for x in build_time_review_window(records, metadata, 330, 0)], [0, 1, 2])

    def test_large_history_is_split_in_order_without_dropping_records(self):
        records = [{"record_id": i, "english": "a" * 180, "chinese": "中" * 80, "version": 1}
                   for i in range(23)]
        remaining = list(records)
        seen = []
        while remaining:
            request, remaining = build_review_batch(remaining, max_chars=2300, round_number=1)
            self.assertLessEqual(len(json.dumps(request, ensure_ascii=False)), 2300)
            seen.extend(item["record_id"] for item in request["history_window"])
        self.assertEqual(seen, list(range(23)))

    def test_batch_includes_nearby_context_without_reprocessing_it(self):
        previous = {"record_id": 0, "english": "Earlier.", "chinese": "之前。", "version": 1}
        target = {"record_id": 1, "english": "Later.", "chinese": "后来。", "version": 1}
        request, rest = build_review_batch([target], max_chars=2000, round_number=2, context_records=[previous])
        self.assertEqual(request["target_record_ids"], [1])
        self.assertEqual(request["context_window"], [previous])
        self.assertEqual(rest, [])

    def test_copilot_usage_credits_are_not_confused_with_premium_requests(self):
        usage = '{"totalNanoAiu":1250000000,"totalPremiumRequestCost":7}'
        result = extract_reported_usage("copilot", "", usage_json=usage)
        self.assertEqual(result["events"], [{"credits": 1.25}])
        self.assertFalse(extract_reported_usage("copilot", "", usage_json="{}")["reported"])

    def test_usage_can_be_read_even_when_response_is_invalid(self):
        output = '{"type":"step_finish","part":{"cost":0.125}}\nnot-json'
        self.assertEqual(extract_reported_usage("opencode", output)["events"], [{"cost": 0.125}])
        self.assertFalse(extract_reported_usage("copilot", "no usage")["reported"])

    def test_single_oversize_record_is_not_silently_truncated(self):
        record = {"record_id": 0, "english": "x" * 5000, "chinese": "", "version": 1}
        with self.assertRaises(ValueError):
            build_review_batch([record], max_chars=500, round_number=1)

    def test_pi_json_usage_is_separate_from_response(self):
        output = '{"type":"message_end","message":{"role":"assistant","content":[{"type":"text","text":"{\\"items\\":[]}"}],"usage":{"cost":{"total":0.1234}}}}'
        response, usage = _parse_cli_output("pi", output)
        self.assertEqual(response, {"items": []})
        self.assertEqual(usage["events"][0]["cost"], 0.1234)

    def test_cancelled_ai_request_does_not_start_a_subprocess(self):
        import threading
        from worker_runtime import CancellationGroup
        cancelled = threading.Event()
        cancelled.set()
        with mock.patch("local_ai.realtime_copilot.subprocess.Popen") as popen:
            with self.assertRaises(InterruptedError):
                review_and_translate([], cli={"provider": "pi", "name": "pi", "executable": "pi"},
                                     cancel_event=CancellationGroup(threading.Event(), cancelled))
        popen.assert_not_called()

    def test_copilot_receives_the_chosen_reasoning_level(self):
        from local_ai.realtime_copilot import _cli_command
        command = _cli_command("copilot", "copilot.exe", "model", level="high")
        self.assertEqual(command[command.index("--reasoning-effort") + 1], "high")
        command = _cli_command("copilot", "copilot.exe", "model", level="off")
        self.assertEqual(command[command.index("--reasoning-effort") + 1], "none")

    def test_copilot_usage_file_reaches_response_callback(self):
        from pathlib import Path
        window = [{"record_id": 0, "english": "Hello.", "chinese": "你好。"}]
        candidate = {"items": [{"record_id": 0, "original_english": "Hello.",
                                "english": "Hello.", "original_chinese": "你好。", "chinese": "你好。"}]}
        process = mock.Mock(returncode=0)
        captured = []
        def start(command, **kwargs):
            Path(command[command.index("--usage-output-file") + 1]).write_text(
                '{"totalNanoAiu":125000000}', encoding="utf-8")
            return process
        process.communicate.return_value = (json.dumps(candidate), "")
        with mock.patch("local_ai.realtime_copilot.subprocess.Popen", side_effect=start):
            review_and_translate(window, cli={"provider": "copilot", "name": "copilot", "executable": "copilot.exe"},
                                 on_response=captured.append)
        usage = extract_reported_usage("copilot", captured[0]["stdout"], usage_json=captured[0]["usage_json"])
        self.assertEqual(usage["events"], [{"credits": 0.125}])

    def test_copilot_transcript_is_sent_over_stdin_not_command_line(self):
        window = [{"record_id": 0, "english": "Hello.", "chinese": "你好。"}]
        candidate = {"items": [{"record_id": 0, "original_english": "Hello.",
                                "english": "Hello.", "original_chinese": "你好。", "chinese": "你好。"}]}
        process = mock.Mock(returncode=0)
        process.communicate.return_value = (json.dumps(candidate), "")
        with mock.patch("local_ai.realtime_copilot.subprocess.Popen", return_value=process) as popen:
            review_and_translate(window, cli={"provider": "copilot", "name": "copilot", "executable": "copilot.exe"})
        command = popen.call_args.args[0]
        self.assertNotIn("Hello.", " ".join(command))
        self.assertIn("Hello.", process.communicate.call_args.kwargs["input"])
        self.assertIn("--deny-tool", command)

    def test_custom_api_request_uses_bearer_header_and_does_not_log_key(self):
        window = [{"record_id": 0, "english": "Hello.", "chinese": "你好。"}]
        candidate = {"items": [{"record_id": 0, "original_english": "Hello.",
                                "english": "Hello.", "original_chinese": "你好。", "chinese": "你好。"}]}
        response = {"choices": [{"message": {"content": json.dumps(candidate)}}]}
        handle = mock.MagicMock()
        handle.__enter__.return_value.read.return_value = json.dumps(response).encode()
        opener = mock.Mock()
        opener.open.return_value = handle
        observed = []
        with mock.patch("urllib.request.build_opener", return_value=opener):
            result = review_and_translate(window, cli={"provider": "custom", "name": "custom", "executable": "custom"},
                                          model="example", api_url="https://example.com/v1/chat/completions",
                                          api_key="secret", on_request=observed.append)
        self.assertEqual(result["items"][0]["english"], "Hello.")
        request = opener.open.call_args.args[0]
        self.assertEqual(request.get_header("Authorization"), "Bearer secret")
        self.assertNotIn("secret", json.dumps(observed))

    def test_custom_api_refuses_http(self):
        with self.assertRaises(ValueError):
            review_and_translate([], cli={"provider": "custom", "name": "custom", "executable": "custom"},
                                 model="example", api_url="http://example.com")
