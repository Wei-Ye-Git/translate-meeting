import json
import os
import tempfile
import unittest

from local_ai.summarize_copilot_usage import summarize_sessions


class CopilotUsageSummaryTests(unittest.TestCase):
    def test_summarizes_request_counts_across_sessions(self):
        with tempfile.TemporaryDirectory() as root:
            for session, rows in {
                "meeting_a": [
                    {"event": "session_started", "elapsed_seconds": 0},
                    {"event": "copilot_request_started", "model": "model-a",
                     "input_characters": 100, "elapsed_seconds": 10},
                    {"event": "copilot_request_completed", "outcome": "applied",
                     "elapsed_seconds": 11},
                ],
                "meeting_b": [
                    {"event": "copilot_request_started", "model": None,
                     "input_characters": 50, "elapsed_seconds": 20},
                    {"event": "copilot_request_completed",
                     "outcome": "failed_or_discarded", "elapsed_seconds": 22},
                ],
            }.items():
                session_dir = os.path.join(root, session)
                os.mkdir(session_dir)
                with open(os.path.join(session_dir, "diagnostics.jsonl"), "w",
                          encoding="utf-8") as output:
                    for row in rows:
                        output.write(json.dumps(row) + "\n")

            report = summarize_sessions(root)

        self.assertEqual(report["sessions_with_copilot_requests"], 2)
        self.assertEqual(report["totals"]["requests"], 2)
        self.assertEqual(report["totals"]["applied"], 1)
        self.assertEqual(report["totals"]["failed_or_discarded"], 1)
        self.assertEqual(report["totals"]["input_characters"], 150)
        self.assertEqual(report["models"], {"model-a": 1, "unknown": 1})
        self.assertIsNone(report["github_copilot_credits"])


if __name__ == "__main__":
    unittest.main()
