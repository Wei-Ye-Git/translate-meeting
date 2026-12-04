"""Summarize Copilot request frequency across local meeting sessions."""

import argparse
import json
import os
from collections import Counter


def summarize_sessions(root):
    sessions = []
    totals = Counter()
    all_models = Counter()
    for current_root, _, filenames in os.walk(root):
        if "diagnostics.jsonl" not in filenames:
            continue
        path = os.path.join(current_root, "diagnostics.jsonl")
        started = completed = applied = failed = 0
        input_characters = 0
        elapsed = 0.0
        models = Counter()
        with open(path, encoding="utf-8") as source:
            for line in source:
                if not line.strip():
                    continue
                event = json.loads(line)
                elapsed = max(elapsed, float(event.get("elapsed_seconds", 0.0)))
                name = event.get("event")
                if name == "copilot_request_started":
                    started += 1
                    input_characters += int(event.get("input_characters", 0))
                    model = event.get("model") or "unknown"
                    models[model] += 1
                elif name == "copilot_request_completed":
                    completed += 1
                    if event.get("outcome") == "applied":
                        applied += 1
                    elif event.get("outcome") == "failed_or_discarded":
                        failed += 1
        if not started and not completed:
            continue
        session = {
            "session": os.path.basename(current_root),
            "diagnostics_path": os.path.abspath(path),
            "request_count": started,
            "completed_count": completed,
            "applied_count": applied,
            "failed_or_discarded_count": failed,
            "input_characters": input_characters,
            "session_elapsed_seconds": round(elapsed, 3),
            "requests_per_session_hour": (
                round(started * 3600 / elapsed, 2) if elapsed else None
            ),
            "models": dict(sorted(models.items())),
        }
        sessions.append(session)
        for key, value in (
            ("requests", started),
            ("completed", completed),
            ("applied", applied),
            ("failed_or_discarded", failed),
            ("input_characters", input_characters),
        ):
            totals[key] += value
        all_models.update(models)

    sessions.sort(key=lambda item: item["session"])
    total_elapsed = sum(item["session_elapsed_seconds"] for item in sessions)
    return {
        "sessions_with_copilot_requests": len(sessions),
        "total_session_elapsed_seconds": round(total_elapsed, 3),
        "total_requests_per_session_hour": (
            round(totals["requests"] * 3600 / total_elapsed, 2)
            if total_elapsed else None
        ),
        "totals": dict(totals),
        "models": dict(sorted(all_models.items())),
        "github_copilot_credits": None,
        "github_copilot_credits_status": "not_exposed_by_opencode_cli",
        "sessions": sessions,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Summarize Copilot usage from local session diagnostics."
    )
    parser.add_argument(
        "sessions_root", nargs="?", default="sessions",
        help="Root directory containing meeting session folders (default: sessions)",
    )
    args = parser.parse_args()
    print(json.dumps(summarize_sessions(args.sessions_root), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
