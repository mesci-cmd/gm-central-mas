from __future__ import annotations

import collections
import json
import os
import re
from pathlib import Path


ROOT = Path(os.environ.get("AI_A3_ROOT", Path.cwd())).resolve()
TEMPLATE = Path(
    os.environ.get(
        "AI_A3_TEMPLATE",
        ROOT / "A3历史片段" / "a3_appworld_selection_blank_template.json",
    )
).resolve()
HISTORY_DIR = Path(
    os.environ.get(
        "AI_A3_HISTORY_DIR",
        ROOT / "H0_A2_A3_ready_20261208" / "rendered_full" / "appworld",
    )
).resolve()
EVENT_HEADER = re.compile(
    r"^\[(appworld:[^\]]+)\]\[([^\]]+)\]\[([^\]]+)\]\s*$",
    re.MULTILINE,
)


def parse_history(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    task_match = re.search(
        r"\[HISTORICAL_TASK\]\s*\n(.*?)\n\s*\n\[HISTORICAL_EVENTS\]",
        text,
        re.DOTALL,
    )
    task = task_match.group(1).strip() if task_match else ""
    headers = list(EVENT_HEADER.finditer(text))
    events = []
    for index, match in enumerate(headers):
        end = headers[index + 1].start() if index + 1 < len(headers) else len(text)
        events.append(
            {
                "event_id": match.group(1),
                "role": match.group(2),
                "kind": match.group(3),
                "body": text[match.end() : end].strip(),
            }
        )
    return {
        "task_id": path.stem,
        "task": task,
        "text": text,
        "events": events,
    }


def app_mentions(events: list[dict]) -> list[str]:
    apps = {
        "venmo",
        "spotify",
        "phone",
        "simple_note",
        "file_system",
        "todoist",
        "splitwise",
        "api_docs",
        "supervisor",
    }
    counts = collections.Counter()
    for event in events:
        body = event["body"].lower()
        for app in apps:
            counts[app] += body.count(app)
    return [app for app, _ in counts.most_common() if counts[app] >= 2]


def api_mentions(events: list[dict]) -> list[str]:
    text = "\n".join(event["body"] for event in events)
    names = collections.Counter(
        re.findall(
            r"\b(?:show|search|add|remove|delete|send|create|update|login|like|"
            r"unlike|play|pause|next|previous|approve|reject|request|download|"
            r"list|get)_[a-zA-Z0-9_]+\b",
            text.lower(),
        )
    )
    return [name for name, count in names.most_common(12) if count >= 2]


def main() -> None:
    template = json.loads(TEMPLATE.read_text(encoding="utf-8"))
    histories = [parse_history(path) for path in sorted(HISTORY_DIR.glob("*.txt"))]
    for history in histories:
        events = history["events"]
        finish = next(
            (event for event in events if event["kind"] == "tool_call:finish_task"),
            None,
        )
        completion = next(
            (event for event in events if event["role"] == "system" and event["kind"] == "completion"),
            None,
        )
        role_counts = collections.Counter(event["role"] for event in events)
        kind_counts = collections.Counter(event["kind"].split(":", 1)[0] for event in events)
        errors = sum(
            "error" in event["body"].lower()
            or '"execution_error": true' in event["body"].lower()
            for event in events
        )
        print(
            json.dumps(
                {
                    "task_id": history["task_id"],
                    "task": history["task"].replace("\n", " "),
                    "events": len(events),
                    "roles": dict(role_counts),
                    "kinds": dict(kind_counts),
                    "apps": app_mentions(events),
                    "apis": api_mentions(events),
                    "error_like_events": errors,
                    "has_finish": finish is not None,
                    "has_success_completion": bool(
                        completion and '"success": true' in completion["body"].lower()
                    ),
                    "finish_event": finish["event_id"] if finish else None,
                },
                ensure_ascii=False,
            )
        )
    print(
        json.dumps(
            {
                "test_task_count": len(template["tasks"]),
                "test_family_count": len({task["task_family"] for task in template["tasks"]}),
                "history_count": len(histories),
            }
        )
    )


if __name__ == "__main__":
    main()
