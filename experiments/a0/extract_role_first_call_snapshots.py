#!/usr/bin/env python3
"""Extract first-call role snapshots from recorded MAS task requests."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any


ROLES = {
    "appworld": ["manager", "analyst", "executor", "verifier"],
    "alfworld": ["manager", "executor"],
}


def read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8", errors="replace"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines()
        if line.strip()
    ]


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_text(value: str | None) -> str | None:
    if value is None:
        return None
    return sha256_bytes(value.encode("utf-8"))


def stable_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def parse_json_string(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return None


def content_to_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                text = item.get("text") or item.get("content")
                if text:
                    parts.append(str(text))
            elif item:
                parts.append(str(item))
        return "\n".join(parts)
    return stable_json(content)


def first_event_index(
    events: list[dict[str, Any]],
    predicate,
    after_index: int = -1,
) -> int | None:
    for index, event in enumerate(events):
        if index <= after_index:
            continue
        if predicate(event):
            return index
    return None


def event_ref(trace_id: str, index: int | None) -> str | None:
    if index is None:
        return None
    return f"{trace_id}:raw{index + 1:04d}"


def extract_user_payloads(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    payloads = []
    for message in messages:
        if str(message.get("role", "")).lower() != "user":
            continue
        parsed = parse_json_string(message.get("content"))
        if isinstance(parsed, dict):
            payloads.append(parsed)
    return payloads


def dependency_candidates(payloads: list[dict[str, Any]]) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    seen: set[str] = set()

    def add(candidate: dict[str, Any]) -> None:
        key = stable_json(candidate)
        if key not in seen:
            seen.add(key)
            candidates.append(candidate)

    for payload in payloads:
        for report in payload.get("previous_reports") or []:
            fields = report.get("fields") or {}
            add(
                {
                    "kind": "previous_worker_report",
                    "source_role": report.get("source_role"),
                    "summary": fields.get("summary"),
                    "evidence": fields.get("evidence"),
                    "remaining": fields.get("remaining"),
                    "full_report_result_id": report.get("full_report_result_id"),
                    "source": "explicit_previous_reports",
                }
            )

        for execution in payload.get("recent_execution") or []:
            output = execution.get("actual_output") or {}
            add(
                {
                    "kind": "visible_tool_execution",
                    "source_role": execution.get("actor"),
                    "history_index": execution.get("history_index"),
                    "origin": execution.get("origin"),
                    "code": execution.get("code"),
                    "output_text": output.get("text"),
                    "truncated": output.get("truncated"),
                    "record_result_id": execution.get("record_result_id"),
                    "source": "explicit_recent_execution",
                }
            )

        for action in payload.get("recent_actions") or []:
            add(
                {
                    "kind": "recent_environment_action",
                    "source_role": action.get("actor") or action.get("role"),
                    "action": action,
                    "source": "explicit_recent_actions",
                }
            )

        assignment = payload.get("assignment") or {}
        if assignment:
            add(
                {
                    "kind": "assignment_context",
                    "source_role": "manager",
                    "instructions": assignment.get("instructions"),
                    "deliverable": assignment.get("deliverable"),
                    "source": "explicit_assignment",
                }
            )

    return candidates


def visible_observations(payloads: list[dict[str, Any]]) -> list[dict[str, Any]]:
    observations = []
    for payload in payloads:
        if payload.get("current_observation"):
            observations.append(
                {
                    "kind": "current_observation",
                    "text": payload.get("current_observation"),
                }
            )
        public_task = payload.get("public_task") or {}
        if public_task.get("observation"):
            observations.append(
                {
                    "kind": "public_task_observation",
                    "text": public_task.get("observation"),
                }
            )
        for execution in payload.get("recent_execution") or []:
            output = execution.get("actual_output") or {}
            observations.append(
                {
                    "kind": "recent_execution_output",
                    "source_role": execution.get("actor"),
                    "history_index": execution.get("history_index"),
                    "code": execution.get("code"),
                    "text": output.get("text"),
                    "truncated": output.get("truncated"),
                    "result_id": output.get("result_id"),
                }
            )
        for action in payload.get("recent_actions") or []:
            observations.append(
                {
                    "kind": "recent_environment_action",
                    "action": action,
                }
            )
    return observations


def current_observation_text(
    benchmark: str,
    payloads: list[dict[str, Any]],
    task_text: str,
) -> str:
    for payload in payloads:
        if payload.get("current_observation"):
            return str(payload["current_observation"])
    for payload in payloads:
        public_task = payload.get("public_task") or {}
        if public_task.get("observation"):
            return str(public_task["observation"])
    recent = []
    for payload in reversed(payloads):
        for execution in reversed(payload.get("recent_execution") or []):
            output = execution.get("actual_output") or {}
            text = output.get("text")
            if text:
                recent.append(
                    f"[{execution.get('actor', 'unknown')} result "
                    f"{execution.get('history_index', '?')}]\n{text}"
                )
            if len(recent) >= 3:
                break
        if len(recent) >= 3:
            break
    if recent:
        return "\n\n".join(reversed(recent))
    return task_text


def extract_task_snapshot(task_dir: Path, benchmark: str, task_id: str) -> tuple[dict, list[dict]]:
    trajectory = read_json(task_dir / "trajectory.json", {})
    result = read_json(task_dir / "result.json", {})
    public_task = read_json(task_dir / "public_task.json", {})
    events = trajectory.get("events") or read_jsonl(task_dir / "events.jsonl")
    trace_id = f"{benchmark}:{task_id}"
    task_text = (
        trajectory.get("task_description")
        or result.get("task_description")
        or public_task.get("task")
        or ""
    )

    manager_message_index = first_event_index(
        events,
        lambda event: event.get("event") == "assistant_message"
        and str(event.get("role", "")).lower() == "manager",
    )
    first_delegation_index = first_event_index(
        events,
        lambda event: event.get("event") == "delegation",
    )
    first_delegation = (
        events[first_delegation_index]
        if first_delegation_index is not None
        else {}
    )
    manager_message = (
        events[manager_message_index].get("message") or {}
        if manager_message_index is not None
        else {}
    )
    manager_tool_calls = []
    for call in manager_message.get("tool_calls") or []:
        function = call.get("function") or {}
        manager_tool_calls.append(
            {
                "name": function.get("name"),
                "arguments": parse_json_string(function.get("arguments"))
                or function.get("arguments"),
                "call_id": call.get("id"),
            }
        )

    task_snapshot = {
        "benchmark": benchmark,
        "task_id": task_id,
        "trace_id": trace_id,
        "task_description": task_text,
        "success": result.get("success", trajectory.get("success")),
        "official_success": result.get("official_success"),
        "official_score": result.get("official_score", result.get("score")),
        "status": result.get("status"),
        "stop_reason": result.get("stop_reason"),
        "task_dir": str(task_dir),
        "manager_first_plan": {
            "event_id": event_ref(trace_id, manager_message_index),
            "assistant_text": content_to_text(manager_message.get("content")),
            "tool_calls": manager_tool_calls,
            "first_delegation_event_id": event_ref(trace_id, first_delegation_index),
            "first_delegation": {
                "worker": first_delegation.get("worker"),
                "instructions": first_delegation.get("instructions"),
                "deliverable": first_delegation.get("deliverable"),
            },
        },
        "first_delegations_by_role": {},
        "role_snapshots": {},
    }

    for worker in {str(e.get("worker")) for e in events if e.get("event") == "delegation"}:
        index = first_event_index(
            events,
            lambda event, worker=worker: event.get("event") == "delegation"
            and str(event.get("worker")) == worker,
        )
        delegation = events[index]
        task_snapshot["first_delegations_by_role"][worker] = {
            "event_id": event_ref(trace_id, index),
            "instructions": delegation.get("instructions"),
            "deliverable": delegation.get("deliverable"),
        }

    role_rows = []
    for role in ROLES[benchmark]:
        request_index = first_event_index(
            events,
            lambda event, role=role: event.get("event") == "model_request"
            and str(event.get("role", "")).lower() == role,
        )
        delegation_info = task_snapshot["first_delegations_by_role"].get(role)
        request = {}
        request_path = None
        response_path = None
        request_id = None
        if request_index is not None:
            request_event = events[request_index]
            request_id = request_event.get("request_id")
            if request_id:
                request_path = task_dir / "requests" / f"{request_id}.json"
                response_path = task_dir / "responses" / f"{request_id}.json"
                request = read_json(request_path, {}) or {}

        messages = request.get("messages") or []
        system_messages = [
            message for message in messages
            if str(message.get("role", "")).lower() == "system"
        ]
        system_prompt = "\n\n".join(
            content_to_text(message.get("content")) for message in system_messages
        )
        payloads = extract_user_payloads(messages)
        observations = visible_observations(payloads)
        dependencies = dependency_candidates(payloads)
        role_present = request_index is not None
        role_assistant_index = None
        if role_present:
            role_assistant_index = first_event_index(
                events,
                lambda event, role=role: event.get("event") == "assistant_message"
                and str(event.get("role", "")).lower() == role,
                after_index=request_index,
            )

        template_prompt = system_prompt
        if task_text:
            template_prompt = template_prompt.replace(task_text, "<CURRENT_TASK>")
        role_snapshot = {
            "benchmark": benchmark,
            "task_id": task_id,
            "trace_id": trace_id,
            "role": role,
            "role_present": role_present,
            "status": (
                "extracted_needs_review"
                if role_present and request_path and request_path.exists()
                else "role_not_called"
                if not role_present
                else "request_missing"
            ),
            "role_first_call_index": (
                request_index + 1 if request_index is not None else None
            ),
            "first_request_index": request_index,
            "first_request_id": request_id,
            "first_request_path": str(request_path) if request_path else None,
            "first_response_path": (
                str(response_path)
                if response_path and response_path.exists()
                else None
            ),
            "first_request_sha256": (
                sha256_text(stable_json(request)) if request else None
            ),
            "first_request_messages_sha256": (
                sha256_text(stable_json(messages)) if messages else None
            ),
            "role_system_prompt": system_prompt or None,
            "role_system_prompt_sha256": sha256_text(system_prompt),
            "role_prompt_template_sha256": sha256_text(template_prompt),
            "role_visible_context_sha256": (
                sha256_text(stable_json(payloads)) if payloads else None
            ),
            "manager_plan": task_snapshot["manager_first_plan"],
            "first_delegation": delegation_info,
            "current_subtask": (
                delegation_info.get("instructions")
                if delegation_info
                else task_text if role == "manager" else None
            ),
            "required_deliverable": (
                delegation_info.get("deliverable")
                if delegation_info
                else task_text if role == "manager" else None
            ),
            "current_observation_text": current_observation_text(
                benchmark, payloads, task_text
            ),
            "visible_observations": observations,
            "dependency_candidates": dependencies,
            "dependencies_source": (
                "extracted_from_previous_reports_recent_execution_and_assignment"
            ),
            "needs_human_confirmation": True,
            "role_first_assistant_message": (
                {
                    "event_id": event_ref(trace_id, role_assistant_index),
                    "content": content_to_text(
                        (events[role_assistant_index].get("message") or {}).get("content")
                    ),
                    "tool_calls": (
                        events[role_assistant_index].get("message") or {}
                    ).get("tool_calls", []),
                }
                if role_assistant_index is not None
                else None
            ),
        }
        task_snapshot["role_snapshots"][role] = role_snapshot
        role_rows.append(role_snapshot)

    return task_snapshot, role_rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--h0-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--benchmarks",
        default="appworld,alfworld",
        help="Comma-separated benchmark subset: appworld,alfworld",
    )
    args = parser.parse_args()

    h0_root = args.h0_root.resolve()
    output = args.output_dir.resolve()
    requested_benchmarks = [
        value.strip() for value in args.benchmarks.split(",") if value.strip()
    ]
    invalid_benchmarks = [
        value for value in requested_benchmarks if value not in ROLES
    ]
    if not requested_benchmarks or invalid_benchmarks:
        parser.error(
            f"Invalid benchmarks: {invalid_benchmarks or requested_benchmarks}"
        )
    output.mkdir(parents=True, exist_ok=True)
    for benchmark in requested_benchmarks:
        (output / "per_task" / benchmark).mkdir(parents=True, exist_ok=True)

    flat_rows = []
    task_summaries = []
    anomalies = []
    stats = Counter()

    for benchmark in requested_benchmarks:
        benchmark_root = h0_root / benchmark
        index = read_json(benchmark_root / "trajectory_index.json", [])
        for item in index:
            task_id = item["task_id"]
            task_dir = Path(item["artifact_directory"])
            if not task_dir.exists():
                anomalies.append(
                    {
                        "benchmark": benchmark,
                        "task_id": task_id,
                        "problem": "missing_task_dir",
                    }
                )
                continue
            task_snapshot, role_rows = extract_task_snapshot(
                task_dir, benchmark, task_id
            )
            out_path = output / "per_task" / benchmark / f"{task_id}.json"
            out_path.write_text(
                json.dumps(task_snapshot, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            for row in role_rows:
                row["snapshot_path"] = str(out_path.relative_to(output))
                flat_rows.append(row)
                stats[(benchmark, row["role"], row["status"])] += 1
            task_summaries.append(
                {
                    "benchmark": benchmark,
                    "task_id": task_id,
                    "success": task_snapshot["success"],
                    "official_success": task_snapshot["official_success"],
                    "status": task_snapshot["status"],
                    "roles_present": [
                        role
                        for role, snapshot in task_snapshot["role_snapshots"].items()
                        if snapshot["role_present"]
                    ],
                    "snapshot_path": str(out_path.relative_to(output)),
                }
            )

    with (output / "role_first_call_snapshots.jsonl").open(
        "w", encoding="utf-8", newline="\n"
    ) as handle:
        for row in flat_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (output / "task_snapshot_index.jsonl").open(
        "w", encoding="utf-8", newline="\n"
    ) as handle:
        for row in task_summaries:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    prompt_hashes = Counter(
        (
            row["benchmark"],
            row["role"],
            row["role_system_prompt_sha256"],
        )
        for row in flat_rows
        if row["role_system_prompt_sha256"]
    )
    manifest = {
        "created_at": __import__("datetime").datetime.now(
            __import__("datetime").timezone.utc
        ).isoformat(),
        "source_h0_root": str(h0_root),
        "requested_benchmarks": requested_benchmarks,
        "task_count": len(task_summaries),
        "role_snapshot_count": len(flat_rows),
        "by_benchmark": dict(Counter(row["benchmark"] for row in task_summaries)),
        "role_status_counts": {
            f"{benchmark}:{role}:{status}": count
            for (benchmark, role, status), count in sorted(stats.items())
        },
        "unique_exact_role_prompt_hashes": {
            f"{benchmark}:{role}": len(
                {
                    hash_value
                    for (b, r, hash_value), count in prompt_hashes.items()
                    if b == benchmark and r == role
                }
            )
            for benchmark, roles in ROLES.items()
            for role in roles
        },
        "outputs": {
            "flat_snapshots": "role_first_call_snapshots.jsonl",
            "task_index": "task_snapshot_index.jsonl",
            "per_task": "per_task/",
        },
        "notes": [
            "Manager plan is reconstructed from the first manager assistant message plus first delegation.",
            "Current observation and dependencies come from the visible first-call request context.",
            "Dependencies are candidates and require human confirmation.",
            "This extracts H0 train snapshots; it does not replace formal test-set A0.",
        ],
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (output / "anomalies.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in anomalies),
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
