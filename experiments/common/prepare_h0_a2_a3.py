#!/usr/bin/env python3
"""Normalize successful H0 trajectories for human A3 selection and later A2 fitting."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any


BENCHMARK_ROLES = {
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
    rows = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def text_preview(value: str, limit: int = 220) -> str:
    value = " ".join(value.replace("\r", " ").replace("\n", " ").split())
    return value if len(value) <= limit else value[: limit - 1] + "…"


def pretty(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, sort_keys=False)


def parse_json_text(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return None


def render_event(event: dict[str, Any]) -> str:
    header = (
        f"[{event['event_id']}][{event['speaker']}]"
        f"[{event['event_type']}"
        + (f":{event['tool_name']}" if event.get("tool_name") else "")
        + "]"
    )
    parts = [header]

    if event["event_type"] == "delegation":
        parts.append(f"Delegated to: {event.get('recipient', event['speaker'])}")
        if event.get("instructions"):
            parts.append("Instructions:\n" + event["instructions"])
        if event.get("deliverable"):
            parts.append("Deliverable:\n" + event["deliverable"])
    elif event["event_type"] == "tool_call":
        parts.append("Arguments:\n" + pretty(event.get("tool_arguments", {})))
    elif event["event_type"] == "worker_report":
        if event.get("summary"):
            parts.append("Summary:\n" + event["summary"])
        if event.get("evidence"):
            parts.append("Evidence:\n" + event["evidence"])
        if event.get("remaining"):
            parts.append("Remaining:\n" + event["remaining"])
    elif event["event_type"] == "protocol_error":
        parts.append("Error:\n" + str(event.get("error", "")))
    else:
        raw_text = event.get("raw_text") or ""
        parts.append(raw_text)

    return "\n".join(parts)


def make_event(
    benchmark: str,
    trace_id: str,
    order: int,
    speaker: str,
    event_type: str,
    raw_text: str,
    **extra: Any,
) -> dict[str, Any]:
    return {
        "trace_id": trace_id,
        "benchmark": benchmark,
        "event_id": f"{trace_id}:e{order:04d}",
        "order_index": order,
        "speaker": speaker,
        "recipient": extra.pop("recipient", None),
        "event_type": event_type,
        "raw_text": raw_text,
        **extra,
    }


def normalize_appworld(task_dir: Path, task_id: str) -> tuple[list[dict], dict, dict]:
    messages = read_json(task_dir / "messages.json", [])
    trajectory = read_json(task_dir / "trajectory.json", {})
    public_task = read_json(task_dir / "public_task.json", {})
    result = read_json(task_dir / "result.json", {})
    evaluation = read_json(task_dir / "official_evaluation.json", {})

    trace_id = f"appworld:{task_id}"
    calls: dict[str, dict[str, Any]] = {}
    events: list[dict[str, Any]] = []
    order = 1

    for message in messages:
        role = str(message.get("name") or message.get("role") or "unknown").lower()
        message_role = str(message.get("role", "")).lower()

        if message_role == "assistant":
            content = message.get("content") or ""
            if isinstance(content, str) and content.strip():
                events.append(
                    make_event(
                        "appworld",
                        trace_id,
                        order,
                        role,
                        "assistant_message",
                        content,
                    )
                )
                order += 1
            for tool_call in message.get("tool_calls") or []:
                function = tool_call.get("function") or {}
                name = function.get("name") or "unknown"
                arguments = parse_json_text(function.get("arguments"))
                if arguments is None:
                    arguments = function.get("arguments")
                call_record = {
                    "call_id": tool_call.get("id"),
                    "speaker": role,
                    "tool_name": name,
                    "tool_arguments": arguments,
                }
                calls[call_record["call_id"]] = call_record
                if name == "delegate" and isinstance(arguments, dict):
                    events.append(
                        make_event(
                            "appworld",
                            trace_id,
                            order,
                            role,
                            "delegation",
                            pretty(arguments),
                            recipient=arguments.get("worker"),
                            instructions=arguments.get("instructions"),
                            deliverable=arguments.get("deliverable"),
                            tool_name="delegate",
                            call_id=call_record["call_id"],
                        )
                    )
                else:
                    events.append(
                        make_event(
                            "appworld",
                            trace_id,
                            order,
                            role,
                            "tool_call",
                            pretty(arguments),
                            tool_name=name,
                            tool_arguments=arguments,
                            call_id=call_record["call_id"],
                        )
                    )
                order += 1

        elif message_role == "tool":
            content = message.get("content")
            parsed = parse_json_text(content)
            call = calls.get(message.get("tool_call_id"), {})
            parsed_role = (
                parsed.get("source_role")
                if isinstance(parsed, dict)
                else None
            )
            speaker = str(parsed_role or call.get("speaker") or "unknown").lower()
            output = parsed.get("output") if isinstance(parsed, dict) else None
            observation = output.get("text") if isinstance(output, dict) else content
            events.append(
                make_event(
                    "appworld",
                    trace_id,
                    order,
                    speaker,
                    "tool_result",
                    content if isinstance(content, str) else pretty(content),
                    recipient=speaker,
                    tool_name=call.get("tool_name"),
                    tool_arguments=call.get("tool_arguments"),
                    call_id=message.get("tool_call_id"),
                    observation=observation,
                    executed=parsed.get("executed") if isinstance(parsed, dict) else None,
                    execution_error=(
                        parsed.get("execution_error")
                        if isinstance(parsed, dict)
                        else None
                    ),
                    task_completed=(
                        parsed.get("task_completed")
                        if isinstance(parsed, dict)
                        else None
                    ),
                )
            )
            order += 1

    stop_reason = result.get("stop_reason") or trajectory.get("final")
    events.append(
        make_event(
            "appworld",
            trace_id,
            order,
            "system",
            "completion",
            pretty(
                {
                    "stop_reason": stop_reason,
                    "success": result.get("success"),
                    "score": result.get("score"),
                    "final": trajectory.get("final"),
                    "official_evaluation": evaluation,
                }
            ),
        )
    )

    meta = {
        "history_trace_id": trace_id,
        "benchmark": "appworld",
        "task_id": task_id,
        "task_family": result.get("scenario_id") or task_id.rsplit("_", 1)[0],
        "task_description": public_task.get("task") or result.get("task_description"),
        "official_success": bool(result.get("official_success", result.get("success"))),
        "official_score": result.get("official_score", result.get("score")),
        "protocol": result.get("protocol"),
        "source_split": "train",
        "public_task": public_task,
        "result": result,
        "official_evaluation": evaluation,
    }
    return events, meta, messages


def alfworld_family(task_description: str) -> str:
    lower = (task_description or "").lower()
    if "look at" in lower or "examine" in lower:
        return "look_at_obj_in_light"
    if "clean" in lower:
        return "pick_clean_then_place"
    if "heat" in lower:
        return "pick_heat_then_place"
    if "cool" in lower:
        return "pick_cool_then_place"
    if "two " in lower or "some " in lower:
        return "multi_object_or_pick_two"
    if "put " in lower:
        return "pick_and_place"
    return "general"


def normalize_alfworld(task_dir: Path, task_id: str) -> tuple[list[dict], dict, dict]:
    trajectory = read_json(task_dir / "trajectory.json", {})
    public_task = read_json(task_dir / "public_task.json", {})
    result = read_json(task_dir / "result.json", {})
    trace_id = f"alfworld:{task_id}"
    events: list[dict[str, Any]] = []
    order = 1

    for source in trajectory.get("events", []):
        kind = source.get("event")
        if kind == "assistant_message":
            message = source.get("message") or {}
            role = str(message.get("name") or source.get("role") or "unknown").lower()
            content = message.get("content") or ""
            if isinstance(content, str) and content.strip():
                events.append(
                    make_event(
                        "alfworld",
                        trace_id,
                        order,
                        role,
                        "assistant_message",
                        content,
                    )
                )
                order += 1

        elif kind == "delegation":
            role = str(source.get("role") or "manager").lower()
            worker = str(source.get("worker") or "executor").lower()
            events.append(
                make_event(
                    "alfworld",
                    trace_id,
                    order,
                    role,
                    "delegation",
                    pretty(
                        {
                            "worker": worker,
                            "instructions": source.get("instructions"),
                            "deliverable": source.get("deliverable"),
                        }
                    ),
                    recipient=worker,
                    instructions=source.get("instructions"),
                    deliverable=source.get("deliverable"),
                    tool_name="delegate",
                )
            )
            order += 1

        elif kind == "tool_result":
            role = str(source.get("role") or "executor").lower()
            observation = source.get("observation") or {}
            transition = source.get("transition") or {}
            action = source.get("arguments")
            rendered = "\n".join(
                [
                    f"Action: {pretty(action)}",
                    f"Observation: {observation.get('observation', '')}",
                    (
                        "Transition: "
                        + pretty(
                            {
                                "valid": transition.get("valid"),
                                "state_changed": transition.get("state_changed"),
                                "reward": transition.get("reward"),
                                "done": transition.get("done"),
                            }
                        )
                    ),
                ]
            )
            events.append(
                make_event(
                    "alfworld",
                    trace_id,
                    order,
                    role,
                    "tool_result",
                    rendered,
                    recipient="environment",
                    tool_name=source.get("name"),
                    tool_arguments=action,
                    observation=observation.get("observation"),
                    transition=transition,
                    executed=source.get("executed"),
                    done=transition.get("done"),
                    reward=transition.get("reward"),
                )
            )
            order += 1

        elif kind == "worker_report":
            role = str(source.get("role") or "executor").lower()
            events.append(
                make_event(
                    "alfworld",
                    trace_id,
                    order,
                    role,
                    "worker_report",
                    pretty(source),
                    recipient="manager",
                    summary=source.get("summary"),
                    evidence=source.get("evidence"),
                    remaining=source.get("remaining"),
                )
            )
            order += 1

        elif kind == "protocol_error":
            role = str(source.get("role") or "unknown").lower()
            events.append(
                make_event(
                    "alfworld",
                    trace_id,
                    order,
                    role,
                    "protocol_error",
                    str(source.get("error", "")),
                    error=source.get("error"),
                )
            )
            order += 1

    events.append(
        make_event(
            "alfworld",
            trace_id,
            order,
            "system",
            "completion",
            pretty(
                {
                    "stop_reason": result.get("stop_reason"),
                    "success": result.get("success"),
                    "score": result.get("score"),
                    "official": result.get("official"),
                }
            ),
        )
    )

    task_description = public_task.get("task") or result.get("task_description")
    meta = {
        "history_trace_id": trace_id,
        "benchmark": "alfworld",
        "task_id": task_id,
        "task_family": alfworld_family(task_description),
        "task_description": task_description,
        "official_success": bool(result.get("official_success", result.get("success"))),
        "official_score": result.get("official_score", result.get("score")),
        "source_split": "train",
        "public_task": public_task,
        "result": result,
    }
    return events, meta, trajectory


def count_tokens(tokenizer: Any, text: str) -> int | None:
    if tokenizer is None:
        return None
    return len(tokenizer.encode(text, add_special_tokens=False).ids)


def render_full_history(meta: dict, events: list[dict]) -> str:
    lines = [
        "[HISTORICAL_EXECUTION_MEMORY]",
        f"Trace ID: {meta['history_trace_id']}",
        f"Benchmark: {meta['benchmark']}",
        f"Source task ID: {meta['task_id']}",
        f"Task family: {meta['task_family']}",
        "Historical outcome: verified success",
        "",
        "[HISTORICAL_TASK]",
        meta.get("task_description") or "",
        "",
        "[HISTORICAL_EVENTS]",
    ]
    for event in events:
        lines.append("")
        lines.append(render_event(event))
    lines.extend(["", "[/HISTORICAL_EXECUTION_MEMORY]", ""])
    return "\n".join(lines)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tokenizer-json", type=Path, required=True)
    args = parser.parse_args()

    from tokenizers import Tokenizer

    source_root = args.source_root.resolve()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    tokenizer = Tokenizer.from_file(str(args.tokenizer_json))

    history_bank: list[dict] = []
    history_catalog: list[dict] = []
    event_catalog: list[dict] = []
    a3_seed: list[dict] = []
    a2_seed: list[dict] = []
    all_task_status: list[dict] = []
    anomalies: list[dict] = []
    source_files: list[dict] = []

    for benchmark in ("appworld", "alfworld"):
        base = source_root / benchmark
        index = read_json(base / "trajectory_index.json", [])
        benchmark_success = 0
        for summary_name in (
            "summary.json",
            "config.json",
            "h0_audit.json",
            "finished.json",
        ):
            path = base / summary_name
            if path.exists():
                source_files.append(
                    {
                        "path": str(path),
                        "sha256": sha256(path),
                        "bytes": path.stat().st_size,
                    }
                )

        for item in index:
            task_id = item["task_id"]
            row_status = {
                "benchmark": benchmark,
                "task_id": task_id,
                "success": bool(item.get("success")),
                "status": item.get("status"),
                "events": item.get("events"),
                "delegations": item.get("delegations"),
            }
            all_task_status.append(row_status)
            if not item.get("success"):
                continue
            benchmark_success += 1
            task_dir = Path(item["artifact_directory"])
            if not task_dir.exists():
                anomalies.append(
                    {
                        "benchmark": benchmark,
                        "task_id": task_id,
                        "problem": "missing_artifact_directory",
                        "path": str(task_dir),
                    }
                )
                continue

            if benchmark == "appworld":
                events, meta, raw_trace = normalize_appworld(task_dir, task_id)
            else:
                events, meta, raw_trace = normalize_alfworld(task_dir, task_id)

            if not meta["official_success"]:
                anomalies.append(
                    {
                        "benchmark": benchmark,
                        "task_id": task_id,
                        "problem": "index_success_but_official_outcome_not_success",
                    }
                )

            for event in events:
                event["rendered_text"] = render_event(event)
                event["token_count"] = count_tokens(tokenizer, event["rendered_text"])
                event_catalog.append(
                    {
                        "benchmark": benchmark,
                        "history_trace_id": meta["history_trace_id"],
                        "history_task_id": task_id,
                        "event_id": event["event_id"],
                        "order_index": event["order_index"],
                        "speaker": event["speaker"],
                        "event_type": event["event_type"],
                        "tool_name": event.get("tool_name"),
                        "token_count": event["token_count"],
                        "preview": text_preview(event["rendered_text"]),
                    }
                )

            full_text = render_full_history(meta, events)
            full_tokens = count_tokens(tokenizer, full_text)
            event_path = output / "normalized" / benchmark / "events" / f"{task_id}.jsonl"
            full_path = output / "rendered_full" / benchmark / f"{task_id}.txt"
            event_path.parent.mkdir(parents=True, exist_ok=True)
            full_path.parent.mkdir(parents=True, exist_ok=True)
            write_jsonl(event_path, events)
            full_path.write_text(full_text, encoding="utf-8", newline="\n")

            roles_present = sorted(
                {
                    event["speaker"]
                    for event in events
                    if event["speaker"] not in {"system", "user", "environment", "unknown"}
                }
            )
            family = meta["task_family"]
            history_row = {
                "memory_id": meta["history_trace_id"],
                "history_trace_id": meta["history_trace_id"],
                "benchmark": benchmark,
                "source_task_id": task_id,
                "source_split": meta.get("source_split"),
                "task_family": family,
                "task_description": meta.get("task_description"),
                "official_success": meta["official_success"],
                "official_score": meta["official_score"],
                "event_count": len(events),
                "full_token_count": full_tokens,
                "roles_present": roles_present,
                "events_path": str(event_path.relative_to(output)),
                "full_text_path": str(full_path.relative_to(output)),
                "full_text_sha256": hashlib.sha256(full_text.encode("utf-8")).hexdigest(),
                "source_trajectory_sha256": sha256(task_dir / "trajectory.json"),
            }
            history_bank.append(history_row)
            history_catalog.append(
                {
                    "benchmark": benchmark,
                    "history_trace_id": meta["history_trace_id"],
                    "source_task_id": task_id,
                    "task_family": family,
                    "task_description": text_preview(meta.get("task_description") or "", 300),
                    "event_count": len(events),
                    "full_token_count": full_tokens,
                    "roles_present": "|".join(roles_present),
                    "full_text_path": str(full_path.relative_to(output)),
                }
            )

            for role in BENCHMARK_ROLES[benchmark]:
                a3_seed.append(
                    {
                        "benchmark": benchmark,
                        "current_task_id": "<FILL_AT_TEST_TIME>",
                        "history_trace_id": meta["history_trace_id"],
                        "injection_index": None,
                        "role": role,
                        "current_subtask": "<FILL_AT_INJECTION>",
                        "current_observation": "<FILL_AT_INJECTION>",
                        "spans": [],
                        "total_token_count": None,
                        "selector": "human",
                        "status": "pending",
                        "history_view": str(full_path.relative_to(output)),
                    }
                )

            a2_seed.append(
                {
                    "benchmark": benchmark,
                    "current_task_id": "<FILL_AT_TEST_TIME>",
                    "history_trace_id": meta["history_trace_id"],
                    "spans": [],
                    "target_token_count": None,
                    "actual_token_count": None,
                    "selector": "human_task_only",
                    "status": "pending_a3_budget",
                    "history_view": str(full_path.relative_to(output)),
                }
            )

        anomalies.append(
            {
                "benchmark": benchmark,
                "problem": "success_count",
                "count": benchmark_success,
            }
        )

    write_jsonl(output / "history_bank.jsonl", history_bank)
    write_jsonl(output / "annotation_templates" / "a3_personalized_seed.jsonl", a3_seed)
    write_jsonl(output / "annotation_templates" / "a2_shared_seed.jsonl", a2_seed)
    write_jsonl(output / "audit" / "all_h0_task_status.jsonl", all_task_status)
    write_jsonl(output / "audit" / "anomalies_or_stats.jsonl", anomalies)

    for name, rows in (
        ("history_catalog.csv", history_catalog),
        ("event_catalog.csv", event_catalog),
    ):
        path = output / name
        with path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    counts = Counter(row["benchmark"] for row in history_bank)
    role_counts = Counter()
    for row in history_bank:
        for role in row["roles_present"]:
            role_counts[(row["benchmark"], role)] += 1

    manifest = {
        "created_at_utc": __import__("datetime").datetime.now(
            __import__("datetime").timezone.utc
        ).isoformat(),
        "source_root": str(source_root),
        "source_h0_method": "gmemory_base_no_cross_task_memory",
        "audit": {
            "appworld_tasks": next(
                (a["count"] for a in anomalies if a.get("benchmark") == "appworld" and a.get("problem") == "success_count"),
                None,
            ),
            "alfworld_tasks": next(
                (a["count"] for a in anomalies if a.get("benchmark") == "alfworld" and a.get("problem") == "success_count"),
                None,
            ),
        },
        "successful_history_count": len(history_bank),
        "by_benchmark": dict(counts),
        "roles_by_benchmark": {
            benchmark: {role: role_counts[(benchmark, role)] for role in roles}
            for benchmark, roles in BENCHMARK_ROLES.items()
        },
        "tokenizer_json": str(args.tokenizer_json),
        "token_count_method": "tokenizers.Tokenizer.encode(add_special_tokens=False)",
        "source_files": source_files,
        "outputs": {
            "history_bank": "history_bank.jsonl",
            "history_catalog": "history_catalog.csv",
            "event_catalog": "event_catalog.csv",
            "a3_seed": "annotation_templates/a3_personalized_seed.jsonl",
            "a2_seed": "annotation_templates/a2_shared_seed.jsonl",
        },
        "important_note": (
            "The seed files are annotation templates, not completed A3/A2 choices. "
            "A3 requires a current test task and its frozen GM-retrieved history."
        ),
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    readme = [
        "# H0 AppWorld/ALFWorld A2-A3 数据包",
        "",
        f"- 成功历史轨迹：{len(history_bank)}",
        f"- AppWorld：{counts['appworld']}",
        f"- ALFWorld：{counts['alfworld']}",
        "- `history_bank.jsonl`：可作为后续 GM/测试题检索候选池的成功历史总表。",
        "- `normalized/`：按稳定 event ID 保存的原始事件流。",
        "- `rendered_full/`：A1 可直接使用的完整历史文本。",
        "- `event_catalog.csv`：人工选择和预算审计用的事件目录。",
        "- `annotation_templates/`：A3/A2 空白模板，尚未填入测试题与人工选择。",
        "",
        "## 下一步",
        "",
        "1. 选定当前测试任务并冻结 GM 检索结果。",
        "2. 用对应 `history_trace_id` 的完整视图完成 A3 各角色人工选择。",
        "3. 计算 A3 每角色平均 token。",
        "4. 独立完成 A2 任务相关共同片段选择。",
        "5. 审计后冻结 A1/A2/A3 注入文本，再运行模型。",
        "",
        "本数据包只完成 H0 成功轨迹到 A3/A2 可标注格式的转换，不代表 A3/A2 已经完成选择。",
        "",
    ]
    (output / "README.md").write_text("\n".join(readme), encoding="utf-8")

    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
