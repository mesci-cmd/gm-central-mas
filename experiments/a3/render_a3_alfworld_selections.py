#!/usr/bin/env python3
"""Validate manual A3 ALFWorld selections and render role-specific memory."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


WRAPPER_HEADER = """[HISTORICAL_EXECUTION_MEMORY]
Historical outcome: verified success

Warning: object IDs, locations and environment states below belong to the
historical task. Current state must be obtained from the current environment.
"""

WRAPPER_FOOTER = "[/HISTORICAL_EXECUTION_MEMORY]\n"


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8", errors="replace"))


def read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines()
        if line.strip()
    ]


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def render_selected(
    events: list[dict],
    spans: list[dict],
) -> str:
    by_id = {event["event_id"]: event for event in events}
    order = {event["event_id"]: event["order_index"] for event in events}
    selected: dict[str, dict] = {}
    intervals: list[tuple[int, int]] = []
    for span in spans:
        start = span.get("start_event_id")
        end = span.get("end_event_id")
        if start not in by_id or end not in by_id:
            raise ValueError(f"Unknown span boundary {start!r}..{end!r}")
        start_order = order[start]
        end_order = order[end]
        if start_order > end_order:
            raise ValueError(f"Reversed span {start}..{end}")
        for previous_start, previous_end in intervals:
            if not (end_order < previous_start or start_order > previous_end):
                raise ValueError(f"Overlapping span {start}..{end}")
        intervals.append((start_order, end_order))
        for event in events:
            if start_order <= event["order_index"] <= end_order:
                selected[event["event_id"]] = event
    if not selected:
        return ""
    return "\n\n".join(
        selected[event_id].get("rendered_text") or ""
        for event_id in sorted(selected, key=lambda value: order[value])
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection-file", type=Path, required=True)
    parser.add_argument("--history-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tokenizer-json", type=Path, required=True)
    args = parser.parse_args()

    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(args.tokenizer_json))
    selection = read_json(args.selection_file)
    history_bank = read_jsonl(args.history_root / "history_bank.jsonl")
    history = {row["history_trace_id"]: row for row in history_bank}

    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    budgets = []
    frozen_selection = json.loads(json.dumps(selection))
    frozen_by_task = {
        task["current_task_id"]: task for task in frozen_selection["tasks"]
    }
    errors = []

    for task in selection["tasks"]:
        if not task.get("selected_for_a3"):
            continue
        task_id = task["current_task_id"]
        trace_id = task.get("history_trace_id")
        if trace_id not in history:
            errors.append(f"{task_id}: unknown history_trace_id {trace_id!r}")
            continue
        row = history[trace_id]
        events = read_jsonl(args.history_root / row["events_path"])
        role_tokens = {}
        rendered_paths = {}
        for role in ("manager", "executor"):
            role_record = task["role_selections"][role]
            memory_selection = role_record["a3_selection"]
            if memory_selection.get("status") != "frozen":
                errors.append(f"{task_id}/{role}: status is not frozen")
                continue
            spans = memory_selection.get("spans") or []
            full_selected = bool(memory_selection.get("full_history_selected"))
            no_evidence = bool(memory_selection.get("no_relevant_evidence"))
            if full_selected and spans:
                errors.append(
                    f"{task_id}/{role}: full_history_selected requires empty spans"
                )
                continue
            if no_evidence and spans:
                errors.append(
                    f"{task_id}/{role}: no_relevant_evidence requires empty spans"
                )
                continue
            if not spans and not full_selected and not no_evidence:
                errors.append(
                    f"{task_id}/{role}: explicitly choose spans, full history, or no evidence"
                )
                continue
            if not role_record.get("role_present"):
                if spans or full_selected:
                    errors.append(
                        f"{task_id}/{role}: role was not called in A0 but has memory"
                    )
                content = ""
            elif full_selected:
                content = "\n\n".join(
                    event.get("rendered_text") or ""
                    for event in sorted(
                        events, key=lambda item: item["order_index"]
                    )
                )
            elif no_evidence:
                content = ""
            else:
                try:
                    content = render_selected(events, spans)
                except ValueError as exc:
                    errors.append(f"{task_id}/{role}: {exc}")
                    continue

            if content:
                rendered = WRAPPER_HEADER + "\n" + content.rstrip() + "\n\n" + WRAPPER_FOOTER
            else:
                rendered = ""
            token_count = (
                len(tokenizer.encode(rendered, add_special_tokens=False).ids)
                if rendered
                else 0
            )
            task_out = output / task_id
            task_out.mkdir(parents=True, exist_ok=True)
            role_path = task_out / f"{role}.txt"
            role_path.write_text(rendered, encoding="utf-8", newline="\n")
            rendered_paths[role] = str(role_path)
            role_tokens[role] = token_count

            target = frozen_by_task[task_id]["role_selections"][role]["a3_selection"]
            target["total_token_count"] = token_count
            target["selection_sha256"] = sha256_text(rendered)
            target["rendered_path"] = str(role_path)
            target["status"] = "validated"

        used = [value for value in role_tokens.values() if value is not None]
        budgets.append(
            {
                "task_id": task_id,
                "history_trace_id": trace_id,
                "role_tokens": role_tokens,
                "a3_total_tokens": sum(used),
                "a2_target_per_role": (
                    round(sum(used) / 2) if used else 0
                ),
                "rendered_paths": rendered_paths,
            }
        )

    if errors:
        print(json.dumps({"errors": errors}, ensure_ascii=False, indent=2))
        return 1

    validated_path = args.selection_file.with_name(
        args.selection_file.stem + "_validated.json"
    )
    validated_path.write_text(
        json.dumps(frozen_selection, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    budget_path = output.parent / "analysis" / "a3_budget.jsonl"
    budget_path.parent.mkdir(parents=True, exist_ok=True)
    budget_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in budgets),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "selected_tasks": len(budgets),
                "rendered_root": str(output),
                "validated_selection": str(validated_path),
                "budget_file": str(budget_path),
                "errors": [],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
