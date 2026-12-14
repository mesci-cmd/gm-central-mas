from __future__ import annotations

import copy
import hashlib
import json
import os
import re
from collections import Counter
from pathlib import Path


ROOT = Path(os.environ.get("AI_A3_ROOT", Path.cwd())).resolve()
TEMPLATE = Path(
    os.environ.get(
        "AI_A3_TEMPLATE",
        ROOT / "A3历史片段" / "a3_appworld_selection_blank_template.json",
    )
).resolve()
BACKUP = Path(
    os.environ.get(
        "AI_A3_BACKUP",
        ROOT
        / "A3历史片段"
        / "a3_appworld_selection_blank_template.backup.json",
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

# Each test family is bound to one complete, verified H0 workflow. The
# selection favors the same operation family and the same cross-application
# dependency pattern rather than superficial name overlap.
FAMILY_HISTORY = {
    "3d9a636": "2a163ab_2",
    "fd1f8fa": "b0a8eae_2",
    "325d6ec": "b0a8eae_2",
    "29a7b7e": "34d9492_2",
    "21abae1": "2a163ab_2",
    "634f342": "ce359b5_2",
    "8749218": "b0a8eae_2",
    "2d9f728": "22cc237_3",
    "6f4b9a5": "cf6abd2_3",
    "d6ac34d": "cf6abd2_1",
    "0d01c76": "cf6abd2_2",
    "ff58e36": "2a163ab_2",
    "d18139b": "60d0b5b_2",
    "5a83b05": "229360a_3",
    "042a9fc": "ce359b5_2",
    "cef9191": "07b42fd_1",
    "3b8fb7a": "22cc237_3",
    "afc4005": "b0a8eae_2",
    "9dabbc9": "60d0b5b_2",
    "425a494": "b7a9ee9_1",
    "a30375d": "cf6abd2_1",
    "09b0ee6": "b7a9ee9_1",
    "d194965": "b0a8eae_2",
    "7847649": "cf6abd2_1",
    "552869a": "2a163ab_2",
    "652485c": "aa8502b_3",
    "ccf4b82": "60d0b5b_2",
    "522e5e5": "2a163ab_2",
    "0de03ea": "b0a8eae_2",
    "2c544f9": "60d0b5b_2",
    "270f1ff": "60d0b5b_2",
    "024c982": "22cc237_3",
    "9ef798c": "60d0b5b_2",
    "b9c5c9a": "2a163ab_2",
    "90adc3f": "60d0b5b_2",
    "c77c005": "2a163ab_2",
    "f323bae": "cf6abd2_2",
    "13547f5": "771d8fc_1",
    "1150ed6": "c901732_2",
    "31dc501": "302c169_2",
    "59fae45": "b7a9ee9_1",
    "b6d1104": "22cc237_3",
    "f861c32": "2a163ab_2",
    "0a9d82a": "cf6abd2_1",
    "166f4ff": "60d0b5b_2",
    "9016950": "2a163ab_2",
    "dac78d9": "2a163ab_2",
    "f3f60f0": "229360a_3",
    "ffe6d5e": "b0a8eae_2",
    "8ce6779": "aa8502b_2",
    "83a7951": "3c13f5a_3",
    "3aa1a22": "771d8fc_1",
    "32616b5": "22cc237_3",
    "986aa4e": "b7a9ee9_1",
    "6b6ca61": "3c13f5a_3",
    "bde252e": "b0a8eae_2",
}

HISTORY_CATEGORY = {
    "07b42fd_1": "spotify",
    "229360a_3": "spotify",
    "22cc237_3": "payments",
    "2a163ab_2": "cross_source",
    "302c169_2": "phone_settings",
    "34d9492_2": "files",
    "3c13f5a_3": "payments",
    "60d0b5b_2": "payments",
    "771d8fc_1": "phone_messages",
    "aa8502b_2": "spotify",
    "aa8502b_3": "spotify",
    "b0a8eae_2": "cross_source",
    "b7a9ee9_1": "spotify",
    "c901732_2": "spotify",
    "ce359b5_2": "spotify",
    "cf6abd2_1": "notes",
    "cf6abd2_2": "notes",
    "cf6abd2_3": "notes",
}

PROTECTED_TASK_FIELDS = [
    "benchmark",
    "current_task_id",
    "current_task_description",
    "task_family",
    "a0_reference_snapshot",
    "a0_success",
    "role_selections",
]

PROTECTED_ROLE_FIELDS = [
    "role",
    "role_present",
    "injection_point",
    "injection_index",
    "manager_plan",
    "current_subtask",
    "required_deliverable",
    "current_observation_text",
    "visible_observations",
    "dependency_candidates",
    "dependencies_source",
    "first_request_path",
    "role_system_prompt_sha256",
    "role_prompt_template_sha256",
    "visible_snapshot_sha256",
]


def parse_history(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    task_match = re.search(
        r"\[HISTORICAL_TASK\]\s*\n(.*?)\n\s*\n\[HISTORICAL_EVENTS\]",
        text,
        re.DOTALL,
    )
    headers = list(EVENT_HEADER.finditer(text))
    events = []
    for index, match in enumerate(headers):
        end = headers[index + 1].start() if index + 1 < len(headers) else len(text)
        events.append(
            {
                "event_id": match.group(1),
                "role": match.group(2),
                "kind": match.group(3),
                "tool": match.group(3).split(":", 1)[1]
                if ":" in match.group(3)
                else "",
                "body": text[match.end() : end].strip(),
            }
        )
    return {
        "task_id": path.stem,
        "task": task_match.group(1).strip() if task_match else "",
        "events": events,
    }


def is_call(event: dict) -> bool:
    return event["kind"].startswith("tool_call:")


def is_result(event: dict) -> bool:
    return event["kind"].startswith("tool_result:")


def find_result(events: list[dict], call_index: int, max_distance: int = 3) -> int:
    for index in range(call_index + 1, min(len(events), call_index + max_distance + 1)):
        if is_result(events[index]):
            return index
    return min(call_index + 1, len(events) - 1)


def add_span(spans: list[dict], events: list[dict], start: int, end: int, purpose: str) -> None:
    start = max(0, min(start, len(events) - 1))
    end = max(start, min(end, len(events) - 1))
    if spans:
        event_order = {event["event_id"]: index for index, event in enumerate(events)}
        previous_end = event_order[spans[-1]["end_event_id"]]
        if start <= previous_end:
            if end <= previous_end:
                return
            start = previous_end + 1
    span = {
        "start_event_id": events[start]["event_id"],
        "end_event_id": events[end]["event_id"],
        "purpose": purpose,
        "token_count": None,
    }
    for existing in spans:
        if existing["start_event_id"] == span["start_event_id"] and existing["end_event_id"] == span["end_event_id"]:
            return
    spans.append(span)


def manager_spans(history: dict) -> list[dict]:
    events = history["events"]
    spans: list[dict] = []
    manager_indices = [i for i, event in enumerate(events) if event["role"] == "manager"]
    if manager_indices:
        start = manager_indices[0]
        delegation = next(
            (i for i in range(start, len(events)) if "delegation:" in events[i]["kind"]),
            None,
        )
        end = find_result(events, delegation) if delegation is not None else min(start + 1, len(events) - 1)
        add_span(
            spans,
            events,
            start,
            end,
            "Plan the cross-application workflow and assign discovery, execution, and validation in a dependency-aware order.",
        )

    finish = next((i for i, event in enumerate(events) if event["tool"] == "finish_task" and is_call(event)), None)
    if finish is not None:
        finish_result = find_result(events, finish)
        earlier_manager = [i for i in manager_indices if i < finish]
        if earlier_manager:
            start = earlier_manager[-1]
            if start <= finish - 5:
                start = finish - 4
            add_span(
                spans,
                events,
                start,
                finish_result,
                "Review the execution evidence and finish only after the required cross-source state has been checked.",
            )
    return spans[:3]


def analyst_spans(history: dict) -> list[dict]:
    events = history["events"]
    spans: list[dict] = []
    doc_calls = [
        i
        for i, event in enumerate(events)
        if event["role"] == "analyst"
        and is_call(event)
        and event["tool"] in {"list_apis", "get_api_doc", "show_api_doc", "show_api_descriptions", "search_api_docs"}
    ]
    if doc_calls:
        start_index = doc_calls[0]
        if start_index > 0 and events[start_index - 1]["role"] == "analyst":
            start_index -= 1
        relevant_calls = [i for i in doc_calls if i - doc_calls[0] <= 7]
        last_call = relevant_calls[1] if len(relevant_calls) >= 2 else relevant_calls[0]
        end_index = find_result(events, last_call)
        add_span(
            spans,
            events,
            start_index,
            end_index,
            "Resolve API contracts, authentication requirements, and filtering parameters needed to make the request executable.",
        )
    else:
        analyst_calls = [
            i
            for i, event in enumerate(events)
            if event["role"] == "analyst" and is_call(event) and event["tool"] not in {"submit_report"}
        ]
        if analyst_calls:
            call = analyst_calls[0]
            start = call - 1 if call > 0 and events[call - 1]["role"] == "analyst" else call
            add_span(
                spans,
                events,
                start,
                find_result(events, call),
                "Resolve the source records and execution constraints needed to turn the request into actionable steps.",
            )

    diagnostic_terms = (
        '"execution_error": true',
        "invalid",
        "not found",
        "empty result",
        "no results",
        "missing",
        "error",
    )
    diagnostic_candidates = []
    for index, event in enumerate(events):
        lower = event["body"].lower()
        if any(term in lower for term in diagnostic_terms):
            diagnostic_candidates.append(index)
    if diagnostic_candidates:
        first = diagnostic_candidates[0]
        start = first - 1 if first > 0 else first
        end = min(len(events) - 1, first + 6)
        add_span(
            spans,
            events,
            start,
            end,
            "Resolve remaining API behavior and parameter constraints so source records can be queried and aligned consistently.",
        )
    else:
        substantive = [
            i
            for i, event in enumerate(events)
            if event["role"] == "analyst"
            and is_call(event)
            and event["tool"] not in {
                "submit_report",
                "list_apis",
                "get_api_doc",
                "show_api_doc",
                "show_api_descriptions",
                "search_api_docs",
            }
        ]
        if substantive:
            call = substantive[-1]
            start = call - 1 if call > 0 and events[call - 1]["role"] == "analyst" else call
            add_span(
                spans,
                events,
                start,
                find_result(events, call),
                "Align the retrieved source records and prepare the identifiers and constraints required by the next stage.",
            )
    return spans[:3]


def executor_spans(history: dict) -> list[dict]:
    events = history["events"]
    spans: list[dict] = []
    excluded = {
        "list_apis",
        "get_api_doc",
        "show_api_doc",
        "show_api_descriptions",
        "search_api_docs",
        "submit_report",
        "delegate",
        "read_result",
        "finish_task",
    }
    calls = [
        i for i, event in enumerate(events) if is_call(event) and event["tool"] not in excluded
    ]
    if not calls:
        return spans

    auth = next(
        (
            i
            for i in calls
            if "login" in events[i]["tool"].lower()
            or "show_account_passwords" in events[i]["body"]
            or "login" in events[i]["body"].lower()
        ),
        None,
    )
    if auth is not None:
        start = auth - 1 if auth > 0 and events[auth - 1]["role"] == events[auth]["role"] else auth
        add_span(
            spans,
            events,
            start,
            find_result(events, auth),
            "Establish the authenticated session and token required for subsequent application calls.",
        )

    execution_calls = [
        i
        for i in calls
        if events[i]["tool"] == "execute_code"
        or any(
            token in events[i]["tool"]
            for token in (
                "search_",
                "show_directory",
                "show_file",
                "show_note",
                "show_playlist",
                "show_song",
                "show_transactions",
                "show_social_feed",
                "create_",
                "update_",
                "delete_",
                "remove_",
                "send_",
                "like_",
                "unlike_",
                "follow_",
                "unfollow_",
                "add_",
            )
        )
    ]
    if execution_calls:
        first = execution_calls[0]
        start = first - 1 if first > 0 and events[first - 1]["role"] == events[first]["role"] else first
        add_span(
            spans,
            events,
            start,
            find_result(events, first),
            "Retrieve the required records through authenticated calls and normalize the returned entities for reliable matching.",
        )
        mutation = next(
            (
                i
                for i in execution_calls
                if any(
                    token in events[i]["tool"]
                    for token in (
                        "create_",
                        "update_",
                        "delete_",
                        "remove_",
                        "send_",
                        "like_",
                        "unlike_",
                        "follow_",
                        "unfollow_",
                        "add_",
                    )
                )
                and i > first
            ),
            None,
        )
        if mutation is not None:
            start = mutation - 1 if mutation > 0 and events[mutation - 1]["role"] == events[mutation]["role"] else mutation
            add_span(
                spans,
                events,
                start,
                find_result(events, mutation),
                "Apply the requested state changes to matched entities and confirm that the API accepted the operations.",
            )
        elif first != execution_calls[-1]:
            last = execution_calls[-1]
            start = last - 1 if last > 0 and events[last - 1]["role"] == events[last]["role"] else last
            add_span(
                spans,
                events,
                start,
                find_result(events, last),
                "Complete the final execution step and expose the resulting state for downstream validation.",
            )
    return spans[:3]


def verifier_spans(history: dict) -> list[dict]:
    events = history["events"]
    spans: list[dict] = []
    verifier_calls = [
        i
        for i, event in enumerate(events)
        if event["role"] == "verifier"
        and is_call(event)
        and event["tool"] not in {"submit_report"}
        and i > len(events) // 3
    ]
    if verifier_calls:
        call = verifier_calls[0]
        start = call - 1 if call > 0 and events[call - 1]["role"] == "verifier" else call
        add_span(
            spans,
            events,
            start,
            find_result(events, call),
            "Re-query the changed state and compare records with the request so missing or incorrect changes are detected.",
        )
        finish = next((i for i, event in enumerate(events) if event["tool"] == "finish_task" and is_call(event)), None)
        if finish is not None:
            manager_before = [
                i for i, event in enumerate(events) if event["role"] == "manager" and i < finish
            ]
            start = manager_before[-1] if manager_before else finish
            if start <= finish - 5:
                start = finish - 4
            add_span(
                spans,
                events,
                start,
                find_result(events, finish),
                "Use the verifier evidence to confirm completion and reject any remaining state mismatch.",
            )
    else:
        finish = next((i for i, event in enumerate(events) if event["tool"] == "finish_task" and is_call(event)), None)
        if finish is not None:
            manager_before = [
                i for i, event in enumerate(events) if event["role"] == "manager" and i < finish
            ]
            start = manager_before[-1] if manager_before else finish
            if start <= finish - 5:
                start = finish - 4
            add_span(
                spans,
                events,
                start,
                find_result(events, finish),
                "Review the final execution evidence and verify the requested state before marking the task complete.",
            )
    return spans[:3]


def role_span_builder(role: str):
    return {
        "manager": manager_spans,
        "analyst": analyst_spans,
        "executor": executor_spans,
        "verifier": verifier_spans,
    }[role]


def build() -> dict:
    if not BACKUP.exists():
        raise RuntimeError("Required complete template backup does not exist.")
    template = json.loads(TEMPLATE.read_text(encoding="utf-8"))
    backup = json.loads(BACKUP.read_text(encoding="utf-8"))
    histories = {
        path.stem: parse_history(path) for path in sorted(HISTORY_DIR.glob("*.txt"))
    }
    if len(template["tasks"]) != 168:
        raise RuntimeError(f"Expected 168 tasks, found {len(template['tasks'])}")
    if len(histories) != 43:
        raise RuntimeError(f"Expected 43 histories, found {len(histories)}")

    for task in template["tasks"]:
        family = task["task_family"]
        history_id = FAMILY_HISTORY[family]
        history = histories[history_id]
        trace_id = f"appworld:{history_id}"
        task["selected_for_a3"] = True
        task["selection_stratum"] = family
        task["history_trace_id"] = trace_id
        task["history_task_id"] = history_id
        task["history_full_text_path"] = f"rendered_full/appworld/{history_id}.txt"
        task["retrieval_method"] = "ai_direct_span_selection_v1"
        task["retrieval_rank"] = 1
        task["retrieval_score"] = None
        for role, selection in task["role_selections"].items():
            if not selection["role_present"]:
                a3_selection = {
                    "spans": [],
                    "total_token_count": None,
                    "full_history_selected": False,
                    "no_relevant_evidence": True,
                    "annotator_id": "ai_direct_selector_v1",
                    "notes": "Role absent in A0; no memory injected.",
                    "selection_sha256": "",
                    "status": "frozen",
                }
            else:
                spans = role_span_builder(role)(history)
                if not spans:
                    raise RuntimeError(
                        f"No {role} spans generated for {task['current_task_id']} from {history_id}"
                    )
                a3_selection = {
                    "spans": spans,
                    "total_token_count": None,
                    "full_history_selected": False,
                    "no_relevant_evidence": False,
                    "annotator_id": "ai_direct_selector_v1",
                    "notes": f"Direct AI span selection from {trace_id}",
                    "selection_sha256": "",
                    "status": "frozen",
                }
            selection["a3_selection"] = a3_selection

    validate(template, backup, histories)
    return template


def validate(template: dict, backup: dict, histories: dict[str, dict]) -> None:
    errors: list[str] = []
    tasks = template["tasks"]
    backup_tasks = backup["tasks"]
    if len(tasks) != 168:
        errors.append(f"task count is {len(tasks)}")
    ids = [task["current_task_id"] for task in tasks]
    if len(ids) != len(set(ids)):
        errors.append("duplicate current_task_id values")
    if ids != [task["current_task_id"] for task in backup_tasks]:
        errors.append("task order changed")

    for task, original in zip(tasks, backup_tasks):
        if not task["selected_for_a3"]:
            errors.append(f"{task['current_task_id']}: selected_for_a3 is false")
        if task["selection_stratum"] != task["task_family"]:
            errors.append(f"{task['current_task_id']}: selection_stratum mismatch")
        history_id = task["history_task_id"]
        if history_id not in histories:
            errors.append(f"{task['current_task_id']}: unknown history {history_id}")
            continue
        if task["history_trace_id"] != f"appworld:{history_id}":
            errors.append(f"{task['current_task_id']}: invalid history_trace_id")
        expected_path = f"rendered_full/appworld/{history_id}.txt"
        if task["history_full_text_path"] != expected_path:
            errors.append(f"{task['current_task_id']}: invalid history path")

        for field in PROTECTED_TASK_FIELDS:
            if field == "role_selections":
                continue
            if task[field] != original[field]:
                errors.append(f"{task['current_task_id']}: protected field {field} changed")

        history_events = histories[history_id]["events"]
        event_order = {event["event_id"]: index for index, event in enumerate(history_events)}
        used_traces = {
            task["history_trace_id"]
            for selection in task["role_selections"].values()
            if selection["role_present"]
        }
        if used_traces != {task["history_trace_id"]}:
            errors.append(f"{task['current_task_id']}: roles do not share one history")

        for role, selection in task["role_selections"].items():
            original_selection = original["role_selections"][role]
            for field in PROTECTED_ROLE_FIELDS:
                if selection[field] != original_selection[field]:
                    errors.append(
                        f"{task['current_task_id']}:{role}: protected field {field} changed"
                    )
            a3 = selection["a3_selection"]
            if a3["status"] != "frozen":
                errors.append(f"{task['current_task_id']}:{role}: status not frozen")
            if a3["annotator_id"] != "ai_direct_selector_v1":
                errors.append(f"{task['current_task_id']}:{role}: invalid annotator")
            if selection["role_present"] is False:
                if a3["spans"] or not a3["no_relevant_evidence"]:
                    errors.append(f"{task['current_task_id']}:{role}: absent role has memory")
                continue
            if not a3["spans"]:
                errors.append(f"{task['current_task_id']}:{role}: present role has no spans")
            if len(a3["spans"]) > 3:
                errors.append(f"{task['current_task_id']}:{role}: more than three spans")
            previous_end = -1
            for span in a3["spans"]:
                start = event_order.get(span["start_event_id"])
                end = event_order.get(span["end_event_id"])
                if start is None or end is None:
                    errors.append(
                        f"{task['current_task_id']}:{role}: span event does not exist"
                    )
                    continue
                if start > end:
                    errors.append(f"{task['current_task_id']}:{role}: span starts after end")
                if start <= previous_end:
                    errors.append(
                        f"{task['current_task_id']}:{role}: spans overlap or are out of order"
                    )
                previous_end = end
                purpose = span["purpose"]
                if purpose.count(".") != 1 or not purpose.endswith("."):
                    errors.append(f"{task['current_task_id']}:{role}: purpose is not one sentence")
                if not re.fullmatch(r"[\x20-\x7E]+", purpose):
                    errors.append(f"{task['current_task_id']}:{role}: purpose is not English ASCII")
                if len(purpose.split()) > 35:
                    errors.append(f"{task['current_task_id']}:{role}: purpose exceeds 35 words")

    if errors:
        preview = "\n".join(errors[:30])
        raise RuntimeError(f"Validation failed with {len(errors)} errors:\n{preview}")


def summary(template: dict) -> dict:
    tasks = template["tasks"]
    role_counts = Counter()
    no_evidence_count = 0
    for task in tasks:
        for role, selection in task["role_selections"].items():
            a3 = selection["a3_selection"]
            if a3["spans"]:
                role_counts[role] += 1
            if a3["no_relevant_evidence"]:
                no_evidence_count += 1
    return {
        "total_tasks": len(tasks),
        "selected_tasks": sum(task["selected_for_a3"] for task in tasks),
        "unique_history_count": len({task["history_task_id"] for task in tasks}),
        "role_selection_counts": {
            "manager": role_counts["manager"],
            "analyst": role_counts["analyst"],
            "executor": role_counts["executor"],
            "verifier": role_counts["verifier"],
        },
        "no_evidence_count": no_evidence_count,
        "validation_errors": [],
    }


def main() -> None:
    selected = build()
    TEMPLATE.write_text(
        json.dumps(selected, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    result = summary(selected)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(
        json.dumps(
            {
                "output_sha256": hashlib.sha256(TEMPLATE.read_bytes()).hexdigest(),
                "output_bytes": TEMPLATE.stat().st_size,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
