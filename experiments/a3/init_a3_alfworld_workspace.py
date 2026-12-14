#!/usr/bin/env python3
"""Create a merged A3 ALFWorld selection template from A0 role snapshots."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8", errors="replace"))


def task_family(description: str) -> str:
    text = (description or "").lower()
    if "look at" in text or "examine" in text:
        return "look_at_obj_in_light"
    if "clean" in text:
        return "pick_clean_then_place"
    if "heat" in text:
        return "pick_heat_then_place"
    if "cool" in text:
        return "pick_cool_then_place"
    if "two " in text or "some " in text:
        return "multi_object_or_pick_two"
    if "put " in text:
        return "pick_and_place"
    return "general"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--a0-snapshot-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()

    source = args.a0_snapshot_root.resolve()
    output = args.output_root.resolve()
    (output / "inputs").mkdir(parents=True, exist_ok=True)
    (output / "annotations").mkdir(parents=True, exist_ok=True)
    (output / "rendered_memory").mkdir(parents=True, exist_ok=True)
    (output / "execution").mkdir(parents=True, exist_ok=True)
    (output / "analysis").mkdir(parents=True, exist_ok=True)

    task_files = sorted((source / "per_task" / "alfworld").glob("*.json"))
    tasks = []
    catalog = []
    for path in task_files:
        task = read_json(path)
        task_id = task["task_id"]
        roles = {}
        for role in ("manager", "executor"):
            ref = task["role_snapshots"][role]
            roles[role] = {
                "role": role,
                "role_present": ref["role_present"],
                "injection_point": (
                    "manager_initial_plan"
                    if role == "manager"
                    else "role_first_call"
                ),
                "injection_index": ref["role_first_call_index"],
                "manager_plan": ref["manager_plan"],
                "current_subtask": ref["current_subtask"],
                "required_deliverable": ref["required_deliverable"],
                "current_observation_text": ref["current_observation_text"],
                "visible_observations": ref["visible_observations"],
                "dependency_candidates": ref["dependency_candidates"],
                "dependencies_source": ref["dependencies_source"],
                "first_request_path": ref["first_request_path"],
                "role_system_prompt_sha256": ref["role_system_prompt_sha256"],
                "role_prompt_template_sha256": ref[
                    "role_prompt_template_sha256"
                ],
                "visible_snapshot_sha256": ref[
                    "role_visible_context_sha256"
                ],
                "a3_selection": {
                    "spans": [],
                    "total_token_count": None,
                    "full_history_selected": None,
                    "no_relevant_evidence": None,
                    "annotator_id": "",
                    "notes": "",
                    "selection_sha256": "",
                    "status": "pending",
                },
            }
        family = task_family(task["task_description"])
        record = {
            "benchmark": "alfworld",
            "current_task_id": task_id,
            "current_task_description": task["task_description"],
            "task_family": family,
            "a0_reference_snapshot": str(path),
            "a0_success": task.get("official_success"),
            "selected_for_a3": False,
            "selection_stratum": "",
            "history_trace_id": "",
            "history_task_id": "",
            "history_full_text_path": "",
            "retrieval_method": "",
            "retrieval_rank": None,
            "retrieval_score": None,
            "role_selections": roles,
        }
        tasks.append(record)
        catalog.append(
            {
                "task_id": task_id,
                "task_family": family,
                "a0_success": task.get("official_success"),
                "task_description": " ".join(task["task_description"].split()),
                "a0_snapshot": str(path),
            }
        )

    payload = {
        "schema_version": "a3_alfworld_manual_v1",
        "created": "2026-12-10",
        "experiment": "A3 human role-specific excerpt selection",
        "benchmark": "alfworld",
        "source_a0_root": str(source),
        "task_count": len(tasks),
        "instructions": {
            "selected_for_a3": "Set true only for manual A3 tasks.",
            "history_trace_id": "Choose exactly one from history_bank.jsonl.",
            "spans": "Use complete event or contiguous event range from normalized events.",
            "rendering": "Preserve historical order and original text.",
            "freeze": "Change a3_selection.status to frozen only after validation.",
        },
        "tasks": tasks,
    }
    selection_path = output / "inputs" / "a3_alfworld_selection.json"
    selection_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    with (output / "inputs" / "a0_task_catalog.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(catalog[0]))
        writer.writeheader()
        writer.writerows(catalog)
    print(selection_path)
    print("tasks", len(tasks))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
