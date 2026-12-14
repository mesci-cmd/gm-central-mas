#!/usr/bin/env python3
"""Create a blank A3 AppWorld test-by-role selection template."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


ROLES = ("manager", "analyst", "executor", "verifier")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8", errors="replace"))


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

    task_paths = {
        path.stem: path
        for path in (source / "per_task" / "appworld").glob("*.json")
    }
    index_path = source / "task_snapshot_index.jsonl"
    if index_path.exists():
        ordered_ids = [
            json.loads(line)["task_id"]
            for line in index_path.read_text(
                encoding="utf-8", errors="replace"
            ).splitlines()
            if line.strip()
        ]
    else:
        ordered_ids = sorted(task_paths)
    task_files = [task_paths[task_id] for task_id in ordered_ids]
    tasks = []
    catalog = []
    for path in task_files:
        task = read_json(path)
        task_id = task["task_id"]
        roles = {}
        for role in ROLES:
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
        family = task_id.rsplit("_", 1)[0]
        record = {
            "benchmark": "appworld",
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
        "schema_version": "a3_appworld_manual_blank_v1",
        "created": "2026-12-13",
        "experiment": "A3 role-personalized historical excerpt selection",
        "benchmark": "appworld",
        "selection_source": {
            "template": "blank_a3_selection",
            "scope": "all 168 AppWorld A0 test tasks",
            "history_constraint": "bind one successful H0 history before annotation",
            "status": "pending",
        },
        "source_a0_root": str(source),
        "task_count": len(tasks),
        "instructions": {
            "selected_for_a3": "Set true only for tasks admitted to A3.",
            "history_trace_id": "Choose one H0 successful history and use it for all roles of the task.",
            "spans": "Use complete normalized events or contiguous event ranges.",
            "rendering": "Preserve original order and raw text.",
            "empty_allowed": "Use no_relevant_evidence=true when justified.",
            "freeze": "Set a3_selection.status=frozen only after selection is final.",
        },
        "tasks": tasks,
    }
    selection_path = output / "inputs" / "a3_appworld_selection_blank_template.json"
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
    print("role_records", len(tasks) * len(ROLES))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
