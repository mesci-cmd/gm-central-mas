#!/usr/bin/env python3
from __future__ import annotations

import argparse
import contextvars
import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path


INJECTION_HEADER = """

# A1 shared historical full trajectory
This A1 condition adds one shared cross-task historical trajectory to every role.
This supersedes the baseline note that no cross-task memory is present. The
following is one complete successful H0 train trajectory. It is historical
reference material, not current environment evidence.

"""


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--binding", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--a0-config", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    binding = json.loads(args.binding.read_text(encoding="utf-8"))
    tasks = binding["tasks"]
    current_ids = [task["current_task_id"] for task in tasks]
    if len(current_ids) != 168 or len(set(current_ids)) != 168:
        raise ValueError(
            "A1 binding must contain exactly 168 unique AppWorld tasks"
        )
    if binding.get("uses_role_snapshots") is not False:
        raise ValueError("A1 must not use role snapshots")
    for task in tasks:
        if (
            task["history_source_split"] != "train"
            or not task["history_official_success"]
        ):
            raise ValueError(
                "A1 history must be a successful train trajectory"
            )
        source = task["history_source_task_id"]
        if source in current_ids:
            raise ValueError("Test-to-test history binding detected")
        if not task["initial_context_fits"]:
            raise ValueError("A1 binding contains a context-overflow history")

    selected_ids = set(
        current_ids[: args.limit] if args.limit else current_ids
    )
    if args.limit:
        binding["tasks"] = [
            task
            for task in tasks
            if task["current_task_id"] in selected_ids
        ]
        frozen_path = args.output.parent / "smoke_binding.json"
        frozen_path.parent.mkdir(parents=True, exist_ok=True)
        frozen_path.write_text(
            json.dumps(binding, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        binding_path = frozen_path.resolve()
    else:
        binding_path = args.binding.resolve()
    os.environ["A1_HISTORY_BINDING"] = str(binding_path)

    import experiments.a0.run_a0 as a0
    import appworld_mas.team as team_module
    from appworld_mas.config import Config

    prior = json.loads(args.a0_config.read_text(encoding="utf-8"))["config"]
    if prior != asdict(Config()):
        raise ValueError("A1 execution configuration differs from A0")

    task_bindings = {
        task["current_task_id"]: task for task in tasks
    }
    history_cache = {}
    active_history = contextvars.ContextVar(
        "a1_active_appworld_history",
        default=None,
    )
    original_system_prompt = team_module.system_prompt
    OriginalTeam = team_module.Team

    def a1_system_prompt(role):
        base = original_system_prompt(role)
        item = active_history.get()
        if item is None:
            raise RuntimeError("A1 history was not activated for role prompt")
        return base + INJECTION_HEADER + item["text"]

    class A1Team(OriginalTeam):
        def _turn(self, role):
            task_id = self.public_task["task_id"]
            item = task_bindings[task_id]
            if task_id not in history_cache:
                path = Path(item["full_text_path"])
                text = path.read_text(encoding="utf-8")
                if sha256_text(text) != item["full_text_sha256"]:
                    raise RuntimeError(
                        f"A1 history checksum changed: {path}"
                    )
                history_cache[task_id] = {
                    "path": path,
                    "text": text,
                }
            cached = history_cache[task_id]
            self.recorder.event(
                "a1_full_history_injected",
                role=role,
                task_id=task_id,
                history_trace_id=item["history_trace_id"],
                history_source_task_id=item["history_source_task_id"],
                memory_path=str(cached["path"]),
                memory_sha256=item["full_text_sha256"],
                token_chars=len(cached["text"]),
                full_history_selected=True,
                uses_role_snapshot=False,
            )
            token = active_history.set(cached)
            try:
                return super()._turn(role)
            finally:
                active_history.reset(token)

    team_module.system_prompt = a1_system_prompt
    team_module.Team = A1Team
    a0.METHOD = "A1_full_shared"

    summary = a0.run_appworld(
        args.output.resolve(),
        args.limit,
        args.resume,
    )
    output = args.output.resolve()
    summary.update(
        cross_task_memory_enabled=True,
        memory_mode="full_shared",
    )
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    audit = output / "a0_audit.json"
    if audit.exists():
        audit.replace(output / "a1_audit.json")
    (output / "a1_manifest.json").write_text(
        json.dumps(
            {
                "method": "A1_full_shared",
                "binding": str(binding_path),
                "a0_config": str(args.a0_config.resolve()),
                "task_count": len(selected_ids),
                "shared_history_by_role": {
                    "manager": True,
                    "analyst": True,
                    "executor": True,
                    "verifier": True,
                },
                "uses_role_snapshots": False,
                "selection_frozen": True,
                "config_matches_a0": True,
                "no_silent_truncation": True,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["errors"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
