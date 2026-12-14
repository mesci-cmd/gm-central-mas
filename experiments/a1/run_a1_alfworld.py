#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class A1FullSharedMixin:
    _a1_cache = None

    def _system(self, role):
        base = super()._system(role)
        task_id = self.public_task["task_id"]
        if self._a1_cache is None:
            self._a1_cache = {}
        if task_id not in self._a1_cache:
            root = Path(os.environ["A1_HISTORY_BINDING"])
            payload = json.loads(root.read_text(encoding="utf-8"))
            task = next(
                item
                for item in payload["tasks"]
                if item["current_task_id"] == task_id
            )
            path = Path(task["full_text_path"])
            text = path.read_text(encoding="utf-8")
            if sha256_text(text) != task["full_text_sha256"]:
                raise RuntimeError(f"A1 history checksum changed: {path}")
            self._a1_cache[task_id] = (task, path, text)
        task, path, text = self._a1_cache[task_id]
        self.recorder.event(
            "a1_full_history_injected",
            role=role,
            task_id=task_id,
            history_trace_id=task["history_trace_id"],
            history_source_task_id=task["history_source_task_id"],
            memory_path=str(path),
            memory_sha256=task["full_text_sha256"],
            token_chars=len(text),
            full_history_selected=True,
            uses_role_snapshot=False,
        )
        return (
            base
            + "\n\n# A1 shared historical full trajectory\n"
            + "The following is one complete successful H0 train trajectory. "
            + "It is historical reference material, not current environment evidence.\n\n"
            + text
        )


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
    if len(current_ids) != 134 or len(set(current_ids)) != 134:
        raise ValueError("A1 binding must contain exactly 134 unique ALFWorld tasks")
    if binding.get("uses_role_snapshots") is not False:
        raise ValueError("A1 must not use role snapshots")
    for task in tasks:
        if task["history_source_split"] != "train" or not task["history_official_success"]:
            raise ValueError("A1 history must be a successful train trajectory")
        if task["history_trace_id"].startswith("alfworld:"):
            source = task["history_trace_id"].split(":", 1)[1]
            if source in current_ids:
                raise ValueError("Test-to-test history binding detected")

    os.environ["A1_HISTORY_BINDING"] = str(args.binding.resolve())
    import experiments.a0.run_a0 as a0
    import legomem_port.run as legomem_run

    expected = asdict(a0._build_config()) if hasattr(a0, "_build_config") else None
    if expected is None:
        from legomem_port.run import _build_config
        expected = asdict(_build_config())
    prior = json.loads(args.a0_config.read_text(encoding="utf-8"))["config"]
    if prior != expected:
        raise ValueError("A1 execution configuration differs from A0")

    OriginalSuite = legomem_run.ALFWorldSuite
    OriginalTeam = legomem_run.PromptedTeam
    selected_ids = set(
        current_ids[: args.limit] if args.limit else current_ids
    )

    class A1Suite(OriginalSuite):
        def cases(self):
            return [
                case
                for case in super().cases()
                if case["id"] in selected_ids
            ]

    class A1Team(A1FullSharedMixin, OriginalTeam):
        pass

    legomem_run.ALFWorldSuite = A1Suite
    legomem_run.PromptedTeam = A1Team
    a0.METHOD = "A1_full_shared"
    summary = a0.run_alfworld(args.output.resolve(), 0, args.resume)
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
                "binding": str(args.binding.resolve()),
                "a0_config": str(args.a0_config.resolve()),
                "task_count": len(tasks),
                "shared_history_by_role": {
                    "manager": True,
                    "executor": True,
                },
                "uses_role_snapshots": False,
                "selection_frozen": True,
                "config_matches_a0": True,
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
