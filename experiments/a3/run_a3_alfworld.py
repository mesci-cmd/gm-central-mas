#!/usr/bin/env python3
"""Run A3 human-personalized memory on selected ALFWorld test tasks."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


class A3PromptedTeamMixin:
    _a3_cache = None

    def _system(self, role):
        base = super()._system(role)
        task_id = self.public_task["task_id"]
        key = (task_id, role)
        if self._a3_cache is None:
            self._a3_cache = {}
        if key not in self._a3_cache:
            root = Path(os.environ["A3_RENDERED_MEMORY_ROOT"])
            path = root / task_id / f"{role}.txt"
            if not path.exists():
                raise FileNotFoundError(f"A3 role memory missing: {path}")
            text = path.read_text(encoding="utf-8")
            self._a3_cache[key] = (path, text)
        path, text = self._a3_cache[key]
        self.recorder.event(
            "a3_memory_injected",
            role=role,
            task_id=task_id,
            memory_path=str(path),
            memory_sha256=sha256_text(text),
            token_chars=len(text),
            empty=not bool(text.strip()),
        )
        if not text.strip():
            return base
        return base + "\n\n" + text


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection-file", type=Path, required=True)
    parser.add_argument("--rendered-memory-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--method",
        default="A3_ai_personalized",
        help="Method label written to config and summaries.",
    )
    args = parser.parse_args()

    selection = json.loads(args.selection_file.read_text(encoding="utf-8"))
    selected_order = [
        task["current_task_id"]
        for task in selection["tasks"]
        if task.get("selected_for_a3")
    ]
    if not selected_order:
        parser.error("No tasks have selected_for_a3=true")
    selected = set(selected_order)
    if args.limit:
        selected_order = selected_order[: args.limit]
        selected = set(selected_order)

    os.environ["A3_RENDERED_MEMORY_ROOT"] = str(args.rendered_memory_root.resolve())
    import legomem_port.run as legomem_run
    import experiments.a0.run_a0 as a0

    OriginalSuite = legomem_run.ALFWorldSuite
    OriginalTeam = legomem_run.PromptedTeam

    class SelectedSuite(OriginalSuite):
        def cases(self):
            return [case for case in super().cases() if case["id"] in selected]

    class A3PromptedTeam(A3PromptedTeamMixin, OriginalTeam):
        pass

    legomem_run.ALFWorldSuite = SelectedSuite
    legomem_run.PromptedTeam = A3PromptedTeam
    a0.METHOD = args.method
    summary = a0.run_alfworld(args.output.resolve(), 0, args.resume)
    result_root = args.output.resolve()
    audit = result_root / "a0_audit.json"
    if audit.exists():
        audit.replace(result_root / "a3_audit.json")
    memory_policy = (
        "role_specific_rendered_text_injected_before_each_role_call"
    )
    for name in ("summary.json", "config.json", "a3_audit.json"):
        path = result_root / name
        if not path.exists():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["cross_task_memory_enabled"] = True
        payload["memory_injection_policy"] = memory_policy
        payload["memory_files"] = [
            str(args.selection_file.resolve()),
            str(args.rendered_memory_root.resolve()),
        ]
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    summary["cross_task_memory_enabled"] = True
    summary["memory_injection_policy"] = memory_policy
    (result_root / "a3_selection_manifest.json").write_text(
        json.dumps(
            {
                "selection_file": str(args.selection_file.resolve()),
                "rendered_memory_root": str(args.rendered_memory_root.resolve()),
                "selected_task_order": selected_order,
                "selected_count": len(selected_order),
                "method": args.method,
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
