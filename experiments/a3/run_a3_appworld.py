#!/usr/bin/env python3
"""Run AI-selected role-personalized memory on all AppWorld test tasks."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


class A3MemoryModel:
    def __init__(self, config, recorder, *, original_model, memory_root):
        self.base = original_model(config, recorder)
        self.recorder = recorder
        self.memory_root = Path(memory_root)
        self.task_id = recorder.directory.parent.name
        self.cache = {}

    def complete(self, role, messages, tools):
        key = (self.task_id, role)
        if key not in self.cache:
            path = self.memory_root / self.task_id / f"{role}.txt"
            if not path.exists():
                raise FileNotFoundError(f"A3 role memory missing: {path}")
            text = path.read_text(encoding="utf-8")
            self.cache[key] = (path, text)
        path, text = self.cache[key]
        self.recorder.event(
            "a3_memory_injected",
            role=role,
            task_id=self.task_id,
            memory_path=str(path),
            memory_sha256=sha256_text(text),
            token_chars=len(text),
            empty=not bool(text.strip()),
        )
        if not text.strip():
            return self.base.complete(role, messages, tools)
        augmented = copy.deepcopy(messages)
        for message in augmented:
            if message.get("role") == "system":
                message["content"] = (
                    (message.get("content") or "") + "\n\n" + text
                )
                break
        else:
            augmented.insert(0, {"role": "system", "content": text})
        return self.base.complete(role, augmented, tools)

    def close(self):
        self.base.close()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection-file", type=Path, required=True)
    parser.add_argument("--rendered-memory-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--method", default="A3_ai_personalized")
    args = parser.parse_args()

    selection = json.loads(args.selection_file.read_text(encoding="utf-8"))
    selected = [
        task["current_task_id"]
        for task in selection["tasks"]
        if task.get("selected_for_a3")
    ]
    if not selected:
        parser.error("No tasks have selected_for_a3=true")
    if args.limit:
        selected = selected[: args.limit]

    os.environ["A3_RENDERED_MEMORY_ROOT"] = str(
        args.rendered_memory_root.resolve()
    )
    import appworld_mas.llm as llm
    import appworld as appworld_package
    import experiments.a0.run_a0 as a0

    OriginalModel = llm.ModelClient
    component = A3MemoryModel

    def memory_model_factory(config, recorder):
        return component(
            config,
            recorder,
            original_model=OriginalModel,
            memory_root=args.rendered_memory_root,
        )

    llm.ModelClient = memory_model_factory
    original_load_task_ids = appworld_package.load_task_ids

    def load_selected_task_ids(split):
        if split == "test_normal":
            return list(selected)
        return original_load_task_ids(split)

    appworld_package.load_task_ids = load_selected_task_ids
    a0.METHOD = args.method
    summary = a0.run_appworld(args.output.resolve(), 0, args.resume)
    result_root = args.output.resolve()
    audit = result_root / "a0_audit.json"
    if audit.exists():
        audit.replace(result_root / "a3_audit.json")
    policy = "role_specific_rendered_text_injected_before_each_role_call"
    for name in ("summary.json", "config.json", "a3_audit.json"):
        path = result_root / name
        if not path.exists():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["cross_task_memory_enabled"] = True
        payload["memory_injection_policy"] = policy
        payload["memory_files"] = [
            str(args.selection_file.resolve()),
            str(args.rendered_memory_root.resolve()),
        ]
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    summary["cross_task_memory_enabled"] = True
    summary["memory_injection_policy"] = policy
    (result_root / "a3_selection_manifest.json").write_text(
        json.dumps(
            {
                "selection_file": str(args.selection_file.resolve()),
                "rendered_memory_root": str(
                    args.rendered_memory_root.resolve()
                ),
                "selected_task_order": selected,
                "selected_count": len(selected),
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
