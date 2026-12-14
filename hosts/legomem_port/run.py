#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path
from typing import Any, Iterable

from appworld_mas.artifacts import Recorder, event_json_text
from appworld_mas.config import Config
from appworld_mas.llm import ModelClient
from sequential_mas.environments import ALFWorldSuite, ALFWorldTask
from sequential_mas.team import Team

from legomem_port.memory import (
    LegacyMemoryBank,
    MemoryAwareModel,
    MemorySession,
    curate_trajectory,
)
from legomem_port.office_env import OfficeBenchTask, split_cases


ALF_CONFIG = Path(
    os.environ.get(
        "ALFWORLD_CONFIG",
        "benchmarks/upstream/alfworld/configs/base_config.yaml",
    )
).resolve()
ALF_TRAIN_ROOT = Path(
    os.environ.get(
        "ALFWORLD_TRAIN_ROOT",
        "benchmarks/data/alfworld/json_2.1.1/train",
    )
).resolve()


class PromptedTeam(Team):
    def _system(self, role):
        base = super()._system(role)
        extra = str(self.public_task.get("instructions") or "").strip()
        return base + ("\n" + extra if extra else "")


class ALFTrainSuite:
    def __init__(self, cases):
        self.config_path = str(ALF_CONFIG)
        self.cases_list = cases

    def cases(self):
        return self.cases_list

    def open(self, case):
        return ALFWorldTask(
            suite=self,
            task_id=case["id"],
            game_file=case["game_file"],
            max_steps=30,
        )


def _trajectory_text(directory: Path, limit: int = 90000) -> str:
    path = directory / "events.jsonl"
    lines = []
    if path.exists():
        for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                event = json.loads(raw)
            except json.JSONDecodeError:
                continue
            kind = event.get("event")
            if kind == "assistant_message":
                message = event.get("message") or {}
                calls = message.get("tool_calls") or []
                tool_text = "; ".join(
                    f"{call.get('function', {}).get('name')}"
                    f"({call.get('function', {}).get('arguments')})"
                    for call in calls
                )
                lines.append(
                    f"[{event.get('role')}] {message.get('content') or ''} {tool_text}"
                )
            elif kind == "tool_result":
                lines.append(
                    f"[tool:{event.get('role')}:{event.get('name', '')}] "
                    f"{json.dumps(event.get('observation'), ensure_ascii=False, default=str)}"
                )
            elif kind in {"delegation", "worker_report"}:
                lines.append(
                    f"[{kind}:{event.get('role', '')}] "
                    f"{json.dumps(event, ensure_ascii=False, default=str)}"
                )
    return "\n".join(lines)[-limit:]


def _alf_train_cases(limit: int) -> list[dict[str, Any]]:
    if not ALF_TRAIN_ROOT.is_dir():
        raise FileNotFoundError(
            f"ALFWorld train root was not found: {ALF_TRAIN_ROOT}. "
            "Set ALFWORLD_TRAIN_ROOT."
        )
    grouped: dict[str, list[Path]] = {}
    for path in sorted(ALF_TRAIN_ROOT.rglob("game.tw-pddl")):
        family = path.relative_to(ALF_TRAIN_ROOT).parts[0]
        grouped.setdefault(family, []).append(path)
    families = list(grouped)
    random.Random(42).shuffle(families)
    chosen = []
    round_index = 0
    while len(chosen) < limit:
        progressed = False
        for family in families:
            options = grouped[family]
            if round_index < len(options):
                chosen.append(options[round_index])
                progressed = True
                if len(chosen) >= limit:
                    break
        if not progressed:
            break
        round_index += 1
    return [
        {"id": f"alfworld-train-{index:04d}", "game_file": str(path)}
        for index, path in enumerate(chosen)
    ]


def _office_instruction() -> str:
    return """OfficeBench action protocol:
- Executor must issue exactly one native act call containing a Python/JSON-style
  action object as its `action` string.
- To change application, use {'app':'system','action':'switch_app','target_app':'excel'}.
- Then use one of the listed app actions with explicit arguments, for example
  {'app':'excel','action':'read_file','file_path':'/testbed/data/score.xlsx'}.
- Files are under /testbed/data. Never invent file contents; inspect them.
- Only Manager may finish the episode. The official evaluator decides success.
"""


def _build_config() -> Config:
    return Config(
        base_url=os.environ.get(
            "MODEL_BASE_URL", "http://127.0.0.1:8001/v1"
        ),
        model=os.environ.get("MODEL_NAME", "Qwen/Qwen3.5-9B"),
        tokenizer_path=os.environ.get(
            "TOKENIZER_PATH", "Qwen/Qwen3.5-9B"
        ),
        environment_python=os.environ.get("APPWORLD_PYTHON", sys.executable),
        appworld_root="",
        seed=42,
        temperature=0.2,
        top_p=0.9,
        max_tokens=4096,
        context_tokens=65536,
        max_llm_calls=160,
        max_code_runs=80,
        max_task_seconds=2400,
        request_timeout=300,
        code_timeout=60,
        output_preview_chars=8000,
        require_final_review=False,
        independent_final_review=True,
    )


def _open_suite(benchmark: str, mode: str, limit: int):
    split_manifest = None
    if benchmark == "alfworld":
        if mode == "train":
            cases = _alf_train_cases(limit)
            return ALFTrainSuite(cases), cases
        suite = ALFWorldSuite(config_path=str(ALF_CONFIG), max_steps=30)
        cases = suite.cases()[:limit] if limit else suite.cases()
        return suite, cases
    train, test = split_cases(seed=42)
    cases = (train if mode == "train" else test)
    if limit:
        cases = cases[:limit]
    split_manifest = {
        "seed": 42,
        "train_ids": [item["id"] for item in train],
        "test_ids": [item["id"] for item in test],
    }
    return (split_manifest, cases)


def _open_task(benchmark: str, suite, case, output: Path, model_tag: str):
    if benchmark == "alfworld":
        return suite.open(case)
    return OfficeBenchTask(case, output, model_tag)


def _run_case(
    *,
    benchmark: str,
    suite,
    case,
    config,
    output: Path,
    model_tag: str,
    memory_bank: LegacyMemoryBank | None,
):
    task_root = output / "tasks" / case["id"] / "attempt_001"
    recorder = Recorder(task_root)
    task = model = wrapped = None
    session = None
    started = time.monotonic()
    try:
        task = _open_task(benchmark, suite, case, output, model_tag)
        public_task = task.reset()
        if benchmark == "officebench":
            public_task["instructions"] = _office_instruction()
        recorder.save("public_task.json", public_task)
        model = ModelClient(config, recorder)
        wrapped = model
        if memory_bank is not None:
            session = MemorySession(memory_bank)
            session.begin_task(
                public_task["task"],
                getattr(task, "current_app", None),
            )
            wrapped = MemoryAwareModel(model, session)
        workers = ("executor",)
        team = PromptedTeam(
            benchmark=benchmark,
            config=config,
            model=wrapped,
            env=task,
            public_task=public_task,
            recorder=recorder,
            workers=workers,
        )
        original_step = task.step

        def step_with_memory(action):
            result = original_step(action)
            if session is not None:
                session.update_app(getattr(task, "current_app", None))
            return result

        task.step = step_with_memory
        row = team.run()
        if benchmark == "officebench" and not getattr(task, "answer", None):
            task._finish(team.final)
        official = task.evaluate()
        row.update(
            {
                "task_description": public_task["task"],
                "success": official["success"],
                "score": official["score"],
                "official_success": official["success"],
                "official_score": official["score"],
                "official": official,
                "seconds": time.monotonic() - started,
                "benchmark": benchmark,
            }
        )
        if session is not None:
            row["legomem_audit"] = session.audit
            recorder.save("legomem_audit.json", session.audit)
        recorder.save("result.json", row)
        return row, task_root
    except Exception as exc:
        recorder.save(
            "failure.json",
            {"error": f"{type(exc).__name__}: {exc}"},
        )
        return (
            {
                "task_id": case["id"],
                "status": "error",
                "success": None,
                "score": None,
                "error": f"{type(exc).__name__}: {exc}",
                "seconds": time.monotonic() - started,
            },
            task_root,
        )
    finally:
        if wrapped is not None:
            wrapped.close()
        elif model is not None:
            model.close()
        if task is not None:
            task.close()


def _summary(rows: list[dict[str, Any]], benchmark: str, planned: int):
    complete = [row for row in rows if row.get("status") == "complete"]
    return {
        "benchmark": benchmark,
        "method": "LEGOMem-vanilla",
        "planned": planned,
        "scored": len(complete),
        "errors": len(rows) - len(complete),
        "successes": sum(bool(row.get("success")) for row in complete),
        "success_rate": (
            sum(bool(row.get("success")) for row in complete) / len(complete)
            if complete
            else None
        ),
        "model_calls": sum(int(row.get("llm_calls", 0) or 0) for row in complete),
        "environment_steps": sum(
            int(row.get("environment_steps", 0) or 0) for row in complete
        ),
        "elapsed_s": round(
            sum(float(row.get("seconds", 0.0) or 0.0) for row in complete),
            3,
        ),
    }


def train_memories(
    *,
    benchmark: str,
    output: Path,
    limit: int,
    bank_path: Path,
):
    output.mkdir(parents=True, exist_ok=True)
    suite, cases = _open_suite(benchmark, "train", limit)
    if isinstance(suite, dict):
        (output / "split_manifest.json").write_text(
            json.dumps(suite, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        from legomem_port.office_env import OfficeBenchTask

        class OfficeSuite:
            def open(self, case):
                return OfficeBenchTask(case, output / "train", "legomem_train")

        suite = OfficeSuite()
    config = _build_config()
    bank = LegacyMemoryBank(bank_path)
    rows = []
    for index, case in enumerate(cases, start=1):
        row, task_root = _run_case(
            benchmark=benchmark,
            suite=suite,
            case=case,
            config=config,
            output=output,
            model_tag="legomem_train",
            memory_bank=None,
        )
        rows.append(row)
        print(
            json.dumps(
                {
                    "phase": "train",
                    "index": index,
                    "planned": len(cases),
                    "task_id": case["id"],
                    "success": row.get("success"),
                    "status": row.get("status"),
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        if row.get("success"):
            try:
                curated = curate_trajectory(
                    benchmark=benchmark,
                    task_id=case["id"],
                    task_description=str(row.get("task_description") or case["id"]),
                    trajectory_text=_trajectory_text(task_root),
                )
                bank.add(curated)
            except Exception as exc:
                (output / "curation_failures.jsonl").open("a", encoding="utf-8").write(
                    json.dumps(
                        {"task_id": case["id"], "error": str(exc)},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        (output / "train_summary.json").write_text(
            json.dumps(_summary(rows, benchmark, len(cases)), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        (output / "train_predictions.jsonl").write_text(
            "".join(event_json_text(item) + "\n" for item in rows),
            encoding="utf-8",
        )
    return bank


def test_memories(
    *,
    benchmark: str,
    output: Path,
    limit: int,
    bank_path: Path,
):
    output.mkdir(parents=True, exist_ok=True)
    suite, cases = _open_suite(benchmark, "test", limit)
    if isinstance(suite, dict):
        (output / "split_manifest.json").write_text(
            json.dumps(suite, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        from legomem_port.office_env import OfficeBenchTask

        class OfficeSuite:
            def open(self, case):
                return OfficeBenchTask(case, output / "test", "legomem_test")

        suite = OfficeSuite()
    config = _build_config()
    bank = LegacyMemoryBank(bank_path)
    bank.validate_runtime_safe()
    rows = []
    for index, case in enumerate(cases, start=1):
        row, _ = _run_case(
            benchmark=benchmark,
            suite=suite,
            case=case,
            config=config,
            output=output,
            model_tag="legomem_test",
            memory_bank=bank,
        )
        rows.append(row)
        print(
            json.dumps(
                {
                    "phase": "test",
                    "index": index,
                    "planned": len(cases),
                    "task_id": case["id"],
                    "success": row.get("success"),
                    "status": row.get("status"),
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        (output / "summary.json").write_text(
            json.dumps(_summary(rows, benchmark, len(cases)), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        (output / "predictions.jsonl").write_text(
            "".join(event_json_text(item) + "\n" for item in rows),
            encoding="utf-8",
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", choices=("alfworld", "officebench"), required=True)
    parser.add_argument("--phase", choices=("smoke", "full"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--memory-bank", type=Path, required=True)
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--test-limit", type=int, default=0)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.benchmark == "alfworld":
        os.environ.setdefault(
            "ALFWORLD_DATA",
            os.environ.get("ALFWORLD_DATA", "benchmarks/data/alfworld"),
        )
    smoke = args.phase == "smoke"
    if smoke:
        default_train = 6 if args.benchmark == "alfworld" else 3
        train_limit = args.train_limit or default_train
        test_limit = args.test_limit or 2
    else:
        train_limit = args.train_limit or (
            134 if args.benchmark == "alfworld" else 148
        )
        test_limit = args.test_limit or 0
    if not args.memory_bank.exists():
        train_memories(
            benchmark=args.benchmark,
            output=args.output / "memory_construction",
            limit=train_limit,
            bank_path=args.memory_bank,
        )
    rows = test_memories(
        benchmark=args.benchmark,
        output=args.output / "test",
        limit=test_limit,
        bank_path=args.memory_bank,
    )
    print(json.dumps(_summary(rows, args.benchmark, len(rows)), ensure_ascii=False))
    return 0 if all(row.get("status") == "complete" for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
