#!/usr/bin/env python3
"""Run no-memory A0 on official AppWorld/ALFWorld test splits."""

from __future__ import annotations

import argparse
import json
import os
import time
import traceback
from collections import Counter
from dataclasses import asdict
from pathlib import Path


APPWORLD_ROOT = (
    Path(os.environ["APPWORLD_ROOT"]).resolve()
    if os.environ.get("APPWORLD_ROOT")
    else None
)
ALFWORLD_CONFIG = (
    Path(os.environ["ALFWORLD_CONFIG"]).resolve()
    if os.environ.get("ALFWORLD_CONFIG")
    else None
)
METHOD = "A0_no_memory"


def load_completed(output: Path, task_ids: list[str]) -> list[dict]:
    path = output / "predictions.jsonl"
    if not path.exists():
        return []
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    for index, row in enumerate(rows):
        if row["task_id"] != task_ids[index]:
            raise ValueError("Checkpoint is not an exact task-order prefix")
        if row.get("status") != "complete":
            raise ValueError("Only fully completed task records may be resumed")
    return rows


def write_materialized(
    output: Path,
    rows: list[dict],
    task_ids: list[str],
    state: str,
) -> dict:
    complete = [row for row in rows if row.get("status") == "complete"]
    summary = {
        "method": METHOD,
        "state": state,
        "planned": len(task_ids),
        "scored": len(complete),
        "errors": len(rows) - len(complete),
        "successes": sum(bool(row.get("success")) for row in complete),
        "success_rate": (
            sum(bool(row.get("success")) for row in complete) / len(complete)
            if complete
            else None
        ),
        "llm_calls": sum(int(row.get("llm_calls", 0) or 0) for row in complete),
        "environment_steps": sum(
            int(row.get("environment_steps", row.get("code_runs", 0)) or 0)
            for row in complete
        ),
        "elapsed_s": round(
            sum(float(row.get("seconds", 0) or 0) for row in complete), 3
        ),
        "cross_task_memory_enabled": False,
        "updated": time.time(),
    }
    temporary = output / "summary.json.tmp"
    temporary.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(output / "summary.json")
    temporary = output / "predictions.jsonl.tmp"
    temporary.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    temporary.replace(output / "predictions.jsonl")
    return summary


def completed_attempt(output: Path, task_id: str) -> Path:
    container = output / "tasks" / task_id
    for path in sorted(container.glob("attempt_*")):
        if path.is_dir() and (path / "result.json").exists():
            return path
    raise FileNotFoundError(f"completed attempt not found for {task_id}")


def next_attempt(output: Path, task_id: str) -> Path:
    container = output / "tasks" / task_id
    numbers = []
    if container.exists():
        for path in container.glob("attempt_*"):
            suffix = path.name.removeprefix("attempt_")
            if path.is_dir() and suffix.isdigit():
                numbers.append(int(suffix))
    return container / f"attempt_{max(numbers, default=0) + 1:03d}"


def make_trajectory(task_dir: Path, row: dict, benchmark: str) -> dict:
    public_task_path = task_dir / "public_task.json"
    events_path = task_dir / "events.jsonl"
    public_task = (
        json.loads(public_task_path.read_text(encoding="utf-8"))
        if public_task_path.exists()
        else {}
    )
    events = []
    invalid_events = 0
    if events_path.exists():
        for line in events_path.read_text(
            encoding="utf-8", errors="replace"
        ).splitlines():
            if not line.strip():
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                invalid_events += 1
    trajectory = {
        "task_id": row["task_id"],
        "benchmark": benchmark,
        "success": row.get("success"),
        "official_success": row.get("official_success"),
        "official_score": row.get("official_score"),
        "status": row.get("status"),
        "public_task": public_task,
        "events": events,
        "final": row.get("final"),
        "usage": row.get("usage"),
        "role_calls": row.get("role_calls"),
        "llm_calls": row.get("llm_calls"),
        "environment_steps": row.get(
            "environment_steps", row.get("code_runs")
        ),
        "delegations": sum(event.get("event") == "delegation" for event in events),
        "event_counts": dict(Counter(event.get("event") for event in events)),
        "invalid_event_lines_skipped": invalid_events,
        "requests": len(list((task_dir / "requests").glob("*.json")))
        if (task_dir / "requests").exists()
        else 0,
        "responses": len(list((task_dir / "responses").glob("*.json")))
        if (task_dir / "responses").exists()
        else 0,
        "artifact_directory": str(task_dir),
        "source": "public messages, role events, tool calls and environment feedback only",
    }
    path = task_dir / "trajectory.json"
    path.write_text(
        json.dumps(trajectory, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return {
        "task_id": row["task_id"],
        "success": row.get("success"),
        "official_success": row.get("official_success"),
        "status": row.get("status"),
        "events": len(events),
        "delegations": trajectory["delegations"],
        "requests": trajectory["requests"],
        "responses": trajectory["responses"],
        "trajectory": str(path),
        "artifact_directory": str(task_dir),
    }


def finalize(
    output: Path,
    rows: list[dict],
    task_ids: list[str],
    index_rows: list[dict],
    benchmark: str,
) -> dict:
    summary = write_materialized(output, rows, task_ids, "complete")
    recorder = __import__(
        "appworld_mas.artifacts", fromlist=["Recorder"]
    ).Recorder(output)
    recorder.save("trajectory_index.json", index_rows)
    recorder.save(
        "a0_audit.json",
        {
            "method": METHOD,
            "benchmark": benchmark,
            "cross_task_memory_enabled": False,
            "memory_files": [],
            "trajectory_count": len(index_rows),
            "all_tasks_have_trajectory": all(
                Path(item["trajectory"]).exists() for item in index_rows
            ),
            "task_ids_exact_prefix": [
                row["task_id"] for row in rows
            ]
            == task_ids[: len(rows)],
        },
    )
    recorder.save(
        "finished.json",
        {
            "all_scored": len(rows) == len(task_ids),
            "errors": len(rows)
            - sum(row.get("status") == "complete" for row in rows),
            "time": time.time(),
        },
    )
    return summary


def run_appworld(output: Path, limit: int, resume: bool) -> dict:
    from appworld import load_task_ids

    if APPWORLD_ROOT is not None:
        os.environ["APPWORLD_ROOT"] = str(APPWORLD_ROOT)
    from appworld_mas.artifacts import Recorder
    from appworld_mas.config import Config
    from appworld_mas.environment import Environment
    from appworld_mas.llm import ModelClient
    from appworld_mas.team import Team

    config = Config()
    task_ids = load_task_ids("test_normal")
    if limit:
        task_ids = task_ids[:limit]
    output.mkdir(parents=True, exist_ok=True)
    if output.exists() and any(output.iterdir()) and not resume:
        raise ValueError("Output is non-empty; use --resume with identical settings")
    rows = load_completed(output, task_ids) if resume else []
    completed = {row["task_id"] for row in rows}
    recorder = Recorder(output)
    recorder.save(
        "config.json",
        {
            "method": METHOD,
            "benchmark": "appworld",
            "split": "test_normal",
            "task_ids": task_ids,
            "config": asdict(config),
            "roles": ["manager", "analyst", "executor", "verifier"],
            "cross_task_memory_enabled": False,
            "started": time.time(),
            "runner": str(Path(__file__).resolve()),
        },
    )
    write_materialized(output, rows, task_ids, "running")
    index_rows = []
    for index, task_id in enumerate(task_ids, 1):
        if task_id in completed:
            task_dir = completed_attempt(output, task_id)
            result = json.loads((task_dir / "result.json").read_text())
            index_rows.append(make_trajectory(task_dir, result, "appworld"))
            continue
        task_dir = next_attempt(output, task_id)
        task_recorder = Recorder(task_dir)
        environment = model = None
        try:
            print(f"APPWORLD_A0 {index}/{len(task_ids)} start {task_id}", flush=True)
            environment = Environment(config, task_dir)
            public_task = environment.reset(task_id)
            task_recorder.save("public_task.json", public_task)
            model = ModelClient(config, task_recorder)
            team = Team(config, model, environment, public_task, task_recorder)
            row = team.run()
            row["task_description"] = public_task["task"]
        except BaseException as exc:
            task_recorder.save(
                "failure.json",
                {
                    "type": type(exc).__name__,
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                },
            )
            row = {
                "task_id": task_id,
                "status": "error",
                "success": None,
                "score": None,
                "error": f"{type(exc).__name__}: {exc}",
                "seconds": 0.0,
            }
        finally:
            if model is not None:
                model.close()
            if environment is not None:
                environment.close()
        task_recorder.save("result.json", row)
        rows.append(row)
        index_rows.append(make_trajectory(task_dir, row, "appworld"))
        write_materialized(output, rows, task_ids, "running")
        Recorder(output).save("trajectory_index.json", index_rows)
        print(
            f"APPWORLD_A0 {index}/{len(task_ids)} complete "
            f"success={row.get('success')} status={row.get('status')}",
            flush=True,
        )
    return finalize(output, rows, task_ids, index_rows, "appworld")


def run_alfworld(output: Path, limit: int, resume: bool) -> dict:
    from appworld_mas.artifacts import Recorder
    from legomem_port.run import (
        ALFWorldSuite,
        PromptedTeam,
        _build_config,
    )

    config = _build_config()
    if ALFWORLD_CONFIG is None:
        raise RuntimeError("Set ALFWORLD_CONFIG to the upstream base_config.yaml")
    suite = ALFWorldSuite(config_path=str(ALFWORLD_CONFIG), max_steps=30)
    cases = suite.cases()
    if limit:
        cases = cases[:limit]
    task_ids = [case["id"] for case in cases]
    output.mkdir(parents=True, exist_ok=True)
    if output.exists() and any(output.iterdir()) and not resume:
        raise ValueError("Output is non-empty; use --resume with identical settings")
    rows = load_completed(output, task_ids) if resume else []
    completed = {row["task_id"] for row in rows}
    recorder = Recorder(output)
    recorder.save(
        "config.json",
        {
            "method": METHOD,
            "benchmark": "alfworld",
            "split": "valid_unseen_134",
            "task_ids": task_ids,
            "config": asdict(config),
            "roles": ["manager", "executor"],
            "cross_task_memory_enabled": False,
            "started": time.time(),
            "runner": str(Path(__file__).resolve()),
        },
    )
    write_materialized(output, rows, task_ids, "running")
    index_rows = []
    for index, case in enumerate(cases, 1):
        task_id = case["id"]
        if task_id in completed:
            task_dir = completed_attempt(output, task_id)
            result = json.loads((task_dir / "result.json").read_text())
            index_rows.append(make_trajectory(task_dir, result, "alfworld"))
            continue
        task_dir = next_attempt(output, task_id)
        task_recorder = Recorder(task_dir)
        task = model = None
        try:
            print(f"ALFWORLD_A0 {index}/{len(cases)} start {task_id}", flush=True)
            task = suite.open(case)
            public_task = task.reset()
            task_recorder.save("public_task.json", public_task)
            model = __import__(
                "appworld_mas.llm", fromlist=["ModelClient"]
            ).ModelClient(config, task_recorder)
            team = PromptedTeam(
                benchmark="alfworld",
                config=config,
                model=model,
                env=task,
                public_task=public_task,
                recorder=task_recorder,
                workers=("executor",),
            )
            row = team.run()
            row["task_description"] = public_task["task"]
        except BaseException as exc:
            task_recorder.save(
                "failure.json",
                {
                    "type": type(exc).__name__,
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                },
            )
            row = {
                "task_id": task_id,
                "status": "error",
                "success": None,
                "score": None,
                "error": f"{type(exc).__name__}: {exc}",
                "seconds": 0.0,
            }
        finally:
            if model is not None:
                model.close()
            if task is not None:
                task.close()
        task_recorder.save("result.json", row)
        rows.append(row)
        index_rows.append(make_trajectory(task_dir, row, "alfworld"))
        write_materialized(output, rows, task_ids, "running")
        Recorder(output).save("trajectory_index.json", index_rows)
        print(
            f"ALFWORLD_A0 {index}/{len(cases)} complete "
            f"success={row.get('success')} status={row.get('status')}",
            flush=True,
        )
    return finalize(output, rows, task_ids, index_rows, "alfworld")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", choices=("appworld", "alfworld"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    if args.benchmark == "appworld":
        summary = run_appworld(output, args.limit, args.resume)
    else:
        summary = run_alfworld(output, args.limit, args.resume)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["errors"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
