import argparse
import hashlib
import importlib.metadata
import json
import os
import shutil
import sys
import time
import traceback
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

from . import PROTOCOL
from .artifacts import Recorder
from .config import Config
from .comparison import compare, load_reference
from .environment import Environment
from .llm import ModelClient
from .team import Team


def select_tasks(root, split, limit, explicit_ids=None):
    source = Path(root) / "data" / "datasets" / f"{split}.txt"
    values = [line.strip() for line in source.read_text().splitlines() if line.strip()]
    if explicit_ids:
        chosen = explicit_ids.split(",")
        if len(chosen) != len(set(chosen)) or not set(chosen) <= set(values):
            raise ValueError("Task IDs must be unique and belong to the chosen official split")
        return chosen[:limit]
    if split in ("dev", "train"):
        # Deterministic smoke coverage, not selection by success or hidden solution.
        groups = set()
        chosen = []
        for task_id in values:
            scenario = task_id.rsplit("_", 1)[0]
            if scenario not in groups:
                groups.add(scenario)
                chosen.append(task_id)
        return chosen[:limit]
    return values[:limit]


def summary(rows, task_ids):
    scored = [row for row in rows if row.get("status") == "complete"]
    groups = defaultdict(list)
    for row in scored:
        groups[row["scenario_id"]].append(row["success"])
    complete_groups = [v for v in groups.values() if len(v) == 3]
    return {"protocol": PROTOCOL, "planned": len(task_ids), "scored": len(scored),
        "errors": len(rows) - len(scored), "successes": sum(r["success"] for r in scored),
        "success_rate": sum(r["success"] for r in scored) / len(scored) if scored else None,
        "sgc": sum(all(g) for g in complete_groups) / len(complete_groups) if complete_groups else None,
        "complete_scenarios_for_sgc": len(complete_groups),
        "execution_tokens": sum(r["usage"]["total_tokens"] for r in scored), "memory_tokens": 0,
        "cost_complete": all(r.get("cost_complete", True) for r in scored),
        "llm_calls": sum(r["llm_calls"] for r in scored), "code_runs": sum(r["code_runs"] for r in scored),
        "protocol_errors": sum(r["protocol_errors"] for r in scored), "updated": time.time()}


def partition_tasks(task_ids, index, count):
    if count < 1 or not 0 <= index < count or count > len(task_ids):
        raise ValueError("Invalid shard index/count")
    return task_ids[len(task_ids) * index // count:len(task_ids) * (index + 1) // count]


def carry_completed(source, recorder, config, split, task_ids, hashes, repair_manifest=None):
    """Carry committed results only when execution semantics and settings match."""
    source = Path(source).resolve()
    previous = json.loads((source / "config.json").read_text())
    a, b = dict(previous["config"]), config.to_dict()
    # Endpoint changes do not change model weights/settings; both endpoints are
    # explicitly deployed from the same snapshot by the parallel launcher.
    a.pop("base_url"); b.pop("base_url")
    if a != b or previous["split"] != split or previous["protocol"] != PROTOCOL:
        raise ValueError("Cannot carry results from a different execution configuration")
    behavior = ("__init__.py", "config.py", "protocol.py", "prompts.py", "llm.py", "team.py", "handoff.py",
                "environment.py", "environment_server.py", "role_access.py", "artifacts.py")
    repaired = None
    if any(previous["source_sha256"].get(name) != hashes[name] for name in behavior):
        from .repair import verify_repair
        repaired = verify_repair(source, previous, hashes, repair_manifest)
    predictions = source / "predictions.jsonl"
    rows = [json.loads(line) for line in predictions.read_text().splitlines() if line.strip()]
    if len({row["task_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate committed tasks in carry source")
    selected = [row for row in rows if row.get("status") == "complete" and row["task_id"] in task_ids]
    for row in selected:
        task_id = row["task_id"]
        old_folder = source / "tasks" / task_id
        if json.loads((old_folder / "result.json").read_text()) != row:
            raise ValueError("Committed prediction does not match its task artifact")
        shutil.copytree(old_folder, recorder.directory / "tasks" / task_id)
    recorder.save("carried_results.json", {"source": str(source), "task_ids": [r["task_id"] for r in selected],
                                           "verified_execution_modules": list(behavior), "runtime_repair": repaired})
    return selected


def main():
    parser = argparse.ArgumentParser(description="Independent MAS-Prompt-style four-agent AppWorld development runner")
    parser.add_argument("--split", choices=("train", "dev", "test_normal", "test_challenge"), default="dev")
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument("--task-ids", help="Comma-separated IDs from the chosen official split")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-url", default=Config.base_url)
    parser.add_argument("--seed", type=int, default=Config.seed)
    parser.add_argument("--temperature", type=float, default=Config.temperature)
    parser.add_argument("--reference-run", type=Path, help="Historical 56-task run for exact manifest/config checks and paired comparison")
    parser.add_argument("--execution-manifest", type=Path,
                        help="Use the same verified execution config and task order as a GM run")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--carry-from", type=Path, help="Preserve already committed tasks with identical execution code/settings")
    parser.add_argument("--repair-manifest", type=Path, help="Explicit validated runtime-error repair provenance; never changes model settings")
    parser.add_argument("--final-review", action="store_true", help="Require a final Verifier report before Manager submission")
    parser.add_argument("--shared-final-review-context", action="store_true", help="Diagnostic control: expose the full conversation to final Verifier")
    parser.add_argument("--max-code-runs", type=int, default=Config.max_code_runs)
    parser.add_argument("--max-llm-calls", type=int, default=Config.max_llm_calls)
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("limit must be positive")
    # Refuse overwrites/resumes: each smoke version is a separate source-fingerprinted run.
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Output directory is not empty; choose a fresh run directory")
    config = replace(Config(), base_url=args.base_url, seed=args.seed, temperature=args.temperature,
                     require_final_review=args.final_review,
                     independent_final_review=not args.shared_final_review_context,
                     max_code_runs=args.max_code_runs, max_llm_calls=args.max_llm_calls)
    execution_manifest = None
    if args.execution_manifest:
        from .gmemory_run import matched_config
        config, execution_manifest = matched_config(args.execution_manifest, args.base_url)
    all_task_ids = select_tasks(config.appworld_root, args.split, args.limit, args.task_ids)
    if execution_manifest and (execution_manifest["split"] != args.split
                               or execution_manifest["task_ids"] != all_task_ids):
        raise ValueError("Execution manifest split/task order differs from requested experiment")
    if not all_task_ids:
        parser.error("No tasks selected")
    reference = load_reference(args.reference_run, config, args.split, all_task_ids) if args.reference_run else None
    task_ids = partition_tasks(all_task_ids, args.shard_index, args.shard_count)
    recorder = Recorder(args.output)
    package = Path(__file__).parent
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(package.glob("*.py"))}
    recorder.save("config.json", {"protocol": PROTOCOL, "config": config.to_dict(), "split": args.split,
        "task_ids": task_ids, "all_task_ids": all_task_ids, "shard_index": args.shard_index,
        "shard_count": args.shard_count, "source_sha256": hashes, "started": time.time(), "runner_pid": os.getpid(),
        "runtime": {"python": sys.version,
                    **{name: importlib.metadata.version(name) for name in ("langgraph", "httpx", "transformers")}}})
    recorder.save("source_snapshot.json", {p.name: p.read_text() for p in sorted(package.glob("*.py"))})
    rows = carry_completed(args.carry_from, recorder, config, args.split, task_ids, hashes,
                           args.repair_manifest) if args.carry_from else []
    completed = {row["task_id"] for row in rows}
    if rows:
        with (args.output / "predictions.jsonl").open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    recorder.save("summary.json", summary(rows, task_ids))
    if reference is not None:
        recorder.save("reference.json", reference)
        recorder.save("comparison.json", compare(rows, reference))
    for index, task_id in enumerate(task_ids, 1):
        if task_id in completed:
            print(f"[{index}/{len(task_ids)}] preserved {task_id}; no model/environment replay", flush=True)
            continue
        task_recorder = Recorder(args.output / "tasks" / task_id)
        environment = model = team = None
        try:
            print(f"[{index}/{len(task_ids)}] starting {task_id}", flush=True)
            environment = Environment(config, task_recorder.directory)
            public_task = environment.reset(task_id)
            task_recorder.save("public_task.json", public_task)
            model = ModelClient(config, task_recorder)
            team = Team(config, model, environment, public_task, task_recorder)
            row = team.run()
        except Exception as exc:
            task_recorder.event("infrastructure_failure", error=f"{type(exc).__name__}: {exc}")
            task_recorder.save("failure.json", {"error": str(exc), "traceback": traceback.format_exc()})
            row = {"task_id": task_id, "status": "error", "error": f"{type(exc).__name__}: {exc}",
                   "success": None, "score": None}
            if team is not None:
                task_recorder.save("messages_at_failure.json", team.messages)
            task_recorder.save("result.json", row)
        finally:
            if model is not None:
                model.close()
            if environment is not None:
                environment.close()
        rows.append(row)
        with (args.output / "predictions.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        recorder.save("summary.json", summary(rows, task_ids))
        if reference is not None:
            recorder.save("comparison.json", compare(rows, reference))
        print(json.dumps(row, ensure_ascii=False), flush=True)
        if row["status"] in ("error", "protocol_invalid"):
            # An integration defect is not a model failure or a completed experiment.
            raise SystemExit("Stopped on infrastructure failure; fix before continuing")


if __name__ == "__main__":
    main()
