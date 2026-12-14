"""Sequential, checkpointed G-Memory evaluation with the unchanged AppWorld Team."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import time
import traceback
from dataclasses import replace

from .artifacts import Recorder
from .config import Config
from .gmemory_bridge import (
    GMemorySession,
    GMEMORY_ROOT,
    INTEGRATION_ROOT,
    MEMORY_SETTINGS,
    MemoryModel,
    prepare_dependencies,
)


def matched_config(manifest_path, base_url):
    """Reuse execution settings, not the other method's memory or outcomes."""
    manifest = json.loads(Path(manifest_path).read_text())
    package = Path(__file__).parent
    behavior = ("__init__.py", "config.py", "protocol.py", "prompts.py", "llm.py",
                "team.py", "handoff.py", "environment.py", "environment_server.py", "role_access.py", "artifacts.py")
    for name in behavior:
        path = package / name
        key = "AppWorldMAS/appworld_mas/" + name
        if manifest["source_sha256"].get(key) != hashlib.sha256(path.read_bytes()).hexdigest():
            raise ValueError(f"Execution source differs from reference: {name}")
    return replace(Config(**manifest["config"]), base_url=base_url), manifest


def materialize(root, rows, task_ids, state, method="gmemory"):
    from .run import summary
    result = summary(rows, task_ids)
    result.update(method=method, state=state,
        memory_tokens=sum(row["memory_usage"]["total_tokens"] for row in rows),
        memory_calls=sum(row["memory_usage"]["calls"] for row in rows),
        total_tokens=sum(row["usage"]["total_tokens"] + row["memory_usage"]["total_tokens"] for row in rows))
    recorder = Recorder(root)
    recorder.save("summary.json", result)
    temporary = root / "predictions.jsonl.tmp"
    temporary.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    temporary.replace(root / "predictions.jsonl")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-url", default=Config.base_url)
    parser.add_argument("--split", choices=("dev", "test_normal"), default="test_normal")
    parser.add_argument("--limit", type=int, default=168)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--execution-manifest", type=Path,
                        help="Reuse a verified OnlineMemory execution config and exact task order")
    parser.add_argument("--official-prefix", action="store_true", help="Use the literal dataset prefix, retaining repeat scenarios on dev")
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("limit must be positive")
    config = replace(Config(), base_url=args.base_url, temperature=0.0,
                     max_llm_calls=120, max_code_runs=50, require_final_review=False)
    reference = None
    if args.execution_manifest:
        config, reference = matched_config(args.execution_manifest, args.base_url)
    prepare_dependencies(config.base_url)  # Native libraries load before LangGraph.
    from . import PROTOCOL
    from .run import select_tasks
    from .team import Team
    from .environment import Environment
    from .llm import ModelClient
    from gmemory_integration.travelplanner_memory import snapshot_memory
    import numpy as np
    random.seed(config.seed)
    np.random.seed(config.seed)
    task_ids = select_tasks(config.appworld_root, args.split, args.limit)
    if args.official_prefix:
        task_ids = (Path(config.appworld_root)/"data"/"datasets"/(args.split+".txt")).read_text().split()[:args.limit]
    if reference and (reference["split"] != args.split or reference["task_ids"] != task_ids):
        raise ValueError("Reference split/task order differs from requested experiment")
    root = args.output.resolve()
    package = Path(__file__).parent
    dependencies = list(package.glob("*.py"))
    dependencies += list(INTEGRATION_ROOT.glob("gmemory_integration/**/*.py"))
    dependencies += list((GMEMORY_ROOT / "mas").rglob("*.py"))
    hashes = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(dependencies)}
    method = "gmemory"
    identity = {"method": method, "protocol": PROTOCOL, "config": config.to_dict(),
                "split": args.split, "task_ids": task_ids, "memory": MEMORY_SETTINGS,
                "source_sha256": hashes}
    if args.resume:
        previous = json.loads((root / "config.json").read_text())
        if any(previous[key] != value for key, value in identity.items() if key != "source_sha256"):
            raise ValueError("Resume settings/source differ; refusing mixed memory")
        if previous["source_sha256"] != hashes:
            raise ValueError("Source changed since the previous memory checkpoint")
    elif root.exists() and any(root.iterdir()):
        raise ValueError("Output must be fresh; use --resume only with identical configuration")
    recorder = Recorder(root)
    with (root / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        recorder.save("config.json", {**identity, "runner_pid": os.getpid(), "started": time.time(),
                                      "runtime_repair": None})
        recorder.save("source_snapshot.json", {str(path): path.read_text() for path in dependencies})
        commits = []
        for index, path in enumerate(sorted((root / "commits").glob("*.json"))):
            item = json.loads(path.read_text())
            if path.name != f"{index + 1:06d}.json" or item["row"]["task_id"] != task_ids[index]:
                raise ValueError("Memory checkpoint is not an exact manifest prefix")
            commits.append(item)
        rows = [item["row"] for item in commits]
        materialize(root, rows, task_ids, "running", method)
        if len(rows) == len(task_ids):
            materialize(root, rows, task_ids, "complete", method)
            return
        if commits:
            rng = commits[-1]["random_state"]
            random.setstate((rng["python"][0], tuple(rng["python"][1]), rng["python"][2]))
            state = rng["numpy"]
            np.random.set_state((state[0], np.asarray(state[1], dtype="uint32"), state[2], state[3], state[4]))
        runtime = root / f"runtime_memory_{len(list(root.glob('runtime_memory_*'))) + 1:03d}"
        if commits:
            shutil.copytree(commits[-1]["memory_snapshot"], runtime)
        session = None
        try:
            session = GMemorySession(config, runtime, root)
            for index in range(len(rows), len(task_ids)):
                task_id = task_ids[index]
                container = root / "tasks" / task_id
                attempt = len(list(container.glob("attempt_*"))) + 1
                task = Recorder(container / f"attempt_{attempt:03d}")
                recorder.save("current.json", {"task_id": task_id, "index": index + 1,
                    "phase": "initializing", "directory": str(task.directory), "updated": time.time()})
                environment = model = None
                try:
                    environment = Environment(config, task.directory)
                    public_task = environment.reset(task_id)
                    task.save("public_task.json", public_task)
                    recorder.save("current.json", {"task_id": task_id, "index": index + 1,
                        "phase": "memory_retrieval", "directory": str(task.directory), "updated": time.time()})
                    blocks = session.retrieve(public_task["task"], task, index)
                    model = MemoryModel(ModelClient(config, task), blocks)
                    team_args = (config, model, environment, public_task, task)
                    team = Team(*team_args)
                    recorder.save("current.json", {"task_id": task_id, "index": index + 1,
                        "phase": "execution", "directory": str(task.directory), "updated": time.time()})
                    row = team.run()
                    if row["status"] != "complete":
                        raise RuntimeError("Invalid execution protocol must not be learned as model failure")
                finally:
                    if model is not None:
                        model.close()
                    if environment is not None:
                        environment.close()
                recorder.save("current.json", {"task_id": task_id, "index": index + 1,
                    "phase": "memory_update", "directory": str(task.directory), "updated": time.time()})
                memory_usage = session.commit(public_task["task"], row["success"], task, index)
                checkpoint = task.directory / "memory_snapshot"
                snapshot_memory(runtime, checkpoint)
                row.update(memory_usage=memory_usage, memory_tokens=memory_usage["total_tokens"],
                           memory_size=session.backend.size, artifact_directory=str(task.directory))
                task.save("result.json", row)
                state = np.random.get_state()
                record = {"row": row, "memory_snapshot": str(checkpoint), "random_state": {
                    "python": list(random.getstate()), "numpy": [state[0], state[1].tolist(), *state[2:]]}}
                recorder.save(f"commits/{index + 1:06d}.json", record)
                rows.append(row)
                materialize(root, rows, task_ids, "running", method)
                print(f"G-Memory {index + 1}/{len(task_ids)} {task_id} success={row['success']} "
                      f"E={row['usage']['total_tokens']} M={memory_usage['total_tokens']}", flush=True)
            materialize(root, rows, task_ids, "complete", method)
            recorder.save("finished.json", {"all_scored": True, "time": time.time()})
        except BaseException as exc:
            recorder.save("failure.json", {"type": type(exc).__name__, "error": str(exc),
                "traceback": traceback.format_exc(), "time": time.time(),
                "committed_prefix": len(rows), "action": "Preserved; resume restores only the last committed memory"})
            materialize(root, rows, task_ids, "attention", method)
            raise
        finally:
            if session is not None:
                session.close()


if __name__ == "__main__":
    main()
