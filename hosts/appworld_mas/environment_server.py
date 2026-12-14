"""Private official-environment process; never imported by the model client."""
import contextlib
import json
import sys
import traceback
from .role_access import RoleAccess


def sanitize_surrogates(value):
    if isinstance(value, str):
        return value.encode("utf-8", errors="replace").decode("utf-8")
    if isinstance(value, dict):
        return {
            key: sanitize_surrogates(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [sanitize_surrogates(item) for item in value]
    return value


def main(extension=None):
    channel = sys.stdout

    def emit(value):
        channel.write(
            json.dumps(
                sanitize_surrogates(value),
                ensure_ascii=True,
                default=str,
            )
            + "\n"
        )
        channel.flush()

    world = None
    emit({"ready": True})
    try:
        for line in sys.stdin:
            try:
                request = json.loads(line)
                with contextlib.redirect_stdout(sys.stderr):
                    operation = request["op"]
                    if operation == "reset":
                        from appworld import AppWorld, update_root
                        from importlib.metadata import version
                        if world is not None:
                            raise RuntimeError("Use a fresh process for each task")
                        update_root(request["root"])
                        world = AppWorld(task_id=request["task_id"], experiment_name=request["experiment_name"],
                            max_interactions=request["max_interactions"], random_seed=request["seed"],
                            timeout_seconds=request["code_timeout"], ground_truth_mode="minimal",
                            raise_on_failure=False)
                        supervisor = world.task.supervisor
                        access = RoleAccess(world)
                        result = {"task": world.task.instruction, "task_id": world.task_id,
                            "datetime": str(world.task.datetime),
                            "supervisor": {k: getattr(supervisor, k, None) for k in ("first_name", "last_name", "email", "phone_number")},
                            "apps": dict(world.task.app_descriptions),
                            "api_docs_bootstrap": world.task.api_docs["api_docs"],
                            "environment_version": version("appworld")}
                    elif operation == "execute":
                        if world is None:
                            raise RuntimeError("Task environment not initialized")
                        with access.cell(request.get("actor")) as denials:
                            output = world.execute(request["code"])
                        result = {"output": output, "task_completed": bool(world.task_completed()),
                                  "role_denials": denials}
                    elif operation == "evaluate":
                        if world is None:
                            raise RuntimeError("Task environment not initialized")
                        tracker = world.evaluate()
                        calls = world.parse_api_calls_log(experiment_name=world.experiment_name, task_id=world.task_id)
                        result = {"success": bool(tracker.success), "score": float(tracker.success),
                                  "scenario_id": world.task.generator_id, "api_calls": len(calls),
                                  "official_output": str(world.output_directory),
                                  "evaluation_report": tracker.report()}
                    elif operation == "close":
                        emit({"ok": True, "result": {"closed": True}})
                        break
                    elif extension is not None and operation == "evidence_probe" and world is not None:
                        result = extension(world, request)
                    else:
                        raise ValueError("Unknown environment operation")
                emit({"ok": True, "result": result})
            except Exception as exc:
                traceback.print_exc(file=sys.stderr)
                emit({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
    finally:
        if world is not None:
            with contextlib.redirect_stdout(sys.stderr):
                world.close()


if __name__ == "__main__":
    main()
