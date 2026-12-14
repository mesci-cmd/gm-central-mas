from __future__ import annotations

import ast
import json
import os
import random
import shutil
import subprocess
from pathlib import Path
from typing import Any


BASE = Path(os.environ.get("LEGOMEM_PORT_ROOT", Path.cwd())).resolve()
OFFICE_ROOT = BASE / "benchmarks/upstream/officebench"
OFFICE_VENV = BASE / "benchmarks/venvs/officebench/bin/python3"
OFFICE_TASKS = OFFICE_ROOT / "tasks"
OFFICE_APPS = OFFICE_ROOT / "apps"
SANDBOX_EXEC = BASE / "app/legomem_port/office_sandbox_exec.py"
EVAL_RUNNER = BASE / "app/legomem_port/office_eval_runner.py"

AVAILABLE_APPS = [
    "calendar",
    "excel",
    "ocr",
    "pdf",
    "shell",
    "word",
    "email",
    "llm",
]

AVAILABLE_ACTIONS = {
    "calendar": ["create_event", "delete_event", "list_events"],
    "excel": [
        "read_file",
        "set_cell",
        "delete_cell",
        "create_new_file",
        "convert_to_pdf",
    ],
    "ocr": ["recognize_file"],
    "pdf": ["convert_to_image", "convert_to_word", "read_file"],
    "email": ["send_email", "list_emails", "read_email"],
    "shell": ["command"],
    "word": ["convert_to_pdf", "create_new_file", "read_file", "write_to_file"],
    "llm": ["complete_text"],
}


def _natural_key(path: Path):
    task, subtask = path.parts[-3], path.stem
    return (*map(int, task.split("-")), int(subtask))


def cases() -> list[dict[str, Any]]:
    rows = []
    for path in OFFICE_TASKS.glob("*/subtasks/*.json"):
        task_id = path.parents[1].name
        subtask_id = path.stem
        config = json.loads(path.read_text(encoding="utf-8"))
        rows.append(
            {
                "id": f"officebench-{task_id}-{subtask_id}",
                "task_id": task_id,
                "subtask_id": subtask_id,
                "level": int(task_id.split("-")[0]),
                "config_path": str(path),
                "task": config["task"],
            }
        )
    rows.sort(key=lambda item: _natural_key(Path(item["config_path"])))
    return rows


def split_cases(seed: int = 42) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows = cases()
    by_level = {
        level: [item for item in rows if item["level"] == level]
        for level in (1, 2, 3)
    }
    train_counts = {1: 46, 2: 47, 3: 55}
    train_ids = set()
    for level, count in train_counts.items():
        candidates = sorted(
            by_level[level],
            key=lambda item: item["id"],
        )
        random.Random(seed + level).shuffle(candidates)
        train_ids.update(item["id"] for item in candidates[:count])
    train = [item for item in rows if item["id"] in train_ids]
    test = [item for item in rows if item["id"] not in train_ids]
    return train, test


def _copy_testbed(destination: Path, source: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    if source.is_dir():
        for child in source.iterdir():
            target = destination / child.name
            if child.is_dir():
                shutil.copytree(child, target, dirs_exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(child, target)
    for name in ("data", "emails", "calendar"):
        (destination / name).mkdir(parents=True, exist_ok=True)


class OfficeBenchTask:
    def __init__(self, case: dict[str, Any], output_root: Path, model_tag: str):
        self.case = case
        self.task_id = case["id"]
        self.max_steps = 20
        self.model_tag = model_tag
        self.output_root = output_root
        self.config = json.loads(
            Path(case["config_path"]).read_text(encoding="utf-8")
        )
        subtask_root = (
            output_root
            / "tasks"
            / case["task_id"]
            / "outputs"
            / case["subtask_id"]
            / model_tag
        )
        self.testbed = subtask_root / "testbed"
        self.cache = (
            output_root
            / "tasks"
            / case["task_id"]
            / "cache"
            / case["subtask_id"]
            / "testbed"
        )
        source = OFFICE_TASKS / case["task_id"] / "testbed"
        _copy_testbed(self.testbed, source)
        _copy_testbed(self.cache, source)
        self.current_app = None
        self.history = []
        self.steps = 0
        self.done = False
        self.answer = None

    def reset(self):
        task = (
            f"User: {self.config.get('username')}\n"
            f"Date: {self.config.get('date')} ({self.config.get('weekday')})\n"
            f"Time: {self.config.get('time')}\n"
            f"Task: {self.config['task']}"
        )
        self.current_app = None
        self.history = []
        self.steps = 0
        self.done = False
        return {
            "task_id": self.task_id,
            "task": task,
            "observation": (
                "OfficeBench is ready. Files are under /testbed/data. "
                f"Available apps: {AVAILABLE_APPS}."
            ),
            "admissible_commands": [],
            "available_actions": {
                "current_app": None,
                "apps": AVAILABLE_APPS,
                "actions": AVAILABLE_ACTIONS,
            },
            "max_environment_steps": self.max_steps,
            "benchmark": "officebench",
        }

    def _parse_action(self, action: str) -> dict[str, Any]:
        text = str(action).strip()
        try:
            value = json.loads(text)
        except json.JSONDecodeError:
            value = ast.literal_eval(text)
        if not isinstance(value, dict):
            raise ValueError("OfficeBench action must be a JSON object")
        return value

    def _finish(self, answer: Any = None):
        self.answer = answer
        answer_path = self.testbed / "data" / "answer.txt"
        answer_path.parent.mkdir(parents=True, exist_ok=True)
        answer_path.write_text(str(answer if answer is not None else "None"), encoding="utf-8")
        self.done = True
        return "Task finished."

    def _execute(self, action: dict[str, Any]) -> str:
        app = str(action.get("app") or "")
        name = str(action.get("action") or "")
        if app == "system":
            if name == "switch_app":
                self.current_app = str(action.get("target_app") or "")
                return f"Successfully switched to app: {self.current_app}"
            if name == "finish_task":
                return self._finish(action.get("answer"))
            if name == "got_stuck":
                self.done = True
                self._finish(None)
                return "Task failed"
        if app not in AVAILABLE_APPS:
            raise ValueError(f"Unknown app: {app}")
        if self.current_app is None:
            self.current_app = app
        if app != self.current_app:
            raise ValueError(
                f"Current app is {self.current_app}; switch_app to {app} first"
            )
        if name not in AVAILABLE_ACTIONS.get(app, []):
            raise ValueError(f"Unknown action for {app}: {name}")
        action_path = self.testbed / ".office_action.json"
        action_path.write_text(json.dumps(action, ensure_ascii=False), encoding="utf-8")
        command = [
            "bwrap",
            "--die-with-parent",
            "--tmpfs",
            "/",
            "--ro-bind",
            "/usr",
            "/usr",
            "--ro-bind",
            "/bin",
            "/bin",
            "--ro-bind",
            "/sbin",
            "/sbin",
            "--ro-bind",
            "/lib",
            "/lib",
            "--ro-bind",
            "/lib64",
            "/lib64",
            "--ro-bind",
            "/etc",
            "/etc",
            "--ro-bind",
            "/opt",
            "/opt",
            "--ro-bind",
            "/data",
            "/data",
            "--ro-bind",
            str(OFFICE_APPS),
            "/apps",
            "--bind",
            str(self.testbed),
            "/testbed",
            "--dev-bind",
            "/dev",
            "/dev",
            "--proc",
            "/proc",
            "--tmpfs",
            "/tmp",
            "--chdir",
            "/testbed/data",
            str(OFFICE_VENV),
            str(BASE / "app/legomem_port/office_sandbox_exec.py"),
            str(action_path),
        ]
        process = subprocess.run(
            command,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=65,
        )
        output = process.stdout.strip()
        if "OBSERVATION:" in output:
            output = output.split("OBSERVATION:", 1)[1].strip()
        if process.returncode != 0:
            raise RuntimeError(output or f"sandbox exit {process.returncode}")
        return output

    def step(self, action: str):
        parsed = self._parse_action(action)
        try:
            observation = self._execute(parsed)
            ok = True
        except Exception as exc:
            observation = f"Malformed action or execution error: {exc}"
            ok = False
        self.steps += 1
        self.history.append({"action": parsed, "observation": observation, "ok": ok})
        return {
            "observation": observation,
            "admissible_commands": [],
            "available_actions": {
                "current_app": self.current_app,
                "apps": AVAILABLE_APPS,
                "actions": AVAILABLE_ACTIONS,
            },
            "reward": 0.0,
            "done": self.done or self.steps >= self.max_steps,
            "won": False,
        }

    def evaluate(self):
        process = subprocess.run(
            [
                str(OFFICE_VENV),
                str(EVAL_RUNNER),
                self.case["config_path"],
                str(self.testbed),
            ],
            cwd=OFFICE_ROOT,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=60,
        )
        try:
            result = json.loads(process.stdout.strip().splitlines()[-1])
        except Exception:
            result = {
                "passed": False,
                "checks": [],
                "error": process.stderr[-2000:],
            }
        return {
            "success": bool(result.get("passed")),
            "score": 1.0 if result.get("passed") else 0.0,
            "environment_steps": self.steps,
            "checks": result.get("checks", []),
        }

    def close(self):
        return None
