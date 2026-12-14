import json
import os
import selectors
import subprocess
import time
import uuid
from pathlib import Path
from .role_access import active_actor


class Environment:
    """No automatic retry of state-changing RPCs: a timeout has unknown execution status."""
    def __init__(self, config, directory):
        self.config = config
        self.log = (Path(directory) / "environment.log").open("ab")
        safe_env = {k: v for k, v in os.environ.items() if k in ("PATH", "LANG", "LC_ALL", "TZ", "LD_LIBRARY_PATH")}
        safe_env.update({"CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1",
                         "PYTHONPATH": str(Path(__file__).resolve().parents[1])})
        self.process = subprocess.Popen([config.environment_python, "-u", "-m", "appworld_mas.environment_server"],
            cwd=Path(__file__).resolve().parents[1], env=safe_env,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log)
        self.selector = selectors.DefaultSelector()
        self.selector.register(self.process.stdout, selectors.EVENT_READ)
        self.buffer = b""
        try:
            if self._read(30) != {"ready": True}:
                raise RuntimeError("Environment did not send readiness")
        except BaseException:
            self.close()
            raise

    def _read(self, timeout):
        deadline = time.monotonic() + timeout
        while b"\n" not in self.buffer:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not self.selector.select(max(0, remaining)):
                raise TimeoutError("Environment reply timed out; action status unknown, not replaying")
            part = os.read(self.process.stdout.fileno(), 65536)
            if not part:
                raise RuntimeError("Environment process exited; inspect environment.log")
            self.buffer += part
        line, self.buffer = self.buffer.split(b"\n", 1)
        return json.loads(line)

    def rpc(self, operation, **fields):
        self.process.stdin.write((json.dumps({"op": operation, **fields}) + "\n").encode())
        self.process.stdin.flush()
        response = self._read(self.config.code_timeout + 45)
        if not response.get("ok"):
            raise RuntimeError(response.get("error", "Unknown environment failure"))
        return response["result"]

    def reset(self, task_id):
        return self.rpc("reset", root=self.config.appworld_root, task_id=task_id,
            experiment_name="appworldmas_" + uuid.uuid4().hex,
            max_interactions=self.config.max_code_runs, seed=self.config.seed,
            code_timeout=self.config.code_timeout)

    def execute(self, code, *, actor=None):
        return self.rpc("execute", code=code, actor=actor or active_actor.get())

    def evaluate(self):
        return self.rpc("evaluate")

    def close(self):
        if self.process.poll() is None:
            try:
                self.process.stdin.write(b'{"op":"close"}\n')
                self.process.stdin.flush()
                self.process.wait(timeout=10)
            except (BrokenPipeError, OSError, subprocess.TimeoutExpired):
                self.process.terminate()
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait(timeout=5)
        self.selector.close()
        for stream in (self.process.stdin, self.process.stdout, self.log):
            stream.close()
