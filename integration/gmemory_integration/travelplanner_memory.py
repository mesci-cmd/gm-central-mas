from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any


class AuditedMemoryLLM:
    """OpenAI-compatible callable with deterministic per-task audit files."""

    def __init__(self, client, audit_folder: Path, seed: int):
        self.client = client
        self.folder = Path(audit_folder)
        self.seed = seed
        self.model = os.environ.get("MODEL_NAME", "Qwen/Qwen3.5-9B")
        self.usage = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "calls": 0,
        }

    @staticmethod
    def _wire(messages) -> list[dict[str, str]]:
        wire = []
        for message in messages:
            if isinstance(message, dict):
                role = message["role"]
                content = message.get("content") or ""
            else:
                role = message.role
                content = message.content or ""
            wire.append({"role": role, "content": content})
        return wire

    def __call__(
        self,
        messages,
        temperature: float = 0.1,
        max_tokens: int = 512,
        stop_strs=None,
        num_comps: int = 1,
        **_: Any,
    ) -> str:
        wire = self._wire(messages)
        audit_dir = self.folder / "memory_calls"
        audit_dir.mkdir(parents=True, exist_ok=True)
        self.usage["calls"] += 1
        index = self.usage["calls"]
        request = {
            "index": index,
            "model": self.model,
            "messages": wire,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stop": stop_strs,
            "seed": self.seed,
        }
        (audit_dir / f"{index:04d}_request.json").write_text(
            json.dumps(request, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        response = self.client.chat.completions.create(
            model=self.model,
            messages=wire,
            temperature=temperature,
            max_tokens=max_tokens,
            stop=stop_strs,
            n=num_comps,
        )
        usage = getattr(response, "usage", None)
        if usage is None:
            raise RuntimeError("Memory endpoint omitted token usage")
        for name in ("prompt_tokens", "completion_tokens", "total_tokens"):
            self.usage[name] += int(getattr(usage, name, 0))
        answer = response.choices[0].message.content or ""
        (audit_dir / f"{index:04d}_response.json").write_text(
            json.dumps(
                {"index": index, "content": answer},
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        return answer


def snapshot_memory(source: Path, destination: Path) -> None:
    source = Path(source).resolve()
    destination = Path(destination).resolve()
    if not source.is_dir():
        raise FileNotFoundError(f"Memory runtime directory does not exist: {source}")
    if destination.exists():
        shutil.rmtree(destination)
    shutil.copytree(source, destination)
