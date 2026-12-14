from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..topology import TraceNode


@dataclass(frozen=True)
class MemoryState:
    """A graph state followed by the environment action and observation."""

    kind: str
    nodes: tuple[TraceNode, ...]
    action: str
    observation: str
    reward: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def final_observation(success: bool) -> str:
    return "Task completed successfully." if success else "Task failed."


def task_feedback(success: bool) -> str:
    return (
        "The official terminal evaluator marked this task successful."
        if success
        else "The official terminal evaluator marked this task unsuccessful."
    )
