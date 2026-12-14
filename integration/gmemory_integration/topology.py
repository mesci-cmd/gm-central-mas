from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class TraceNode:
    """One role message inside a committed MAS state."""

    key: str
    role: str
    content: str
    upstream: tuple[str, ...] = field(default_factory=tuple)
