"""Adapters connecting the original G-Memory implementation to this MAS."""

from .memory import GMemoryBackend, preload_gmemory_dependencies

__all__ = ["GMemoryBackend", "preload_gmemory_dependencies"]
