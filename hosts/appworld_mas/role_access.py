"""Minimal role context used by the AppWorld host.

The original public snapshot references this module but does not include it.
This compatibility layer preserves actor provenance for the environment RPC.
Behavioral write restrictions remain in the role prompts and are audited from
public executions; this file does not silently rewrite generated code.
"""

from contextlib import contextmanager
from contextvars import ContextVar


active_actor = ContextVar("appworld_active_actor", default="manager")


class RoleAccess:
    def __init__(self, world):
        self.world = world

    @contextmanager
    def cell(self, actor):
        token = active_actor.set(str(actor or "manager"))
        try:
            yield []
        finally:
            active_actor.reset(token)

