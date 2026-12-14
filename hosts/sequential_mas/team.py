"""Fixed central Manager-to-Worker team for sequential text benchmarks."""

from __future__ import annotations

import copy
import json
import time
from collections import Counter

from .protocol import arguments, tools_for, validate_wire


BASELINE = "No cross-task memory is present in this baseline."


COMMON = """You are solving one official {benchmark} episode.
The topology is fixed: Manager delegates one bounded assignment at a time and
workers report only to Manager. Workers never communicate directly. Only
Executor may execute an environment action. The current observation and
admissible actions are authoritative; reports and comments are claims.

Use exactly one native tool call per response. Do not write XML or code blocks
as a substitute. Do not invent environment state or admissible actions.
The official environment determines success. A tool execution is not proof the
task goal is complete. No cross-task memory is present in this baseline.
Task: {task}
"""

ROLE_PROMPTS = {
    "manager": """You coordinate the episode. Delegate meaningful investigation
or execution stages. Do not act yourself. When the environment ends or no useful
work remains, call finish_task with a concise summary. Preserve all user
attributes and constraints exactly.""",
    "planner": """You receive one Manager assignment. Inspect the current public
observation and action options, formulate a grounded next strategy, and report
the exact constraints, candidate evidence, and unresolved issues. You cannot
change the environment.""",
    "executor": """You receive one Manager assignment. Execute grounded actions
with the act tool, copying each action exactly from the current admissible action
list. Continue useful actions within the assignment, inspect real feedback, and
report remaining work. You cannot delegate or finish the episode.""",
}


class Team:
    def __init__(
        self,
        *,
        benchmark: str,
        config,
        model,
        env,
        public_task,
        recorder,
        workers: tuple[str, ...],
    ):
        self.benchmark = benchmark
        self.config = config
        self.model = model
        self.env = env
        self.public_task = public_task
        self.recorder = recorder
        self.workers = tuple(workers)
        self.manager_messages = [
            {
                "role": "user",
                "content": json.dumps(public_task, ensure_ascii=False),
            }
        ]
        self.worker_messages = None
        self.active_worker = None
        self.assignment = None
        self.current_observation = public_task.get("observation", "")
        self.admissible_actions = list(
            public_task.get("admissible_commands") or []
        )
        self.available_actions = dict(
            public_task.get("available_actions") or {}
        )
        self.recent_actions = []
        self.reports = []
        self.calls = 0
        self.actions = 0
        self.tool_calls = 0
        self.protocol_errors = 0
        self.usage = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }
        self.role_calls = Counter()
        self.role_usage = {}
        self.started = time.monotonic()
        self.done = False
        self.stop_reason = None
        self.final = ""
        self.protocol_valid = True

    def _system(self, role):
        return (
            COMMON.format(
                benchmark=self.benchmark,
                task=self.public_task.get("task", ""),
            )
            + "\n"
            + ROLE_PROMPTS[role]
        )

    def _reply(self, wire, role, call, value):
        wire.append(
            {
                "role": "tool",
                "tool_call_id": call["id"],
                "content": json.dumps(
                    {"source_role": role, **value},
                    ensure_ascii=False,
                    default=str,
                ),
            }
        )

    def _event(self, event, **fields):
        self.recorder.event(event, **fields)

    def _invoke(self, role, wire):
        validate_wire(wire)
        response = self.model.complete(
            role,
            [{"role": "system", "content": self._system(role)}, *wire],
            tools_for(role, self.workers),
        )
        self.calls += 1
        self.role_calls[role] += 1
        role_usage = self.role_usage.setdefault(
            role,
            {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        )
        for key in self.usage:
            amount = int(response["usage"][key])
            self.usage[key] += amount
            role_usage[key] += amount
        raw = response["message"]
        message = {
            "role": "assistant",
            "name": role,
            "content": raw.get("content"),
        }
        if raw.get("tool_calls"):
            message["tool_calls"] = [
                {
                    "id": call["id"],
                    "type": "function",
                    "function": call["function"],
                }
                for call in raw["tool_calls"]
            ]
        wire.append(message)
        self._event(
            "assistant_message",
            role=role,
            call=self.calls,
            message=message,
            finish_reason=response["finish_reason"],
        )
        return response, message

    def _delegate(self, wire, call, value):
        worker = value["worker"]
        self.active_worker = worker
        self.assignment = dict(value)
        self._reply(
            wire,
            "manager",
            call,
            {
                "assigned": worker,
                "instructions": value["instructions"],
                "deliverable": value["deliverable"],
            },
        )
        packet = {
            "assignment": value,
            "public_task": self.public_task,
            "current_observation": self.current_observation,
            "admissible_actions": self.admissible_actions,
            "available_actions": self.available_actions,
            "recent_actions": self.recent_actions[-8:],
            "previous_reports": self.reports[-3:],
        }
        self.worker_messages = [
            {"role": "user", "content": json.dumps(packet, ensure_ascii=False)}
        ]
        self._event("delegation", **value)

    def _submit_report(self, wire, role, call, value):
        self._reply(wire, role, call, {"report_received": True, **value})
        self.reports.append({"source_role": role, **value})
        self._event("worker_report", role=role, **value)
        self.manager_messages.append(
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "source_role": role,
                        "report": value,
                        "current_observation": self.current_observation,
                        "admissible_actions": self.admissible_actions,
                        "available_actions": self.available_actions,
                        "recent_actions": self.recent_actions[-8:],
                    },
                    ensure_ascii=False,
                ),
            }
        )
        self.active_worker = None
        self.assignment = None
        self.worker_messages = None

    def _act(self, wire, role, call, value):
        action = value["action"]
        if self.admissible_actions and action not in self.admissible_actions:
            self.protocol_errors += 1
            self._reply(
                wire,
                role,
                call,
                {
                    "executed": False,
                    "error": (
                        "Action is not exactly present in the current "
                        "admissible action list"
                    ),
                },
            )
            return
        self.actions += 1
        result = self.env.step(action)
        previous = self.current_observation
        self.current_observation = result["observation"]
        self.admissible_actions = list(
            result.get("admissible_commands") or []
        )
        self.available_actions = dict(
            result.get("available_actions") or {}
        )
        self.recent_actions.append(
            {
                "action": action,
                "observation": self.current_observation,
                "reward": result.get("reward", 0.0),
                "done": result.get("done", False),
            }
        )
        if result.get("done"):
            self.done = True
            self.stop_reason = "environment_done"
        payload = {
            "executed": True,
            "observation": self.current_observation,
            "admissible_commands": self.admissible_actions,
            "available_actions": self.available_actions,
            "reward": result.get("reward", 0.0),
            "done": result.get("done", False),
        }
        self._reply(wire, role, call, payload)
        self._event(
            "tool_result",
            role=role,
            name="act",
            arguments={"action": action},
            observation=payload,
            executed=True,
            transition={
                "action": action,
                "environment_observation": self.current_observation,
                "valid": True,
                "state_changed": self.current_observation != previous,
                "reward": float(result.get("reward", 0.0) or 0.0),
                "done": bool(result.get("done")),
            },
        )

    def _handle_turn(self, role):
        if self.done:
            return "end"
        if time.monotonic() - self.started >= self.config.max_task_seconds:
            self.stop_reason = "wall_clock_budget"
            return "end"
        if self.calls >= self.config.max_llm_calls:
            self.stop_reason = "model_call_budget"
            return "end"
        if self.actions >= self.public_task.get("max_environment_steps", 10**9):
            self.stop_reason = "environment_step_budget"
            return "end"
        wire = (
            self.manager_messages
            if role == "manager"
            else self.worker_messages
        )
        response, message = self._invoke(role, wire)
        calls = message.get("tool_calls") or []
        if len(calls) != 1:
            self.protocol_errors += 1
            wire.append(
                {
                    "role": "user",
                    "content": (
                        f"Protocol feedback for {role}: issue exactly one "
                        "complete native tool call."
                    ),
                }
            )
            return role
        call = calls[0]
        self.tool_calls += 1
        try:
            name, value = arguments(role, call, self.workers)
        except Exception as exc:
            self.protocol_errors += 1
            self._reply(wire, role, call, {"executed": False, "error": str(exc)})
            return role
        next_role = role
        if name == "delegate":
            self._delegate(wire, call, value)
            next_role = value["worker"]
        elif name == "act":
            self._act(wire, role, call, value)
        elif name == "submit_report":
            self._submit_report(wire, role, call, value)
            next_role = "manager"
        elif name == "finish_task":
            self._reply(wire, role, call, {"finished": True})
            self.final = value["summary"]
            self.done = True
            self.stop_reason = "manager_finish"
            next_role = "end"
        return next_role

    def run(self):
        role = "manager"
        turns = 0
        while role != "end" and turns < self.config.max_llm_calls + 10:
            turns += 1
            role = self._handle_turn(role)
        official = self.env.evaluate()
        return {
            "task_id": self.public_task["task_id"],
            "status": "complete" if self.protocol_valid else "protocol_invalid",
            "success": official["success"] if self.protocol_valid else None,
            "score": official["score"] if self.protocol_valid else None,
            "official_success": official["success"],
            "official_score": official["score"],
            "protocol_valid": self.protocol_valid,
            "stop_reason": self.stop_reason,
            "llm_calls": self.calls,
            "environment_steps": self.actions,
            "tool_calls": self.tool_calls,
            "protocol_errors": self.protocol_errors,
            "usage": self.usage,
            "role_calls": dict(self.role_calls),
            "role_usage": self.role_usage,
            "seconds": time.monotonic() - self.started,
            "final": self.final,
            "official": official,
        }

