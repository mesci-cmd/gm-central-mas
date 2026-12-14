"""Native tools for the sequential ALFWorld/WebShop central team."""

from __future__ import annotations

import json


def function(name, description, properties, required):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
        },
    }


DELEGATE = function(
    "delegate",
    "Assign one bounded benchmark subgoal to a worker.",
    {
        "worker": {"type": "string"},
        "instructions": {"type": "string"},
        "deliverable": {"type": "string"},
    },
    ["worker", "instructions", "deliverable"],
)
FINISH = function(
    "finish_task",
    "Finish the benchmark episode with a concise completion summary.",
    {"summary": {"type": "string"}},
    ["summary"],
)
REPORT = function(
    "submit_report",
    "Return findings and unresolved work to Manager.",
    {
        "summary": {"type": "string"},
        "evidence": {"type": "string"},
        "remaining": {"type": "string"},
    },
    ["summary", "evidence", "remaining"],
)
ACT = function(
    "act",
    "Execute exactly one admissible benchmark action copied from the current observation.",
    {"action": {"type": "string"}},
    ["action"],
)


def tools_for(role: str, workers: tuple[str, ...]):
    if role == "manager":
        schema = {
            **DELEGATE,
            "function": {
                **DELEGATE["function"],
                "parameters": {
                    **DELEGATE["function"]["parameters"],
                    "properties": {
                        **DELEGATE["function"]["parameters"]["properties"],
                        "worker": {
                            "type": "string",
                            "enum": list(workers),
                        },
                    },
                },
            },
        }
        return [schema, FINISH]
    if role == "executor":
        return [ACT, REPORT]
    return [REPORT]


def arguments(role: str, call, workers: tuple[str, ...]):
    tools = {
        item["function"]["name"]: item["function"]["parameters"]
        for item in tools_for(role, workers)
    }
    name = call["function"]["name"]
    if name not in tools:
        raise ValueError(f"tool {name!r} is unavailable to {role}")
    value = json.loads(call["function"]["arguments"])
    schema = tools[name]
    if (
        not isinstance(value, dict)
        or not set(schema["required"]) <= set(value)
        or not set(value) <= set(schema["properties"])
    ):
        raise ValueError(
            f"required={schema['required']} "
            f"allowed={list(schema['properties'])}"
        )
    for key, item in value.items():
        if schema["properties"][key].get("type") == "string" and not isinstance(
            item, str
        ):
            raise ValueError(f"{key} must be a string")
    if name == "delegate" and value["worker"] not in workers:
        raise ValueError(f"worker must be one of {workers}")
    return name, value


def validate_wire(messages):
    pending = set()
    for message in messages:
        if message["role"] == "tool":
            identifier = message.get("tool_call_id")
            if identifier not in pending:
                raise ValueError("orphan or duplicate tool response")
            pending.remove(identifier)
        else:
            if pending:
                raise ValueError("missing tool response")
            if message["role"] == "assistant":
                pending.update(
                    call["id"] for call in message.get("tool_calls") or []
                )
    if pending:
        raise ValueError("missing tool response at request boundary")

