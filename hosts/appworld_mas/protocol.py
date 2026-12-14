import json

WORKERS = ("analyst", "executor", "verifier")


def function(name, description, properties, required):
    return {"type": "function", "function": {"name": name, "description": description,
        "parameters": {"type": "object", "properties": properties,
                       "required": required, "additionalProperties": False}}}


DELEGATE = function("delegate", "Assign one meaningful subgoal to Analyst (investigate actual data), Executor (perform operations), or Verifier (check actual state). Include user constraints and the required deliverable, not an invented API recipe. Control returns to Manager after its report.", {
    "worker": {"type": "string", "enum": list(WORKERS)},
    "instructions": {"type": "string"}, "deliverable": {"type": "string"},
}, ["worker", "instructions", "deliverable"])
FINISH = function("finish_task", "Mark the official task complete. For an action task, OMIT answer: the official default is None. "
                  "Pass answer only if the user's instruction explicitly asks for an answer. A completion report, "
                  "object ID or number of operations is NOT an answer unless the user requested it. This does not grade success.", {
    "summary": {"type": "string", "description": "Completion explanation; never sent as the official answer."},
    "answer": {"type": ["string", "number", "null"],
               "description": "Optional actual answer for a question. Omit for action-only tasks. No result-summary objects."},
}, ["summary"])
CODE = function("execute_code", "Execute exactly this Python cell once in the shared official AppWorld session. Use print for output.", {
    "code": {"type": "string"},
}, ["code"])
REPORT = function("submit_report", "Return findings and actual evidence to Manager without declaring benchmark success.", {
    "summary": {"type": "string"}, "evidence": {"type": "string"},
    "remaining": {"type": "string"},
}, ["summary", "evidence", "remaining"])
REVIEW_REPORT = function("submit_report", "Return an evidence-based audit of the original user requirements, not a ceremonial approval.", {
    "summary": {"type": "string"}, "evidence": {"type": "string"}, "remaining": {"type": "string"},
    "checks": {"type": "string", "description": "For EACH original requirement: condition; independently established reference; observed state; evidence; satisfied/violated/unverified. Missing evidence is unverified, not success."},
    "verdict": {"type": "string", "enum": ["satisfied", "violated", "unverified"],
                "description": "satisfied only if all material conditions are supported by public evidence."},
}, ["summary", "evidence", "remaining", "checks", "verdict"])
LIST_APIS = function("list_apis", "List public API names and descriptions for one AppWorld app. Does not perform business actions.", {
    "app_name": {"type": "string"},
}, ["app_name"])
GET_DOC = function("get_api_doc", "Read the official public signature and response schema of one API. Does not execute it.", {
    "app_name": {"type": "string"}, "api_name": {"type": "string"},
}, ["app_name", "api_name"])
READ = function("read_result", "Read up to 8000 characters starting at offset from an earlier public result. Follow next_offset for later pages.", {
    "result_id": {"type": "string"}, "offset": {"type": "integer", "minimum": 0},
}, ["result_id", "offset"])


def tools_for(role):
    if role == "manager":
        return [DELEGATE, FINISH, READ]
    if role == "analyst":
        return [CODE, LIST_APIS, GET_DOC, REPORT, READ]
    if role == "verifier":
        return [CODE, LIST_APIS, GET_DOC, REVIEW_REPORT, READ]
    # Documentation is public and shared. A worker must not be prevented from
    # using the same documentation helpers visible in its colleague's history.
    return [CODE, LIST_APIS, GET_DOC, REPORT, READ]


def arguments(role, call):
    """Validate instead of correcting a model's intended call."""
    functions = {t["function"]["name"]: t["function"]["parameters"] for t in tools_for(role)}
    name = call["function"]["name"]
    if name not in functions:
        raise ValueError(f"Tool {name!r} is not available to {role}")
    value = json.loads(call["function"]["arguments"])
    schema = functions[name]
    if (not isinstance(value, dict) or not set(schema["required"]) <= set(value)
            or not set(value) <= set(schema["properties"])):
        raise ValueError(f"Required arguments: {schema['required']}; allowed: {list(schema['properties'])}")
    for key, spec in schema["properties"].items():
        if key not in value:
            continue
        item, kind = value[key], spec["type"]
        if isinstance(kind, list):
            valid = {"string": isinstance(item, str), "number": type(item) in (int, float), "null": item is None}
            if not any(valid.get(option, False) for option in kind):
                raise ValueError(f"{key} must be one of these JSON types: {kind}")
        if kind == "string" and not isinstance(item, str):
            raise ValueError(f"{key} must be a string")
        if kind == "integer" and (type(item) is not int or item < spec.get("minimum", 0)
                                   or item > spec.get("maximum", item)):
            raise ValueError(f"Invalid integer for {key}")
        if kind == "array" and (not isinstance(item, list) or not all(isinstance(x, str) for x in item)):
            raise ValueError(f"{key} must be an array of strings")
        if "enum" in spec and item not in spec["enum"]:
            raise ValueError(f"{key} must be one of {spec['enum']}")
    return name, value


def validate_wire(messages):
    """No orphan, omitted, duplicated or interleaved tool responses."""
    pending = set()
    for message in messages:
        role = message["role"]
        if role == "tool":
            identifier = message.get("tool_call_id")
            if identifier not in pending:
                raise ValueError("Orphan or duplicate tool result")
            pending.remove(identifier)
        else:
            if pending:
                raise ValueError("Missing tool response before another message")
            if role == "assistant":
                calls = message.get("tool_calls") or []
                identifiers = [c["id"] for c in calls]
                if len(identifiers) != len(set(identifiers)):
                    raise ValueError("Duplicate tool-call IDs in a response")
                pending.update(identifiers)
    if pending:
        raise ValueError("Missing tool responses at request boundary")
