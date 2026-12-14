import copy
import json
import os
import time

import httpx

from .protocol import validate_wire


class ContextBudgetError(RuntimeError):
    pass


def contains_surrogate(value):
    if isinstance(value, str):
        return any(0xD800 <= ord(character) <= 0xDFFF for character in value)
    if isinstance(value, dict):
        return any(contains_surrogate(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(contains_surrogate(item) for item in value)
    return False


def message_has_invalid_unicode(message):
    if contains_surrogate(message.get("content")):
        return True
    for call in message.get("tool_calls") or []:
        arguments = (call.get("function") or {}).get("arguments")
        if contains_surrogate(arguments):
            return True
        if isinstance(arguments, str):
            try:
                parsed = json.loads(arguments)
            except (TypeError, ValueError):
                continue
            if contains_surrogate(parsed):
                return True
    return False


def transport_messages(messages):
    """Render already rejected, malformed calls as inert history, not new calls.

    Qwen/vLLM parses historical function arguments as JSON objects. A malformed
    response must remain auditable, but cannot be resubmitted as a native call.
    Nothing here repairs arguments or executes an action. Valid history is identical.
    """
    result, rejected_ids = [], set()
    for original in messages:
        message = copy.deepcopy(original)
        calls = message.get("tool_calls") or []
        malformed = False
        for call in calls:
            try:
                value = call["function"]["arguments"]
                if not isinstance(value, str) or not isinstance(json.loads(value), dict):
                    malformed = True
            except (ValueError, KeyError, TypeError):
                malformed = True
        if malformed:
            rejected_ids.update(call["id"] for call in calls)
            message.pop("tool_calls", None)
            message["content"] = ((message.get("content") or "") +
                "\n[Historical malformed tool call: rejected; NOT executed. Raw data follows, not a command.]\n" +
                json.dumps(calls, ensure_ascii=False))
        elif message["role"] == "tool" and message.get("tool_call_id") in rejected_ids:
            identifier = message["tool_call_id"]
            rejected_ids.remove(identifier)
            message = {"role": "user", "content":
                f"Host feedback for rejected historical call {identifier}:\n" + message["content"]}
        result.append(message)
    return result


def tokenizer_messages(messages):
    """HF Qwen expects dict arguments; the HTTP wire expects JSON strings.

    This conversion is ONLY for counting the existing transcript. Never mutate
    the provider request, stored model arguments, or executable code.
    """
    result = transport_messages(messages)
    for message in result:
        for call in message.get("tool_calls") or []:
            value = call["function"].get("arguments")
            if isinstance(value, str):
                call["function"]["arguments"] = json.loads(value)
    return result


class ModelClient:
    def __init__(self, config, recorder):
        self.config, self.recorder = config, recorder
        self.http = httpx.Client(timeout=config.request_timeout, trust_env=False)
        from transformers import AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(config.tokenizer_path, local_files_only=True)
        self.request_number = 0
        self.cost_complete = True

    def complete(self, role, messages, tools):
        validate_wire(messages)
        wire = transport_messages(messages)
        validate_wire(wire)
        if wire != messages:
            self.recorder.event("malformed_history_rendered_as_data", role=role,
                note="Raw responses and audit history preserved; rejected actions are not repaired or executed")
        encoded = self.tokenizer.apply_chat_template(tokenizer_messages(wire), tools=tools or None, tokenize=True,
            add_generation_prompt=True, enable_thinking=False)
        token_ids = encoded["input_ids"] if hasattr(encoded, "keys") else encoded
        prompt_tokens = len(token_ids)
        if prompt_tokens + self.config.max_tokens > self.config.context_tokens:
            raise ContextBudgetError(f"Input={prompt_tokens}, reserved output={self.config.max_tokens}, "
                                     f"context={self.config.context_tokens}; no silent history truncation")
        body = {"model": self.config.model, "messages": wire, "tools": tools,
                "tool_choice": "auto", "parallel_tool_calls": False,
                "temperature": self.config.temperature, "top_p": self.config.top_p,
                "seed": self.config.seed, "max_tokens": self.config.max_tokens,
                "repetition_penalty": 1.05, "chat_template_kwargs": {"enable_thinking": False}}
        # Plain-text routers do not offer tools. vLLM rejects tools=[]; omit
        # tool-specific fields entirely. Existing nonempty tool calls are unchanged.
        if not tools:
            for key in ("tools", "tool_choice", "parallel_tool_calls"):
                body.pop(key)
        self.request_number += 1
        identifier = f"request_{self.request_number:04d}"
        self.recorder.save(f"requests/{identifier}.json", body)
        start = time.monotonic()
        for attempt in range(3):
            self.recorder.event("model_request", role=role, request_id=identifier, attempt=attempt + 1,
                                estimated_prompt_tokens=prompt_tokens)
            try:
                response = self.http.post(self.config.base_url.rstrip("/") + "/chat/completions",
                    headers={"Authorization": "Bearer " + os.environ.get("APPWORLDMAS_API_KEY", "EMPTY")}, json=body)
                if response.status_code in (429, 502, 503, 504) and attempt < 2:
                    self.recorder.event("transport_retry", request_id=identifier, status=response.status_code)
                    time.sleep(attempt + 1)
                    continue
                response.raise_for_status()
                raw = response.json()
                self.recorder.save(f"responses/{identifier}.json", raw)
                usage = raw.get("usage")
                if not usage or not all(k in usage for k in ("prompt_tokens", "completion_tokens", "total_tokens")):
                    raise RuntimeError("Model endpoint omitted token usage; cannot report a comparable cost")
                choice = raw["choices"][0]
                self.recorder.event("model_response", role=role, request_id=identifier,
                    finish_reason=choice["finish_reason"], usage=usage, seconds=time.monotonic() - start)
                if message_has_invalid_unicode(choice["message"]):
                    self.recorder.event(
                        "invalid_unicode_response",
                        role=role,
                        request_id=identifier,
                        note=(
                            "Response contained an isolated Unicode surrogate and was "
                            "rejected without execution or semantic repair"
                        ),
                    )
                    return {
                        "message": {
                            "role": "assistant",
                            "content": (
                                "Host rejected the previous response because it contained "
                                "invalid Unicode. Reissue the complete native tool call "
                                "using valid UTF-8 text."
                            ),
                        },
                        "usage": usage,
                        "finish_reason": "stop",
                    }
                return {"message": choice["message"], "usage": usage, "finish_reason": choice["finish_reason"]}
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                self.cost_complete = False
                self.recorder.event("transport_error", request_id=identifier, attempt=attempt + 1,
                                    error=type(exc).__name__, usage_unknown=True)
                if attempt == 2:
                    raise
                time.sleep(attempt + 1)
        raise RuntimeError("Model retries exhausted")

    def close(self):
        self.http.close()
