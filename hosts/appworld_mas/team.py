import copy
import json
import time
from collections import Counter
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from . import PROTOCOL
from .artifacts import PublicResults
from .report_contract import protocol_error_message
from .handoff import evidence_index, evidence_view, report_view
from .llm import ContextBudgetError
from .prompts import system_prompt
from .protocol import WORKERS, arguments, tools_for, validate_wire
from .role_access import active_actor


class State(TypedDict):
    next: str


class Team:
    """Star-shaped control; shared world/evidence, isolated actor conversations."""
    single_actor = False
    def __init__(self, config, model, environment, public_task, recorder):
        self.config, self.model, self.environment = config, model, environment
        self.public_task, self.recorder = public_task, recorder
        self.results = PublicResults(recorder, config.output_preview_chars)
        self.messages = [{"role": "user", "content": json.dumps(public_task, ensure_ascii=False)}]
        self.manager_messages = copy.deepcopy(self.messages)
        self.worker_messages = None
        self.active_worker = None
        self.pending_manager_reply = None
        self.assignment_start = 0
        self.assignment = None
        self.completed_reports = []
        self.calls = self.code_runs = self.tool_calls = self.protocol_errors = self.delegations = 0
        self.role_calls, self.role_code_runs = Counter(), Counter()
        self.usage = {k: 0 for k in ("prompt_tokens", "completion_tokens", "total_tokens")}
        self.role_usage = {}
        self.started = time.monotonic()
        self.done = False
        self.stop_reason = None
        self.current_role = "manager"
        self.executor_revision = 0
        self.reviewed_revision = None
        self.pending_review_revision = None
        self.final_review_reports = []
        self.final_reviews = 0
        self.protocol_valid = True
        self.evidence_ledger = []
        self.review_context_start = None
        self.review_input = None
        self.review_check_runs = 0

    def _append(self, message):
        # The master log is append-only. Actor histories are separate copies:
        # completing a pending Manager handoff must not rewrite the audit log.
        self.messages.append(copy.deepcopy(message))
        local = self.manager_messages if self.current_role == "manager" else self.worker_messages
        if local is None:
            raise RuntimeError("Worker has no active assignment context")
        local.append(copy.deepcopy(message))

    def _remaining_budget(self):
        return {"llm_calls_remaining": max(0, self.config.max_llm_calls - self.calls),
                "code_runs_remaining": max(0, self.config.max_code_runs - self.code_runs)}

    def _begin_assignment(self, worker, assignment, independent=False):
        if self.active_worker is not None:
            raise RuntimeError("Cannot overwrite an unfinished Worker assignment")
        if not self.manager_messages or self.manager_messages[-1]["role"] != "tool":
            raise RuntimeError("Assignment must correspond to a paired Manager tool call")
        self.pending_manager_reply = len(self.manager_messages) - 1
        self.active_worker, self.assignment = worker, copy.deepcopy(assignment)
        self.assignment_start = len(self.evidence_ledger)
        packet = {"recipient_role": worker, "original_user_request": self.public_task.get("task", ""),
                  "public_task": copy.deepcopy(self.public_task), "assignment": copy.deepcopy(assignment),
                  "recent_execution": [evidence_view(row) for row in self.evidence_ledger[-5:]],
                  "execution_index": evidence_index(self.evidence_ledger),
                  "remaining_budget": self._remaining_budget(),
                  "shared_environment": "One persistent Python session; variables, authentication and database changes survive every handoff.",
                  "history_access": "read_result(record_result_id, offset=0) retrieves the original code and public output reference. read_result(output_result_id, offset=0) retrieves full API output. Follow next_offset. Older records remain indexed; do not infer they are absent.",
                  "evidence_note": "Code comments and worker reports are claims; only actual public outputs establish observed facts."}
        if independent:
            packet.update({"proposed_answer": self.review_input["proposed_answer"],
                           "proposed_answer_supplied": self.review_input["proposed_answer_supplied"],
                           "completion_contract": self.review_input["completion_contract"]})
        else:
            packet["previous_reports"] = copy.deepcopy(self.completed_reports[-3:])
        self.worker_messages = [{"role": "user", "content": json.dumps(packet, ensure_ascii=False)}]
        self.recorder.event("assignment_context", worker=worker, context=packet,
                            note="Other actors' native assistant/tool messages are not included")

    def _complete_assignment(self, report, is_final_review):
        if self.active_worker != self.current_role or self.pending_manager_reply is None:
            raise RuntimeError("Worker report does not match a pending Manager handoff")
        reference = self.results.add(json.dumps({"kind": "unverified_worker_report",
            "source_role": self.current_role, "report": report}, ensure_ascii=False))
        visible_report = report_view(self.current_role, report, reference)
        self.completed_reports.append(visible_report)
        actions = self.evidence_ledger[self.assignment_start:]
        position = self.pending_manager_reply
        pending = self.manager_messages[position]
        packet = {**json.loads(pending["content"]), "report_received": True,
                  "source_role": self.current_role, "recipient_role": "manager",
                  "original_user_request": self.public_task.get("task", ""),
                  "assignment": self.assignment, "report": visible_report,
                  "assignment_execution_count": len(actions),
                  "recent_execution": [evidence_view(row) for row in actions[-5:]],
                  "execution_index": evidence_index(actions),
                  "remaining_budget": self._remaining_budget(), "is_final_review": is_final_review}
        self.manager_messages[position] = {**pending, "content": json.dumps(packet, ensure_ascii=False)}
        validate_wire(self.manager_messages)
        self.recorder.event("manager_handoff", context=packet, tool_call_id=pending["tool_call_id"])
        self.active_worker = None
        self.pending_manager_reply = None

    def _progress(self, phase):
        self.recorder.save("progress.json", {
            "updated": time.time(), "task_id": self.public_task["task_id"], "role": self.current_role,
            "phase": phase, "llm_calls": self.calls, "code_runs": self.code_runs,
            "tool_calls": self.tool_calls, "usage": self.usage, "stop_reason": self.stop_reason})

    def _budget(self):
        if self.calls >= self.config.max_llm_calls:
            return "llm_call_budget"
        if self.code_runs >= self.config.max_code_runs:
            return "code_run_budget"
        if time.monotonic() - self.started >= self.config.max_task_seconds:
            return "wall_clock_budget"
        return None

    def _reply(self, call, value):
        # Some chat templates ignore assistant.name. Put provenance in the
        # visible result as well; do not depend on provider-specific rendering.
        value = {"source_role": self.current_role, **value}
        self._append({"role": "tool", "tool_call_id": call["id"],
                      "content": json.dumps(value, ensure_ascii=False)})

    def _error(self, call, error):
        self.protocol_errors += 1
        self.recorder.event("protocol_error", role=self.current_role, error=error, call=call)
        self._reply(call, {"executed": False, "error": protocol_error_message(self.current_role,call,error)})

    def _execute(self, code, origin):
        if self.code_runs >= self.config.max_code_runs:
            self.stop_reason = "code_run_budget"
            return {"executed": False, "error": "Global code execution budget exhausted"}
        self.code_runs += 1
        if self.current_role == "verifier" and origin == "worker_code" and self.pending_review_revision is not None:
            self.review_check_runs += 1
        if self.current_role in ("analyst", "executor") and origin == "worker_code":
            # We cannot safely infer writes from arbitrary Python. Even a failed
            # cell can have partial effects, so a subsequent execution invalidates
            # the old review. Public documentation wrappers do not invalidate it.
            self.executor_revision += 1
        self.role_code_runs[self.current_role] += 1
        self._progress("environment_running")
        self.recorder.event("execute_started", role=self.current_role, origin=origin,
                            code_run=self.code_runs, code=code)
        actor = "single" if self.single_actor else self.current_role
        token = active_actor.set(actor)
        try:
            result = self.environment.execute(code)
        finally:
            active_actor.reset(token)
        for denial in result.get("role_denials", ()):
            self.recorder.event("role_permission_denied", code_run=self.code_runs, **denial)
        visible = self.results.add(result["output"])
        record = {"history_index": len(self.evidence_ledger), "actor": self.current_role,
                  "origin": origin, "code": code, "actual_output": visible}
        reference = self.results.add(json.dumps(record, ensure_ascii=False))
        record["record_result_id"] = reference["result_id"]
        self.evidence_ledger.append(record)
        self.done = bool(result["task_completed"])
        if self.done:
            self.stop_reason = "official_submission"
            if self.config.require_final_review and origin == "worker_code":
                self.protocol_valid = False
                self.stop_reason = "worker_submission_bypassed_final_review"
                self.recorder.event("review_bypass", role=self.current_role, code_run=self.code_runs,
                                    note="Official state will be scored, but this is not a valid reviewed attempt")
        failed = result["output"].startswith("Execution failed.")
        self.recorder.event("execute_finished", role=self.current_role, origin=origin,
            code_run=self.code_runs, result_id=visible["result_id"], execution_error=failed,
            task_completed=self.done)
        return {"executed": True, "execution_error": failed,
                "task_completed": self.done, "output": visible}

    def _turn(self, role):
        self.current_role = role
        reason = self._budget()
        if self.done or self.stop_reason or reason:
            self.stop_reason = self.stop_reason or reason
            return {"next": "end"}
        self._progress("model_running")
        validate_wire(self.messages)
        system = system_prompt(role)
        if role == "manager" and self.config.require_final_review:
            system += ("\nRuntime final-review protocol: calling finish_task requests the final Verifier audit "
                       "before submission. Do not delegate a redundant ceremonial final audit manually. "
                       "Targeted diagnostic delegations are allowed. If the final report finds a problem, "
                       "correct the existing attempt rather than repeating creations. After Executor changes, "
                       "request finish_task again for a fresh audit. The reviewer is not an oracle; judge its "
                       "evidence against the original task, and preserve unrelated state.")
        if role == "verifier" and self.pending_review_revision is not None:
            system += ("\nManager requested final submission, which has NOT executed. Perform a final audit "
                       "against original_user_request and actual public state, not just the narrowed delegation. "
                       "Check source identity/selection, unchanged conditions and the proposed completion answer. "
                       "Use targeted public queries when evidence is missing. Do not modify business data or call "
                       "complete_task. Report supported findings, evidence and concrete remaining issues. "
                       "Do not assume Executor's completion claim is proof; do not invent objections either.")
            system += ("\nPerform at least one actual targeted execute_code check in this final audit before "
                       "returning submit_report. Resolve referenced objects independently from public state "
                       "where needed; do not merely reprint another agent's summary. Compare the unchanged "
                       "properties as well as the requested modification. Include completion-answer validity "
                       "in the checks, using the public supervisor rule, not hidden evaluation results.")
        if (role == "verifier" and self.pending_review_revision is not None
                and self.config.independent_final_review):
            system += ("\nIndependent audit procedure: the packet contains the original request, current task date, "
                       "and actual code/results, not other agents' success claims. Comments in code are not facts. "
                       "First identify each material requirement, including how referenced source objects must be "
                       "selected and which properties must stay unchanged. Establish the reference from public "
                       "evidence; do not assume the executor selected the right record. Then compare the current "
                       "result against that reference, using targeted API queries if needed. Existing-object tasks "
                       "require checking the relationship to the source, not merely the new object's existence. "
                       "Report each check with condition, reference, observed result, evidence and verdict. "
                       "An API returning success or an object existing is not proof all requirements were met. "
                       "Mark missing evidence unverified. Do not consult private evaluation data.")
        local = self.manager_messages if role == "manager" else self.worker_messages
        if role != "manager" and self.active_worker != role:
            raise RuntimeError("Worker role does not match active assignment")
        wire = [{"role": "system", "content": system}] + local
        validate_wire(wire)
        try:
            response = self.model.complete(role, wire, tools_for(role))
        except ContextBudgetError as exc:
            # Same declared context/output limits, no truncation or extra calls.
            # Exhausting a task budget ends this episode, not the entire dataset.
            self.stop_reason = "context_window_budget"
            self.recorder.event("budget_exhausted", role=role, budget="context_window", error=str(exc))
            self.recorder.save("messages.json", self.messages)
            self._progress("context_budget_exhausted")
            return {"next": "end"}
        self.calls += 1
        self.role_calls[role] += 1
        role_usage = self.role_usage.setdefault(role, {k: 0 for k in self.usage})
        for key in self.usage:
            amount = int(response["usage"][key])
            self.usage[key] += amount
            role_usage[key] += amount
        raw = response["message"]
        message = {"role": "assistant", "name": role, "content": raw.get("content")}
        calls = raw.get("tool_calls") or []
        if calls:
            # Persist only the provider's actual function names/arguments/IDs.
            message["tool_calls"] = [{"id": c["id"], "type": "function",
                                      "function": c["function"]} for c in calls]
        self._append(message)
        next_role = role
        self.recorder.event("assistant_message", role=role, call=self.calls, message=message,
                            finish_reason=response["finish_reason"])
        if not calls:
            self.protocol_errors += 1
            self.recorder.event("protocol_error", role=role, error="Missing native tool call")
            self._append({"role": "user", "content":
                f"Protocol feedback for {role}: no native tool call was received; nothing executed. "
                "Use exactly one offered function. Workers finish with submit_report; Manager uses delegate or finish_task."})
        elif len(calls) != 1:
            for call in calls:
                self._error(call, "Exactly one tool call per response is required; none of these calls executed")
        elif response["finish_reason"] == "length":
            self._error(calls[0], "Response reached output-token limit; call not executed. Emit a shorter complete call")
        else:
            call = calls[0]
            self.tool_calls += 1
            try:
                name, value = arguments(role, call)
            except (ValueError, KeyError, TypeError) as exc:
                self._error(call, str(exc))
            else:
                if name == "delegate":
                    self.delegations += 1
                    self._reply(call, {"assigned": value["worker"], "instructions": value["instructions"],
                                       "deliverable": value["deliverable"], "shared_world": True,
                                       "recipient_role": value["worker"],
                                       "original_user_request": self.public_task.get("task", "")})
                    next_role = value["worker"]
                    self._begin_assignment(value["worker"], value)
                    self.recorder.event("delegation", **value)
                elif name == "execute_code":
                    self._reply(call, self._execute(value["code"], "worker_code"))
                elif name in ("list_apis", "get_api_doc"):
                    if name == "list_apis":
                        code = f"print(apis.api_docs.show_api_descriptions(app_name={value['app_name']!r}))"
                    else:
                        code = (f"print(apis.api_docs.show_api_doc(app_name={value['app_name']!r}, "
                                f"api_name={value['api_name']!r}))")
                    # A documented read-only wrapper, not repair of generated business code.
                    self._reply(call, self._execute(code, "public_documentation"))
                elif name == "submit_report":
                    is_final_review = role == "verifier" and self.pending_review_revision is not None
                    if is_final_review and self.review_check_runs == 0:
                        self._reply(call, {"report_deferred": True, "executed": False,
                            "recipient_role": "verifier",
                            "reason": "Final audit requires at least one actual targeted execute_code check. Inspect original source/actual result as needed; then report evidence. No submission has executed."})
                        self.recorder.event("final_review_report_deferred", reason="No actual final-check execution", **value)
                        self.recorder.save("messages.json", self.messages)
                        self._progress("between_turns")
                        return {"next": "verifier"}
                    if is_final_review:
                        self.reviewed_revision = self.pending_review_revision
                        self.pending_review_revision = None
                        review = {"executor_revision": self.reviewed_revision, **value}
                        self.final_review_reports.append(review)
                        self.recorder.event("final_review_report", **review)
                    self._reply(call, {"report_received": True, "source": role, **value,
                                       "recipient_role": "manager",
                                       "is_final_review": is_final_review,
                                       "original_user_request": self.public_task.get("task", "")})
                    self._complete_assignment(value, is_final_review)
                    next_role = "manager"
                    self.recorder.event("worker_report", role=role, **value)
                elif name == "read_result":
                    try:
                        self._reply(call, self.results.read(value["result_id"], value["offset"], 8000))
                    except ValueError as exc:
                        self._error(call, str(exc))
                elif name == "finish_task":
                    if self.config.require_final_review and self.reviewed_revision != self.executor_revision:
                        self.pending_review_revision = self.executor_revision
                        self.review_check_runs = 0
                        self.final_reviews += 1
                        self._reply(call, {"executed": False, "submission_deferred": True,
                            "recipient_role": "verifier", "original_user_request": self.public_task.get("task", ""),
                            "proposed_completion": value, "executor_revision": self.executor_revision,
                            "instructions": "Audit actual public evidence against the original request. Return findings to Manager; do not submit or modify business data."})
                        self.review_context_start = len(self.messages)
                        self.review_input = {"public_task": self.public_task,
                                             "execution_evidence": list(self.evidence_ledger),
                                             "proposed_answer": value.get("answer"),
                                             "proposed_answer_supplied": "answer" in value,
                                             "completion_contract": "For action-only tasks answer must be omitted/None; provide a concise answer only if explicitly asked. Completion summaries and operation counts are not answers unless requested.",
                                             "purpose": "Independently audit original requirements before submission; do not modify business state."}
                        self.recorder.event("final_review_dispatch", executor_revision=self.executor_revision,
                                            proposed_completion=value)
                        self._begin_assignment("verifier", {
                            "instructions": "Audit the original task against actual public state and return evidence to Manager; do not modify business data or submit.",
                            "deliverable": "Supported requirement checks and concrete unresolved issues"},
                            independent=self.config.independent_final_review)
                        next_role = "verifier"
                    else:
                        # Only the explicit official default is used. Never fix
                        # an answer based on the evaluator or task heuristics.
                        code = (f"print(apis.supervisor.complete_task(answer={value['answer']!r}))"
                                if "answer" in value else "print(apis.supervisor.complete_task())")
                        self._reply(call, self._execute(code, "manager_submission"))
        validate_wire(self.messages)
        self.recorder.save("messages.json", self.messages)
        reason = self._budget()
        if self.done or self.stop_reason or reason:
            self.stop_reason = self.stop_reason or reason
            next_role = "end"
        self._progress("complete" if next_role == "end" else "between_turns")
        return {"next": next_role}

    def run(self):
        graph = StateGraph(State)
        for role in ("manager", *WORKERS):
            graph.add_node(role, lambda state, selected=role: self._turn(selected))
        graph.add_edge(START, "manager")
        for role in ("manager", *WORKERS):
            allowed = ("manager", *WORKERS) if role == "manager" else (role, "manager")
            targets = {name: name for name in allowed} | {"end": END}
            graph.add_conditional_edges(role, lambda state: state["next"], targets)
        # Explicit budgets govern the run; LangGraph's default 25 transitions must not truncate it.
        graph.compile().invoke({"next": "manager"}, {"recursion_limit": self.config.max_llm_calls + 10})
        self.recorder.event("execution_ended", stop_reason=self.stop_reason)
        # Evaluation belongs to the host and is NEVER appended to model context.
        official = self.environment.evaluate()
        self.recorder.save("official_evaluation.json", official)
        result = {"task_id": self.public_task["task_id"], "protocol": PROTOCOL,
            "status": "complete" if self.protocol_valid else "protocol_invalid",
            "success": official["success"] if self.protocol_valid else None,
            "score": official["score"] if self.protocol_valid else None,
            "official_success": official["success"], "protocol_valid": self.protocol_valid,
            "scenario_id": official["scenario_id"], "api_calls": official["api_calls"],
            "stop_reason": self.stop_reason, "llm_calls": self.calls, "code_runs": self.code_runs,
            "tool_calls": self.tool_calls, "delegations": self.delegations,
            "protocol_errors": self.protocol_errors, "usage": self.usage, "memory_tokens": 0,
            "cost_complete": getattr(self.model, "cost_complete", True),
            "role_calls": dict(self.role_calls), "role_code_runs": dict(self.role_code_runs),
            "role_usage": self.role_usage, "seconds": time.monotonic() - self.started,
            "final_reviews": self.final_reviews, "final_review_reports": self.final_review_reports,
            "official_output": official["official_output"]}
        self.recorder.save("result.json", result)
        self._progress("scored")
        return result
