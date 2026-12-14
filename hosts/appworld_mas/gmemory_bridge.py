"""Original G-Memory as an external component; the Vanilla Team stays unchanged."""
import copy
import json
import os
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
INTEGRATION_ROOT = Path(
    os.environ.get(
        "GMEMORY_INTEGRATION_ROOT",
        str(REPO_ROOT / "integration"),
    )
).resolve()
GMEMORY_ROOT = Path(
    os.environ.get(
        "GMEMORY_ROOT",
        str(REPO_ROOT / "third_party" / "GMemory"),
    )
).resolve()
HF_CACHE = Path(
    os.environ.get("GMEMORY_HF_CACHE", str(REPO_ROOT / ".cache" / "hf"))
).resolve()
MEMORY_ROLES = ("manager", "analyst", "executor", "verifier")
MEMORY_SETTINGS = {"successful_topk": 1, "failed_topk": 0, "insight_topk": 3,
                   "threshold": 0.0, "role_projector": False,
                   "embedding": "sentence-transformers/all-MiniLM-L6-v2",
                   "feedback": "Official terminal success bit only; no test details or gold answers",
                   "order": "Official manifest order, one shared memory, empty initial memory"}


def prepare_dependencies(endpoint):
    if not (GMEMORY_ROOT / "mas").is_dir():
        raise FileNotFoundError(
            "G-Memory was not found at "
            f"{GMEMORY_ROOT}. Run scripts/setup_gmemory.sh or set GMEMORY_ROOT."
        )
    HF_CACHE.mkdir(parents=True, exist_ok=True)
    os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HOME=str(HF_CACHE),
        HUGGINGFACE_HUB_CACHE=str(HF_CACHE / "hub"),
        HF_HUB_OFFLINE=os.environ.get("HF_HUB_OFFLINE", "1"),
        TRANSFORMERS_OFFLINE=os.environ.get("TRANSFORMERS_OFFLINE", "1"),
        GMEMORY_EMBEDDING_DEVICE=os.environ.get(
            "GMEMORY_EMBEDDING_DEVICE", "cpu"
        ),
        OPENAI_API_KEY=os.environ.get("OPENAI_API_KEY", "EMPTY"),
        OPENAI_API_BASE=endpoint, VLLM_BASE_URL=endpoint, OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", ANONYMIZED_TELEMETRY="False")
    for repository in (INTEGRATION_ROOT, GMEMORY_ROOT):
        if str(repository) not in sys.path:
            sys.path.insert(0, str(repository))
    from gmemory_integration.memory import preload_gmemory_dependencies
    preload_gmemory_dependencies(GMEMORY_ROOT)


class MemoryModel:
    """Inject historical text into the system prompt, never into live tool history."""
    def __init__(self, model, blocks):
        self.model, self.blocks = model, blocks

    @property
    def cost_complete(self):
        return self.model.cost_complete

    def complete(self, role, messages, tools):
        wire = copy.deepcopy(messages)
        if wire[0]["role"] != "system":
            raise ValueError("G-Memory injection requires the original system prompt")
        if self.blocks.get(role):
            wire[0]["content"] = wire[0]["content"].replace(
                "No cross-task memory is present in this baseline.",
                "This run may supply historical cross-task memory as reference, not current execution evidence.")
            wire[0]["content"] += "\n\n" + self.blocks[role]
        return self.model.complete(role, wire, tools)

    def close(self):
        self.model.close()


def memory_states(directory, success):
    """Observed assistant graph + actual code/output states; evaluation is excluded."""
    from gmemory_integration.adapters.base import MemoryState, final_observation
    from gmemory_integration.topology import TraceNode
    directory = Path(directory)
    states, nodes, started = [], [], {}
    serial = 0
    for line in (directory / "events.jsonl").read_text().splitlines():
        event = json.loads(line)
        kind = event["event"]
        if kind == "assistant_message":
            serial += 1
            nodes.append(TraceNode(f"node-{serial}", event["role"],
                json.dumps(event["message"], ensure_ascii=False),
                (nodes[-1].key,) if nodes else ()))
        elif kind == "protocol_error":
            if not nodes:
                serial += 1
                nodes = [TraceNode(f"node-{serial}", event["role"], event["error"])]
            states.append(MemoryState("control_error", tuple(nodes), "ProtocolFailure[]",
                json.dumps({"executed": False, "error": event["error"]}),
                metadata={"source_role": event["role"], "environment_actions": 0,
                          "executed": False}))
            nodes = []
        elif kind == "execute_started":
            if event["code_run"] in started:
                raise ValueError("Duplicate execution start in committed trace")
            started[event["code_run"]] = event
        elif kind == "execute_finished":
            prior = started.pop(event["code_run"])
            result_id = event["result_id"]
            if not result_id.startswith("result_") or not result_id[7:].isdigit():
                raise ValueError("Invalid public result identifier")
            output = json.loads((directory / "public_results" / f"{result_id}.json").read_text())["text"]
            states.append(MemoryState("environment", tuple(nodes),
                "execute_code[" + json.dumps({"code": prior["code"]}, ensure_ascii=False) + "]",
                output, metadata={"source_role": prior["role"], "origin": prior["origin"],
                                  "environment_actions": 1, "executed": True}))
            nodes = []
    if started:
        raise ValueError("Incomplete environment execution must not enter memory")
    if not nodes:
        nodes = [TraceNode(f"node-{serial + 1}", "manager", "Task ended; terminal outcome recorded externally.")]
    states.append(MemoryState("terminal", tuple(nodes), "Finish[]",
        final_observation(success=success), reward=float(success)))
    return states


class GMemorySession:
    def __init__(self, config, directory, audit_folder):
        from openai import OpenAI
        import httpx
        from gmemory_integration.memory import GMemoryBackend
        from gmemory_integration.travelplanner_memory import AuditedMemoryLLM
        self.client = OpenAI(base_url=config.base_url, api_key="EMPTY", timeout=120,
            max_retries=0, http_client=httpx.Client(timeout=120, trust_env=False))
        self.backend = GMemoryBackend(repo=GMEMORY_ROOT, working_dir=directory,
            roles=MEMORY_ROLES, model=config.model,
            embedding_model=MEMORY_SETTINGS["embedding"], use_projector=False)
        self.backend.memory.preserve_trajectory_numbers = True
        self.backend.memory.llm_model.client.close()
        self.llm = AuditedMemoryLLM(self.client, audit_folder, config.seed)
        self.backend.memory.llm_model = self.llm
        self.backend.memory.insights_layer.llm_model = self.llm

    def retrieve(self, task, recorder, expected_size):
        if self.backend.size != expected_size:
            raise ValueError("G-Memory size differs from the committed task prefix")
        self.llm.folder = recorder.directory
        self.llm.usage = dict(prompt_tokens=0, completion_tokens=0, total_tokens=0, calls=0)
        self.backend.begin(task, task_label="AppWorld cross-application API task")
        retrieved = self.backend.retrieve(task, successful_topk=1, failed_topk=0,
                                          insight_topk=3, threshold=0.0)
        recorder.save("retrieved_memory.json", {"source_prefix_size": expected_size,
                                               **retrieved.summary()})
        recorder.save("injected_memory.json", retrieved.blocks_by_role)
        return retrieved.blocks_by_role

    def commit(self, task, success, recorder, expected_size):
        from gmemory_integration.adapters.base import task_feedback
        from .prompts import system_prompt
        states = memory_states(recorder.directory, success)
        self.backend.commit_states(question=task, states=states,
            prompts_by_role={role: system_prompt(role) for role in MEMORY_ROLES},
            predicted_answer=None, gold_answer="", em=float(success), f1=float(success),
            success=success, task_feedback=task_feedback(success=success))
        if self.backend.size != expected_size + 1:
            raise ValueError("G-Memory update did not commit exactly one task")
        recorder.save("memory_states.json", self.backend.last_state_records)
        recorder.save("memory_trace_budget.json", self.backend.last_trace_summary)
        return dict(self.llm.usage)

    def close(self):
        self.client.close()
