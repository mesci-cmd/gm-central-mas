from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable


def preload_gmemory_dependencies(repo: Path) -> None:
    """Validate and expose the pinned upstream G-Memory checkout."""

    repo = Path(repo).resolve()
    if not (repo / "mas" / "memory" / "mas_memory" / "GMemory.py").is_file():
        raise FileNotFoundError(
            f"{repo} is not a G-Memory checkout. "
            "Run scripts/setup_gmemory.sh or set GMEMORY_ROOT."
        )
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))


@dataclass
class RetrievalResult:
    successful: list[str]
    failed: list[str]
    insights: list[str]
    blocks_by_role: dict[str, str]
    source_size: int

    def summary(self) -> dict[str, Any]:
        return {
            "successful_trajectories": len(self.successful),
            "failed_trajectories": len(self.failed),
            "insights": len(self.insights),
            "roles_injected": sorted(
                role for role, block in self.blocks_by_role.items() if block
            ),
            "source_size": self.source_size,
        }


class _MemoryLLM:
    """Minimal callable wrapper around one OpenAI-compatible client."""

    def __init__(self, client, model: str):
        self.client = client
        self.model = model

    def __call__(
        self,
        messages,
        temperature: float = 0.1,
        max_tokens: int = 512,
        stop_strs=None,
        num_comps: int = 1,
        **_,
    ) -> str:
        wire = [
            {
                "role": item["role"] if isinstance(item, dict) else item.role,
                "content": (
                    item.get("content", "")
                    if isinstance(item, dict)
                    else (item.content or "")
                ),
            }
            for item in messages
        ]
        response = self.client.chat.completions.create(
            model=self.model,
            messages=wire,
            temperature=temperature,
            max_tokens=max_tokens,
            stop=stop_strs,
            n=num_comps,
        )
        return response.choices[0].message.content or ""

    def close(self) -> None:
        self.client.close()


class GMemoryBackend:
    """Thin, auditable adapter around the unmodified upstream G-Memory class."""

    def __init__(
        self,
        *,
        repo: Path,
        working_dir: Path,
        roles: Iterable[str],
        model: str,
        embedding_model: str,
        use_projector: bool,
    ):
        preload_gmemory_dependencies(repo)
        from openai import OpenAI

        from mas.memory.common import AgentMessage, MASMessage
        from mas.memory.mas_memory.GMemory import GMemory
        from mas.utils import EmbeddingFunc

        self._AgentMessage = AgentMessage
        self._MASMessage = MASMessage
        self.roles = tuple(roles)
        self.use_projector = bool(use_projector)
        self.model = model
        self.working_dir = Path(working_dir).resolve()
        self.working_dir.mkdir(parents=True, exist_ok=True)
        self.client = OpenAI(
            base_url=os.environ["OPENAI_API_BASE"],
            api_key=os.environ.get("OPENAI_API_KEY", "EMPTY"),
            timeout=120,
            max_retries=0,
        )
        namespace = self.working_dir.name
        global_config = {
            "working_dir": str(self.working_dir.parent),
            "hop": 1,
            "start_insights_threshold": 5,
            "rounds_per_insights": 5,
            "insights_point_num": 5,
        }
        self.memory = GMemory(
            namespace=namespace,
            global_config=global_config,
            llm_model=_MemoryLLM(self.client, model),
            embedding_func=EmbeddingFunc(embedding_model),
        )
        self.last_state_records: list[dict[str, Any]] = []
        self.last_trace_summary: dict[str, Any] = {}
        self.current_task: str | None = None

    @property
    def size(self) -> int:
        return int(self.memory.memory_size)

    def begin(self, task: str, task_label: str = "") -> None:
        self.current_task = task
        self.last_trace_summary = {"task_label": task_label}

    @staticmethod
    def _message_text(message) -> str:
        task = message.task_description or message.task_main or ""
        trajectory = message.task_trajectory or ""
        return f"Task:\n{task}\n\nWorkflow:\n{trajectory}".strip()

    def retrieve(
        self,
        query: str,
        *,
        successful_topk: int,
        failed_topk: int,
        insight_topk: int,
        threshold: float,
    ) -> RetrievalResult:
        if self.size == 0:
            return RetrievalResult(
                successful=[],
                failed=[],
                insights=[],
                blocks_by_role={role: "" for role in self.roles},
                source_size=0,
            )
        successful, failed, insights = self.memory.retrieve_memory(
            query,
            successful_topk=successful_topk,
            failed_topk=failed_topk,
            insight_topk=insight_topk,
            threshold=threshold,
        )
        success_text = [
            self._message_text(message) for message in successful
        ]
        failure_text = [self._message_text(message) for message in failed]
        sections = [
            "# Retrieved G-Memory history",
            (
                "The following content is historical reference from earlier "
                "tasks, not evidence about the current environment."
            ),
        ]
        for index, text in enumerate(success_text, 1):
            sections.extend(
                [f"## Relevant successful trajectory {index}", text]
            )
        for index, text in enumerate(failure_text, 1):
            sections.extend(
                [f"## Relevant failed trajectory {index}", text]
            )
        if insights:
            sections.append("## General insights")
            sections.extend(
                f"{index}. {insight}"
                for index, insight in enumerate(insights, 1)
            )
        block = "\n\n".join(sections)
        blocks = {role: block for role in self.roles}
        if self.use_projector:
            for role in self.roles:
                projected = self.memory.project_insights(insights, role=role)
                projected_block = block + "\n\n## Role-specific insights\n" + "\n".join(
                    f"- {item}" for item in projected
                )
                blocks[role] = projected_block
        return RetrievalResult(
            successful=success_text,
            failed=failure_text,
            insights=insights,
            blocks_by_role=blocks,
            source_size=self.size,
        )

    def commit_states(
        self,
        *,
        question: str,
        states,
        prompts_by_role: dict[str, str],
        predicted_answer=None,
        gold_answer: str = "",
        em: float = 0.0,
        f1: float = 0.0,
        success: bool = False,
        task_feedback: str = "",
    ) -> None:
        del predicted_answer, gold_answer, em, f1
        message = self._MASMessage(
            task_main=question,
            task_description=question,
            task_trajectory="",
            label=bool(success),
        )
        records: list[dict[str, Any]] = []
        previous_ids: dict[str, str] = {}
        for state in states:
            local_ids: dict[str, str] = {}
            for node in state.nodes:
                upstream = [
                    local_ids.get(key) or previous_ids.get(key)
                    for key in node.upstream
                ]
                upstream = [item for item in upstream if item]
                agent_message = self._AgentMessage(
                    agent_name=node.role,
                    system_instruction=prompts_by_role.get(node.role),
                    message=node.content,
                    extra_fields={"source_node": node.key},
                )
                current_id = message.add_message_to_current_state(
                    agent_message, upstream
                )
                local_ids[node.key] = current_id
            message.move_state(
                state.action,
                state.observation,
                reward=(
                    state.reward
                    if state.reward is not None
                    else (1.0 if success else 0.0)
                ),
                state_kind=state.kind,
                **state.metadata,
            )
            previous_ids = local_ids
            records.append(
                {
                    "kind": state.kind,
                    "action": state.action,
                    "reward": state.reward,
                    "roles": [node.role for node in state.nodes],
                    "metadata": state.metadata,
                }
            )
        if task_feedback:
            message.task_description += f"\n\nOfficial feedback: {task_feedback}"
        self.memory.add_memory(message)
        self.last_state_records = records
        role_counts: dict[str, int] = {}
        for record in records:
            for role in record["roles"]:
                role_counts[role] = role_counts.get(role, 0) + 1
        self.last_trace_summary = {
            "states": len(records),
            "roles": role_counts,
            "success": bool(success),
            "memory_size": self.size,
        }
