#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import requests


EMBEDDING_URL = os.environ.get(
    "EMBEDDING_BASE_URL", "http://127.0.0.1:8002/v1"
)
EMBEDDING_MODEL = os.environ.get(
    "EMBEDDING_MODEL", "Qwen/Qwen3-Embedding-0.6B"
)
INJECTION_HEADER = """

# A1 shared historical full trajectory
This A1 condition adds one shared cross-task historical trajectory to every role.
This supersedes the baseline note that no cross-task memory is present. The
following is one complete successful H0 train trajectory. It is historical
reference material, not current environment evidence.

"""


def read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def embed(texts: list[str]) -> np.ndarray:
    vectors = []
    for start in range(0, len(texts), 16):
        response = requests.post(
            f"{EMBEDDING_URL}/embeddings",
            json={
                "model": EMBEDDING_MODEL,
                "input": texts[start : start + 16],
            },
            timeout=300,
        )
        response.raise_for_status()
        data = sorted(
            response.json()["data"],
            key=lambda item: item["index"],
        )
        vectors.extend(item["embedding"] for item in data)
    matrix = np.asarray(vectors, dtype=np.float32)
    if len(matrix) != len(texts):
        raise RuntimeError("Embedding response length mismatch")
    return matrix / np.maximum(
        np.linalg.norm(matrix, axis=1, keepdims=True),
        1e-12,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--history-bank", type=Path, required=True)
    parser.add_argument("--a0-root", type=Path, required=True)
    parser.add_argument("--a0-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from appworld_mas.config import Config
    from appworld_mas.llm import tokenizer_messages
    from appworld_mas.prompts import system_prompt
    from appworld_mas.protocol import tools_for
    from transformers import AutoTokenizer

    bank_root = args.history_bank.parent.resolve()
    histories = [
        row
        for row in read_jsonl(args.history_bank)
        if row.get("benchmark") == "appworld"
        and row.get("source_split") == "train"
        and row.get("official_success") is True
    ]
    if not histories:
        raise RuntimeError("No successful AppWorld train histories")

    history_texts = []
    for row in histories:
        path = bank_root / row["full_text_path"]
        if not path.exists():
            raise FileNotFoundError(path)
        if sha256(path) != row["full_text_sha256"]:
            raise RuntimeError(f"History checksum mismatch: {path}")
        history_texts.append(path.read_text(encoding="utf-8"))
    history_vectors = embed(
        [row.get("task_description", "") for row in histories]
    )

    config_payload = json.loads(
        args.a0_config.read_text(encoding="utf-8")
    )["config"]
    config = Config(**config_payload)
    tokenizer = AutoTokenizer.from_pretrained(
        config.tokenizer_path,
        local_files_only=True,
    )
    tools = tools_for("manager")

    task_ids = json.loads(
        args.a0_config.read_text(encoding="utf-8")
    )["task_ids"]
    if len(task_ids) != 168 or len(set(task_ids)) != 168:
        raise ValueError("AppWorld A0 must contain 168 unique test_normal tasks")

    public_tasks = []
    for task_id in task_ids:
        path = (
            args.a0_root
            / "tasks"
            / task_id
            / "attempt_001"
            / "public_task.json"
        )
        if not path.exists():
            raise FileNotFoundError(path)
        public_tasks.append(json.loads(path.read_text(encoding="utf-8")))
    current_vectors = embed(
        [task.get("task", "") for task in public_tasks]
    )

    def input_tokens(public_task: dict, history_text: str) -> int:
        system = system_prompt("manager") + INJECTION_HEADER + history_text
        wire = [
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": json.dumps(public_task, ensure_ascii=False),
            },
        ]
        encoded = tokenizer.apply_chat_template(
            tokenizer_messages(wire),
            tools=tools,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        token_ids = (
            encoded["input_ids"]
            if hasattr(encoded, "keys")
            else encoded
        )
        return len(token_ids)

    tasks = []
    for public_task, vector in zip(public_tasks, current_vectors):
        ranked = sorted(
            (
                (
                    float(
                        np.dot(
                            vector,
                            history_vectors[index],
                        )
                    ),
                    history,
                )
                for index, history in enumerate(histories)
            ),
            key=lambda item: (
                -item[0],
                item[1]["history_trace_id"],
            ),
        )
        selected = None
        selected_score = None
        selected_tokens = None
        rejected = []
        for score, history in ranked:
            path = bank_root / history["full_text_path"]
            text = path.read_text(encoding="utf-8")
            prompt_tokens = input_tokens(public_task, text)
            if prompt_tokens + config.max_tokens <= config.context_tokens:
                selected = history
                selected_score = score
                selected_tokens = prompt_tokens
                break
            rejected.append(
                {
                    "history_trace_id": history["history_trace_id"],
                    "initial_manager_prompt_tokens": prompt_tokens,
                }
            )
        if selected is None:
            raise RuntimeError(
                f"No complete AppWorld history fits task "
                f"{public_task['task_id']}"
            )

        path = bank_root / selected["full_text_path"]
        tasks.append(
            {
                "current_task_id": public_task["task_id"],
                "current_task_description": public_task.get("task"),
                "current_datetime": public_task.get("datetime"),
                "history_trace_id": selected["history_trace_id"],
                "history_source_task_id": selected["source_task_id"],
                "history_source_split": selected["source_split"],
                "history_official_success": selected["official_success"],
                "retrieval_score": selected_score,
                "retrieval_method": (
                    "global_qwen_embedding_top1_without_truncation"
                ),
                "candidate_count": len(histories),
                "context_rejected_candidates": rejected,
                "initial_manager_prompt_tokens": selected_tokens,
                "reserved_output_tokens": config.max_tokens,
                "context_tokens": config.context_tokens,
                "initial_context_fits": True,
                "full_text_path": str(path.resolve()),
                "full_text_sha256": selected["full_text_sha256"],
                "full_token_count": selected["full_token_count"],
                "shared_by_roles": [
                    "manager",
                    "analyst",
                    "executor",
                    "verifier",
                ],
            }
        )

    payload = {
        "schema_version": "a1_appworld_full_shared_v1",
        "method": "A1_full_shared",
        "benchmark": "appworld",
        "split": "test_normal",
        "history_bank": str(args.history_bank.resolve()),
        "history_bank_sha256": sha256(args.history_bank),
        "history_success_count": len(histories),
        "current_predictions": str(
            (args.a0_root / "predictions.jsonl").resolve()
        ),
        "task_count": len(tasks),
        "uses_role_snapshots": False,
        "selection_inputs": (
            "current public task descriptions and H0 train successes only"
        ),
        "frozen": True,
        "tasks": tasks,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "tasks": len(tasks),
                "history_successes": len(histories),
                "unique_histories": len(
                    {task["history_trace_id"] for task in tasks}
                ),
                "max_initial_manager_prompt_tokens": max(
                    task["initial_manager_prompt_tokens"]
                    for task in tasks
                ),
                "context_rejections": sum(
                    len(task["context_rejected_candidates"])
                    for task in tasks
                ),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
