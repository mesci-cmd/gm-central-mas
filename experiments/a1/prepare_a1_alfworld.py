#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np
import requests


EMBEDDING_URL = os.environ.get(
    "EMBEDDING_BASE_URL", "http://127.0.0.1:8002/v1"
)
EMBEDDING_MODEL = os.environ.get(
    "EMBEDDING_MODEL", "Qwen/Qwen3-Embedding-0.6B"
)


def read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def goal(text: str) -> str:
    match = re.search(r"Your task is to:\s*(.*)", text or "", re.I | re.S)
    value = match.group(1) if match else (text or "")
    return " ".join(value.split())


def task_family(text: str) -> str:
    lower = text.lower()
    if "look at" in lower or "examine" in lower:
        return "look_at_obj_in_light"
    if "clean" in lower:
        return "pick_clean_then_place"
    if "heat" in lower:
        return "pick_heat_then_place"
    if "cool" in lower:
        return "pick_cool_then_place"
    if "two " in lower or "some " in lower:
        return "multi_object_or_pick_two"
    if "put " in lower:
        return "pick_and_place"
    return "general"


def embed(texts: list[str]) -> np.ndarray:
    response = requests.post(
        f"{EMBEDDING_URL}/embeddings",
        json={"model": EMBEDDING_MODEL, "input": texts},
        timeout=300,
    )
    response.raise_for_status()
    data = sorted(response.json()["data"], key=lambda item: item["index"])
    vectors = np.asarray([item["embedding"] for item in data], dtype=np.float32)
    if len(vectors) != len(texts):
        raise RuntimeError("Embedding response length mismatch")
    return vectors / np.maximum(
        np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12
    )


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--history-bank", type=Path, required=True)
    parser.add_argument("--a0-predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    bank_root = args.history_bank.parent.resolve()
    histories = [
        row
        for row in read_jsonl(args.history_bank)
        if row.get("benchmark") == "alfworld"
        and row.get("source_split") == "train"
        and row.get("official_success") is True
    ]
    if not histories:
        raise RuntimeError("No successful ALFWorld train histories")

    history_texts = []
    for row in histories:
        path = bank_root / row["full_text_path"]
        if not path.exists():
            raise FileNotFoundError(path)
        actual_sha = sha256(path)
        if actual_sha != row["full_text_sha256"]:
            raise RuntimeError(f"History checksum mismatch: {path}")
        history_texts.append(goal(row.get("task_description", "")))

    histories_by_id = {row["history_trace_id"]: row for row in histories}
    history_index = {
        row["history_trace_id"]: index for index, row in enumerate(histories)
    }
    history_vectors = embed(history_texts)

    current = [
        row for row in read_jsonl(args.a0_predictions)
        if row.get("status") == "complete"
    ]
    current = sorted(current, key=lambda row: row["task_id"])
    current_goals = [goal(row.get("task_description", "")) for row in current]
    current_vectors = embed(current_goals)

    tasks = []
    for row, text, vector in zip(current, current_goals, current_vectors):
        family = task_family(text)
        candidates = [
            history
            for history in histories
            if history.get("task_family") == family
        ]
        if not candidates:
            candidates = histories
        scores = [
            (
                float(
                    np.dot(
                        vector,
                        history_vectors[history_index[history["history_trace_id"]]],
                    )
                ),
                history,
            )
            for history in candidates
        ]
        score, selected = max(
            scores,
            key=lambda item: (item[0], item[1]["history_trace_id"]),
        )
        tasks.append(
            {
                "current_task_id": row["task_id"],
                "current_task_description": row.get("task_description"),
                "current_goal": text,
                "task_family": family,
                "history_trace_id": selected["history_trace_id"],
                "history_source_task_id": selected["source_task_id"],
                "history_source_split": selected["source_split"],
                "history_official_success": selected["official_success"],
                "retrieval_score": score,
                "retrieval_method": "same_family_qwen_embedding_top1",
                "candidate_count": len(candidates),
                "full_text_path": str(bank_root / selected["full_text_path"]),
                "full_text_sha256": selected["full_text_sha256"],
                "full_token_count": selected["full_token_count"],
                "shared_by_roles": ["manager", "executor"],
            }
        )

    payload = {
        "schema_version": "a1_alfworld_full_shared_v1",
        "method": "A1_full_shared",
        "benchmark": "alfworld",
        "history_bank": str(args.history_bank.resolve()),
        "history_bank_sha256": sha256(args.history_bank),
        "history_success_count": len(histories),
        "current_predictions": str(args.a0_predictions.resolve()),
        "task_count": len(tasks),
        "uses_role_snapshots": False,
        "selection_inputs": "current public task description and H0 train successes only",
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
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
