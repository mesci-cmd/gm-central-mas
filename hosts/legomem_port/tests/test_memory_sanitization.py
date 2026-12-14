from __future__ import annotations

import json
import unittest
from pathlib import Path
from unittest.mock import patch

from legomem_port.memory import (
    MEMORY_SYSTEM_MARKER,
    LegacyMemoryBank,
    MemoryAwareModel,
    MemoryHit,
    MemorySession,
    curate_trajectory,
    render_full_memory,
    sanitize_curated_memory,
)


class FakeBank:
    def validate_runtime_safe(self):
        return None

    def search(self, description, k=5):
        return [
            MemoryHit(
                {
                    "memory_id": "alfworld-train-1",
                    "task_description": "examine soapbar with cabinet",
                    "high_level_plan": "find and examine the requested object",
                    "subtasks": [
                        {
                            "agent": "executor",
                            "description": "search the room",
                            "steps": "act tool: go to cabinet",
                            "observations": "the object is visible",
                        }
                    ],
                },
                0.9,
            )
        ]


class MemorySanitizationTests(unittest.TestCase):
    def test_curation_removes_answers_and_neutralizes_tool_syntax(self):
        raw = json.dumps(
            {
                "high_level_plan": "executor uses act({'action': 'go to desk 1'})",
                "subtasks": [
                    {
                        "agent": "executor",
                        "description": "find soapbar 1 near cabinet 2",
                        "steps": "act({'action': 'take soapbar 1'})",
                        "observations": "soapbar 1 is on cabinet 2",
                    }
                ],
                "final_answer": "Task completed successfully",
                "reflections": "The task is already complete",
            }
        )
        captured_prompt = {}

        def fake_chat(messages, max_tokens=4096):
            captured_prompt["text"] = messages[0]["content"]
            return f"<start>{raw}<end>"

        with patch("legomem_port.memory.chat", side_effect=fake_chat):
            memory = curate_trajectory(
                benchmark="alfworld",
                task_id="train-1",
                task_description=(
                    "You are in a room with desk 1. "
                    "Your task is to: put a clean soapbar 1 in cabinet 2."
                ),
                trajectory_text="successful actions",
            )

        self.assertIn("Do not output final_answer", captured_prompt["text"])
        self.assertIn("Remove all environment object identifiers", captured_prompt["text"])
        self.assertNotIn("final_answer", memory)
        self.assertNotIn("reflections", memory)
        self.assertEqual(memory["task_description"], "put a clean soapbar in cabinet.")
        serialized = json.dumps(memory)
        self.assertNotIn("soapbar 1", serialized)
        self.assertNotIn("cabinet 2", serialized)
        self.assertNotIn("act(", serialized)
        self.assertNotIn("<action>", serialized)

    def test_sanitize_rejects_empty_subtasks(self):
        with self.assertRaisesRegex(ValueError, "at least one valid subtask"):
            sanitize_curated_memory(
                {"high_level_plan": "plan", "subtasks": []},
                benchmark="alfworld",
            )

    def test_render_never_reinjects_completion_fields(self):
        rendered = render_full_memory(
            [
                MemoryHit(
                    {
                        "memory_id": "m1",
                        "task_description": "put soapbar in cabinet",
                        "high_level_plan": "find then place",
                        "subtasks": [
                            {
                                "agent": "executor",
                                "description": "take soapbar",
                                "steps": "act tool: take soapbar",
                                "observations": "object taken",
                            }
                        ],
                        "final_answer": "Task completed",
                        "reflections": "Everything is complete",
                    },
                    0.9,
                )
            ]
        )
        self.assertNotIn("Final answer", rendered)
        self.assertNotIn("Reflections", rendered)
        self.assertNotIn("Task completed", rendered)

    def test_each_role_assignment_is_retrieved_and_audited_once(self):
        session = MemorySession(FakeBank())
        session.begin_task("examine soapbar")
        manager_first = session.memory_for("manager", [])
        manager_second = session.memory_for("manager", [])
        self.assertEqual(manager_first, manager_second)

        assignment = {
            "worker": "executor",
            "instructions": "find and take soapbar",
            "deliverable": "object held",
        }
        worker_messages = [
            {
                "role": "user",
                "content": json.dumps(
                    {"assignment": assignment},
                    ensure_ascii=False,
                ),
            }
        ]
        selected = [
            {
                "agent": "executor",
                "description": "take the object",
                "steps": "act tool: take soapbar",
                "observations": "object taken",
                "source_memory_id": "alfworld-train-1",
            }
        ]
        with patch(
            "legomem_port.memory.select_subtasks",
            return_value=selected,
        ) as selector:
            first = session.memory_for("executor", worker_messages)
            session.current_app = "different-app"
            second = session.memory_for("executor", worker_messages)
            self.assertEqual(first, second)
            self.assertEqual(selector.call_count, 1)

            assignment["instructions"] = "place the object"
            worker_messages[0]["content"] = json.dumps(
                {"assignment": assignment},
                ensure_ascii=False,
            )
            session.memory_for("executor", worker_messages)
            self.assertEqual(selector.call_count, 2)

        self.assertEqual(
            [item["injection"] for item in session.audit],
            ["manager", "executor", "executor"],
        )

    def test_memory_is_added_once_to_each_system_prompt(self):
        class FakeModel:
            cost_complete = True

            def __init__(self):
                self.calls = []

            def complete(self, role, messages, tools):
                self.calls.append(messages)
                return {
                    "message": {"role": "assistant", "content": "ok"},
                    "usage": {
                        "prompt_tokens": 1,
                        "completion_tokens": 1,
                        "total_tokens": 2,
                    },
                    "finish_reason": "stop",
                }

            def close(self):
                return None

        session = MemorySession(FakeBank())
        session.begin_task("examine soapbar")
        model = FakeModel()
        wrapper = MemoryAwareModel(model, session)
        messages = [{"role": "system", "content": "base prompt"}]
        wrapper.complete("manager", messages, [])
        wrapper.complete("manager", messages, [])

        for call in model.calls:
            content = call[0]["content"]
            self.assertIn(MEMORY_SYSTEM_MARKER, content)
            self.assertEqual(content.count(MEMORY_SYSTEM_MARKER), 1)
        self.assertEqual(len(session.audit), 1)

    def test_legacy_bank_is_rejected(self):
        fixture = Path(__file__).parent / "legacy_bank"
        bank = LegacyMemoryBank(fixture)
        with self.assertRaisesRegex(RuntimeError, "unsafe legacy format"):
            bank.validate_runtime_safe()


if __name__ == "__main__":
    unittest.main()
