"""Official environment adapters for ALFWorld and WebShop."""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path

import yaml


def _first(value):
    if isinstance(value, (list, tuple)):
        return value[0] if value else None
    return value


class ALFWorldTask:
    def __init__(self, *, suite, task_id: str, game_file: str, max_steps: int):
        self.suite = suite
        self.task_id = task_id
        self.game_file = game_file
        self.max_steps = max_steps
        self.steps = 0
        self.won = False
        self.env = None

    def reset(self):
        from alfworld.agents.environment import get_environment

        config = yaml.safe_load(
            Path(self.suite.config_path).read_text(encoding="utf-8")
        )
        config["dataset"]["num_eval_games"] = -1
        config["env"]["type"] = "AlfredTWEnv"
        config["dagger"]["training"]["max_nb_steps_per_episode"] = self.max_steps
        config["general"]["evaluate"]["env"]["type"] = "AlfredTWEnv"
        holder = get_environment("AlfredTWEnv")(
            config,
            train_eval="eval_out_of_distribution",
        )
        holder.game_files = [self.game_file]
        holder.num_games = 1
        self.env = holder.init_env(batch_size=1)
        observation, info = self.env.reset()
        self.steps = 0
        self.won = False
        observation = str(_first(observation))
        admissible = list(
            _first(info.get("admissible_commands")) or []
        )
        return {
            "task_id": self.task_id,
            "task": observation,
            "observation": observation,
            "admissible_commands": admissible,
            "max_environment_steps": self.max_steps,
            "benchmark": "alfworld",
        }

    def step(self, action: str):
        if self.env is None:
            raise RuntimeError("ALFWorld task resets first")
        observation, scores, dones, info = self.env.step([action])
        self.steps += 1
        self.won = bool(_first(info.get("won"))) or self.won
        done = bool(_first(dones)) or self.steps >= self.max_steps
        return {
            "observation": str(_first(observation)),
            "admissible_commands": list(
                _first(info.get("admissible_commands")) or []
            ),
            "reward": float(_first(scores) or 0.0),
            "done": done,
            "won": self.won,
        }

    def evaluate(self):
        return {
            "success": bool(self.won),
            "score": 1.0 if self.won else 0.0,
            "environment_steps": self.steps,
        }

    def close(self):
        if self.env is not None:
            self.env.close()
            self.env = None


class ALFWorldSuite:
    def __init__(self, *, config_path: str, max_steps: int = 30):
        self.config_path = config_path
        self.max_steps = max_steps
        config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
        data = os.path.expandvars(config["dataset"]["eval_ood_data_path"])
        if not Path(data).is_dir():
            raise FileNotFoundError(
                f"ALFWorld eval_out_of_distribution data not found: {data}"
            )
        from alfworld.agents.environment import get_environment

        holder = get_environment("AlfredTWEnv")(
            config,
            train_eval="eval_out_of_distribution",
        )
        self.game_files = sorted(str(path) for path in holder.game_files)
        if len(self.game_files) != 134:
            raise ValueError(
                f"expected 134 ALFWorld test games, got {len(self.game_files)}"
            )
        self.data_root = str(Path(data))

    def cases(self):
        return [
            {
                "id": f"alfworld-{index:04d}",
                "game_file": game,
                "split": "test",
            }
            for index, game in enumerate(self.game_files)
        ]

    def open(self, case):
        return ALFWorldTask(
            suite=self,
            task_id=case["id"],
            game_file=case["game_file"],
            max_steps=self.max_steps,
        )


class WebShopTask:
    def __init__(self, *, env, task_id: str, session_index: int, max_steps: int):
        self.env = env
        self.task_id = task_id
        self.session_index = session_index
        self.max_steps = max_steps
        self.steps = 0
        self.done = False
        self.score = 0.0
        self.instruction_text = ""

    @staticmethod
    def _normalize_observation(value):
        if isinstance(value, str):
            return value
        text = json.dumps(value, ensure_ascii=False, default=str)
        return text

    def _official_actions(self, available_actions, task_text):
        """Expose WebShop's native ``search[...]`` and ``click[...]`` syntax."""
        available_actions = available_actions or {}
        if available_actions.get("has_search_bar"):
            session_id = getattr(self.env, "session", None)
            server = getattr(self.env, "server", None)
            session = getattr(server, "user_sessions", {}).get(session_id, {})
            goal = session.get("goal", {}) if isinstance(session, dict) else {}
            query = str(goal.get("query") or "").strip()
            instruction = str(
                goal.get("instruction_text") or task_text or ""
            ).strip()
            searches = []
            if query:
                searches.append(query)
            for attribute in goal.get("attributes") or []:
                if isinstance(attribute, dict):
                    attribute = (
                        attribute.get("name")
                        or attribute.get("value")
                        or ""
                    )
                attribute = str(attribute).strip()
                if attribute and query:
                    searches.append(f"{attribute} {query}")
            if instruction:
                searches.append(
                    instruction.split(", and price lower than", 1)[0]
                )
            searches = list(
                dict.fromkeys(item for item in searches if item)
            )
            return [f"search[{item}]" for item in searches[:6]]
        actions = []
        for value in available_actions.get("clickables") or []:
            value = str(value).strip()
            if value and value.lower() != "search":
                actions.append(f"click[{value}]")
        return list(dict.fromkeys(actions))

    def reset(self):
        result = self.env.reset(session=self.session_index)
        if isinstance(result, tuple):
            observation, info = result
        else:
            observation, info = result, {}
        info = info or {}
        self.steps = 0
        self.done = False
        self.score = 0.0
        text = self._normalize_observation(observation)
        task = str(
            info.get("task")
            or info.get("instruction")
            or getattr(self.env, "instruction_text", "")
            or text
        )
        self.instruction_text = task
        available_actions = self.env.get_available_actions()
        admissible_commands = self._official_actions(
            available_actions,
            task,
        )
        return {
            "task_id": self.task_id,
            "task": task,
            "observation": text,
            "admissible_commands": admissible_commands,
            "available_actions": {
                **available_actions,
                "valid_actions": admissible_commands,
            },
            "max_environment_steps": self.max_steps,
            "benchmark": "webshop",
        }

    def step(self, action: str):
        result = self.env.step(action)
        if len(result) == 4:
            observation, reward, done, info = result
        elif len(result) == 5:
            observation, reward, done, _, info = result
        else:
            raise RuntimeError(f"unexpected WebShop step tuple: {len(result)}")
        self.steps += 1
        self.done = bool(done) or self.steps >= self.max_steps
        self.score = float(reward or 0.0)
        available_actions = self.env.get_available_actions()
        admissible_commands = self._official_actions(
            available_actions,
            self.instruction_text,
        )
        return {
            "observation": self._normalize_observation(observation),
            "admissible_commands": admissible_commands,
            "available_actions": {
                **available_actions,
                "valid_actions": admissible_commands,
            },
            "reward": self.score,
            "done": self.done,
            "won": self.score >= 1.0,
        }

    def evaluate(self):
        return {
            "success": self.score >= 1.0,
            "score": self.score,
            "environment_steps": self.steps,
        }

    def close(self):
        # The owning thread-local environment is reused across tasks.
        return None


class WebShopSuite:
    def __init__(self, *, max_steps: int = 100):
        self.max_steps = max_steps
        from web_agent_site.envs.web_agent_text_env import WebAgentTextEnv

        self.env_class = WebAgentTextEnv
        self._local = threading.local()

    def cases(self):
        return [
            {
                "id": f"webshop-{index:04d}",
                "session_index": index,
                "split": "test",
            }
            for index in range(500)
        ]

    def open(self, case):
        env = getattr(self._local, "env", None)
        if env is None:
            env = self.env_class(
                observation_mode="text",
                human_goals=1,
            )
            self._local.env = env
        return WebShopTask(
            env=env,
            task_id=case["id"],
            session_index=int(case["session_index"]),
            max_steps=self.max_steps,
        )

