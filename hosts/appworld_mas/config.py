import os
import sys
from dataclasses import asdict, dataclass, field


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass(frozen=True)
class Config:
    base_url: str = field(
        default_factory=lambda: _env(
            "MODEL_BASE_URL", "http://127.0.0.1:8001/v1"
        )
    )
    model: str = field(
        default_factory=lambda: _env("MODEL_NAME", "Qwen/Qwen3.5-9B")
    )
    tokenizer_path: str = field(
        default_factory=lambda: _env(
            "TOKENIZER_PATH", "Qwen/Qwen3.5-9B"
        )
    )
    environment_python: str = field(
        default_factory=lambda: _env("APPWORLD_PYTHON", sys.executable)
    )
    appworld_root: str = field(
        default_factory=lambda: _env("APPWORLD_ROOT", "")
    )
    seed: int = 42
    temperature: float = 0.2
    top_p: float = 0.9
    max_tokens: int = 4096
    context_tokens: int = 65536
    max_llm_calls: int = 160
    max_code_runs: int = 80
    max_task_seconds: int = 2400
    request_timeout: int = 300
    code_timeout: int = 60
    output_preview_chars: int = 8000
    require_final_review: bool = False
    independent_final_review: bool = True

    def __post_init__(self):
        if type(self.require_final_review) is not bool:
            raise ValueError("require_final_review must be a boolean")
        if type(self.independent_final_review) is not bool:
            raise ValueError("independent_final_review must be a boolean")
        for name in ("max_tokens", "context_tokens", "max_llm_calls", "max_code_runs",
                     "max_task_seconds", "request_timeout", "code_timeout", "output_preview_chars"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.context_tokens <= self.max_tokens:
            raise ValueError("context_tokens must exceed max_tokens")
        if self.output_preview_chars > 8000:
            raise ValueError("output_preview_chars must not exceed the public read_result page limit")

    def to_dict(self):
        return asdict(self)
