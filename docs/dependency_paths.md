# Dependency boundaries

The repository owns:

- centralized AppWorld role protocol and prompts;
- ALFWorld host primitives;
- G-Memory injection wrappers;
- project-specific G-Memory integration adapter;
- H0/A0/A1/A3/AI-A3 experiment runners;
- event, trajectory, token, and selection audits.

The repository does not own:

- AppWorld source or task data;
- ALFWorld source, game files, or configuration;
- model weights or tokenizer files;
- the upstream G-Memory Git repository.

Use environment variables rather than editing source paths:

| Variable | Meaning |
|---|---|
| `APPWORLD_ROOT` | AppWorld data/checkpoint root |
| `APPWORLD_PYTHON` | Python executable with AppWorld installed |
| `ALFWORLD_CONFIG` | Upstream `base_config.yaml` |
| `ALFWORLD_DATA` | ALFWorld data root |
| `ALFWORLD_TRAIN_ROOT` | ALFWorld train split |
| `ALFWORLD_PYTHON` | Python executable with ALFWorld installed |
| `MODEL_BASE_URL` | OpenAI-compatible endpoint |
| `MODEL_NAME` | Served model identifier |
| `TOKENIZER_PATH` | Local tokenizer path |
| `GMEMORY_ROOT` | Official G-Memory checkout |
| `GMEMORY_INTEGRATION_ROOT` | Adapter parent directory |
| `GMEMORY_HF_CACHE` | Embedding-model cache |

The H0 and A0 runners reject non-empty output directories unless `--resume` is
explicitly set. Resume requires identical task order and configuration.
