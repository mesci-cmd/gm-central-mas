# G-Memory on a Centralized Multi-Agent System

This repository contains the code used to study role-personalized historical
memory in a centralized multi-agent system (MAS). It ports G-Memory-style
cross-task memory to two executable environments:

- **AppWorld**: Manager, Analyst, Executor, and Verifier.
- **ALFWorld**: Manager and Executor in a sequential centralized workflow.

The repository contains the H0, A0, A1, A3, and AI-A3 experimental pipelines,
the host MAS code, role prompts, tool protocols, G-Memory integration, and
audit utilities. It does not redistribute benchmark datasets, model weights,
or raw experiment outputs.

## Experimental conditions

| Condition | Purpose | Cross-task memory |
|---|---|---|
| H0 | Generate training trajectories | No |
| A0 | Official test split without history | No |
| A1 | Give every role the same complete successful H0 trajectory | Yes, full shared |
| A3 | Human-selected role-specific fragments | Yes, role-personalized |
| AI-A3 | Automatically selected role-specific fragments | Yes, role-personalized |

## Repository layout

```text
gm-central-mas/
├── hosts/
│   ├── appworld_mas/       # Centralized AppWorld MAS and G-Memory bridge
│   ├── sequential_mas/     # ALFWorld environment and team primitives
│   └── legomem_port/       # ALFWorld baseline host and LEGOMem memory code
├── integration/
│   └── gmemory_integration/ # Project adapter for upstream G-Memory
├── experiments/
│   ├── common/             # Shared history-preparation utilities
│   ├── h0/                 # Training-trajectory generation
│   ├── a0/                 # No-memory test execution and role snapshots
│   ├── a1/                 # Full-shared-history execution
│   ├── a3/                 # Human-personalized fragment execution
│   └── ai_a3/              # AI selection and AI-personalized execution
├── requirements/
├── scripts/
└── docs/
```

## What is included

- AppWorld role protocol, prompts, handoffs, environment bridge, artifacts,
  LLM client, G-Memory injection, and evaluation runner.
- ALFWorld sequential environment, protocol, team, and runner.
- H0/A0/A1/A3/AI-A3 experiment entry points for both supported benchmarks.
- A project-owned `gmemory_integration` adapter implementing the interfaces
  used by `appworld_mas/gmemory_bridge.py`.
- A pinned installer for the official G-Memory source repository.
- JSONL event, trajectory, memory-injection, token, and role-call auditing.

## Quick start

See [docs/setup.md](docs/setup.md) for installation and
[docs/reproduce.md](docs/reproduce.md) for complete command sequences.

```bash
git clone <YOUR_REPOSITORY_URL>
cd gm-central-mas
python -m venv .venv
source .venv/bin/activate
pip install -e . -r requirements/memory.txt
./scripts/setup_gmemory.sh
cp .env.example .env
```

Then set the external benchmark paths and model endpoint:

```bash
export MODEL_BASE_URL=http://127.0.0.1:8001/v1
export MODEL_NAME=Qwen/Qwen3.5-9B
export TOKENIZER_PATH=/path/to/tokenizer
export APPWORLD_ROOT=/path/to/appworld_root
export ALFWORLD_CONFIG=/path/to/alfworld/configs/base_config.yaml
export ALFWORLD_DATA=/path/to/alfworld/data
export ALFWORLD_TRAIN_ROOT=/path/to/alfworld/data/json_2.1.1/train
```

Run the environment check:

```bash
python scripts/check_environment.py
```

## Main commands

```bash
# H0 training trajectories
RUN_ROOT=/path/to/runs/h0 bash experiments/h0/run_h0_full.sh

# A0 official test execution
RUN_ROOT=/path/to/runs/a0 bash experiments/a0/run_a0_appworld_full.sh
RUN_ROOT=/path/to/runs/a0 bash experiments/a0/run_a0_alfworld_full.sh

# A3 human-selected fragments
SELECTION_FILE=/path/to/selection.json \
RENDERED_MEMORY_ROOT=/path/to/rendered_memory \
OUTPUT=/path/to/runs/a3_appworld \
bash experiments/a3/run_a3_appworld.sh

# AI-A3 uses the same injection runner with an AI selection manifest
SELECTION_FILE=/path/to/ai_selection.json \
RENDERED_MEMORY_ROOT=/path/to/rendered_memory \
OUTPUT=/path/to/runs/ai_a3_alfworld \
bash experiments/ai_a3/run_ai_a3_alfworld.sh
```

The exact A0, A1, A3, and AI-A3 order is documented in
[docs/reproduce.md](docs/reproduce.md).

## External dependencies

The project does not vendor benchmark datasets, model weights, AppWorld, or
ALFWorld. It also does not copy the upstream G-Memory Git history. The script
`scripts/setup_gmemory.sh` installs the exact official commit used for this
port:

```text
bingreeky/GMemory@7b581c51d993bd600df14691d101d7e601040cc6
```

See [third_party/README.md](third_party/README.md) and
[docs/dependency_paths.md](docs/dependency_paths.md).

## Outputs and comparison

Every run stores its resolved configuration, task order, source hashes,
per-task event log, trajectory, result, token usage, and summary. Role-specific
memory runs additionally store the injected block, memory path, and SHA-256.
These artifacts are designed for paired per-task comparisons rather than only
aggregate success rate.

## Research status

This is research code. Benchmark versions and model serving behavior can
change results. For a defensible comparison, use the same model revision,
tokenizer, task order, prompts, tool budgets, and evaluator for all conditions.

## Citation

If you use the upstream G-Memory implementation, cite:

```bibtex
@article{zhang2025g-memory,
  title={G-Memory: Tracing Hierarchical Memory for Multi-Agent Systems},
  author={Zhang, Guibin and Fu, Muxin and Wan, Guancheng and Yu, Miao and Wang, Kun and Yan, Shuicheng},
  journal={arXiv preprint arXiv:2506.07398},
  year={2025}
}
```
