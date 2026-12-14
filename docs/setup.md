# Setup

## 1. Python

Use Python 3.11. The validated environments were AppWorld Python 3.11 and
ALFWorld Python 3.11. Create one environment per benchmark; install the shared
memory dependencies into both when running G-Memory.

```bash
git clone <YOUR_REPOSITORY_URL>
cd gm-central-mas
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e . -r requirements/memory.txt
```

## 2. AppWorld

Install an external AppWorld checkout and its data:

```bash
pip install -r requirements/appworld.txt
pip install -e /path/to/appworld
export APPWORLD_ROOT=/path/to/appworld_root
export APPWORLD_PYTHON=/path/to/appworld-venv/bin/python
```

`APPWORLD_ROOT` must contain AppWorld's `data/` directory. The code does not
download or redistribute AppWorld tasks.

## 3. ALFWorld

```bash
pip install -r requirements/alfworld.txt
export ALFWORLD_CONFIG=/path/to/alfworld/configs/base_config.yaml
export ALFWORLD_DATA=/path/to/alfworld/data
export ALFWORLD_TRAIN_ROOT=/path/to/alfworld/data/json_2.1.1/train
export ALFWORLD_PYTHON=/path/to/alfworld-venv/bin/python
```

The final A0/A3 test suite is the official `valid_unseen` split. H0 samples
134 train tasks round-robin across task families with seed 42.

## 4. G-Memory

```bash
./scripts/setup_gmemory.sh
```

The script clones `bingreeky/GMemory` and checks out:

```text
7b581c51d993bd600df14691d101d7e601040cc6
```

The original G-Memory source remains under its own upstream terms. The adapter
in `integration/gmemory_integration` translates project memory states to the
public G-Memory API.

## 5. Model server

The host expects an OpenAI-compatible chat-completions endpoint:

```bash
export MODEL_BASE_URL=http://127.0.0.1:8001/v1
export MODEL_NAME=Qwen/Qwen3.5-9B
export TOKENIZER_PATH=/path/to/local/HuggingFace/tokenizer
export OPENAI_API_KEY=EMPTY
```

The tokenizer path is loaded with `local_files_only=True`. Set
`HF_HUB_OFFLINE=0` and `TRANSFORMERS_OFFLINE=0` only when intentionally
preparing a cache.

## 6. Validate

```bash
python scripts/check_environment.py
python -m compileall hosts integration experiments
```

The environment check reports missing paths and imports but does not modify
benchmark data.
