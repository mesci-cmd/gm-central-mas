# Reproduction protocol

Run all conditions with the same model revision, tokenizer, prompts, tool
budgets, evaluator, and task order. Use separate output directories.

## 1. H0: training trajectories

```bash
export RUN_ROOT=/path/to/runs/h0
bash experiments/h0/run_h0_full.sh
```

Or run one benchmark:

```bash
python -m experiments.h0.run_h0 \
  --benchmark appworld \
  --output /path/to/runs/h0/appworld \
  --limit 0

python -m experiments.h0.run_h0 \
  --benchmark alfworld \
  --output /path/to/runs/h0/alfworld \
  --limit 0
```

H0 writes `trajectory.json`, `trajectory_index.json`, `h0_audit.json`,
`predictions.jsonl`, and per-task events.

Build a normalized, checksummed history bank before A1 or A3:

```bash
python -m experiments.common.prepare_h0_a2_a3 \
  --source-root /path/to/runs/h0 \
  --output-dir /path/to/H0_ready \
  --tokenizer-json /path/to/tokenizer.json
```

The stable inputs for later stages are `history_bank.jsonl`,
`normalized/`, and `rendered_full/`.

## 2. A0: no-memory test baseline

```bash
export RUN_ROOT=/path/to/runs/a0
bash experiments/a0/run_a0_appworld_full.sh
bash experiments/a0/run_a0_alfworld_full.sh
```

A0 uses official test splits: AppWorld `test_normal` (168 tasks) and ALFWorld
`valid_unseen` (134 tasks). The wrappers optionally extract first-call role
snapshots after execution.

## 3. Prepare A1

```bash
python -m experiments.a1.prepare_a1_appworld \
  --history-bank /path/to/H0_ready/history_bank.jsonl \
  --a0-root /path/to/runs/a0/appworld \
  --a0-config /path/to/runs/a0/appworld/config.json \
  --output /path/to/runs/a1_appworld/inputs/a1_appworld_binding.json

python -m experiments.a1.prepare_a1_alfworld \
  --history-bank /path/to/H0_ready/history_bank.jsonl \
  --a0-predictions /path/to/runs/a0/alfworld/predictions.jsonl \
  --output /path/to/runs/a1_alfworld/inputs/a1_alfworld_binding.json
```

Every A1 binding must use a successful H0 **train** trajectory with no
test-to-test leakage and must fit the initial context.

## 4. A1: full shared history

```bash
export RUN_ROOT=/path/to/runs/a1_appworld
export A1_BINDING=/path/to/runs/a1_appworld/inputs/a1_appworld_binding.json
export A0_CONFIG=/path/to/runs/a0/appworld/config.json
bash experiments/a1/run_a1_appworld_full.sh

export RUN_ROOT=/path/to/runs/a1_alfworld
export A1_BINDING=/path/to/runs/a1_alfworld/inputs/a1_alfworld_binding.json
export A0_CONFIG=/path/to/runs/a0/alfworld/config.json
bash experiments/a1/run_a1_alfworld_full.sh
```

## 5. A3: human selection and rendering

Create the role-selection workspace:

```bash
python -m experiments.a3.init_a3_appworld_workspace \
  --a0-snapshot-root /path/to/runs/a0/role_snapshots/appworld \
  --output-root /path/to/a3_workspace/appworld

python -m experiments.a3.init_a3_alfworld_workspace \
  --a0-snapshot-root /path/to/runs/a0/role_snapshots/alfworld \
  --output-root /path/to/a3_workspace/alfworld
```

Fill each role's `a3_selection` with the original event ranges. Then render
the selected source text:

```bash
python -m experiments.a3.render_a3_appworld_selections \
  --selection-file /path/to/a3_workspace/appworld/inputs/a3_appworld_selection_blank_template.json \
  --history-root /path/to/H0_ready/rendered_full/appworld \
  --tokenizer-json /path/to/tokenizer.json \
  --output-dir /path/to/rendered_a3/appworld

python -m experiments.a3.render_a3_alfworld_selections \
  --selection-file /path/to/a3_workspace/alfworld/inputs/a3_alfworld_selection.json \
  --history-root /path/to/H0_ready/rendered_full/alfworld \
  --tokenizer-json /path/to/tokenizer.json \
  --output-dir /path/to/rendered_a3/alfworld
```

Run A3:

```bash
SELECTION_FILE=/path/to/a3_workspace/appworld/inputs/a3_appworld_selection_blank_template.json \
RENDERED_MEMORY_ROOT=/path/to/rendered_a3/appworld \
OUTPUT=/path/to/runs/a3_appworld \
bash experiments/a3/run_a3_appworld.sh

SELECTION_FILE=/path/to/a3_workspace/alfworld/inputs/a3_alfworld_selection.json \
RENDERED_MEMORY_ROOT=/path/to/rendered_a3/alfworld \
OUTPUT=/path/to/runs/a3_alfworld \
bash experiments/a3/run_a3_alfworld.sh
```

## 6. AI-A3

Use the AI template builder in `experiments/ai_a3`, inspect and freeze its
validation summary, render the fragments with the same renderers, then run:

```bash
SELECTION_FILE=/path/to/ai_a3_selection/appworld.json \
RENDERED_MEMORY_ROOT=/path/to/rendered_ai_a3/appworld \
OUTPUT=/path/to/runs/ai_a3_appworld \
bash experiments/ai_a3/run_ai_a3_appworld.sh

SELECTION_FILE=/path/to/ai_a3_selection/alfworld.json \
RENDERED_MEMORY_ROOT=/path/to/rendered_ai_a3/alfworld \
OUTPUT=/path/to/runs/ai_a3_alfworld \
bash experiments/ai_a3/run_ai_a3_alfworld.sh
```

AI-A3 and A3 use the same injection and execution path. Only the frozen
selection manifest and method label differ.

## 7. Compare

Compare paired task IDs and report:

- success rate;
- transitions from fail to success and success to fail;
- per-task input, output, memory, and total tokens;
- memory selection/generation overhead;
- omitted details and protocol errors;
- role-call snapshots and memory SHA-256.

Do not average away task-family differences. At minimum, retain per-family and
paired per-task tables alongside the aggregate result.
