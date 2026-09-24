
## Repository Layout

```text
rectifyflow_experiments/
├── README.md
├── config.example.yaml
├── requirements.txt
├── data/
│   ├── bfcl_test.json
│   └── toolsandbox_test.json
└── rectifyflow/
    ├── clients.py
    ├── config.py
    ├── resources.py
    ├── summarize.py
    ├── run_bfcl.py
    ├── run_toolsandbox.py
    ├── adapters/
    │   ├── bfcl.py
    │   └── toolsandbox.py
    └── core/
        ├── dependency.py
        ├── executor.py
        ├── materialization.py
        ├── plan.py
        ├── prompts.py
        ├── rectification.py
        └── tracing.py
```



## Requirements

- Python 3.10 or newer
- Access to the BFCL repository and its runtime dependencies for BFCL runs
- Access to the ToolSandbox repository and its runtime dependencies for
ToolSandbox runs
- An OpenAI-compatible cloud endpoint, an Ollama-compatible local endpoint, or
another provider supported by `clients.py`
- Optional NVIDIA NVML access if GPU utilization and power metrics are needed

Install the Python dependencies from the repository root:

```bash
python -m pip install -r rectifyflow_experiments/requirements.txt
```


## Configuration

Copy the example configuration to a private, ignored file if you need local
changes:

```bash
cp rectifyflow_experiments/config.example.yaml /tmp/rectifyflow.yaml
```

The example uses `${NAME}` placeholders. They are resolved from the process
environment, and relative paths are resolved relative to the YAML file.

At minimum, configure these values in the environment:

```bash
export BFCL_ROOT=/path/to/your/bfcl/checkout
export BFCL_DATA_ROOT=/path/to/your/bfcl/data
export TOOLSANDBOX_ROOT=/path/to/your/toolsandbox/checkout
export RECTIFYFLOW_CLOUD_MODEL=your-cloud-model
export RECTIFYFLOW_CLOUD_BASE_URL="$YOUR_CLOUD_BASE_URL"
export RECTIFYFLOW_CLOUD_API_KEY="$YOUR_CLOUD_API_KEY"
export RECTIFYFLOW_LOCAL_MODEL=your-local-model
export RECTIFYFLOW_LOCAL_BASE_URL="$YOUR_LOCAL_BASE_URL"
export RECTIFYFLOW_USER_MODEL=your-user-simulator-model
export RECTIFYFLOW_GPU_INDEX=0
```

Do not commit the private YAML file, shell history, credentials, or provider-
specific endpoint values. The checked-in `config.example.yaml` contains only
placeholder references and environment variable names.

Important configuration groups:

- `clients`: provider, model, endpoint reference, token limits, timeout, retry,
JSON mode, and request rate limiting
- `datasets`: benchmark roots and clean manifest paths
- `execution`: maximum steps, concurrency, and random seed
- `method`: local repair budget, cloud rectification budget, patch admission
budget, plan size, segment size, and context limits
- `resources`: optional CPU, RAM, and GPU sampling
- `logging`: whether plans, step results, and raw cloud events are persisted

Set a context limit to `0` to leave that context untruncated. Before running a
large evaluation, choose limits that fit the selected model's context window.

## Running BFCL

From the repository root:

```bash
python -m rectifyflow_experiments.rectifyflow.run_bfcl \
  --config rectifyflow_experiments/config.example.yaml \
  --mode rectifyflow
```

Change `--mode` to `cloud_only` or `local_only` to run the corresponding
baseline. The BFCL runner reads the formal manifest configured under
`datasets.bfcl.manifest` and uses the benchmark's full-task executor/checker.
Use `--limit N` for an initial partial run or `--manifest PATH` to select a
different clean manifest.

## Running ToolSandbox

```bash
python -m rectifyflow_experiments.rectifyflow.run_toolsandbox \
  --config rectifyflow_experiments/config.example.yaml \
  --mode rectifyflow
```

The ToolSandbox runner uses the configured scenario manifest and skips RapidAPI
cases when `exclude_rapidapi` is enabled. The same three values are accepted
for `--mode`; `--limit` and `--manifest` are also supported.

Run one mode at a time when collecting resource or latency measurements. Set
`execution.concurrency` to `1` for reproducible per-method CPU, memory, GPU,
and communication measurements.

## Output Files

Each run writes to the configured output root:

```text
outputs/<dataset>/<mode>/
├── records.jsonl
├── steps.jsonl
├── raw_events.jsonl
├── summary.json
└── metrics.md
```

The records contain per-case outcomes. Step records contain tool calls,
arguments, results, failures, repair decisions, and timing. Raw events preserve
planner and rectification events when enabled. The summary and Markdown report
include benchmark score, similarity where supported, cloud/local input and
output tokens, model call counts, wall and model latency, communication bytes,
CPU/RAM samples, and GPU measurements when available.
