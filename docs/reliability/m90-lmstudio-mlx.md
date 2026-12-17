# LM Studio MLX reliability probe

Issue: [#90](https://github.com/EschatiaLabs/localdive/issues/90)

## Scope

This probe exercises localdive against LM Studio's headless `llmster` daemon on the standard
Apple silicon GitHub runner. It covers the older LLM planner and the default decision planner with
one MLX vision model serving the brain, eyes and decider roles.

## Documented setup

LM Studio documents `llmster` as its recommended GUI-free service. The headless guide says
"a standalone daemon, no GUI required" and gives these macOS commands:

```sh
curl -fsSL https://lmstudio.ai/install.sh | bash
lms daemon up
```

Source: [LM Studio headless guide, lines 48 to 67](https://lmstudio.ai/docs/developer/core/headless)

The model CLI documents that `lms get` downloads into the LM Studio model directory and that
`--mlx` limits results to MLX models. The load command accepts an exact model key, an API
identifier and a context length. The server command starts the HTTP API, and its documented
default bind is `127.0.0.1`.

Sources:

- [LM Studio `lms get`, lines 51 to 62](https://lmstudio.ai/docs/cli/local-models/get)
- [LM Studio `lms load`, lines 51 to 94](https://lmstudio.ai/docs/cli/local-models/load)
- [LM Studio `lms server start`, lines 52 to 76](https://lmstudio.ai/docs/cli/serve/server-start)

The probe also captures LM Studio's server stream. Its CLI documentation says that
`lms log stream` can inspect model input, output and server operations.

Source: [LM Studio log stream guide, lines 51 to 68](https://lmstudio.ai/docs/cli/serve/log-stream)

## Runner and model choice

GitHub documents the standard `macos-latest` runner as arm64 with an M1 processor and 7 GB RAM.
The workflow records the exact architecture and `sysctl hw.memsize` value from its assigned VM.

Source: [GitHub-hosted runner reference](https://docs.github.com/en/actions/reference/runners/github-hosted-runners)

The reported `lmstudio-community/Qwen3.5-9B-MLX-4bit` artifact is 5.95 GB before runtime state,
KV cache, LM Studio and the operating system. It therefore cannot fit safely in the runner's
7 GB. The probe uses the `qwen/qwen3.5-4b` LM Studio artifact, the next-largest Qwen3.5 build.
LM Studio publishes it as a 3.75 GB vision model with a 4 GB minimum, and its artifact lists
`lmstudio-community/Qwen3.5-4B-MLX-4bit` as the MLX 4-bit source.

Sources:

- [Qwen3.5 9B MLX model card](https://huggingface.co/lmstudio-community/Qwen3.5-9B-MLX-4bit)
- [LM Studio Qwen3.5 4B artifact](https://lmstudio.ai/models/qwen/qwen3.5-4b)

## localdive configuration

The workflow configures the 4B model for all three model roles. It uses LM Studio's loopback
OpenAI-compatible endpoint and the documented `generic-json` eyes adapter:

```toml
profile = "balanced"
planner = "decision"
act_min_confidence = 0.0
max_steps = 1
cursor_speed = 0.0

[brain]
runtime = "lmstudio"
model = "qwen35-4b-mlx"
vision = true
base_url = "http://127.0.0.1:1234/v1"
timeout = 300.0
load_timeout = 600.0
context = 4096

[eyes]
runtime = "lmstudio"
model = "qwen35-4b-mlx"
adapter = "generic-json"
vision = true
base_url = "http://127.0.0.1:1234/v1"
timeout = 300.0
load_timeout = 600.0
context = 4096

[decider]
runtime = "lmstudio"
model = "qwen35-4b-mlx"
base_url = "http://127.0.0.1:1234/v1"
timeout = 300.0
load_timeout = 600.0
context = 4096
```

This follows localdive's LM Studio preset and custom OpenAI-compatible server guidance in
[`integrations/presets/lm-studio.md`](../../integrations/presets/lm-studio.md) and
[`docs/models.md`](../models.md).

## Results

### Attempt 1

Run: [50017905639, attempt 1](https://github.com/EschatiaLabs/localdive/actions/runs/50017905639)

GitHub did not assign a macOS arm64 runner. The job had no runner name and executed zero steps.
Its annotations reported macOS arm64 capacity constraints and then said that no hosted runner
acquired the job after multiple attempts.

### Attempt 2

Run: [50017905639, attempt 2](https://github.com/EschatiaLabs/localdive/actions/runs/50017905639)

The runner was macOS 26.7.3 arm64 with exactly 7.00 GiB (`hw.memsize: 7516192768`). `llmster`
0.1.5-1 installed, and its daemon started successfully. The model download did not start because
`lms get` resolves LM Studio Hub artifact names rather than bare Hugging Face repositories. The
server returned:

```text
Failed to resolve artifact "lmstudio-community/qwen3.5-4b-mlx-4bit":
The artifact does not exist or you do not have permission to read it
```

LM Studio's own catalog names the artifact `qwen/qwen3.5-4b`; its source list points to the same
Hugging Face MLX 4-bit repository. The next attempt uses that catalog identifier.
