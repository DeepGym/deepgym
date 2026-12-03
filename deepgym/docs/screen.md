# Screen tasks for learnable rewards

`deepgym screen` runs repeated attempts with a model or agent, grades each attempt
on the selected backend, and records the observed spread of rewards per task.
To screen two registered tasks using an OpenAI completion on a Docker sandbox, run:

```bash
deepgym screen coin_change two_sum --model "$OPENAI_MODEL" \
  --agent openai-completion --mode docker --attempts 8 --min-valid 6 \
  --out screen.jsonl --keep keep.txt
```

Set the model provider's API key and install the corresponding DeepGym extra.
Use a pinned model revision when the provider offers one. Real screens call the
model and start the selected sandbox. Supply new output paths for each screen.

## Select tasks and a harness

Pass registered names, a task directory, a directory of tasks, or a registered
dataset name. `--suite` selects a registered family, type or difficulty.
`--harbor` takes a local Harbor dataset or a source accepted by
`deepgym harbor import`. Registry suites use the usual default variant (zero).
The command checks the fit of every selected task and harness before sampling.

| Task | Harness |
|---|---|
| Single answer, including a Harbor solution script | `openai-completion` (default) or `anthropic-completion` |
| Session with API tools | `openai-tool` or `anthropic-tool` |
| Session with a desktop | `openai-computer` or `anthropic-computer` |
| CLI-enabled session | `codex` or `claude-code` |

Specify the sandbox with `--mode` or `--provider`. Local model-generated code
requires `--allow-local-exec`. CLI agents require a configured sandbox and
`--allow-model-credentials`: the commands the model runs can read that credential.
See the [agent setup guide](agent-harnesses.md) for each harness's environment requirements.

Anthropic harnesses, including Claude Code, use the host Anthropic SDK to look
up the selected model's effort levels and maximum output. Codex uses the sandbox
CLI's bundled model catalog. OpenAI API harnesses try effort levels in descending
order when the provider explicitly rejects the requested effort setting.

Screening requests maximum model effort and gives the agent no turn, time, cost
or session step budget. Provider output ceilings, task grading deadlines and
sandbox lifetimes still apply. The SDKs retain their existing four transport retries.
The CLI supervisor's 256 MiB transcript limit ends an oversized capture with
`output_limit`. The attempt earns zero and records `truncated: true`.
Each attempt has its own trace. The task fingerprint covers the effective environment
used for screening, including its session step setting.

## Read the report

The first JSONL record names the protocol, model IDs and harnesses, backend,
attempt count, minimum valid count, library revision when available, and task
fingerprints. Each completed task adds a record with its attempts in order,
trace IDs, scores and verdicts. The requested model is recorded separately from
the model IDs returned by the provider in `served_models`. A harness that supplies
no ID, such as a Codex CLI stream without model metadata, leaves that evidence
empty. `model_identity` distinguishes a match, an unverified alias, missing
evidence and a detected mismatch.

An attempt with a judged model failure earns zero. For example, if the model
refuses or reaches its output limit, the report records `score: 0`, `passed: false`,
and the termination reason. A cutoff also sets `truncated` to true. These zeros
count toward the pass rate, reward variance and gate. A session trace can retain
a verifier grade for the workspace the agent left behind. Use the screen row for
the attempt's reward under the screening protocol.

A setup, provider or verifier failure can leave the attempt without a verdict.
So does a Claude Code run the model refused before its first output: the task itself
set that off, and the attempt counts as a `provider_error` (see
[Which model answered](agent-harnesses.md#which-model-answered)).
Its `score` and `passed` are null and its reason is counted in `no_verdict_reasons`.
The rate and variance use only the `valid` attempts.

`pass_rate` is the share of valid attempts earning full credit. The report includes
its 95% Wilson interval. If zero attempts are valid, the rate, interval and variance
are null. By default, screen runs eight attempts and requires six valid verdicts.
For smaller batches the default minimum is the number requested.

| Band | Observed rewards for the model |
|---|---|
| `learnable` | At least two distinct reward values, including mixed partial scores |
| `solved` | Every valid attempt earned 1 |
| `out_of_reach` | Every valid attempt earned 0 |
| `flat_partial` | Every valid attempt earned the same score between 0 and 1 |
| `unmeasured` | Fewer than the requested minimum valid verdicts |

For example, rewards of 0.25 and 0.75 plus a provider failure yield two valid
attempts, one no-verdict attempt, a full-credit rate of 0 and variance of 0.0625.
With `--min-valid 2`, the task is learnable for this model. `--keep FILE` writes
one such task ID per line. An interrupted screen retains the completed task rows.

## Stage a difficulty gate

```bash
deepgym screen --suite dynamic-programming --mode docker --gate \
  --agent openai-completion --model "$OPENAI_MODEL" \
  --second-agent anthropic-completion --second-model "$ANTHROPIC_MODEL" \
  --out gated-screen.jsonl
```

`--gate` selects the `rule17-screen` protocol. It starts with one maximum-effort
attempt on the primary model. A score below 0.90 advances the task to the next
probe. With `--second-model`, the second model gets its first attempt before
either model repeats. The models then alternate, up to three attempts each by
default, including the first. `--attempts` sets the target per model.

| Gate decision | When the screen stops for this task |
|---|---|
| `retired` | Either model earns at least 0.90 on any attempt. |
| `unresolved` | An attempt has no verdict. |
| `below_threshold` | Every planned attempt has a verdict below 0.90. |

The task row lists attempts in dispatch order. Its top-level statistics describe
the primary model, and `second_model` holds the second model's statistics when
one was requested. Each gate record has `provisional: true`. Before using a
below-threshold screen to claim frontier difficulty, check the frozen task and
grader and inspect the traces for genuine, correctable misses on both models.
