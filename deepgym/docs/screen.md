# Screen tasks for learnable rewards

`deepgym screen` runs repeated attempts with a model or agent, grades each attempt
on the selected backend, and records the observed spread of rewards per task.
To screen two registered tasks using an OpenAI completion on a Docker sandbox, run:

```bash
deepgym screen oss_python_fixes/range_equality oss_python_fixes/inexact_range \
  --model "$OPENAI_MODEL" \
  --agent openai-completion --mode docker --attempts 8 --min-valid 6 \
  --out screen.jsonl --keep keep.txt
```

Without an API key, [the Claude Code you already have](#the-claude-code-you-already-have) will do:

```bash
deepgym screen ./my_gym --agent claude-code --model opus --effort high --attempts 3 --mode docker
```

Without `--effort high` the model thinks as hard as it can. That takes much longer, and it may reach
its output limit before it has an answer. So begin with `high`, and leave it out for a task that isn't
solved, before you call that one hard.

With an API key, a task that takes a single answer needs `anthropic-completion` or
`openai-completion`. If it is a session, in which the solver runs commands and leaves files, a model
works there through `anthropic-tool` or `openai-tool`:

```bash
deepgym screen ./my_gym --agent anthropic-tool --model claude-opus-5-6 --attempts 3 --mode docker
```

For everything but the Claude Code on your machine, set the model provider's API key and install
the corresponding DeepGym extra: `deepgym[openai]` for the `openai-*` harnesses, and
`deepgym[anthropic]` for the `anthropic-*` harnesses and a `claude-code` inside the sandbox. Without
the SDK the command says so and exits 2 before any attempt starts. If it finds no key and no other
credential that the provider's SDK takes, such as `ANTHROPIC_AUTH_TOKEN`, it warns and goes on. For
the second model of a gate, a missing SDK is a warning too. Without `--agent`, the command calls
OpenAI: for a Claude model, name an `anthropic-*` harness or `claude-code`.

Use a pinned model revision when the provider offers one. Real screens call the model and
start the selected sandbox. Supply new output paths for each screen.

In a terminal, the command says what it runs. If that is one task, it gives the score of each attempt
as soon as that one ends, and the task's line once all have ended.

## Select tasks and a harness

Pass registered names, a task directory, a directory of tasks, or a registered
dataset name. `--suite` selects a registered family, type or difficulty.
`--harbor` takes a local Harbor dataset or a source accepted by
`deepgym harbor import`. Registry suites use the usual default variant (zero).

An environment you define in Python needs no folder and no registration. Pass
`FILE.py:NAME`, and the screen runs the file's code once and screens the `Environment` or
`MultiTurnEnvironment` it names `NAME`. The file runs with its folder first on the import
path, as under `python FILE.py`, but its `if __name__ == '__main__':` block does not run,
and the neighbours it imports (the modules and packages beside it) are forgotten after it,
so another file imports its own; a virtual environment kept in the same folder stays
loaded. The file can live anywhere, and the report names the task by the file's full path
and `NAME`. A relative `Path` in it is read from the folder you run the command in, so name
a file beside it as `Path(__file__).with_name(...)`. For Codex, and for Claude Code if it
works in the sandbox, the environment boots an image with the CLIs (on E2B, a template you
built, see [agent setup](agent-harnesses.md#upgrading-the-clis)) and allows CLI provider
egress:

```python
# ~/private/envs.py
from pathlib import Path

from deepgym import MultiTurnEnvironment

MY_TASK = MultiTurnEnvironment(
    task='Find the order in shop.db whose total is wrong, and fix it.',
    files={'shop.db': Path(__file__).with_name('shop.db')},
    image='my-cli-template',  # the E2B template you built
    cli_provider_egress=True,
    final_verifier_code=Path(__file__).with_name('verifier.py').read_text(),
)
```

```bash
deepgym screen ~/private/envs.py:MY_TASK --agent claude-code --model "$CLAUDE_MODEL" \
  --mode e2b --allow-model-credentials --attempts 8 --concurrency 4
```

The command checks the fit of every selected task and harness first, then your options, and then
what the harness needs on your machine. No attempt starts before that.

| Task | Harness |
|---|---|
| Single answer | `openai-completion` (default), `anthropic-completion` or `claude-code` |
| Harbor solution script | `openai-completion` (default) or `anthropic-completion` |
| Session with [a shell](agent-harnesses.md#in-a-session-with-a-shell) or with API tools | `openai-tool`, `anthropic-tool` or `claude-code` |
| Session with a desktop | `openai-computer` or `anthropic-computer` |
| CLI-enabled session, with the CLI inside the sandbox | `codex` or `claude-code`, with `--host-relay` or `--allow-model-credentials` |
| Imported Harbor task as a live session, on E2B with `--host-relay` | `codex` or `claude-code` |

A single-answer harness sends the task and one sentence on which fenced code block is
graded ([Which code runs](training/reward-contract.md#which-code-runs)). Screen and job
scores from DeepGym 0.8.6 and earlier and from later versions are not strictly comparable:
the single-turn prompt now ends with the grading rule, and a reply with more than one
fenced code block can be graded on another block. A task row keeps the same
`environment_sha256` across the change.

Specify the sandbox with `--mode` or `--provider`. Local model-generated code
requires `--allow-local-exec`. With `--mode local` a session has no sandbox, so no model gets
a shell there. A CLI agent inside the sandbox of a session requires a configured sandbox
and one credential choice. `--allow-model-credentials` puts the provider key in the
sandbox, where the commands the model runs can read it. `--host-relay` keeps the
credential on the host, which forwards the CLI's model calls with the key or the
login the host's own `claude` or `codex` uses. `codex` always runs inside, and `claude-code` only
with one of the two. See the
[agent setup guide](agent-harnesses.md#with-the-host-relay) for each harness's
environment requirements.

A long screen on a Claude Code login needs a login that stays valid for its
whole length: set `CLAUDE_CODE_OAUTH_TOKEN` (from `claude setup-token`), or keep
the host's `claude` in use so it refreshes its stored login. A login has no USD
cost per call, so its attempts record an unknown cost, and `--max-spend` stops
the screen after its first attempts. Leave `--max-spend` off on a login.

Anthropic harnesses, including Claude Code inside the sandbox, use the host Anthropic SDK
to look up the selected model's effort levels and maximum output. With `--host-relay`,
Claude Code's lookup uses the host's key. A host with only a login gets no
lookup: DeepGym sends no request of its own on a login. Claude Code then gets, as it does on your
own machine, `CLAUDE_CODE_MAX_OUTPUT_TOKENS` above every model's upper limit, which it clamps
to its upper limit for the model, and effort `max` or the one you name; each trace records that
Claude Code's upper limit applies. Codex uses the sandbox CLI's bundled model catalog.
Without `--effort`, OpenAI API harnesses start at the effort level `ultra` and ask for the next
lower one when the provider, or vLLM, SGLang, LiteLLM or Ollama in its place, says that the model
lacks it. Few models have `ultra`, so `max` is tried too if the refusal doesn't say what is wrong. A
model that has no effort levels is asked without one. Its attempts then have `effort` `null` in the
report and in their traces, though the trace of a session can say `maximum`. A Claude model without
effort levels, such as Claude Haiku 4.5, may think for as long as its output limit lets it, as in
Claude Code.

Screening requests maximum model effort unless `--effort` names a level: `low`, `medium`,
`high`, `xhigh` or `max`. At its highest effort a model can think until it reaches its output
limit and never finish an answer. If that happens, try `--effort high`. The report, each trace
and the line on the difficulty name the level. Compare only screens at the same one, or two that
both ran without `--effort`. If the reports show that two are neither, `deepgym compare` says so.
`--gate` and `codex` always use the highest.

What happens if the model lacks the level depends on who is asked. With an Anthropic API key and the
model's full name, it is an error before the first attempt, also if the model has no levels at all.
With a login, or an alias such as `opus`, Claude Code takes the next lower one. OpenAI refuses the
request, and no attempt gets a verdict. If an OpenAI model has no effort levels at all, the screen
ends at the first refusal and leaves no report: start it again without `--effort`.

Screening gives the agent no turn, time, cost or session step budget. If a gym sets `max_steps`, a
screen ignores it: an attempt can take more steps than the gym allows. Provider output ceilings, task
grading deadlines, the time limit that a Harbor task sets for its agent and sandbox lifetimes still
apply. The SDKs retain their existing four transport retries.
The CLI supervisor's 256 MiB transcript limit ends an oversized capture with
`output_limit`. The attempt earns zero and records `truncated: true`.
Each attempt has its own trace. The task fingerprint covers the effective environment
used for screening, including its session step setting. It is checked before each
attempt starts and after it ends, and the screen stops when a task changed since it
was planned, such as a verifier file edited on disk.

## The Claude Code you already have

With `--agent claude-code`, a screen needs no API key, no SDK and no credential choice. Only an
imported Harbor task needs `--mode e2b --host-relay`, since there Claude Code works
[inside the sandbox](agent-harnesses.md#with-the-host-relay). For any other task each attempt starts
the `claude` of your machine once, in an empty folder, with none of its own tools and none of your
settings, hooks and MCP servers. What your organization manages for Claude Code still applies: its
settings and what its hooks add reach the model.

Claude Code signs in as you do. If `ANTHROPIC_API_KEY` is set in your terminal, it uses that instead,
and the provider bills each attempt. It gets the prompt that the other harnesses send, at effort `max`
or the one you name, and the model's upper output limit. No sandbox sees the login.

- **If the task takes a single answer,** the model is asked once, without tools. The answer is graded
  where `--mode` says.
- **If the task is a session,** the model gets the tools of the gym, the same as from `anthropic-tool`:
  [a shell](agent-harnesses.md#in-a-session-with-a-shell) or the API tools that the gym declares.
  Claude Code reaches them through an MCP server that DeepGym starts for the attempt. All that the
  model does with them happens in the gym's sandbox, and nothing on your machine. If your
  organization forbids such a server, or a newer Claude Code brings a tool that DeepGym doesn't know,
  the attempt has no verdict and says so. Of an output with more than 500,000 characters the model
  gets the start and the end, since Claude Code passes on no more.
- **It isn't quite the bare API.** Claude Code adds a line on what the model is, and after the prompt
  its notes on the folder, the system, the model and the date. It also sums up a long session where
  the API would run into the model's context window. So don't mix pass rates of
  `claude-code` with those of the `anthropic-*` harnesses, and screen two models that you want to
  [compare](compare.md) with the same one. Each trace names the harness, its version, the model that
  answered, the effort it was asked for and the system prompt.
- **If you name the model in full,** such as `claude-opus-5-6`, an answer from another model has no
  verdict (`model_mismatch`). With an alias such as `opus` that can't be checked.
- **If you have switched off Claude Code's usage metrics** with one of
  [these switches](authoring/build-with-an-agent.md#agent-home), they are off here too.
- **When the login's limit is reached,** that attempt has no verdict (`login_limit`), no further one
  starts, and the command repeats what Claude Code said, such as when the limit ends. The attempts
  left out are in `not_run`.
- **A refused login or a lost connection** is no verdict either. A refusal by the model and a reply
  that was cut off at its output limit are a judged 0, as with the API. Claude Code would ask the
  model to go on after some of these. The screen ends the attempt there.
- **Each attempt is a program of its own on your machine.** Lower `--concurrency` if that is too much
  for it. With `--mode local` on a Mac, an answer that is graded can read the login of an attempt
  that still runs, as it can read [an API key](sandboxes.md#isolation).

To screen a session with Claude Code inside the sandbox and with its own tools, add `--host-relay`
or `--allow-model-credentials` ([what that needs](agent-harnesses.md#with-the-host-relay)). That is
another harness: its traces say `claude-code`, and those of a session from your machine
`claude-code-outside`.

Codex can't run without its shell, so it gives no single answers and works inside the sandbox only.
Use `openai-completion` or `openai-tool` with an API key in its place.

## Grade the start state first

Before the first model attempt, the screen grades each task's untouched start state
once, with the same verifier on the same backend. A single-answer task is graded on an
empty answer (a Harbor task on an empty script, then its `tests/test.sh`), and a
session is graded as soon as it starts, with no step on its record, whatever actions the
task allows. No model is called.
It costs one graded run per task on the screen's backend, up to `--concurrency` at once,
and the task fingerprint is checked before and after it as for an attempt.

| Start state | What the screen does |
|---|---|
| The verifier errors, or its output does not parse | Stops the task: `the verifier failed on the untouched start state: <reason>` |
| The verifier does not finish in its time | Stops the task: `the verifier did not finish on the untouched start state: <reason>` |
| The sandbox fails | Stops the task: `the sandbox failed on the untouched start state: <reason>` |
| It passes | Stops the task: `the task is solved before the agent acts` |
| It fails, earns partial credit, or rejects the untouched work (`solution_error`, `invalid_patch`) | Runs the attempts |
| The untouched code hangs in one case and the verifier grades the rest (`solution_timeout`) | Runs the attempts |

A stopped task gets no attempt. Its line reads `stopped:` and the message, its record
has no attempts, and a gated task is `unresolved`. The other tasks go on.

Attempts cannot show a broken grader. Once an attempt's output is in play, a verifier
that errors, hangs or prints a verdict that does not parse gives it a judged 0, so an
agent that breaks its verifier never avoids its 0
([reward contract](training/reward-contract.md)). A grader that cannot run at all, such
as a `tests/test.sh` that downloads its tools in a sandbox with no network, would score
every attempt 0, and the task would read as hard.

`--skip-start-state` starts the attempts without the check. That saves one grading per
task, but a broken verifier then costs every attempt on the task, each scored as the
agent's 0, and a task solved before the agent acts reads as solved by the model.

A session's start state has no agent output for its verifier to read, so a verdict that
does not parse there, such as one printed without `json.dumps`, always stops the task,
whatever the verifier read of the work directory. Otherwise the check cannot always
tell a broken verifier from one that rejects the untouched work. A verifier that crashes
after it reads the work (the answer, or a session's work directory) gives the start
state a judged 0 `solution_error`, as a verifier that rightly fails on missing work
does. So does a single-answer verifier whose verdict does not parse once it has read the
answer, since the empty answer is output it read. A task graded on a patch has its empty
answer rejected (`invalid_patch`) before its tests run. Such a task goes on, and its
line shows the start state's score and `error_type`, such as
`start_state=0.0 (solution_error)`: read its `start_state` details before you trust the
task's band.

## Run attempts at once and see what they cost

`--concurrency N` sets how many attempts run at once. The default is 10, and the
number you give is used as it is. Attempts start in task order. A gated task runs one
attempt at a time, because each verdict decides whether it gets another, so a gated
screen runs up to N tasks side by side. Every running attempt holds a sandbox and
an open model request: a high number can meet the provider's rate limit or your
sandbox quota. On a full E2B account an attempt [waits for a place](sandboxes.md#e2b). Ctrl-C,
SIGTERM or closing the terminal ends the screen without waiting for the attempts that run. They have
no result then, and the printed total counts their cost as unknown. Some leave a trace without a
verdict. It holds the model's answer, if that was being graded, or the steps that an agent had
finished.

To see costs, list the prices of each model you screen in a JSON file and pass it
with `--prices`. The numbers below are examples, not any model's prices:

```json
{
  "your-model-id": {
    "input_per_million": 1.0,
    "output_per_million": 4.0,
    "cache_read_per_million": 0.1,
    "cache_write_per_million": 1.25,
    "source": "provider price page, read 2026-12-03"
  }
}
```

The keys are the model IDs you pass to `--model` and `--second-model`. The rates are
USD per million tokens and all four are required, with a source, as for
[`TokenPrices`](agent-harnesses.md). DeepGym has no price table of its own and does
not guess a price from a model name. The harness costs each reply at these rates,
and an attempt's cost is the one its trace records. Claude Code reports its own
total, which its trace keeps, so a Claude Code attempt has that cost with or without
`--prices`. Any other cost is unknown, never 0, without `--prices`, when the
harness reported no token counts, and when the counts are incomplete: a failed
request, a reply cut off mid-stream or an interrupted CLI run may still be billed.

With `--prices`, or when a task has an attempt of known cost, its line lists its
attempts' costs, such as `costs=$0.41,unknown,$0.39`. The screen ends with the
total, also when it failed or was interrupted. If any attempt's cost is unknown, so is the total, and the
line says what the other attempts cost.

`--max-spend USD` starts no further attempt once the finished attempts have cost
that much. It never cuts an attempt that is running, so the screen can pass the
limit by what the running attempts cost: at most `--concurrency` of them. It needs
`--prices`. An attempt of unknown cost also stops new attempts, because the screen
can no longer tell what it has spent. The attempts left out are counted on their
task's line, and a last line says why: what had been spent when the limit was
reached, and the total once the attempts that were running had finished. Without
the flag there is no limit.

## Read the report

The first JSONL record names the protocol, model IDs and harnesses, backend,
attempt count, minimum valid count, library revision when available, and task
fingerprints. It also holds `concurrency`, plus `max_spend_usd` and the `prices`
used, each null when not given. `sandbox_lifetime_s` is the lifetime in seconds DeepGym
asks the provider to give each sandbox, which Harbor tasks' timeouts were checked against,
null for a provider that sets none (see
[Harbor task settings](environments/importers.md#harbor-task-settings)).
`harbor_settings` holds each Harbor task's settings by task ID: `agent_network`,
`verifier_network`, `agent_timeout_sec` (null when the task sets none) and
`verifier_timeout_sec`, the `agent_network_set`, `verifier_network_set` and
`verifier_timeout_set` flags (false where Harbor's default applies), `unknown_keys`,
each ignored key with the closest known key or null, `unused`, what Harbor follows in the task
and DeepGym doesn't, and `services_out_of_reach`, true when
the tests name `localhost` and on E2B may not reach
[a service they need](environments/importers.md#tests-that-need-a-service). Its
`schema_version` is 4: version 3
reports have no `sandbox_lifetime_s` or `harbor_settings`, version 2 reports also have no
`start_state`, and version 1 reports also have no costs, no `not_run` and no summary
record.

Each completed task adds a record with its attempts in order,
trace IDs, scores and verdicts. Records are written as tasks finish, which is the
order you gave only with `--concurrency 1`. The record's `start_state` holds the grade
of the untouched start state: `score` and `passed` (null without a verdict),
`error_type`, `details` (redacted as a trace's error is) and `stopped`, the message when
it stopped the task. It is null with `--skip-start-state`. The task's line shows it as
`start_state=0.0`, with the `error_type` after it when there is one. The requested model is recorded separately from
the model IDs returned by the provider in `served_models`. A harness that supplies
no ID, such as a Codex CLI stream without model metadata, leaves that evidence
empty. `model_identity` distinguishes a match, an unverified alias, missing
evidence and a detected mismatch.

An attempt with a judged model failure earns zero. For example, if the model
refuses or reaches its output limit, the report records `score: 0`, `passed: false`,
and the termination reason. A cutoff also sets `truncated` to true. These zeros
count toward the pass rate, reward variance and gate. To tell them from wrong
answers, each model's counts give `policy_failures`, the zeros per reason
(`refusal`, `safety_check`, `output_limit` or `error`), and `truncated`, the attempts
cut off with or without a verdict. A CLI agent that [fails after it has said that its run
completed](agent-harnesses.md#if-the-cli-fails-after-its-work) is not among them: the verifier's
grade counts. The task's line shows both when they are not zero, and the summary record adds them up
over every task and model. If a limit cut off attempts, a line at the end says how many of them
count as not solved. If something else ended an attempt early, such as a request that the provider
refused, a line on stderr says what, and so do the attempt's `details` and its trace. A session
trace can retain a verifier grade for the workspace the agent left behind. Use the screen row for
the attempt's reward under the screening protocol.

If the verdict is the verifier's own, `checks` and `checks_passed` say how many checks it reported
and how many of them passed. `failed_checks` lists the others, each by its `id` and input. It leaves
out a check without an `id` and one that shares both with another check. A Harbor task's tests are
not listed.

A setup, provider or verifier failure can leave the attempt without a verdict.
So does a Claude Code session the model refused before its first output: the task itself
set that off, and the attempt counts as a `provider_error` (see
[Which model answered](agent-harnesses.md#which-model-answered)).
Its `score` and `passed` are null, its reason is counted in `no_verdict_reasons`, and its
`details` hold what the failure said, redacted as a trace's error is. The rate and variance use
only the `valid` attempts. The command prints each of these reasons once below the table, on
stderr, with how many attempts it left without a verdict. Reasons that differ only in a number or
an id are one line, which then says "for example".

```
No verdict in 8 of 8 attempts: Anthropic AuthenticationError 401: invalid x-api-key
```

It exits 0 if at least one attempt got a verdict, whatever the pass rate, and 2 if none did, such as
with a refused key, a wrong model name or no credit, or when the start state stopped every task
([exit codes](cli.md#exit-codes)).

Each attempt has a `cost_usd`, null when its cost is unknown, and an
`unknown_cost_reason` when the screen knows why: with `--host-relay` or your own Claude
Code, the reason the host's credential gives when it has no per-token price (a Claude Code
login, or a Codex provider that signs its own calls). Its trace's sampling says the same under
`cost`, failed attempts included. An attempt the spend
limit or the login's limit kept from starting has no attempt record and counts toward no
statistic. The task's `not_run` lists it with its model, its number and the reason,
`not run (spend limit)` or `not run (login limit)`. The last record of a finished screen is a
summary:

```json
{"type": "summary", "attempts": 14, "cost_usd": null, "known_cost_usd": 3.52,
 "unknown_cost_attempts": 1, "unknown_cost_reasons": [], "not_run": 2,
 "limit_reached_at_usd": null, "policy_failures": {"refusal": 2, "output_limit": 1},
 "truncated": 1}
```

`attempts` counts the attempts that ran. `cost_usd` is their total, null when any of
them has an unknown cost. `known_cost_usd` adds up the costs that are known.
`unknown_cost_reasons` lists the reasons the attempts of unknown cost gave, and the
printed total says them in place of `no --prices file`.
`limit_reached_at_usd` is what had been spent when the spend limit first kept an
attempt from starting, null when it kept none or an unknown cost stopped them.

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

A line at the end turns the band into a word for the `difficulty` of the gym, going by this model:
`easy` for `solved`, `medium` for `learnable`, and `hard` for `out_of_reach` and `flat_partial`.
If the model finished no answer to a task, for example because each attempt reached its output
limit, the line says `not measured` for it. Such a task may still be easy: add `--effort high`, or
try another model.

```
Difficulty, going by claude-opus-5-6: medium. To let a gym say so, put the word into its metadata.json before you approve it.
```

Whether a gym says so is your decision, and no command writes it. An approval covers
`metadata.json`, so do it before. You can do it between two screens that you want to
[compare](compare.md), too: `deepgym compare` looks at the gym and sees that nothing else was
changed. For Harbor tasks, which have no such file, the line ends after the word. After a
[gate](#stage-a-difficulty-gate) there is no such line, since what a gate shows is provisional.

For example, rewards of 0.25 and 0.75 plus a provider failure yield two valid
attempts, one no-verdict attempt, a full-credit rate of 0 and variance of 0.0625.
With `--min-valid 2`, the task is learnable for this model. `--keep FILE` writes
one such task ID per line. An interrupted screen retains the completed task rows
and has no summary record. If it ends before any task has all of its attempts, it leaves
no file, and the same command can start again.

If all wrong answers to a task failed the same check, and each of them passed most checks, a line
below the difficulty names the one that they failed. It can be the hard part of the task, or a
sentence that can be read in two ways, so read the task again before you call the gym hard.

```
Each of the 8 wrong answers failed the same check: same_day (2027-03-01). Before you call the gym hard, see whether the task says clearly what it asks for there.
```

If you read a run and find its answer right, although it got less than full marks, either the verifier or
the task is mistaken. Then [settle that answer](authoring/qa-gate.md#settle-the-answer-of-a-run) by the
number of its run, and it goes with the gym as a control. In a terminal, a line at the end gives the
command for the first answer that can be one:

```
If you find an answer right that got less than full marks, settle it. For the first one: deepgym settle ./my_gym 3f9a1c2e --as right --by NAME --why TEXT
```

To see whether one model beats another, screen the same tasks with each and run
[`deepgym compare`](compare.md#with-one-command) on the two reports.

## Stage a difficulty gate

```bash
deepgym screen --suite oss_python_fixes --mode docker --gate \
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
| `unresolved` | The start state stopped the task, an attempt has no verdict, or a limit kept the next one from starting. |
| `below_threshold` | Every planned attempt has a verdict below 0.90. |

The task row lists attempts in dispatch order. Its top-level statistics describe
the primary model, and `second_model` holds the second model's statistics when
one was requested. Each gate record has `provisional: true`. Before using a
below-threshold screen to claim frontier difficulty, check the frozen task and
grader and inspect the traces for genuine, correctable misses on both models.
