<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/DeepGym/deepgym/main/deepgym/docs/images/deepgym-wordmark-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/DeepGym/deepgym/main/deepgym/docs/images/deepgym-wordmark-light.png">
    <img alt="DeepGym" src="https://raw.githubusercontent.com/DeepGym/deepgym/main/deepgym/docs/images/deepgym-wordmark-light.png" width="280">
  </picture>
</h1>

[![PyPI](https://img.shields.io/pypi/v/deepgym?label=pypi)](https://pypi.org/project/deepgym/)
[![Docs](https://img.shields.io/badge/docs-deepgym.io-blue)](https://deepgym.io/docs)
[![CI](https://github.com/DeepGym/deepgym/actions/workflows/deepgym-ci.yml/badge.svg)](https://github.com/DeepGym/deepgym/actions/workflows/deepgym-ci.yml)
[![License: PolyForm Noncommercial](https://img.shields.io/badge/license-PolyForm%20Noncommercial-blue)](https://github.com/DeepGym/deepgym/blob/main/LICENSE)

**Build RL environments and record agent traces, with rewards that hold up against
shortcut answers and infrastructure failures.**

DeepGym is a Python library for teams that build gyms and trace datasets, and for
researchers who train models on them.

## The problem

Take the built-in `coin_change` task. The answer `return -1` passes 3 of its 25 cases, so a
verifier that pays partial credit gives it 0.12, and a policy trained on that reward learns
to collect it. A policy that can read the verifier's files has a shorter route: print the
expected output. Outages do damage too: when a sandbox dies mid-run and the run is scored
0, training on that 0 pushes the policy away from an answer that may have been right, and
it shifts the baseline that every other answer to the same prompt is measured against.

DeepGym scores that `return -1` at 0, runs each answer apart from the verifier wherever the
task allows, and gives a run no verdict when the infrastructure failed rather than the
policy, so you can keep that run out of training.

## A gym built by an agent

The DeepGym UI shows a gym that Codex built from the python-slugify source with
[`deepgym build`][build-with-an-agent], next to its QA gate: the reference solution scores
1.00 on all 31 cases, while an empty answer and five shortcut answers score 0.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/DeepGym/deepgym/main/deepgym/docs/images/build-qa-gate-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/DeepGym/deepgym/main/deepgym/docs/images/build-qa-gate-light.png">
  <img alt="The DeepGym UI with a gym that Codex built from python-slugify: the gym's files, its task and a passed QA gate" src="https://raw.githubusercontent.com/DeepGym/deepgym/main/deepgym/docs/images/build-qa-gate-light.png">
</picture>

## Install

```bash
pip install deepgym
```

Python 3.10 or later. Local runs on Linux need `bubblewrap` installed. The Daytona, Modal
and E2B providers, the DeepGym UI and the computer-use and API tool agents are optional
extras, listed under Extras below.

The docs in this repository describe the `main` branch. `pip install deepgym` installs the
latest release, and the files in [`changelog.d/`][changelog-fragments] say what that release
does not have yet.

## Quickstart

Score two answers to `coin_change`: the task's own reference and the `return -1` shortcut.
It runs locally with no account or API key.

```python
from deepgym import DeepGym, load_environment

dg = DeepGym(mode='local')
env = load_environment('coin_change')
shortcut = 'def coin_change(coins, amount):\n    return -1\n'
batch = dg.run_batch(env, [env.reference_solution, shortcut])
for r in batch.results:
    print(r.score, r.passed, r.has_verdict, r.metrics)
# 1.0 True True {'pass_fraction': 1.0}
# 0.0 False True {'pass_fraction': 0.12}
```

Built-ins pay 1.0 only when every case passes, so the shortcut scores 0. The share of cases
it passed stays in `metrics`, and each case's result is in `r.cases`.

`mode='local'` is for development: the answer runs under `sandbox-exec` (macOS) or `bwrap`
(Linux). On macOS it can still read the environment variables of the shell that started
DeepGym, and DeepGym warns, naming the ones that look like keys. Answers from a model
belong in a [sandbox provider][sandboxes].

## What you get

| You get | What it does |
|---|---|
| A QA gate | Before you train, `deepgym qa` attacks each environment with answers that should earn nothing: empty, stubbed or reward-hacking ones, depending on the task. If any of them earns reward, the environment fails ([QA gate][qa-gate]) |
| No verdict on infrastructure failures | When the provider or network fails (but for some failures on a [desktop][desktop-failures] once the agent's first action is sent, and two in a CLI run: one that holds up the polls of a run with no deadline for two minutes while the host is awake, and a poll the sandbox provider garbled once the CLI started or after an earlier step: see [agent harnesses][agents]), or the sandbox or verifier fails before the answer is in play, the run gets no verdict in place of a 0. The trainer integrations keep it out of training where the trainer allows ([reward contract][reward-contract]) |
| Traces | Agent episodes are recorded step by step with their provenance, token usage and cost, and exported as JSONL, Parquet rows for verl and TRL, or ATIF, the Agent Trajectory Interchange Format ([traces][traces]) |
| The DeepGym UI | A local web app: browse environments, score solutions on any provider, replay episodes step by step with screenshots, and read QA reports ([DeepGym UI][ui]) |

<!-- Screenshot slot: add deepgym/docs/images/console-overview.png, then uncomment the next line.
<p align="center"><img src="https://raw.githubusercontent.com/DeepGym/deepgym/main/deepgym/docs/images/console-overview.png" alt="The DeepGym UI" width="92%"></p>
-->

## Build your own gym

Start from a template that already passes every check:

```bash
deepgym new word_stats --kind function   # or script, repo-patch, multi-turn
deepgym check word_stats                 # the reference passes, empty and stub answers fail
deepgym qa word_stats                    # determinism, reward-hack attacks, your controls
```

`deepgym qa --approve` stores the report with a hash of every file, and `deepgym check`
fails once the folder changes ([new, check, qa][authoring], [approvals][approvals]).

Or define one in code. The verifier reaches the answer only through the
`deepgym_solution` helpers ([verifiers][verifiers]):

```python
from deepgym import DeepGym, Environment

env = Environment(
    task='Write a function `add(a, b)` that returns the sum of two numbers.',
    verifier_code=(
        'from deepgym_solution import load_solution\n'
        'sol = load_solution(solution_path)\n'
        'return 1.0 if hasattr(sol, "add") and sol.add(2, 3) == 5 else 0.0\n'
    ),
)
result = DeepGym(mode='local').run(env, model_output='def add(a, b):\n    return a + b\n')
print(result.score)   # 1.0
```

## Train on the rewards

In training the answers come from a policy you don't trust, so they run in a sandbox
provider: Docker, Apple container, Daytona, Modal or E2B. Not every task runs on every
provider ([sandboxes][sandboxes]). With TRL and Docker:

```python
from datasets import Dataset
from trl import GRPOConfig, GRPOTrainer

from deepgym import DeepGym, load_environment
from deepgym.integrations.trl import make_trl_reward_fn

env = load_environment('coin_change')
reward_fn = make_trl_reward_fn(env, DeepGym(mode='docker'))   # or daytona, modal, e2b

trainer = GRPOTrainer(
    model='Qwen/Qwen2.5-0.5B-Instruct',
    reward_funcs=[reward_fn],
    args=GRPOConfig(output_dir='grpo-coin-change'),
    train_dataset=Dataset.from_list([{'prompt': env.task}] * 64),
)
trainer.train()
```

The snippet repeats one task to show the wiring. `MixedEnvironment` puts SWE-bench Pro,
Terminal-Bench 2.0 and built-ins behind one reward function. A completion whose sandbox or
verifier failed gets `None` in place of a reward. TRL 1.6+ leaves it out of the baseline
only when every reward function returned `None` for it, so a format reward added beside
this one keeps it in ([TRL][trl]).

[verl][verl] loads the same scoring from its config, and each dataset row names its
environment (`verl_rows` writes them). Its v1 trainer drops a sample without a verdict
instead of scoring it:

```yaml
reward:
  custom_reward_function:
    path: pkg://deepgym.integrations.verl
    name: compute_score
    reward_kwargs: {mode: daytona}   # or docker, apple, modal, e2b
```

The [examples][examples] cover OpenRLHF, lm-evaluation-harness, multi-turn sessions,
computer-use agents, Claude Code and Codex in the sandbox, traces, and benchmark imports.

## Agents and traces

An episode is one agent working through a multi-turn task in a sandbox. `dg.trace()`
records it while it runs, one event per line, so a crash or a killed process keeps the
steps taken so far.

Claude Code and Codex run headless inside the sandbox. The Anthropic and OpenAI
computer-use and API tool agents drive it from the host, and your own loop calls
`tr.step()` ([agents][agents]).

A trace carries its provenance, every step with its token usage and cost, and the verdict
([traces][traces]). Export them as training data:

```bash
deepgym traces export --format jsonl --out traces.jsonl             # whole traces
deepgym traces export --format parquet --rows rl --out rl.parquet   # verl / TRL rows
deepgym traces export --format atif --out atif/ --only-valid        # ATIF documents
```

`--only-valid` leaves out the traces without a verdict. Then work on what you recorded:

- [Compare two runs][compare] task by task, a base model against a checkpoint or one agent
  against another, with pass@k, pass^k and an exact significance test.
- [Scan traces][scan-traces] for what the verifier missed, such as an agent that edited the
  tests or skipped the one that kept failing.
- Hand traces to [expert review][review-queues], blind by default, and
  [calibrate][rubric] an LLM judge against the experts' labels before you train on its
  reward.
- [Build a dataset][datasets] with train, val and test splits. One prompt never lands in
  two splits, and every dropped trace is listed under the reason it was dropped.

<!-- Screenshot slot: add deepgym/docs/images/console-trace.png and console-computer-use.png, then uncomment the next line.
<p align="center"><img src="https://raw.githubusercontent.com/DeepGym/deepgym/main/deepgym/docs/images/console-trace.png" alt="A trace in the DeepGym UI" width="49%"> <img src="https://raw.githubusercontent.com/DeepGym/deepgym/main/deepgym/docs/images/console-computer-use.png" alt="A computer-use episode replayed in the DeepGym UI" width="49%"></p>
-->

## The DeepGym UI

A local web app to browse environments, score solutions on any provider, replay episodes
step by step with screenshots, and read QA reports:

```bash
pip install "deepgym[server]"
deepgym console --port 8080   # http://127.0.0.1:8080
```

Traces, labels, review queues, scans, datasets and judge agreement also have REST routes,
so you can build your own review tool or dashboard on top.

It binds to `127.0.0.1` by default, and every API call needs the per-launch token it writes
into its pages. It has no login of its own, and a blind queue hides grades only on the
queue routes. A shared setup must put reviewers behind a login that reaches only those
routes and ties each reviewer name to it ([DeepGym UI][ui], [review queues][review-queues]).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/DeepGym/deepgym/main/deepgym/docs/images/qa-report-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/DeepGym/deepgym/main/deepgym/docs/images/qa-report-light.png">
  <img alt="The QA report of the python-slugify gym in the DeepGym UI: the reference solution passes, and the empty and shortcut answers earn nothing" src="https://raw.githubusercontent.com/DeepGym/deepgym/main/deepgym/docs/images/qa-report-light.png">
</picture>

<!-- Screenshot slot: add deepgym/docs/images/console-taskset.png, then uncomment the next line.
<p align="center"><img src="https://raw.githubusercontent.com/DeepGym/deepgym/main/deepgym/docs/images/console-taskset.png" alt="A task set's leaderboard in the DeepGym UI" width="92%"></p>
-->

## Why the rewards hold up

```mermaid
flowchart LR
    task["Task"] --> policy["Model<br/>or agent"]
    policy -- "answer" --> sandbox["Sandbox"]
    sandbox --> verifier["Verifier"]
    verifier -- "judged" --> reward["Reward<br/>0 to 1"]
    verifier -- "infra failed" --> noverdict["No verdict,<br/>not trained on"]
    reward --> trainer["Trainer"]
    sandbox -. "each step" .-> trace["Trace"]
```

- A single-file answer never runs inside its verifier. The `deepgym_solution` helpers start
  it in a separate process with no network and pass back only plain data, so it can't read
  the expected outputs, print a fake score or patch the verifier
  ([how isolation works][isolation]).
- SWE-bench Pro, image-based repo tasks (`RepoPatchEnvironment`, such as MiMo), Harbor
  tasks and BigCodeBench run the answer's code next to the tests. There the sandbox, the
  test-infrastructure guard and a fresh grading sandbox do the isolating, and the reward
  is only as strong as the tests ([importers][importers]).
- Infrastructure failures are not scored. `dg.run` raises, or returns a result with
  `has_verdict` false when the verifier reports its own failure. `run_batch`, `eval` and the
  trainer reward functions return the run without a verdict.
- Failures the policy causes are scored. Failing tests, a malformed patch, a patch that
  touches test infrastructure, an answer that crashes or hangs the verifier, and a sandbox
  the agent killed all score 0.
- Masking has a cost: a policy can learn to trigger failures that look like infrastructure
  and escape the penalty. `RewardFunction`, the TRL, Axolotl and DAPO reward functions, the
  OpenRLHF endpoint, the verl agent loops and `RubricReward` warn when more than 5 in 100
  samples get no verdict. verl's `compute_score` and the lm-eval tasks don't.
- In a rubric for an LLM judge, an unmet `must` check or a met `fatal` check scores the
  answer 0 whatever else it got right.

The rules are in [the reward contract][reward-contract], [the QA gate][qa-gate] and
[rubric-judged rewards][rubric].

## What ships

| Area | Included |
|---|---|
| Environments | 38 built-ins with 29 coding tasks, 5 computer-use desktops with 8 seeded variants each, 2 tool-use tasks and 2 cyber tasks ([list][built-ins]). Single-turn, multi-turn (one live sandbox per episode, from Python or over HTTP) and computer use (screenshots in, mouse and keyboard out, scored on the state the agent leaves) |
| Benchmarks | SWE-bench Pro, Terminal-Bench 2.0 and any other Harbor dataset, BigCodeBench, HumanEval, MBPP, EvalPlus, MiMo-V2.6-RL code tasks, CyberGym, and 16 OSWorld LibreOffice tasks ([importers][importers]); `MixedEnvironment` puts several behind one reward function |
| Sandboxes | Docker, Apple container, Daytona (cloud or self-hosted), Modal and E2B; `local` for development. Linux desktops run on E2B or Daytona; Windows desktops need Daytona ([sandboxes][sandboxes]) |
| Agents | Claude Code and Codex CLI inside the sandbox, Anthropic and OpenAI computer-use and API tool agents, with turn, time and cost budgets ([agents][agents]) |
| Training and eval | [verl][verl] (reward function and agent loops), [TRL][trl], [OpenRLHF][openrlhf], [Axolotl][axolotl], [lm-evaluation-harness][lm-eval], `RewardFunction` for your own loop, and a Gymnasium-style `reset`/`step` API |
| Authoring | `deepgym new`, `check` and `qa`, controls, mutation testing and approvals ([authoring][authoring], [verifiers][verifiers]); Hugging Face Hub sharing |
| Traces | Recording, provenance and export ([traces][traces]) |
| Analysis | Run comparison, trace scanners, and versioned datasets pinned by a manifest hash ([compare][compare], [scanners][scan-traces], [datasets][datasets]) |
| Review | Labels on runs, episodes, traces and single steps; review queues for expert reviewers, blind by default; judge calibration from stored labels ([labels][labels], [review queues][review-queues], [DeepGym UI][ui]) |
| Serving | `deepgym serve`, an HTTP API with jobs and live sessions ([API server][api-server]), and [the DeepGym UI][ui] |

## Extras

| Extra | Adds |
|---|---|
| `deepgym[daytona]`, `deepgym[modal]`, `deepgym[e2b]` | Those sandbox providers |
| `deepgym[e2b-desktop]` | Linux desktops on E2B |
| `deepgym[server]` | `deepgym serve` and the DeepGym UI (`deepgym console`) |
| `deepgym[hf]` | Hugging Face Hub sharing and dataset loaders |
| `deepgym[lm_eval]` | lm-evaluation-harness tasks |
| `deepgym[traces]` | Parquet trace export |
| `deepgym[anthropic]`, `deepgym[openai]` | The built-in computer-use and API tool agents; `[anthropic]` also the Anthropic rubric judge |
| `deepgym[all]` | Everything above except `lm_eval` and the agent extras |

## Documentation

The same pages, with search, are at [deepgym.io/docs](https://deepgym.io/docs).

| Topic | Pages |
|---|---|
| Start here | [Core concepts][concepts] (how a run moves through environment, sandbox, verifier and trainer), [examples][examples] (every integration and workflow as code), [CLI reference][cli] (every `deepgym` command and its main flags) |
| Environments | [Built-ins][built-ins], [importers][importers], [sessions][sessions], [computer use][computer-use], [run in Harbor][run-in-harbor] |
| Authoring | [New, check, qa][authoring], [verifiers][verifiers], [verifier isolation][isolation], [the QA gate][qa-gate], [approvals][approvals] |
| Training | [The reward contract][reward-contract], [rubric judge][rubric], [verl][verl], [TRL][trl], [OpenRLHF][openrlhf], [Axolotl][axolotl], [lm-eval][lm-eval] |
| Running | [Sandboxes][sandboxes], [agents][agents], [DeepGym UI][ui], [API server][api-server] |
| Traces and data | [Record and export][traces], [compare][compare], [scanners][scan-traces], [datasets][datasets], [labels][labels], [review queues][review-queues] |

## For teams and labs

DeepGym is source-available under the [PolyForm Noncommercial License 1.0.0](https://github.com/DeepGym/deepgym/blob/main/LICENSE):
free for personal, research and other noncommercial use. Commercial use, including inside
a company or in a product you sell, needs a commercial license. We also build private
environments and verifiers for your tasks, deploy DeepGym privately or self-hosted, and
help set up and run RL training. Email [contact@deepgym.io](mailto:contact@deepgym.io) or
visit [deepgym.io](https://deepgym.io).

## Contributing

New environments, verifiers, benchmark importers and integrations are all welcome. Start
with a [good first issue](https://github.com/DeepGym/deepgym/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22)
and see [CONTRIBUTING.md](https://github.com/DeepGym/deepgym/blob/main/.github/CONTRIBUTING.md)
for setup, tests and releases.

## License

[PolyForm Noncommercial License 1.0.0](https://github.com/DeepGym/deepgym/blob/main/LICENSE).
Commercial use needs a license: [contact@deepgym.io](mailto:contact@deepgym.io).

[examples]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/examples.md
[concepts]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/concepts.md
[reward-contract]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/training/reward-contract.md
[rubric]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/training/rubric-judge.md
[built-ins]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/environments/built-ins.md
[importers]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/environments/importers.md
[run-in-harbor]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/environments/run-in-harbor.md
[computer-use]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/environments/computer-use.md
[desktop-failures]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/environments/computer-use.md#desktop-failures
[sessions]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/environments/sessions.md
[agents]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/agent-harnesses.md
[authoring]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/authoring/new-check-qa.md
[verifiers]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/authoring/verifiers.md
[isolation]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/authoring/verifier-isolation.md
[qa-gate]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/authoring/qa-gate.md
[approvals]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/authoring/approvals.md
[build-with-an-agent]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/authoring/build-with-an-agent.md
[verl]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/training/verl.md
[trl]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/training/trl.md
[openrlhf]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/training/openrlhf.md
[lm-eval]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/training/lm-eval.md
[axolotl]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/training/axolotl.md
[traces]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/traces.md
[compare]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/compare.md
[scan-traces]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/scanners.md
[datasets]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/datasets.md
[labels]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/labels.md
[review-queues]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/review-queues.md
[sandboxes]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/sandboxes.md
[cli]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/cli.md
[api-server]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/api-server.md
[ui]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/console.md
[changelog-fragments]: https://github.com/DeepGym/deepgym/tree/main/deepgym/changelog.d
