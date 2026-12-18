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

**Build RL environments from your own tasks, test their graders before you train on them,
and record what models and agents do, step by step.**

DeepGym is a Python library and command-line tool for teams that build reinforcement
learning (RL) environments and train or evaluate models and agents on them. DeepGym calls
an environment a gym: a task, a grader that scores each answer from 0 to 1, and a reference
solution that shows the task can be solved.

## What it does

- Builds gyms from your own tasks and workflows, graded on a single answer, a multi-turn
  agent session or a desktop task.
- Checks each gym's grader before you train on it. The reference solution must pass, and an
  empty answer, cheat answers and broken versions of the reference must fail.
- Runs models and agents in isolated sandboxes, on your machine or in the cloud, with the
  grader kept apart from the model's code.
- Records model and agent runs as step-by-step traces, with token usage, the verdict and
  the cost when it is known.
- Exports traces for training and evaluation, and provides gyms as reward functions for
  verl, TRL, OpenRLHF and Axolotl.
- Imports tasks in the Harbor task format and exports gyms as Harbor tasks.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/DeepGym/deepgym/main/deepgym/docs/images/qa-report-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/DeepGym/deepgym/main/deepgym/docs/images/qa-report-light.png">
  <img alt="The QA report of the python-slugify gym in the DeepGym UI: the reference solution passes, and the empty and shortcut answers earn nothing" src="https://raw.githubusercontent.com/DeepGym/deepgym/main/deepgym/docs/images/qa-report-light.png">
</picture>

The QA report of a gym that a coding agent built from the python-slugify source: the
reference passes all 31 cases, the empty answer and five cheat answers score 0, and all
eight broken versions of the fix fail.

## Install

```bash
pip install deepgym
```

Python 3.10 or later. On Linux, local runs need `bubblewrap`. Extras add the DeepGym UI and
API server (`deepgym[server]`), Parquet export (`deepgym[traces]`), and the SDKs for each
cloud sandbox and for the model APIs DeepGym calls: [sandboxes][sandboxes] and
[harnesses][harnesses] name them. `deepgym[all]` installs all of these except the model API
SDKs, plus the dataset libraries and the test tools.

The docs in this repository describe the `main` branch. `pip install deepgym` installs the
latest release, and the files in [`changelog.d/`][changelog-fragments] say what that
release does not have yet.

## Quickstart

Start from a gym folder of your own, or from the template below. `deepgym build` writes a
gym from real history ([build a gym](#build-a-gym)).

```bash
pip install "deepgym[server]"   # plus the extras for your sandbox and model API

# Make a gym folder from a template that passes every check, then rewrite it for your task
deepgym new my_gym --kind function

# Check the folder: it loads, the reference passes, an empty answer fails
deepgym check ./my_gym

# Run the QA gate in your sandbox, with broken versions of the reference
deepgym qa ./my_gym --mutants --mode "$SANDBOX"

# Run 8 graded attempts by a model, each recorded as a trace
deepgym screen ./my_gym --agent "$AGENT" --model "$MODEL" --mode "$SANDBOX" \
  --attempts 8 --out screen.jsonl

# Read the traces step by step at http://127.0.0.1:8080
deepgym console
```

`$SANDBOX` is where answers run: a container on your machine or a cloud sandbox
([sandboxes][sandboxes]). `$AGENT` is the harness that calls `$MODEL`, and it must fit the
gym: one reply from a model API for a gym that grades a single answer, or a tool-calling,
computer-use or coding-agent CLI loop for a session ([harnesses][harnesses] lists them and
what each needs). `screen.jsonl` holds each gym's pass rate, the spread of its rewards and
the trace ID of every attempt.

## Build a gym

On disk, a gym is a folder with `task.md` (the prompt the model sees), `verifier.py` (the
grader), a reference solution that must score 1.0, and `metadata.json`. There are four ways
to make one.

- `deepgym new NAME --kind KIND` writes a template gym that passes every check, for you to
  rewrite. `function` and `script` gyms grade a function or a stdin/stdout program,
  `repo-patch` gyms grade a diff to the files in the gym's `repo/` folder, and `multi-turn`
  gyms grade what an agent leaves in its work folder ([new, check, qa][authoring]).
- `deepgym build SOURCE` starts a coding-agent CLI with DeepGym's authoring guide to write a
  gym from real history: a repository's issues and merged fixes, a dataset's records and
  their resolutions, or an app's recorded workflows. Then it runs the QA gate on the gym
  ([build with an agent][build-with-an-agent]).
- In Python, `Environment`, `MultiTurnEnvironment` and `ComputerUseEnvironment` define a
  gym in code, desktop tasks included ([concepts][concepts], [computer use][computer-use]).
- `deepgym harbor import` reads tasks in the Harbor task format ([Harbor tasks](#harbor-tasks)).

`deepgym register FOLDER` lists a gym folder in `deepgym list` and the DeepGym UI as
`local/<folder name>`. The folder is linked, not copied.

## The QA gate

A policy learns whatever the grader pays for, shortcuts included. Before you train on a
gym, `deepgym qa` runs its grader on answers whose right score is known, and fails the gym
when:

- the reference solution doesn't score 1.0, or scores differently when run again;
- an empty answer, or a stub of the reference's functions, earns any reward;
- one of DeepGym's cheat answers earns any reward, such as code that returns a constant or
  echoes its input, or a patch that tampers with the tests;
- in a multi-turn gym, an agent that acts at random or uses every allowed action earns any
  reward;
- one of the gym's own answers in `controls/` scores other than it should;
- with `--mutants`, a broken version of the reference passes or gets full marks.

Where DeepGym's cheat answers don't fit the gym's answer format, the gym needs a shortcut
answer of its own in `controls/must_zero/`, or it can't pass.
`deepgym qa --approve --by NAME` stores a passing report with a hash of every file in the
gym, and `deepgym check` then fails when a file changes ([the QA gate][qa-gate],
[approvals][approvals]).

## Isolated runs

Answers from a model run in a sandbox, a container on your machine or a cloud sandbox,
picked with `--mode` ([sandboxes][sandboxes]). The `local` mode is for development: it runs
a single answer under the operating system's sandbox, and an agent's actions with no
isolation. Wherever the task allows, the grader is kept apart from the model's code:

- A single answer runs as its own process. The grader calls it through DeepGym's solution
  helpers, which pass only plain data, so the answer can't read the grader's files or write
  the verdict ([verifier isolation][isolation]).
- In a session, the agent runs as an unprivileged user, and the grader runs as a separate
  user that the agent can't read or replace ([sessions][sessions]).
- Harbor tasks are graded in a fresh sandbox.

A run that fails before the model's answer comes into play, such as when the sandbox can't
start or a call to the model API fails, gets no verdict instead of a 0, and the trainer
integrations keep it out of training where the trainer allows. A failure the model causes,
like a crash in its own code or a patch that doesn't apply, scores 0
([reward contract][reward-contract]).

## Traces

When DeepGym runs a model or agent, through `deepgym screen`, a job in the DeepGym UI or
your own loop under `dg.trace()`, it records each attempt as a trace. The trace is written
as the run goes, so a crash keeps the steps taken so far. It holds the provenance (hashes
of the gym's files, the sandbox image, the library version, the model and its settings),
every step with the model messages, token usage and cost behind it where these are known,
and the verdict ([traces][traces]).

Traces are JSONL files in `~/.deepgym/traces/`, and the DeepGym UI shows them step by step.
Export them as training data:

```bash
deepgym traces export --format jsonl --out traces.jsonl             # whole traces
deepgym traces export --format parquet --rows rl --out rl.parquet   # one conversation and its reward per row
deepgym traces export --format atif --out atif/ --only-valid        # Agent Trajectory Interchange Format
```

`--only-valid` leaves out the traces without a verdict, and Parquet needs
`deepgym[traces]`. From the same traces you can [compare two runs][compare] task by task
with a significance test, [scan them][scan-traces] for what the grader missed, and
[build a dataset][datasets] with train, validation and test splits that never share a
prompt.

## Train and evaluate

A gym's grader is also its reward. DeepGym hands it to [verl][verl], [TRL][trl],
[OpenRLHF][openrlhf] and [Axolotl][axolotl] as a reward function, runs gyms as
[lm-evaluation-harness][lm-eval] tasks, and gives your own training loop `RewardFunction`,
which returns a score from 0 to 1 for each completion, or `None` for a run without a
verdict.

`deepgym screen` measures how often a model earns full credit on each gym and how much its
rewards vary, and `--keep` writes out the gyms where the model's results are mixed, the
ones it can learn from ([screen][screen]). For open-ended answers with no code to run, a
[rubric judge][rubric] has a model mark each check of a rubric as met or unmet, and you can
measure its agreement with expert labels before you train on it.

## Harbor tasks

[Harbor](https://harborframework.com) task folders hold an instruction, a test script and
a container image. DeepGym reads them as gyms and writes its gyms as Harbor tasks:

```bash
deepgym harbor import ./tasks --register mine          # validate, then load each as mine/<task>
deepgym harbor export ./my_gym --out ./harbor-tasks    # a task folder per gym, and a manifest.json
```

An imported task is graded by its own tests in a fresh sandbox. An exported gym keeps its
DeepGym grader, and the manifest says whether its QA approval still holds
([import][harbor-import], [export][run-in-harbor]).

## Documentation

The same pages, with search, are at [deepgym.io/docs](https://deepgym.io/docs).

| Topic | Pages |
|---|---|
| Start here | [Core concepts][concepts] (how a run moves through gym, sandbox, grader and trainer), [examples][examples] (every integration and workflow as code), [CLI reference][cli] (every `deepgym` command and its main flags) |
| Building gyms | [New, check, qa][authoring], [build with an agent][build-with-an-agent], [verifiers][verifiers], [sessions][sessions], [computer use][computer-use], [importers][importers], [run in Harbor][run-in-harbor] |
| Checking gyms | [The QA gate][qa-gate], [approvals][approvals], [verifier isolation][isolation], [screen][screen] |
| Running | [Sandboxes][sandboxes], [agents][agents], [DeepGym UI][ui], [API server][api-server] |
| Training | [The reward contract][reward-contract], [rubric judge][rubric], [verl][verl], [TRL][trl], [OpenRLHF][openrlhf], [Axolotl][axolotl], [lm-eval][lm-eval] |
| Traces and data | [Record and export][traces], [compare][compare], [scanners][scan-traces], [datasets][datasets], [labels][labels], [review queues][review-queues] |

## For teams and labs

DeepGym is source-available under the [PolyForm Noncommercial License 1.0.0](https://github.com/DeepGym/deepgym/blob/main/LICENSE):
free for personal, research and other noncommercial use. Commercial use, including inside
a company or in a product you sell, needs a commercial license. We also build private gyms
and graders for your tasks, deploy DeepGym privately or self-hosted, and help set up and
run RL training. Email [contact@deepgym.io](mailto:contact@deepgym.io) or visit
[deepgym.io](https://deepgym.io).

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
[cli]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/cli.md
[authoring]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/authoring/new-check-qa.md
[build-with-an-agent]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/authoring/build-with-an-agent.md
[verifiers]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/authoring/verifiers.md
[isolation]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/authoring/verifier-isolation.md
[qa-gate]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/authoring/qa-gate.md
[approvals]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/authoring/approvals.md
[sessions]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/environments/sessions.md
[computer-use]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/environments/computer-use.md
[importers]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/environments/importers.md
[harbor-import]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/environments/importers.md#harbor-tasks
[run-in-harbor]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/environments/run-in-harbor.md
[sandboxes]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/sandboxes.md
[harnesses]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/screen.md#select-tasks-and-a-harness
[screen]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/screen.md
[agents]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/agent-harnesses.md
[ui]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/console.md
[api-server]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/api-server.md
[reward-contract]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/training/reward-contract.md
[rubric]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/training/rubric-judge.md
[verl]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/training/verl.md
[trl]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/training/trl.md
[openrlhf]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/training/openrlhf.md
[axolotl]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/training/axolotl.md
[lm-eval]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/training/lm-eval.md
[traces]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/traces.md
[compare]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/compare.md
[scan-traces]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/scanners.md
[datasets]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/datasets.md
[labels]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/labels.md
[review-queues]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/review-queues.md
[changelog-fragments]: https://github.com/DeepGym/deepgym/tree/main/deepgym/changelog.d
