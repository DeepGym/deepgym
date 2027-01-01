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

**New here?** [Start here][start] names the first command for what you have, and the way from a
repository to a gym that you can trust.

## What it does

- Builds gyms from your own tasks and workflows, graded on a single answer, a multi-turn
  agent session or a desktop task. Claude Code or Codex can write the first version from your
  repository's history, with `deepgym build ./repo --agent claude`
  ([what it needs](#build-a-gym)).
- Checks each gym's grader before you train on it. The reference solution must pass, and an
  empty answer, cheat answers and broken versions of the reference must fail.
- Runs models and agents in isolated sandboxes, on your machine or in the cloud, with the
  grader kept apart from the model's code.
- Records the runs of `deepgym screen`, of jobs in the DeepGym UI and of your own agent loop
  under `dg.trace()` as step-by-step traces, with token usage, the verdict and the cost when
  it is known.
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

## Quickstart

On Windows, use [WSL][wsl] with Ubuntu, and follow the steps for Linux there. Type the commands
below in its terminal, not in PowerShell, and `cd ~` before them: opened from PowerShell, that
terminal starts in a Windows folder.

You need Python 3.10 or later: check with `python3 --version`. A Mac's own is 3.9, and `pip`
then says only `No matching distribution found`. [python.org](https://www.python.org/downloads/)
has a newer one. On Linux you also need `bubblewrap` ([how to set it up][local-on-linux]), and on
Debian and Ubuntu `python3-venv`:
`sudo apt update && sudo apt install bubblewrap python3-venv`. You need no account and no API key.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install "deepgym[server]"

deepgym new my_gym --kind function
deepgym check ./my_gym
deepgym qa ./my_gym --mutants
deepgym register ./my_gym
deepgym console
```

`new` writes a small gym that works, for you to rewrite for your own task. `check` runs its
reference solution, which must pass, and an empty answer, which must fail. `qa --mutants`
runs the [QA gate](#the-qa-gate) on its grader, with broken versions of the reference, which
must fail too. `register` lists the gym in the DeepGym UI, and `console` serves the UI at
http://127.0.0.1:8080 until you press Ctrl-C (`--port` picks another port). In another
terminal, run `source .venv/bin/activate` first.

That gym is an example. For one from your own data, go on to [Build a gym](#build-a-gym).

## Build a gym

On disk, a gym is a folder with `task.md` (the prompt the model sees), `verifier.py` (the
grader), a reference solution that must score 1.0, and `metadata.json`. Have a coding agent
write it, or write it yourself.

### With Claude Code or Codex

```bash
deepgym build ./repo --agent claude
```

Put the path of your own repository in place of `./repo`. If its code imports packages, put
[those packages where the gym runs][packages] first. Claude Code picks a fix from its
history and writes a gym from it: the task, the grader, the reference solution and wrong
answers that must fail. Then DeepGym runs the QA gate on the gym. With `--request issue.md`,
a file with the words of an issue that is fixed there, Claude Code looks for that fix, and the
task keeps the issue's words. In place of a repository you can give a dataset with its
resolutions, an app's recorded workflows or a URL ([build with an agent][build-with-an-agent]).

- **Claude Code** 2.1.352 or later must be installed and signed in, or have an API key. On
  Linux its sandbox needs `bubblewrap` and `socat`. For Codex, use `--agent codex --headless`.
  What the agent reads goes to its model provider, as in any other session.
- **Docker** must be running, or name a cloud sandbox with `--mode e2b` or `--mode modal`
  ([sandboxes][sandboxes]). The build tries it first, and stops if it does not work.
  `--mode local --unsafe-local-qa` works without either, but it runs the agent's grader as
  your own user.
- **Time:** builds with Claude Code took us 8 to 76 minutes, most of them under half an hour. Ten
  from two small Python repositories took 8 to 16.
- **`--headless`** leaves the build alone: the agent asks nothing, and the gate starts by
  itself. Without it, Claude Code works in your terminal. First it asks for a color theme,
  whether to use your API key if you have set one, and whether you trust the folder. Choose
  Yes for the key and the folder: No is marked both times. Its security notes in between wait
  for Enter. After that its commands run in a sandbox and do not ask you. Type `/exit` when the
  agent is done, and the gate starts.

### By hand, in Python or from Harbor

- `deepgym new NAME --kind KIND` writes a template gym that passes every check, for you to
  rewrite. `function` and `script` gyms grade a function or a stdin/stdout program,
  `repo-patch` gyms grade a diff to the files in the gym's `repo/` folder, and `multi-turn`
  gyms grade what an agent leaves in its work folder ([new, check, qa][authoring]). All four
  can pass on your own machine, but a `multi-turn` gym that grades code needs `--mode e2b` for
  `deepgym qa --mutants`. In Docker, DeepGym cannot grade code that an agent wrote in a session.
- In Python, `Environment`, `MultiTurnEnvironment` and `ComputerUseEnvironment` define a
  gym in code, desktop tasks included ([concepts][concepts], [computer use][computer-use]).
- `deepgym harbor import` reads tasks in the Harbor task format ([Harbor tasks](#harbor-tasks)).

### After the gate passes

Before you train on a gym, see that no wrong answer of your own earns full marks. `deepgym build`
prints the gym's folder on its `Gym:` line. Write a few wrong answers from its `task.md`, and from
the code in `repo/` if it has any, before you open `verifier.py` or `controls/`. Then score them:

```bash
deepgym run ./my_gym --solution wrong.py --mode docker
```

- Read `verifier.py` before you train on the gym. With `--mode local`, read it before you score,
  since it then runs on your own machine as you.
- Take the `--mode` of the build, which is Docker unless you gave another. If you built with an
  image of your own, the gym names it. Without `--mode` the grader runs in Daytona if
  `DAYTONA_API_KEY` is set, otherwise on your own machine as your user.
- Score the gym's own `reference_solution.py` or `reference_solution.diff` first. If that does not
  get full marks, something is missing there, such as a package, and a 0 says nothing about an
  answer.
- The answer to a `repo-patch` gym is a diff, and one that does not apply gets 0 too. A
  `multi-turn` gym takes answers only as [controls][controls]: put each wrong one into its
  `controls/must_fail/` as a JSON list of actions, and `deepgym qa` fails if one gets full marks.
- With several answers, put them into a folder. `deepgym qa ./my_gym --answers FOLDER --mode docker`
  scores the reference first, names those that get full marks, and tries them all again in each
  later `deepgym qa` of the gym ([answers from outside][answers]). For a gym that takes patches, and
  for a Harbor task, `--second-ai claude` lets Claude Code write them, without seeing the grader
  ([how][second-ai]).
- If a wrong one gets full marks, repair `verifier.py` and score it again, or
  [let an agent repair the grader][repair].

Then put the gym to use:

1. `deepgym register FOLDER` lists the gym in the DeepGym UI and in `deepgym list`, as
   `local/<folder name>`. The folder is linked, not copied.
2. `deepgym console` shows its files, its QA report, each graded attempt of `deepgym screen` step
   by step, and the runs that you start there. What you try with `deepgym run` is not among them.
3. `deepgym screen FOLDER` measures how hard it is, by the attempts of a model. Until then the
   `difficulty` in its `metadata.json` is `unmeasured`, or a guess of whoever built it.

The third needs an API key in `ANTHROPIC_API_KEY`, the SDK for it, and Docker or a cloud sandbox
such as `--mode e2b` ([sandboxes][sandboxes]). The model's provider bills the attempts. For a gym in
which an agent works step by step, take `anthropic-tool` in place of `anthropic-completion`:

```bash
pip install "deepgym[anthropic]"
deepgym screen ./my_gym --agent anthropic-completion --model claude-opus-5-6 --effort high --mode docker
```

Without an API key, the Claude Code you already have will do for both kinds of gym. It gets none of
its own tools, and what it does in a gym happens in the gym's sandbox ([how][own-claude-code]):

```bash
deepgym screen ./my_gym --agent claude-code --model opus --effort high --mode docker
```

With `--mode local --allow-local-exec`, `screen` needs no Docker and no cloud, but on Linux it needs
`bubblewrap` ([how to set it up][local-on-linux]). The model's code then runs on your own machine,
and on a Mac it can read that key or login.

Without `--effort high` the model thinks as hard as it can: that takes much longer, costs more, and
may never lead to an answer. Try that only with a task that isn't solved at `high`, before you call it
hard. The command makes 8 graded attempts and records each as a trace.
`screen.jsonl` holds the gym's pass rate, the spread of its rewards and the trace ID of every
attempt. The agent must fit the gym: one reply from a model API for a gym that grades a single
answer, or a tool-calling, computer-use or coding-agent CLI loop for a session. `claude-code` does
both ([harnesses][harnesses] lists them and what each needs).

## Install

`pip install deepgym` installs the library and the command line. Extras add the DeepGym UI and
API server (`deepgym[server]`), Parquet export (`deepgym[traces]`), and the SDKs for each
cloud sandbox and for the model APIs DeepGym calls: [sandboxes][sandboxes] and
[harnesses][harnesses] name them. `deepgym[all]` installs all of these except the model API
SDKs, plus the dataset libraries and the test tools.

The docs in this repository describe the `main` branch. `pip install deepgym` installs the
latest release, and the files in [`changelog.d/`][changelog-fragments] say what that
release does not have yet.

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
your own loop under `dg.trace()`, it records each attempt as a trace. A trainer,
`deepgym run` and `deepgym run-batch` save none. In a session, each step is written as it
happens, so a crash keeps the steps taken so far. An attempt with a single answer is written
once it ends. A trace holds the provenance (hashes of the gym's files, the sandbox image, the
library version, the model and its settings), every step with the model messages, token usage
and cost behind it where these are known, and the verdict ([traces][traces]).

Traces are JSONL files in `~/.deepgym/traces/`, and the DeepGym UI shows them step by step.
Export them as training data:

```bash
deepgym traces export --format jsonl --out traces.jsonl
deepgym traces export --format parquet --rows rl --out rl.parquet
deepgym traces export --format atif --out atif/ --only-valid
```

The first writes whole traces, the second one conversation and its reward per row, and the
third the Agent Trajectory Interchange Format. `--only-valid` leaves out the traces without a
verdict, and Parquet needs `deepgym[traces]`. From the same traces you can
[compare two runs][compare] task by task with a significance test, [scan them][scan-traces]
for what the grader missed, and [build a dataset][datasets] with train, validation and test
splits that never share a prompt.

## Train and evaluate

A gym's grader is also its reward. DeepGym hands it to [verl][verl], [TRL][trl],
[OpenRLHF][openrlhf] and [Axolotl][axolotl] as a reward function, runs gyms as
[lm-evaluation-harness][lm-eval] tasks, and gives your own training loop `RewardFunction`,
which returns a score from 0 to 1 for each completion, or `None` for a run without a
verdict.

`deepgym screen` measures how often a model earns full credit on each gym and how much its
rewards vary, and `--keep` writes out the gyms where the model's results are mixed, the
ones it can learn from ([screen][screen]). `deepgym compare` takes the reports of two models
and says which one solved more, and whether that may be chance ([compare][compare]).

For open-ended answers with no code to run, a
[rubric judge][rubric] has a model mark each check of a rubric as met or unmet, and you can
measure its agreement with expert labels before you train on it.

## Harbor tasks

[Harbor](https://harborframework.com) task folders hold an instruction, a test script and
a container image. DeepGym reads them as gyms and writes its gyms as Harbor tasks:

```bash
deepgym harbor import ./tasks --register mine
deepgym harbor export ./my_gym --out ./harbor-tasks
```

The first loads each task as `mine/<task>`, graded by its own tests in a fresh sandbox. The
second writes a task folder per gym and a `manifest.json`. An exported gym keeps its DeepGym
grader, and the manifest says whether its QA approval still holds
([import][harbor-import], [export][run-in-harbor]).

## Documentation

The same pages, with search, are at [deepgym.io/docs](https://deepgym.io/docs).

| Topic | Pages |
|---|---|
| Start here | [What do you have?][start] (the first command for it), [core concepts][concepts] (how a run moves through gym, sandbox, grader and trainer), [examples][examples] (every integration and workflow as code), [CLI reference][cli] (every `deepgym` command and its main flags) |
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

[start]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/start.md
[examples]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/examples.md
[concepts]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/concepts.md
[cli]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/cli.md
[authoring]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/authoring/new-check-qa.md
[build-with-an-agent]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/authoring/build-with-an-agent.md
[packages]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/authoring/build-with-an-agent.md#packages-that-your-code-needs
[verifiers]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/authoring/verifiers.md
[isolation]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/authoring/verifier-isolation.md
[qa-gate]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/authoring/qa-gate.md
[controls]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/authoring/qa-gate.md#controls
[answers]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/authoring/qa-gate.md#answers-of-somebody-who-has-not-seen-the-verifier
[second-ai]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/authoring/second-ai.md
[repair]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/authoring/second-ai.md#let-an-agent-repair-the-verifier
[approvals]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/authoring/approvals.md
[sessions]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/environments/sessions.md
[computer-use]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/environments/computer-use.md
[importers]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/environments/importers.md
[harbor-import]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/environments/importers.md#harbor-tasks
[run-in-harbor]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/environments/run-in-harbor.md
[sandboxes]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/sandboxes.md
[local-on-linux]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/sandboxes.md#local-runs-on-linux
[wsl]: https://learn.microsoft.com/en-us/windows/wsl/install
[harnesses]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/screen.md#select-tasks-and-a-harness
[screen]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/screen.md
[own-claude-code]: https://github.com/DeepGym/deepgym/blob/main/deepgym/docs/screen.md#the-claude-code-you-already-have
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
