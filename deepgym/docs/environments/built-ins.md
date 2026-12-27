# Built-in environments

This page lists the environments that ship with the package and shows how to load
them, run them as suites, and read their source.

```python
from deepgym import list_environments, load_environment

env = load_environment('oss_python_fixes/range_equality')
for entry in list_environments():
    print(entry['path'], entry.get('type', 'coding'), entry.get('difficulty'))
```

## Coding

| Family | Environments |
|---|---|
| Python bug fixes | 6 historical issues from more-itertools. See [Python bug fixes](oss-python-fixes.md). |
| Starter examples | 20 short function tasks, 4 small file, git, HTTP and CSV tasks and a synthetic path traversal; `deepgym list --examples` names them. |

## jq command repair

The `jq-repair` suite tests one historical command-line repair using the real jq
executable and held-out bus records from the report. See [jq command repair](jq-repair.md).

## Computer use (5)

Multi-turn desktop tasks on E2B or Daytona, each with 8 seeded variants: `signup_form`,
`todo_list`, `settings_tabs`, `expense_sheet`, `file_manager`. See
[computer use](computer-use.md).

## Cyber (1)

`cyber/cve_2021_44228_log_triage` (Log4Shell log triage) uses a local synthetic target
only and runs in any mode, `local` included; see [CyberBench](../cyberbench.md) for the
rules new cyber tasks follow.

## Scoring

The jq tasks award the fraction of held-out cases passed.
Python bug fixes earn the fraction of hidden fail-to-pass cases passed, and 0 if a required case fails.
The other built-ins score 1.0 when every case passes and 0.0 otherwise, so an answer that
is right on a few cases by chance, such as a constant, earns nothing. The
share of cases passed is in `metrics['pass_fraction']` and each case is in `cases`, for
trainers that shape rewards. The cyber tasks also keep their weighted rubric in
`reward_components`.

After `pip install deepgym`, this runs locally with no account or API key (Linux needs
`bubblewrap` installed):

```python
from deepgym import DeepGym, load_environment

dg = DeepGym(mode='local')
env = load_environment('oss_python_fixes/range_equality')

answers = [env.reference_solution, '']   # the upstream fix and an empty answer
batch = dg.run_batch(env, answers)
for r in batch.results:
    print(r.score, r.passed, r.has_verdict, r.metrics)
# 1.0 True True {'pass_fraction': 1.0, 'fail_to_pass': 1.0, 'required_failed': 0}
# 0.0 False True None
```

## Suites

`load_suite(name)` and `deepgym eval --suite NAME` take a difficulty (`easy`, `medium`,
`hard`), a type (`coding`, `computer-use`, `tool-use`), `all`, or a family name such as
`oss_python_fixes` or `jq-repair`. The `coding` suite also holds the jq and
cyber tasks. Computer-use environments need an agent, so they only appear in
the `computer-use` suite, which `deepgym eval` can't run.

`--solutions-dir` holds one answer file per environment, named after it: here
`solutions/range_equality.py` holds the diff for `range_equality`.

```bash
deepgym eval --suite oss_python_fixes --solutions-dir solutions/
```

## Where they live

Each built-in is a folder in `src/deepgym/envs/` with `task.md`, `verifier.py` and
`metadata.json`, listed in the built-in registry or its pack's `registry.json`.
Single-turn tasks add a reference solution in the task language, such as a diff for
the Python bug fixes. Computer-use tasks add `setup.sh`, `variants.json` and a
`reference_actions.json` with one scripted episode per variant, and all but `file_manager`
an `app/` folder. `deepgym check NAME` prints where a built-in's folder is, and checks it; a
computer-use task needs `--mode e2b` or `--mode daytona` for that.

The test suite runs every single-turn built-in through the
[QA gate](../authoring/qa-gate.md): the reference scores 1.0 on every run, and empty, stub
and reward-hack answers earn nothing. The test suite also asks for what `deepgym check` does,
such as a reason for each failed case. The computer-use built-ins are checked with
`deepgym qa --mode daytona` or `deepgym qa --mode e2b`. To add an environment, see
[authoring](../authoring/new-check-qa.md).
