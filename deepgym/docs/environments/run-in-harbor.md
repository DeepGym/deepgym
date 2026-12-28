# Run DeepGym gyms in Harbor

[Harbor](https://harborframework.com) runs agents on task folders. `deepgym harbor export`
writes DeepGym gyms as Harbor tasks, so you can run them with any agent Harbor supports
(Claude Code, Codex, your own). Each task keeps the gym's own DeepGym verifier: a
single-turn task's Harbor reward is the score DeepGym gives the same answer, and a
multi-turn task is graded on the `/app` folder the agent leaves
([how that differs](importers.md#harbor-tasks)).

## Export

Name gyms, sets or gym folders. A set stands for every gym in it: `oss_python_fixes` is
the six Python bug fixes, and a name you gave `deepgym register --as NAME` is that set.
Registered and set names ignore case, and a registered gym named twice is exported once.

```bash
deepgym harbor export oss_python_fixes jq_repair --out ./deepgym-tasks
deepgym harbor export ./my_gym --out ./deepgym-tasks
```

`--taskset ID` adds the gyms of a task set you made in the DeepGym UI (`--db` names its
database when it isn't `~/.deepgym/console.db`):

```bash
deepgym harbor export --taskset 3f9c2a1b7d4e --out ./deepgym-tasks
```

The output folder holds one task folder per gym and a `manifest.json` that lists them.
A gym that can't be exported is named on stderr with the reason (`Not exported: NAME:
...`), the others are still written, and the command exits 1. It exits 2 if nothing is wrong
but a name that is not there, or a task folder that exists already or can't be written. One
that exists is never replaced. Exporting into the same folder again adds to the manifest.
A killed export can leave a hidden `.deepgym-export-...` folder in the output folder, with
the task it was writing. Neither Harbor nor DeepGym lists it as a task, and it is safe to
delete when no export into the folder is running.

`manifest.json` has one entry per task:

| Field | Meaning |
|---|---|
| `folder` | The task folder, next to `manifest.json` |
| `environment` | The DeepGym gym it came from: its name as `deepgym list` prints it, or its folder's name |
| `deepgym_version` | The deepgym version that exported it |
| `environment_sha256` | The gym's fingerprint, the same `environment_sha256` a DeepGym trace of it records |
| `qa.approval` | `pass` when the gym has an approval record (`deepgym qa --approve`) that still approves it, `fail` when it has one that doesn't (its files changed since, or the record did not pass or was made under other QA rules), `none` when it has none |
| `qa.checks` | Each QA check of that approval and its status, such as `reference_passes` and `empty_fails`. One that did not run is `skip`, and so is `mutants_killed` in an approval made without `--mutants`. Empty unless `qa.approval` is `pass` |

The gyms bundled with the package have no approval records, so their `qa.approval` is
`none`.

## Run

Run the folder with Harbor's own CLI. Check it first with Harbor's oracle agent, which
runs each task's reference solution, and its no-op agent: every task should score 1.0
and 0.0.

```bash
harbor run -p ./deepgym-tasks -a oracle -e e2b
harbor run -p ./deepgym-tasks -a nop -e e2b
harbor run -p ./deepgym-tasks -a claude-code -m anthropic/claude-opus-5-5 -e e2b
```

We run the exports on E2B with Harbor 0.28.0. The tasks need a Harbor environment that
builds `environment/Dockerfile` (and a multi-turn task's `tests/Dockerfile`), runs the
verifier in a separate sandbox, and can turn the network off.

What the agent gets:

- A shell as the unprivileged user `agent`, in `/app`, with no network. Harbor opens the
  agent's own model endpoint while it runs (and turned Claude Code's web search off in
  our runs).
- `instruction.md`: the gym's task, then where to put the answer. A single-turn gym asks
  for a file: `/app/solution.py` for a Python module, `/app/solution.diff` for a unified
  diff, `/app/solution.jq` for a jq filter, as the gym's reference answer is. A multi-turn
  gym starts `/app` with its files and setup, and grades `/app` as the agent leaves it.
- No time or step limit from the task. Set them in your Harbor job configuration if you
  want them.

The image is the gym's `image`, or `python:3.12-slim`, with the `agent` user and `/app`.
A jq gym's image gets jq from apt when it has none (1.7.1 on `python:3.12-slim`). Its
verifier requires jq 1.7 or later, so the image fails to build, with that reason, when its
jq is older.

If the gym's verifier, its setup or its own solution calls git, the image gets git from apt too,
and the export says that the gym calls git. The image fails to build, with that reason, if it
has no git and apt can't install it. If only a file under `repo/` names a git command, such as a
readme, such a build goes on without git, and Harbor doesn't show that. You notice it when the
oracle agent doesn't score 1.0. In both cases put git in the gym's image, like anything else that
a gym needs.

## What the reward means

A separate sandbox with no network gets only the answer file (or `/app`) and runs the
gym's DeepGym verifier on it, with the agent's code run as another user that can't read
the verifier. In the trial folder, `verifier/reward.json` holds the reward and
`verifier/verifier.out` the verifier's verdict: its score, whether it passed, its details
and, for most gyms, each case.

- The reward is the verifier's score, from 0 to 1. Many gyms give partial credit, such as
  the fraction of hidden cases passed. Few task texts say how they are scored: a trial's
  `verifier/verifier.out` shows what its score counted.
- Reward 0 is also written, with the reason, when the agent's work stopped the grade
  after the verifier read it: the verifier ran past its time limit or ran out of memory,
  crashed, or printed no verdict, or a multi-turn `/app` had an entry root couldn't
  check.
- No reward is written when the task's own grading failed before it read the agent's
  work. Harbor then reports the trial as an exception. Count it as a failed run, not as a
  0 for the agent.

## What doesn't export

| Gym kind | Examples | Why |
|---|---|---|
| Computer use | `signup_form`, `todo_list`, `settings_tabs`, `expense_sheet`, `file_manager`, imported OSWorld tasks | They need a desktop: screenshots in, mouse and keyboard out. A Harbor task gives its agent a shell only. |
| Benchmarks that score themselves | `terminal_bench_2`, `swebench_pro` | They run their own harness and have no DeepGym verifier to export. |
| Harbor tasks imported into DeepGym | tasks from `deepgym harbor import` | They are Harbor tasks already: run the originals. |
| Gyms that boot from a snapshot | any gym with `snapshot` set | A Harbor task carries only its image. Set an `image` that holds the snapshot's dependencies instead. |
| Multi-turn gyms that need more than a shell and a folder | API `tools`, `root_service_start`, a step verifier, `volumes`, a final verifier that reads `DEEPGYM_AGENT_HOME` or `DEEPGYM_FINAL_REPLY`, no final verifier | Harbor gives the agent a shell, grades one reward from the final state, and sends only `/app` to the verifier. API tools need credentials only DeepGym's tool runner holds. |

A multi-turn gym is also refused when a starting file is outside its work directory or a
reference action can't be replayed by a script. Settings that belong to the agent are
not carried: `max_steps`, `setup_timeout`, `allowed_actions`, `cli_provider_egress` and
`cli_web_search`. A gym without a reference solution exports without
`solution/solve.sh`, so the oracle agent can't run it.

For how the task files are laid out and graded, see
[Export to Harbor](importers.md#harbor-tasks).
