# CLI reference

This page lists every `deepgym` command with its main flags. Run
`deepgym <command> --help` for the full list, and `deepgym --version` for the installed
version. What each command exits with is in [one table](#exit-codes).

Flags that take a task, verifier or solution (`--task`, `--verifier`, `--solution`) accept
a file path or the text itself. The name of a file that is not there, such as `wrong.py`, is an
error.

`--mode` says where `run`, `run-batch`, `eval`, `check` and `qa` run verifiers and solutions:
`local` (this machine), `docker` or another [sandbox](sandboxes.md). The first three take `auto`
if you give none, which is Daytona when `DAYTONA_API_KEY` is set and otherwise `local`. `check`
and `qa` take `local`.

## Scoring

| Command | What it does | Main flags |
|---|---|---|
| `deepgym run [ENV]` | Score one solution against an environment folder or a registered environment, or against a task and verifier | `--solution` (required); `ENV`, or `--task` and `--verifier`; `--timeout` (default: the environment's own, 30 s without `ENV`), `--snapshot`, `--mode` (default `auto`), `--json` (the whole result) |
| `deepgym run-batch` | Score every `.py` file in a folder | `--task`, `--verifier`, `--solutions-dir` (required); `--max-parallel` (default 10), `--timeout`, `--snapshot`, `--mode` (default `auto`) |
| `deepgym eval` | Score solutions against a suite of built-in environments | `--suite` (`easy`, `medium`, `coding`, `all` or a family), `--solutions-dir` with one `<env>.py` per environment; `--max-parallel` (default 100), `--mode` (default `auto`) |
| [`deepgym screen`](screen.md) | Measure full-credit rate and reward variance over repeated attempts | Task names, folders, `FILE.py:NAME`, `--suite` or `--harbor`, plus `--model`, `--agent`, `--effort`, `--mode`, `--attempts`, `--min-valid`, `--out`, `--keep`, `--gate`, `--concurrency`, `--prices`, `--max-spend` |
| [`deepgym compare A B`](compare.md#with-one-command) | Say whether one model solves more than another, or whether that may be chance, from two reports of `deepgym screen` or the traces of two runs | `--json` (the whole report) |

```bash
deepgym run ./my_gym --solution solution.py
deepgym run --task task.md --verifier verifier.py --solution solution.py
deepgym eval --suite oss_python_fixes --solutions-dir solutions/
```

`run` loads `ENV` as `qa` does: the folder if `ENV` is an existing directory, otherwise the
registered environment of that name. A folder brings what its `metadata.json` names
(support files, timeouts, verifier mode), which `--task` and `--verifier` alone do not, so
use `ENV` for a folder from `deepgym new`. `run` scores an answer on one environment: given
the name of a [set](#environments), it names those in it and scores nothing. When an answer
fails, it lists the first 20 failed cases, each with its reason
([example](authoring/new-check-qa.md#use-it)).

Before `run`, `check` or `qa` runs a grader from `deepgym build` on this machine, it says on
stderr that an agent wrote it. That is one line for the whole command, also for a set of gyms.
It knows such a gym from the build's record, wherever the folder lies and whatever its name is.
It says nothing about a gym from another machine, nor about a copy whose `verifier.py` you
changed. Once the folders that the build left are gone, that holds for any change to the gym.

A run without a verdict prints as `ERROR (<error_type>)` with its cause, and totals show
the judged numbers beside the headline ones, for example
`Pass Rate: 63.00% (judged 70.00%, 10.00% no verdict)`.

## Environments

| Command | What it does | Main flags |
|---|---|---|
| `deepgym list` | Print registered environment names, one per line | `--examples` (the bundled starter examples too) |
| `deepgym new NAME` | Scaffold a working environment folder | `--kind` (`function`, `script`, `repo-patch`, `multi-turn`; required), `--dir`; for a repo patch `--from COMMIT --files PATH ...` and `--repo` |
| `deepgym build SOURCE` | Build a gym from real history with a coding agent and run QA, or with `--repair GYM` in place of a source [repair a gym](authoring/second-ai.md#let-an-agent-repair-the-verifier) in a copy, or with `--resume WORKSPACE` [go on with a build that ended early](authoring/build-with-an-agent.md#go-on-with-a-build-that-ended-early) | `--agent claude\|codex` (required, but not with `--resume`), `--headless` (required for `codex`), `--request FILE_OR_TEXT` (the words of the request to build from), `--out`, `--mode` (default `docker`), `--image NAME` (what the gym runs in, with the packages of its code), `--unsafe-local-qa` (required for `--mode local`) |
| `deepgym check ENV` | Validate a folder, or else the registered environment of that name, and run its reference, empty and stub solutions. On a Harbor task folder only `--mode e2b` runs anything: it builds the image and checks that `solution/solve.sh` scores 1.0 and the empty answer 0.0 ([check a Harbor task](environments/importers.md#check-a-harbor-task)) | `--mode` (default `local`), `--logs DIR` (Harbor task; default `~/.deepgym/checks/<task>`) |
| `deepgym qa [ENV ...]` | Quality-gate registered environments, sets or folders | `--all`, `--mode`, `--reruns` (default 3), `--mutants`, `--answers FOLDER` ([answers of somebody who has not seen the verifier](authoring/qa-gate.md#answers-of-somebody-who-has-not-seen-the-verifier)), `--second-ai claude` ([let a second AI write them](authoring/second-ai.md); for another model than the usual one its full name, such as `claude-sonnet-5-6`), `--model` with `--samples` (default 8), `--allow-local-exec`, `--approve --by NAME`, `--json` |
| `deepgym settle ENV ANSWER ...` | Say what an answer from `qa --answers` is, where the verifier does not see it as it was meant, or what the answer of a model is, by the number of its run. Or say the same of several. Each becomes a control of the environment ([settle an answer](authoring/qa-gate.md#settle-an-answer)) | `--as wrong\|right\|open`, `--by NAME`, `--why TEXT` (all required) |
| `deepgym freeze FOLDER` | List every file in a folder, such as a set of gyms that goes to a customer, in its `frozen.sha256`, with a fingerprint of what the file holds (SHA-256). With `--check`, name each file that was changed, added or removed since ([freeze a set](authoring/approvals.md#freeze-a-set)) | `--check` |
| `deepgym register FOLDER ...` | List gym folders as `BENCHMARK/<folder name>` in `deepgym list` and the DeepGym UI. The folders are linked, not copied, and each must load first. Several commands at once are fine | `--as BENCHMARK` (default `local`), `--remove ID` (take one out; its folder stays) |
| `deepgym create` | Print an environment as JSON for `POST /v1/environments` (it isn't saved) | `--name`, `--task`, `--verifier` (required); `--difficulty`, `--domain`, `--tags` |
| `deepgym harbor import SOURCE` | Read and parse Harbor tasks from a folder, git URL or Hugging Face dataset, and show each task's [settings](environments/importers.md#harbor-task-settings). It builds no image | `--limit N`, `--register NAME` (load them as `NAME/<task>`) |
| `deepgym harbor export ENV ...` | Write environments (registered names or sets, or folders) as Harbor task folders listed in a `manifest.json` ([run them in Harbor](environments/run-in-harbor.md)) | `--out` (required), `--taskset ID` (a DeepGym UI task set), `--db` |
| `deepgym harbor grade TASK` | Grade patches and scripts on one build of a Harbor task, each in fresh E2B sandboxes, then delete every sandbox and template it started ([grade patches and scripts](environments/importers.md#grade-patches-and-scripts)) | `--reference FILE` (the right answer, which has to score 1, such as the task's own `solution/solve.sh`), `--patch FILE` (a patch, or a script that ends in `.sh`; repeat for more; give at least one of the two), `--concurrency N` (default 4), `--json` |

For source requirements, permissions and gate results, see [Build a gym with an agent](authoring/build-with-an-agent.md).

The name of a set stands for every environment in it. Sets are `oss_python_fixes`, `cyber`,
`envs` (the built-ins, without `jq_repair`), an imported benchmark, and each name you gave
`deepgym register --as` (`local` without it) or `deepgym harbor import --register`. `check`,
`qa`, `screen` and `harbor export` take any of these names. `check` prints one line for each
environment and `qa` one row, and the worst result is the [exit code](#exit-codes). One that `qa`
skips or `check` can't run leaves its set undecided. An imported benchmark has hundreds of
environments, and both run every one, which can cost a lot with a cloud `--mode`.

A name that a set and an environment share means the set. Give the full name of the
environment then, such as `mine/forsale`. If it has none, as some built-ins, give its folder, or
register the set under another name.

`run` and `qa` print the folder they use when a name is an existing folder. They refuse a
name that is both a folder in the working directory and a registered environment, so a
folder never stands in for a registered environment unasked: write `./NAME` for the folder,
or run the command from another directory for the registered environment. See
[new, check, qa](authoring/new-check-qa.md) and [the QA gate](authoring/qa-gate.md).

If a run gets no verdict and the sandbox provider does not work, `check` and `qa` run nothing
else, and name the environments they did not run.

## Audits

| Command | What it does | Main flags |
|---|---|---|
| `deepgym audit` | Run the reward-hack attacks against a verifier, locally, with no model call unless `--strategies` names `llm_attack` | `--task`, `--verifier` (required); `--strategies`, `--benchmark`, `--verifier-id`, `--persist`, `--db-path`, `--json` |
| `deepgym benchmark-audit` | Check a folder of environments for split leakage and holdouts | `--env-dir` (required); `--benchmark`, `--seed`, `--public-eval-ratio`, `--holdout-ratio`, `--canary-ratio`, `--split ENV=SPLIT`, `--json` |

## Traces

| Command | What it does | Main flags |
|---|---|---|
| `deepgym traces export` | Export recorded traces as training data | `--format` (`jsonl`, `parquet`, `atif`) and `--out` (required); `--rows` (`trace` or `rl`), `--only-valid`, `--db`, `--traces` |
| `deepgym traces scan` | Run rule scanners over traces and print their findings, grouped; `--write-labels` stores a label per finding and per scan error | `--config` (required); `--out`, `--write-labels`, `--db` (read for traces, and where labels go), `--traces` |
| `deepgym dataset build` | Filter, deduplicate and split traces into a dataset folder with a manifest; prints the manifest's SHA-256 to publish | `--spec`, `--name`, `--version`, `--out` (required); `--format` (default `jsonl`), `--db`, `--traces`, `--labels` |
| `deepgym dataset verify FOLDER` | Check a dataset folder against its manifest and, with `--sha256`, the published SHA-256 | `--sha256` |

See [traces](traces.md), [scanning](scanners.md) and [datasets](datasets.md).

## Servers

| Command | What it does | Main flags |
|---|---|---|
| `deepgym serve` | Start the HTTP API | `--host` (default `127.0.0.1`), `--port` (default 8000), `--allow-local-exec`, `--no-auth`, `--reload` |
| `deepgym console` | Launch the DeepGym UI, a local web app (alias `deepgym web`) | `--host` (default `127.0.0.1`), `--port` (default 8080), `--allow-local-exec`, `--ui-dir`, `--datasets-dir` (where `/api/datasets` builds, default `~/.deepgym/datasets`; empty is refused) |

Both need `pip install "deepgym[server]"`. See [the API server](api-server.md) and
[the DeepGym UI](console.md).

## Exit codes

One rule holds for every command that judges something, so a script or a CI job can go by the number:

- **0: all is well.**
- **1: the gym or the answer is bad.** Somebody has to correct it.
- **2: nothing was judged,** so it says nothing about the gym. Read the message, and run the
  command again once the cause is gone.

The table says what a 2 stands for with each command. Many of them share these causes:

- A check could not decide, or an answer waits for you to
  [settle](authoring/qa-gate.md#settle-an-answer) it.
- The sandbox that `--mode` names can't be used: Docker is not running, say, or a key is missing or
  refused.
- The command was called wrongly: with a name or a file that is not there, a misspelled option, or
  an output that exists already or can't be written.

If several things are wrong, as in a set of gyms, 1 wins over 2.

**In a CI job, let 1 and 2 both stop it:** after a 2, nobody knows whether the gym is good. And do not
repeat a command without end after a 2, since a wrong name gives one every time.

| Command | 0 | 1 | 2 also stands for |
|---|---|---|---|
| `check` | Every check passed | A check failed | A check that could not decide, or something that E2B did not delete |
| `qa` | The environments that could be checked passed | One failed | One that is inconclusive, or nothing that could be checked. With `--approve`, also a check that the approval needs and that did not run |
| `run` | The verifier passed the answer (`PASS`) | It did not (`FAIL`) | A run without a verdict |
| `build` | The gate passed | The gate failed | A gate that could not decide, an agent that left no gym, or a gym with nothing to `--repair` |
| `audit` | No attack got through | One got through | An attack without a verdict |
| `harbor import` | Every task can be read | One can't | A folder without tasks |
| `harbor export` | Every environment was written | One can't be a Harbor task | |
| `harbor grade` | Every answer was graded, and the `--reference`, if you gave one, scored 1 | The reference scored less, or a patch did not fit | An answer without a verdict, or something that E2B did not delete |
| `dataset verify` | The dataset is as its manifest says | It is not | A folder without a manifest |
| `freeze --check` | Every file is as the list says | One was changed, added or removed | A folder without a list |

**These measure and judge nothing:** `run-batch`, `eval`, `screen`, `compare`, `traces scan` and
`benchmark-audit`. So a 0 says that they measured something, whatever came out, also if every
answer was wrong. They never exit 1: to stop a job at a wrong answer, score it with `run`. A 2 says
that no answer got a verdict, that no task could be compared, or that a scanner failed on a trace.

A gym with broken files, such as a `metadata.json` that can't be read, is a bad gym: `check` and
`qa` exit 1. A folder with nothing of a gym in it is a wrong call, 2.

All other commands exit 0 when they did what you asked, and 2 when they could not.

**One Ctrl-C ends a command** and the runs that it had started, within a second or two. The exit
code is 130. If it has sandboxes to delete, it says how many, and that can take a little longer. A
second Ctrl-C does not wait for that: the command ends at once and names those that may still run.
One that has no name yet is `one that was starting`. In Docker,
`docker ps -a --filter label=deepgym=1` lists all containers of DeepGym, also those of other
commands that are running, and `docker rm -f -v ID` ends one. The page Sandboxes of the
[DeepGym UI](console.md) does the same for containers that run. A cloud sandbox can run on for up to
a day and cost money: end it in your provider's own list.

**SIGTERM and closing the terminal end a command in the same way**, with exit code 143 and 129 in a
shell. `kill` and `timeout` send SIGTERM, and a second one ends the command at once too. A signal that
is ignored when the command starts stays ignored, so under `nohup` it goes on after you close the
terminal. `kill -9` leaves it no time to delete its sandboxes.

While Claude Code has your terminal, in a `build` without `--headless`,
[it gets the Ctrl-C](authoring/build-with-an-agent.md).

The two servers, `serve` and `console`, run until you stop them. Each of these stops ends them and
the runs that are going on, with the same exit codes. Only a request that one of them is working on
is still answered first, unless you press Ctrl-C again. A server that could not start, for example
because its port is taken, exits with another number.

`systemctl stop` sends SIGTERM to every process of a service, so also to the judges at work. Their runs
get no score: `serve` answers 502, and the UI stores them as failed. How to let `serve` finish them
first is on the page [API server](api-server.md#start-it).

The exit codes hold from DeepGym 0.8.24 on. Before that, a wrong name was a 1 in most commands, and
`build` had two more codes, 3 and 64. The part on Ctrl-C holds from 0.8.26 on. Before that, some
commands went on for a while first, and sandboxes could stay behind. For the two servers it holds
from 0.8.28 on. Before that, they waited until the runs that were going on were over, and exited 0.
The part on SIGTERM and closing the terminal holds from 0.8.32 on. Before that, a command ended there
at once and its sandboxes stayed.
