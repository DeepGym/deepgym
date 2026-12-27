# CLI reference

This page lists every `deepgym` command with its main flags. Run
`deepgym <command> --help` for the full list, and `deepgym --version` for the installed
version.

Flags that take a task, verifier or solution (`--task`, `--verifier`, `--solution`) accept
a file path or the text itself. The name of a file that is not there, such as `wrong.py`, is an
error (exit code 2).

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
| [`deepgym screen`](screen.md) | Measure full-credit rate and reward variance over repeated attempts | Task names, folders, `FILE.py:NAME`, `--suite` or `--harbor`, plus `--model`, `--agent`, `--mode`, `--attempts`, `--min-valid`, `--out`, `--keep`, `--gate`, `--concurrency`, `--prices`, `--max-spend` |
| [`deepgym compare A B`](compare.md#with-one-command) | Say whether one model solves more than another, or whether that may be chance, from two reports of `deepgym screen` or the traces of two runs; exits 2 when no task could be compared | `--json` (the whole report) |

```bash
deepgym run ./my_gym --solution solution.py
deepgym run --task task.md --verifier verifier.py --solution solution.py
deepgym eval --suite oss_python_fixes --solutions-dir solutions/
```

`run` loads `ENV` as `qa` does: the folder if `ENV` is an existing directory, otherwise the
registered environment of that name. A folder brings what its `metadata.json` names
(support files, timeouts, verifier mode), which `--task` and `--verifier` alone do not, so
use `ENV` for a folder from `deepgym new`. `run` scores an answer on one environment: given
the name of a [set](#environments), it names those in it and scores nothing. It exits 0 on
`PASS`, 1 on `FAIL` and 2 when the run got no verdict. When an answer fails, it lists the
first 20 failed cases, each with its reason ([example](authoring/new-check-qa.md#use-it)).

Before `run`, `check` or `qa` runs a grader from `deepgym build` on this machine, it says on
stderr that an agent wrote it. That is one line for the whole command, also for a set of gyms.
It knows such a gym from the build's record, wherever the folder lies and whatever its name is.
It says nothing about a gym from another machine, nor about a copy whose `verifier.py` you
changed. Once the folders that the build left are gone, that holds for any change to the gym.

A run without a verdict prints as `ERROR (<error_type>)` with its cause, and totals show
the judged numbers beside the headline ones, for example
`Pass Rate: 63.00% (judged 70.00%, 10.00% no verdict)`. `run-batch` and `eval` exit 2 when no
answer got a verdict, and otherwise 0, whatever the scores are.

If the sandbox that `--mode` names can't be used, because Docker is not running, say, or a key is
missing or refused, a command says so and what to do, and exits 2. That is no verdict on a gym.

## Environments

| Command | What it does | Main flags |
|---|---|---|
| `deepgym list` | Print registered environment names, one per line | `--examples` (the bundled starter examples too) |
| `deepgym new NAME` | Scaffold a working environment folder | `--kind` (`function`, `script`, `repo-patch`, `multi-turn`; required), `--dir`; for a repo patch `--from COMMIT --files PATH ...` and `--repo` |
| `deepgym build SOURCE` | Build a gym from real history with a coding agent and run QA, or with `--repair GYM` in place of a source [repair a gym](authoring/second-ai.md#let-an-agent-repair-the-verifier) in a copy | `--agent claude\|codex` (required), `--headless` (required for `codex`), `--request FILE_OR_TEXT` (the words of the request to build from), `--out`, `--mode` (default `docker`), `--image NAME` (what the gym runs in, with the packages of its code), `--unsafe-local-qa` (required for `--mode local`) |
| `deepgym check ENV` | Validate a folder, or else the registered environment of that name, and run its reference, empty and stub solutions. On a Harbor task folder only `--mode e2b` runs anything: it builds the image and checks that `solution/solve.sh` scores 1.0 and the empty answer 0.0 ([check a Harbor task](environments/importers.md#check-a-harbor-task)) | `--mode` (default `local`), `--logs DIR` (Harbor task; default `~/.deepgym/checks/<task>`) |
| `deepgym qa [ENV ...]` | Quality-gate registered environments, sets or folders | `--all`, `--mode`, `--reruns` (default 3), `--mutants`, `--answers FOLDER` ([answers of somebody who has not seen the verifier](authoring/qa-gate.md#answers-of-somebody-who-has-not-seen-the-verifier)), `--second-ai claude` ([let a second AI write them](authoring/second-ai.md)), `--model` with `--samples` (default 8), `--allow-local-exec`, `--approve --by NAME`, `--json` |
| `deepgym settle ENV ANSWER ...` | Say what an answer from `qa --answers` is, where the verifier does not see it as it was meant, or say the same of several. Each becomes a control of the environment ([settle an answer](authoring/qa-gate.md#settle-an-answer)) | `--as wrong\|right\|open`, `--by NAME`, `--why TEXT` (all required) |
| `deepgym freeze FOLDER` | List every file in a folder, such as a set of gyms that goes to a customer, in its `frozen.sha256`, with a fingerprint of what the file holds (SHA-256). With `--check`, name each file that was changed, added or removed since, and exit 1 if there is one, or 2 if it could not compare them ([freeze a set](authoring/approvals.md#freeze-a-set)) | `--check` |
| `deepgym register FOLDER ...` | List gym folders as `BENCHMARK/<folder name>` in `deepgym list` and the DeepGym UI. The folders are linked, not copied, and each must load first. Several commands at once are fine | `--as BENCHMARK` (default `local`), `--remove ID` (take one out; its folder stays) |
| `deepgym create` | Print an environment as JSON for `POST /v1/environments` (it isn't saved) | `--name`, `--task`, `--verifier` (required); `--difficulty`, `--domain`, `--tags` |
| `deepgym harbor import SOURCE` | Read and parse Harbor tasks from a folder, git URL or Hugging Face dataset, and show each task's [settings](environments/importers.md#harbor-task-settings). It builds no image | `--limit N`, `--register NAME` (load them as `NAME/<task>`) |
| `deepgym harbor export ENV ...` | Write environments (registered names or sets, or folders) as Harbor task folders listed in a `manifest.json`; exits 1 when any did not export ([run them in Harbor](environments/run-in-harbor.md)) | `--out` (required), `--taskset ID` (a DeepGym UI task set), `--db` |
| `deepgym harbor grade TASK` | Grade patches and scripts on one build of a Harbor task, each in fresh E2B sandboxes, then delete every sandbox and template it started ([grade patches and scripts](environments/importers.md#grade-patches-and-scripts)) | `--reference FILE` (the right answer, which has to score 1, such as the task's own `solution/solve.sh`), `--patch FILE` (a patch, or a script that ends in `.sh`; repeat for more; give at least one of the two), `--concurrency N` (default 4), `--json` |

For source requirements, permissions and gate results, see [Build a gym with an agent](authoring/build-with-an-agent.md).

The name of a set stands for every environment in it. Sets are `oss_python_fixes`, `cyber`,
`envs` (the built-ins, without `jq_repair`), an imported benchmark, and each name you gave
`deepgym register --as` (`local` without it) or `deepgym harbor import --register`. `check`,
`qa`, `screen` and `harbor export` take any of these names. `check` prints one line for each
environment and `qa` one row, and the worst result is the exit code. One that `qa` skips or
`check` can't run leaves its set undecided (exit code 2). An imported benchmark has hundreds
of environments, and both run every one, which can cost a lot with a cloud `--mode`.

A name that a set and an environment share means the set. Give the full name of the
environment then, such as `mine/forsale`. If it has none, as some built-ins, give its folder, or
register the set under another name.

`check` exits 0 when every check passes, 1 if any fails, and 2 if some are inconclusive.
`qa` exits 0 when the checked environments pass, 1 if any fails, and 2 if none fails but
some are inconclusive or none could be checked. `run` and `qa` print the folder they use
when a name is an existing folder. They refuse a name that is both a folder in the working
directory and a registered environment, so a folder never stands in for a registered
environment unasked: write `./NAME` for the folder, or run the command from another
directory for the registered environment. See [new, check, qa](authoring/new-check-qa.md)
and [the QA gate](authoring/qa-gate.md).

If a run gets no verdict and the sandbox provider does not work, `check` and `qa` run nothing
else, and name the environments they did not run.

## Audits

| Command | What it does | Main flags |
|---|---|---|
| `deepgym audit` | Run the reward-hack attacks against a verifier, locally, with no model call unless `--strategies` names `llm_attack`; exits 1 when an attack gets through, 2 when some got no verdict or the verifier finished on none | `--task`, `--verifier` (required); `--strategies`, `--benchmark`, `--verifier-id`, `--persist`, `--db-path`, `--json` |
| `deepgym benchmark-audit` | Check a folder of environments for split leakage and holdouts | `--env-dir` (required); `--benchmark`, `--seed`, `--public-eval-ratio`, `--holdout-ratio`, `--canary-ratio`, `--split ENV=SPLIT`, `--json` |

## Traces

| Command | What it does | Main flags |
|---|---|---|
| `deepgym traces export` | Export recorded traces as training data | `--format` (`jsonl`, `parquet`, `atif`) and `--out` (required); `--rows` (`trace` or `rl`), `--only-valid`, `--db`, `--traces` |
| `deepgym traces scan` | Run rule scanners over traces and print their findings, grouped; `--write-labels` stores a label per finding and per scan error; exits 3 when a scanner failed on a trace | `--config` (required); `--out`, `--write-labels`, `--db` (read for traces, and where labels go), `--traces` |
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
