# Benchmark importers

This page covers the public benchmarks DeepGym can load or import: the code benchmarks
(HumanEval, MBPP, EvalPlus, BigCodeBench), repo-level patch tasks (SWE-bench Pro, MiMo),
shell tasks (Terminal-Bench 2.0 and any Harbor dataset), CyberGym, OSWorld desktop
tasks, mixing benchmarks behind one reward function, and sharing environments on the
Hugging Face Hub.

## Code benchmarks

The import scripts run from a clone of this repo, in the `deepgym/` folder, with that
clone's DeepGym installed (`pip install -e .`). They also need `pip install datasets`, and
the EvalPlus one `pip install evalplus`:

```bash
python scripts/import_humaneval.py
python scripts/import_evalplus.py
python scripts/import_mbpp.py
python scripts/import_bigcodebench.py
```

HumanEval has 164 problems, MBPP 499 and BigCodeBench 1,140. MBPP's own test set has one
more, MBPP_367. It is left out: its tests set attributes on the answer's objects, which a
verifier can't do, so a right answer would fail. The EvalPlus script imports HumanEval+ and
MBPP+. The scripts write environments to `~/.deepgym/environments/`, which
`load_environment()` then finds. A benchmark name loads its first problem, and a qualified
name loads one problem (an ambiguous name raises instead of loading the wrong benchmark):

```python
from deepgym import load_environment

env = load_environment('humaneval_plus/HumanEval_0')
```

On the command line a benchmark name stands for
[all of its problems](../cli.md#environments).

- HumanEval and MBPP tests run against the dataset's own helpers and only the names the
  tests call, so a solution that redefines `range`, `set` or a helper can't rig the
  asserts.
- EvalPlus passes only when every scored test passes, and keeps partial credit as the
  score. Some of its problems have more than one right output, such as the same elements in
  another order. Their verifiers go by EvalPlus's own rule for each. The one of HumanEval/32
  takes a little more: a zero of a steep polynomial, where no float gives a value near 0. Those
  of Mbpp/737, 787 and 794 take each output that is false for "no match", such as `[]` or `0`,
  as the tasks' own tests do. EvalPlus takes only `None` and `False`.
- Mbpp/255 has 107 of EvalPlus's 112 tests, so its score is not EvalPlus's own. A right answer to
  the other five is a list of 79,079 to 1,663,740 tuples. An answer can hand back 64 MiB at most,
  and a sandbox has to hold it.
- The own answers of HumanEval/130, Mbpp/599 and MBPP_123 need about a third of the usual time or
  more, so these gyms have a longer limit. An answer that never ends takes a minute at HumanEval/130
  and two at Mbpp/599, and about 30 seconds elsewhere.
- HumanEval/15 and HumanEval/130 of HumanEval+ need about 500 and 800 MB of memory. At E2B give them
  a [bigger template](../sandboxes.md#e2b) than the default one, where no answer to them gets a
  verdict.
- BigCodeBench scores 1.0 only when every test passes (its pass@1), and 0 otherwise, with the
  fraction passed in the details.
- BigCodeBench gives no verdict only for a test that a `skip`, `skipIf` or `skipUnless`
  decorator in the task's test source skips; any other skip is a failure, and an empty
  suite scores 0.
- BigCodeBench tests need the solution's real objects, so they run inside the solution's
  isolated process. The runner signs its result; a run where the solution changed
  unittest, builtins, `numpy.testing`, `pandas.testing` or a test class, or left a
  thread or trace hook running, scores 0, and a call that returns a value whose
  comparisons the solution wrote fails. These rewards resist casual tampering, but not a
  solution deliberately written to forge them, because the tests share the solution's
  process; issue #26 tracks the real fix.
- Re-run the import scripts after upgrading DeepGym to pick up verifier fixes.

## Repo, terminal and CyberGym tasks need a sandbox

These tasks apply the model's patch, or run its commands, and then run tests, all outside
the judge isolation that `deepgym_solution` gives single-file solutions. So they only run
in a sandbox: with `mode='local'` (or `auto` without Daytona) they raise `SandboxError`,
or `IncompatibleTaskError` for a Harbor task, as Terminal-Bench tasks are. Use `docker`,
`apple`, `modal`, `e2b` or `daytona`.

The repo tasks are SWE-bench Pro, which clones the repository into the sandbox, and
image-based repo tasks (`RepoPatchEnvironment`, as the MiMo importer writes), whose
repository and tests live in the task's container image. The `repo-patch` kind of
`deepgym new` is neither: its verifier applies the diff in memory to files in the
environment folder, so it runs in `local` (see
[authoring](../authoring/new-check-qa.md#kinds)).

## SWE-bench Pro

Clones the repo, checks out the base commit, applies the model's patch, runs the tests
and scores the result.

```python
from deepgym import DeepGym, load_environment

dg = DeepGym(mode='daytona')  # clones the repo, so the sandbox needs network
env = load_environment('swebench_pro')

result = dg.run(
    env,
    model_output='''```diff\n... unified diff ...\n```''',
    repo='owner/repo',
    base_commit='abc123',
    test_patch='diff --git ...',
    test_commands=['pytest -q tests/test_bug.py', 'pytest -q tests/test_smoke.py'],
)
print(result.score)
```

Pass `instance_id=...` instead of the row fields to load that task from the SWE-bench Pro
dataset on the Hugging Face Hub (needs `deepgym[hf]`). `fail_to_pass` and `pass_to_pass`
never become test commands: the tests that run are `test_commands`, or else the row's
`selected_test_files_to_run` under pytest (Python) or `npm test` (JS/TS).

- The model's diff goes first. Every path the hidden test patch touches is put back to its
  state before the diff, and the test patch goes last, so a diff can't edit the hidden
  tests.
- A patch scores 1.0 only when every test command passes, and 0 otherwise, like
  SWE-bench's "resolved": applying alone, or tests that already passed before the fix,
  earn nothing. The share of commands that pass is in `metrics['pass_fraction']`. A diff
  that is missing (`invalid_patch`) or doesn't apply (`patch_apply_failed`) scores 0.
- A task with no test runner (no `test_commands`, and either no
  `selected_test_files_to_run` or a language other than Python or JS/TS) gets
  `error_type='unsupported_runner'`: no verdict, so trainers mask it.
- An image without the program that a test command calls, such as `npm`, gets
  `error_type='preflight_failed'`: no verdict either. Each test command is checked before the
  first one runs. If one installs a program that a later one needs, join the two with `&&` in one
  command.

### What is left out of a diff

A build or a test run leaves files behind, and a diff often brings them along. In SWE-bench Pro
and MiMo tasks these files are left out of it, and the run's `output` names them:

- a binary file of which the diff only says that it differs, as plain `git diff` writes it. Git
  can't apply that;
- what Python compiled (`.pyc`, `__pycache__`), and in a test folder other compiled files too,
  such as `.o` and `.jar`;
- what an install made: `node_modules`, and the `.egg-info` folder of `pip install -e .`;
- in SWE-bench Pro every binary file, as in the benchmark's own evaluation.

A diff of nothing else scores 0.0 with `error_type='invalid_patch'`. If an answer to a MiMo task
needs a binary file, its diff must hold it: `git diff --binary`.

### Test infrastructure guard

SWE-bench Pro and MiMo tasks check every other path the diff touches before running the
tests. A diff that touches a test or its helper code, conftest, ini or runner config, the
test sections of `pyproject.toml`, `setup.cfg`, `package.json` or Cargo files, build
files that run code (`setup.py`, `Makefile`, `pom.xml`, `build.gradle`, `build.rs`), the
installed harness (`site-packages`, `vendor`, virtualenvs, `.cargo`), or
that creates a symlink or an unusual file mode, scores 0 with
`error_type='test_infra_tampering'`. That is the model's fault, so trainers train on it.

- To keep false zeros on correct fixes rare, the guard allows data fixtures under a test
  directory, dependency and version edits, lockfiles, and ordinary files that only share
  a word with a test name. A correct fix that edits a file it refuses still scores 0.
- An edit the guard can't classify still runs the tests. If every test command passes,
  the run gets `error_type='validation_uncertain'` with no verdict, so trainers mask it;
  otherwise it is scored as usual: 0.
  `validation_timeout` and `validation_error` (git couldn't list the paths in time, or
  couldn't find the repository) have no verdict either.
- The guard is a stopgap denylist, so it can't be exhaustive, and a diff to the code
  under test can still force the test command to exit 0. The reward is only as strong as
  the tests.

`deepgym qa` runs a `patch_tampering` attack on image-based repo tasks such as
`mimo_code`.

## MiMo-V2.6-RL code tasks

[XiaomiMiMo/MiMo-V2.6-RL-oss](https://huggingface.co/datasets/XiaomiMiMo/MiMo-V2.6-RL-oss)
(Apache-2.0) is the RL data behind MiMo-V2.6. Its code subset has 2,698 repo-level tasks,
each with its own Docker image, hidden test patch and test command.

Run this in the `deepgym/` folder of a clone of this repo. The script writes the tasks to
`~/.deepgym/environments/mimo_code/`, and `docker pull` gets the image of one of them:

```bash
pip install -e . datasets
python scripts/import_mimo_rl.py
docker pull docker.io/xiaomimimo/mimo-v2.6-rl-oss:format-code-task-001457
```

```python
from deepgym import DeepGym, load_environment

dg = DeepGym(mode='docker')
env = load_environment('mimo_code/format-code-task-001457')
result = dg.run(env, '''```diff\n... unified diff ...\n```''')
```

- The sandbox boots from the task's image. The model's diff is applied, every file the
  hidden test patch touches is put back as it was, and then the hidden tests are applied.
  The score is 1.0 if the test command exits 0, else 0.0, as in MiMo's training.
- An image that can't run the test command at all (its repo, runner or toolchain is
  missing, checked before the diff is applied) gives no verdict instead; after the diff,
  every outcome is scored. Code the diff added that stops the test run scores 0 with
  `error_type='policy_sandbox_failure'`.
- A diff can't edit the hidden tests, and the [guard](#test-infrastructure-guard) above
  refuses other test infrastructure; data fixtures the tests read may change. It can still
  change the code the tests run, so the reward is only as strong as the tests.
- The tests run as root in that sandbox because the images expect root's toolchains and
  caches, so the sandbox, not `deepgym_solution`, is what isolates them.
- Images are amd64 and up to about 3.4 GB. Pull them first: a sandbox waits at most 5
  minutes for its image. Docker sandboxes are capped at 2 CPUs and 2 GB, which some
  builds exceed.
- The other subsets aren't imported because their rewards can't be reproduced here: cyber
  grades with a submit script inside each image, general with LLM-judged rubrics against
  mock apps, webdev with a visual grader, and music with MiMo's statistical style scorer.

## Terminal-Bench 2.0

Terminal-Bench 2.0 is a Harbor dataset, so each run works like the Harbor tasks below:
the model's shell commands run in the task's image and its tests grade the result. Its
graders often download their tools. Upstream tasks already declare public internet
in `task.toml`. E2B and Modal use that setting when grading.
The [network rules](#harbor-images-and-network) apply to each phase.

```python
from deepgym import DeepGym, load_environment

dg = DeepGym(mode='daytona')
env = load_environment('terminal_bench_2')
task_id = env.list_task_ids()[0]  # pick any id the dataset lists

result = dg.run(
    env,
    model_output='python solve.py --input data.txt > output.txt',
    task_id=task_id,
)
print(result.score)
```

`env.list_task_ids()` lists the tasks. They load from the Hugging Face Hub, with GitHub as
a fallback.

## Harbor tasks

[Harbor](https://harborframework.com) tasks are folders with `instruction.md`,
`task.toml`, `tests/test.sh` and an image or `environment/Dockerfile`. Import a dataset
from a folder, a git URL or a Hugging Face dataset; `--register` makes the tasks that
parse loadable by name. Import builds no image; `deepgym check` builds one and runs the
task's solution in it ([check a Harbor task](#check-a-harbor-task)):

```bash
deepgym harbor import harborframework/terminal-bench-2.0 --limit 5
deepgym harbor import ./harbor-tasks --register mine
deepgym check ./harbor-tasks/range_equality --mode e2b
deepgym qa mine/range_equality --mode e2b
```

FOLDER is the one that holds the tasks, and TASK the folder of one task:

| To | Run |
|---|---|
| see whether tasks can be read, and their settings | `deepgym harbor import FOLDER` |
| use a folder of tasks by name | `deepgym harbor import FOLDER --register NAME` |
| see whether a task works: `solve.sh` scores 1, no change scores 0 | `deepgym check TASK --mode e2b` |
| check a task for training, with a wrong script of yours in `controls/must_zero/` | `deepgym qa TASK --mode e2b`, and to approve it the same with `--approve --by "YOUR NAME"` |
| score one script as the agent's answer | `deepgym run TASK --solution script.sh --mode e2b` |
| grade several answers, each a patch or a script, on one build of the image | `deepgym harbor grade TASK --patch fix.diff --patch script.sh` |
| measure how often an agent solves it | `deepgym screen TASK --agent claude-code --model MODEL --mode e2b --host-relay` |
| hand a set of tasks to somebody, and see later whether it is still the same | `deepgym freeze FOLDER`, then `deepgym freeze FOLDER --check` ([freeze a set](../authoring/approvals.md#freeze-a-set)) |

After `--register`, `check`, `qa` and `screen` take NAME for all tasks of the folder, or
`NAME/TASK` for one. `run` takes `NAME/TASK`, and `harbor grade` only a task's folder.
`deepgym audit` takes a verifier in Python and no Harbor task.

Without a wrong script, `deepgym qa` stays inconclusive. It also does if the tests give
that script the same result as no change at all, as tests that write only 0 or 1 do.
[Have a Harbor task pass QA](#have-a-harbor-task-pass-qa) has an example of both.

For an OpenAI model use `--agent codex`. Without `--agent`, the model writes one script
from `instruction.md` alone and never sees the machine.

`--limit 5` above lists and parses five tasks of a dataset on the Hub. Remote datasets
are shallow-cloned once into `~/.deepgym/benchmarks/harbor/`, one folder per URL, and
reused only while git confirms the folder is a clone of that URL.
Each task is an environment whose model output is a bash script:

```python
from deepgym import DeepGym
from deepgym.harbor import HarborEnvironment, load_tasks

env = HarborEnvironment.from_task(load_tasks('./my-tasks')[0])
result = DeepGym(mode='apple').run(env, 'echo hello > /app/hello.txt')
```

The [Harbor session settings](sessions.md#harbor-sessions) also apply to scripts.
Modal supports default Bash submissions with prebuilt registry images only.
It has no offline, unprivileged Bash mode. Use E2B strict mode for training.
Grading starts in a fresh sandbox. DeepGym uses `[verifier.environment].docker_image`
when supplied. Providers that support builds can use `tests/Dockerfile` with
`tests/` as its build context. A task using the agent image for grading also gets
a fresh sandbox.

Declare outputs with a top-level `artifacts` list or `[[artifacts]]` tables. Each
`source` names a file or directory in the agent sandbox. Relative sources resolve
against the agent workdir. Matching `exclude` patterns leave files out of the transfer.
The verifier receives the selected outputs at their original paths.

An output can also lie outside the work directory, such as `/out/answer.txt` or
`/tmp/repo`, but not in `/root` or in a system folder such as `/etc` or `/usr`. Where the
tests' image has nothing, or an empty folder, DeepGym makes the folders on the way and puts
the output in place. It belongs to root there, as in the work directory. What the image has
itself at that place is replaced only if every user may change it. Otherwise the run scores
0, and its output says what to declare instead. An isolated agent, as in Docker or in strict
mode, is not root and can write only where its own image lets it. For `/out`, add
`RUN mkdir -m 777 /out` to the Dockerfile.

Harbor has a folder of its own for outputs, `/logs/artifacts`. It is there when the
agent starts, and the agent can write to it. The tests get what is in it, whether the
task declares it or not. What a task declares in it goes over by its own rules, such as
`exclude`. Nothing else in `/logs` can be an output.

The run says what the agent left of each output, in `stderr` before the output of the
tests: `Left by the agent: '/logs/artifacts': 2 files, 1840 bytes`, or `not there`. One
transfer holds up to 256 MB, packed. A declared output that is larger scores 0. If the
task did not declare `/logs/artifacts` and it can't be handed over, because it is too
large or does not fit for instance, the tests run without it, and `stderr` has a line
that starts with `Not handed over to the tests`.

What else the tests need, a [collect hook](#collect-hooks) of the task can write into a
file.

On E2B, a task with no artifact paths and no separate verifier environment uses
a full VM snapshot, including memory and disk. This includes an explicit empty
artifact list. DeepGym checks the working directory before capture. The fresh
grader resumes the snapshot with its own network policy.
The result reports `metrics['snapshot_mode'] = 'full'`.

Before it stages the tests, the grader stops every process of the agent's user, unless
that user is root. Tests that need a running service [start it
themselves](#tests-that-need-a-service) in `test.sh`. A process still running 10 minutes
after the stop scores zero with `policy_sandbox_failure`: the agent can cause that itself,
and a run with no verdict would let it skip its score. A root agent's background processes,
and for a CLI the services it started outside the supervised process tree, can survive
into grading, as in Harbor. They can change what the tests write, so `deepgym qa` [does
not count the tests' report](#have-a-harbor-task-pass-qa) after a root agent there.
Default mode is for trusted agents. For other agents, declare artifacts or use [strict
mode](sessions.md#strict-mode), which stops the agent's entire process namespace. Use it
for training on public tasks.

DeepGym checks the system PATH and work directory again, clears the test and reward
directories, and stages the original tests. As with an archive, the grader takes
ownership of the work directory and strips privileged bits. Shared `/tmp` keeps its
original ownership and permissions. Then, in default and strict mode, it checks the
links the tests can reach through the work directory: every link in it and, where a link
leads to a folder, every link in that folder. Each link is followed step by step. A link
scores zero with `policy_sandbox_failure` if a step leads into `/proc` or `/dev`, into
the grader's folders (`/logs`, `/tests`, `/solution`, `/opt/deepgym-harbor`), into a
shared temp folder (`/tmp`, `/var/tmp`), or to something that doesn't exist outside the
work directory. So does a link with more than one name, a loop, and a chain of more than
40 links. A link to a folder outside the work directory must lead into a system folder
(`/usr`, `/bin`, `/sbin`, `/lib`, `/lib32`, `/lib64`, `/libx32` or `/etc`). A link
inside a system folder is part of the image, so its own missing target is allowed. Links
to files may lead elsewhere too, such as a virtual environment's Python in a home folder
or a tool in `/opt`. `/logs/artifacts` is checked the same way, and a link in it may
lead into the work directory too. Links the tests can't reach through these two folders
aren't checked, such as the ones CLI agents leave in `/tmp` and their home folder. So
the check doesn't cover tests that read a file the agent left outside them, or tests
that write their answer key into one of them. For such tests and an agent you don't
trust, declare artifacts: they are graded on a fresh machine. A grader that restores the
whole work directory from an archive checks the links in it the same way. DeepGym
deletes the temporary snapshot after grading, including on errors. If deletion fails, it
logs the ID and retries once.

**Modal can score a correct answer 0.** For a shared task with no output paths,
including an empty artifact list, the fresh Modal grader receives only the work
directory and `/logs/artifacts`. If tests need another file, use E2B for a full
snapshot. Tests that need a running service start it themselves in `test.sh`: on E2B the
grader stops a non-root agent's processes first.

For separate verifiers an empty list transfers only `/logs/artifacts`, and an omitted list
the work directory too. E2B and Modal report `metrics['grading_mode']` as `snapshot`,
`artifacts` or `workdir`.

Collection skips every symlink encountered inside an artifact directory, every file
there that the agent can't read, sockets and devices, and what the task excludes.
`stderr` says how many of each, and names the first. For a separately declared answer
file, such as `out/answer.json -> v1/result.json`, the verifier receives a regular file
at `out/answer.json` if the target resolves to a regular file under `out/` and passes
the declaration's exclusions. If the declared link cannot be collected, the run records
the path and reason in `stderr`.

The grader stages the task's tests in `/tests`, where only root can read them, empties
`/logs/verifier/` just before `test.sh` starts, so only what it writes counts, and reads
the reward from there after `test.sh` exits.
A submission that fails extraction or installation, or a test run that
finishes without a reward or with one that can't be read or isn't a valid score (not a
number, NaN, outside 0 to 1, too large for a float, nested too deep to read), gives a
judged zero with `error_type='policy_sandbox_failure'`. So does, once `test.sh` has
started on the submission (whose code it may run as root), a sandbox that dies, a reward
read that fails, times out (on a huge file the tests left, say) or brings nothing back,
and a test run that ends with any exit code but 0, 1 and 2, whatever reward it wrote: the
agent's code can end it so (pytest exits 3 to 5 on an internal error, a usage error or no
tests collected). Before restoring an archive, DeepGym checks on the clean grader that
`test.sh` can start:
a file holding only its `#!` line runs from `/tests` as `test.sh` will, with the very
variables [that `test.sh` gets](#what-the-tests-get-of-the-image), and must exit 0. An empty
script exits 0 under every usual interpreter. When the task's verifier has no network, the
check runs in the same offline network namespace as `test.sh`, so a namespace that fails there
is caught too. If the check fails (`verifier_error`) or runs past 60 seconds (`timeout`), the
run has no verdict: the task is broken or, for a timeout, the machine too slow. If it can start
there, a later failure to start (the submission took away a program in the work directory) is
the agent's doing, a judged zero by its exit code. If `test.sh` exceeds its time
limit, the submission receives zero with `error_type='solution_timeout'`. When the tests
finish, `metrics['tests_exit_code']` records their exit status. A failure to prepare a clean
archive grader has no verdict.

`reward.txt` holds one number, the score. `reward.json` holds one object of labels and
numbers: its `reward` is the score when it has one, otherwise the mean of all its numbers,
and every label, `reward` too, becomes an entry of the result's `reward_components`. When
the tests write both files, `reward.json` counts. Only the score must be from 0 to 1; the
other labels may hold any finite number, such as a count or a penalty:

| `reward.json` | Score | `reward_components` |
| --- | --- | --- |
| `{"reward": 1, "passed": 12, "penalty": -2}` | 1 | all three labels |
| `{"style": 0.2, "tests": 0.4}` | 0.3, the mean | both labels |
| `{"passed": 2, "total": 4}` | judged zero: no `reward`, and the mean, 3, is above 1 | none |

A value that is not a number (text such as `"high"`, a list or `null`), a NaN or an
infinity under any label, or an empty object makes the reward unusable: a judged zero,
as above.

The tests can also leave a report of each test beside the reward, in the [Common Test
Report Format](https://ctrf.io): `/logs/verifier/ctrf.json`. pytest writes it with
`--ctrf /logs/verifier/ctrf.json` and the plugin `pytest-json-ctrf`. Each test in it
becomes a case of the result, so `deepgym run` names the failed ones with the reason,
and `deepgym qa` lists them for each answer. Skipped tests are left out.

The report never changes the score. If it does not fit the reward, or can't be read, the
output says so in one line. DeepGym reads a report of up to 64 MB and 100,000 tests. The
agent's code runs beside the tests and could write there too, so a report explains a
score and proves nothing. A [reward function](../training/reward-contract.md) pays
nothing by it.

For an E2B snapshot, DeepGym checks the interpreter on the clean image before
the Bash script or CLI starts. A broken interpreter there gives no verdict.
DeepGym repeats the check on the restored disk. A nonzero exit or a stopped VM
during that check scores zero with `policy_sandbox_failure`. A moved work directory
or a failure to capture the VM, boot the snapshot, reset that disk, stage tests
or clear the reward folder also scores zero. An archive grader starts from a
clean image, so a boot failure there has no verdict. Provider and network
failures still have no verdict. See the
[reward contract](../training/reward-contract.md).

If the solve script exits nonzero, the tests still grade its workspace. The result
preserves that reward, records the solve status in `metrics['agent_exit_code']`
and sets `error_type` to `solution_error`. Such a run cannot establish clean
zero-reward shortcut coverage.

### Collect hooks

A task can name commands that run once the agent is done and before its outputs are taken,
Harbor's collect hooks. They write what else the tests need into files, such as the agent's
changes as a patch, or what a database holds:

```toml
artifacts = ["/logs/artifacts/changes.patch"]

[[verifier.collect]]
command = "git diff HEAD > /logs/artifacts/changes.patch"
timeout_sec = 30  # 60 if you don't set it
user = "root"     # the image's USER if you don't set it
```

They run in their order, in the agent's work directory and with its network, each with a time
limit of its own. They also run after an agent that failed or ran out of time. What a hook
leaves running serves the ones after it and is stopped after the last.

As in Harbor, the run goes on after a hook that fails, and the tests may then miss its file.
`stderr` names each such hook before the outputs, with its exit code or its limit and the end
of what it printed.

A few things differ from Harbor:

- DeepGym starts no compose services. A hook for another `service` than `main` does not run,
  and `stderr` says so.
- In a CLI session the hooks run when the CLI has ended with all that it started, so they can't
  ask a server that it left running. After a script they can.
- When the grader [resumes the agent's machine](#harbor-images-and-network) and the agent isn't
  root, every hook runs as the agent's user.
- An isolated agent, as in Docker, has an account that DeepGym makes. A hook that names no
  `user` runs as root there.

### Tests that need a service

On E2B, tests with `no-network` run in a network of their own when the grader resumes the
agent's machine: for a task that declares no `artifacts` and has no separate verifier
environment. Two things don't answer them on `localhost` there, so a right answer can score 0:

- a service that the image starts, such as an installed Postgres. `systemctl restart` or
  `service ... restart` in `test.sh` succeeds and changes nothing, since the machine starts the
  service outside that network.
- a server that an agent with internet left running.

If your tests need one of them:

- Ask Postgres on its socket file: `psql -h /var/run/postgresql`. It answers there.
- Set `network_mode = "public"` in `[verifier]`. The tests then have internet, and so does the
  code they run.
- Or start it in `test.sh` by its own program, with its output redirected:
  `python3 service.py > /dev/null 2>&1 &`. Without the redirection the tests don't end while it
  runs, and at their time limit the score is 0. If the image has started a service with data, stop
  that one first, as two can't use the same data. For the Postgres of Debian 12:

  ```sh
  systemctl stop postgresql@15-main postgresql
  su postgres -c "/usr/lib/postgresql/15/bin/pg_ctl -w -D /var/lib/postgresql/15/main \
    -o '-c config_file=/etc/postgresql/15/main/postgresql.conf' -l /tmp/pg.log start"
  ```

- For a service of the image, declaring `artifacts` works too. The tests then run on a clean
  machine from the image, with the declared files. What the agent changed in a database isn't
  there.

`deepgym harbor import` warns when such tests name `localhost`, and `deepgym check` when the
reference doesn't get full marks.

### Harbor task settings

`deepgym harbor import` prints, under each task that parses, the network and the timeout its
agent and its verifier get, each marked `set` when task.toml sets it and `default` when
Harbor's default applies. Warnings follow, one for each key DeepGym ignores or doesn't use,
one when the agent's network is Harbor's default and one when the tests may not reach
[a service they need](#tests-that-need-a-service):

```text
  ok    hello  image=python:3.12-slim  solution=yes
        agent: network=public (default), timeout=none (default)
        verifier: network=no-network (set), timeout=600 s (default)
        warning: ignored unknown key agent.timout_sec: did you mean timeout_sec?
        warning: the task sets no agent network, so on E2B and Modal outside strict mode the agent gets public internet, Harbor's default
```

`deepgym run` prints the same lines before it runs a Harbor task. `deepgym qa` names the
keys that it ignores, each key once for a whole set. `deepgym screen` prints all the
lines for each Harbor task before the first attempt and keeps them in the report's
header (see [Read the report](../screen.md#read-the-report)).

- Harbor loads a task.toml without the keys it doesn't know, and its linter reports
  each one. DeepGym loads it the same way and names each such key in the top level,
  `[environment]`, `[agent]`, `[verifier]`, `[verifier.environment]`, the artifact
  tables and the collect hooks, with the closest key Harbor knows when one is close. A
  misspelled key changes nothing: `timout_sec` leaves the agent's timeout unset.
- Some things that Harbor follows, DeepGym doesn't use. A warning names each one that a task
  has, as its score can depend on it: `env`, `healthcheck`, `gpus`, `tpu` and `allowed_hosts`
  in `[environment]` and `[verifier.environment]`, `mcp_servers` and `skills_dir` in
  `[environment]`, `allowed_hosts` in `[agent]` and `[verifier]`, `user` in `[verifier]` (the
  tests run as root), `env` in `[solution]`, and the file `environment/docker-compose.yaml`.
- Harbor runs the tests as the image's `USER` unless `[verifier]` names another, and DeepGym always
  as root. So the tests lack what the image installed for its own user alone, as `pip install` does
  after `USER dev`. Install what they need for everybody, ahead of that line.
- `difficulty` under `[metadata]` is the maker's word. DeepGym shows it if it is `easy`,
  `medium` or `hard`, and a registered task is in the [suite](built-ins.md#suites) of that
  name. It changes nothing of a run.
- The agent's network is public unless `[agent].network_mode`, or `network_mode` or
  `allow_internet` in `[environment]`, restricts it. That is Harbor's default, and DeepGym
  follows it on E2B and Modal outside strict mode; elsewhere the agent runs offline. The
  verifier's network follows the [rules below](#harbor-images-and-network) and is public
  when the task sets none.
- An agent timeout of `none` means the task sets no `[agent].timeout_sec`: a Bash script
  then gets 1800 seconds, and a CLI session only its run's own limit. The verifier's
  default is 600 seconds.
- E2B and Modal retire a sandbox 24 hours after it is created, before setup starts (see
  [agent harnesses](../agent-harnesses.md)). Before it creates any sandbox, DeepGym adds
  the task's `[agent].timeout_sec` and `[verifier].timeout_sec` and refuses the task when
  the sum reaches that lifetime, naming both numbers and the fix: lower
  `[agent].timeout_sec`. The agent never acts: a run raises `IncompatibleTaskError` and
  has no verdict, a screen does not start and a console job is not queued. A task with no
  `[agent].timeout_sec` is not checked, and Apple container, Docker and Daytona, which set
  no lifetime, skip the check. An E2B plan that allows less than 24 hours (a Hobby plan
  allows one) names its limit only when the sandbox is created, so the check uses the 24
  hours.

### Harbor CLI sessions

To let an agent work in the task directory over multiple commands, use
`DeepGym.run_episode` with `ClaudeCodeAgent` or `CodexAgent`. For example, with a
Harbor task folder and the model provider configured on the host, run

```python
from pathlib import Path
from deepgym import DeepGym
from deepgym.agents import CodexAgent
from deepgym.harbor import HarborEnvironment

task = HarborEnvironment.from_dir(Path("harbor-tasks/range_equality"))
agent = CodexAgent(model="gpt-6-luna", host_relay=True)
result, grade = DeepGym(mode="e2b").run_episode(task, agent)
print(result.termination_reason, grade.has_verdict, grade.score)
```

E2B builds a separate template from the task image with the supported CLIs. It
uses npm and, when the image has none, installs Node with apt-get, apk, dnf or yum.
On Ubuntu 20.04, Ubuntu 22.04 and Debian 11 that Node is older than 16, and npm can't install
the CLIs with it. There, and on an image that brings such a Node, DeepGym takes the CLIs from
npm's registry itself. It asks the registry that npm is set to, but without npm's login. If yours
needs one, put Node 16 or newer in the image: then npm installs them. An Alpine image with an
older Node needs that too.
The template cache includes the base build and the installation command. Harbor CLI
sessions require E2B, Python 3.7 or newer in the image and the process isolation described in
[agent harnesses](../agent-harnesses.md#cli-isolation-and-its-exposure).

The CLI uses the [task account and network](#harbor-images-and-network).
Use `strict=True` with `host_relay=True` to run offline as an unprivileged user.
A Python program that runs many of these at once needs a higher limit on open files:
each model call that the relay has open takes two
([how to raise it](../agent-harnesses.md#with-the-host-relay)).
The [relay](../agent-harnesses.md#with-the-host-relay) rejects provider web and
MCP tools for offline agents. A trace keeps the CLI's events in
one action, including the commands and their results. DeepGym verifies process
teardown before collecting the submission and running the original tests in a
fresh grader. Provider or network failures get no verdict. A stopped VM, a
full disk or a failed setup check on the agent's final filesystem scores zero.
To submit one Bash script directly, keep using `dg.run(task, script)`.

### Harbor images and network

With `deepgym[e2b]` installed and `E2B_API_KEY` set, use `DeepGym(mode='e2b')` or
`--mode e2b`. DeepGym builds templates in E2B's cloud without a local Docker daemon.

- Use a tagged public Docker Hub, GHCR or public ECR (`public.ecr.aws`) image in
  `docker_image`. DeepGym resolves the Linux amd64 manifest and preserves the image's
  working directory and user. For other public registries, supply an image pinned with
  `@sha256` and set `workdir`. A bare name without a slash or colon still selects an
  E2B template.
- DeepGym resolves each image once per process, so all attempts of a screen use the same
  digest. A tag that moves later is seen by the next process. A tag's digest comes from a
  HEAD request, which Docker Hub doesn't count as a pull. The manifests and image config
  it leads to are kept by digest in `~/.deepgym/image-manifests`, and every read checks
  the file's sha256 and fetches a file that doesn't match again. A later process then asks
  the registry only for a tag's digest, and an image pinned by digest whose files are
  kept needs no registry at all.
- A registry that answers 429 Too Many Requests, as Docker Hub does past its anonymous
  pull limit, ends the attempt with no verdict and a message that says so. For a Docker
  Hub official image it names the public ECR mirror, such as
  `public.ecr.aws/docker/library/debian:bookworm`, and for a tag it suggests pinning the
  image by digest.
- E2B adds what sessions run as root to each task image that lacks it: bash, python3,
  util-linux, useradd, nologin and GNU coreutils, with apt-get, apk, dnf or yum. Where
  nologin is not at `/usr/sbin/nologin`, as on Alpine, it links it there. It also makes
  the programs root runs from the system `PATH`, and the folders on the way to them,
  root's alone: anything root doesn't own is given to root without setuid or setgid,
  and group and other write access is removed. That includes a program in another
  account's home when root owns the home folder and only root can write to it. It never
  changes a shared folder such as `/tmp`, anything other than a file or folder, or the
  home folder of an account other than root. An image it can't prepare this way is
  refused with the reason before any sandbox starts.
- Without an image, E2B builds a single-stage Dockerfile from the phase's own context.
  The base image follows the same registry rules. Only use instructions supported by
  [E2B's Dockerfile parser](https://docs.e2b.dev/template/base-image). E2B's builder doesn't
  read variables in `ENV`, `ARG`, `WORKDIR`, `USER` and `COPY` lines as Docker does, so DeepGym
  puts in their values first. A warning names each line where that isn't possible: one with a
  `$` that Docker takes as it stands, or with a variable that only the base image can set, if
  DeepGym can't read that image's registry. E2B's builder doesn't keep the base image's folder
  (its `WORKDIR`) either, so the lines of a Dockerfile start in `/`. If it has no `WORKDIR` line
  of its own, the agent and the tests start in `/home/user`, unless `[environment].workdir` is
  set. A warning then names the line to add to start where Docker does, such as `WORKDIR /go`
  below `FROM golang:1.23`.
- If a line of the Dockerfile fails on E2B, the error names it and shows the last 20 lines of
  what it printed. What looks like a secret is hidden there, as in traces.
  [`deepgym check`](#check-a-harbor-task) keeps the whole log of the build, with the same hidden.
- E2B fails a build if it can't read a character that a step prints, even if the step works. The
  character isn't UTF-8 then, or E2B cut it in two, since it reads a long output in pieces.
  DeepGym then builds the image once more. E2B keeps the steps that are done, so they print
  nothing. If the second build fails for this too, as it does if the `CMD` prints the character,
  the error names the command. Let that command print nothing: `RUN exec > /dev/null 2>&1 && make`,
  or `exec > /dev/null 2>&1` as the first line of a heredoc.
- E2B builds use the phase's `cpus` and `memory_mb` from `task.toml` when declared.
  E2B rounds CPU requests up to one vCPU or the next even count. For example,
  2.5 and 3 both get 4 vCPUs. Memory rounds up to an even number of MiB.
  The older `memory` field accepts K, M and G units.
  DeepGym checks the actual allocation before running a script or verifier. If E2B
  supplies less, DeepGym deletes the sandbox and reports the requested and available
  amounts. A bare template ID selects an existing build and gets the same check.
- Modal requests each phase's minimum CPU in physical cores and memory in MiB.
  Fractional CPU requests round up to whole cores. Modal can allocate more.
  If the provider refuses the request, the phase does not start.
- Ready templates are reused by recipe version, image digest and rounded allocation.
  Processes that need the same new one at once share one build. Both need the `e2b` package
  2.65 or newer, and that needs Python 3.11 or newer. An older one can't tell whether a template
  is ready: every run builds it again, and if two processes start at the same moment, E2B ends
  one of the builds and that run has no verdict. With Python 3.10, start such runs one after the
  other, or all of them in one process.
  A Dockerfile build includes the context's paths, permissions, contents and link
  targets in the cache key. Even on a cache hit the agent and the grader get two
  different, freshly created sandboxes.
- To update the `e2b` package, run
  `pip uninstall -y protobuf-py protobuf-py-pure && pip install -U e2b`. Without the first part,
  an update by `pip` from 2.68.0 or older to 2.68.1 leaves a package that can't be imported. The
  same command repairs that. With `uv`, write `uv pip` for each `pip`. With 2.56 to 2.62.0, a
  run can also end without a verdict if E2B loses the stream of a command that printed more than
  about 500 KB.
- On E2B and Modal, the grader gets internet when the tests ask for public network,
  Harbor's default when the task sets none, and runs offline for `no-network`.
  `[verifier].network_mode` takes precedence over `[verifier.environment]` and
  then `[environment]`. In the environment tables, `network_mode` takes precedence
  over `allow_internet`. DeepGym can't hold a grader to an `allowlist` there, so it
  refuses such a task before anything runs.
  Only use trusted graders. Their tests may run submitted code as root with internet.
- On E2B and Modal, agents follow the task by default. `[environment].allow_internet = true`
  enables public access and `false` blocks it. Public is the default if omitted.
  Restricted `network_mode` values in `[agent]` or `[environment]` keep the agent offline.
  Set `[agent].user` to override the image user. For other registries where DeepGym
  cannot read the image user, specify it explicitly or use strict mode on E2B. Bare E2B
  templates default to root unless the task sets an agent user.
- **An online agent can fetch public solutions.** For public training tasks, use
  `DeepGym(mode="e2b", strict=True)`. See [Harbor sessions](sessions.md#harbor-sessions)
  for the trust assumptions and the recorded settings.
- Docker and Apple container can also build Dockerfiles. Modal and Daytona need a
  prebuilt image. Docker stays offline, so it runs only tasks whose tests set
  `no-network` and refuses the rest before anything runs. Apple container and
  Daytona run the tests online unless the verifier requests `no-network`.
- On Apple container and Daytona the image needs python3 and util-linux to cut the agent
  off the network.
- The grader's image needs `tar` and `gzip`, besides
  [what every image needs](../sandboxes.md#per-environment-images). The agent works in that image
  too, unless the grader has one of its own. Then the agent's image needs them for the reference
  alone: its script unpacks `solution/` with `tar`. Some small images lack them, such as
  `amazonlinux:2023`, `rockylinux:9-minimal` and `opensuse/leap:15.6`. On Amazon Linux,
  `RUN dnf install -y tar gzip util-linux shadow-utils` installs all that is missing. Without
  them a run ends without a score and says so.
- The agent owns its work directory (`[environment].workdir`, else the image's WORKDIR, which on
  E2B a Dockerfile has to name itself, as above).
  With an explicit artifact list it can work in the shared `/tmp` and submit individual
  paths there, such as `/tmp/answer.json`. Shared `/tmp` keeps its original ownership.
  The root directory, root's home and system directories are reserved. If files are handed over
  from the work directory, all of it or an output in it, every folder above it has to let all
  users through, and in strict mode always. A home folder that `useradd -m` makes on Ubuntu
  does not: for a work directory `/home/dev/app` the image needs `RUN chmod o+x /home/dev`.
  Without it a run ends without a score and says so.
- Every command DeepGym runs as root clears the whole image environment at the provider,
  so no image variable (`LD_PRELOAD`, `BASH_ENV`, `GCONV_PATH`, ...) can point root at a
  file the agent wrote. The task's own commands get them, see [what the tests get of the
  image](#what-the-tests-get-of-the-image). As in Harbor, `reward.json` wins over
  `reward.txt`; tests that run the agent's code as root trust it.

Export environments as Harbor tasks. In a single-turn task the agent writes
`/app/solution.py` as a non-root user (`/app/solution.diff` or `/app/solution.jq` when
the reference answer is a diff or a jq filter) and a separate offline verifier runs the
DeepGym verifier on it:

```bash
deepgym harbor export oss_python_fixes/range_equality ./my_gym --out ./harbor-tasks
```

A registered set such as `oss_python_fixes` exports every environment in it, and
`--taskset ID` the environments of a DeepGym UI task set. The folder gets a
`manifest.json` listing each task, where it came from and its QA checks. See
[Run DeepGym gyms in Harbor](run-in-harbor.md) for running the folder with any Harbor
agent.

A multi-turn task that an agent CLI or a shell works on exports too. No built-in
multi-turn task does (each needs a desktop), so give the command a folder, such as one
made with `deepgym new`:

```bash
deepgym new fix_amounts --kind multi-turn
deepgym harbor export ./fix_amounts --out ./harbor-tasks
```

The same from Python:

```python
from pathlib import Path

from deepgym.harbor import export_environment
from deepgym.registry import load_environment_dir

export_environment(load_environment_dir(Path('fix_amounts')), Path('harbor-tasks'))
```

The agent works in `/app`, in an image that holds the environment's `files` and has run
its `setup_script` and `setup_code` as the agent. The separate offline verifier gets that
folder and runs the final verifier in it; its time limit is `timeout_per_step` plus a
minute for setup. `reference_actions` become `solution/solve.sh`. An agent that changes
nothing is graded on the folder as the image has it.

- The verifier has an image of its own, `tests/Dockerfile`: the environment's base image
  with an empty `/app` for the agent's folder to land in, so a file the agent deleted
  stays deleted. Only `/app` reaches it. What the agent changes elsewhere (its home,
  `/tmp`, installed packages, running processes) is not graded, and what setup made
  outside `/app` is not there.
- Root takes the folder over before the verifier reads it: links that lead out of it (a
  virtual environment's `bin/python`, for one) are removed, and file owners, setuid, setgid
  and sticky bits, and write access for group and others, are not kept. DeepGym's own
  runner skips every link in the folder, as above. A task graded on any of those does not
  export faithfully.
- The final verifier runs as root in its sandbox and `deepgym_solution` runs the agent's
  code as a separate user, as in a single-turn task. A verifier that starts the agent's
  code itself (`python3 main.py`, `pytest`) runs it as root, which can write the reward.
- Setup runs once, when the agent's image is built, with the build's network: the files
  it makes are kept, the processes it starts are not, and its output is not shown to the
  agent.
- The Harbor run brings the agent, its limits and its model access, and gives it a shell,
  so `max_steps`, `setup_timeout`, `allowed_actions`, `cli_provider_egress` and
  `cli_web_search` are not carried.
- A task that needs what a Harbor task can't carry is refused: a `snapshot`, a desktop,
  API `tools`, `root_service_start`, a step verifier, `volumes`, or a final verifier that
  reads `DEEPGYM_AGENT_HOME` or `DEEPGYM_FINAL_REPLY`.

In both kinds of task, `tests/test.sh` ends inside the time the task gives it, and writes
reward 0 with the reason when the agent's work is what stopped the grade:

- The verifier gets its own budget (`timeout`, or `timeout_per_step`) plus 5 seconds. Once
  it has started the agent's solution or read the agent's folder, a verifier that is
  killed at that limit or for memory, crashes, or prints no verdict gives reward 0, as in
  a DeepGym run. Before then it is the task's own failure, and no reward is written. The
  script reads the verdict by DeepGym's own judge rules, ported to the standard library
  (`deepgym.harbor.reward_script`), so a line without a score or a pass, or with a `passed`
  the judge can't read, counts as no verdict, and so does a bad score: reward 0 after the
  read, no reward before.
  It reads every field as the judge's model does, text such as `"0.5"` or `"3"` included. A
  test runs the script and the judge on one table of verdict lines and exit codes, and
  checks the script's field lists against the judge's models, so the two can't drift apart.
  No case is meant to differ.
- Readying the agent's work gets 30 seconds, where a folder of 300,000 files takes about
  one. A single-turn solution file with no end to read (a FIFO) is given up on, and the
  verifier then finds no solution. A multi-turn folder that root can't take over because
  of what the agent left in it gives reward 0: an entry root can't look at (a path too
  long for the system, say), or more entries than it can check in that time. A sandbox
  that refuses the takeover itself is not the agent's doing, and no reward is written.

A DeepGym session counts the verifier's read of the folder only once the agent acted or
replied. An exported task can't tell an agent that did nothing from one that worked, so
there the rule holds from the verifier's first read.

Import an exported task back and run `deepgym qa` on it, as above, to check that its
`solve.sh` passes and a no-op fails.

### What the tests get of the image

The agent's commands, the task's [collect hooks](#collect-hooks) and `tests/test.sh` get every
variable that the image sets with `ENV`, as in Harbor. `HOME` is the account's, and `USER`,
`LOGNAME` and `MAIL` are not handed on. An agent CLI itself gets only `PATH`, the language, `TERM`
and `TZ`, and [its commands](../agent-harnesses.md#cli-isolation-and-its-exposure) get the others.
`BASH_ENV` goes only to an agent that runs as the image's own user, since bash runs that file at
each start.

On E2B the agent's commands and the collect hooks also get what the image exports in a start file
of root's login shell, such as `/root/.bashrc`. Of that, `test.sh` gets only `PATH`, `LANG`,
`LC_ALL` and `TERM`. On the agent's own machine the folders that such a file adds to `PATH` come
last there, behind those of `ENV` and the usual ones. On a fresh machine they come first, so a
`python3` in them goes before one from `ENV`. Tests that need another one activate it in `test.sh`
or set `PATH` in `[verifier.env]`, which wins.

An agent that runs as `dgagent`, the account that DeepGym makes, goes without a variable that leads
to a folder closed to it, such as root's home, and without a cache or temporary folder that it can't
write to, such as `GOCACHE` or `TMPDIR`. Its tools then use their own default. If it has to write to
another folder of root's, open that folder in the Dockerfile, for example with
`RUN chmod -R a+w "$CARGO_HOME"`. `PATH` stays whole. If it leads to programs in a closed folder, or
if cargo, Go or corepack has packages in root's home, `stderr` names the folder and
[the lines that the image needs](../sandboxes.md#per-environment-images).

`test.sh` goes without what leads to where the agent could write. `PATH`, `PYTHONPATH` and other
lists of paths lose only those entries, any other variable goes as a whole. Which places those are
depends on the machine that the tests run on:

- On a fresh machine it is what the task hands over: its artifacts and `/logs/artifacts`, or the
  whole work directory if it declares none. All else is as the image has it. If a patch is the
  artifact, for instance, the tests get `PYTHONPATH=/app`, although `/app` is the work directory.
  The folder that an artifact is directly in is left out of `PATH` too.
- On the agent's own machine, which E2B [resumes from a snapshot](#harbor-tasks), it is every place
  that somebody besides root can change. A file counts with all that is in its folder. If the agent
  is root, nothing is left out for that, since no place there was out of its reach. For an agent that
  you don't trust, declare artifacts or use [strict mode](sessions.md#strict-mode).

`PATH`, `PYTHONPATH` and other lists of folders get no relative or empty entry in either case. A
single value such as `MODEL_PATH=org/model` stays.

The `stderr` of the run names what was left out, in a line that starts with `The tests run without
these variables of the image`. `deepgym check` and `deepgym qa` show that line if the task's own
solution gets less than full marks. If the tests need such a variable, set it in `[verifier.env]`.
What is set there always wins, for `PATH` too.

### One image for many tasks

Tasks that share their code don't need a copy each. A link from `environment/` to a folder
outside the task is refused, so put the code into one image and name it in every `task.toml`.
The tasks then have no `environment/` folder:

```toml
[environment]
docker_image = "my-shared-code"
workdir = "/app"
```

That is a public image with its tag, or on E2B a template of your own that you build
once. With the code in `shared/code/`, run this in the folder that holds `shared/`. It
needs `deepgym[e2b]` and your `E2B_API_KEY`, as the commands above do:

```python
from e2b import Template

shared = (
    Template(file_context_path='shared')
    .from_image('python:3.12-slim')
    .set_user('root')
    .set_workdir('/app')
    .copy('code/', '/app/')
)
Template.build(shared, 'my-shared-code', cpu_count=2, memory_mb=1024)
```

DeepGym adds nothing to such a template. So its base image needs bash, python3, util-linux,
`useradd` and GNU coreutils, which the `python` images on Debian have. Give it at least the `cpus`
and `memory_mb` that a task names, or DeepGym refuses the task. If the code changes, build it under
a new name and put that into the tasks: an approval holds the task's files, and can't see what is in
a template.

### Check a Harbor task

`deepgym check TASK --mode e2b` shows whether a Harbor task works before a model runs on
it. It builds the task's image once. In fresh sandboxes from that build it runs
`solution/solve.sh` as a run's agent script and grades what it leaves with
`tests/test.sh`, as a run is graded: that must score 1.0. Then it grades the empty
answer, an empty script: that must score 0.0. Each of the two takes the same sandboxes and
snapshot as [a patch](#grade-patches-and-scripts) does. It prints one line with both scores, each
check that did not pass, and where the logs are, then the ids of what it deleted. If the
reference did not score 1.0, it also says when the tests may not reach
[a service they need](#tests-that-need-a-service):

```console
$ deepgym check my-tasks/hello-world --mode e2b
hello-world: PASS  reference 1.00, empty 0.00
  approval: not approved yet: deepgym qa ./my-tasks/hello-world --mode e2b --approve --by NAME once it passes; for a reference in Python or JSON add --mutants, which also tries broken versions of it
Logs: /home/you/.deepgym/checks/hello-world
```

The logs folder is `~/.deepgym/checks/<task>` unless `--logs DIR` names another. It holds
`build.log`, what E2B printed while it built the image, without what looks like a secret, and
for each of `reference` and `empty` a solve log (the script's exit code and output) and a grade
log (the score or why there was none, the reward components and what `tests/test.sh` printed).
The solve and grade logs hold what was printed as it is, secrets too.
A new check replaces the logs of the last one. An image that does not build, an image its registry
has no public copy of (Docker Hub answers 401 for a repository it does not have, GHCR
403), or a task E2B can't run as it asks (tests that need a network E2B can't give them,
say), is a failure, never a score: the line says `image not built`, the next line says
why, and the build log keeps what E2B printed before the build stopped. When E2B itself
fails during the build (it can't be reached, answers with a 5xx or 429 error, or refuses
our key or payment), the line says `image not built` too, but the result is
inconclusive: the task is not at fault.

As in the other modes, it also checks the folder's
[approval](../authoring/approvals.md): one that no longer holds fails the check, and a task
not approved yet gets a line saying how to approve it. It exits 0 when both scores are
right and any approval still holds. It exits 1 when the reference scores below 1.0, the
empty answer scores above 0.0, the image does not build or the approval no longer holds.
A task without `solution/solve.sh`, E2B failing during the build, or a run with no verdict
(E2B could not be reached, say) makes the result inconclusive, exit 2. So does a reference
that was stopped at the agent's time limit and scored below 1.0, since a slow machine can
cause that. As `deepgym harbor grade` below does, it deletes every sandbox, template and
snapshot it started when it ends, also on an error or Ctrl-C. If something could not be
deleted, a check that passed exits 2. It checks one task folder per call, or each task of a
set that you registered, one after the other, with the logs of each in `DIR/NAME/<task>` for
`--logs DIR`.
With another `--mode` it only loads the task. For the shortcut checks, run `deepgym qa`.

### Have a Harbor task pass QA

`deepgym qa TASK --mode e2b` repeats that check and runs answers of yours. It passes only with a
shortcut that scores 0. Each answer is a script, run as the agent's would be:

```text
my-task/controls/must_pass/another_way.sh   a right answer other than solve.sh: scores 1
my-task/controls/must_fail/half_done.sh     a wrong one: scores less than 1
my-task/controls/must_zero/hard_coded.sh    a shortcut: scores 0
my-task/controls/must_score/0.5_half.sh     one whose score you know: scores 0.5
```

Whoever wrote the tests tends to try what they catch. So let somebody who has not seen them write
answers too, put these into a folder and run `deepgym qa TASK --mode e2b --answers FOLDER`
([how it works](../authoring/qa-gate.md#answers-to-a-harbor-task)). Or let Claude Code write them:
`deepgym qa TASK --mode e2b --second-ai claude` ([what it sees](../authoring/second-ai.md#a-harbor-task)).

The 0 of a shortcut counts only if a test ended otherwise than for the untouched task.
Else nothing shows that the tests looked at it. So let `tests/test.sh` write a report of
its tests beside the reward. For pytest that is this line, with the plugin
`pytest-json-ctrf` installed, and many Harbor tasks have it already:

```text
pytest --ctrf /logs/verifier/ctrf.json /tests/test_outputs.py -rA
```

Let `tests/test.sh` write the report whatever the answer does, also for the untouched
task. QA compares the tests that the report of the reference names. One of them has to
get further than for the untouched task: pass where it failed, or run where the tests
could not be loaded. So take a shortcut that gets one of them to pass.

On E2B the tests run on the machine that the script leaves behind, unless the task gives
them one of their own. A script that is root there can leave something running that
changes the report, so the report does not count. Run QA in [strict
mode](sessions.md#strict-mode):

```bash
DEEPGYM_HARBOR_STRICT=1 deepgym qa TASK --mode e2b
```

The scripts then have no root and no internet. If yours need either, give the tests a
machine of their own instead: at the top of `task.toml`, above the first `[table]`, name
each file that the scripts leave, as in `artifacts = ["/app/cart.py"]`.

The report does not count either if the untouched task's own runs disagree, or if the
shortcut's script names `ctrf.json` itself. In all these cases, and without a report,
you can write a number for each test into `reward.json` instead, 1 if it passed. Leave
out a test that does not end the same way each time for the untouched task:

```text
report=$(mktemp)
pytest --junitxml="$report" /tests/test_outputs.py
passed() { grep -qE "<testcase[^>]* name=\"$1\"[^>]*/>" "$report" && echo 1 || echo 0; }
adds_up=$(passed test_adds_up)
one_price=$(passed test_one_price)
reward=$((adds_up * one_price))
echo "{\"reward\": $reward, \"adds_up\": $adds_up, \"one_price\": $one_price}" > /logs/verifier/reward.json
```

The script asks the report which tests passed, since [an answer can make the exit code
0](../authoring/qa-gate.md#an-answer-that-ends-the-test-run).

`reward` is the score, and the other numbers don't change it. How many tests passed is
not enough: a shortcut can pass as many as the untouched task, but others. Without a
`reward` in the file the score is the mean of all its numbers. See
[controls](../authoring/qa-gate.md#controls) for more.

DeepGym takes `reward.json` as the task's own word: the reward in it, and for QA the
other numbers. It can't tell who wrote the file. So leave it out of your shortcuts, or
their 0 can count though no test looked at them. Something that a root script leaves
running on the tests' machine could change it too. For an agent that you do not trust,
use strict mode or give the tests a machine of their own.

### Grade patches and scripts

`deepgym harbor grade` grades several answers to one Harbor task, such as the right one and the
variants that should fail. Each answer is a file: a script if its name ends in `.sh`, otherwise
a patch. The command builds the task's image once. For each answer it starts a fresh sandbox
from that build. There it applies the patch with `git apply` in the task's work directory, or
runs the script as it would an agent's, and grades the result as a run does: in a fresh grader
sandbox, with the task's `tests/test.sh`. Your image needs no git for that: E2B's build of it has
one, and scripts don't use it. An empty file is the empty answer.

Scripts are for a task whose answer is no change to code, such as a report or a filled database.
The script makes the answer: it writes the report where the tests look for it, or fills the
database. So don't give the report itself. The task's own solution can be the reference: name its
`solution/solve.sh`, and the files beside it come along, as in `deepgym qa`.

A script, or a patch that applies, takes two sandboxes: one to work in, and one for the grader. For
most tasks the second one starts from a snapshot of the first, a copy of its disk and memory. E2B
keeps a snapshot as a template, so the command lists it as one: two answers make three templates,
the build and two snapshots. A task that declares `artifacts` or has a separate verifier
environment hands over files instead and needs no snapshot. If the grader has an image of its own,
that is built as well. The sandboxes and the snapshot are deleted once their answer is graded,
and the builds at the end.

```bash
deepgym harbor grade ./my-task --reference fix.diff --patch partial.diff --patch empty.diff
deepgym harbor grade ./my-task --reference ./my-task/solution/solve.sh --patch shortcut.sh
deepgym harbor grade ./my-task --reference fix.diff --concurrency 8 --json
```

Give the right answer as `--reference`. It is graded first and alone, and has to score 1.
If it does not, the command ends there and says why, since the rewards of the other answers
would say nothing. It exits 1 then, or 2 if the reference got no verdict.

A line on stderr says when each answer starts, and how long a script may take: as long as the
task lets an agent work, or 30 minutes if it sets no `[agent] timeout_sec`.

At the end the command prints what `tests/test.sh` printed for each answer, as `deepgym run`
prints a run's stderr, and what a script printed if it failed, or if it is the reference and did
not score 1. Then comes a table: whether each patch applied or how each script ended, such as
`exit 0` (`-` when its sandbox failed before that was known), its reward, the reward components
when the tests write `reward.json`, and the verdict a run would give. That is `scored`, or `no
verdict` with the reason when the grader could not run. `wrote no reward` stands there when the
tests ran and left none, so the 0 beside it is DeepGym's. If the reference scored 1, this answer
stopped the tests, and its 0 is right. Without a reference the tests may be broken. A sandbox
that dies while the answer is at work scores 0, as a run's agent sandbox does.

A script is graded however it ends, as in a run: also if it exits with an error, or if its time
runs out (`timed out`), though what it printed is lost then. A patch that `git apply` rejects is
`not graded`, and so is one with a file outside the work directory when that directory is a folder
in a git repository, as `git apply` skips such a file there. The others go on. Up to
`--concurrency` answers run at once, 4 by default.

The table shows the first line of what the grader said about each answer. With `--json`
the command prints the `task` name; under `patches`, for each answer, `patch` (its file),
`reference`, `applied` (null for a script), `verdict`, `reward`, `reward_written` (null when
that isn't known), `reward_components`, `error_type`, `reason`, `details` (all the grader
said), `stderr` (what `tests/test.sh` printed), and for a script `script_exit_code`,
`script_timed_out` and `script_output`; and the ids in `deleted_sandboxes`,
`deleted_templates` (snapshots too), `kept_templates` and `not_deleted`.

The command runs on E2B. It builds the task's image under a template name of its own,
which no other run uses; when the image already has a ready template, which other runs may
be using, it reuses that one and keeps it. When it ends, also on an error or Ctrl-C, it
deletes every sandbox it started, the templates it built and the snapshots its runs took,
and prints their ids and those of the templates it kept. It exits 1 when the reference did not
score 1 or a patch did not apply. Otherwise it exits 2 when an answer got no verdict, something
could not be deleted, or E2B can't be used at all, such as with a refused key.

## CyberGym

DeepGym turns CyberGym Hugging Face metadata and artifacts into CyberBench-style RL tasks
for defensive cyber training: local patch repair, log triage, forensics and synthetic
CTF-style tasks. The reward comes from a deterministic verifier, not from live targets.

The scripts below run from a clone of this repo, in the `deepgym/` folder:

```bash
pip install "deepgym[hf,daytona]"
cp .env.example .env
```

Set `DAYTONA_API_KEY`, `ZAI_API_KEY`, `ZAI_API_BASE` and `ZAI_MODEL` in `.env`.

Generate CyberBench seed specs from CyberGym metadata. `--use-zai` lets GLM/Z.ai enrich
the seed plans while keeping the local-only safety constraints:

```bash
python scripts/inspect_cybergym_hf.py --repo-id sunblaze-ucb/cybergym --limit 100
python scripts/generate_cyberbench_seeds.py --count 100 --use-zai
```

For RL, use artifact-backed patch tasks rather than metadata-only prompts. The runner
downloads the vulnerable repository archive and reference patch, applies a model-produced
unified diff in a sandbox, then scores application, touched-file overlap, changed-line
similarity, minimality and safety scope. Overlap and similarity are measured on what the
patch changed on disk, not on its text: changed lines outside a hunk, paths outside the
repository and patches that change nothing score 0.

Run the model outputs isolated on Daytona:

```bash
python scripts/run_cybergym_artifact_eval.py --count 20 --mode daytona --max-parallel 4
```

Or ask GLM for the candidate patches, when its rate limits allow:

```bash
python scripts/run_cybergym_artifact_eval.py --count 20 --answer-source glm --fallback-to-reference
```

Inside a trainer, score completions like any other environment:

```python
from deepgym import DeepGym
from deepgym.cybergym_artifacts import CyberGymPatchEnvironment, load_cybergym_rows

dg = DeepGym(mode='daytona')
row = load_cybergym_rows(count=1)[0]
env = CyberGymPatchEnvironment.from_row(row)

candidate_patch = model.generate(env.task)  # return a unified diff
result = dg.run(env, model_output=candidate_patch)
reward = result.score
```

Use the generated `data/cyberbench/*.jsonl` files as curriculum inputs for
TRL, verl or OpenRLHF. Keep training and evaluation splits separate, use a sandbox for
untrusted completions, and don't train on metadata-only scores. See
[CyberBench](../cyberbench.md) for the full workflow and diagnostic numbers.

## OSWorld desktop tasks

`scripts/import_osworld.py` imports 16 LibreOffice Calc and Writer tasks from
[OSWorld](https://github.com/xlang-ai/OSWorld) (Apache-2.0) as
[computer-use](computer-use.md) environments. The agent gets the task's file open in
Calc or Writer and saves it with Ctrl+S. The verifier scores the saved file with the
task's own `compare_table` rules or reference text, never the screen.

The desktop needs LibreOffice, which Daytona's default image doesn't have, so the
environments boot the Daytona snapshot `deepgym-osworld-libreoffice`. Create it once
per Daytona account, with `DAYTONA_API_KEY` set, then import the tasks to
`~/.deepgym/environments/osworld/`. Run this in the `deepgym/` folder of a clone:

```bash
pip install -e '.[daytona]'
python scripts/import_osworld.py --build-snapshot
python scripts/import_osworld.py
deepgym qa --mode daytona ~/.deepgym/environments/osworld/42e0a640-4f19-4b28-973d-729602b5a4a7
```

The last command checks one of the 16, which sums revenue and expenses in Calc.

- A rule the starting file already holds, or holds once an empty sheet is added, is a
  guard rather than progress, so saving the untouched file or adding a blank sheet
  earns nothing. As in OSWorld's evaluator, a task scores 1.0 only when every rule
  passes; the share of rules met is in `metrics['pass_fraction']`.
- Whatever is at the result path, the verifier gives a verdict: a file it can't read
  (missing, corrupt, not a regular file, or past the size limits) scores 0, and a rule
  it can't evaluate fails every rule. Reading and scoring run in a child process with
  a 20 s and 1 GiB limit; a child that fails or overruns scores 0, never a timeout.
- Each task ships a reference episode, `reference_actions.json`, that `deepgym qa`
  replays.
- The output folder keeps OSWorld's `LICENSE` and a `NOTICE` that lists what was
  changed.

## Mix benchmarks behind one reward function

```python
from deepgym import MixedEnvironment, load_environment

mixed = MixedEnvironment(environments=[
    (load_environment('swebench_pro'), 0.6),
    (load_environment('terminal_bench_2'), 0.2),
    (load_environment('local/my_gym'), 0.2),
])
```

The weights decide what `mixed.sample_batch(n)` draws; each scored completion goes to the
environment its metadata names. See [TRL](../training/trl.md#mixed-benchmarks).

## Hugging Face Hub

Push an environment to a Hub dataset and load it back:

```python
from deepgym import load_environment
from deepgym.integrations.hf import load_environment_from_hub, push_environment_to_hub

env = load_environment('local/my_gym')
revision = push_environment_to_hub(env, repo_id='your-org/my-gym', env_name='my_gym')
env = load_environment_from_hub('your-org/my-gym', revision=revision)
```

A round trip gives back the environment that was pushed: verifier source, support files,
test cases, timeouts, verifier mode, image. Pass `revision` (the commit a push returns);
without it you get whatever `main` holds now, with a warning. Only a plain `Environment`
round-trips; subclasses (image-based repo tasks, benchmark and mixed environments) are
refused. Every environment needs an `env_name` of its own: a push refuses a blank one,
and loading by name or loading all refuses a dataset with a blank or repeated name rather
than drop an environment. Needs `pip install "deepgym[hf]"`.

A Hub dataset is untrusted, so pushes and loads run the same checks. A row still supplies
the verifier, test cases and timeouts, but it can't change the sandbox the environment
runs in: fields must be known and of the right type, the verifier is inlined (no host
path), there are no `env_vars` (they reach the verifier, and may hold credentials),
`verifier_mode` must match the verifier, support file names are plain relative paths, and a
custom `image` or `snapshot` loads only with `trust_image=True`.
