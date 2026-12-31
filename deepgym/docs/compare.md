# Compare two runs

This page covers comparing two runs of the same tasks: with one command, from two reports of
[`deepgym screen`](screen.md) or from recorded [traces](traces.md), and in Python, with how
attempts are keyed per task, which tasks improved or regressed, pass@k and pass^k per side,
the gain with its interval, and the significance test.

## With one command

Screen the same tasks with each model, then compare the two reports:

```bash
deepgym screen ./gyms --model small-model --mode docker --out small.jsonl
deepgym screen ./gyms --model large-model --mode docker --out large.jsonl
deepgym compare small.jsonl large.jsonl
```

```
large-model solved more than small-model on these 8 tasks (45 of 64 attempts against 30 of 64). That's unlikely to be chance, but 8 tasks are too few to say the same of others.

A  small-model  pass rate 46.9%, 64 attempts  (small.jsonl)
B  large-model  pass rate 70.3%, 64 attempts  (large.jsonl)

Could that be chance?
  Unlikely. Two equally good models would differ at least this much in fewer than 1 of 100 such comparisons (p = 0.00187).
What about other tasks like these?
  Not certain. Over all such tasks, large-model can be anything from 2.7 points worse to 40.2 points better on average (95% interval). Here it is 23.4 points better.
Tasks are paired by their name, or by their content if only the name differs.
```

- **With [the Claude Code you already have](screen.md#the-claude-code-you-already-have),** add
  `--agent claude-code --effort high` to both screens and name two Claude models in full, such as
  `claude-haiku-5-5` and `claude-opus-5-6`. That needs no API key, and works for tasks that take a
  single answer.
- **For a single gym, take at least 4 attempts with each model.** With 3, "Could that be chance?" is
  always answered with "It may", even if one model solves all of them and the other none, and the
  command says so. The 8 that `deepgym screen` makes without `--attempts` tell more.
- **The two questions can have different answers,** as here. The first is about these 8 tasks
  alone. The answer is "It may" from a p-value of 0.05 on, that is if two equally good models would
  differ so much in 5 of 100 comparisons or more. More attempts at each task make it surer. The
  second is about tasks that you haven't tried, and 8 tasks say little about them. More tasks make
  the interval narrower, more attempts hardly do.
- **If the interval reaches from worse to better,** the first line says that the tasks are too few to
  say the same of others. One or two tasks always are.
- The pass rate is the average over the tasks. An attempt counts if the verifier passed it, also
  with a partial score, while `pass_rate` in the report of a screen counts full marks only.
- **An attempt that a limit cut off counts as not solved, unless the verifier passed what was
  there.** A line at the end says how many weren't solved on each side. The model may have known
  the answer: its output limit is such a limit. If that happened to every attempt on both sides, and
  none got a score, the first line says that the two can't be told apart. If it was the output
  limit, screen both again with `--effort high`. With `codex`, which takes no `--effort`, only
  another model can help.
- In place of a report, `A` and `B` can be the traces of a run: a folder of them, as each run with
  a `DEEPGYM_TRACES_DIR` of its own writes one, or a file from
  `deepgym traces export --format jsonl`.
- **What can't be compared is left out,** and a line says which tasks and why: they are only in
  one of the two, one side has no verdict, or the gym changed in between. Other tags in its
  `metadata.json` count as a change as well. If nothing is left, the command says that and exits 2.
- **Another `difficulty` is no change:** you can write in what the first screen measured before you
  start the second one. To see that nothing else was changed, DeepGym looks at the gym itself. So
  compare the two on the machine where it is, under the path or the name that you gave to `screen`,
  and before you change anything else in it. If you have changed it already, put it back for the
  comparison as it was in one of the two runs.
- It refuses the report of a [gate](screen.md#stage-a-difficulty-gate). That one stops a task at
  its first high reward, so its pass rates are too high.
- **Run both alike:** with the same agent, effort, sandbox and DeepGym version. If one of them
  differs, a line says so, since the difference can come from there and not from the model. For the
  effort it can do so only between two reports that name it. Without `--effort` each model gets its
  highest level, whatever that is called, so two models screened that way ran alike. `claude-code`
  and `anthropic-completion` are two agents: the same model gets more than the task from
  [Claude Code](screen.md#the-claude-code-you-already-have). Some releases
  changed the prompt or what counts as a verdict, as the [changelog](../CHANGELOG.md) says.
- `--json` prints the whole report, which the rest of this page explains.

## In Python

`deepgym.compare` compares two runs of the same tasks, such as model A against model B or
one checkpoint against another:

```python
from deepgym.compare import attempts_from_traces, compare

report = compare(attempts_from_traces(traces_a), attempts_from_traces(traces_b))
print(report.flips, report.significance)
for task in report.tasks:
    print(task.key, task.status, task.flip, task.delta)
```

Give each run its own `DEEPGYM_TRACES_DIR` and load the folders:

```python
from pathlib import Path

from deepgym.compare import attempts_from_traces, compare
from deepgym.traces import load_trace

base = [load_trace(p) for p in Path('runs/base').glob('*.jsonl')]
tuned = [load_trace(p) for p in Path('runs/step-400').glob('*.jsonl')]

report = compare(attempts_from_traces(base), attempts_from_traces(tuned))
print(report.flips)          # task count per flip
print(report.gains[1])       # pass@1 gain: mean, and the low and high of its 95% interval
print(report.significance)   # exact test: p_value, b_better, a_better, ties
for task in report.tasks:
    if task.flip == 'regressed':
        print(task.key, task.a.solve_rate, task.b.solve_rate)
```

- Each side is a list of `Attempt(key, score, has_verdict, solved, error_type,
  fingerprint)`, one per graded sample; solved means the verifier passed it (`passed`)
  with a verdict, as eval pass rates count it, so a rubric pass with a partial score is
  solved.
- `attempts_from_traces` keys a trace by `json.dumps([name, variant])` of its environment,
  e.g. `["todo_list", 3]`, with variant 0 when the trace recorded none (`dg.trace`
  records none unless you pass one; `load_environment` loads variant 0); an unnamed
  environment adds its task hash, `[null, variant, "<task sha256>"]`. The seed is not part
  of the key, so traces that differ only in seed are attempts at one task. The
  fingerprint is the environment hash, which covers the task and the verifiers, so a
  trace that ran another variant than its key says is still caught. Two traces with the
  same id are refused.
- Per task: each side's judged attempts, solves, solve rate (the task's pass@1) and mean
  score, B's change in both, and a flip: `improved` (every judged attempt failed on A and
  passed on B), `regressed` (the reverse), `both_solved`, `both_failed`, or `mixed` (a
  side solved only some of its judged attempts).
- Overall: the tasks on one side only (`only_a`, `only_b`), counts per flip, and per side
  the mean pass@k and pass^k with band counts over the compared tasks
  (`deepgym.passk.summarize`), for k = 1, each power of 2 below `k_limit`, and `k_limit`:
  the fewest judged attempts a compared task has on either side, set by the tasks in
  `k_limit_tasks`. Here pass^k is the chance that all k attempts pass, and the bands
  count the tasks a side never solves (`never_solved`), always solves (`always_solved`)
  or solves some of the time (`learnable`).
- `gains` maps each of those k to B's gain in mean pass@k, with a 95% interval. The interval
  takes the compared tasks as a sample and is for the average gain over all tasks like them,
  not for the gain on another set of the same size, which varies more; use tasks the model was
  not trained on. For example, 12 tasks gained and 6 lost out of 100 is a gain of 6.0 points
  with an interval from -2.4 to +14.2, so it may be no gain at all. It is Agresti and Min's
  interval for matched pairs. It holds the average gain about 95% of the time, but less in the
  worst case, when only one or two tasks can be expected to change, all in one direction: 81%
  with 5 tasks, 83% with 10 and 84 to 86% from 20 on. The test below asks about the compared
  tasks only, so with several attempts per task it can find a difference that this interval
  leaves open.
- `significance` is a two-sided p-value from a stratified permutation test (the exact
  conditional test behind Cochran-Mantel-Haenszel): if A and B were the same model, each
  task's judged attempts would be interchangeable between the sides, so the test takes B's
  total solves against every way of dealing each task's attempts between A and B. It
  holds with different attempt counts per task or side, and with one judged attempt per
  task and side it equals exact McNemar. It is computed in floating point (164 tasks
  sampled 100 times a side take well under a second): accurate to float precision down to
  about 1e-290, drifting below that, and read as 0 only once it is under about 1e-300.
- An attempt without a verdict is left out of every rate and counted per side by error
  type (`no_verdict`). A task whose attempts on one side all lack a verdict is
  `uncomparable`, not a fail. A task whose environment hash on A differs from B's is
  `changed`, and one with more than one hash on a side is `ambiguous`. None of these
  counts in the flips, the rates or the test. An attempt without a hash is no change, but
  its compared task is listed in `unverified`.
- A verifier that returns a dict without `passed` failed every answer up to DeepGym 0.8.21.
  Now an answer with full marks counts as passed. Verdicts recorded before stay as they are.
  So a task is `changed` too if an attempt from before failed with full marks and another is
  from a later DeepGym: its solve rates could show a gain that isn't there, or hide a loss.
  Compare its `a.mean_score` with its `b.mean_score`: the scores were right all along. If you
  build an `Attempt` yourself from a result of 0.8.21 or before, set `by_old_rule=True`.
- The environment hash counts files by content, not path: a verifier read from a file by
  its source, and a Harbor task by its tests, its solution and, when it builds its image,
  its `environment/` folder: every entry's path, type and mode (all but owner and group write), each file's content, each
  link's target (not followed) and every folder, empty ones included. The files under a
  Terminal-Bench `task_root` and CyberGym `artifacts` still count by path only.

`deepgym.passk` has the estimators on their own, for a task sampled `n` times with `c`
solves: `pass_at_k(n, c, k)`, `pass_hat_k(n, c, k)` and `task_difficulty(n, c)`.

`GET /api/runs/compare` on the [DeepGym UI](console.md)'s server compares two run groups
the same way, but only the runs that [its pages show](console.md#pages). It leaves out those
without a verdict, so it never counts one in `no_verdict`, and those judged 0 with an error a
provider can cause too: `policy_sandbox_failure`, `desktop_action_failure` and
`capture_provider_failure`. `deepgym.compare` counts these as judged.
