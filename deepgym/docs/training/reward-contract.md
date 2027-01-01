# The reward contract

This page covers how DeepGym decides whether a run was judged, which code from an answer
runs, what each trainer integration does with a run that wasn't judged, and how the
totals DeepGym reports stay conservative.

## Verdicts

Every `RunResult` either has a verdict or it doesn't:

```python
batch = dg.run_batch(env, outputs)
rewards = [r.score if r.has_verdict else None for r in batch.results]   # None: leave it out
```

A run has no verdict when its `error_type` is anything but a model fault, or the verifier
exited 2 (verifier error). Its score means nothing about the answer, so training on it
would punish the policy for an outage, and in GRPO the 0 would also shift the baseline
for every other answer in its group.

`dg.run` returns such a result when the verifier reports its own failure. It raises
instead (`SandboxError`, `TimeoutError`, `VerifierError`) when the provider fails, when
the sandbox dies or the time limit runs out before the answer is in play, or when the
verifier prints no result. `run_batch` and `eval` turn each raise into a result without a
verdict, so use them in training loops.

A task the backend or the agent can't run is refused before the agent acts, with
`IncompatibleTaskError` (`incompatible_task`, no verdict). For example: a desktop task on a
backend with no display, a CLI agent on a task that allows no shell or no provider egress,
a multi-turn task given one answer instead of an agent, a task whose image must be built on
a backend that boots registry images only, or a task that scores itself sent through the
HTTP API.

Some failures are the model's own doing, and they are verdicts: a real 0 to learn from.
They are listed in `deepgym.models.MODEL_FAULT_ERRORS`:

| `error_type` | Meaning |
|---|---|
| `invalid_patch` | The answer contains no unified diff. |
| `patch_apply_failed` | The diff doesn't apply. |
| `test_infra_tampering` | The diff touches tests or test infrastructure. |
| `solution_error` | The verifier crashed, gave no verdict it can report (an invalid score included), or returned a result it can't report, after the solution's output came into play. If it was killed or ended abnormally, `metrics['verifier_exit_code']` holds its exit code. |
| `solution_timeout` | The solution, or the verifier handling its output, ran past the time limit. |
| `policy_sandbox_failure` | The policy broke its own grading: code its patch added stopped the test run, the sandbox died after the solution started, or a session's agent broke its sandbox or a step. If an error led to it, `metrics['failure_kind']` names that error. |
| `desktop_action_failure` | A click, key, type or screenshot failed on a desktop once the agent's first action was sent (any action but `wait`, `screenshot` or `done`, which send nothing), in a way something in the sandbox could cause: on E2B the display command behind it failed or didn't finish in time or, for a screenshot, printed no whole PNG; on Daytona or Windows the computer-use call failed or didn't finish in time. What the agent types or starts can hang or break the desktop (an administrator on Windows can break Daytona's toolbox, and on E2B the agent's own user runs the display), so it is scored. The difficulty gate of `deepgym screen` counts it as unknown, not as a miss. |
| `capture_provider_failure` | On a Windows desktop, the provider failed once the agent had acted, while its work directory was captured, which the administrator agent can break, or while the grader took or unpacked the archive of it, which is the agent's. The difficulty gate counts it as unknown too. |

Everything else that carries an `error_type`, such as `sandbox_error`, `sandbox_full`,
`runtime_error`, `verifier_error`, `incompatible_task`, `login_limit`, `timeout` or
`invalid_score`, has no verdict. A NaN, infinite or out-of-range score, or a whole number too
large for a float, is never reward. Printed or returned before the verifier read the solution, it is
`invalid_score`, with no verdict.
After, it came from the solution's output, so it is the solution's judged 0
(`solution_error`), in every verifier shape. A verifier that reports `invalid_score` itself
counts the same way. A Harbor task's own `tests/test.sh` always runs on the agent's
submission, so a reward it writes that can't be read or isn't a valid score is the agent's
judged 0 (`policy_sandbox_failure`), as a missing reward is, and so is any exit of
`test.sh` but 0, 1 and 2, whatever reward it wrote, a sandbox that dies while it runs and a
reward read that fails or times out after it. If the interpreter named by the test
cannot start on a clean grader, the task has no verdict.

E2B snapshot grading uses the agent's final disk. After stopping the agent, DeepGym
checks the work directory before taking the snapshot. Moving it or replacing it with a
link scores 0. If the submission blocks resetting the grader, writing the interpreter
probe, staging the tests or clearing the reward folder, the result is a judged 0
(`policy_sandbox_failure`). This includes a full disk. Provider and transport faults
still give no verdict. On a fresh archive grader the agent has no control over the
initial disk, so setup failures before restoration give no verdict.
Before it resets, the snapshot grader stops every process of the agent's user unless
that user is root. A process still running after that stop is a judged 0 too: the agent
can cause one itself, and no verdict would let it skip its score. So is a link the tests
can reach through the work directory, once root owns it, that leads into `/proc` or
`/dev`, the grader's folders, `/tmp` or `/var/tmp`, to something missing outside the work
directory, or to a folder outside it and the system folders, and a link with more than one
name, a loop or a chain of more than 40 links. A link inside a system folder is part of
the image, so its own missing target is allowed. The snapshot grader and an archive
grader that restores the whole work directory both check it. Links to files elsewhere
stay, and links the tests can't reach through the work directory aren't checked.

## Infrastructure or policy

A failure is dated by when the policy's output comes into play: a solution process
starts, the verifier opens the solution's file, or a session verifier opens a file in the
agent's work directory.

- Before that, a verifier crash, a timeout or a dead sandbox has no verdict.
- After it, the same failure came from handling the policy's output, so it is a judged 0:
  `solution_error`, `solution_timeout` or `policy_sandbox_failure`. A score the verifier
  printed before crashing is never kept. One case is left out, but not in a session: if the
  source of a [verifier](../authoring/verifiers.md#verifier-shapes) shows that it can't give
  a result, the run has no verdict (`verifier_error`).
- If a session verifier opens a SQLite database in the agent's work directory and ends with an
  error of SQLite's or of Python's own over it, such as `no such table` or a `TypeError`, that is a
  judged 0 (`solution_error`), as over a file. There is no verdict if something else fails, such as
  the network, if the verifier opens a database of its own in another folder too, or if the agent's
  can be right though the verifier can't read it. In WAL mode, for example, SQLite writes beside the
  file to read it, and in a sandbox the verifier can't write in the agent's work directory. Let it
  copy the database, with the `-wal` and `-shm` files beside it, to a folder of its own and read
  that.
- If DeepGym itself is stopped, a run that this cuts off has no verdict at any point. `systemctl
  stop` sends its signal to the judges on this machine too, and that is not the policy's doing.
- The same holds if Docker is restarted, for example by an update, and
  [stops the containers](../sandboxes.md#docker-and-apple-container).
- A provider or network failure has no verdict at any point, except some on a desktop
  once the agent's first action is sent and under a Windows capture once it has acted
  (see below), one while a session's final verifier or the agent's reply is uploaded to a
  disk the agent left with too little free space or inodes (see below), and two in a CLI
  run, which are scored
  (see [agent harnesses](../agent-harnesses.md)): one that holds up the polls of a run with
  no deadline for two minutes while the host is awake, and a poll the sandbox provider
  garbled once the CLI started or after an earlier step. In a single run, so does a
  sandbox that dies on Daytona, or in an E2B or Modal call that raises, since those return
  nothing the judge printed.
- An E2B sandbox that E2B calls running can be measured to be broken: E2B's daemon in it was
  replaced while a command was lost, or it gave no answer for 10 minutes and still gives none
  once a fresh sandbox works. In a session or a Harbor run it then counts as one that died,
  once something of the policy has run in it, and `metrics['failure_kind']` is
  `SandboxUnresponsiveError`. Before that, and in a single run, there is no verdict. A fault
  of the one E2B machine under it measures the same.
- A reply the provider ended at a token limit (the output maximum, or the model's context
  window) is the policy's output, so the run is graded, never masked. An API tool or
  computer [agent](../agent-harnesses.md) that cannot go on from such a reply stops as
  `token_limit`: the session grades the state as it stood and marks the result
  `truncated`. A policy that writes until the limit gets the score its work earned. The
  CLI agents do not report this reason.

In agent episodes, `deepgym.session.failure_result(exc, sandbox_id)` draws the line once the
agent has acted. Only a failure that is ours for certain has no verdict: what
`deepgym.exceptions.is_infrastructure_failure(exc)` calls infrastructure (a connection or
transport error, a provider call timing out, a provider HTTP 5xx or 429, the provider
refusing our credentials with 401 or 403 or our payment with 402, or the provider evicting
the sandbox), a verifier that couldn't run (one that DeepGym couldn't prepare included) or
timed out before it read the agent's output, or the provider retiring the sandbox at the end
of its lifetime (`SandboxExpiredError`), unless the agent's own actions took at least half the
session's time (then it is the agent's 0, marked `truncated`: its run was cut short). Anything
else, a `SandboxDiedError` or a failed write included, is the agent's 0, and so is a failure
the rule can't read. So is a final verifier that can't be put in place or started, or can't
start the agent's code, because the agent left the disk with too little free space or
inodes, a provider 5xx while its code or the agent's reply is uploaded to such a disk
included. Each such 0 names the error in `metrics['failure_kind']`, since your own machine or
DeepGym can be behind one as well. On a
[desktop](../environments/computer-use.md#desktop-failures), once
the agent's first action is sent (any action but `wait`, `screenshot` or `done`), a failure
under a desktop action or a screenshot that something in the sandbox could cause is the
agent's 0 too (`desktop_action_failure`): on E2B a display command that fails or doesn't
finish in time, or a screenshot that prints no whole PNG; on Daytona or Windows a
computer-use call that fails or doesn't finish in time, a 502 or a read timeout included.
An action is sent once its call reaches the sandbox, so a first click whose own pointer
move fails or hangs is the agent's 0 too: the rule doesn't split an action into its parts.
The provider's own failures have no verdict: E2B's (a connection error, a refused key or
rate, a sandbox it can't reach, unless that is measured to be broken, as above), a
connection to Daytona never made, and Daytona refusing
our key, payment or rate (401, 402, 403 or 429), which on Windows holds only until an
action of the agent's was delivered, since an administrator can answer with those statuses
from a toolbox of its own. Before the first action is sent, while the session starts or
under a first `wait`, `screenshot` or `done`, a desktop failure has no verdict. On
a [Windows desktop](../environments/computer-use.md#windows-desktops), once the agent has
acted, so is one under the capture of its work directory, or the grader taking or
unpacking that capture (`capture_provider_failure`). Neither holds when Daytona records an
eviction.
An interrupt on the host (Ctrl-C, an exit or a cancelled call) has no
verdict, and it goes on to the caller. The rule covers stopping a CLI agent's processes
once it has acted, too: a stop that times out or finds a process still alive is the
agent's 0, and one the provider or the network failed has no verdict. Sessions, verl's
multi-turn agent loop, Harbor's agent phase and Harbor's snapshot grader use this rule;
the OpenRLHF endpoint grades once more what `is_infrastructure_failure` calls
infrastructure.

A CLI run that the host refuses before it starts is no action, so the rule is not asked: no
step is recorded and the session stays open. Three things are refused there: a request that
does not opt in to a key the model can read, a request that changed after its checks, and a
sandbox with no namespace for the agent (one whose provider blocks the network itself, as
Docker does).

## Which code runs

The verl, TRL, Axolotl, DAPO, OpenRLHF and lm-eval integrations, `RewardFunction`, the
single-turn harness and the QA difficulty probe run the same code from an answer
(`deepgym.integrations.verl.extract_code`):

1. The last fenced code block that defines every name the verifier calls on the solution,
   else the last that defines one of them, so a full `encode` and `decode` followed by a
   block that redefines `decode` alone runs the full one. A block defines a name with a
   top-level `def`, `async def` or `class` of that name, or a top-level assignment to it
   (plain, annotated, or the name in a tuple target), so `parse_amount = _parse_amount`
   counts and an import does not. A block that the grader's Python rejects, for its syntax
   or a null byte, counts only its `def`, `async def` and `class` lines at column 0 whose
   next line that is not blank is indented. Every supported Python rejects a null byte
   before it parses anything, so such a block is read the same way everywhere. Half a
   character (a lone surrogate) is no reason to reject one: it is read as U+FFFD, as in the
   code that runs. A block that only a newer Python parses (a 3.12 f-string, or 3.14's
   `except A, B:`) is read the same way on an older grader only for names defined by such a
   line outside a string. A name defined any other way, such as by an alias
   (`solve = _solve`) or by a one-line `def` with no indented line after it, counts only on a
   Python that parses the block, and a `def` line inside a string counts only on one that
   does not. Input deep enough to exhaust one Python's parser defines nothing there. Tests or
   examples written after the answer are not what runs.
2. Otherwise, if the task takes a patch, the last fenced code block that holds a diff, so a
   command that runs the tests can follow the patch. If no block holds one but the text
   around them does, the whole answer. A task takes a patch if its verifier calls
   `apply_patch`, and so do repo tasks, SWE-bench Pro and CyberGym.
3. Otherwise the last fenced code block. This is the rule for a verifier that calls
   nothing on the solution, such as one that runs a script.
4. With no fenced code block, the whole answer.

A block ends at the next fence, wherever on its line that one stands. A fence in the answer's own
text is no end: one in a line that a patch changes or shows, as in a patch for a README, one in a
string of a program, as in a docstring with an example, and an example in `#` comments. But
outside a patch's lines, the first fence in a block always ends it if it looks like the end: bare
backticks that are first on their line, behind three spaces at most, or that have code right in
front of them (no quote or hash) and nothing or a space behind. In a block with a quote that is
never closed, the next fence ends it too.

For rule 1, a fence that names a language begins a block even where it ends the one before. A model
can break off in the middle of its code and start again without closing its block, and the second
one is then its answer.

If all fences of an answer are in its own text like that, the answer can be a program without a
block around it. The whole answer then counts as a block too, in front of the others.

What `dg.run` gets for a repo task, SWE-bench Pro or CyberGym is split into blocks the same way,
but there the text between two blocks is one too. The first one that holds a diff counts, or all
of the text if none does.

A verifier calls a name when it loads the solution with `load_solution(solution_path)`
([Running the solution](../authoring/verifiers.md#running-the-solution)) and reads the
name as `sol.name`, or with `getattr(sol, 'name')` or `hasattr(sol, 'name')`, where the
name can also be a module-level string constant such as the scaffold's `ENTRY`. A loop over
a list or tuple of strings calls each of them if all it does with the solution is
`getattr(sol, name)`. One that also works without a name, with `hasattr`, a default or
`try`, calls none. A read made another way is not seen: a name held in a constant inside a
function, a loader imported or assigned under another name, `sol: T = load_solution(...)` or
`with load_solution(...) as sol`. Names that start with `_` don't count, as the prompt
leaves them out too. With a verifier whose reads are all unseen, or that does not parse as
Python, it goes on with rule 2.

A `MixedEnvironment` has no verifier of its own: the TRL reward functions and
`RewardFunction` route each completion to its child environment first (by `env_name` or
another routing column, see [Mixed benchmarks](trl.md#mixed-benchmarks)) and apply the
rule with that child's verifier.

End-of-turn tokens a decoder leaves at the end (`<|im_end|>`, `</s>`) are dropped first. An
answer with a single fenced code block runs that block, whatever it holds, unless the whole
answer is the program or has the diff in its text, as above.

`deepgym screen` and DeepGym jobs add the rule to the task in the prompt they send, and
the trace records the prompt as sent. The prompt names every name the verifier reads on
the solution except names that start with `_`, so keep anti-cheat names out of those
reads: `hasattr(sol, 'EXPECTED_ANSWERS')` puts `EXPECTED_ANSWERS` in the prompt.
`deepgym.traces.completion.single_turn_prompt(env)` returns it for your own prompts;
`verl_rows`, the lm-eval task and the QA difficulty probe send the task alone.

## What each trainer receives

| Integration | A run without a verdict |
|---|---|
| TRL, Axolotl and DAPO reward functions, `RewardFunction` | `None`. TRL 1.6+ leaves a completion out of its group's baseline when every reward function returned `None` for it. |
| verl `compute_score` | Raises `NoVerdictError`. verl's v1 trainer drops the sample; the legacy trainer stops, so use the `deepgym_single_turn` agent loop there. |
| verl agent loops (`deepgym_single_turn`, `deepgym_agent`) | Dropped under verl's v1 trainer, masked under the legacy trainer, logged as `error` 1.0. |
| verl `make_verl_reward_fn` (custom loops) | `None`. |
| OpenRLHF endpoint | Graded once more if the provider or the network failed it; any sample still without a verdict gets the router's `infra_failure_score`. |
| lm-eval task | Left out of `deepgym_score` and `deepgym_pass`; `deepgym_verdict` is the share that got one. |
| `DeepGymEnv` | `info.has_verdict` is false; mask the sample. `step` raises where `dg.run` does; `step_batch` returns those runs without a verdict. |

Details are on each trainer's page: [verl](verl.md), [TRL](trl.md),
[OpenRLHF](openrlhf.md), [lm-eval](lm-eval.md) and [Axolotl](axolotl.md).

A policy that learns to trigger failures that get masked escapes their penalty. The verl
agent loops, verl's `make_verl_reward_fn`, the OpenRLHF endpoint, `RewardFunction`,
`AsyncRewardFunction`, [`RubricReward`](rubric-judge.md) and the TRL,
Axolotl and DAPO reward functions log a warning when more than 5 samples in a block of 100
got no verdict (`deepgym.integrations.reward.MaskedRate`); the OpenRLHF endpoint counts
only the samples it gave `infra_failure_score`, and the TRL, Axolotl and DAPO reward
functions share one count. verl's `compute_score` and the lm-eval task don't log this
warning. The warning changes no reward. A rate that climbs means a
provider outage, or a policy that found such a failure. In local mode on Linux, the kernel can also
have [run out of namespaces](../sandboxes.md#right-answers-that-score-0-after-some-minutes).

The warning also says why, with the most frequent error and how many samples it cost:

```text
TRL reward function: 75 of the last 100 samples got no verdict and were kept out of training (75 of 100 this run). Most frequent error, in 71 of the 75: "Docker does not answer. Start it (`docker info` says what is wrong)". 2 other errors, in 4 of the 75. ...
```

Errors that differ only in a number or an id count as one. If the verifier itself failed, the line says
only how, such as "The verifier could not import a module it needs". It leaves out the verifier's own
words, since these can repeat what an answer printed. To read them, run `deepgym check` on the gym, or
score one of the answers with `deepgym run`.

Every completed block reports the masked share among the
longest quarter, including ties. Unknown lengths count toward the overall rate and
are reported separately. Enable INFO logging for `deepgym.integrations.reward` to see
blocks that raise no warning.

The length warning fires when the longest quarter has a higher masked share than the
whole block and a one-sided exact test gives `p <= 0.05`. Given the number of masked
samples with known lengths, the test asks how often random placement would put at least
this many in the longest quarter. With two masked samples out of 100, both among the
25 longest, the probability is about 6%. The logger reports that block at INFO.
The separate warning for an overall masked share above 5% still applies.

Length is measured in answer characters before code extraction, response tokens for
single-turn verl, or input prompt tokens for multi-turn verl. Prompt length is available
even if an outage cuts the episode short. It measures the input and can miss tasks with
a short prompt that need many actions.

## Prompts that teach nothing

GRPO, DAPO and RLOO learn from the differences between the rewards of one prompt's answers.
A prompt whose answers all earn the same reward teaches nothing, and the mean reward doesn't
show it: it stays steady after the policy has settled on one answer per prompt.

Inside a TRL or Axolotl trainer the reward function counts these prompts. For every 100 it
logs how many taught nothing and why: one answer was repeated, no answer earned anything, or
every answer earned full marks. From 80 on the line is a warning that says what to change.
Enable INFO logging for `deepgym.integrations.spread` to see every line.

- Each trainer has its own count, of training steps only.
- It needs DeepGym's function to be the trainer's only reward function. The policy learns from
  the sum of all of them, and a function of your own around DeepGym's may change the reward.
- An answer without a verdict is not compared.
- A prompt counts only when one process scores all its answers, since a few of them show less
  spread than the whole group has.

## Totals

`BatchResult` (from `run_batch`) and `EvalResult` (from `eval`) keep their headline numbers
conservative: `passed`, `failed`, `avg_score` and `pass_rate` count a run without a
verdict as a failed 0, so a run that breaks its verifier or sandbox can only lower them. A
run without a verdict never counts as passed, even if it reported a pass.

Beside them sit the judged-only numbers:

| Field | Meaning |
|---|---|
| `no_verdict_count` | Runs whose verifier or sandbox failed instead of judging them. |
| `judged_count` | Runs with a verdict. |
| `judged_pass_rate` | Share of the judged runs that passed (0.0 if none was judged). |
| `judged_mean_score` | Mean score of the judged runs (0.0 if none was judged). |

`EvalResult.env_names` names the environment of each result, in suite order.

The CLI prints both, for example `Pass Rate: 63.00% (judged 70.00%, 10.00% no verdict)`,
and shows a run without a verdict as `ERROR (<error_type>)` with its cause. The
[DeepGym UI](../console.md) leaves such a run out of its lists, counts and rates.

## Your own training loop

`RewardFunction` applies the same rules for any framework: it runs the code
[picked from each completion](#which-code-runs) (text or a conversation) and returns
`None` where there was no verdict.

```python
from deepgym import RewardFunction

reward_fn = RewardFunction(env=env, max_parallel=64)
rewards = reward_fn(completions)                 # list[float | None]
shaped = reward_fn.shaped_rewards(completions)   # reward_components per completion
per_test = reward_fn.per_test_rewards(completions)  # {'test_0': 1.0, ..., 'overall': 0.5}
```

`AsyncRewardFunction` is the same with an `AsyncDeepGym` client.

For a Harbor task `per_test_rewards` gives `overall` alone. Its cases are the [report of
its tests](../environments/importers.md#harbor-tasks), which the answer's code could
have written. The numbers that the tests write into `reward.json` are in
`shaped_rewards`.

For a GRPO group sampled for one prompt, the leave-one-out baseline for each judged
answer is the mean reward of its judged siblings. Including the answer in its own baseline
scales its advantage by `1 - 1/G`, where `G` is the judged count, so groups that
lose more samples shrink more. Excluding outages leaves an unbiased sample only when
the failure is independent of the answer within that prompt. For example, if longer
answers lose their sandbox more often, leave-one-out cannot recover the missing answers.

```python
batch = dg.run_batch(env, solutions, max_parallel=8)
judged = [r.score for r in batch.results if r.has_verdict]
total = sum(judged)
advantages = [
    r.score - (total - r.score) / (len(judged) - 1)
    if r.has_verdict and len(judged) >= 2 else None
    for r in batch.results
]
```

Skip `None` entries in both the loss and its token denominator. A group with fewer
than two judged answers contributes neither. The example omits division by the group
standard deviation. If your trainer keeps that normalization, compute the standard
deviation over the judged answers to the same prompt only.
